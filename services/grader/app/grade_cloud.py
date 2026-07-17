"""Standalone offline -> cloud grading CLI.

Grade a locally held session directory on a RunPod GPU pod, directly from a
workstation -- no Redis, PostgreSQL, or Jetson dispatcher involved.  The
workstation talks to the pod's job server (:mod:`app.cloud_server`) through
the RunPod HTTP proxy, exactly like the Jetson dispatcher does, but drives
everything interactively with rich console output.  Also doubles as the test
harness for the cloud image: point ``--pod-url`` at a locally running
container to skip RunPod entirely.

Usage:
    python -m app.grade_cloud /path/to/session_dir [flags]

The session directory should contain the exported artifact bundle
(see the dispatcher's file inventory):
    - on_axis_left.mp4, off_axis_left.mp4  (required)
    - on_axis_depth.npz, off_axis_depth.npz  (required; legacy archives are
      repacked to the compact v1 format before upload)
    - *_right.mp4, *_export.json, calibration_*.json, *_sample_*.jpg,
      stereo_calibration.json, tip_init.json, tip_init_samples.json,
      session_metadata.json  (optional, uploaded when present)

Results are written to <session_dir>/results/: metrics.json + poses.json.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import secrets
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.table import Table
from rich.tree import Tree

from app.cloud_client import (
    CloudWorkerError,
    RunPodClient,
    RunPodError,
    delete_job,
    fetch_results,
    pod_proxy_url,
    poll_job,
    upload_bundle,
    wait_for_health,
)
from app.config import FRAME_SAMPLE_INTERVAL

# ---------------------------------------------------------------------------
# Rich console and logging setup
# ---------------------------------------------------------------------------

console = Console()

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
)
logger = logging.getLogger("grader.cloud")

# httpx logs every request at INFO; the progress bars already tell that story.
logging.getLogger("httpx").setLevel(logging.WARNING)

# A different default pod name than the dispatcher's ``lap-trackr-grader`` so
# workstation runs never fight the Jetson's dispatcher over the same pod.
DEFAULT_POD_NAME = "lap-trackr-grader-offline"
DEFAULT_GPU_TYPE = os.environ.get("RUNPOD_GPU_TYPE", "NVIDIA GeForce RTX 4090")
DEFAULT_CLOUD_TYPE = os.environ.get("RUNPOD_CLOUD_TYPE", "COMMUNITY")
DEFAULT_CONTAINER_DISK_GB = int(os.environ.get("RUNPOD_CONTAINER_DISK_GB", "40"))
WORKER_PORT = int(os.environ.get("RUNPOD_WORKER_PORT", "8000"))

POD_STARTUP_TIMEOUT_SECONDS = float(os.environ.get("POD_STARTUP_TIMEOUT_SECONDS", "900"))
POLL_INTERVAL_SECONDS = 5.0
POLL_FAILURE_LIMIT = 12  # consecutive failed polls (~1 minute) before giving up

# Pod ids and worker tokens for pods this CLI created, so a later run (or
# --keep-pod) can reuse them.  The dispatcher keeps the same state in Redis;
# the workstation has no Redis, so a dotfile it is.
POD_STATE_PATH = Path.home() / ".lap-trackr" / "cloud_pods.json"

# The pod's job ids double as directory names (see app.cloud_server).
_JOB_ID_SAFE_RE = re.compile(r"[^A-Za-z0-9_\-]")

_DEPTH_ZSTD_LEVEL = 9  # keep in sync with app.exporter
_DEPTH_MAX_MM = 65535

_METRIC_UNITS = {
    "workspace_volume": ("Workspace Volume", "cm³"),
    "avg_speed": ("Avg Speed", "mm/s"),
    "max_jerk": ("Max Jerk (P95)", "mm/s³"),
    "path_length": ("Path Length", "mm"),
    "economy_of_motion": ("Economy of Motion", "ratio 0–1"),
    "total_time": ("Total Time", "s"),
}


# ---------------------------------------------------------------------------
# Artifact bundle (mirrors the dispatcher worker's _collect_artifacts)
# ---------------------------------------------------------------------------


def _collect_artifacts(session_dir: Path) -> tuple[list[Path], list[str]]:
    """Gather the exported artifact files the cloud pipeline needs.

    Required per camera: the left-eye MP4 and the depth archive.  Everything
    else (right eye, calibration, tip init, export metadata, sample frames)
    is included when present.  Returns (artifacts, missing_required_names).
    """
    artifacts: list[Path] = []
    missing: list[str] = []

    for cam in ("on_axis", "off_axis"):
        for name in (f"{cam}_left.mp4", f"{cam}_depth.npz"):
            path = session_dir / name
            if path.exists():
                artifacts.append(path)
            else:
                missing.append(name)
        for name in (f"{cam}_right.mp4", f"{cam}_export.json", f"calibration_{cam}.json"):
            path = session_dir / name
            if path.exists():
                artifacts.append(path)
        artifacts.extend(sorted(session_dir.glob(f"{cam}_sample_*.jpg")))

    for name in (
        "stereo_calibration.json",
        "tip_init.json",
        "tip_init_samples.json",
        "session_metadata.json",
    ):
        path = session_dir / name
        if path.exists():
            artifacts.append(path)

    return artifacts, missing


def _load_camera_config(session_dir: Path) -> dict | None:
    """Read camera_config from session_metadata.json (mirrors grade_offline)."""
    metadata_path = session_dir / "session_metadata.json"
    if not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text())
    except Exception as exc:
        logger.warning("Failed to read session_metadata.json: %s", exc)
        return None
    camera_config = metadata.get("camera_config")
    return camera_config if isinstance(camera_config, dict) else None


# ---------------------------------------------------------------------------
# Depth archives: inspection + legacy -> v1 repack
# ---------------------------------------------------------------------------

_LEGACY_FRAME_RE = re.compile(r"^frame_(\d{6})\.npy$")


def _inspect_depth_archive(npz_path: Path) -> dict[str, Any]:
    """Peek at a depth archive without decoding frames.

    Returns ``{"legacy": bool, "n_frames": int, "stride": int | None}`` --
    legacy means the pre-version-1 format (float16 metres, every frame, no
    meta.json; see app.exporter's module docstring for both formats).
    """
    with zipfile.ZipFile(npz_path) as zf:
        names = zf.namelist()
        if "meta.json" in names:
            try:
                meta = json.loads(zf.read("meta.json"))
            except Exception:
                meta = {}
            return {
                "legacy": False,
                "n_frames": sum(1 for n in names if n.startswith("frame_")),
                "stride": max(int(meta.get("stride", 1)), 1),
            }
        return {
            "legacy": True,
            "n_frames": sum(1 for n in names if _LEGACY_FRAME_RE.match(n)),
            "stride": None,
        }


def _tip_sample_frames(session_dir: Path, cam_name: str) -> set[int]:
    """Original frame indices of the tip-init sample frames for one camera.

    Reads tip_init_samples.json first, then falls back to {cam}_export.json
    -- the same resolution order as app.passes.tip_loader (re-implemented
    here so the CLI does not pull in cv2).
    """
    indices: set[int] = set()

    manifest_path = session_dir / "tip_init_samples.json"
    if manifest_path.exists():
        try:
            data = json.loads(manifest_path.read_text())
            for filename, entry in data.items():
                cam = entry.get("camera", "")
                if cam == cam_name or (not cam and cam_name in filename):
                    indices.add(int(entry["frame_idx"]))
            if indices:
                return indices
        except Exception:
            logger.warning("Failed to parse tip_init_samples.json", exc_info=True)

    export_path = session_dir / f"{cam_name}_export.json"
    if export_path.exists():
        try:
            export_meta = json.loads(export_path.read_text())
            for entry in export_meta.get("sample_frames", []):
                if entry.get("frame_idx") is not None:
                    indices.add(int(entry["frame_idx"]))
        except Exception:
            logger.warning("Failed to parse %s", export_path, exc_info=True)

    return indices


def _resolve_depth_encoder() -> Callable[[Any, Any], bytes]:
    """Return exporter's depth-frame encoder, or a minimal local replica.

    app.exporter imports cv2 at module import time (pyzed stays lazy), so on
    a workstation without OpenCV we fall back to a byte-identical replica of
    ``app.exporter._encode_depth_frame``.
    """
    try:
        from app.exporter import _encode_depth_frame

        return _encode_depth_frame
    except ImportError:
        return _encode_depth_frame_fallback


def _encode_depth_frame_fallback(depth_arr: Any, compressor: Any) -> bytes:
    """Replica of app.exporter._encode_depth_frame (float32 m -> zstd uint16 mm)."""
    import numpy as np

    mm = np.rint(depth_arr.astype(np.float32, copy=False) * 1000.0)
    valid = np.isfinite(mm) & (mm > 0) & (mm <= _DEPTH_MAX_MM)
    mm_u16 = np.where(valid, mm, 0.0).astype(np.uint16)
    buffer = io.BytesIO()
    np.save(buffer, mm_u16, allow_pickle=False)
    return compressor.compress(buffer.getvalue())


def _select_legacy_frames(
    npz_path: Path, stride: int, extra_frames: set[int]
) -> tuple[dict[int, str], list[int]]:
    """Map frame index -> entry name for a legacy archive, plus the selection."""
    with zipfile.ZipFile(npz_path) as zf:
        frame_names: dict[int, str] = {}
        for name in zf.namelist():
            match = _LEGACY_FRAME_RE.match(name)
            if match:
                frame_names[int(match.group(1))] = name
    selected = sorted(i for i in frame_names if i % stride == 0 or i in extra_frames)
    return frame_names, selected


def _repack_legacy_depth(
    src: Path,
    dest: Path,
    stride: int,
    extra_frames: set[int],
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Repack a legacy depth archive into the compact v1 format.

    Reads every ``stride``-th frame (plus *extra_frames*, the tip-init sample
    frames) from the legacy float16-metres archive and writes a v1 archive:
    ZIP_STORED, zstd-compressed uint16-millimetre entries and a ``meta.json``
    recording the stride contract -- the same format app.exporter writes.
    The source archive is never modified.
    """
    import numpy as np
    import zstandard

    encode = _resolve_depth_encoder()
    compressor = zstandard.ZstdCompressor(level=_DEPTH_ZSTD_LEVEL)

    frame_names, selected = _select_legacy_frames(src, stride, extra_frames)
    total_frames = max(frame_names) + 1 if frame_names else 0
    extras_present = sorted(i for i in selected if i % stride != 0)

    missing_extras = sorted(i for i in extra_frames if i not in frame_names)
    if missing_extras:
        logger.warning(
            "Legacy archive %s has no depth for tip-init frames %s; "
            "the grader will substitute zeros for them",
            src.name,
            missing_extras,
        )

    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(
        dest, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as zout:
        for done, frame_idx in enumerate(selected, start=1):
            arr = np.load(
                io.BytesIO(zin.read(frame_names[frame_idx])), allow_pickle=False
            ).astype(np.float32)
            zout.writestr(f"frame_{frame_idx:06d}.npy.zst", encode(arr, compressor))
            if on_progress:
                on_progress(done, len(selected))
        meta = {
            "version": 1,
            "dtype": "uint16_mm",
            "stride": stride,
            "extra_frames": extras_present,
            "total_frames": total_frames,
        }
        zout.writestr("meta.json", json.dumps(meta))

    return {
        "selected": len(selected),
        "available": len(frame_names),
        "total_frames": total_frames,
        "extra_frames": extras_present,
    }


# ---------------------------------------------------------------------------
# Pod state file (pod id + worker token for pods this CLI created)
# ---------------------------------------------------------------------------


def _load_pod_state() -> dict[str, dict[str, str]]:
    try:
        return json.loads(POD_STATE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _save_pod_state(state: dict[str, dict[str, str]]) -> None:
    POD_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    POD_STATE_PATH.write_text(json.dumps(state, indent=2))


def _remember_pod(pod_name: str, pod_id: str, token: str) -> None:
    state = _load_pod_state()
    state[pod_name] = {"pod_id": pod_id, "worker_token": token}
    _save_pod_state(state)


def _forget_pod(pod_name: str) -> None:
    state = _load_pod_state()
    if state.pop(pod_name, None) is not None:
        _save_pod_state(state)


# ---------------------------------------------------------------------------
# Pod lifecycle
# ---------------------------------------------------------------------------


def _ensure_pod(rp: RunPodClient, args: argparse.Namespace) -> tuple[str, str, str, bool]:
    """Return (pod_id, base_url, worker_token, created) for a healthy pod.

    Reuses an existing RUNNING pod when its worker token is known (from the
    local state file or --worker-token); otherwise creates a fresh pod with a
    newly generated token injected via RunPod env at create time.
    """
    pod = rp.find_pod(args.pod_name)
    created = False

    if pod is not None and pod.get("desiredStatus") != "RUNNING":
        logger.warning("Pod %s is %s; replacing it", pod.get("id"), pod.get("desiredStatus"))
        rp.terminate_pod(pod["id"])
        _forget_pod(args.pod_name)
        pod = None

    token: str | None = None
    if pod is not None:
        state = _load_pod_state().get(args.pod_name, {})
        if state.get("pod_id") == pod.get("id") and state.get("worker_token"):
            token = state["worker_token"]
        elif args.worker_token:
            token = args.worker_token
        else:
            raise CloudWorkerError(
                f"Found existing pod '{args.pod_name}' ({pod.get('id')}) but its "
                "worker token is unknown (not created by this CLI). Pass "
                "--worker-token, or terminate the pod in the RunPod console."
            )
        logger.info("Reusing existing pod %s", pod.get("id"))

    if pod is None:
        if not args.image:
            raise CloudWorkerError(
                "No cloud image configured: pass --image or set RUNPOD_IMAGE "
                "(build and push services/grader/Dockerfile.cloud first)"
            )
        token = args.worker_token or secrets.token_urlsafe(32)
        pod = rp.create_pod(
            name=args.pod_name,
            image=args.image,
            gpu_type=args.gpu_type,
            env={"WORKER_TOKEN": token},
            cloud_type=args.cloud_type,
            ports=[f"{WORKER_PORT}/http"],
            network_volume_id=args.volume_id or None,
            container_disk_gb=args.container_disk_gb,
        )
        _remember_pod(args.pod_name, pod["id"], token)
        created = True

    base_url = pod_proxy_url(pod["id"], WORKER_PORT)

    with console.status(f"[bold blue]Waiting for worker at {base_url} ...") as status:
        def on_wait(elapsed: float, last_error: str) -> None:
            status.update(
                f"[bold blue]Waiting for worker at {base_url} "
                f"[dim]({elapsed:.0f}s, last: {last_error})[/]"
            )

        gpu = wait_for_health(base_url, timeout=POD_STARTUP_TIMEOUT_SECONDS, on_wait=on_wait)

    console.print(f"[green]Worker healthy[/] at [cyan]{base_url}[/] (gpu={gpu})")
    return pod["id"], base_url, token, created


# ---------------------------------------------------------------------------
# Remote job progress rendering (mirrors grade_offline's RichProgressTracker)
# ---------------------------------------------------------------------------


class RemoteProgressTracker:
    """Renders the pod's {stage, current, total, detail} progress with rich."""

    def __init__(self) -> None:
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.fields[stage]}"),
            BarColumn(bar_width=40),
            MofNCompleteColumn(),
            TextColumn("[dim]{task.fields[detail]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            expand=False,
        )
        self._tasks: dict[str, TaskID] = {}

    def __enter__(self) -> "RemoteProgressTracker":
        self.progress.__enter__()
        return self

    def __exit__(self, *args: Any) -> None:
        self.progress.__exit__(*args)

    def update(self, stage: str, current: int, total: int, detail: str = "") -> None:
        if stage not in self._tasks:
            task_id = self.progress.add_task(
                stage,
                total=max(total, 1),
                stage=stage,
                detail=detail,
            )
            self._tasks[stage] = task_id
        else:
            self.progress.update(
                self._tasks[stage],
                completed=current,
                total=max(total, 1),
                detail=detail,
            )


def _run_remote_job(
    base_url: str,
    token: str,
    session_id: str,
    upload_files: list[tuple[str, Path]],
    job_meta: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    """Upload the bundle, poll to completion, and return the results payload."""
    total_bytes = sum(path.stat().st_size for _, path in upload_files)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]Uploading bundle"),
        BarColumn(bar_width=40),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
        expand=False,
    ) as upload_progress:
        task = upload_progress.add_task("upload", total=total_bytes)
        job_id = upload_bundle(
            base_url,
            token,
            session_id,
            upload_files,
            job_meta=job_meta,
            on_progress=lambda n: upload_progress.advance(task, n),
        )
    console.print(
        f"[green]Uploaded[/] {len(upload_files)} files "
        f"({total_bytes / 1e6:.0f} MB) as remote job [cyan]{job_id}[/]"
    )

    deadline = time.monotonic() + timeout
    failures = 0
    with RemoteProgressTracker() as tracker:
        while True:
            if time.monotonic() > deadline:
                raise CloudWorkerError(
                    f"Remote job {job_id} exceeded --timeout ({timeout:.0f}s); "
                    "the job may still be running on the pod"
                )
            time.sleep(POLL_INTERVAL_SECONDS)
            try:
                state = poll_job(base_url, token, job_id)
            except CloudWorkerError as exc:
                if "disappeared" in str(exc):
                    raise
                failures += 1
                if failures >= POLL_FAILURE_LIMIT:
                    raise
                logger.warning("Poll failed (%d/%d): %s", failures, POLL_FAILURE_LIMIT, exc)
                continue
            failures = 0

            progress = state.get("progress") or {}
            if progress.get("stage"):
                tracker.update(
                    str(progress["stage"]),
                    int(progress.get("current", 0)),
                    int(progress.get("total", 0)),
                    str(progress.get("detail", "")),
                )

            job_status = state.get("status")
            if job_status == "complete":
                results = fetch_results(base_url, token, job_id)
                delete_job(base_url, token, job_id)
                return results
            if job_status == "failed":
                error = state.get("error") or "Cloud grading failed (no error reported)"
                delete_job(base_url, token, job_id)
                raise CloudWorkerError(f"Cloud grading failed:\n{error}")


# ---------------------------------------------------------------------------
# Results output (mirrors grade_offline's tables)
# ---------------------------------------------------------------------------


def _write_result_file(results_dir: Path, name: str, payload: Any, force: bool) -> None:
    path = results_dir / name
    if path.exists() and not force:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = results_dir / f"{name}.{stamp}.bak"
        path.rename(backup)
        console.print(f"[yellow]Backed up existing {name} -> {backup.name}[/]")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def _print_metrics(metrics: dict[str, Any], warnings_list: list[str]) -> None:
    metrics_table = Table(title="Grading Metrics", show_lines=False)
    metrics_table.add_column("Metric", style="bold")
    metrics_table.add_column("Value", justify="right")
    metrics_table.add_column("Unit", style="dim")

    for key, value in metrics.items():
        if key == "per_instrument":
            continue
        label, unit = _METRIC_UNITS.get(key, (key, ""))
        if isinstance(value, float):
            metrics_table.add_row(label, f"{value:.4f}", unit)
        else:
            metrics_table.add_row(label, str(value), unit)
    console.print(metrics_table)

    if warnings_list:
        console.print()
        console.print("[yellow bold]Warnings:[/]")
        for w in warnings_list:
            console.print(f"  [yellow]- {w}[/]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grade a session directory on a RunPod cloud GPU worker.",
    )
    parser.add_argument(
        "session_dir",
        type=Path,
        help="Path to the session directory containing the exported artifact bundle.",
    )

    pod = parser.add_argument_group("pod")
    pod.add_argument(
        "--pod-name",
        default=os.environ.get("RUNPOD_POD_NAME", DEFAULT_POD_NAME),
        help=f"RunPod pod name (default: {DEFAULT_POD_NAME} -- intentionally "
        "different from the dispatcher's pod so testing never fights the Jetson).",
    )
    pod.add_argument(
        "--gpu-type",
        default=DEFAULT_GPU_TYPE,
        help=f"RunPod GPU type id (default: {DEFAULT_GPU_TYPE}).",
    )
    pod.add_argument(
        "--image",
        default=os.environ.get("RUNPOD_IMAGE", ""),
        help="Cloud grading image (default: $RUNPOD_IMAGE).",
    )
    pod.add_argument(
        "--volume-id",
        default=os.environ.get("RUNPOD_VOLUME_ID", ""),
        help="RunPod network volume id with model weights (default: $RUNPOD_VOLUME_ID).",
    )
    pod.add_argument(
        "--cloud-type",
        default=DEFAULT_CLOUD_TYPE,
        choices=["COMMUNITY", "SECURE"],
        help=f"RunPod cloud type (default: {DEFAULT_CLOUD_TYPE}).",
    )
    pod.add_argument(
        "--container-disk-gb",
        type=int,
        default=DEFAULT_CONTAINER_DISK_GB,
        help=f"Pod container disk in GB (default: {DEFAULT_CONTAINER_DISK_GB}).",
    )
    pod.add_argument(
        "--keep-pod",
        action="store_true",
        help="Leave the pod running afterwards even if this CLI created it "
        "(pre-existing pods are always left running).",
    )
    pod.add_argument(
        "--pod-url",
        default=None,
        help="Skip RunPod entirely and talk to a worker at this base URL "
        "(e.g. http://localhost:8000 for a locally-run cloud image container). "
        "Requires --worker-token or $WORKER_TOKEN.",
    )
    pod.add_argument(
        "--worker-token",
        default=os.environ.get("WORKER_TOKEN", ""),
        help="Bearer token for the worker's job API (default: $WORKER_TOKEN). "
        "Required with --pod-url; optional otherwise (a token is generated "
        "per created pod).",
    )

    parser.add_argument(
        "--repack",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Repack legacy depth archives to the compact v1 format before "
        "upload (default: repack when legacy detected). --no-repack uploads "
        "legacy archives as-is.",
    )
    parser.add_argument(
        "--repack-stride",
        type=int,
        default=FRAME_SAMPLE_INTERVAL,
        help="Frame stride for the repacked depth archive; must match the "
        f"grading sample interval (default: {FRAME_SAMPLE_INTERVAL}, from "
        "FRAME_SAMPLE_INTERVAL).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing results without keeping timestamped backups.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the bundle and print the upload plan without touching RunPod.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=7200.0,
        help="Overall wall-clock limit for the remote job in seconds (default: 7200).",
    )
    return parser.parse_args()


def _fail(message: str) -> None:
    """Print a red error panel and exit nonzero (never returns)."""
    console.print()
    console.print(Panel(message, title="[bold red]Cloud grading failed", border_style="red"))
    sys.exit(1)


def main() -> None:
    args = _parse_args()

    session_dir: Path = args.session_dir.resolve()
    if not session_dir.is_dir():
        _fail(f"{session_dir} is not a directory")
    if args.repack_stride < 1:
        _fail("--repack-stride must be >= 1")

    session_id = _JOB_ID_SAFE_RE.sub("-", session_dir.name)[:128]

    # ------------------------------------------------------------------
    # Validate the bundle
    # ------------------------------------------------------------------
    artifacts, missing = _collect_artifacts(session_dir)
    if missing:
        _fail(
            "Session directory is missing required export artifacts:\n"
            + "\n".join(f"  - {name}" for name in missing)
            + "\n\nRe-export the session (or re-scp it from the Jetson) first."
        )
    if not (session_dir / "tip_init.json").exists():
        logger.warning(
            "No tip_init.json in the bundle -- the pod's SAM2 pipeline needs "
            "tip clicks; grading will likely fail without them"
        )

    depth_info: dict[str, dict[str, Any]] = {}
    legacy_names: list[str] = []
    for path in artifacts:
        if path.name.endswith("_depth.npz"):
            try:
                info = _inspect_depth_archive(path)
            except zipfile.BadZipFile:
                _fail(f"{path.name} is not a valid depth archive (corrupt zip)")
            depth_info[path.name] = info
            if info["legacy"]:
                legacy_names.append(path.name)

    # Info panel
    console.print()
    info_table = Table(show_header=False, box=None, padding=(0, 2))
    info_table.add_column(style="bold")
    info_table.add_column()
    info_table.add_row("Session", str(session_dir))
    info_table.add_row("Job id", session_id)
    if args.pod_url:
        info_table.add_row("Worker", f"[cyan]{args.pod_url}[/] (direct, no RunPod)")
    else:
        info_table.add_row("Pod", f"[cyan]{args.pod_name}[/] ({args.gpu_type}, {args.cloud_type})")
        info_table.add_row("Image", args.image or "[red]unset ($RUNPOD_IMAGE)[/]")
        info_table.add_row("Volume", args.volume_id or "[dim]none[/]")
    if legacy_names:
        repack_note = (
            f"[yellow]{len(legacy_names)} legacy archive(s) -> repack to v1 "
            f"(stride {args.repack_stride})[/]"
            if args.repack
            else "[red]legacy archives uploaded as-is (--no-repack)[/]"
        )
        info_table.add_row("Depth", repack_note)
    if args.dry_run:
        info_table.add_row("Mode", "[yellow]DRY RUN[/]")
    console.print(Panel(info_table, title="[bold]Cloud Grader", border_style="blue"))
    console.print()

    # File table
    file_table = Table(title="Upload bundle", show_lines=False)
    file_table.add_column("File", style="bold")
    file_table.add_column("Size", justify="right")
    file_table.add_column("Note", style="dim")

    repack_plan: dict[str, dict[str, Any]] = {}
    total_raw = 0
    estimated_upload = 0.0
    for path in artifacts:
        size = path.stat().st_size
        total_raw += size
        note = ""
        est = float(size)
        info = depth_info.get(path.name)
        if info is not None:
            if info["legacy"] and args.repack:
                cam = path.name.replace("_depth.npz", "")
                extras = _tip_sample_frames(session_dir, cam)
                _, selected = _select_legacy_frames(path, args.repack_stride, extras)
                # Rough estimate: proportional frame cut, plus zstd-uint16 vs
                # deflate-float16 typically compressing ~40% smaller.
                est = size * (len(selected) / max(info["n_frames"], 1)) * 0.6
                repack_plan[path.name] = {"path": path, "extras": extras, "selected": len(selected)}
                note = (
                    f"legacy -> repack: {len(selected)}/{info['n_frames']} frames, "
                    f"≈{est / 1e6:.0f} MB"
                )
            elif info["legacy"]:
                note = "[yellow]legacy (uploaded as-is)[/]"
            else:
                note = f"v1 (stride {info['stride']}, {info['n_frames']} frames)"
        estimated_upload += est
        file_table.add_row(path.name, f"{size / 1e6:,.1f} MB", note)
    file_table.add_row(
        "[bold]Total",
        f"[bold]{total_raw / 1e6:,.1f} MB",
        f"estimated upload ≈{estimated_upload / 1e6:,.0f} MB" if repack_plan else "",
    )
    console.print(file_table)
    console.print()

    if args.dry_run:
        console.print(
            Panel(
                f"Bundle OK: {len(artifacts)} files, {total_raw / 1e6:,.0f} MB on disk, "
                f"estimated upload ≈{estimated_upload / 1e6:,.0f} MB.\n"
                "Dry run -- exiting without touching RunPod.",
                title="[bold green]Plan",
                border_style="green",
            )
        )
        return

    if args.pod_url and not args.worker_token:
        _fail("--pod-url requires --worker-token (or $WORKER_TOKEN)")
    if not args.pod_url and not os.environ.get("RUNPOD_API_KEY"):
        _fail("RUNPOD_API_KEY is not set (or use --pod-url to target a running worker)")

    # ------------------------------------------------------------------
    # Legacy depth repack (into a temp dir; originals are never touched)
    # ------------------------------------------------------------------
    upload_files: list[tuple[str, Path]] = [(p.name, p) for p in artifacts]
    repack_dir: Path | None = None
    if repack_plan:
        repack_dir = Path(tempfile.mkdtemp(prefix="lap-trackr-repack-"))
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.fields[stage]}"),
            BarColumn(bar_width=40),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            expand=False,
        ) as progress:
            for name, plan in repack_plan.items():
                src: Path = plan["path"]
                dest = repack_dir / name
                task = progress.add_task(name, total=plan["selected"], stage=f"Repack {name}")

                def on_repack(done: int, total: int, _task: TaskID = task) -> None:
                    progress.update(_task, completed=done, total=max(total, 1))

                summary = _repack_legacy_depth(
                    src, dest, args.repack_stride, plan["extras"], on_progress=on_repack
                )
                logger.info(
                    "Repacked %s: %d/%d frames (+%d tip-init extras), %.0f MB -> %.0f MB",
                    name,
                    summary["selected"],
                    summary["available"],
                    len(summary["extra_frames"]),
                    src.stat().st_size / 1e6,
                    dest.stat().st_size / 1e6,
                )
                upload_files = [
                    (n, dest if n == name else p) for n, p in upload_files
                ]
        console.print()

    # ------------------------------------------------------------------
    # Pod + remote job
    # ------------------------------------------------------------------
    job_meta: dict[str, Any] = {}
    camera_config = _load_camera_config(session_dir)
    if camera_config is not None:
        job_meta["camera_config"] = camera_config

    rp: RunPodClient | None = None
    pod_id: str | None = None
    created_pod = False
    results: dict[str, Any] | None = None
    failure: str | None = None
    t0 = time.monotonic()
    try:
        if args.pod_url:
            base_url = args.pod_url.rstrip("/")
            token = args.worker_token
            with console.status(f"[bold blue]Checking worker at {base_url} ..."):
                wait_for_health(base_url, timeout=120.0)
        else:
            rp = RunPodClient(os.environ["RUNPOD_API_KEY"])
            pod_id, base_url, token, created_pod = _ensure_pod(rp, args)

        results = _run_remote_job(
            base_url, token, session_id, upload_files, job_meta, timeout=args.timeout
        )
    except (CloudWorkerError, RunPodError) as exc:
        failure = str(exc)
    except KeyboardInterrupt:
        failure = "Interrupted by user"
    except Exception:
        failure = traceback.format_exc()
    finally:
        # Repacked temp archives are upload-only; drop them either way.
        if repack_dir is not None:
            shutil.rmtree(repack_dir, ignore_errors=True)
        # Pod policy: terminate only pods this run created, unless --keep-pod.
        if rp is not None:
            if pod_id is not None and created_pod and not args.keep_pod:
                try:
                    rp.terminate_pod(pod_id)
                    _forget_pod(args.pod_name)
                    console.print(f"[dim]Terminated pod {pod_id} ({args.pod_name})[/]")
                except RunPodError as exc:
                    console.print(
                        f"[red bold]WARNING:[/] failed to terminate pod {pod_id}: {exc}\n"
                        "  Terminate it in the RunPod console to stop billing."
                    )
            elif pod_id is not None:
                why = "--keep-pod" if created_pod else "pre-existing"
                console.print(
                    f"[yellow]Pod {pod_id} ({args.pod_name}) left running ({why}) "
                    "-- it keeps billing until terminated.[/]"
                )
            rp.close()

    if failure is not None:
        _fail(failure)
    assert results is not None
    elapsed = time.monotonic() - t0

    # ------------------------------------------------------------------
    # Write + display results
    # ------------------------------------------------------------------
    results_dir = session_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics = results.get("metrics", {})
    poses = results.get("poses", [])
    warnings_list = results.get("warnings", [])

    _write_result_file(results_dir, "metrics.json", metrics, args.force)
    _write_result_file(results_dir, "poses.json", poses, args.force)

    console.print()
    console.print(f"[green bold]Cloud grading complete[/] in {elapsed:.0f}s")
    console.print()
    _print_metrics(metrics, warnings_list)

    console.print()
    output_tree = Tree(f"[bold green]Results written to: {results_dir}")
    for f in sorted(results_dir.iterdir()):
        size_mb = f.stat().st_size / (1024 * 1024)
        output_tree.add(f"{f.name} [dim]({size_mb:.1f} MB)[/]")
    console.print(output_tree)
    console.print()


if __name__ == "__main__":
    main()
