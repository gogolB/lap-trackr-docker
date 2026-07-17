"""HTTP job server for cloud grading on a GPU pod (RunPod).

The Jetson-side dispatcher uploads a session's exported artifact bundle
(MP4s, depth NPZs, calibration/tip-init JSONs) as one multipart request,
then polls for progress and fetches results.  All communication is
dispatcher -> pod; the pod holds no credentials beyond the per-pod
``WORKER_TOKEN`` the dispatcher injects at pod-create time.

Jobs run one at a time on a single background thread (additional jobs
queue).  Grading itself is the DB-free :func:`app.pipeline.run_v2_pipeline`
driven off the uploaded files -- the ZED SDK is never needed because the
svo_loader falls back to exported MP4+NPZ artifacts.

Run with:
    uvicorn app.cloud_server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import secrets
import shutil
import sys
import threading
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("grader.cloud_server")

WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", "/workspace/jobs"))
WORKER_TOKEN = os.environ.get("WORKER_TOKEN", "")

# Job ids double as directory names; keep them strictly filesystem-safe.
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")

# Uploaded artifact names must be plain files in the session dir (no paths).
_FILENAME_RE = re.compile(r"^[A-Za-z0-9_\-.]{1,255}$")

# ---------------------------------------------------------------------------
# In-memory job registry + single grading worker thread
# ---------------------------------------------------------------------------

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_job_queue: "queue.Queue[str]" = queue.Queue()


def _set_job(job_id: str, **fields: Any) -> None:
    with _jobs_lock:
        job = _jobs.setdefault(job_id, {})
        job.update(fields)


def _get_job(job_id: str) -> dict[str, Any] | None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        return dict(job) if job is not None else None


def _build_pipeline_job(job_id: str, job_dir: Path) -> dict[str, Any]:
    """Build a run_v2_pipeline job dict from the uploaded bundle.

    The SVO2 paths do not exist on the pod; the svo_loader derives the
    session dir from them and loads the exported MP4+NPZ files instead.
    """
    spec: dict[str, Any] = {}
    spec_path = job_dir / "job.json"
    if spec_path.exists():
        spec = json.loads(spec_path.read_text())

    pipeline_job: dict[str, Any] = {
        "session_id": spec.get("session_id", job_id),
        "on_axis_path": str(job_dir / "on_axis.svo2"),
        "off_axis_path": str(job_dir / "off_axis.svo2"),
    }

    for key, filename in (
        ("calibration_path", "calibration_on_axis.json"),
        ("stereo_calibration_path", "stereo_calibration.json"),
        ("tip_init_path", "tip_init.json"),
    ):
        if (job_dir / filename).exists():
            pipeline_job[key] = str(job_dir / filename)

    # Camera config: inline in the job spec > session_metadata.json in the
    # bundle.  Exports are normally pre-transformed, so this is a fallback.
    if isinstance(spec.get("camera_config"), dict):
        pipeline_job["camera_config"] = spec["camera_config"]
    else:
        from app.camera_transform import load_camera_config_from_session_dir

        config = load_camera_config_from_session_dir(job_dir)
        if config is not None:
            pipeline_job["camera_config"] = config

    return pipeline_job


def _run_job(job_id: str) -> dict[str, Any]:
    """Grade one uploaded bundle and return the results payload."""
    from app.pipeline import run_v2_pipeline

    job_dir = WORKSPACE_DIR / job_id
    pipeline_job = _build_pipeline_job(job_id, job_dir)

    def on_progress(stage: str, current: int, total: int, detail: str = "") -> None:
        _set_job(
            job_id,
            progress={
                "stage": stage,
                "current": current,
                "total": total,
                "detail": detail,
            },
        )

    results = run_v2_pipeline(pipeline_job, on_progress=on_progress)

    warnings: list[str] = list(results.get("warnings") or [])
    pipeline_mode = results.get("pipeline_mode")
    timings = results.get("timings")
    # Mirror the local worker's save_results: fold pipeline metadata into a
    # structured warning entry so the ingest payload stays {metrics, poses,
    # warnings}.
    if pipeline_mode and timings:
        total = sum(timings.values())
        parts = ", ".join(f"{k}: {v:.1f}s" for k, v in timings.items())
        warnings.insert(
            0,
            f"Pipeline info: pipeline={pipeline_mode}; total={total:.1f}s ({parts})",
        )

    return {
        "metrics": results.get("metrics", {}),
        "poses": results.get("poses", []),
        "warnings": warnings,
    }


def _grading_worker() -> None:
    """Single worker thread: grade queued jobs one at a time, forever."""
    logger.info("Grading worker thread started")
    while True:
        job_id = _job_queue.get()
        record = _get_job(job_id)
        if record is None or record.get("status") != "queued":
            # Deleted while queued -- skip.
            continue
        _set_job(job_id, status="running")
        logger.info("Job %s: grading started", job_id)
        try:
            results = _run_job(job_id)
            _set_job(job_id, status="complete", results=results, error=None)
            logger.info("Job %s: grading complete", job_id)
        except Exception:
            tb = traceback.format_exc()
            logger.error("Job %s FAILED:\n%s", job_id, tb)
            _set_job(job_id, status="failed", error=tb)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

_bearer = HTTPBearer(auto_error=False)


async def require_worker_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    """Simple bearer auth against the WORKER_TOKEN env var."""
    if not WORKER_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Worker is not configured: WORKER_TOKEN is unset",
        )
    supplied = credentials.credentials if credentials else ""
    if not secrets.compare_digest(supplied.encode(), WORKER_TOKEN.encode()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid worker token",
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    if not WORKER_TOKEN:
        logger.warning(
            "WORKER_TOKEN is unset -- all job endpoints will return 503. "
            "The dispatcher injects it at pod-create time."
        )
    thread = threading.Thread(target=_grading_worker, name="grading-worker", daemon=True)
    thread.start()
    yield


app = FastAPI(title="lap-trackr cloud grading worker", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    try:
        import torch

        gpu = bool(torch.cuda.is_available())
    except Exception:
        gpu = False
    return {"ok": True, "gpu": gpu}


@app.post("/jobs", dependencies=[Depends(require_worker_token)])
def create_job(
    job: str = Form(...),
    files: list[UploadFile] = File(default=[]),
) -> dict[str, str]:
    """Accept a grading-job spec plus its artifact files; grade in background.

    The ``job`` form part is a JSON object with at least ``session_id`` and
    the list of uploaded artifact filenames; the session id doubles as the
    job id so the dispatcher can correlate without extra state.

    Sync endpoint on purpose: FastAPI runs it in the threadpool, so the
    multi-GB artifact copies below don't block the event loop.
    """
    try:
        spec: dict[str, Any] = json.loads(job)
        job_id = str(spec["session_id"])
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Malformed job spec: {exc}",
        )
    if not _JOB_ID_RE.match(job_id):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="session_id is not a valid job id",
        )

    existing = _get_job(job_id)
    if existing is not None and existing.get("status") in ("queued", "running"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job {job_id} is already {existing['status']}",
        )

    job_dir = WORKSPACE_DIR / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir)  # re-submission replaces stale artifacts
    job_dir.mkdir(parents=True)

    for upload in files:
        filename = Path(upload.filename or "").name
        if not _FILENAME_RE.match(filename):
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid artifact filename: {upload.filename!r}",
            )
        dest = job_dir / filename
        with dest.open("wb") as out:
            shutil.copyfileobj(upload.file, out, length=1024 * 1024)
        upload.file.close()

    (job_dir / "job.json").write_text(json.dumps(spec, indent=2))

    _set_job(
        job_id,
        status="queued",
        progress={"stage": "queued", "current": 0, "total": 1, "detail": ""},
        error=None,
        results=None,
    )
    _job_queue.put(job_id)
    logger.info("Job %s: accepted with %d artifact file(s)", job_id, len(files))
    return {"job_id": job_id}


@app.get("/jobs/{job_id}", dependencies=[Depends(require_worker_token)])
async def get_job_status(job_id: str) -> dict[str, Any]:
    record = _get_job(job_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Job not found"
        )
    return {
        "status": record.get("status"),
        "progress": record.get("progress"),
        "error": record.get("error"),
    }


@app.get("/jobs/{job_id}/results", dependencies=[Depends(require_worker_token)])
async def get_job_results(job_id: str) -> dict[str, Any]:
    record = _get_job(job_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Job not found"
        )
    if record.get("status") != "complete":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job is {record.get('status')}; results not available",
        )
    return record["results"]


@app.delete("/jobs/{job_id}", dependencies=[Depends(require_worker_token)])
async def delete_job(job_id: str) -> dict[str, bool]:
    record = _get_job(job_id)
    if record is not None and record.get("status") == "running":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Job is running; cannot delete",
        )
    with _jobs_lock:
        _jobs.pop(job_id, None)
    if _JOB_ID_RE.match(job_id):
        shutil.rmtree(WORKSPACE_DIR / job_id, ignore_errors=True)
    logger.info("Job %s: deleted", job_id)
    return {"ok": True}
