"""Export worker -- polls Redis for export jobs and converts SVO2 to MP4+NPZ."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import signal
import sys
import threading
import traceback
from pathlib import Path

import redis

from app.config import REDIS_URL
from app.db import update_session_status
from app.progress import clear_progress, publish_progress, resolve_camera_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("grader.export_worker")

QUEUE_KEY = "export_jobs"
PROCESSING_KEY = f"{QUEUE_KEY}:processing"

EXPORT_CANCEL_KEY_PREFIX = "export_cancel:"
REGENERATE_ACTIVE_KEY_PREFIX = "regenerate_active:"

_shutdown = False
_progress_lock = threading.Lock()


def _publish_progress(
    redis_client: redis.Redis,
    session_id: str,
    stage: str,
    current: int,
    total: int,
    detail: str = "",
) -> None:
    """Write job progress to a Redis hash, serialized across camera threads."""
    publish_progress(redis_client, session_id, stage, current, total, detail, lock=_progress_lock)


def _recover_inflight_jobs(redis_client: redis.Redis) -> None:
    """Requeue jobs left in the processing list by a previous worker crash.

    Safe because each queue has a single consumer, so nothing else touches
    the processing list between startup and entering the main loop.
    """
    requeued = 0
    while True:
        raw = redis_client.lmove(PROCESSING_KEY, QUEUE_KEY, "RIGHT", "RIGHT")
        if raw is None:
            break
        requeued += 1
        logger.warning("Requeued in-flight export job from previous run: %s", raw[:200])
    if requeued:
        logger.info("Requeued %d job(s) from '%s' back onto '%s'", requeued, PROCESSING_KEY, QUEUE_KEY)


def _handle_signal(signum, frame):
    global _shutdown
    _shutdown = True
    logger.info("Received signal %s, will exit after current job", signum)


def main() -> None:
    """Block on the Redis queue and process export jobs forever."""
    global _shutdown

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    logger.info("Connecting to Redis at %s", REDIS_URL)
    redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    redis_client.ping()
    _recover_inflight_jobs(redis_client)
    logger.info("Redis connection OK -- waiting for jobs on '%s'", QUEUE_KEY)

    while not _shutdown:
        # BLMOVE with timeout allows checking shutdown flag between polls.
        # The job atomically moves to the processing list so it survives a
        # worker crash; it is LREM'd once handled (see _recover_inflight_jobs).
        raw = redis_client.blmove(QUEUE_KEY, PROCESSING_KEY, timeout=5, src="RIGHT", dest="LEFT")
        if raw is None:
            continue
        try:
            _process_export_job(redis_client, raw)
        finally:
            # Job handled (success or failure) -- drop it from the in-flight list.
            redis_client.lrem(PROCESSING_KEY, 1, raw)


def _process_export_job(redis_client: redis.Redis, raw: str) -> None:
    """Handle a single export job payload popped from the queue."""
    try:
        job: dict = json.loads(raw)
        session_id: str = job["session_id"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        logger.error("Malformed export job message, skipping: %s (raw=%r)", exc, raw[:200] if raw else raw)
        return

    if job.get("mode") == "regenerate":
        _process_regenerate_job(redis_client, job, session_id)
        return

    logger.info("Received export job for session %s", session_id)

    try:
        from app.exporter import ExportCancelledError, export_svo2
        from app.color_detector import detect_tips

        update_session_status(session_id, "exporting")
        camera_config = resolve_camera_config(job)
        all_sample_paths: list[str] = []
        all_sample_frames: list[dict[str, object]] = []
        session_dir: str | None = None
        cancel_key = f"{EXPORT_CANCEL_KEY_PREFIX}{session_id}"
        post_export_status = job.get("post_export_status", "awaiting_init")
        reset_tip_init = bool(job.get("reset_tip_init"))

        cam_keys = [k for k in ("on_axis_path", "off_axis_path") if job.get(k) and Path(job[k]).exists()]
        cam_total = len(cam_keys)
        if cam_total == 0:
            raise FileNotFoundError(f"Session {session_id} has no exportable camera files")

        cancel_event = threading.Event()

        def _should_cancel() -> bool:
            return cancel_event.is_set() or bool(redis_client.exists(cancel_key))

        def _export_camera(cam_idx: int, key: str) -> tuple[str, str, dict]:
            svo_path = job[key]
            cam_label = key.replace("_path", "")
            stage_key = f"export_{cam_label}"
            logger.info("Exporting %s: %s", key, svo_path)
            _publish_progress(
                redis_client,
                session_id,
                stage=stage_key,
                current=0,
                total=1,
                detail=f"Opening {cam_label.replace('_', '-')} camera recording ({cam_idx + 1}/{cam_total})",
            )

            def on_export_progress(frame: int, total: int, _ci=cam_idx, _ct=cam_total, _cl=cam_label) -> None:
                _publish_progress(
                    redis_client,
                    session_id,
                    stage=f"export_{_cl}",
                    current=frame,
                    total=max(total, frame, 1),
                    detail=f"Exporting {_cl.replace('_', '-')} camera ({_ci + 1}/{_ct})",
                )

            result = export_svo2(
                svo_path,
                on_progress=on_export_progress,
                should_cancel=_should_cancel,
                camera_config=camera_config,
            )
            _publish_progress(
                redis_client,
                session_id,
                stage=stage_key,
                current=max(result["frame_count"], 1),
                total=max(result["frame_count"], 1),
                detail=f"Finalized {cam_label.replace('_', '-')} outputs",
            )
            logger.info(
                "  Exported %d frames → %s",
                result["frame_count"],
                ", ".join(result.get("mp4_paths", [result["mp4_path"]])),
            )
            return cam_label, svo_path, result

        camera_results: dict[str, tuple[str, dict]] = {}
        first_error: Exception | None = None
        with ThreadPoolExecutor(max_workers=cam_total, thread_name_prefix="export") as executor:
            futures = [
                executor.submit(_export_camera, cam_idx, key)
                for cam_idx, key in enumerate(cam_keys)
            ]
            for future in as_completed(futures):
                try:
                    cam_label, svo_path, result = future.result()
                except ExportCancelledError as exc:
                    cancel_event.set()
                    if first_error is None:
                        first_error = exc
                except Exception as exc:
                    cancel_event.set()
                    if first_error is None:
                        first_error = exc
                else:
                    camera_results[cam_label] = (svo_path, result)

        if first_error is not None:
            raise first_error

        for cam_label in ("on_axis", "off_axis"):
            camera_result = camera_results.get(cam_label)
            if camera_result is None:
                continue
            svo_path, result = camera_result
            all_sample_paths.extend(result.get("sample_paths", []))
            all_sample_frames.extend(result.get("sample_frames", []))
            if session_dir is None:
                session_dir = str(Path(svo_path).parent)

        # Run color detection on sample frames
        detect_total = max(len(all_sample_paths), 1)
        _publish_progress(
            redis_client,
            session_id,
            stage="detect_tips",
            current=0,
            total=detect_total,
            detail="Detecting initial tip positions",
        )
        tip_detections: dict[str, list[dict]] = {}
        if session_dir and all_sample_paths:
            import cv2
            for idx, sample_path in enumerate(all_sample_paths, start=1):
                if Path(sample_path).exists():
                    bgr = cv2.imread(sample_path)
                    if bgr is not None:
                        tips = detect_tips(bgr)
                        filename = Path(sample_path).name
                        tip_detections[filename] = tips
                _publish_progress(
                    redis_client,
                    session_id,
                    stage="detect_tips",
                    current=idx,
                    total=detect_total,
                    detail=Path(sample_path).name,
                )

            # Save tip detections
            det_path = Path(session_dir) / "tip_detections.json"
            det_path.write_text(json.dumps(tip_detections, indent=2))
            logger.info("Saved tip detections to %s", det_path)
            if all_sample_frames:
                sample_manifest = {
                    str(entry["filename"]): {
                        "camera": str(entry["camera"]),
                        "frame_idx": int(entry["frame_idx"]),
                        "path": str(entry["path"]),
                    }
                    for entry in all_sample_frames
                    if entry.get("filename") is not None
                }
                sample_manifest_path = Path(session_dir) / "tip_init_samples.json"
                sample_manifest_path.write_text(json.dumps(sample_manifest, indent=2))
                logger.info("Saved tip-init sample manifest to %s", sample_manifest_path)
        else:
            _publish_progress(
                redis_client,
                session_id,
                stage="detect_tips",
                current=1,
                total=1,
                detail="No sample frames found",
            )

        if reset_tip_init and session_dir:
            tip_init_path = Path(session_dir) / "tip_init.json"
            if tip_init_path.exists():
                tip_init_path.unlink()
                logger.info("Removed stale tip initialization at %s", tip_init_path)

        _publish_progress(redis_client, session_id, stage="complete", current=1, total=1)
        redis_client.delete(cancel_key)
        update_session_status(session_id, post_export_status)
        clear_progress(redis_client, session_id)
        logger.info("Session %s: export complete, status -> %s", session_id, post_export_status)

    except ExportCancelledError as exc:
        redis_client.delete(f"{EXPORT_CANCEL_KEY_PREFIX}{session_id}")
        clear_progress(redis_client, session_id)
        logger.info("Session %s export cancelled: %s", session_id, exc)

    except Exception:
        tb = traceback.format_exc()
        logger.error("Session %s export FAILED:\n%s", session_id, tb)
        try:
            update_session_status(session_id, "export_failed")
        except Exception:
            logger.error(
                "Could not persist export failure for %s:\n%s",
                session_id,
                traceback.format_exc(),
            )
        clear_progress(redis_client, session_id)


def _process_regenerate_job(redis_client: redis.Redis, job: dict, session_id: str) -> None:
    """Regenerate a cleaned-up export artifact from the stored SVO2 recordings.

    Regenerate jobs never touch ``session.status`` -- they produce side
    artifacts (``classic_npz``: legacy full-frame float16 depth archive at
    ``{cam}_depth_full.npz``; ``full_mp4``: full-res left/right MP4s) of an
    already-graded session.  Failures are logged and surfaced through the
    progress hash before it expires.
    """
    artifact = job.get("artifact")
    regen_key = f"{REGENERATE_ACTIVE_KEY_PREFIX}{session_id}"
    cancel_key = f"{EXPORT_CANCEL_KEY_PREFIX}{session_id}"
    logger.info("Received regenerate job (%s) for session %s", artifact, session_id)

    try:
        from app.exporter import (
            ExportCancelledError,
            export_classic_depth_npz,
            export_full_mp4,
        )

        if artifact == "classic_npz":
            export_fn = export_classic_depth_npz
        elif artifact == "full_mp4":
            export_fn = export_full_mp4
        else:
            raise ValueError(f"Unknown regenerate artifact {artifact!r}")

        camera_config = resolve_camera_config(job)
        cam_keys = [k for k in ("on_axis_path", "off_axis_path") if job.get(k) and Path(job[k]).exists()]
        cam_total = len(cam_keys)
        if cam_total == 0:
            raise FileNotFoundError(
                f"Session {session_id} has no SVO2 recordings to regenerate from"
            )

        cancel_event = threading.Event()

        def _should_cancel() -> bool:
            return cancel_event.is_set() or bool(redis_client.exists(cancel_key))

        def _regenerate_camera(cam_idx: int, key: str) -> str:
            svo_path = job[key]
            cam_label = key.replace("_path", "")
            stage_key = f"regenerate_{cam_label}"
            logger.info("Regenerating %s from %s: %s", artifact, key, svo_path)
            _publish_progress(
                redis_client,
                session_id,
                stage=stage_key,
                current=0,
                total=1,
                detail=f"Opening {cam_label.replace('_', '-')} camera recording ({cam_idx + 1}/{cam_total})",
            )

            def on_regen_progress(frame: int, total: int, _ci=cam_idx, _ct=cam_total, _cl=cam_label) -> None:
                _publish_progress(
                    redis_client,
                    session_id,
                    stage=f"regenerate_{_cl}",
                    current=frame,
                    total=max(total, frame, 1),
                    detail=f"Regenerating {artifact} for {_cl.replace('_', '-')} camera ({_ci + 1}/{_ct})",
                )

            result = export_fn(
                svo_path,
                on_progress=on_regen_progress,
                should_cancel=_should_cancel,
                camera_config=camera_config,
            )
            _publish_progress(
                redis_client,
                session_id,
                stage=stage_key,
                current=max(result["frame_count"], 1),
                total=max(result["frame_count"], 1),
                detail=f"Finalized {cam_label.replace('_', '-')} {artifact}",
            )
            logger.info(
                "  Regenerated %s (%d frames) for %s", artifact, result["frame_count"], cam_label
            )
            return cam_label

        first_error: Exception | None = None
        with ThreadPoolExecutor(max_workers=cam_total, thread_name_prefix="regenerate") as executor:
            futures = [
                executor.submit(_regenerate_camera, cam_idx, key)
                for cam_idx, key in enumerate(cam_keys)
            ]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    cancel_event.set()
                    if first_error is None:
                        first_error = exc

        if first_error is not None:
            raise first_error

        _publish_progress(redis_client, session_id, stage="complete", current=1, total=1)
        redis_client.delete(cancel_key)
        clear_progress(redis_client, session_id)
        logger.info("Session %s: regeneration of %s complete", session_id, artifact)

    except ExportCancelledError as exc:
        redis_client.delete(cancel_key)
        clear_progress(redis_client, session_id)
        logger.info("Session %s regeneration cancelled: %s", session_id, exc)

    except Exception:
        tb = traceback.format_exc()
        logger.error("Session %s regeneration of %s FAILED:\n%s", session_id, artifact, tb)
        # Session status is left untouched; surface the failure via the
        # progress hash (readable until clear_progress's grace TTL expires).
        try:
            _publish_progress(
                redis_client,
                session_id,
                stage="failed",
                current=1,
                total=1,
                detail=f"Regeneration of {artifact} failed; see grader logs",
            )
        except Exception:
            logger.warning("Could not publish regenerate failure for %s", session_id, exc_info=True)
        clear_progress(redis_client, session_id)

    finally:
        try:
            redis_client.delete(regen_key)
        except Exception:
            logger.warning("Failed to clear regenerate marker for %s", session_id, exc_info=True)


if __name__ == "__main__":
    main()
