"""Main worker loop -- polls Redis for grading jobs and runs the pipeline."""

from __future__ import annotations

import json
import logging
import signal
import sys
import traceback
from pathlib import Path

import redis

from app.config import CLEANUP_AFTER_GRADE, GRADING_MODE_LABEL, REDIS_URL
from app.db import save_error, save_results, update_session_status
from app.pipeline import grade, run_pipeline
from app.progress import clear_progress, publish_progress, resolve_camera_config
from app.retention import cleanup_after_grade

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("grader.worker")

QUEUE_KEY = "grading_jobs"
PROCESSING_KEY = f"{QUEUE_KEY}:processing"


_shutdown = False


def _handle_signal(signum, frame):
    global _shutdown
    _shutdown = True
    logger.info("Received signal %s, will exit after current job", signum)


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
        logger.warning("Requeued in-flight job from previous run: %s", raw[:200])
    if requeued:
        logger.info("Requeued %d job(s) from '%s' back onto '%s'", requeued, PROCESSING_KEY, QUEUE_KEY)


def _run_post_grade_cleanup(session_id: str, job: dict) -> None:
    """Delete regenerable full-res artifacts after a successful grade.

    Best-effort: a cleanup failure must never fail an already-graded session.
    """
    svo_path = job.get("on_axis_path") or job.get("off_axis_path")
    if not svo_path:
        return
    try:
        summary = cleanup_after_grade(Path(svo_path).parent)
        logger.info(
            "Session %s: post-grade cleanup freed %.1f MB (deleted=%s, kept=%s)",
            session_id,
            summary["freed_bytes"] / 1e6,
            summary["deleted"],
            summary["kept"],
        )
    except Exception:
        logger.warning("Session %s: post-grade cleanup failed", session_id, exc_info=True)


def main() -> None:
    """Block on the Redis queue and process grading jobs forever."""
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
            try:
                job: dict = json.loads(raw)
                session_id: str = job["session_id"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                logger.error("Malformed job message, skipping: %s (raw=%r)", exc, raw[:200] if raw else raw)
                continue

            if not job.get("on_axis_path") and not job.get("off_axis_path"):
                logger.error("Job for session %s missing both on_axis_path and off_axis_path, skipping", session_id)
                continue

            logger.info("Received job for session %s", session_id)

            try:
                update_session_status(session_id, "grading")
                logger.info("Session %s: status -> grading", session_id)
                job["camera_config"] = resolve_camera_config(job)

                def on_progress(stage: str, current: int, total: int, detail: str = "") -> None:
                    publish_progress(redis_client, session_id, stage, current, total, detail)

                results = grade(job, on_progress=on_progress)

                publish_progress(redis_client, session_id, "complete", 1, 1)
                save_results(session_id, results, grading_mode=GRADING_MODE_LABEL)
                update_session_status(session_id, "graded")
                if CLEANUP_AFTER_GRADE:
                    if GRADING_MODE_LABEL == "local_degraded":
                        # A degraded preview is not the authoritative grade;
                        # keep the exported artifacts so the cloud pipeline
                        # (or a re-grade) can still consume them.
                        logger.info(
                            "Session %s: skipping post-grade cleanup for degraded preview",
                            session_id,
                        )
                    else:
                        _run_post_grade_cleanup(session_id, job)
                clear_progress(redis_client, session_id)
                logger.info("Session %s: grading complete", session_id)

            except Exception:
                tb = traceback.format_exc()
                logger.error("Session %s FAILED:\n%s", session_id, tb)
                try:
                    update_session_status(session_id, "failed")
                    save_error(session_id, tb)
                except Exception:
                    logger.error(
                        "Could not persist failure for %s:\n%s",
                        session_id,
                        traceback.format_exc(),
                    )
                clear_progress(redis_client, session_id)
        finally:
            # Job handled (success or failure) -- drop it from the in-flight list.
            redis_client.lrem(PROCESSING_KEY, 1, raw)


if __name__ == "__main__":
    main()
