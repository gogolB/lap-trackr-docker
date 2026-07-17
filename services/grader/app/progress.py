"""Shared job-progress publishing and camera-config resolution for workers."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from pathlib import Path

import redis

from app.camera_transform import load_camera_config_from_session_dir
from app.db import get_camera_config

PROGRESS_KEY_PREFIX = "job_progress:"
STAGE_FIELD_PREFIX = "stage__"
PROGRESS_TTL = 3600  # 1 hour
PROGRESS_FINISHED_TTL = 60  # grace period for the API to read final state


def publish_progress(
    redis_client: redis.Redis,
    session_id: str,
    stage: str,
    current: int,
    total: int,
    detail: str = "",
    lock: threading.Lock | None = None,
) -> None:
    """Write job progress to a Redis hash for the API to read.

    Pass a ``lock`` when multiple threads publish for the same session so the
    read-modify-write of the per-stage payload stays consistent.
    """
    key = f"{PROGRESS_KEY_PREFIX}{session_id}"
    now = time.time()
    pct = round(current / total * 100, 1) if total > 0 else 0
    stage_field = f"{STAGE_FIELD_PREFIX}{stage}"
    stage_status = "completed" if total > 0 and current >= total else "running"

    with lock if lock is not None else contextlib.nullcontext():
        raw_stage_data = redis_client.hget(key, stage_field)
        stage_started_at = now
        if raw_stage_data:
            try:
                parsed = json.loads(raw_stage_data)
                if current > 0 and parsed.get("started_at") is not None:
                    stage_started_at = float(parsed["started_at"])
            except (TypeError, ValueError, json.JSONDecodeError):
                stage_started_at = now

        stage_payload = json.dumps(
            {
                "stage": stage,
                "current": current,
                "total": total,
                "percent": pct,
                "detail": detail,
                "status": stage_status,
                "updated_at": now,
                "started_at": stage_started_at,
            }
        )

        redis_client.hset(
            key,
            mapping={
                "stage": stage,
                "current": str(current),
                "total": str(total),
                "percent": str(pct),
                "detail": detail,
                "updated_at": str(now),
                "stage_started_at": str(stage_started_at),
                stage_field: stage_payload,
            },
        )
        redis_client.expire(key, PROGRESS_TTL)


def clear_progress(redis_client: redis.Redis, session_id: str) -> None:
    """Expire the progress hash shortly after a job finishes (success or failure).

    A short TTL (instead of an immediate delete) lets the API read the final
    state one last time without leaving the key around for the full hour.
    """
    redis_client.expire(f"{PROGRESS_KEY_PREFIX}{session_id}", PROGRESS_FINISHED_TTL)


def resolve_camera_config(job: dict) -> dict | None:
    """Resolve the camera config for a job: inline dict > session dir > DB."""
    if isinstance(job.get("camera_config"), dict):
        return job["camera_config"]
    path = job.get("on_axis_path") or job.get("off_axis_path")
    if path:
        config = load_camera_config_from_session_dir(Path(path).parent)
        if config is not None:
            return config
    return get_camera_config()
