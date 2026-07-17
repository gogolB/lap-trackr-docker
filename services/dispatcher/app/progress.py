"""Job-progress publishing to Redis for the frontend progress panel.

This is a dependency-light reimplementation of the grader's
``app/progress.py`` publisher: the hash key and field format must match
exactly because the API/frontend read the same ``job_progress:{session_id}``
hash regardless of whether a job graded locally or in the cloud.
"""

from __future__ import annotations

import json
import time

import redis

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
) -> None:
    """Write job progress to a Redis hash for the API to read.

    Field-for-field identical to the grader worker's publisher (top-level
    stage/current/total/percent/detail plus a JSON ``stage__{stage}`` payload
    that preserves per-stage start times).
    """
    key = f"{PROGRESS_KEY_PREFIX}{session_id}"
    now = time.time()
    pct = round(current / total * 100, 1) if total > 0 else 0
    stage_field = f"{STAGE_FIELD_PREFIX}{stage}"
    stage_status = "completed" if total > 0 and current >= total else "running"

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
    """Expire the progress hash shortly after a job finishes (success or failure)."""
    redis_client.expire(f"{PROGRESS_KEY_PREFIX}{session_id}", PROGRESS_FINISHED_TTL)
