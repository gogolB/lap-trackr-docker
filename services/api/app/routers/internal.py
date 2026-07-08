"""Internal service-to-service endpoints for the cloud grading dispatcher.

The dispatcher runs cloud grading jobs and POSTs results (or failures) back
here. Every endpoint requires the shared ``X-Dispatch-Token`` header (see
``require_dispatch_token``) — user JWTs are deliberately not accepted.
"""

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import aiofiles
import redis.asyncio as aioredis
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import require_dispatch_token
from app.core.config import settings
from app.core.database import get_db
from app.core.redis import get_redis
from app.models.models import GradingResult, Session, SessionStatus
from app.schemas.schemas import DispatchFailureIn, DispatchResultsIn

router = APIRouter(
    prefix="/internal",
    tags=["internal"],
    dependencies=[Depends(require_dispatch_token)],
)
logger = logging.getLogger("api.internal")

JOB_PROGRESS_KEY_PREFIX = "job_progress:"
CLOUD_JOB_KEY_PREFIX = "cloud_job:"
# Matches the grader worker's PROGRESS_FINISHED_TTL: expire (rather than
# delete) the progress hash so the frontend can read the final state once.
PROGRESS_FINISHED_TTL = 60

# Session states that may legitimately receive (re-)graded results. A session
# still recording or exporting has no complete artifact bundle yet, so a
# result arriving then indicates a dispatcher bug.
_INGEST_ALLOWED_STATUSES = {
    SessionStatus.grading,
    SessionStatus.completed,
    SessionStatus.graded,
    SessionStatus.failed,
}


async def _get_session(session_id: UUID, db: AsyncSession) -> Session:
    result = await db.execute(select(Session).where(Session.id == session_id))
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    return session


async def _get_grading_result(
    session_id: UUID, db: AsyncSession
) -> GradingResult | None:
    result = await db.execute(
        select(GradingResult).where(GradingResult.session_id == session_id)
    )
    return result.scalar_one_or_none()


def _results_dir(session: Session) -> Path:
    """Resolve the session's results dir the same way the grader worker does."""
    if session.on_axis_path:
        return Path(session.on_axis_path).parent / "results"
    return Path(settings.DATA_DIR) / "results" / str(session.id)


async def _write_json(path: Path, data) -> None:
    async with aiofiles.open(path, "w") as f:
        await f.write(json.dumps(data, indent=2))
    logger.info("Wrote %s", path)


async def _clear_job_keys(r: aioredis.Redis, session_id: UUID) -> None:
    """Expire the progress hash (short grace TTL, like the workers) and drop
    the dispatcher's cloud-job hash if present."""
    await r.expire(f"{JOB_PROGRESS_KEY_PREFIX}{session_id}", PROGRESS_FINISHED_TTL)
    await r.delete(f"{CLOUD_JOB_KEY_PREFIX}{session_id}")


@router.get("/health")
async def internal_health():
    """Trivial endpoint so the dispatcher can verify its token at startup."""
    return {"ok": True}


@router.post("/sessions/{session_id}/results")
async def ingest_results(
    session_id: UUID,
    payload: DispatchResultsIn,
    db: AsyncSession = Depends(get_db),
    r: aioredis.Redis = Depends(get_redis),
):
    """Persist grading results POSTed by the dispatcher.

    Mirrors the grader worker's ``save_results``: upserts the grading_results
    row, writes ``metrics.json``/``poses.json`` under the session's results
    dir (so the existing /results endpoints serve them), marks the session
    graded, and clears the job's Redis keys.
    """
    session = await _get_session(session_id, db)

    if session.status not in _INGEST_ALLOWED_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Session is {session.status.value}; cannot accept results",
        )

    existing = await _get_grading_result(session_id, db)

    # Precedence guard: authoritative cloud results are never overwritten by
    # degraded ones. Any incoming cloud_full result overwrites anything.
    if (
        existing is not None
        and existing.grading_mode == "cloud_full"
        and existing.error is None
        and payload.grading_mode != "cloud_full"
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Authoritative cloud_full results already exist; "
                f"refusing to overwrite with {payload.grading_mode}"
            ),
        )

    now = datetime.now(timezone.utc)
    metrics = payload.metrics
    values = {
        "workspace_volume": metrics.get("workspace_volume"),
        "avg_speed": metrics.get("avg_speed"),
        "max_jerk": metrics.get("max_jerk"),
        "path_length": metrics.get("path_length"),
        "economy_of_motion": metrics.get("economy_of_motion"),
        "total_time": metrics.get("total_time"),
        "completed_at": now,
        "error": None,
        "warnings": payload.warnings or None,
        "grading_mode": payload.grading_mode,
    }

    if existing is not None:
        for field, value in values.items():
            setattr(existing, field, value)
    else:
        db.add(GradingResult(id=uuid.uuid4(), session_id=session.id, **values))

    session.status = SessionStatus.graded

    # Write the JSON files the local pipeline produces so the existing
    # /results/{id}/metrics and /results/{id}/poses endpoints serve them.
    results_dir = _results_dir(session)
    results_dir.mkdir(parents=True, exist_ok=True)
    await _write_json(results_dir / "metrics.json", payload.metrics)
    await _write_json(results_dir / "poses.json", payload.poses)

    await db.commit()
    await _clear_job_keys(r, session_id)

    logger.info(
        "Session %s: ingested %s results (%d poses)",
        session_id,
        payload.grading_mode,
        len(payload.poses),
    )
    return {"ok": True}


@router.post("/sessions/{session_id}/failure")
async def ingest_failure(
    session_id: UUID,
    payload: DispatchFailureIn,
    db: AsyncSession = Depends(get_db),
    r: aioredis.Redis = Depends(get_redis),
):
    """Record a cloud grading failure, mirroring the worker's ``save_error``.

    A failed re-grade must not clobber good results: if a successful
    GradingResult already exists, the failure is logged and ignored.
    """
    session = await _get_session(session_id, db)
    existing = await _get_grading_result(session_id, db)

    if existing is not None and existing.error is None and existing.completed_at is not None:
        logger.warning(
            "Session %s: ignoring %s failure (successful results already exist): %s",
            session_id,
            payload.grading_mode,
            payload.error,
        )
        return {"ignored": True}

    now = datetime.now(timezone.utc)
    if existing is not None:
        existing.error = payload.error
        existing.completed_at = now
        existing.grading_mode = payload.grading_mode
    else:
        db.add(
            GradingResult(
                id=uuid.uuid4(),
                session_id=session.id,
                error=payload.error,
                completed_at=now,
                grading_mode=payload.grading_mode,
            )
        )

    session.status = SessionStatus.failed

    await db.commit()
    await _clear_job_keys(r, session_id)

    logger.info("Session %s: recorded %s failure", session_id, payload.grading_mode)
    return {"ok": True}
