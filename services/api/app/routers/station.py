"""Station endpoints for the Elgato Stream Deck daemon.

The deck at the bench acts as the "station user" -- whoever most recently
logged into the web UI (recorded in Redis by POST /auth/login). Every
endpoint requires the shared ``X-Station-Token`` header (see
``require_station_token``) and executes AS the station user server-side, so
the deck daemon never holds user passwords or JWTs.

All actions delegate to the same shared logic as the user-facing /sessions
endpoints (``start_recording_for_user`` / ``stop_recording_session`` /
``enqueue_grading_session`` / ``retry_failed_session``), so status guards and
409 details stay identical between the web UI and the deck.
"""

import json
import logging
from uuid import UUID

import redis.asyncio as redis
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.auth import require_station_token
from app.core.config import settings
from app.core.database import get_db
from app.core.redis import get_redis
from app.models.models import Session, SessionStatus, User
from app.routers.auth import STATION_USER_KEY
from app.routers.sessions import (
    enqueue_grading_session,
    read_job_progress,
    retry_failed_session,
    start_recording_for_user,
    stop_recording_session,
)
from app.routers.system import read_disk_usage
from app.schemas.schemas import SessionOut, SessionStartRequest

router = APIRouter(
    prefix="/station",
    tags=["station"],
    dependencies=[Depends(require_station_token)],
)
logger = logging.getLogger("api.station")

# Non-terminal statuses: the station user's most recent session in one of
# these is their "active" session (at most one exists in normal operation).
_ACTIVE_STATUSES = (
    SessionStatus.recording,
    SessionStatus.exporting,
    SessionStatus.awaiting_init,
    SessionStatus.grading,
)


async def _get_station_user(r: redis.Redis, db: AsyncSession) -> User | None:
    """Resolve the station user from Redis, or None if unset/stale."""
    raw = await r.get(STATION_USER_KEY)
    if not raw:
        return None
    try:
        user_id = UUID(json.loads(raw)["user_id"])
    except (TypeError, ValueError, KeyError, json.JSONDecodeError):
        logger.warning("Malformed %s value in Redis: %r", STATION_USER_KEY, raw[:200])
        return None
    result = await db.execute(select(User).where(User.id == user_id))
    return result.scalar_one_or_none()


async def _require_station_user(r: redis.Redis, db: AsyncSession) -> User:
    user = await _get_station_user(r, db)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No station user: log into the web UI at this bench first",
        )
    return user


async def _latest_session_with_status(
    db: AsyncSession,
    user: User,
    statuses: tuple[SessionStatus, ...],
    for_update: bool = False,
) -> Session | None:
    """The station user's most recent session in one of ``statuses``."""
    query = (
        select(Session)
        .where(Session.user_id == user.id, Session.status.in_(statuses))
        .order_by(Session.created_at.desc())
        .limit(1)
    )
    if for_update:
        query = query.with_for_update()
    result = await db.execute(query)
    return result.scalar_one_or_none()


def _session_summary(session: Session) -> dict:
    return {
        "id": str(session.id),
        "name": session.name,
        "status": session.status.value,
        "started_at": session.started_at.isoformat() if session.started_at else None,
    }


@router.get("/status")
async def station_status(
    db: AsyncSession = Depends(get_db),
    r: redis.Redis = Depends(get_redis),
):
    """Everything the deck needs to render its pages, in one call."""
    station_user = await _get_station_user(r, db)

    active_session = None
    last_session = None
    progress = None
    latest_result = None

    if station_user is not None:
        active = await _latest_session_with_status(db, station_user, _ACTIVE_STATUSES)
        if active is not None:
            active_session = _session_summary(active)
            if active.status in (SessionStatus.exporting, SessionStatus.grading):
                job_progress = await read_job_progress(r, active.id)
                if job_progress is not None:
                    progress = {
                        "stage": job_progress["stage"],
                        "percent": job_progress["percent"],
                        "detail": job_progress["detail"],
                    }

        # Most recent session in ANY status: lets the deck offer GRADE after
        # a completed export or RETRY after a failure (terminal states are
        # not covered by active_session above).
        result = await db.execute(
            select(Session)
            .where(Session.user_id == station_user.id)
            .order_by(Session.created_at.desc())
            .limit(1)
        )
        last = result.scalar_one_or_none()
        if last is not None:
            last_session = _session_summary(last)

        result = await db.execute(
            select(Session)
            .options(selectinload(Session.grading_result))
            .where(
                Session.user_id == station_user.id,
                Session.status == SessionStatus.graded,
            )
            .order_by(Session.created_at.desc())
            .limit(1)
        )
        graded = result.scalar_one_or_none()
        if graded is not None and graded.grading_result is not None:
            latest_result = {
                "session_id": str(graded.id),
                "grading_mode": graded.grading_result.grading_mode,
                "total_time": graded.grading_result.total_time,
            }

    return {
        "station_user": (
            {"id": str(station_user.id), "username": station_user.username}
            if station_user is not None
            else None
        ),
        "active_session": active_session,
        "last_session": last_session,
        "progress": progress,
        "latest_result": latest_result,
        "disk": await read_disk_usage(),
        "cloud_grading": settings.CLOUD_GRADING,
    }


@router.post(
    "/record/start", response_model=SessionOut, status_code=status.HTTP_201_CREATED
)
async def station_record_start(
    body: SessionStartRequest = SessionStartRequest(),
    db: AsyncSession = Depends(get_db),
    r: redis.Redis = Depends(get_redis),
):
    """Create and start a recording session for the station user."""
    user = await _require_station_user(r, db)
    active = await _latest_session_with_status(db, user, _ACTIVE_STATUSES)
    if active is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Station user already has an active session "
                f"(status: {active.status.value})"
            ),
        )
    return await start_recording_for_user(user, body.name, db)


@router.post("/record/stop", response_model=SessionOut)
async def station_record_stop(
    db: AsyncSession = Depends(get_db),
    r: redis.Redis = Depends(get_redis),
):
    """Stop the station user's active recording."""
    user = await _require_station_user(r, db)
    session = await _latest_session_with_status(
        db, user, (SessionStatus.recording,), for_update=True
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Station user has no active recording",
        )
    session = await stop_recording_session(session, db, r)
    session.owner_username = user.username
    return session


@router.post("/grade", response_model=SessionOut)
async def station_grade(
    db: AsyncSession = Depends(get_db),
    r: redis.Redis = Depends(get_redis),
):
    """Queue grading for the station user's most recent completed/graded session."""
    user = await _require_station_user(r, db)
    session = await _latest_session_with_status(
        db, user, (SessionStatus.completed, SessionStatus.graded), for_update=True
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Station user has no completed session to grade",
        )
    session = await enqueue_grading_session(session, db, r)
    session.owner_username = user.username
    return session


@router.post("/retry", response_model=SessionOut)
async def station_retry(
    db: AsyncSession = Depends(get_db),
    r: redis.Redis = Depends(get_redis),
):
    """Retry the station user's most recent failed/export_failed session."""
    user = await _require_station_user(r, db)
    session = await _latest_session_with_status(
        db, user, (SessionStatus.failed, SessionStatus.export_failed), for_update=True
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Station user has no failed session to retry",
        )
    session = await retry_failed_session(session, db, r)
    session.owner_username = user.username
    return session
