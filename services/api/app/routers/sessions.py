import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from uuid import UUID

import httpx
import redis.asyncio as redis
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.auth import (
    get_current_user,
    get_current_user_optional,
    is_instructor,
    readable_session_clauses,
)
from app.core.config import settings
from app.core.database import get_db
from app.core.redis import get_redis
from app.core.signing import (
    SIGNED_URL_TTL_SECONDS,
    sign_download,
    verify_download_signature,
)
from app.models.models import CameraConfig, Session, SessionStatus, User
from app.routers import camera_config
from app.schemas.schemas import (
    SessionDetailOut,
    SessionOut,
    SessionRegenerateRequest,
    SessionStartRequest,
)

router = APIRouter(prefix="/sessions", tags=["sessions"])
logger = logging.getLogger("api.sessions")
JOB_PROGRESS_KEY_PREFIX = "job_progress:"
EXPORT_CANCEL_KEY_PREFIX = "export_cancel:"
REGENERATE_ACTIVE_KEY_PREFIX = "regenerate_active:"
REGENERATE_ACTIVE_TTL_SECONDS = 7200  # self-heals a crashed regenerate worker
STAGE_FIELD_PREFIX = "stage__"

# Downloadable session artifacts: relative path (POSIX) -> kind.  Anything
# not matching one of these patterns is never listed or served.
_ARTIFACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(on|off)_axis\.svo2$"), "svo2"),
    (re.compile(r"^(on|off)_axis_proxy\.mp4$"), "proxy"),
    (re.compile(r"^(on|off)_axis_(left|right)\.mp4$"), "full_mp4"),
    (re.compile(r"^(on|off)_axis_depth\.npz$"), "depth"),
    (re.compile(r"^(on|off)_axis_depth_full\.npz$"), "depth_full"),
    (re.compile(r"^results/[A-Za-z0-9_\-.]+\.(json|mp4)$"), "results"),
]


def _session_dir(session: Session) -> Path | None:
    if not session.on_axis_path:
        return None
    return Path(session.on_axis_path).parent


def _artifact_kind(rel_name: str) -> str | None:
    """Map an allowlisted artifact filename to its kind, or None if unknown."""
    for pattern, kind in _ARTIFACT_PATTERNS:
        if pattern.match(rel_name):
            return kind
    return None


async def _get_session_for_download(
    db: AsyncSession,
    session_id: UUID,
    current_user: User | None,
    scope: str,
    expires: int | None,
    sig: str | None,
) -> Session:
    """Authorize a download via normal auth OR a valid unexpired signature."""
    if current_user is not None:
        result = await db.execute(
            select(Session).where(*readable_session_clauses(session_id, current_user))
        )
    elif verify_download_signature(str(session_id), scope, expires, sig):
        result = await db.execute(select(Session).where(Session.id == session_id))
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    return session


def _resolve_session_dir(session: Session) -> Path:
    """Resolve the session directory on disk, enforcing the per-user prefix."""
    if not session.on_axis_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No session files found"
        )
    session_dir = Path(session.on_axis_path).parent.resolve()
    allowed_prefix = Path(settings.DATA_DIR).resolve() / "users" / str(session.user_id)
    if not str(session_dir).startswith(str(allowed_prefix)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied",
        )
    if not session_dir.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session directory not found on disk",
        )
    return session_dir


def _resolve_artifact_path(session_dir: Path, filename: str) -> Path:
    """Resolve an allowlisted artifact strictly inside the session directory."""
    if _artifact_kind(filename) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Unknown artifact"
        )
    file_path = (session_dir / filename).resolve()
    if session_dir not in file_path.parents:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Access denied"
        )
    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found on disk"
        )
    return file_path


def _scan_artifacts(session_dir: Path) -> list[dict]:
    """List allowlisted downloadable files (top level plus results/)."""
    candidates = sorted(session_dir.glob("*")) + sorted(
        (session_dir / "results").glob("*")
    )
    entries: list[dict] = []
    for file_path in candidates:
        if not file_path.is_file() or file_path.is_symlink():
            continue
        rel_name = file_path.relative_to(session_dir).as_posix()
        kind = _artifact_kind(rel_name)
        if kind is None:
            continue
        entries.append(
            {
                "filename": rel_name,
                "size_bytes": file_path.stat().st_size,
                "kind": kind,
            }
        )
    return entries


def _signed_download_payload(session_id: UUID, scope: str, path: str, query: str = "") -> dict:
    """Build the ``{"url", "expires_at"}`` response for a signed download URL."""
    expires = int(time.time()) + SIGNED_URL_TTL_SECONDS
    sig = sign_download(str(session_id), scope, expires)
    url = f"{settings.PUBLIC_API_PREFIX}{path}?{query}expires={expires}&sig={sig}"
    return {
        "url": url,
        "expires_at": datetime.fromtimestamp(expires, tz=timezone.utc).isoformat(),
    }


def _serialize_camera_config(config: CameraConfig | None) -> dict:
    if config is None:
        return {
            "on_axis_serial": "",
            "off_axis_serial": "",
            "on_axis_swap_eyes": False,
            "off_axis_swap_eyes": False,
            "on_axis_rotation": 0,
            "off_axis_rotation": 0,
            "on_axis_flip_h": False,
            "on_axis_flip_v": False,
            "off_axis_flip_h": False,
            "off_axis_flip_v": False,
            "camera_fps": 60,
            "on_axis_whitebalance_auto": True,
            "off_axis_whitebalance_auto": True,
            "on_axis_whitebalance_temperature": 4600,
            "off_axis_whitebalance_temperature": 4600,
        }

    return {
        "on_axis_serial": config.on_axis_serial,
        "off_axis_serial": config.off_axis_serial,
        "on_axis_swap_eyes": config.on_axis_swap_eyes,
        "off_axis_swap_eyes": config.off_axis_swap_eyes,
        "on_axis_rotation": config.on_axis_rotation,
        "off_axis_rotation": config.off_axis_rotation,
        "on_axis_flip_h": config.on_axis_flip_h,
        "on_axis_flip_v": config.on_axis_flip_v,
        "off_axis_flip_h": config.off_axis_flip_h,
        "off_axis_flip_v": config.off_axis_flip_v,
        "camera_fps": config.camera_fps,
        "on_axis_whitebalance_auto": config.on_axis_whitebalance_auto,
        "off_axis_whitebalance_auto": config.off_axis_whitebalance_auto,
        "on_axis_whitebalance_temperature": config.on_axis_whitebalance_temperature,
        "off_axis_whitebalance_temperature": config.off_axis_whitebalance_temperature,
    }


def _grading_queues() -> list[str]:
    """Queues a grading job is pushed onto.

    * CLOUD_GRADING off: the local grader only (current default).
    * CLOUD_GRADING on: the cloud dispatcher's queue; with LOCAL_PREVIEW also
      on, the local grader too, so the degraded v1 pipeline produces an
      instant preview that the authoritative cloud_full result replaces.
    """
    if not settings.CLOUD_GRADING:
        return ["grading_jobs"]
    queues = ["cloud_grading_jobs"]
    if settings.LOCAL_PREVIEW:
        queues.append("grading_jobs")
    return queues


def _build_grading_job(session: Session) -> str:
    calibration_path = None
    stereo_calibration_path = None
    tip_init_path = None

    session_dir = _session_dir(session)
    if session_dir:
        calib_file = session_dir / "calibration_on_axis.json"
        if calib_file.exists():
            calibration_path = str(calib_file)
        stereo_file = session_dir / "stereo_calibration.json"
        if stereo_file.exists():
            stereo_calibration_path = str(stereo_file)
        tip_file = session_dir / "tip_init.json"
        if tip_file.exists():
            tip_init_path = str(tip_file)

    return json.dumps(
        {
            "session_id": str(session.id),
            "on_axis_path": session.on_axis_path,
            "off_axis_path": session.off_axis_path,
            "calibration_path": calibration_path,
            "stereo_calibration_path": stereo_calibration_path,
            "tip_init_path": tip_init_path,
        }
    )


def _derive_post_export_status(session: Session) -> SessionStatus:
    session_dir = _session_dir(session)
    if session_dir and (session_dir / "tip_init.json").exists():
        return SessionStatus.completed

    return SessionStatus.awaiting_init


def _build_export_job(
    session: Session,
    post_export_status: SessionStatus | None = None,
    reset_tip_init: bool = False,
) -> str:
    target_status = post_export_status or _derive_post_export_status(session)
    return json.dumps(
        {
            "session_id": str(session.id),
            "on_axis_path": session.on_axis_path,
            "off_axis_path": session.off_axis_path,
            "post_export_status": target_status.value,
            "reset_tip_init": reset_tip_init,
        }
    )


@router.get("/", response_model=list[SessionOut])
async def list_sessions(
    user_id: UUID | None = Query(
        None, description="Instructor only: list another user's sessions"
    ),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
):
    target_user_id = user_id if user_id is not None else current_user.id
    if target_user_id != current_user.id and not is_instructor(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Instructor role required",
        )
    result = await db.execute(
        select(Session, User.username)
        .join(User, Session.user_id == User.id)
        .where(Session.user_id == target_user_id)
        .order_by(Session.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    sessions = []
    for session, username in result.all():
        session.owner_username = username
        sessions.append(session)
    return sessions


@router.get("/{session_id}", response_model=SessionDetailOut)
async def get_session(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Session)
        .options(selectinload(Session.grading_result), selectinload(Session.user))
        .where(*readable_session_clauses(session_id, current_user))
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    session.owner_username = session.user.username
    return session


async def start_recording_for_user(
    user: User, name: str, db: AsyncSession
) -> Session:
    """Create a session for ``user`` and start the cameras recording into it.

    Shared by POST /sessions/start (the logged-in web user) and
    POST /station/record/start (the Stream Deck acting as the station user)
    so both paths stay identical.
    """
    now = datetime.now(timezone.utc)
    timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
    session_dir = str(
        Path(settings.DATA_DIR) / "users" / str(user.id) / timestamp
    )

    # Generate default name if not provided
    session_name = name.strip() if name else ""
    if not session_name:
        session_name = f"Session {now.strftime('%b %d, %Y %I:%M %p')}"

    try:
        await camera_config.push_saved_camera_config(db)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Camera config apply failed before recording")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to apply saved camera config: {exc}",
        )

    session = Session(
        user_id=user.id,
        name=session_name,
        started_at=now,
        status=SessionStatus.recording,
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)

    # Create the session directory on disk
    await asyncio.to_thread(Path(session_dir).mkdir, parents=True, exist_ok=True)

    # Copy global default calibrations into session dir
    for cam in ("on_axis", "off_axis"):
        default_path = Path(settings.CALIBRATION_DIR) / "default" / f"{cam}.json"
        if default_path.exists():
            dest = Path(session_dir) / f"calibration_{cam}.json"
            await asyncio.to_thread(shutil.copy2, str(default_path), str(dest))
            logger.info("Copied default calibration for %s into session dir", cam)

    # Copy stereo calibration if available
    stereo_path = Path(settings.CALIBRATION_DIR) / "default" / "stereo_calibration.json"
    if stereo_path.exists():
        dest = Path(session_dir) / "stereo_calibration.json"
        await asyncio.to_thread(shutil.copy2, str(stereo_path), str(dest))
        logger.info("Copied stereo calibration into session dir")

    # Write session_metadata.json
    config_result = await db.execute(select(CameraConfig).where(CameraConfig.id == 1))
    active_camera_config = config_result.scalar_one_or_none()
    metadata = {
        "session_id": str(session.id),
        "user_id": str(user.id),
        "started_at": now.isoformat(),
        "cameras": {},
        "camera_config": _serialize_camera_config(active_camera_config),
        "zed_sdk_version": "unknown",
        "software_version": "1.0.0",
    }
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            info_resp = await client.get(f"{settings.CAMERA_SERVICE_URL}/camera-info")
            if info_resp.status_code == 200:
                cam_info = info_resp.json()
                metadata["cameras"] = cam_info.get("cameras", {})
                metadata["zed_sdk_version"] = cam_info.get("zed_sdk_version", "unknown")
    except Exception as exc:
        logger.warning("Could not fetch camera info for metadata: %s", exc)

    metadata_json = json.dumps(metadata, indent=2)
    await asyncio.to_thread(
        (Path(session_dir) / "session_metadata.json").write_text, metadata_json
    )

    # Call the camera service to start recording
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{settings.CAMERA_SERVICE_URL}/record/start",
                json={"session_dir": session_dir},
            )
            resp.raise_for_status()
            camera_data = resp.json()

        session.on_axis_path = camera_data.get("on_axis_path")
        session.off_axis_path = camera_data.get("off_axis_path")
        await db.commit()
        await db.refresh(session)

    except Exception as exc:
        logger.exception("Camera start failed")
        session.status = SessionStatus.failed
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Camera start failed",
        )

    session.owner_username = user.username
    return session


@router.post("/start", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
async def start_session(
    body: SessionStartRequest = SessionStartRequest(),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await start_recording_for_user(current_user, body.name, db)


async def stop_recording_session(
    session: Session, db: AsyncSession, r: redis.Redis
) -> Session:
    """Stop the cameras and queue the export job for a recording session.

    Caller must hold the session row locked (``with_for_update``). Shared by
    POST /sessions/{id}/stop and POST /station/record/stop; the status guard
    lives here so both paths stay identical.
    """
    if session.status != SessionStatus.recording:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Session is not recording (current status: {session.status.value})",
        )

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(f"{settings.CAMERA_SERVICE_URL}/record/stop")
            resp.raise_for_status()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to contact camera service to stop recording",
        )

    now = datetime.now(timezone.utc)
    session.stopped_at = now
    session.job_started_at = now
    session.status = SessionStatus.exporting
    await db.commit()

    # Queue export job (SVO2 → MP4 + NPZ)
    export_job = _build_export_job(session, SessionStatus.awaiting_init)
    try:
        await r.lpush("export_jobs", export_job)
    except Exception:
        logger.warning("Failed to enqueue export job, setting status to export_failed")
        session.status = SessionStatus.export_failed
        await db.commit()

    await db.refresh(session)
    return session


@router.post("/{session_id}/stop", response_model=SessionOut)
async def stop_session(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    r: redis.Redis = Depends(get_redis),
):
    result = await db.execute(
        select(Session).where(
            Session.id == session_id, Session.user_id == current_user.id
        ).with_for_update()
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    session = await stop_recording_session(session, db, r)
    session.owner_username = current_user.username
    return session


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Session).where(
            Session.id == session_id, Session.user_id == current_user.id
        ).with_for_update()
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )

    if session.status in (SessionStatus.recording, SessionStatus.exporting, SessionStatus.grading):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot delete session while status is '{session.status.value}'",
        )

    # Remove session files from disk
    if session.on_axis_path:
        session_dir = str(Path(session.on_axis_path).parent)
        if Path(session_dir).exists():
            await asyncio.to_thread(shutil.rmtree, session_dir, ignore_errors=True)

    await db.delete(session)
    await db.commit()


async def _reject_if_regenerating(r: redis.Redis, session_id: UUID) -> None:
    """Regenerate jobs read the SVO2s and write MP4s; block conflicting jobs."""
    if await r.exists(f"{REGENERATE_ACTIVE_KEY_PREFIX}{session_id}"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An artifact regeneration is in progress for this session",
        )


async def enqueue_grading_session(
    session: Session, db: AsyncSession, r: redis.Redis
) -> Session:
    """Queue a grading job for a completed (or already graded) session.

    Caller must hold the session row locked (``with_for_update``). Shared by
    POST /sessions/{id}/grade and POST /station/grade; the status guard lives
    here so both paths stay identical.
    """
    if session.status not in (SessionStatus.completed, SessionStatus.graded):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Session must be completed or graded before grading "
                f"(current status: {session.status.value})"
            ),
        )
    await _reject_if_regenerating(r, session.id)

    job_payload = _build_grading_job(session)

    session.status = SessionStatus.grading
    session.job_started_at = datetime.now(timezone.utc)
    await db.commit()

    try:
        await r.delete(f"{JOB_PROGRESS_KEY_PREFIX}{session.id}")
        for queue_name in _grading_queues():
            await r.lpush(queue_name, job_payload)
    except Exception:
        logger.warning("Failed to enqueue grading job, setting status to failed")
        session.status = SessionStatus.failed
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to enqueue grading job",
        )

    await db.refresh(session)
    return session


@router.post("/{session_id}/grade", response_model=SessionOut)
async def grade_session(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    r: redis.Redis = Depends(get_redis),
):
    result = await db.execute(
        select(Session).where(
            Session.id == session_id, Session.user_id == current_user.id
        ).with_for_update()
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    session = await enqueue_grading_session(session, db, r)
    session.owner_username = current_user.username
    return session


@router.post("/{session_id}/re-export", response_model=SessionOut)
async def re_export_session(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    r: redis.Redis = Depends(get_redis),
):
    """Re-queue export for an existing session, cancelling an active export if needed."""
    result = await db.execute(
        select(Session).where(
            Session.id == session_id, Session.user_id == current_user.id
        ).with_for_update()
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    if session.status in (SessionStatus.recording, SessionStatus.grading):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot re-export while status is '{session.status.value}'",
        )
    if not session.on_axis_path and not session.off_axis_path:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Session does not have any recorded camera files",
        )
    await _reject_if_regenerating(r, session_id)

    was_exporting = session.status == SessionStatus.exporting
    export_job = _build_export_job(
        session,
        post_export_status=SessionStatus.awaiting_init,
        reset_tip_init=True,
    )

    session.status = SessionStatus.exporting
    session.job_started_at = datetime.now(timezone.utc)
    await db.commit()

    try:
        progress_key = f"{JOB_PROGRESS_KEY_PREFIX}{session.id}"
        cancel_key = f"{EXPORT_CANCEL_KEY_PREFIX}{session.id}"
        if was_exporting:
            await r.set(cancel_key, "1", ex=3600)
        else:
            await r.delete(cancel_key)
        await r.delete(progress_key)
        await r.lpush("export_jobs", export_job)
    except Exception:
        logger.warning("Failed to enqueue export job, setting status to export_failed")
        session.status = SessionStatus.export_failed
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to enqueue export job",
        )

    await db.refresh(session)
    session.owner_username = current_user.username
    return session


async def retry_failed_session(
    session: Session, db: AsyncSession, r: redis.Redis
) -> Session:
    """Retry a failed or export_failed session by re-queuing the appropriate job.

    Caller must hold the session row locked (``with_for_update``). Shared by
    POST /sessions/{id}/retry and POST /station/retry; the status guard lives
    here so both paths stay identical.
    """
    if session.status not in (SessionStatus.failed, SessionStatus.export_failed):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Only failed or export_failed sessions can be retried (current status: {session.status.value})",
        )
    await _reject_if_regenerating(r, session.id)

    original_status = session.status
    if original_status == SessionStatus.export_failed:
        session_dir = _session_dir(session)
        reset_tip_init = bool(
            session_dir and (session_dir / "tip_init.json").exists()
        )
        job_queues = ["export_jobs"]
        job_payload = _build_export_job(
            session,
            post_export_status=SessionStatus.awaiting_init,
            reset_tip_init=reset_tip_init,
        )
        session.status = SessionStatus.exporting
    else:
        job_queues = _grading_queues()
        job_payload = _build_grading_job(session)
        session.status = SessionStatus.grading
    session.job_started_at = datetime.now(timezone.utc)
    await db.commit()

    try:
        await r.delete(f"{JOB_PROGRESS_KEY_PREFIX}{session.id}")
        if original_status == SessionStatus.export_failed:
            await r.delete(f"{EXPORT_CANCEL_KEY_PREFIX}{session.id}")
        for job_queue in job_queues:
            await r.lpush(job_queue, job_payload)
    except Exception:
        logger.warning("Failed to enqueue retry job, restoring status to %s", original_status.value)
        session.status = original_status
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to enqueue retry job",
        )

    await db.refresh(session)
    return session


@router.post("/{session_id}/retry", response_model=SessionOut)
async def retry_session(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    r: redis.Redis = Depends(get_redis),
):
    """Retry a failed or export_failed session by re-queuing the appropriate job."""
    result = await db.execute(
        select(Session).where(
            Session.id == session_id, Session.user_id == current_user.id
        ).with_for_update()
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    session = await retry_failed_session(session, db, r)
    session.owner_username = current_user.username
    return session


@router.post("/{session_id}/regenerate", status_code=status.HTTP_202_ACCEPTED)
async def regenerate_session_artifact(
    session_id: UUID,
    body: SessionRegenerateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    r: redis.Redis = Depends(get_redis),
):
    """Queue regeneration of a cleaned-up export artifact from the stored SVO2s.

    Regenerate jobs run on the export queue but never touch the session
    status -- they produce side artifacts (a legacy full-frame depth archive
    or the full-res MP4s) of an already-graded session.
    """
    result = await db.execute(
        select(Session).where(
            Session.id == session_id, Session.user_id == current_user.id
        ).with_for_update()
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    if session.status in (
        SessionStatus.recording,
        SessionStatus.exporting,
        SessionStatus.grading,
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot regenerate while status is '{session.status.value}'",
        )
    svo_paths = [
        p
        for p in (session.on_axis_path, session.off_axis_path)
        if p and Path(p).exists()
    ]
    if not svo_paths:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Session has no SVO2 recordings on disk to regenerate from",
        )

    job_payload = json.dumps(
        {
            "session_id": str(session.id),
            "on_axis_path": session.on_axis_path,
            "off_axis_path": session.off_axis_path,
            "mode": "regenerate",
            "artifact": body.artifact,
        }
    )
    session.job_started_at = datetime.now(timezone.utc)
    await db.commit()

    regen_key = f"{REGENERATE_ACTIVE_KEY_PREFIX}{session_id}"
    try:
        # NX marker guards against concurrent regenerations; the worker
        # deletes it when the job finishes (TTL covers worker crashes).
        acquired = await r.set(
            regen_key, body.artifact, nx=True, ex=REGENERATE_ACTIVE_TTL_SECONDS
        )
        if not acquired:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A regeneration job is already in progress for this session",
            )
        await r.delete(f"{JOB_PROGRESS_KEY_PREFIX}{session_id}")
        await r.lpush("export_jobs", job_payload)
    except HTTPException:
        raise
    except Exception:
        logger.warning("Failed to enqueue regenerate job for session %s", session_id)
        try:
            await r.delete(regen_key)
        except Exception:
            pass
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to enqueue regeneration job",
        )

    return {
        "session_id": str(session_id),
        "artifact": body.artifact,
        "status": "queued",
    }


async def read_job_progress(r: redis.Redis, session_id: UUID) -> dict | None:
    """Parse the ``job_progress:{session_id}`` Redis hash, or None if absent.

    Shared by GET /sessions/{id}/progress and GET /station/status; the hash
    is written identically by the grader, exporter and cloud dispatcher.
    """
    data = await r.hgetall(f"{JOB_PROGRESS_KEY_PREFIX}{session_id}")
    if not data:
        return None

    stages: dict[str, dict] = {}
    for key, value in data.items():
        if not key.startswith(STAGE_FIELD_PREFIX):
            continue
        stage_name = key[len(STAGE_FIELD_PREFIX):]
        try:
            stages[stage_name] = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue

    return {
        "stage": data.get("stage", ""),
        "current": int(data.get("current", 0)),
        "total": int(data.get("total", 0)),
        "percent": float(data.get("percent", 0)),
        "detail": data.get("detail", ""),
        "updated_at": float(data["updated_at"]) if data.get("updated_at") else None,
        "stage_started_at": float(data["stage_started_at"])
        if data.get("stage_started_at")
        else None,
        "stages": stages,
    }


@router.get("/{session_id}/progress")
async def get_session_progress(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    r: redis.Redis = Depends(get_redis),
):
    """Return live progress for an in-flight export or grading job."""
    result = await db.execute(
        select(Session).where(*readable_session_clauses(session_id, current_user))
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )

    progress = await read_job_progress(r, session_id)
    if progress is None:
        return {
            "session_id": str(session_id),
            "status": session.status.value,
            "stage": None,
            "current": 0,
            "total": 0,
            "percent": 0,
            "detail": "",
            "updated_at": None,
            "stage_started_at": None,
            "stages": {},
        }

    return {
        "session_id": str(session_id),
        "status": session.status.value,
        **progress,
    }


EXCLUDED_EXTENSIONS = {".svo2"}


@router.get("/{session_id}/download")
async def download_session(
    session_id: UUID,
    include_raw: bool = Query(False, description="Include raw .svo2 recordings"),
    expires: int | None = Query(None, description="Signed-URL expiry (unix seconds)"),
    sig: str | None = Query(None, description="Signed-URL HMAC signature"),
    current_user: User | None = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db),
):
    """Stream a ZIP of the session directory (MP4, NPZ, calibration, metadata, results).

    Raw .svo2 recordings are excluded by default (they require ZED SDK).
    Pass ?include_raw=true to include them.

    Accepts either normal Bearer auth or a short-lived signed URL
    (``expires`` + ``sig`` from ``GET /sessions/{id}/download-url``).
    """
    session = await _get_session_for_download(
        db,
        session_id,
        current_user,
        scope="zip_raw" if include_raw else "zip",
        expires=expires,
        sig=sig,
    )
    session_dir = _resolve_session_dir(session)

    exclude = set() if include_raw else EXCLUDED_EXTENSIONS

    # Build ZIP on disk to avoid OOM on large sessions
    tmp_path = await asyncio.to_thread(_build_session_zip, session_dir, exclude)

    file_size = os.path.getsize(tmp_path)
    timestamp = session.started_at.strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"session_{timestamp}.zip"

    def stream_and_cleanup():
        try:
            with open(tmp_path, "rb") as f:
                while True:
                    chunk = f.read(64 * 1024)
                    if not chunk:
                        break
                    yield chunk
        finally:
            os.unlink(tmp_path)

    return StreamingResponse(
        stream_and_cleanup(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(file_size),
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/{session_id}/download-url")
async def get_session_download_url(
    session_id: UUID,
    include_raw: bool = Query(False, description="Include raw .svo2 recordings"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Mint a short-lived signed URL for the whole-session ZIP download."""
    result = await db.execute(
        select(Session).where(*readable_session_clauses(session_id, current_user))
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )

    return _signed_download_payload(
        session_id,
        scope="zip_raw" if include_raw else "zip",
        path=f"/sessions/{session_id}/download",
        query="include_raw=true&" if include_raw else "",
    )


@router.get("/{session_id}/artifacts")
async def list_session_artifacts(
    session_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """List downloadable artifacts (SVO2s, proxies, MP4s, depth archives, results)."""
    result = await db.execute(
        select(Session).where(*readable_session_clauses(session_id, current_user))
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    session_dir = _resolve_session_dir(session)

    return await asyncio.to_thread(_scan_artifacts, session_dir)


# NOTE: registered before the greedy ``/artifacts/{filename:path}`` route so
# ``.../artifacts/<name>/download-url`` matches here first.
@router.get("/{session_id}/artifacts/{filename:path}/download-url")
async def get_artifact_download_url(
    session_id: UUID,
    filename: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Mint a short-lived signed URL for a single session artifact."""
    result = await db.execute(
        select(Session).where(*readable_session_clauses(session_id, current_user))
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    session_dir = _resolve_session_dir(session)
    _resolve_artifact_path(session_dir, filename)  # 404 unless allowlisted + on disk

    return _signed_download_payload(
        session_id,
        scope=filename,
        path=f"/sessions/{session_id}/artifacts/{quote(filename, safe='/')}",
    )


@router.get("/{session_id}/artifacts/{filename:path}")
async def download_session_artifact(
    session_id: UUID,
    filename: str,
    expires: int | None = Query(None, description="Signed-URL expiry (unix seconds)"),
    sig: str | None = Query(None, description="Signed-URL HMAC signature"),
    current_user: User | None = Depends(get_current_user_optional),
    db: AsyncSession = Depends(get_db),
):
    """Stream a single allowlisted artifact from the session directory.

    Accepts either normal Bearer auth or a short-lived signed URL
    (``expires`` + ``sig`` from the artifact ``download-url`` endpoint).
    """
    session = await _get_session_for_download(
        db,
        session_id,
        current_user,
        scope=filename,
        expires=expires,
        sig=sig,
    )
    session_dir = _resolve_session_dir(session)
    file_path = _resolve_artifact_path(session_dir, filename)

    return FileResponse(
        file_path,
        media_type="application/octet-stream",
        filename=file_path.name,
        headers={"X-Accel-Buffering": "no"},
    )


def _build_session_zip(
    session_dir: Path, exclude_extensions: set[str] | None = None
) -> str:
    """Build ZIP on disk, return temp file path."""
    exclude = exclude_extensions or set()
    fd, tmp_path = tempfile.mkstemp(suffix=".zip")
    try:
        with os.fdopen(fd, "wb") as f:
            with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as zf:
                for file_path in sorted(session_dir.rglob("*")):
                    if not file_path.is_file() or file_path.is_symlink():
                        continue
                    if file_path.suffix.lower() in exclude:
                        continue
                    arcname = file_path.relative_to(session_dir)
                    zf.write(file_path, arcname)
    except Exception:
        os.unlink(tmp_path)
        raise
    return tmp_path
