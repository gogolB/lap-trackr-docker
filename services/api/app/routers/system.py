"""System-level endpoints (disk capacity)."""

import asyncio
import shutil
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import get_current_user
from app.core.config import settings
from app.core.database import get_db
from app.models.models import Session, User

router = APIRouter(prefix="/system", tags=["system"])


@router.get("/disk")
async def disk_usage(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Capacity of the sessions data volume plus the total session count.

    Uses ``shutil.disk_usage`` (a single statvfs call) rather than walking
    the tree, so it stays O(1) no matter how many sessions are on disk.
    """
    usage = await asyncio.to_thread(shutil.disk_usage, settings.DATA_DIR)
    result = await db.execute(select(func.count()).select_from(Session))
    session_count = result.scalar_one()
    return {
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
        "session_count": session_count,
    }
