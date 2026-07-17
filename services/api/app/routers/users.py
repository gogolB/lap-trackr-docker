"""User management endpoints (instructor only)."""

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import require_instructor
from app.core.database import get_db
from app.models.models import GradingResult, Session, User
from app.schemas.schemas import UserSummaryOut

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/", response_model=list[UserSummaryOut])
async def list_users(
    current_user: User = Depends(require_instructor),
    db: AsyncSession = Depends(get_db),
):
    """List all users with per-user session roll-ups (one aggregate query)."""
    successfully_graded = func.count(GradingResult.id).filter(
        GradingResult.error.is_(None), GradingResult.completed_at.isnot(None)
    )
    result = await db.execute(
        select(
            User.id,
            User.username,
            User.role,
            User.created_at,
            func.count(func.distinct(Session.id)).label("session_count"),
            successfully_graded.label("graded_count"),
            func.max(Session.started_at).label("last_session_at"),
        )
        .outerjoin(Session, Session.user_id == User.id)
        .outerjoin(GradingResult, GradingResult.session_id == Session.id)
        .group_by(User.id, User.username, User.role, User.created_at)
        .order_by(User.username.asc())
    )
    return [UserSummaryOut(**row._mapping) for row in result.all()]
