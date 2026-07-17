"""Metric trend endpoints: per-user history and instructor cohort comparison."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.auth import get_current_user, is_instructor, require_instructor
from app.core.database import get_db
from app.models.models import GradingResult, Session, User
from app.schemas.schemas import (
    CohortOut,
    CohortUserOut,
    TrendHistoryOut,
    TrendMetrics,
    TrendSessionOut,
)

router = APIRouter(prefix="/trends", tags=["trends"])

METRIC_FIELDS = (
    "workspace_volume",
    "avg_speed",
    "max_jerk",
    "path_length",
    "economy_of_motion",
    "total_time",
)


def _result_metrics(grading_result: GradingResult) -> TrendMetrics:
    return TrendMetrics(
        **{field: getattr(grading_result, field) for field in METRIC_FIELDS}
    )


def _mean_metrics(metrics_list: list[TrendMetrics]) -> TrendMetrics:
    """Per-metric mean, skipping None values (metric absent from a run)."""
    means: dict[str, float | None] = {}
    for field in METRIC_FIELDS:
        values = [
            getattr(m, field) for m in metrics_list if getattr(m, field) is not None
        ]
        means[field] = sum(values) / len(values) if values else None
    return TrendMetrics(**means)


async def _resolve_target_user(
    user_id: UUID | None, current_user: User, db: AsyncSession
) -> User:
    """Default to the caller; only instructors may look at other users."""
    if user_id is None or user_id == current_user.id:
        return current_user
    if not is_instructor(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Instructor role required",
        )
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="User not found"
        )
    return user


@router.get("/history", response_model=TrendHistoryOut)
async def get_history(
    user_id: UUID | None = Query(
        None, description="Instructor only: another user's history"
    ),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Metric history across a user's successfully graded sessions (oldest first)."""
    target = await _resolve_target_user(user_id, current_user, db)

    result = await db.execute(
        select(Session, GradingResult)
        .join(GradingResult, GradingResult.session_id == Session.id)
        .where(
            Session.user_id == target.id,
            GradingResult.error.is_(None),
            GradingResult.completed_at.isnot(None),
        )
        .order_by(Session.started_at.asc())
    )
    sessions = [
        TrendSessionOut(
            session_id=session.id,
            name=session.name,
            started_at=session.started_at,
            grading_mode=grading_result.grading_mode,
            metrics=_result_metrics(grading_result),
        )
        for session, grading_result in result.all()
    ]
    return TrendHistoryOut(user_id=target.id, username=target.username, sessions=sessions)


@router.get("/cohort", response_model=CohortOut)
async def get_cohort(
    current_user: User = Depends(require_instructor),
    db: AsyncSession = Depends(get_db),
):
    """Cohort comparison: per-user latest/mean metrics plus the all-users mean.

    Only users with at least one successfully graded session appear (there is
    nothing to plot for the rest). ``cohort_mean`` averages the per-user means
    so every user weighs equally regardless of session count.
    """
    result = await db.execute(
        select(User.id, User.username, GradingResult)
        .join(Session, Session.user_id == User.id)
        .join(GradingResult, GradingResult.session_id == Session.id)
        .where(
            GradingResult.error.is_(None),
            GradingResult.completed_at.isnot(None),
        )
        .order_by(User.username.asc(), Session.started_at.asc())
    )

    # Group per user; rows arrive oldest-first so the last row is the latest.
    per_user: dict[UUID, dict] = {}
    for uid, username, grading_result in result.all():
        entry = per_user.setdefault(uid, {"username": username, "metrics": []})
        entry["metrics"].append(_result_metrics(grading_result))

    users = [
        CohortUserOut(
            user_id=uid,
            username=entry["username"],
            session_count=len(entry["metrics"]),
            latest=entry["metrics"][-1],
            mean=_mean_metrics(entry["metrics"]),
        )
        for uid, entry in per_user.items()
    ]
    return CohortOut(
        users=users,
        cohort_mean=_mean_metrics([user.mean for user in users]),
    )
