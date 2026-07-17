import hmac
from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.database import get_db
from app.models.models import Session, User

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer()
security_optional = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(subject: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.JWT_EXPIRY_MINUTES)
    payload = {"sub": subject, "exp": expire}
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> str:
    try:
        payload = jwt.decode(token, settings.JWT_SECRET, algorithms=[settings.JWT_ALGORITHM])
        sub: str | None = payload.get("sub")
        if sub is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token: missing subject",
            )
        return sub
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )


async def _resolve_user(token: str, db: AsyncSession) -> User:
    user_id_str = decode_access_token(token)
    try:
        user_id = UUID(user_id_str)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token: bad user id",
        )
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )
    return user


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: AsyncSession = Depends(get_db),
) -> User:
    return await _resolve_user(credentials.credentials, db)


async def get_current_user_optional(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_optional),
    db: AsyncSession = Depends(get_db),
) -> Optional[User]:
    """Resolve the user when a Bearer token is present, or return None.

    For endpoints that also accept short-lived signed download URLs; the
    handler falls back to signature verification when this returns None.
    """
    if credentials is None:
        return None
    return await _resolve_user(credentials.credentials, db)


def is_instructor(user: User) -> bool:
    return user.role == "instructor"


async def require_instructor(
    current_user: User = Depends(get_current_user),
) -> User:
    """Restrict an endpoint to instructor users (403 otherwise)."""
    if not is_instructor(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Instructor role required",
        )
    return current_user


def readable_session_clauses(session_id: UUID, user: User) -> list:
    """WHERE clauses for read-only access to a single session.

    Owners can always read their own sessions; instructors can read any
    session. Mutating endpoints (stop/grade/re-export/retry/regenerate/
    delete) keep the plain owner filter and must not use this helper.
    """
    clauses = [Session.id == session_id]
    if not is_instructor(user):
        clauses.append(Session.user_id == user.id)
    return clauses


async def require_dispatch_token(
    x_dispatch_token: str = Header(default=""),
) -> None:
    """Service-to-service auth for the cloud grading dispatcher.

    Compares the ``X-Dispatch-Token`` header against ``DISPATCH_TOKEN`` using a
    constant-time check. This is deliberately separate from user JWT auth: the
    /internal/* endpoints must never accept user tokens.
    """
    if not settings.DISPATCH_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Results ingest is disabled: DISPATCH_TOKEN is not configured "
                "on the API service"
            ),
        )
    if not hmac.compare_digest(
        x_dispatch_token.encode(), settings.DISPATCH_TOKEN.encode()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid dispatch token",
        )


async def require_station_token(
    x_station_token: str = Header(default=""),
) -> None:
    """Service-to-service auth for the Stream Deck daemon.

    Compares the ``X-Station-Token`` header against ``STATION_TOKEN`` using a
    constant-time check (same pattern as ``require_dispatch_token``). The
    /station/* endpoints act as the station user server-side; the deck never
    holds user passwords or JWTs.
    """
    if not settings.STATION_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Station control is disabled: STATION_TOKEN is not configured "
                "on the API service"
            ),
        )
    if not hmac.compare_digest(
        x_station_token.encode(), settings.STATION_TOKEN.encode()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid station token",
        )


async def get_current_user_or_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_optional),
    token: Optional[str] = Query(None),
    db: AsyncSession = Depends(get_db),
) -> User:
    """Accept Bearer header OR ?token= query param (for <img> tags)."""
    if credentials is not None:
        return await _resolve_user(credentials.credentials, db)
    if token is not None:
        return await _resolve_user(token, db)
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
    )
