"""Shared Redis client, created once in the app lifespan and reused per request."""

import redis.asyncio as aioredis
from fastapi import Request

from app.core.config import settings


def create_redis_client() -> aioredis.Redis:
    """Create the app-wide Redis client (call once from the lifespan)."""
    return aioredis.from_url(settings.REDIS_URL, decode_responses=True)


def get_redis(request: Request) -> aioredis.Redis:
    """FastAPI dependency returning the shared Redis client."""
    return request.app.state.redis
