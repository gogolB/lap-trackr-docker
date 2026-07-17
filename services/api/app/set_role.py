"""Set a user's role from the command line.

Usage:
    python -m app.set_role <username> <trainee|instructor>

Inside the deployed stack:
    docker compose exec api python -m app.set_role <username> instructor
"""

import asyncio
import sys

from sqlalchemy import select

from app.core.database import async_session, engine
from app.models.models import User

VALID_ROLES = ("trainee", "instructor")


async def set_role(username: str, role: str) -> int:
    async with async_session() as db:
        result = await db.execute(select(User).where(User.username == username))
        user = result.scalar_one_or_none()
        if user is None:
            print(f"Error: user '{username}' not found", file=sys.stderr)
            return 1
        if user.role == role:
            print(f"User '{username}' already has role '{role}'")
            return 0
        user.role = role
        await db.commit()
    print(f"User '{username}' role set to '{role}'")
    return 0


async def _main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] not in VALID_ROLES:
        print(
            "Usage: python -m app.set_role <username> <trainee|instructor>",
            file=sys.stderr,
        )
        return 2
    try:
        return await set_role(argv[0], argv[1])
    finally:
        await engine.dispose()


if __name__ == "__main__":
    sys.exit(asyncio.run(_main(sys.argv[1:])))
