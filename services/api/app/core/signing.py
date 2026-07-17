"""Short-lived HMAC-signed download URLs.

Signed URLs let the browser download large session artifacts with a plain
anchor/``window.location`` navigation (which streams to disk) instead of an
authenticated ``fetch`` that buffers the whole file into a Blob.  The
signature is derived from the app's JWT secret, covers the session id, the
download scope (an artifact filename, or ``zip``/``zip_raw`` for the
whole-session ZIP) and an expiry timestamp, and is verified with
``hmac.compare_digest``.
"""

import hashlib
import hmac
import time

from app.core.config import settings

SIGNED_URL_TTL_SECONDS = 300  # 5 minutes


def _signing_key() -> bytes:
    """Derive a download-specific key so signatures can never pass as JWTs."""
    return hashlib.sha256(f"download-url:{settings.JWT_SECRET}".encode()).digest()


def sign_download(session_id: str, scope: str, expires: int) -> str:
    """Return the hex HMAC-SHA256 signature over ``session_id:scope:expires``."""
    message = f"{session_id}:{scope}:{expires}".encode()
    return hmac.new(_signing_key(), message, hashlib.sha256).hexdigest()


def verify_download_signature(
    session_id: str, scope: str, expires: int | None, sig: str | None
) -> bool:
    """Check a signed-URL signature and its expiry (constant-time compare)."""
    if expires is None or not sig:
        return False
    if expires < int(time.time()):
        return False
    expected = sign_download(session_id, scope, expires)
    return hmac.compare_digest(expected, sig)
