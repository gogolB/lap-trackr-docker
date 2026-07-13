"""Thin synchronous client for the API's /station/* endpoints.

Authenticates every request with the shared ``X-Station-Token`` header; the
API resolves the station user (most recent web login) server-side, so this
process never sees passwords or JWTs.
"""

from __future__ import annotations

import httpx


class StationAPIError(RuntimeError):
    """A station API call failed; ``str(exc)`` is short enough for a key tile."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class StationClient:
    def __init__(self, base_url: str, token: str, timeout: float = 30.0):
        self._client = httpx.Client(
            base_url=base_url,
            headers={"X-Station-Token": token},
            timeout=httpx.Timeout(timeout, connect=5.0),
        )

    def close(self) -> None:
        self._client.close()

    def _request(self, method: str, path: str, json_body: dict | None = None) -> dict:
        try:
            resp = self._client.request(method, path, json=json_body)
        except httpx.HTTPError as exc:
            raise StationAPIError(f"API unreachable: {type(exc).__name__}") from exc

        if resp.status_code >= 400:
            # Surface the API's `detail` (e.g. the shared 409 status-guard
            # messages) so the deck can flash it on the key.
            try:
                detail = resp.json().get("detail", "")
            except ValueError:
                detail = ""
            raise StationAPIError(
                str(detail) or f"HTTP {resp.status_code}",
                status_code=resp.status_code,
            )
        return resp.json()

    def status(self) -> dict:
        return self._request("GET", "/station/status")

    def start_recording(self, name: str = "") -> dict:
        return self._request("POST", "/station/record/start", json_body={"name": name})

    def stop_recording(self) -> dict:
        return self._request("POST", "/station/record/stop")

    def grade(self) -> dict:
        return self._request("POST", "/station/grade")

    def retry(self) -> dict:
        return self._request("POST", "/station/retry")
