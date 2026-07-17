"""Standalone RunPod + cloud-worker HTTP client for workstation cloud grading.

Used by :mod:`app.grade_cloud` to drive a cloud grading pod directly from an
offline workstation -- no Redis, no PostgreSQL, no dispatcher.  The only
dependency is ``httpx``; nothing here imports ``app.db`` or any pipeline
module, so this file is safe to import in the minimal offline venv.

Two halves:

* :class:`RunPodClient` -- pod lifecycle against the RunPod REST API
  (https://rest.runpod.io/v1), plus :func:`wait_for_health` for the
  proxy-side readiness poll.

  NOTE: this deliberately duplicates
  ``services/dispatcher/app/runpod_client.py`` (and the health-wait in the
  dispatcher's ``worker.py``).  The dispatcher lives in a different service
  with its own venv/image, and the offline venv installs only the grader
  tree, so a cross-service import would need path hacks.  Keep the two
  copies in sync when the RunPod schema changes.

* Worker-API helpers -- thin wrappers over the pod's job server
  (:mod:`app.cloud_server`): ``upload_bundle`` (streaming multipart POST
  /jobs), ``poll_job`` (GET /jobs/{id}), ``fetch_results``
  (GET /jobs/{id}/results) and ``delete_job`` (DELETE /jobs/{id}), all
  bearer-authenticated with the per-pod ``WORKER_TOKEN``.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable

import httpx

logger = logging.getLogger("grader.cloud_client")

DEFAULT_RUNPOD_API_URL = "https://rest.runpod.io/v1"

_POLL_TIMEOUT = httpx.Timeout(30.0, connect=10.0)
_UPLOAD_TIMEOUT = httpx.Timeout(3600.0, connect=30.0)
_RESULTS_TIMEOUT = httpx.Timeout(600.0, connect=30.0)


class RunPodError(RuntimeError):
    """Raised when the RunPod API returns an error response."""


class CloudWorkerError(RuntimeError):
    """Raised when the pod's job server rejects a request or disappears."""


# ---------------------------------------------------------------------------
# RunPod pod lifecycle (duplicated from services/dispatcher/app/runpod_client.py)
# ---------------------------------------------------------------------------


class RunPodClient:
    def __init__(self, api_key: str, base_url: str = DEFAULT_RUNPOD_API_URL) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(30.0, connect=10.0),
        )

    def close(self) -> None:
        self._client.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise RunPodError(f"RunPod API {method} {path} failed: {exc}") from exc
        if response.status_code >= 400:
            raise RunPodError(
                f"RunPod API {method} {path} -> HTTP {response.status_code}: "
                f"{response.text[:500]}"
            )
        return response

    def list_pods(self, name: str | None = None) -> list[dict[str, Any]]:
        params = {"name": name} if name else None
        pods = self._request("GET", "/pods", params=params).json()
        return pods if isinstance(pods, list) else []

    def find_pod(self, name: str) -> dict[str, Any] | None:
        """Return the first non-terminated pod with the given name, if any."""
        for pod in self.list_pods(name=name):
            if pod.get("desiredStatus") in ("RUNNING", "EXITED"):
                return pod
        return None

    def get_pod(self, pod_id: str) -> dict[str, Any] | None:
        try:
            return self._request("GET", f"/pods/{pod_id}").json()
        except RunPodError as exc:
            if "HTTP 404" in str(exc):
                return None
            raise

    def create_pod(
        self,
        name: str,
        image: str,
        gpu_type: str,
        env: dict[str, str],
        cloud_type: str = "COMMUNITY",
        ports: list[str] | None = None,
        network_volume_id: str | None = None,
        container_disk_gb: int = 40,
        gpu_count: int = 1,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "name": name,
            "imageName": image,
            "gpuTypeIds": [gpu_type],
            "gpuCount": gpu_count,
            "cloudType": cloud_type,
            "containerDiskInGb": container_disk_gb,
            "ports": ports or ["8000/http"],
            "env": env,
        }
        if network_volume_id:
            body["networkVolumeId"] = network_volume_id
            body["volumeMountPath"] = "/runpod-volume"
        pod = self._request("POST", "/pods", json=body).json()
        logger.info(
            "Created pod %s (%s, %s, $%s/hr)",
            pod.get("id"),
            gpu_type,
            cloud_type,
            pod.get("costPerHr", "?"),
        )
        return pod

    def terminate_pod(self, pod_id: str) -> None:
        try:
            self._request("DELETE", f"/pods/{pod_id}")
            logger.info("Terminated pod %s", pod_id)
        except RunPodError as exc:
            if "HTTP 404" in str(exc):
                logger.info("Pod %s already gone", pod_id)
                return
            raise


def pod_proxy_url(pod_id: str, port: int = 8000) -> str:
    """Public HTTPS URL of a pod's job server via the RunPod HTTP proxy."""
    return f"https://{pod_id}-{port}.proxy.runpod.net"


def wait_for_health(
    base_url: str,
    timeout: float,
    on_wait: Callable[[float, str], None] | None = None,
    poll_interval: float = 10.0,
) -> bool:
    """Poll ``{base_url}/health`` until it answers ok; return the ``gpu`` flag.

    ``on_wait(elapsed_seconds, last_error)`` is called after each failed
    attempt so callers can render a spinner.  Raises :class:`CloudWorkerError`
    on timeout.
    """
    start = time.monotonic()
    last_error = "no response"
    while time.monotonic() - start < timeout:
        try:
            resp = httpx.get(f"{base_url}/health", timeout=_POLL_TIMEOUT)
            if resp.status_code == 200 and resp.json().get("ok"):
                gpu = bool(resp.json().get("gpu"))
                logger.info("Worker healthy at %s (gpu=%s)", base_url, gpu)
                return gpu
            last_error = f"HTTP {resp.status_code}"
        except (httpx.HTTPError, ValueError) as exc:
            last_error = str(exc)
        if on_wait:
            on_wait(time.monotonic() - start, last_error)
        time.sleep(poll_interval)
    raise CloudWorkerError(
        f"Worker at {base_url} did not become healthy within {timeout:.0f}s ({last_error})"
    )


# ---------------------------------------------------------------------------
# Worker job API (app.cloud_server on the pod)
# ---------------------------------------------------------------------------


def _worker_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class _ProgressFile:
    """File-like wrapper that reports bytes read to a callback.

    httpx streams multipart file parts by calling ``read(chunk)`` repeatedly
    (and ``fileno()`` once, to size the Content-Length header), so routing
    reads through this wrapper yields byte-accurate upload progress.
    """

    def __init__(self, path: Path, on_read: Callable[[int], None] | None) -> None:
        self._file = path.open("rb")
        self._on_read = on_read

    def read(self, size: int = -1) -> bytes:
        chunk = self._file.read(size)
        if chunk and self._on_read:
            self._on_read(len(chunk))
        return chunk

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._file.seek(offset, whence)

    def fileno(self) -> int:
        return self._file.fileno()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "_ProgressFile":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def upload_bundle(
    base_url: str,
    token: str,
    session_id: str,
    files: list[tuple[str, Path]],
    job_meta: dict[str, Any] | None = None,
    on_progress: Callable[[int], None] | None = None,
) -> str:
    """Stream an artifact bundle to the pod's ``POST /jobs``; return the job id.

    ``files`` is a list of ``(upload_filename, local_path)`` pairs so a
    repacked temp file can be uploaded under the original artifact name.
    ``on_progress(n_bytes)`` is called incrementally as bytes are read.
    """
    spec: dict[str, Any] = {
        "session_id": session_id,
        "files": [name for name, _ in files],
    }
    if job_meta:
        spec.update(job_meta)

    try:
        with ExitStack() as stack:
            parts = [
                (
                    "files",
                    (
                        name,
                        stack.enter_context(_ProgressFile(path, on_progress)),
                        "application/octet-stream",
                    ),
                )
                for name, path in files
            ]
            resp = httpx.post(
                f"{base_url}/jobs",
                data={"job": json.dumps(spec)},
                files=parts,
                headers=_worker_headers(token),
                timeout=_UPLOAD_TIMEOUT,
            )
    except httpx.HTTPError as exc:
        raise CloudWorkerError(f"Artifact upload failed: {exc}") from exc

    if resp.status_code >= 400:
        raise CloudWorkerError(
            f"Worker rejected upload: HTTP {resp.status_code}: {resp.text[:300]}"
        )
    return str(resp.json()["job_id"])


def poll_job(base_url: str, token: str, job_id: str) -> dict[str, Any]:
    """One status poll: return ``{"status", "progress", "error"}``.

    Raises :class:`CloudWorkerError` on transport errors, a vanished job
    (404 -- the pod's in-memory registry restarted) or any other HTTP error.
    """
    try:
        resp = httpx.get(
            f"{base_url}/jobs/{job_id}",
            headers=_worker_headers(token),
            timeout=_POLL_TIMEOUT,
        )
    except httpx.HTTPError as exc:
        raise CloudWorkerError(f"Status poll failed: {exc}") from exc
    if resp.status_code == 404:
        raise CloudWorkerError(
            f"Remote job {job_id} disappeared (pod or container restarted?)"
        )
    if resp.status_code >= 400:
        raise CloudWorkerError(
            f"Status poll failed: HTTP {resp.status_code}: {resp.text[:300]}"
        )
    return resp.json()


def fetch_results(base_url: str, token: str, job_id: str, retries: int = 3) -> dict[str, Any]:
    """Fetch a completed job's ``{"metrics", "poses", "warnings"}`` payload."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            resp = httpx.get(
                f"{base_url}/jobs/{job_id}/results",
                headers=_worker_headers(token),
                timeout=_RESULTS_TIMEOUT,
            )
            if resp.status_code == 200:
                return resp.json()
            last_error = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        except httpx.HTTPError as exc:
            last_error = exc
        if attempt < retries - 1:
            time.sleep(5)
    raise CloudWorkerError(f"Could not fetch results for job {job_id}: {last_error}")


def delete_job(base_url: str, token: str, job_id: str) -> None:
    """Best-effort cleanup of the pod-side job directory."""
    try:
        httpx.delete(
            f"{base_url}/jobs/{job_id}",
            headers=_worker_headers(token),
            timeout=_POLL_TIMEOUT,
        )
    except httpx.HTTPError as exc:
        logger.warning("Failed to delete remote job %s: %s", job_id, exc)
