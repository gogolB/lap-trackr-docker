"""Minimal RunPod REST API client (https://rest.runpod.io/v1).

Only the pod-lifecycle calls the dispatcher needs: list/find by name,
create, get, terminate.  Field names follow the documented REST schema:

* ``POST /pods`` body: ``name``, ``imageName``, ``gpuTypeIds`` (array),
  ``gpuCount``, ``cloudType`` (``SECURE``/``COMMUNITY``),
  ``containerDiskInGb``, ``volumeMountPath``, ``networkVolumeId``,
  ``ports`` (``["8000/http"]``), ``env`` (key-value object).
* ``GET /pods`` returns a JSON array of pods (``id``, ``name``,
  ``desiredStatus`` = RUNNING/EXITED/TERMINATED, ...); filterable by
  ``name``.
* ``DELETE /pods/{podId}`` terminates the pod (204).
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger("dispatcher.runpod")


class RunPodError(RuntimeError):
    """Raised when the RunPod API returns an error response."""


class RunPodClient:
    def __init__(self, api_key: str, base_url: str) -> None:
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
