"""Configuration loaded from environment variables."""

import os


REDIS_URL: str = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

# Local API base URL for results ingest (/internal/* endpoints).
API_URL: str = os.environ.get("API_URL", "http://api:8000")

# Required secrets -- the worker loop refuses to start without them.
RUNPOD_API_KEY: str = os.environ.get("RUNPOD_API_KEY", "")
DISPATCH_TOKEN: str = os.environ.get("DISPATCH_TOKEN", "")

# RunPod pod lifecycle settings.
RUNPOD_API_URL: str = os.environ.get("RUNPOD_API_URL", "https://rest.runpod.io/v1")
RUNPOD_POD_NAME: str = os.environ.get("RUNPOD_POD_NAME", "lap-trackr-grader")
RUNPOD_GPU_TYPE: str = os.environ.get("RUNPOD_GPU_TYPE", "NVIDIA GeForce RTX 4090")
RUNPOD_IMAGE: str = os.environ.get("RUNPOD_IMAGE", "")
RUNPOD_VOLUME_ID: str = os.environ.get("RUNPOD_VOLUME_ID", "")
RUNPOD_CLOUD_TYPE: str = os.environ.get("RUNPOD_CLOUD_TYPE", "COMMUNITY")
RUNPOD_CONTAINER_DISK_GB: int = int(os.environ.get("RUNPOD_CONTAINER_DISK_GB", "40"))
RUNPOD_WORKER_PORT: int = int(os.environ.get("RUNPOD_WORKER_PORT", "8000"))

# How long to wait for a freshly created pod to pass /health (image pull +
# model-free startup; Community pods can be slow to pull a ~10 GB image).
POD_STARTUP_TIMEOUT_SECONDS: int = int(
    os.environ.get("POD_STARTUP_TIMEOUT_SECONDS", "900")
)

# Job polling cadence against the pod, and how many consecutive poll failures
# to tolerate before declaring the pod lost.
POLL_INTERVAL_SECONDS: float = float(os.environ.get("POLL_INTERVAL_SECONDS", "5"))
POLL_FAILURE_LIMIT: int = int(os.environ.get("POLL_FAILURE_LIMIT", "24"))

# Terminate the pod after the queue has been empty and no job active for
# this long.
IDLE_TERMINATE_MINUTES: float = float(os.environ.get("IDLE_TERMINATE_MINUTES", "10"))
