"""Cloud grading dispatcher -- ships grading jobs to a RunPod GPU worker.

Sole consumer of the ``cloud_grading_jobs`` Redis queue (the API pushes to it
when ``CLOUD_GRADING=true``).  For each job it:

1. ensures the ``lap-trackr-grader`` pod exists (creating it via the RunPod
   REST API with a freshly generated per-pod ``WORKER_TOKEN``),
2. uploads the session's exported artifact bundle to the pod's job server,
3. polls job progress and mirrors it into the local ``job_progress:{id}``
   Redis hash the frontend already reads,
4. POSTs the results (or failure) to the local API's /internal ingest
   endpoints with the shared ``X-Dispatch-Token``.

The Jetson sits behind NAT, so every connection is outbound: dispatcher ->
pod (upload/poll/fetch via the RunPod HTTP proxy) and dispatcher -> local
API.  The pod never receives any credentials beyond its own worker token.

Pods cost money while running, so the dispatcher terminates the pod after
``IDLE_TERMINATE_MINUTES`` with an empty queue and no active job.  The
last-activity timestamp and pod identity/token live in Redis so a dispatcher
restart neither orphans a pod nor loses the ability to talk to it.
"""

from __future__ import annotations

import json
import logging
import secrets
import signal
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

import httpx
import redis

from app.config import (
    API_URL,
    DISPATCH_TOKEN,
    IDLE_TERMINATE_MINUTES,
    POD_STARTUP_TIMEOUT_SECONDS,
    POLL_FAILURE_LIMIT,
    POLL_INTERVAL_SECONDS,
    REDIS_URL,
    RUNPOD_API_KEY,
    RUNPOD_API_URL,
    RUNPOD_CLOUD_TYPE,
    RUNPOD_CONTAINER_DISK_GB,
    RUNPOD_GPU_TYPE,
    RUNPOD_IMAGE,
    RUNPOD_POD_NAME,
    RUNPOD_VOLUME_ID,
    RUNPOD_WORKER_PORT,
)
from app.progress import clear_progress, publish_progress
from app.runpod_client import RunPodClient, RunPodError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("dispatcher.worker")

QUEUE_KEY = "cloud_grading_jobs"
PROCESSING_KEY = f"{QUEUE_KEY}:processing"

# Idle-clock and pod-identity state persisted in Redis so dispatcher restarts
# neither orphan a running pod nor lose its worker token.
LAST_ACTIVITY_KEY = "cloud_grading:last_activity"
POD_STATE_KEY = "cloud_grading:pod"

# Per-session cloud-job bookkeeping; the API's ingest endpoints delete it.
CLOUD_JOB_KEY_PREFIX = "cloud_job:"
CLOUD_JOB_TTL = 24 * 3600

GRADING_MODE = "cloud_full"
INGEST_RETRIES = 5

_UPLOAD_TIMEOUT = httpx.Timeout(1800.0, connect=30.0)
_POLL_TIMEOUT = httpx.Timeout(30.0, connect=10.0)
_RESULTS_TIMEOUT = httpx.Timeout(600.0, connect=30.0)
_INGEST_TIMEOUT = httpx.Timeout(120.0, connect=10.0)


class PodLostError(RuntimeError):
    """The pod died or became unreachable mid-job; recreate once and resubmit."""


class CloudJobFailed(RuntimeError):
    """The pod graded the job and reported a genuine pipeline failure."""


_shutdown = False


def _handle_signal(signum, frame):
    global _shutdown
    _shutdown = True
    logger.info("Received signal %s, will exit after current job", signum)


def _recover_inflight_jobs(redis_client: redis.Redis) -> None:
    """Requeue jobs left in the processing list by a previous dispatcher crash.

    Safe because each queue has a single consumer, so nothing else touches
    the processing list between startup and entering the main loop.
    """
    requeued = 0
    while True:
        raw = redis_client.lmove(PROCESSING_KEY, QUEUE_KEY, "RIGHT", "RIGHT")
        if raw is None:
            break
        requeued += 1
        logger.warning("Requeued in-flight job from previous run: %s", raw[:200])
    if requeued:
        logger.info("Requeued %d job(s) from '%s' back onto '%s'", requeued, PROCESSING_KEY, QUEUE_KEY)


def _touch_activity(redis_client: redis.Redis) -> None:
    redis_client.set(LAST_ACTIVITY_KEY, str(time.time()))


# ---------------------------------------------------------------------------
# Artifact bundle
# ---------------------------------------------------------------------------


def _collect_artifacts(session_dir: Path) -> list[Path]:
    """Gather the exported artifact files the cloud pipeline needs.

    Required per camera: the left-eye MP4 and the v1 depth archive.  Everything
    else (right eye, calibration, tip init, export metadata, sample frames)
    is included when present.
    """
    artifacts: list[Path] = []
    missing: list[str] = []

    for cam in ("on_axis", "off_axis"):
        for name in (f"{cam}_left.mp4", f"{cam}_depth.npz"):
            path = session_dir / name
            if path.exists():
                artifacts.append(path)
            else:
                missing.append(name)
        for name in (f"{cam}_right.mp4", f"{cam}_export.json", f"calibration_{cam}.json"):
            path = session_dir / name
            if path.exists():
                artifacts.append(path)
        artifacts.extend(sorted(session_dir.glob(f"{cam}_sample_*.jpg")))

    for name in (
        "stereo_calibration.json",
        "tip_init.json",
        "tip_init_samples.json",
        "session_metadata.json",
    ):
        path = session_dir / name
        if path.exists():
            artifacts.append(path)

    if missing:
        raise FileNotFoundError(
            f"Session dir {session_dir} is missing required export artifacts: "
            f"{', '.join(missing)}. Re-export the session before cloud grading."
        )
    return artifacts


# ---------------------------------------------------------------------------
# Pod lifecycle
# ---------------------------------------------------------------------------


def _pod_base_url(pod_id: str) -> str:
    return f"https://{pod_id}-{RUNPOD_WORKER_PORT}.proxy.runpod.net"


def _worker_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _wait_for_health(base_url: str, timeout: float) -> None:
    """Poll the pod's /health until it answers, or raise PodLostError."""
    deadline = time.monotonic() + timeout
    last_error = "no response"
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url}/health", timeout=_POLL_TIMEOUT)
            if resp.status_code == 200 and resp.json().get("ok"):
                logger.info("Pod healthy at %s (gpu=%s)", base_url, resp.json().get("gpu"))
                return
            last_error = f"HTTP {resp.status_code}"
        except (httpx.HTTPError, ValueError) as exc:
            last_error = str(exc)
        time.sleep(10)
    raise PodLostError(f"Pod at {base_url} did not become healthy within {timeout:.0f}s ({last_error})")


def _ensure_pod(
    redis_client: redis.Redis, rp: RunPodClient, recreate: bool = False
) -> tuple[str, str, str]:
    """Return (pod_id, base_url, worker_token) for a healthy grading pod.

    Reuses the existing pod when its worker token is known (persisted in
    Redis); otherwise creates a fresh pod with a newly generated token
    injected via RunPod env at create time.
    """
    if recreate:
        pod = rp.find_pod(RUNPOD_POD_NAME)
        if pod is not None:
            rp.terminate_pod(pod["id"])
        redis_client.delete(POD_STATE_KEY)

    state: dict[str, str] = redis_client.hgetall(POD_STATE_KEY)
    pod = rp.find_pod(RUNPOD_POD_NAME)
    token: str | None = None

    if pod is not None and pod.get("desiredStatus") != "RUNNING":
        logger.warning("Pod %s is %s; replacing it", pod.get("id"), pod.get("desiredStatus"))
        rp.terminate_pod(pod["id"])
        pod = None

    if pod is not None:
        if state.get("pod_id") == pod.get("id") and state.get("worker_token"):
            token = state["worker_token"]
        else:
            # A pod we have no token for is unusable (and possibly stale).
            logger.warning("Found pod %s without a stored worker token; replacing it", pod.get("id"))
            rp.terminate_pod(pod["id"])
            redis_client.delete(POD_STATE_KEY)
            pod = None

    if pod is None:
        if not RUNPOD_IMAGE:
            raise RuntimeError(
                "RUNPOD_IMAGE is not set; cannot create the cloud grading pod "
                "(build and push services/grader/Dockerfile.cloud first)"
            )
        token = secrets.token_urlsafe(32)
        pod = rp.create_pod(
            name=RUNPOD_POD_NAME,
            image=RUNPOD_IMAGE,
            gpu_type=RUNPOD_GPU_TYPE,
            env={"WORKER_TOKEN": token},
            cloud_type=RUNPOD_CLOUD_TYPE,
            ports=[f"{RUNPOD_WORKER_PORT}/http"],
            network_volume_id=RUNPOD_VOLUME_ID or None,
            container_disk_gb=RUNPOD_CONTAINER_DISK_GB,
        )
        redis_client.hset(
            POD_STATE_KEY,
            mapping={"pod_id": pod["id"], "worker_token": token},
        )

    base_url = _pod_base_url(pod["id"])
    _wait_for_health(base_url, timeout=POD_STARTUP_TIMEOUT_SECONDS)
    return pod["id"], base_url, token


def _startup_idle_check(redis_client: redis.Redis, rp: RunPodClient) -> None:
    """If a pod already exists but the queue is empty, start the idle clock.

    Prevents a dispatcher restart from orphaning a pod that finished its work
    while we were down.
    """
    try:
        pod = rp.find_pod(RUNPOD_POD_NAME)
    except RunPodError as exc:
        logger.warning("Startup pod check failed: %s", exc)
        return
    if pod is None:
        return
    queue_empty = not redis_client.llen(QUEUE_KEY) and not redis_client.llen(PROCESSING_KEY)
    if queue_empty and not redis_client.exists(LAST_ACTIVITY_KEY):
        logger.info(
            "Pod %s exists with an empty queue; starting the idle clock (%.0f min)",
            pod.get("id"),
            IDLE_TERMINATE_MINUTES,
        )
        _touch_activity(redis_client)


def _maybe_terminate_idle_pod(redis_client: redis.Redis, rp: RunPodClient) -> None:
    """Terminate the pod once the queue has been idle long enough."""
    raw = redis_client.get(LAST_ACTIVITY_KEY)
    if raw is None:
        return
    if redis_client.llen(QUEUE_KEY) or redis_client.llen(PROCESSING_KEY):
        return
    try:
        last_activity = float(raw)
    except (TypeError, ValueError):
        redis_client.delete(LAST_ACTIVITY_KEY)
        return
    if time.time() - last_activity < IDLE_TERMINATE_MINUTES * 60:
        return

    try:
        pod = rp.find_pod(RUNPOD_POD_NAME)
        if pod is not None:
            logger.info(
                "Queue idle for %.0f+ minutes; terminating pod %s",
                IDLE_TERMINATE_MINUTES,
                pod.get("id"),
            )
            rp.terminate_pod(pod["id"])
    except RunPodError as exc:
        logger.warning("Idle pod termination failed (will retry next cycle): %s", exc)
        return
    # Clear the clock (and pod state) so we stop polling the RunPod API until
    # the next job arrives.
    redis_client.delete(POD_STATE_KEY)
    redis_client.delete(LAST_ACTIVITY_KEY)


# ---------------------------------------------------------------------------
# Pod job I/O
# ---------------------------------------------------------------------------


def _upload_job(
    redis_client: redis.Redis,
    base_url: str,
    token: str,
    pod_id: str,
    job: dict,
    artifacts: list[Path],
) -> str:
    """Stream the artifact bundle to the pod's POST /jobs; return the job id."""
    session_id: str = job["session_id"]
    total_mb = sum(p.stat().st_size for p in artifacts) / 1e6
    publish_progress(
        redis_client, session_id, "cloud_upload", 0, 1,
        f"Uploading {len(artifacts)} files ({total_mb:.0f} MB) to cloud worker",
    )

    spec: dict = {
        "session_id": session_id,
        "files": [p.name for p in artifacts],
    }
    if isinstance(job.get("camera_config"), dict):
        spec["camera_config"] = job["camera_config"]

    try:
        with ExitStack() as stack:
            files = [
                ("files", (p.name, stack.enter_context(p.open("rb")), "application/octet-stream"))
                for p in artifacts
            ]
            resp = httpx.post(
                f"{base_url}/jobs",
                data={"job": json.dumps(spec)},
                files=files,
                headers=_worker_headers(token),
                timeout=_UPLOAD_TIMEOUT,
            )
    except httpx.HTTPError as exc:
        raise PodLostError(f"Artifact upload failed: {exc}") from exc

    if resp.status_code >= 500:
        raise PodLostError(f"Pod rejected upload: HTTP {resp.status_code}: {resp.text[:300]}")
    if resp.status_code >= 400:
        raise CloudJobFailed(f"Cloud worker rejected job: HTTP {resp.status_code}: {resp.text[:300]}")

    job_id: str = resp.json()["job_id"]
    logger.info("Session %s: uploaded %.0f MB, remote job %s", session_id, total_mb, job_id)
    publish_progress(redis_client, session_id, "cloud_upload", 1, 1, "Upload complete")

    cloud_job_key = f"{CLOUD_JOB_KEY_PREFIX}{session_id}"
    redis_client.hset(cloud_job_key, mapping={"pod_id": pod_id, "job_id": job_id, "base_url": base_url})
    redis_client.expire(cloud_job_key, CLOUD_JOB_TTL)
    return job_id


def _delete_remote_job(base_url: str, token: str, job_id: str) -> None:
    """Best-effort cleanup of the pod-side job directory."""
    try:
        httpx.delete(f"{base_url}/jobs/{job_id}", headers=_worker_headers(token), timeout=_POLL_TIMEOUT)
    except httpx.HTTPError as exc:
        logger.warning("Failed to delete remote job %s: %s", job_id, exc)


def _fetch_results(base_url: str, token: str, job_id: str) -> dict:
    last_error: Exception | None = None
    for _ in range(3):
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
        time.sleep(5)
    raise PodLostError(f"Could not fetch results for remote job {job_id}: {last_error}")


def _poll_job(
    redis_client: redis.Redis,
    rp: RunPodClient,
    base_url: str,
    token: str,
    pod_id: str,
    session_id: str,
    job_id: str,
) -> dict:
    """Poll the pod until the job finishes, mirroring progress into Redis.

    Returns the {"metrics", "poses", "warnings"} results dict on success;
    raises CloudJobFailed on a reported pipeline failure or PodLostError when
    the pod stops answering / disappears.
    """
    failures = 0
    while True:
        time.sleep(POLL_INTERVAL_SECONDS)
        try:
            resp = httpx.get(
                f"{base_url}/jobs/{job_id}",
                headers=_worker_headers(token),
                timeout=_POLL_TIMEOUT,
            )
        except httpx.HTTPError as exc:
            failures += 1
            if failures >= POLL_FAILURE_LIMIT:
                try:
                    pod = rp.get_pod(pod_id)
                except RunPodError:
                    pod = None
                if pod is None or pod.get("desiredStatus") != "RUNNING":
                    raise PodLostError(f"Pod {pod_id} is gone or not running") from exc
                if failures >= 2 * POLL_FAILURE_LIMIT:
                    raise PodLostError(
                        f"Pod {pod_id} reports RUNNING but its job server has been "
                        f"unreachable for {failures} polls"
                    ) from exc
            continue

        if resp.status_code == 404:
            # The in-memory registry lost the job: the pod (or container) restarted.
            raise PodLostError(f"Remote job {job_id} disappeared (pod restarted?)")
        if resp.status_code >= 400:
            failures += 1
            if failures >= POLL_FAILURE_LIMIT:
                raise PodLostError(f"Pod poll failing: HTTP {resp.status_code}: {resp.text[:300]}")
            continue
        failures = 0

        state = resp.json()
        progress = state.get("progress") or {}
        if progress.get("stage"):
            publish_progress(
                redis_client,
                session_id,
                str(progress["stage"]),
                int(progress.get("current", 0)),
                int(progress.get("total", 0)),
                str(progress.get("detail", "")),
            )

        job_status = state.get("status")
        if job_status == "complete":
            results = _fetch_results(base_url, token, job_id)
            _delete_remote_job(base_url, token, job_id)
            return results
        if job_status == "failed":
            error = state.get("error") or "Cloud grading failed (no error reported)"
            _delete_remote_job(base_url, token, job_id)
            raise CloudJobFailed(error)


# ---------------------------------------------------------------------------
# Results ingest (dispatcher -> local API)
# ---------------------------------------------------------------------------


def _post_ingest(session_id: str, kind: str, payload: dict) -> None:
    """POST to the API's /internal ingest endpoint, retrying transient errors."""
    url = f"{API_URL}/internal/sessions/{session_id}/{kind}"
    headers = {"X-Dispatch-Token": DISPATCH_TOKEN}
    last_error: Exception | None = None
    for attempt in range(INGEST_RETRIES):
        try:
            resp = httpx.post(url, json=payload, headers=headers, timeout=_INGEST_TIMEOUT)
        except httpx.HTTPError as exc:
            last_error = exc
        else:
            if resp.status_code < 300:
                return
            if 400 <= resp.status_code < 500:
                raise RuntimeError(
                    f"API rejected {kind} ingest for {session_id}: "
                    f"HTTP {resp.status_code}: {resp.text[:300]}"
                )
            last_error = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        delay = min(2 ** attempt * 2, 30)
        logger.warning(
            "Ingest %s for %s failed (attempt %d/%d): %s -- retrying in %ds",
            kind, session_id, attempt + 1, INGEST_RETRIES, last_error, delay,
        )
        time.sleep(delay)
    raise RuntimeError(f"Ingest {kind} for {session_id} failed after {INGEST_RETRIES} attempts") from last_error


def _handle_failure(redis_client: redis.Redis, session_id: str, error: str) -> None:
    """Report a cloud grading failure to the API; never raises."""
    try:
        _post_ingest(session_id, "failure", {"error": error, "grading_mode": GRADING_MODE})
    except Exception:
        logger.error("Could not persist failure for %s via API ingest", session_id, exc_info=True)
    clear_progress(redis_client, session_id)
    redis_client.delete(f"{CLOUD_JOB_KEY_PREFIX}{session_id}")


# ---------------------------------------------------------------------------
# Job processing
# ---------------------------------------------------------------------------


def _process_job(redis_client: redis.Redis, rp: RunPodClient, job: dict) -> None:
    session_id: str = job["session_id"]
    session_dir = Path(job.get("on_axis_path") or job["off_axis_path"]).parent

    try:
        artifacts = _collect_artifacts(session_dir)
    except (FileNotFoundError, OSError) as exc:
        logger.error("Session %s: %s", session_id, exc)
        _handle_failure(redis_client, session_id, str(exc))
        return

    results: dict | None = None
    try:
        for attempt in (1, 2):
            recreate = attempt > 1
            publish_progress(
                redis_client, session_id, "cloud_provision", 0, 1,
                "Restarting cloud GPU worker" if recreate else "Starting cloud GPU worker",
            )
            pod_id, base_url, token = _ensure_pod(redis_client, rp, recreate=recreate)
            publish_progress(redis_client, session_id, "cloud_provision", 1, 1, "Cloud GPU worker ready")
            try:
                job_id = _upload_job(redis_client, base_url, token, pod_id, job, artifacts)
                results = _poll_job(redis_client, rp, base_url, token, pod_id, session_id, job_id)
                break
            except PodLostError as exc:
                if attempt == 2:
                    raise
                logger.warning(
                    "Session %s: pod lost mid-job (%s); recreating once and resubmitting",
                    session_id,
                    exc,
                )
    except CloudJobFailed as exc:
        logger.error("Session %s: cloud grading FAILED:\n%s", session_id, exc)
        _handle_failure(redis_client, session_id, str(exc))
        return
    except Exception:
        tb = traceback.format_exc()
        logger.error("Session %s: cloud dispatch FAILED:\n%s", session_id, tb)
        _handle_failure(redis_client, session_id, tb)
        return

    publish_progress(redis_client, session_id, "complete", 1, 1)
    payload = {
        "metrics": results.get("metrics", {}),
        "poses": results.get("poses", []),
        "warnings": results.get("warnings", []),
        "grading_mode": GRADING_MODE,
    }
    try:
        _post_ingest(session_id, "results", payload)
        logger.info("Session %s: cloud grading complete, results ingested", session_id)
    except Exception:
        # Results exist on our side but could not be persisted; do NOT post a
        # failure (that could clobber a partially applied ingest). The session
        # can be retried from the UI.
        logger.error(
            "Session %s: results ingest failed permanently; session may remain "
            "in 'grading' until retried",
            session_id,
            exc_info=True,
        )
        clear_progress(redis_client, session_id)


def main() -> None:
    """Block on the Redis queue and dispatch cloud grading jobs forever."""
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    if not RUNPOD_API_KEY:
        logger.critical("RUNPOD_API_KEY is not set -- the dispatcher cannot manage pods. Exiting.")
        sys.exit(1)
    if not DISPATCH_TOKEN:
        logger.critical("DISPATCH_TOKEN is not set -- the dispatcher cannot ingest results. Exiting.")
        sys.exit(1)

    logger.info("Connecting to Redis at %s", REDIS_URL)
    redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    redis_client.ping()
    _recover_inflight_jobs(redis_client)

    rp = RunPodClient(RUNPOD_API_KEY, RUNPOD_API_URL)
    _startup_idle_check(redis_client, rp)
    logger.info("Redis connection OK -- waiting for jobs on '%s'", QUEUE_KEY)

    while not _shutdown:
        # BLMOVE with timeout allows checking shutdown flag between polls.
        # The job atomically moves to the processing list so it survives a
        # dispatcher crash; it is LREM'd once handled (see _recover_inflight_jobs).
        raw = redis_client.blmove(QUEUE_KEY, PROCESSING_KEY, timeout=5, src="RIGHT", dest="LEFT")
        if raw is None:
            _maybe_terminate_idle_pod(redis_client, rp)
            continue
        try:
            try:
                job: dict = json.loads(raw)
                session_id: str = job["session_id"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                logger.error("Malformed job message, skipping: %s (raw=%r)", exc, raw[:200] if raw else raw)
                continue

            if not job.get("on_axis_path") and not job.get("off_axis_path"):
                logger.error("Job for session %s missing both on_axis_path and off_axis_path, skipping", session_id)
                continue

            logger.info("Received cloud grading job for session %s", session_id)
            _touch_activity(redis_client)
            _process_job(redis_client, rp, job)
            _touch_activity(redis_client)
        finally:
            # Job handled (success or failure) -- drop it from the in-flight list.
            redis_client.lrem(PROCESSING_KEY, 1, raw)


if __name__ == "__main__":
    main()
