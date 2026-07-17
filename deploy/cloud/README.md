# Cloud Grading Setup (RunPod)

Phase 2 moves grading off the Jetson: the `dispatcher` service uploads each
session's exported artifacts to a GPU pod on RunPod, the pod runs the v2
pipeline (`app.cloud_server` + `run_v2_pipeline`), and the dispatcher posts
the results back into the local API. The Jetson is behind NAT, so all
traffic is outbound: dispatcher → pod (via the RunPod HTTP proxy) and
dispatcher → local API.

## 1. RunPod account + API key

1. Create an account at https://runpod.io and add credit.
2. Settings → API Keys → create a key with **pod create/read/terminate**
   permission. This key lives only on the Jetson (`RUNPOD_API_KEY`); the pod
   itself never receives it.

## 2. Network volume with model weights

Create a Network Volume (Storage → Network Volumes; ~10 GB is plenty) in a
datacenter that offers your GPU type, and note its ID (`RUNPOD_VOLUME_ID`).
The dispatcher mounts it at `/runpod-volume`. Populate it with the same
weights the Jetson uses (e.g. via a temporary cheap pod with the volume
attached):

```
/runpod-volume/models/
├── sam2/
│   └── sam2.1_hiera_large.pt
└── cotracker/
    └── scaled_offline.pth
```

Paths are overridable on the pod via `SAM2_MODEL_PATH`, `SAM2_CONFIG_PATH`
and `_COTRACKER_MODEL_PATH` (defaults baked into `Dockerfile.cloud`).

Note: RunPod network volumes are only offered in certain datacenters, and
availability on Community cloud is limited. If pod creation fails with a
volume/datacenter error, set `RUNPOD_CLOUD_TYPE=SECURE` (≈ $0.69/hr for a
4090) or pick a GPU type available in your volume's datacenter.

## 3. Build and push the cloud image

The cloud image is x86_64 (build on a workstation, or cross-build from the
Jetson with `--platform linux/amd64`):

```bash
cd services/grader
docker build -f Dockerfile.cloud -t <registry>/lap-trackr-grader-cloud:latest .
docker push <registry>/lap-trackr-grader-cloud:latest
```

No ZED SDK is included — the pipeline grades the exported MP4 + depth NPZ
artifacts, and all `pyzed` imports in the app are lazy.

## 4. Configure the Jetson

Add to `/etc/lap-trackr/.env` (or wherever your compose `.env` lives):

```bash
# Shared secret for dispatcher -> API results ingest
DISPATCH_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(32))")

RUNPOD_API_KEY=<your API key>
RUNPOD_IMAGE=<registry>/lap-trackr-grader-cloud:latest
RUNPOD_VOLUME_ID=<network volume id>

# Optional overrides (defaults shown)
RUNPOD_GPU_TYPE=NVIDIA GeForce RTX 4090
RUNPOD_CLOUD_TYPE=COMMUNITY
RUNPOD_POD_NAME=lap-trackr-grader
IDLE_TERMINATE_MINUTES=10
```

The dispatcher exits immediately with a clear log line if `RUNPOD_API_KEY`
or `DISPATCH_TOKEN` is missing, so only bring the service up once both are
set: `docker compose up -d --build dispatcher api`.

## 5. Enable the switch

```bash
CLOUD_GRADING=true
```

With `CLOUD_GRADING=true` the API pushes grading jobs onto the
`cloud_grading_jobs` queue (consumed by the dispatcher) instead of
`grading_jobs` (local grader). Default is `false`, so nothing changes until
you flip it. Flip it back at any time to return to local grading — the
dispatcher will drain whatever is already queued.

## Pod lifecycle & cost

- The dispatcher creates the pod on demand (name `lap-trackr-grader`),
  injecting a freshly generated `WORKER_TOKEN` env for bearer auth, and
  reuses it across jobs.
- After `IDLE_TERMINATE_MINUTES` (default 10) with an empty queue and no
  active job, the pod is terminated. The idle clock and the pod's token are
  persisted in Redis, so a dispatcher restart neither orphans a pod nor
  loses access to it.
- Community RTX 4090s run ≈ $0.34/hr. A typical session (upload + ~10–20 min
  of grading + idle window) lands around **$0.25–0.50/session**; the network
  volume adds ≈ $0.07/GB/month. First job after idle pays a cold-start
  (image pull + pod boot, a few minutes).
- If a pod dies mid-job, the dispatcher recreates it once and resubmits
  before reporting the session as failed.
