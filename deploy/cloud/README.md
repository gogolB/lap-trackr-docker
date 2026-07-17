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

## Grading from a workstation (no Jetson)

When the Jetson (and its Redis/API/dispatcher stack) is down or you just have
session dirs scp'd to a workstation (`data/sessions/<timestamp>/`), the
standalone CLI drives the same cloud worker directly — no Redis, no
PostgreSQL. It is also the test harness for the cloud image.

Setup (once, same venv as offline grading):

```bash
./setup_offline.sh            # installs httpx + zstandard alongside the grader deps

export RUNPOD_API_KEY=<your API key>
export RUNPOD_IMAGE=<registry>/lap-trackr-grader-cloud:latest
export RUNPOD_VOLUME_ID=<network volume id>
```

### Mode 1: RunPod-managed pod

```bash
./run_cloud.sh data/sessions/<session_dir> --dry-run   # validate bundle + plan first
./run_cloud.sh data/sessions/<session_dir>
```

The CLI creates (or reuses) a pod named **`lap-trackr-grader-offline`** —
deliberately a different name from the dispatcher's `lap-trackr-grader`, so
workstation runs never fight the Jetson over the same pod. A fresh
`WORKER_TOKEN` is generated per created pod and remembered in
`~/.lap-trackr/cloud_pods.json` so later runs (or `--keep-pod`) can reuse it.
Pods this CLI created are terminated when the run finishes; pre-existing
pods (or `--keep-pod`) are left running — and keep billing until terminated.

### Mode 2: direct worker URL (local cloud-image testing)

Run the cloud image anywhere (e.g. locally) and point the CLI at it,
skipping RunPod entirely:

```bash
docker run --rm -p 8000:8000 -e WORKER_TOKEN=secret \
  <registry>/lap-trackr-grader-cloud:latest

./run_cloud.sh data/sessions/<session_dir> --pod-url http://localhost:8000 --worker-token secret
```

### Legacy depth repack

Old exports store depth as float16 for *every* frame (~8.5 GB per camera).
The CLI detects these legacy archives and, by default, repacks them locally
to the compact v1 format before upload — every `FRAME_SAMPLE_INTERVAL`-th
frame plus the tip-init sample frames, uint16-millimetres + zstd — typically
under 1 GB. The repacked file is a temp copy used for the upload only; the
original archive is never modified. Control with `--repack/--no-repack` and
`--repack-stride` (must match the grading sample interval).

### Cost note

Same economics as dispatcher-driven grading (≈ $0.34/hr for a Community
RTX 4090, ~$0.25–0.50/session), but there is no idle-terminate loop: the CLI
terminates its own pod at the end of the run. If you use `--keep-pod` or
target a pre-existing pod, **you** are the idle-terminate loop — remember to
kill the pod when done.
