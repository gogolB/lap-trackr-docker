# Degraded local grading on the Jetson (Phase 3)

The Jetson AGX Orin (32 GB, aarch64/JetPack) cannot run the full v2 grading
pipeline (SAM2 + CoTracker). It *can* run the **v1 pipeline** — YOLO11-pose +
color detection with depth-map backprojection — as a **degraded** grade:

- **What you get**: the same six summary metrics and 3D trajectories, computed
  from noisier 2D tracks (no segmentation, no learned point tracking). Expect
  coarser trajectories; derivative metrics are hit hardest — **max jerk is
  inflated** and path length / economy of motion drift high. Treat the numbers
  as a preliminary preview, not a final grade.
- **How it is labelled**: results carry `grading_mode='local_degraded'` on the
  `grading_results` row. Both write paths (the local worker's
  `db.save_results` and the API's `/internal` ingest) enforce the same
  precedence: a successful `cloud_full` result is never overwritten by a
  degraded one, and an arriving `cloud_full` result always replaces the
  preview. The degraded worker also skips post-grade artifact cleanup and
  leaves `metrics.json`/`poses.json` untouched when a cloud grade already
  landed.

## Enabling it

The grader image switch lives in a compose overlay; it changes only the
grader service (`services/grader/Dockerfile.jetson`, l4t-pytorch base,
`PIPELINE_MODE=v1`):

```sh
docker compose -f docker-compose.yml -f docker-compose.jetson.yml up -d --build
```

Match the base image to the device's JetPack release before the first build:

```sh
cat /etc/nv_tegra_release       # e.g. "# R36 (release), REVISION: 2.0" -> L4T r36.2.0
# then in .env:
L4T_TAG=r36.2.0-pth2.1-py3      # closest tag from the NGC l4t-pytorch catalog
```

### Routing matrix (`.env`)

| `CLOUD_GRADING` | `LOCAL_PREVIEW` | Behaviour |
|---|---|---|
| `false` | (ignored) | Local v1 grading only (offline fallback). Results are `local_degraded`. |
| `true` | `false` | Cloud v2 only (current Phase 2 behaviour). |
| `true` | `true` | Job is pushed to **both** queues: the local v1 grade lands in seconds/minutes as a preview, the cloud v2 result replaces it when it arrives. |

`LOCAL_PREVIEW` is read by the API service and has no effect unless
`CLOUD_GRADING` is also true.

## Memory expectations

The v1 pipeline uses staged loading — one camera's frames at a time, freed
after that camera's overlay render — and **lazy depth**: pose estimation
reads a `LazyDepthSequence` view over the depth NPZ that decodes each frame
on access and keeps only a 4-frame LRU cache, so a session's float32 depth
never materializes in RAM. At 1080p with `FRAME_SAMPLE_INTERVAL=5` and
60 fps (720 sampled frames per camera per recorded minute):

- depth phase: ≤4 cached maps × ~7.9 MB × 2 cameras + decode buffers →
  **~O(100 MB)** total, independent of session length
- frames, one camera resident at a time: ~5.9 MB/frame → **~4.3 GB per
  recorded minute** — this is now the peak

| Session length | Peak (single-camera frame phase) |
|---|---|
| 2 min | ~8.5 GB |
| 3 min | ~12.8 GB |
| 5 min | ~21.3 GB |

So even a 5-minute 1080p session peaks around **21 GB** of frames plus the
worker's baseline (torch + YOLO, ~2–3 GB) — it fits within the Orin's 32 GB
alongside the other services with a few GB of headroom, versus ~40 GB for a
2-minute session before the fix (both cameras' frames *and* depth resident
simultaneously). For sessions much beyond 5 minutes, raise
`FRAME_SAMPLE_INTERVAL` (it must stay a multiple of the depth archive's
export stride).

Note: local grading reads the exported MP4 + depth NPZ artifacts (sessions
are always exported before grading), not the raw SVO2s.

## YOLO TensorRT export (optional)

Ultralytics loads `.engine` (TensorRT) files through the same `YOLO(path)`
constructor as `.pt` weights, so no code change is needed — just register the
engine as the active YOLO model. Export **on the device** (engines are not
portable across GPUs or TensorRT versions):

```sh
docker compose -f docker-compose.yml -f docker-compose.jetson.yml \
  exec grader yolo export model=/data/models/<model>.pt format=engine half=True
```

This writes `/data/models/<model>.engine`; register that path as the active
`yolo` model in the Models UI (or update the `ml_models` row) and the worker
picks it up on the next job.
