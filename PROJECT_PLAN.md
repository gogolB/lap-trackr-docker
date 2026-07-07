# Lap-Trackr — Architecture Review & Project Plan

*Drafted 2026-07-07. Covers: architecture review findings, three new features (Stream Deck,
cloud grading, results viewer/history), degraded local grading, and storage/compression work.*

## Locked decisions

| Topic | Decision |
|---|---|
| Stream Deck | Elgato MK.2 (15 keys), USB into the Jetson; acts as the most-recent web-login user |
| Cloud provider | RunPod Community tier, on-demand (not spot); ~$0.34/hr RTX 4090 |
| Cloud payload | **Exported artifacts** (compressed depth + left-eye MP4s + calibration + tip_init, ≈1.4 GB) — revised from SVO2 upload; keeps ZED SDK out of the cloud image |
| Cloud results | Written back to local Postgres: six summary metrics **and** full 3D trajectories |
| Scheduling | Self-draining on-demand pod: submit → upload (~20 s at gigabit) → pod starts if not running → drains queue → auto-terminates. No batch/rush distinction needed |
| Local grading | Degraded v1 pipeline (YOLO11-pose + color, no SAM2/CoTracker) on the Jetson as instant preview / offline fallback; cloud v2 result is authoritative |
| Roles | `trainee` / `instructor`; trainees see own history, instructors see all + cohort comparison |
| Storage | 1 TB drive, target 500 sessions. Steady state per graded session: SVO2 + 720p HEVC proxy ≈ 1.9 GB. **Strictly manual** deletion (UI controls + disk gauge; system never auto-deletes) |
| Student export | On-demand regeneration of the classic full float16 NPZ (and full MP4s) from stored SVO2 |
| Tip init | Stays on the Jetson (tip detection confirmed working there) |

## Architecture review — prioritized findings

### Critical (fix before or alongside feature work)

1. **Job loss on worker crash** — `worker.py:117`, `export_worker.py:126`. BRPOP is at-most-once:
   a crash after pop leaves the session stuck in `grading` forever. Move to `BRPOPLPUSH` +
   in-flight list + watchdog requeue. *Matters double once cloud is the only grading path.*
2. **SVO2 corruption on camera-service death mid-recording** — `camera_manager.py:306`. The
   encoder flush only runs via the FastAPI lifespan hook. Add SIGTERM handler, a
   `.recording_lock` sentinel reconciled at startup, and surface corrupted sessions to the API.
3. **JWT in URL query params** — `frontend/src/api/client.ts:202,542`. Tokens land in access
   logs/history/Referer. Use Authorization-header fetch → Blob for downloads; proxy sample
   frames through the authed path.
4. **Jetson grader is CPU-only** — `services/grader/Dockerfile` uses `python:3.10-slim`; no
   CUDA torch exists on PyPI for aarch64/JetPack. Add `Dockerfile.jetson` on an `l4t-pytorch`
   base (keep the slim one for cloud/x86).
5. **v1 pipeline peak RAM ~42 GB** — `pipeline.py:793`. Loads both cameras' frames *and* depth
   simultaneously. Adopt v2's deferred-depth pattern (`load_depth=False`, load depth maps just
   before pose estimation). Required for any local grading.

### High

6. **Stale-session sweep falsely fails recordings >30 min** — `api/app/main.py:228`. Sweep
   compares against `stopped_at`, not job start. Add `job_started_at` column and use it.
7. **Orphaned `downloading` model state after restart** — `routers/models.py:144`. Reset stale
   `downloading` → `failed` at startup; row-lock the download guard.
8. **Camera container over-privileged** — `docker-compose.yml:68`. Replace `/dev:/dev` with
   explicit `devices:`; drop `ipc: host`; add `no-new-privileges`.
9. **No disk-space preflight before recording** — `camera_manager.py:210`. Refuse to start
   below a threshold (default 20 GB); detect ZED `RECORDING_ERROR` distinctly; expose in
   `/status`. *Critical given the 90%-full steady state we're planning for.*
10. **Unpinned VCS deps** — `requirements.grader.txt`: SAM2/CoTracker track `main`. Pin SHAs.
11. **Event-loop blocking in async handlers** — `routers/sessions.py:357` (`shutil.rmtree`),
    `routers/models.py:228`, `routers/tip_init.py:52`. Wrap in `asyncio.to_thread`.
12. **Hard 401 redirect races** — `client.ts:38`. Concurrent pollers each force
    `window.location.href`; route through an AuthContext failure handler instead.

### Medium (fold into feature phases as files are touched)

- Per-request Redis connections in API handlers → lifespan-managed pool (`routers/sessions.py` et al.).
- Job push before DB commit in `stop_session`/`grade_session` → commit status first, push second.
- Progress hash left stale up to 1 h after completion (`worker.py:144`) → delete/short-expire on finish.
- `_publish_progress`/`_resolve_camera_config` duplicated between workers → extract `app/progress.py`.
- Two near-identical multi-GB ZED images (grader + exporter) → single image, `command:` override.
- numpy constraint conflict between `requirements.txt` (<1.25) and `requirements.grader.txt` (<2.0) → align.
- No healthchecks on grader/exporter workers → Redis-ping healthcheck + heartbeat key.
- SAM2 Pass 1 re-encodes frames to temp JPEGs (`pass1_sam2.py:33`) → pass MP4 path straight to `init_state`.
- All 4 MJPEG streams stay connected when hidden (`LiveView.tsx:335`) → render only visible feeds.
- `SessionDetail.tsx` (1002 lines) / `LiveView.tsx` (829) → extract `GradingProgressPanel`, `CalibrationPanel`.
- `systemd`: `Wants=` → `Requires=` for ZED daemons; bound `TimeoutStartSec`.
- Depth NPZ: exporter writes 5× more frames than the grader reads (superseded by Phase 1 format change).
- Filesystem paths leaked in `SessionOut`/`MLModelOut` → drop from schemas.
- GStreamer stderr pipe deadlock risk (`exporter.py:527`) → DEVNULL or drain thread.
- Misc duplication: `_transform_point` ×2, camera-config serializers ×2, date formatters ×3,
  private cross-module import of `_build_candidate_frame_indices`, env re-read in `pass1_sam2.py:194`.

## Phased plan

### Phase 0 — Reliability & hygiene (foundation)
Fix the critical/high list above: reliable job delivery (1), camera crash safety (2), JWT
URLs (3), stale sweep (6), model-download recovery (7), container privileges (8), disk
preflight (9), dependency pinning + numpy alignment + image dedup (10), async blocking (11),
401 handling (12), worker healthchecks, Redis pool, DB-before-queue ordering, progress-key
cleanup. Also: Alembic migration 007 (`users.role`, `grading_results.grading_mode`,
`sessions.job_started_at`) so later phases don't queue on schema changes.

### Phase 1 — Storage & export contract
- Compressed depth format: stride = sample interval (+ tip-init frames), uint16 millimeters,
  zstd; stride recorded in export metadata; loader validates compatibility.
- 720p HEVC playback proxy (NVENC) per camera, left eye.
- Post-grade cleanup: delete full MP4s + depth after authoritative grade lands; keep SVO2 +
  proxy + DB rows (~1.9 GB/session steady state).
- On-demand regeneration endpoints from SVO2: classic full float16 NPZ (student export),
  full-res MP4s, re-export for re-grading.
- Disk-usage API endpoint. No auto-eviction anywhere.

### Phase 2 — Cloud grading (primary grading path)
- Slim cloud image: CUDA runtime base + torch + SAM2/CoTracker/ultralytics + `app/` code
  (~4 GB compressed; no ZED SDK). Model weights on a RunPod network volume.
- `dispatcher` service on the Jetson: consumes `grading_jobs`, uploads artifact bundle,
  manages pod lifecycle via RunPod API (start if absent, self-draining, auto-terminate),
  polls job state, retries, falls back gracefully when offline.
- Results-ingest API endpoint (service-token auth, not user JWT): metrics + full 3D
  trajectories → Postgres; `grading_mode='cloud_full'`.
- Frontend: upload/cloud stages in the progress panel.
- Benchmark on a 4090 to calibrate cost (est. $0.25–0.50/session).

### Phase 3 — Degraded local grading
- `Dockerfile.jetson` on l4t-pytorch base (CUDA-enabled torch on the Orin).
- v1 memory fix: deferred depth loading; verify peak fits 32 GB at 1080p.
- YOLO11 TensorRT export for the Orin.
- Policy: local v1 preview runs immediately on submit (`grading_mode='local_degraded'`),
  cloud v2 replaces it when it arrives; viewer badges preliminary results; trends prefer
  cloud results and never silently mix modes.

### Phase 4 — Results viewer & roles
- `require_instructor` dependency; ownership helper that widens for instructors; role-aware
  `ProtectedRoute`, nav filtering, `username` on session payloads for instructor lists.
- Trainee history page: per-metric trend lines across sessions (Recharts).
- Instructor dashboard: trainee list, per-trainee trends, cohort comparison vs class average.
- Disk gauge UI + instructor-only session artifact delete/export controls.
- Refactors as touched: extract progress panel, format utils, confirm-button component.

### Phase 5 — Stream Deck
- `streamdeck` service (python-elgato-streamdeck), `devices:` passthrough + host udev rule
  (vendor 0fd9), API access via internal network.
- "Station user" concept in the API: most recent web login claims the station; deck renders
  the username on a key.
- Stateful pages: idle (start/calibrate/user), recording (stop/elapsed), post-session
  (grade/retry/download); live REC + grading-progress rendering from the progress hash.

**Sequencing rationale:** Phase 0 protects everything that follows (cloud grading amplifies
queue-reliability and disk-safety bugs). Phase 1 defines the artifact contract Phase 2 uploads
and Phase 5's capacity display reads. Phase 3 reuses Phase 2's `grading_mode` plumbing.
Phase 4 is independent after migration 007 and can interleave. The deck lands last because
every key is just a call to an API action the earlier phases create.
