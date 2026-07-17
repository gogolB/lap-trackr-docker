#!/usr/bin/env bash
#
# run_cloud.sh — Grade a session directory on a RunPod cloud GPU worker.
#
# Thin wrapper around services/grader/app/grade_cloud.py: activates the
# offline venv (see setup_offline.sh) and forwards all arguments.
#
# Required environment (RunPod-managed mode):
#   RUNPOD_API_KEY    RunPod API key with pod create/read/terminate permission
#   RUNPOD_IMAGE      Cloud grading image (services/grader/Dockerfile.cloud)
#   RUNPOD_VOLUME_ID  Network volume id with model weights (optional but
#                     recommended; the image has no weights baked in)
#
# Or skip RunPod entirely and target a running worker (e.g. a local docker
# run of the cloud image) with: --pod-url http://localhost:8000 --worker-token <token>
#
# Usage:
#   ./run_cloud.sh <session_dir> [options]
#   ./run_cloud.sh data/sessions/2025-01-15_10-30-00
#   ./run_cloud.sh data/sessions/2025-01-15_10-30-00 --dry-run
#   ./run_cloud.sh data/sessions/2025-01-15_10-30-00 --keep-pod
#   ./run_cloud.sh data/sessions/2025-01-15_10-30-00 --pod-url http://localhost:8000 --worker-token secret
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
GRADER_DIR="$SCRIPT_DIR/services/grader"

# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------

if [[ $# -lt 1 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
    echo "Usage: $0 <session_dir> [grade_cloud.py options]"
    echo ""
    echo "Arguments:"
    echo "  session_dir    Path to a session directory with the exported artifact bundle"
    echo ""
    echo "Common options (passed through to grade_cloud.py; see --help there for all):"
    echo "  --dry-run                  Validate the bundle and print the plan, no RunPod calls"
    echo "  --pod-name NAME            Pod name (default: lap-trackr-grader-offline)"
    echo "  --gpu-type TYPE            RunPod GPU type (default: NVIDIA GeForce RTX 4090)"
    echo "  --keep-pod                 Leave the pod running after grading"
    echo "  --pod-url URL              Target an existing worker directly (skips RunPod)"
    echo "  --worker-token TOKEN       Bearer token for --pod-url mode"
    echo "  --no-repack                Upload legacy depth archives without repacking"
    echo "  --force                    Overwrite existing results without backups"
    echo "  --timeout SECONDS          Overall job wall-clock limit (default: 7200)"
    echo ""
    echo "Environment:"
    echo "  RUNPOD_API_KEY, RUNPOD_IMAGE, RUNPOD_VOLUME_ID (see deploy/cloud/README.md)"
    exit 0
fi

SESSION_DIR="$1"
shift  # remaining args passed through to grade_cloud.py

# Resolve relative paths
if [[ ! "$SESSION_DIR" = /* ]]; then
    SESSION_DIR="$SCRIPT_DIR/$SESSION_DIR"
fi

if [[ ! -d "$SESSION_DIR" ]]; then
    echo "ERROR: Session directory not found: $SESSION_DIR" >&2
    exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
    echo "ERROR: Virtual environment not found. Run ./setup_offline.sh first." >&2
    exit 1
fi

# Activate venv
source "$VENV_DIR/bin/activate"

# ---------------------------------------------------------------------------
# Run the cloud grader
# ---------------------------------------------------------------------------

cd "$GRADER_DIR"

exec python -m app.grade_cloud "$SESSION_DIR" "$@"
