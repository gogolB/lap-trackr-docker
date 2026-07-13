"""Key layout, colors and page composition for the 15-key Stream Deck MK.2.

Physical grid (key indices):

    [ 0][ 1][ 2][ 3][ 4]
    [ 5][ 6][ 7][ 8][ 9]
    [10][11][12][13][14]

All pages share the same anchors so the operator's muscle memory holds:
user top-left, state top-center, disk top-right, the single action key in
the dead center, results bottom-left, detail text bottom-center.
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.render import Tile, truncate

COLS = 5
ROWS = 3
KEY_COUNT = COLS * ROWS

# ── Key anchors ──────────────────────────────────────────────────────
KEY_USER = 0     # station username (or "NO USER")
KEY_STATE = 2    # page/state indicator (REC / EXPORT / GRADE / FAILED ...)
KEY_DISK = 4     # disk gauge (red >= 90% used)
KEY_INFO_A = 6   # elapsed time (recording) / percent (busy)
KEY_ACTION = 7   # the single action: START / STOP / GRADE / RETRY
KEY_INFO_B = 8   # stage name / short hint
KEY_RESULT = 10  # latest graded result (total_time + PRELIM/FINAL)
KEY_DETAIL = 12  # progress detail / longer hint
KEY_CLOUD = 14   # cloud-grading indicator

# ── Colors ───────────────────────────────────────────────────────────
BG = "#101010"
FG = "#e6e6e6"
FG_DIM = "#606060"
GREEN = "#1d7a34"
RED = "#b3261e"
BLUE = "#1f5aa8"
ORANGE = "#c2661a"
YELLOW = "#c9a227"  # 2-press confirm
DISK_WARN_PERCENT = 90.0

# Behaviour constants shared with the main loop.
DEBOUNCE_SECONDS = 0.3
CONFIRM_WINDOW_SECONDS = 3.0
FLASH_SECONDS = 3.0
CONFIRM_ACTIONS = {"start", "stop"}  # avoid accidental session churn

CONFIRM_TILE = Tile(lines=("PRESS", "AGAIN"), bg=YELLOW, fg="#111111", big=True)


def resolve_page(status: dict | None) -> str:
    """Map a GET /station/status payload to a deck page name."""
    if status is None:
        return "offline"
    active = status.get("active_session")
    if active:
        state = active.get("status")
        if state == "recording":
            return "recording"
        if state in ("exporting", "grading"):
            return "busy"
        if state == "awaiting_init":
            return "awaiting_init"
    last = status.get("last_session")
    if last and last.get("status") == "completed":
        return "post_grade"
    if last and last.get("status") in ("failed", "export_failed"):
        return "post_retry"
    return "idle"


def format_elapsed(started_at_iso: str | None) -> str:
    """Local mm:ss (or h:mm:ss) clock since ``started_at``; ticks between polls."""
    if not started_at_iso:
        return "--:--"
    try:
        started = datetime.fromisoformat(started_at_iso)
    except ValueError:
        return "--:--"
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    seconds = max(int((datetime.now(timezone.utc) - started).total_seconds()), 0)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _user_tile(status: dict) -> Tile:
    user = status.get("station_user")
    if not user:
        return Tile(lines=("NO USER", "log in", "first"), fg=FG_DIM)
    return Tile(lines=("USER", truncate(user.get("username", "?"), 11)))


def _disk_tile(status: dict) -> Tile:
    disk = status.get("disk") or {}
    total = disk.get("total_bytes") or 0
    used = disk.get("used_bytes") or 0
    free = disk.get("free_bytes") or 0
    percent = (used / total * 100) if total else 0.0
    full = percent >= DISK_WARN_PERCENT
    return Tile(
        lines=("DISK", f"{percent:.0f}%", f"{free / 1e9:.0f}G free"),
        bg=RED if full else BG,
        fg="#ffffff" if full else FG,
    )


def _result_tile(status: dict) -> Tile:
    result = status.get("latest_result")
    if not result:
        return Tile(lines=("LAST", "—"), fg=FG_DIM)
    total_time = result.get("total_time")
    time_text = f"{total_time:.1f}s" if total_time is not None else "n/a"
    mode = "PRELIM" if result.get("grading_mode") == "local_degraded" else "FINAL"
    return Tile(lines=("LAST", time_text, mode))


def _cloud_tile(status: dict) -> Tile:
    if status.get("cloud_grading"):
        return Tile(lines=("CLOUD", "grading"), fg=FG_DIM)
    return Tile()


def build_tiles(
    status: dict | None, page: str, blink: bool = False
) -> tuple[dict[int, Tile], dict[int, str]]:
    """Compose a page.

    Returns ``(tiles, actions)``: key index -> Tile for every key on the
    deck (missing keys render blank), and key index -> action name for the
    keys that do something when pressed.
    """
    tiles: dict[int, Tile] = {}
    actions: dict[int, str] = {}

    if status is None:  # offline page: API unreachable
        tiles[KEY_STATE] = Tile(lines=("API?",), bg=RED, fg="#ffffff", big=True)
        tiles[KEY_DETAIL] = Tile(lines=("waiting for", "lap-trackr", "API..."), fg=FG_DIM)
        return tiles, actions

    tiles[KEY_USER] = _user_tile(status)
    tiles[KEY_DISK] = _disk_tile(status)
    tiles[KEY_CLOUD] = _cloud_tile(status)

    active = status.get("active_session") or {}
    progress = status.get("progress") or {}

    if page == "idle":
        tiles[KEY_RESULT] = _result_tile(status)
        if status.get("station_user"):
            tiles[KEY_ACTION] = Tile(lines=("START",), bg=GREEN, fg="#ffffff", big=True)
            actions[KEY_ACTION] = "start"
        else:
            # Disabled/dimmed: no station user has claimed the bench yet.
            tiles[KEY_ACTION] = Tile(lines=("START", "log in first"), bg="#1a1a1a", fg=FG_DIM, big=True)

    elif page == "recording":
        tiles[KEY_STATE] = Tile(
            lines=("● REC",), bg=RED if blink else BG, fg="#ffffff" if blink else RED, big=True
        )
        tiles[KEY_INFO_A] = Tile(
            lines=(format_elapsed(active.get("started_at")), "elapsed"), big=True
        )
        tiles[KEY_ACTION] = Tile(lines=("STOP",), bg=RED, fg="#ffffff", big=True)
        actions[KEY_ACTION] = "stop"
        tiles[KEY_DETAIL] = Tile(lines=(truncate(active.get("name", ""), 12),), fg=FG_DIM)

    elif page == "busy":
        busy_kind = "EXPORT" if active.get("status") == "exporting" else "GRADE"
        tiles[KEY_STATE] = Tile(lines=(busy_kind, "-ING"), bg=BLUE, fg="#ffffff")
        percent = progress.get("percent")
        tiles[KEY_INFO_A] = Tile(
            lines=(f"{percent:.0f}%" if percent is not None else "…", "done"), big=True
        )
        stage = progress.get("stage") or ""
        tiles[KEY_INFO_B] = Tile(lines=("stage", truncate(stage, 11)) if stage else ())
        detail = progress.get("detail") or ""
        if detail:
            tiles[KEY_DETAIL] = Tile(
                lines=tuple(truncate(part, 12) for part in detail.split()[:3]),
                fg=FG_DIM,
            )

    elif page == "awaiting_init":
        tiles[KEY_STATE] = Tile(lines=("TIP", "INIT"), bg=BLUE, fg="#ffffff")
        tiles[KEY_DETAIL] = Tile(lines=("click tips", "in the", "web UI"), fg=FG_DIM)

    elif page == "post_grade":
        tiles[KEY_STATE] = Tile(lines=("READY",), fg=FG)
        tiles[KEY_RESULT] = _result_tile(status)
        tiles[KEY_ACTION] = Tile(lines=("GRADE",), bg=BLUE, fg="#ffffff", big=True)
        actions[KEY_ACTION] = "grade"

    elif page == "post_retry":
        last = status.get("last_session") or {}
        failed_kind = "EXPORT" if last.get("status") == "export_failed" else "GRADING"
        tiles[KEY_STATE] = Tile(lines=("FAILED", failed_kind), bg=RED, fg="#ffffff")
        tiles[KEY_ACTION] = Tile(lines=("RETRY",), bg=ORANGE, fg="#ffffff", big=True)
        actions[KEY_ACTION] = "retry"

    return tiles, actions
