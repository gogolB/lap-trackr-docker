"""Post-grade artifact retention.

Once a session has an authoritative grade, the bulky export artifacts -- the
full-resolution left/right MP4s and the depth archive -- can be regenerated
from the SVO2 recording at any time, so they are safe to delete.  The SVO2
files, playback proxies, results, tip-init files, calibration, and metadata
are never touched.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger("grader.retention")

_CAMERAS = ("on_axis", "off_axis")


def cleanup_after_grade(session_dir: Path) -> dict:
    """Delete regenerable full-res artifacts for a graded session.

    For each camera, removes ``{cam}_left.mp4``, ``{cam}_right.mp4`` and
    ``{cam}_depth.npz`` -- but only when both the SVO2 source recording
    (``{cam}.svo2``) and the 720p playback proxy (``{cam}_proxy.mp4``) exist,
    so nothing is deleted that cannot be regenerated.

    Returns
    -------
    dict
        ``{"deleted": [...], "kept": [...], "freed_bytes": N}`` where the
        lists hold filenames of full-res artifacts that were removed or
        intentionally retained.
    """
    session_dir = Path(session_dir)
    deleted: list[str] = []
    kept: list[str] = []
    freed_bytes = 0

    for cam in _CAMERAS:
        candidates = [
            session_dir / f"{cam}_left.mp4",
            session_dir / f"{cam}_right.mp4",
            session_dir / f"{cam}_depth.npz",
        ]
        existing = [path for path in candidates if path.exists()]
        if not existing:
            continue

        svo2_path = session_dir / f"{cam}.svo2"
        proxy_path = session_dir / f"{cam}_proxy.mp4"
        missing = [path.name for path in (svo2_path, proxy_path) if not path.exists()]
        if missing:
            logger.info(
                "Keeping full-res artifacts for %s in %s (missing: %s)",
                cam,
                session_dir,
                ", ".join(missing),
            )
            kept.extend(path.name for path in existing)
            continue

        for path in existing:
            try:
                size = path.stat().st_size
                path.unlink()
            except OSError:
                logger.warning("Failed to delete %s", path, exc_info=True)
                kept.append(path.name)
                continue
            deleted.append(path.name)
            freed_bytes += size

    return {"deleted": deleted, "kept": kept, "freed_bytes": freed_bytes}
