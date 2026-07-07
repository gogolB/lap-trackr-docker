"""SVO2 → MP4 (left/right eyes) + NPZ (depth frames) exporter.

Converts ZED proprietary SVO2 recordings into portable formats for
offline playback and analysis on machines without the ZED SDK.

Depth archive format (``{cam}_depth.npz``, version 1):
    A ZIP_STORED zipfile containing one ``frame_{idx:06d}.npy.zst`` entry per
    stored frame -- ``np.save`` bytes of a uint16 millimetres array compressed
    with zstandard.  A value of 0 means *invalid* depth (NaN/inf, <= 0, or
    beyond the ~65.5 m uint16 range).  Only every ``FRAME_SAMPLE_INTERVAL``-th
    frame is stored (the grader's sampling stride), plus the tip-init sample
    frames.  A ``meta.json`` entry records the contract::

        {"version": 1, "dtype": "uint16_mm", "stride": N,
         "extra_frames": [...], "total_frames": M}

Legacy archives (pre-version-1) stored every frame as float16 ``.npy`` with
no ``meta.json``; the loader in :mod:`app.svo_loader` handles both.
"""

from __future__ import annotations

import io
import json
import logging
import subprocess
import sys
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import zstandard

from app.camera_transform import apply_transforms, get_camera_transform, transformed_dimensions
from app.color_detector import analyze_tip_frame
from app.config import FRAME_SAMPLE_INTERVAL

logger = logging.getLogger("grader.exporter")
_TARGET_BITRATE = 20_000_000
_PROXY_TARGET_BITRATE = 4_000_000
_PROXY_MAX_HEIGHT = 720
_SAMPLE_FRAME_COUNT = 3
_SAMPLE_CANDIDATE_BUDGET = 60
_MIN_SAMPLE_FRAME_SCORE = 0.9
_DEPTH_FORMAT_VERSION = 1
_DEPTH_MAX_MM = 65535  # uint16 ceiling (~65.5 m); deeper readings are invalid
_DEPTH_ZSTD_LEVEL = 9


@dataclass(frozen=True)
class _SampleCandidate:
    frame_idx: int
    score: float
    detected_tips: int


class ExportCancelledError(RuntimeError):
    """Raised when an export job is cancelled mid-run."""


def export_svo2(
    svo2_path: str,
    on_progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    camera_config: dict | None = None,
) -> dict:
    """Export a single SVO2 file to MP4 (left/right eyes) + NPZ (depth).

    Parameters
    ----------
    svo2_path : str
        Absolute path to the ``.svo2`` file.

    Returns
    -------
    dict
        ``{"mp4_path": ..., "npz_path": ..., "frame_count": int}``
    """
    import pyzed.sl as sl

    path = Path(svo2_path)
    session_dir = path.parent
    cam_name = path.stem  # "on_axis" or "off_axis"
    transform = get_camera_transform(camera_config, cam_name)

    left_mp4_path = session_dir / f"{cam_name}_left.mp4"
    right_mp4_path = session_dir / f"{cam_name}_right.mp4"
    proxy_mp4_path = session_dir / f"{cam_name}_proxy.mp4"
    npz_path = session_dir / f"{cam_name}_depth.npz"
    export_meta_path = session_dir / f"{cam_name}_export.json"

    zed = sl.Camera()
    init = sl.InitParameters()
    init.set_from_svo_file(svo2_path)
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER

    status = zed.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Failed to open SVO2 '{svo2_path}': {status}")

    total_frames = zed.get_svo_number_of_frames()
    if total_frames <= 0:
        total_frames = 0

    left_writer = None
    right_writer = None
    proxy_writer = None
    depth_zip = None
    success = False
    try:
        info = zed.get_camera_information()
        w = int(info.camera_configuration.resolution.width)
        h = int(info.camera_configuration.resolution.height)
        fps = int(info.camera_configuration.fps)
        if fps <= 0:
            fps = 30
        out_w, out_h = transformed_dimensions(w, h, transform)
        proxy_w, proxy_h = _proxy_dimensions(out_w, out_h)

        left_writer = _create_writer(left_mp4_path, fps, out_w, out_h)
        right_writer = _create_writer(right_mp4_path, fps, out_w, out_h)
        proxy_writer = _create_proxy_writer(proxy_mp4_path, fps, proxy_w, proxy_h)
        depth_zip = zipfile.ZipFile(
            npz_path,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        )

        left_image = sl.Mat()
        right_image = sl.Mat()
        depth = sl.Mat()

        # Depth is stored only at the grader's sampling stride, plus tip-init
        # sample frames.  Sample selection happens after the loop (it reads
        # the finished left MP4), so compressed depth for the bounded set of
        # sample *candidates* is buffered here and the selected off-stride
        # frames are appended to the archive afterwards.
        depth_stride = max(int(FRAME_SAMPLE_INTERVAL), 1)
        depth_compressor = zstandard.ZstdCompressor(level=_DEPTH_ZSTD_LEVEL)
        candidate_indices = set(_build_candidate_frame_indices(total_frames))
        candidate_indices.update(_fallback_sample_indices(total_frames))
        buffered_depth: dict[int, bytes] = {}
        written_depth_indices: set[int] = set()

        frame_idx = 0

        runtime = sl.RuntimeParameters()
        left_view = sl.VIEW.RIGHT if transform["swap_eyes"] else sl.VIEW.LEFT
        right_view = sl.VIEW.LEFT if transform["swap_eyes"] else sl.VIEW.RIGHT
        depth_measure, use_right_depth = _resolve_depth_measure(sl, transform, cam_name)

        while zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            if should_cancel and should_cancel():
                raise ExportCancelledError(f"Export cancelled for session file '{svo2_path}'")

            zed.retrieve_image(left_image, left_view)
            zed.retrieve_image(right_image, right_view)

            left_bgr = apply_transforms(left_image.get_data()[:, :, :3].copy(), transform)
            right_bgr = apply_transforms(right_image.get_data()[:, :, :3].copy(), transform)
            left_writer.write(left_bgr)
            right_writer.write(right_bgr)

            if proxy_writer is not None:
                try:
                    if (proxy_w, proxy_h) != (out_w, out_h):
                        proxy_bgr = cv2.resize(
                            left_bgr, (proxy_w, proxy_h), interpolation=cv2.INTER_AREA
                        )
                    else:
                        proxy_bgr = left_bgr
                    proxy_writer.write(proxy_bgr)
                except Exception:
                    # The proxy is additive -- never let it sink the export.
                    logger.warning(
                        "Proxy encode failed at frame %d for %s; continuing without proxy",
                        frame_idx,
                        proxy_mp4_path,
                        exc_info=True,
                    )
                    _discard_writer(proxy_writer)
                    proxy_writer = None
                    _safe_unlink(proxy_mp4_path)

            on_stride = frame_idx % depth_stride == 0
            if on_stride or frame_idx in candidate_indices:
                zed.retrieve_measure(depth, depth_measure)
                depth_arr = apply_transforms(
                    depth.get_data().copy().astype(np.float32),
                    transform,
                )
                if on_stride:
                    _write_depth_frame(depth_zip, frame_idx, depth_arr, depth_compressor)
                    written_depth_indices.add(frame_idx)
                else:
                    buffered_depth[frame_idx] = _encode_depth_frame(depth_arr, depth_compressor)
            frame_idx += 1

            if frame_idx % 10 == 0:
                if on_progress:
                    on_progress(frame_idx, total_frames)
                logger.info("Progress: %d / %d frames", frame_idx, total_frames)

        if on_progress:
            on_progress(frame_idx, max(total_frames, frame_idx, 1))

        left_writer.release()
        left_writer = None
        right_writer.release()
        right_writer = None
        if proxy_writer is not None:
            try:
                proxy_writer.release()
            except Exception:
                logger.warning(
                    "Failed to finalize proxy %s; continuing without proxy",
                    proxy_mp4_path,
                    exc_info=True,
                )
                _safe_unlink(proxy_mp4_path)
            proxy_writer = None

        logger.info(
            "Exported %s: %d frames → %s + %s",
            svo2_path,
            frame_idx,
            left_mp4_path,
            npz_path,
        )

        # Extract sample frames from the left-eye video for tip initialization.
        sample_frames = _extract_sample_frames(str(left_mp4_path), session_dir, cam_name, frame_idx)
        sample_paths = [entry["path"] for entry in sample_frames]

        # Every sample-manifest frame needs a depth entry: append the selected
        # off-stride frames (buffered above, or re-grabbed by seeking the SVO)
        # and record them in the archive metadata.
        extra_depth_frames: list[int] = []
        for entry in sample_frames:
            sample_idx = int(entry["frame_idx"])
            if sample_idx in written_depth_indices:
                continue
            payload = buffered_depth.get(sample_idx)
            if payload is None:
                payload = _grab_depth_payload(
                    zed, sl, sample_idx, depth_measure, transform, depth_compressor
                )
            if payload is None:
                logger.error(
                    "No depth available for sample frame %d in %s; "
                    "the grader will substitute zeros for this frame",
                    sample_idx,
                    npz_path,
                )
                continue
            depth_zip.writestr(f"frame_{sample_idx:06d}.npy.zst", payload)
            written_depth_indices.add(sample_idx)
            extra_depth_frames.append(sample_idx)

        depth_meta = {
            "version": _DEPTH_FORMAT_VERSION,
            "dtype": "uint16_mm",
            "stride": depth_stride,
            "extra_frames": sorted(extra_depth_frames),
            "total_frames": frame_idx,
        }
        depth_zip.writestr("meta.json", json.dumps(depth_meta))
        depth_zip.close()
        depth_zip = None

        result = {
            "mp4_path": str(left_mp4_path),
            "left_mp4_path": str(left_mp4_path),
            "right_mp4_path": str(right_mp4_path),
            "mp4_paths": [str(left_mp4_path), str(right_mp4_path)],
            "npz_path": str(npz_path),
            "proxy_path": str(proxy_mp4_path) if proxy_mp4_path.exists() else None,
            "frame_count": frame_idx,
            "sample_paths": sample_paths,
            "sample_frames": sample_frames,
        }
        export_meta = {
            "camera": cam_name,
            "transforms_applied": True,
            "depth_format": "uint16_mm_zstd",
            "depth_format_version": _DEPTH_FORMAT_VERSION,
            "depth_stride": depth_stride,
            "depth_extra_frames": sorted(extra_depth_frames),
            "swap_eyes_applied": bool(transform["swap_eyes"]),
            "rotation": int(transform["rotation"]),
            "flip_h": bool(transform["flip_h"]),
            "flip_v": bool(transform["flip_v"]),
            "left_eye_source": "right" if transform["swap_eyes"] else "left",
            "right_eye_source": "left" if transform["swap_eyes"] else "right",
            "depth_eye_source": "right" if use_right_depth else "left",
            "sample_frames": [
                {
                    "filename": entry["filename"],
                    "frame_idx": int(entry["frame_idx"]),
                }
                for entry in sample_frames
            ],
        }
        export_meta_path.write_text(json.dumps(export_meta, indent=2))
        success = True
        return result
    finally:
        release_errors: list[str] = []
        if depth_zip is not None:
            try:
                depth_zip.close()
            except Exception as exc:
                release_errors.append(f"depth archive: {exc}")
                logger.warning("Failed to close depth archive", exc_info=True)
        if left_writer is not None:
            try:
                left_writer.release()
            except Exception as exc:
                release_errors.append(f"left writer: {exc}")
                logger.warning("Failed to release left VideoWriter", exc_info=True)
        if right_writer is not None:
            try:
                right_writer.release()
            except Exception as exc:
                release_errors.append(f"right writer: {exc}")
                logger.warning("Failed to release right VideoWriter", exc_info=True)
        if proxy_writer is not None:
            try:
                proxy_writer.release()
            except Exception:
                # The proxy is best-effort; never turn its failure into an
                # export error.
                logger.warning("Failed to release proxy writer", exc_info=True)
        try:
            zed.close()
        except Exception:
            logger.warning("Failed to close ZED camera", exc_info=True)
        if not success:
            _safe_unlink(left_mp4_path)
            _safe_unlink(right_mp4_path)
            _safe_unlink(proxy_mp4_path)
            _safe_unlink(npz_path)
            _safe_unlink(export_meta_path)
        if release_errors and sys.exc_info()[0] is None:
            raise RuntimeError("Failed to finalize export writers: " + "; ".join(release_errors))


def export_full_mp4(
    svo2_path: str,
    on_progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    camera_config: dict | None = None,
) -> dict:
    """Regenerate only the full-resolution left/right MP4s from an SVO2.

    Used by the regenerate path after post-grade retention has deleted the
    originals.  Writes ``{cam}_left.mp4`` and ``{cam}_right.mp4`` and nothing
    else -- the proxy, depth archive, sample frames, tip-init files, and
    export metadata are never touched.
    """
    import pyzed.sl as sl

    path = Path(svo2_path)
    session_dir = path.parent
    cam_name = path.stem  # "on_axis" or "off_axis"
    transform = get_camera_transform(camera_config, cam_name)

    left_mp4_path = session_dir / f"{cam_name}_left.mp4"
    right_mp4_path = session_dir / f"{cam_name}_right.mp4"

    zed = sl.Camera()
    init = sl.InitParameters()
    init.set_from_svo_file(svo2_path)
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NONE  # video-only: skip the depth compute
    init.coordinate_units = sl.UNIT.METER

    status = zed.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Failed to open SVO2 '{svo2_path}': {status}")

    total_frames = max(zed.get_svo_number_of_frames(), 0)

    left_writer = None
    right_writer = None
    success = False
    try:
        info = zed.get_camera_information()
        w = int(info.camera_configuration.resolution.width)
        h = int(info.camera_configuration.resolution.height)
        fps = int(info.camera_configuration.fps)
        if fps <= 0:
            fps = 30
        out_w, out_h = transformed_dimensions(w, h, transform)

        left_writer = _create_writer(left_mp4_path, fps, out_w, out_h)
        right_writer = _create_writer(right_mp4_path, fps, out_w, out_h)

        left_image = sl.Mat()
        right_image = sl.Mat()
        runtime = sl.RuntimeParameters()
        left_view = sl.VIEW.RIGHT if transform["swap_eyes"] else sl.VIEW.LEFT
        right_view = sl.VIEW.LEFT if transform["swap_eyes"] else sl.VIEW.RIGHT

        frame_idx = 0
        while zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            if should_cancel and should_cancel():
                raise ExportCancelledError(
                    f"Regeneration cancelled for session file '{svo2_path}'"
                )

            zed.retrieve_image(left_image, left_view)
            zed.retrieve_image(right_image, right_view)
            left_writer.write(
                apply_transforms(left_image.get_data()[:, :, :3].copy(), transform)
            )
            right_writer.write(
                apply_transforms(right_image.get_data()[:, :, :3].copy(), transform)
            )
            frame_idx += 1

            if frame_idx % 10 == 0 and on_progress:
                on_progress(frame_idx, total_frames)

        if on_progress:
            on_progress(frame_idx, max(total_frames, frame_idx, 1))

        left_writer.release()
        left_writer = None
        right_writer.release()
        right_writer = None

        logger.info(
            "Regenerated full-res MP4s for %s: %d frames → %s + %s",
            svo2_path,
            frame_idx,
            left_mp4_path,
            right_mp4_path,
        )
        success = True
        return {
            "left_mp4_path": str(left_mp4_path),
            "right_mp4_path": str(right_mp4_path),
            "frame_count": frame_idx,
        }
    finally:
        release_errors: list[str] = []
        if left_writer is not None:
            try:
                left_writer.release()
            except Exception as exc:
                release_errors.append(f"left writer: {exc}")
                logger.warning("Failed to release left VideoWriter", exc_info=True)
        if right_writer is not None:
            try:
                right_writer.release()
            except Exception as exc:
                release_errors.append(f"right writer: {exc}")
                logger.warning("Failed to release right VideoWriter", exc_info=True)
        try:
            zed.close()
        except Exception:
            logger.warning("Failed to close ZED camera", exc_info=True)
        if not success:
            _safe_unlink(left_mp4_path)
            _safe_unlink(right_mp4_path)
        if release_errors and sys.exc_info()[0] is None:
            raise RuntimeError(
                "Failed to finalize regenerated MP4 writers: " + "; ".join(release_errors)
            )


def export_classic_depth_npz(
    svo2_path: str,
    on_progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    camera_config: dict | None = None,
) -> dict:
    """Regenerate the legacy full-frame depth archive from an SVO2.

    Writes ``{cam}_depth_full.npz`` in the pre-version-1 format expected by
    external tooling (the student-export path): one float16 metres
    ``frame_{idx:06d}.npy`` entry (``np.save`` bytes) for *every* frame,
    ZIP_DEFLATED, with no ``meta.json``.  Written alongside -- never over --
    the compact v1 ``{cam}_depth.npz`` stride archive.
    """
    import pyzed.sl as sl

    path = Path(svo2_path)
    session_dir = path.parent
    cam_name = path.stem  # "on_axis" or "off_axis"
    transform = get_camera_transform(camera_config, cam_name)

    npz_path = session_dir / f"{cam_name}_depth_full.npz"

    zed = sl.Camera()
    init = sl.InitParameters()
    init.set_from_svo_file(svo2_path)
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER

    status = zed.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Failed to open SVO2 '{svo2_path}': {status}")

    total_frames = max(zed.get_svo_number_of_frames(), 0)

    depth_zip = None
    success = False
    try:
        depth_zip = zipfile.ZipFile(
            npz_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            allowZip64=True,
        )

        depth = sl.Mat()
        runtime = sl.RuntimeParameters()
        depth_measure, _ = _resolve_depth_measure(sl, transform, cam_name)

        frame_idx = 0
        while zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            if should_cancel and should_cancel():
                raise ExportCancelledError(
                    f"Regeneration cancelled for session file '{svo2_path}'"
                )

            zed.retrieve_measure(depth, depth_measure)
            depth_arr = apply_transforms(
                depth.get_data().copy().astype(np.float32),
                transform,
            )
            _write_legacy_depth_frame(depth_zip, frame_idx, depth_arr)
            frame_idx += 1

            if frame_idx % 10 == 0 and on_progress:
                on_progress(frame_idx, total_frames)

        if on_progress:
            on_progress(frame_idx, max(total_frames, frame_idx, 1))

        depth_zip.close()
        depth_zip = None

        logger.info(
            "Regenerated legacy depth archive for %s: %d frames → %s",
            svo2_path,
            frame_idx,
            npz_path,
        )
        success = True
        return {"npz_path": str(npz_path), "frame_count": frame_idx}
    finally:
        if depth_zip is not None:
            try:
                depth_zip.close()
            except Exception:
                logger.warning("Failed to close legacy depth archive", exc_info=True)
        try:
            zed.close()
        except Exception:
            logger.warning("Failed to close ZED camera", exc_info=True)
        if not success:
            _safe_unlink(npz_path)


def _resolve_depth_measure(sl, transform: dict, cam_name: str):
    """Pick the depth measure matching the exported left eye (see swap_eyes)."""
    use_right_depth = bool(transform["swap_eyes"]) and hasattr(sl.MEASURE, "DEPTH_RIGHT")
    if transform["swap_eyes"] and not use_right_depth:
        logger.warning(
            "swap_eyes enabled for %s but DEPTH_RIGHT is unavailable; using left-eye depth",
            cam_name,
        )
    return (sl.MEASURE.DEPTH_RIGHT if use_right_depth else sl.MEASURE.DEPTH), use_right_depth


def _write_legacy_depth_frame(
    depth_zip: zipfile.ZipFile, frame_idx: int, depth_arr: np.ndarray
) -> None:
    """Append one legacy-format depth frame: float16 metres ``np.save`` bytes."""
    buffer = io.BytesIO()
    np.save(buffer, depth_arr.astype(np.float16), allow_pickle=False)
    depth_zip.writestr(f"frame_{frame_idx:06d}.npy", buffer.getvalue())


def _extract_sample_frames(
    mp4_path: str, session_dir: Path, cam_name: str, total_frames: int
) -> list[dict[str, object]]:
    """Extract informative sample frames for tip initialization."""
    if total_frames < 1:
        return []

    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        logger.warning("Cannot open %s for sample frame extraction", mp4_path)
        return []

    try:
        candidates: list[_SampleCandidate] = []
        for frame_idx in _build_candidate_frame_indices(total_frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, bgr = cap.read()
            if not ret or bgr is None:
                continue

            analysis = analyze_tip_frame(bgr)
            candidates.append(
                _SampleCandidate(
                    frame_idx=frame_idx,
                    score=float(analysis["score"]),
                    detected_tips=int(analysis["colors_found"]),
                )
            )

        indices = _select_sample_frame_indices(candidates, total_frames)
        candidate_scores = {candidate.frame_idx: candidate.score for candidate in candidates}

        sample_entries: list[dict[str, object]] = []
        for i, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, bgr = cap.read()
            if not ret:
                continue
            filename = f"{cam_name}_sample_{i}.jpg"
            out_path = session_dir / filename
            cv2.imwrite(str(out_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            sample_entries.append(
                {
                    "path": str(out_path),
                    "filename": filename,
                    "frame_idx": int(frame_idx),
                    "camera": cam_name,
                }
            )

        logger.info(
            "Extracted %d sample frames for %s at frames %s",
            len(sample_entries),
            cam_name,
            [f"{frame_idx} ({candidate_scores.get(frame_idx, 0.0):.2f})" for frame_idx in indices],
        )
        return sample_entries
    finally:
        cap.release()


def _build_candidate_frame_indices(total_frames: int) -> list[int]:
    if total_frames <= 0:
        return []

    if total_frames <= _SAMPLE_CANDIDATE_BUDGET:
        return list(range(total_frames))

    start_idx = 0 if total_frames < 20 else min(total_frames - 1, int(total_frames * 0.05))
    end_idx = total_frames - 1 if total_frames < 20 else max(start_idx, int(total_frames * 0.95) - 1)
    span = end_idx - start_idx
    if span <= 0:
        return [start_idx]

    steps = min(_SAMPLE_CANDIDATE_BUDGET, span + 1)
    return sorted(
        {
            int(round(start_idx + span * step / max(steps - 1, 1)))
            for step in range(steps)
        }
    )


def _fallback_sample_indices(total_frames: int) -> list[int]:
    count = min(_SAMPLE_FRAME_COUNT, total_frames)
    if count <= 0:
        return []
    if count == 1:
        return [total_frames // 2]

    start_idx = 0 if total_frames < 20 else min(total_frames - 1, int(total_frames * 0.1))
    end_idx = total_frames - 1 if total_frames < 20 else max(start_idx, int(total_frames * 0.9) - 1)
    span = end_idx - start_idx
    if span <= 0:
        return sorted({0, total_frames - 1})[:count]

    return sorted(
        {
            int(round(start_idx + span * step / (count - 1)))
            for step in range(count)
        }
    )


def _frame_segment(frame_idx: int, total_frames: int, segment_count: int) -> int:
    if total_frames <= 1 or segment_count <= 1:
        return 0
    ratio = frame_idx / max(total_frames - 1, 1)
    return min(segment_count - 1, int(ratio * segment_count))


def _select_sample_frame_indices(candidates: list[_SampleCandidate], total_frames: int) -> list[int]:
    target_count = min(_SAMPLE_FRAME_COUNT, total_frames)
    if target_count <= 0:
        return []
    if not candidates:
        return _fallback_sample_indices(total_frames)

    informative = [
        candidate
        for candidate in candidates
        if candidate.detected_tips > 0 and candidate.score >= _MIN_SAMPLE_FRAME_SCORE
    ]

    selected: list[int] = []
    used: set[int] = set()

    for segment in range(target_count):
        segment_candidates = [
            candidate
            for candidate in informative
            if _frame_segment(candidate.frame_idx, total_frames, target_count) == segment
        ]
        if not segment_candidates:
            continue
        best = max(segment_candidates, key=lambda item: (item.score, item.detected_tips, -item.frame_idx))
        if best.frame_idx not in used:
            used.add(best.frame_idx)
            selected.append(best.frame_idx)

    ranked_pools = [
        sorted(informative, key=lambda item: (item.score, item.detected_tips), reverse=True),
        sorted(
            [candidate for candidate in candidates if candidate.detected_tips > 0],
            key=lambda item: (item.score, item.detected_tips),
            reverse=True,
        ),
        sorted(candidates, key=lambda item: (item.score, item.detected_tips), reverse=True),
    ]
    for pool in ranked_pools:
        for candidate in pool:
            if len(selected) >= target_count:
                break
            if candidate.frame_idx in used:
                continue
            used.add(candidate.frame_idx)
            selected.append(candidate.frame_idx)
        if len(selected) >= target_count:
            break

    if len(selected) < target_count:
        for frame_idx in _fallback_sample_indices(total_frames):
            if len(selected) >= target_count:
                break
            if frame_idx in used:
                continue
            used.add(frame_idx)
            selected.append(frame_idx)

    return sorted(selected)


def _encode_depth_frame(depth_arr: np.ndarray, compressor: "zstandard.ZstdCompressor") -> bytes:
    """Encode one depth frame (float32 metres) as zstd-compressed uint16 millimetres.

    Millimetre quantisation gives 1 mm precision, ample for laparoscopic
    working distances (0.05-1.1 m).  Invalid depth -- NaN/inf, <= 0, or beyond
    the uint16 range (~65.5 m) -- encodes as 0; readers must map 0 back to NaN.
    """
    mm = np.rint(depth_arr.astype(np.float32, copy=False) * 1000.0)
    valid = np.isfinite(mm) & (mm > 0) & (mm <= _DEPTH_MAX_MM)
    mm_u16 = np.where(valid, mm, 0.0).astype(np.uint16)
    buffer = io.BytesIO()
    np.save(buffer, mm_u16, allow_pickle=False)
    return compressor.compress(buffer.getvalue())


def _write_depth_frame(
    depth_zip: zipfile.ZipFile,
    frame_idx: int,
    depth_arr: np.ndarray,
    compressor: "zstandard.ZstdCompressor",
) -> None:
    """Append one depth frame to the archive (see module docstring for the format)."""
    depth_zip.writestr(
        f"frame_{frame_idx:06d}.npy.zst",
        _encode_depth_frame(depth_arr, compressor),
    )


def _grab_depth_payload(
    zed,
    sl,
    frame_idx: int,
    depth_measure,
    transform: dict,
    compressor: "zstandard.ZstdCompressor",
) -> bytes | None:
    """Seek the still-open SVO to *frame_idx* and encode its depth map.

    Fallback for sample frames that were not buffered during the export loop
    (e.g. when the SVO-reported frame count differed from the frames actually
    grabbed).  Returns None if the seek or grab fails.
    """
    try:
        zed.set_svo_position(frame_idx)
        if zed.grab(sl.RuntimeParameters()) != sl.ERROR_CODE.SUCCESS:
            logger.warning("Failed to re-grab frame %d for depth extraction", frame_idx)
            return None
        depth = sl.Mat()
        zed.retrieve_measure(depth, depth_measure)
        depth_arr = apply_transforms(
            depth.get_data().copy().astype(np.float32),
            transform,
        )
        return _encode_depth_frame(depth_arr, compressor)
    except Exception:
        logger.warning("Failed to re-grab depth for frame %d", frame_idx, exc_info=True)
        return None


def _create_writer(
    path: Path, fps: int, width: int, height: int, bitrate: int = _TARGET_BITRATE
) -> "_FrameWriter":
    """Create a Jetson hardware writer with software fallback."""
    try:
        writer = _GStreamerNvencWriter(path, fps, width, height, bitrate=bitrate)
        logger.info("Using Jetson GStreamer NVENC for %s", path)
        return writer
    except Exception as exc:
        logger.warning(
            "Jetson GStreamer NVENC unavailable for %s, falling back to OpenCV software encode: %s",
            path,
            exc,
        )
        _safe_unlink(path)

    return _OpenCvFrameWriter(path, fps, width, height)


def _create_proxy_writer(path: Path, fps: int, width: int, height: int) -> "_FrameWriter":
    """Create the 720p playback-proxy writer.

    Prefers Jetson NVENC HEVC (smallest files), falling back to the regular
    H.264 NVENC / OpenCV chain when the HEVC encoder is unavailable.
    """
    if _gst_element_available("nvv4l2h265enc"):
        try:
            writer = _GStreamerNvencWriter(
                path, fps, width, height, codec="hevc", bitrate=_PROXY_TARGET_BITRATE
            )
            logger.info("Using Jetson GStreamer NVENC (HEVC) for proxy %s", path)
            return writer
        except Exception as exc:
            logger.warning(
                "HEVC NVENC unavailable for proxy %s, falling back to H.264: %s",
                path,
                exc,
            )
            _safe_unlink(path)

    return _create_writer(path, fps, width, height, bitrate=_PROXY_TARGET_BITRATE)


def _gst_element_available(element: str) -> bool:
    """Return True if the given GStreamer element can be instantiated."""
    try:
        result = subprocess.run(
            ["gst-inspect-1.0", "--exists", element],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        return result.returncode == 0
    except Exception:
        return False


def _proxy_dimensions(width: int, height: int) -> tuple[int, int]:
    """Downscale to at most 720p, preserving aspect ratio (even width for encoders)."""
    if height <= _PROXY_MAX_HEIGHT:
        return width, height
    scale = _PROXY_MAX_HEIGHT / float(height)
    proxy_w = max(2, int(round(width * scale / 2.0)) * 2)
    return proxy_w, _PROXY_MAX_HEIGHT


def _discard_writer(writer: "_FrameWriter") -> None:
    """Release a writer whose output is being abandoned, swallowing errors."""
    try:
        writer.release()
    except Exception:
        logger.warning("Failed to release abandoned writer", exc_info=True)


class _FrameWriter:
    def write(self, frame: np.ndarray) -> None:
        raise NotImplementedError

    def release(self) -> None:
        raise NotImplementedError


class _OpenCvFrameWriter(_FrameWriter):
    """Software encoder fallback via OpenCV VideoWriter."""

    def __init__(self, path: Path, fps: int, width: int, height: int) -> None:
        self._path = path
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"avc1"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            logger.info("avc1 codec unavailable for %s, falling back to mp4v", path)
            writer = cv2.VideoWriter(
                str(path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
        if not writer.isOpened():
            raise RuntimeError(
                f"Failed to create VideoWriter for '{path}': both avc1 and mp4v codecs failed"
            )
        self._writer = writer

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def release(self) -> None:
        self._writer.release()


class _GStreamerNvencWriter(_FrameWriter):
    """Jetson hardware H.264/HEVC encoder driven through gst-launch."""

    def __init__(
        self,
        path: Path,
        fps: int,
        width: int,
        height: int,
        codec: str = "h264",
        bitrate: int = _TARGET_BITRATE,
    ) -> None:
        if codec == "h264":
            encoder, parser = "nvv4l2h264enc", "h264parse"
        elif codec == "hevc":
            encoder, parser = "nvv4l2h265enc", "h265parse"
        else:
            raise ValueError(f"Unsupported codec '{codec}' (expected 'h264' or 'hevc')")
        self._path = path
        self._width = width
        self._height = height
        self._frame_bytes = width * height * 3
        framerate = f"{max(int(round(fps)), 1)}/1"
        interval = max(int(round(fps)), 1)
        cmd = [
            "gst-launch-1.0",
            "-q",
            "fdsrc",
            "fd=0",
            f"blocksize={self._frame_bytes}",
            "!",
            "rawvideoparse",
            "format=bgr",
            f"width={width}",
            f"height={height}",
            f"framerate={framerate}",
            "!",
            "videoconvert",
            "!",
            "video/x-raw,format=I420",
            "!",
            "nvvidconv",
            "!",
            "video/x-raw(memory:NVMM),format=NV12",
            "!",
            encoder,
            f"bitrate={bitrate}",
            "insert-sps-pps=true",
            f"iframeinterval={interval}",
            f"idrinterval={interval}",
            "!",
            parser,
            "!",
            "qtmux",
            "faststart=true",
            "!",
            "filesink",
            f"location={path}",
            "sync=false",
            "async=false",
        ]
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        # Drain stderr continuously so a chatty pipeline can't fill the pipe
        # buffer and deadlock wait() in release(). Output stays available for
        # failure diagnostics via _read_stderr().
        self._stderr_chunks: list[bytes] = []
        self._stderr_thread: threading.Thread | None = None
        if self._process.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                name=f"gst-stderr-{path.name}",
                daemon=True,
            )
            self._stderr_thread.start()
        if self._process.stdin is None:
            self._terminate()
            raise RuntimeError("Failed to open stdin for gst-launch pipeline")
        if self._process.poll() is not None:
            raise RuntimeError(self._failure_message("gst-launch exited immediately"))

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[:2] != (self._height, self._width):
            raise ValueError(
                f"Frame size mismatch for {self._path}: got {frame.shape[1]}x{frame.shape[0]}, "
                f"expected {self._width}x{self._height}"
            )
        if self._process.poll() is not None:
            raise RuntimeError(self._failure_message("gst-launch pipeline stopped during encode"))

        data = np.ascontiguousarray(frame, dtype=np.uint8)
        try:
            self._process.stdin.write(data.tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError(self._failure_message("Broken pipe while writing frame")) from exc

    def release(self) -> None:
        if self._process.stdin is not None and not self._process.stdin.closed:
            self._process.stdin.close()
        try:
            returncode = self._process.wait(timeout=30)
        except subprocess.TimeoutExpired as exc:
            self._terminate()
            raise RuntimeError(f"GStreamer pipeline timed out while finalizing {self._path}") from exc
        stderr_output = self._read_stderr()
        if returncode != 0:
            raise RuntimeError(
                f"GStreamer pipeline failed for {self._path} (exit {returncode}): {stderr_output or 'no stderr output'}"
            )
        self._close_stderr()

    def _failure_message(self, message: str) -> str:
        return f"{message} for {self._path}: {self._read_stderr() or 'no stderr output'}"

    def _drain_stderr(self) -> None:
        try:
            for chunk in iter(lambda: self._process.stderr.read(4096), b""):
                self._stderr_chunks.append(chunk)
        except Exception:
            pass

    def _read_stderr(self) -> str:
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=5)
        return b"".join(self._stderr_chunks).decode("utf-8", "replace").strip()

    def _close_stderr(self) -> None:
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=5)
        if self._process.stderr is not None and not self._process.stderr.closed:
            self._process.stderr.close()

    def _terminate(self) -> None:
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait(timeout=5)
        self._close_stderr()


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        logger.warning("Failed to remove partial file %s", path, exc_info=True)
