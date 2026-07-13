"""SVO2 file reader using the ZED SDK.

Extracts left-camera RGB frames and depth maps from an SVO2 recording,
sampling every Nth frame to keep processing tractable.
"""

from __future__ import annotations

import io
import json
import logging
import weakref
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Iterator, List, Tuple

import numpy as np

from app.camera_transform import apply_transforms, get_camera_transform
from app.config import DEFAULT_FPS, FRAME_SAMPLE_INTERVAL

logger = logging.getLogger("grader.svo_loader")


def load_svo2(
    svo_path: str,
    sample_interval: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    camera_config: dict | None = None,
    extra_frames: set[int] | None = None,
    load_depth: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray], float, List[int]]:
    """Open an SVO2 file and return sampled frames, depth maps, FPS, and indices.

    Parameters
    ----------
    svo_path : str
        Absolute path to the ``.svo2`` file.
    sample_interval : int, optional
        Keep every *n*-th frame.  Defaults to ``FRAME_SAMPLE_INTERVAL`` from
        config.
    extra_frames : set[int], optional
        Additional original frame indices to include even if they don't fall
        on the regular sample interval (e.g. tip-init labeled frames).

    Returns
    -------
    frames : list[np.ndarray]
        BGR images as ``(H, W, 3)`` uint8 arrays.
    depth_maps : list[np.ndarray]
        Depth images as ``(H, W)`` float32 arrays (metres).
    fps : float
        Frames-per-second of the original recording.
    original_indices : list[int]
        The original video frame index for each returned frame, in order.
    """

    if sample_interval is None:
        sample_interval = FRAME_SAMPLE_INTERVAL
    cam_name = Path(svo_path).stem
    transform = get_camera_transform(camera_config, cam_name)

    _extra = extra_frames or set()

    # Prefer exported files when available so grading uses the same transformed
    # frames/depth that the user sees in tip init and playback artifacts.
    export_result = _try_load_from_exports(
        svo_path,
        sample_interval,
        on_progress=on_progress,
        camera_config=camera_config,
        extra_frames=_extra,
        load_depth=load_depth,
    )
    if export_result is not None:
        return export_result

    try:
        import pyzed.sl as sl
    except ImportError:
        sl = None
        logger.info("ZED SDK (pyzed) not available, trying exported files")

    if sl is None:
        logger.warning(
            "No ZED SDK and no exported files -- returning synthetic data "
            "for development/testing."
        )
        synth_frames, synth_depths, synth_fps = _generate_synthetic_data(sample_interval)
        synth_indices = list(range(0, len(synth_frames) * sample_interval, sample_interval))
        if not load_depth:
            synth_depths = []
        return synth_frames, synth_depths, synth_fps, synth_indices

    # --- ZED SDK path -------------------------------------------------------
    init_params = sl.InitParameters()
    init_params.set_from_svo_file(svo_path)
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    init_params.coordinate_units = sl.UNIT.METER
    init_params.depth_minimum_distance = 0.1

    camera = sl.Camera()
    status = camera.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(
            f"Failed to open SVO2 file '{svo_path}': {status}"
        )

    fps: float = camera.get_camera_information().camera_configuration.fps
    if fps <= 0:
        fps = DEFAULT_FPS
    total_frames = camera.get_svo_number_of_frames()
    if total_frames <= 0:
        total_frames = 0

    runtime = sl.RuntimeParameters()
    image_mat = sl.Mat()
    depth_mat = sl.Mat()

    frames: list[np.ndarray] = []
    depth_maps: list[np.ndarray] = []
    original_indices: list[int] = []
    frame_idx = 0
    view = sl.VIEW.RIGHT if transform["swap_eyes"] else sl.VIEW.LEFT
    use_right_depth = bool(transform["swap_eyes"]) and hasattr(sl.MEASURE, "DEPTH_RIGHT")
    depth_measure = sl.MEASURE.DEPTH_RIGHT if use_right_depth else sl.MEASURE.DEPTH
    if transform["swap_eyes"] and not use_right_depth:
        logger.warning(
            "swap_eyes enabled for %s but DEPTH_RIGHT is unavailable; using left-eye depth",
            cam_name,
        )

    while True:
        err = camera.grab(runtime)
        if err != sl.ERROR_CODE.SUCCESS:
            break

        if frame_idx % sample_interval == 0 or frame_idx in _extra:
            camera.retrieve_image(image_mat, view)

            # .get_data() returns a numpy view; copy to own the memory.
            frame = np.array(image_mat.get_data()[:, :, :3], dtype=np.uint8)
            frames.append(apply_transforms(frame, transform))

            if load_depth:
                camera.retrieve_measure(depth_mat, depth_measure)
                depth = np.array(depth_mat.get_data(), dtype=np.float32)
                depth_maps.append(apply_transforms(depth, transform))

            original_indices.append(frame_idx)

        current = frame_idx + 1
        if on_progress and (current % 10 == 0 or current == total_frames):
            on_progress(current, max(total_frames, current, 1))
        frame_idx += 1

    if on_progress:
        on_progress(frame_idx, max(total_frames, frame_idx, 1))

    camera.close()
    logger.info(
        "Read %d / %d frames from %s (sample_interval=%d, extra=%d)",
        len(frames),
        frame_idx,
        svo_path,
        sample_interval,
        len(_extra),
    )
    return frames, depth_maps, fps, original_indices


# ---------------------------------------------------------------------------
# Depth archive reading (both compact-v1 and legacy formats)
# ---------------------------------------------------------------------------

class _DepthArchive:
    """Reader for ``{cam}_depth.npz`` archives, supporting both on-disk formats.

    Compact format (version 1, written by :mod:`app.exporter`): a ZIP_STORED
    zipfile with ``frame_{idx:06d}.npy.zst`` entries -- ``np.save`` bytes of a
    uint16 millimetres array compressed with zstandard, where 0 means invalid
    depth -- plus a ``meta.json`` entry recording the export stride and the
    extra tip-init frames stored off-stride.

    Legacy format: a plain ``np.savez``-style zip of float16 ``.npy`` entries
    (``frame_{idx:06d}``) for every frame, with no ``meta.json``.

    ``read_frame`` returns float32 metres with NaN for invalid depth in both
    cases.
    """

    def __init__(self, npz_path: Path | str) -> None:
        self.path = Path(npz_path)
        self._zip = zipfile.ZipFile(str(npz_path), mode="r")
        self._names = set(self._zip.namelist())
        self.meta: dict | None = None
        if "meta.json" in self._names:
            try:
                self.meta = json.loads(self._zip.read("meta.json"))
            except Exception:
                logger.warning(
                    "Failed to parse meta.json in %s; treating as legacy archive",
                    npz_path,
                    exc_info=True,
                )
        self.is_compact = self.meta is not None
        self.stride: int | None = (
            max(int(self.meta.get("stride", 1)), 1) if self.is_compact else None
        )
        self.extra_frames: set[int] = (
            {int(i) for i in self.meta.get("extra_frames", [])} if self.is_compact else set()
        )

    def close(self) -> None:
        self._zip.close()

    def __enter__(self) -> "_DepthArchive":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def read_frame(self, frame_idx: int) -> np.ndarray | None:
        """Return the depth map for *frame_idx* as float32 metres, or None if absent."""
        if self.is_compact:
            name = f"frame_{frame_idx:06d}.npy.zst"
            if name not in self._names:
                return None
            try:
                import zstandard
            except ImportError as exc:
                raise RuntimeError(
                    f"Depth archive {self.path} uses the zstd-compressed format but "
                    "the 'zstandard' package is not installed (pip install zstandard)"
                ) from exc
            raw = zstandard.ZstdDecompressor().decompress(self._zip.read(name))
            mm = np.load(io.BytesIO(raw), allow_pickle=False)
            depth = mm.astype(np.float32) / 1000.0
            depth[mm == 0] = np.nan  # 0 encodes invalid depth
            return depth

        name = f"frame_{frame_idx:06d}.npy"
        if name not in self._names:
            return None
        arr = np.load(io.BytesIO(self._zip.read(name)), allow_pickle=False)
        return arr.astype(np.float32)

    def first_frame_shape(self) -> tuple[int, int] | None:
        """Shape of the first stored frame (for zero-fill fallbacks)."""
        for name in sorted(self._names):
            if not name.startswith("frame_"):
                continue
            try:
                frame_idx = int(name[len("frame_"):].split(".")[0])
            except ValueError:
                continue
            arr = self.read_frame(frame_idx)
            if arr is not None:
                return arr.shape[:2]
        return None

    def validate_requested(self, sample_interval: int | None, requested_indices) -> None:
        """Check that the requested frames are present in a compact archive.

        Compact archives only store every ``stride``-th frame plus
        ``extra_frames``; raise a clear error when the caller asks for frames
        outside that contract. No-op for legacy archives (they store every
        frame).
        """
        if not self.is_compact:
            return
        stride = self.stride or 1
        if sample_interval is not None and sample_interval % stride != 0:
            raise ValueError(
                f"Depth archive {self.path} stores every {stride}th frame "
                f"(stride={stride}), but sample_interval={sample_interval} was "
                "requested; the sample interval must be equal to or a multiple "
                "of the stored stride. Re-export the session or adjust "
                "FRAME_SAMPLE_INTERVAL."
            )
        missing = sorted(
            int(i) for i in (requested_indices or ())
            if i % stride != 0 and i not in self.extra_frames
        )
        if missing:
            raise ValueError(
                f"Depth archive {self.path} (stride={stride}, "
                f"extra_frames={sorted(self.extra_frames)}) has no depth for "
                f"requested frames {missing}; only frames on the stride or in "
                "extra_frames are stored. Re-export the session to include them."
            )


# ---------------------------------------------------------------------------
# Fallback: load from exported MP4 + NPZ files
# ---------------------------------------------------------------------------

def _try_load_from_exports(
    svo_path: str,
    sample_interval: int,
    on_progress: Callable[[int, int], None] | None = None,
    camera_config: dict | None = None,
    extra_frames: set[int] | None = None,
    load_depth: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray], float, List[int]] | None:
    """Try to load frames and depth from exported MP4 + NPZ files.

    Returns None if the export files don't exist.
    """
    from pathlib import Path
    import cv2

    session_dir = Path(svo_path).parent
    cam_name = Path(svo_path).stem  # "on_axis" or "off_axis"
    transform = get_camera_transform(camera_config, cam_name)
    export_meta_path = session_dir / f"{cam_name}_export.json"
    export_meta: dict | None = None
    if export_meta_path.exists():
        try:
            export_meta = json.loads(export_meta_path.read_text())
        except Exception:
            logger.warning("Failed to parse export metadata %s", export_meta_path, exc_info=True)

    exports_transformed = bool(export_meta and export_meta.get("transforms_applied"))
    if exports_transformed:
        mp4_path = session_dir / f"{cam_name}_left.mp4"
    else:
        logical_eye = "right" if transform["swap_eyes"] else "left"
        mp4_path = session_dir / f"{cam_name}_{logical_eye}.mp4"
        if transform["swap_eyes"]:
            logger.warning(
                "Loading pre-transform exports for %s with swap_eyes enabled; "
                "video can use the right-eye MP4 but depth remains left-eye until re-exported",
                cam_name,
            )
    npz_path = session_dir / f"{cam_name}_depth.npz"

    if not mp4_path.exists():
        return None
    if load_depth and not npz_path.exists():
        return None

    logger.info(
        "Loading from exports: %s%s", mp4_path,
        f" + {npz_path}" if load_depth else " (frames only)",
    )

    # Load video frames
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        logger.warning("Failed to open MP4 %s", mp4_path)
        return None

    depth_archive: _DepthArchive | None = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            total_frames = 0

        _extra = extra_frames or set()

        # Open the depth archive (deferred when load_depth=False)
        if load_depth:
            depth_archive = _DepthArchive(npz_path)
            depth_archive.validate_requested(sample_interval, _extra)

        frames: list[np.ndarray] = []
        depth_maps: list[np.ndarray] = []
        original_indices: list[int] = []
        frame_idx = 0

        while True:
            ret, bgr = cap.read()
            if not ret:
                break

            if frame_idx % sample_interval == 0 or frame_idx in _extra:
                frame = bgr.copy()

                if depth_archive is not None:
                    depth = depth_archive.read_frame(frame_idx)
                    if depth is None:
                        logger.warning(
                            "Depth archive %s has no entry for frame %d; using zeros",
                            npz_path,
                            frame_idx,
                        )
                        h, w = bgr.shape[:2]
                        depth = np.zeros((h, w), dtype=np.float32)
                else:
                    depth = None

                if not exports_transformed:
                    frame = apply_transforms(frame, transform)
                    if depth is not None:
                        depth = apply_transforms(depth, transform)

                frames.append(frame)
                if depth is not None:
                    depth_maps.append(depth)
                original_indices.append(frame_idx)

            current = frame_idx + 1
            if on_progress and (current % 10 == 0 or current == total_frames):
                on_progress(current, max(total_frames, current, 1))
            frame_idx += 1

        if on_progress:
            on_progress(frame_idx, max(total_frames, frame_idx, 1))

        n_extra_loaded = sum(1 for i in original_indices if i in _extra and i % sample_interval != 0)
        logger.info(
            "Loaded %d / %d frames from exports (sample_interval=%d, +%d labeled frames)",
            len(frames),
            frame_idx,
            sample_interval,
            n_extra_loaded,
        )
        return frames, depth_maps, fps, original_indices
    finally:
        cap.release()
        if depth_archive is not None:
            depth_archive.close()


def load_frames_list(
    svo_path: str,
    sample_interval: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    camera_config: dict | None = None,
    extra_frames: set[int] | None = None,
    load_depth: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray], float, List[int]]:
    """Convenience wrapper that returns frames and depth for in-memory processing.

    Identical to :func:`load_svo2` but named explicitly for the v2 pipeline
    where callers need raw frame lists rather than file paths.
    """
    return load_svo2(
        svo_path,
        sample_interval=sample_interval,
        on_progress=on_progress,
        camera_config=camera_config,
        extra_frames=extra_frames,
        load_depth=load_depth,
    )


# ---------------------------------------------------------------------------
# Deferred (lazy) depth loading
# ---------------------------------------------------------------------------

class LazyDepthSequence:
    """Read-only, list-like lazy view over a session's depth archive.

    The pose-estimation consumers (``pose_estimator``, ``fusion``, Pass 4)
    only ever ``len()``, index and iterate depth maps sequentially, sampling
    a handful of tip pixels per frame -- so materializing every float32 map
    (~8 MB/frame at 1080p, ~11 GB/camera for a 4-minute session) is wasted
    RAM.  This sequence decodes *position -> float32 metres* on access from
    the underlying :class:`_DepthArchive` (compact zstd or legacy) and keeps
    only a small LRU cache of decoded maps.

    Supports ``len()``, integer indexing (including negative), slicing and
    iteration, mirroring the eager ``list[np.ndarray]`` it replaces.  Frames
    missing from the archive decode to zeros with a warning, exactly like the
    old eager loader.  ``close()`` releases the archive file handle
    (``clear()`` is an alias so pipeline code can free eager lists and lazy
    sequences uniformly); a weakref finalizer closes the handle on garbage
    collection as a backstop.  Access after close raises ``ValueError``.
    """

    def __init__(
        self,
        npz_path: Path | str,
        original_indices: list[int],
        transform: dict | None = None,
        exports_transformed: bool = True,
        cache_size: int = 4,
    ) -> None:
        self._archive = _DepthArchive(npz_path)
        try:
            self._archive.validate_requested(None, original_indices)
        except Exception:
            self._archive.close()
            raise
        self._indices = [int(i) for i in original_indices]
        self._transform = transform
        self._exports_transformed = exports_transformed
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_size = max(int(cache_size), 1)
        self._fallback_shape: tuple[int, int] | None = None
        self._warned_missing: set[int] = set()
        self._closed = False
        # Backstop: close the zipfile handle if the sequence is GC'd without
        # an explicit close()/clear().  zipfile.close() is idempotent.
        self._finalizer = weakref.finalize(self, self._archive.close)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, key: int | slice) -> np.ndarray | list[np.ndarray]:
        if isinstance(key, slice):
            return [self._get(i) for i in range(*key.indices(len(self._indices)))]
        position = int(key)
        if position < 0:
            position += len(self._indices)
        if not 0 <= position < len(self._indices):
            raise IndexError("depth frame index out of range")
        return self._get(position)

    def __iter__(self) -> Iterator[np.ndarray]:
        for position in range(len(self._indices)):
            yield self._get(position)

    def _get(self, position: int) -> np.ndarray:
        if self._closed:
            raise ValueError(f"Depth archive {self._archive.path} is closed")

        cached = self._cache.get(position)
        if cached is not None:
            self._cache.move_to_end(position)
            return cached

        frame_idx = self._indices[position]
        depth = self._archive.read_frame(frame_idx)
        if depth is None:
            if frame_idx not in self._warned_missing:
                self._warned_missing.add(frame_idx)
                logger.warning(
                    "Depth archive %s has no entry for frame %d; using zeros",
                    self._archive.path,
                    frame_idx,
                )
            if self._fallback_shape is None:
                self._fallback_shape = self._archive.first_frame_shape() or (720, 1280)
            depth = np.zeros(self._fallback_shape, dtype=np.float32)
        elif self._fallback_shape is None:
            self._fallback_shape = depth.shape[:2]

        if not self._exports_transformed and self._transform is not None:
            depth = apply_transforms(depth, self._transform)

        self._cache[position] = depth
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return depth

    def close(self) -> None:
        """Release the archive handle and drop any cached maps."""
        self._closed = True
        self._cache.clear()
        self._finalizer()

    def clear(self) -> None:
        """Alias for :meth:`close` matching ``list.clear()``, so the
        pipelines can free eager lists and lazy sequences the same way."""
        self.close()

    def __enter__(self) -> "LazyDepthSequence":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def load_depth_maps(
    svo_path: str,
    original_indices: list[int],
    camera_config: dict | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> LazyDepthSequence | list[np.ndarray]:
    """Open depth maps for previously-loaded frames (deferred depth loading).

    Returns a :class:`LazyDepthSequence` aligned with *original_indices* --
    a read-only, list-like view that decodes float32-metre maps from the NPZ
    depth export on access, so a session's full depth never materializes in
    RAM.  Returns ``[]`` when no depth archive exists on disk.  Callers
    should ``close()``/``clear()`` the sequence when finished with it.
    """
    session_dir = Path(svo_path).parent
    cam_name = Path(svo_path).stem
    transform = get_camera_transform(camera_config, cam_name)

    export_meta_path = session_dir / f"{cam_name}_export.json"
    exports_transformed = False
    if export_meta_path.exists():
        try:
            meta = json.loads(export_meta_path.read_text())
            exports_transformed = bool(meta.get("transforms_applied"))
        except Exception:
            pass

    npz_path = session_dir / f"{cam_name}_depth.npz"
    if not npz_path.exists():
        logger.warning("No depth file found at %s", npz_path)
        return []

    depth_maps = LazyDepthSequence(
        npz_path,
        original_indices,
        transform=transform,
        exports_transformed=exports_transformed,
    )
    logger.info(
        "Opened lazy depth archive %s (%d frames, decoded on access)",
        npz_path,
        len(depth_maps),
    )
    if on_progress:
        on_progress(len(original_indices), max(len(original_indices), 1))
    return depth_maps


# ---------------------------------------------------------------------------
# Fallback for environments without the ZED SDK
# ---------------------------------------------------------------------------

def _generate_synthetic_data(
    sample_interval: int,
    total_frames: int = 900,
    width: int = 1280,
    height: int = 720,
) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
    """Return synthetic frames and depth maps for development/testing.

    Produces a deterministic sequence so downstream stages behave
    consistently during testing.
    """

    rng = np.random.RandomState(42)
    n_sampled = total_frames // sample_interval

    frames: list[np.ndarray] = []
    depth_maps: list[np.ndarray] = []

    for _ in range(n_sampled):
        frame = rng.randint(0, 256, (height, width, 3), dtype=np.uint8)
        # Depth in metres: most of the scene between 0.2 and 1.0 m
        depth = rng.uniform(0.2, 1.0, (height, width)).astype(np.float32)
        frames.append(frame)
        depth_maps.append(depth)

    logger.info(
        "Generated %d synthetic frames (%dx%d) with depth",
        n_sampled,
        width,
        height,
    )
    return frames, depth_maps, DEFAULT_FPS
