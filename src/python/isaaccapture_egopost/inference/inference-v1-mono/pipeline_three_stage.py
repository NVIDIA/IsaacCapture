# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""EgoHand v1 mono: overlap work across videos to improve queue throughput.

The handoff to the head is a complete clip, even without tracking. Chunked
decoding limits source frames, but crops and results can exhaust memory on
long recordings. See the three-stage memory limits in ``scripts/README.md``.

1. prepare: decode, detect or look up hand boxes, then collect uint8 crops
   for one clip (failed crops dropped where ``predictor.run`` drops them);
2. head: batches of valid crops in job order, normalized as
   ``crop_and_preprocess`` does, ``forward_step_head`` under autocast;
3. soma: ``SomaBatcher`` (SOMA decode, mirror), then per clip the source-camera
   rotation, adaptive smoothing, QC, export and optional rendering.

``ThreadedThreeStage`` runs stages 1-2 on threads (stage 2 on its own CUDA
stream) and stage 3 on the caller's thread; ``run_process_pipeline`` runs them
as three processes; ``run_serial`` runs them back to back. A Python error
fails only its video; a fatal CUDA error aborts the run.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import logging
import os
import pickle
import queue
import signal
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np
import torch

from inference.hand_detector_2d.configs import build_detector
from inference.hand_detector_2d.hand_bbox_detector import WholeClipDetector
from inference.preprocessing.crop import build_crop_record

from .results_io import check_queue_output_layout, staged_exports

log = logging.getLogger("isaaccapture.egopost.pipeline_three_stage")

FPS_FALLBACK = 30.0  # inference.video_io.FPS_FALLBACK
_END = "__end_of_queue__"
# Only decoded source frames count against this budget, not crops or results.
RAM_CACHE_BUDGET_BYTES = 4 * 1024**3
STREAM_CHUNK_SIZE = 64
PYAV_DECODE_THREADS = 8


# --------------------------------------------------------------------------- data


class FrameStrategy(str, Enum):
    """Values preserve the original frame_regime field in queue summaries."""

    STREAM = "A"
    CACHE_FRAMES = "B"
    REDECODE = "C"
    IN_MEMORY = "frames"
    FULL_DECODE = "full_decode"


@dataclasses.dataclass
class ClipRequest:
    """One queue item. ``frames`` / ``camera`` / ``fps`` replace decoding (tests)."""

    index: int
    name: str
    video: str
    intrinsics: str | None
    out_root: str
    frames: list | None = None
    camera: Any = None
    fps: float | None = None


@dataclasses.dataclass
class StageConfig:
    """Per-run settings shared by the three stages."""

    hands: list
    use_perspective_cropping: bool
    camera_mode: str
    batch_size: int
    smooth: bool
    crop_workers: int = 8
    norm_workers: int = 4
    rectify_pixel_aspect_ratio: bool = True
    perf_metadata: dict | None = None
    max_seconds: float | None = None
    postprocessing_qc: bool = False
    qc_max_bad_frac: float = 0.02
    per_frame_results: bool = False
    save_npzs: bool = False
    perf_output: str | None = None
    save_videos: bool = False
    save_images: bool = False
    save_crop_overlays: bool = False
    draw_skeleton: bool = True
    no_mesh: bool = False


@dataclasses.dataclass
class PreparedClip:
    """Stage 1 output: everything later stages need, without the frames."""

    request: ClipRequest
    stem: str = ""
    out_dir: Path | None = None
    fps: float = FPS_FALLBACK
    width: int = 0
    height: int = 0
    image_ids: list = dataclasses.field(default_factory=list)
    frame_times: dict | None = None
    bboxes_per_image: dict = dataclasses.field(default_factory=dict)
    intrinsics_per_image: dict = dataclasses.field(default_factory=dict)
    records: list = dataclasses.field(default_factory=list)
    crops: Any = None  # uint8 [N, 256, 256, 3] (list of arrays or one array)
    crops_path: str | None = None  # proc mode: .npy in shared memory
    num_jobs: int = 0
    num_failed_crops: int = 0
    frame_regime: FrameStrategy | None = None
    times: dict = dataclasses.field(default_factory=dict)
    error: str | None = None
    error_class: str | None = None
    error_stage: str | None = None
    error_traceback: str | None = None
    began: bool = False
    calibration: dict | list | None = None
    calibration_size: tuple[int, int] | None = None

    def fail(self, stage: str, exc: BaseException) -> None:
        if self.error is None:
            self.error = f"{type(exc).__name__}: {exc}"[:2000]
            self.error_class = type(exc).__name__
            self.error_stage = stage
            self.error_traceback = traceback.format_exc()[-4000:]

    def without_pixels(self) -> "PreparedClip":
        """Shallow copy for queues between processes: no crops, no camera objects.

        Camera models may hold Warp arrays (distorted cameras), so the receiving
        process rebuilds ``intrinsics_per_image`` with ``resolve_clip_camera``.
        """
        return dataclasses.replace(self, crops=None, intrinsics_per_image={})

    def light(self) -> "PreparedClip":
        """Shallow copy with only identity, times and error (end-of-clip messages)."""
        return dataclasses.replace(
            self,
            crops=None,
            records=[],
            image_ids=[],
            frame_times=None,
            bboxes_per_image={},
            intrinsics_per_image={},
            calibration=None,
            calibration_size=None,
        )


@dataclasses.dataclass
class HeadBatch:
    """Stage 2 output for one forward batch."""

    start: int  # index of the batch's first record in ``PreparedClip.records``
    hand_data: list
    batch: dict  # _assemble_batch output without "img"
    head: dict  # forward_step_head output
    ready_event: torch.cuda.Event | None = None


class UnsupportedOption(ValueError):
    """A pipeline option the three-stage driver does not implement."""


def is_fatal_cuda_error(exc: BaseException) -> bool:
    """True for errors that leave the CUDA context unusable (not OOM)."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return False
    accelerator_error = getattr(torch, "AcceleratorError", None)
    if accelerator_error is not None and isinstance(exc, accelerator_error):
        return True
    text = f"{type(exc).__name__}: {exc}"
    return any(
        marker in text
        for marker in (
            "CUDA error",
            "cudaError",
            "illegal memory access",
            "CUBLAS_STATUS_EXECUTION_FAILED",
            "CUDNN_STATUS_EXECUTION_FAILED",
            "device-side assert",
            "unspecified launch failure",
        )
    )


# --------------------------------------------------------------------------- stage 1


def decode_all_frames(video_path: str, max_frames: int | None = None) -> list:
    """Every frame of the video, decoded by the active video backend
    (``inference.video_io``, as ``run_egohand_inference_pipeline.py`` without
    ``--frame_batch_size``)."""
    from inference.video_io import read_video_frames_batched

    return [
        frame
        for batch in read_video_frames_batched(str(video_path), 10**9, max_frames)
        for _, frame in batch
    ]


def video_meta(video_path: str) -> dict:
    """``inference.video_io.get_video_meta``."""
    from inference.video_io import get_video_meta

    return get_video_meta(str(video_path))


def check_video_decodable(video_path, meta: dict) -> None:
    """``run_egohand_inference_pipeline.check_video_decodable`` (raises instead of exiting).

    The first frame is read through the active video backend, which also
    rejects an unsupported codec (``UnsupportedVideoCodecError``).
    """
    from inference.video_io import read_video_frames_batched

    decodable = meta["width"] > 0 and meta["height"] > 0
    if decodable:
        frames = read_video_frames_batched(str(video_path), 1, 1)
        try:
            decodable = next(frames, None) is not None
        finally:
            frames.close()
    if not decodable:
        raise RuntimeError(
            f"Cannot read video {video_path}: no decodable video stream "
            "(empty, truncated, or unsupported file)"
        )


def resolve_clip_camera(clip: "PreparedClip", use_perspective_cropping: bool):
    """Use the same calibration snapshot for cropping and source projection."""
    from inference.camera.intrinsics import resolve_K

    request = clip.request
    if clip.calibration_size is None and request.camera is not None:
        return request.camera
    width, height = clip.calibration_size or (clip.width, clip.height)
    camera, _ = resolve_K(
        width,
        height,
        clip.calibration,
        perspective_cropping=use_perspective_cropping,
        calibration_source=(
            f"calibration {request.intrinsics}" if request.intrinsics else None
        ),
    )
    return camera


def _write_bbox_jsons(
    bbox_per_hand: dict[str, dict[str, np.ndarray]],
    hands: list[str],
    bbox_paths: dict[str, Path],
) -> None:
    """Write per-hand bbox JSON files matching ``RTDetrHandBBoxDetector.run``."""
    for hand in hands:
        bbox_dict = bbox_per_hand.get(hand, {})
        output_path = Path(bbox_paths[hand])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: [float(v) for v in b] for k, b in bbox_dict.items()}
        with open(output_path, "w") as fh:
            json.dump(payload, fh, indent=2)
        log.info("[Saved] %s  (%d image(s))", output_path, len(bbox_dict))


def _bboxes_per_image_from_hand_dict(
    image_ids: list[str],
    bbox_per_hand: dict[str, dict[str, np.ndarray]],
    hands: list[str],
) -> dict[str, dict[str, np.ndarray]]:
    """Invert ``{hand: {image_id: bbox}}`` into ``{image_id: {hand: bbox}}``."""
    bboxes_per_image: dict[str, dict[str, np.ndarray]] = {
        image_id: {} for image_id in image_ids
    }
    for hand in hands:
        for image_id, bbox in bbox_per_hand.get(hand, {}).items():
            bboxes_per_image[image_id][hand] = np.asarray(bbox, dtype=np.float32)
    return bboxes_per_image


def _crop_frames_gpu_chunked(
    frames,
    gpu_crop_jobs: list[tuple[int, str, str, np.ndarray]],
    camera,
    *,
    camera_mode: str,
    device: torch.device,
    stream,
    chunk_frames: int,
) -> tuple[list[dict[str, Any]], list[np.ndarray], int]:
    """Run ``fisheye_crop_cuda.crop_chunk_gpu`` over in-memory frames in bounded chunks."""
    from inference.camera.fisheye_crop_cuda import crop_chunk_gpu
    from inference.preprocessing.crop import IMG_SIZE
    from .crop_stream import GPU_PERSPECTIVE_CROP_MAX_SOURCE_BYTES

    if not gpu_crop_jobs:
        return [], [], 0

    stream_ctx = (
        torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()
    )
    records: list[dict[str, Any]] = []
    crops: list[np.ndarray] = []
    total_failed = 0
    chunk_limit = max(1, int(chunk_frames))
    if frames:
        sample_bytes = max(1, int(frames[0].nbytes))
        chunk_limit = min(
            chunk_limit,
            max(1, GPU_PERSPECTIVE_CROP_MAX_SOURCE_BYTES // sample_bytes),
        )
    chunk: list[tuple[int, str, str, np.ndarray]] = []
    seen_frames: set[int] = set()

    def _flush(active_chunk: list[tuple[int, str, str, np.ndarray]]) -> None:
        nonlocal total_failed
        with stream_ctx:
            chunk_recs, chunk_crops, n_failed = crop_chunk_gpu(
                frames,
                active_chunk,
                camera,
                IMG_SIZE,
                camera_mode=camera_mode,
                device=device,
                return_gpu_crops=False,
            )
        records.extend(chunk_recs)
        crops.extend(chunk_crops)
        total_failed += n_failed

    for job in gpu_crop_jobs:
        f_idx = job[0]
        if f_idx not in seen_frames and len(seen_frames) >= chunk_limit:
            _flush(chunk)
            chunk = []
            seen_frames = set()
        chunk.append(job)
        seen_frames.add(f_idx)
    if chunk:
        _flush(chunk)
    return records, crops, total_failed


class PrepareStage:
    """Stage 1: prepare a clip's boxes and uint8 crops.

    Stream independent boxes. For whole-clip boxes, cache source frames if
    they fit the budget, otherwise decode again after detector finalization.
    """

    # TODO: Bound crop handoff for long clips without resetting tracking or
    # smoothing at chunk boundaries. Preserve the overlap between preparing
    # the next video and running the head on the current one.
    ram_cache_budget_bytes = RAM_CACHE_BUDGET_BYTES
    stream_chunk_size = STREAM_CHUNK_SIZE
    pyav_threads = PYAV_DECODE_THREADS
    gpu_perspective_crop = True

    def __init__(
        self,
        bbox_detector,
        config: StageConfig,
        *,
        device: str | torch.device | None = None,
        own_stream: bool = False,
    ):
        self.bbox_detector = bbox_detector
        self.config = config
        resolved_device = torch.device(
            device
            if device is not None
            else getattr(bbox_detector, "default_device", "cpu")
        )
        self.cuda = resolved_device.type == "cuda" and torch.cuda.is_available()
        if self.cuda and resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        self.device = resolved_device
        # One dedicated stream for the whole run so Stage 1 GPU cropping
        # overlaps smoothly with Stage 2 DINOv3 and Stage 3 SOMA.
        self.stream = (
            torch.cuda.Stream(device=self.device)
            if (self.cuda and own_stream)
            else None
        )

    def _stream_ctx(self):
        return (
            torch.cuda.stream(self.stream)
            if self.stream is not None
            else contextlib.nullcontext()
        )

    def _use_gpu_perspective_crop(self, camera) -> bool:
        if not self.config.use_perspective_cropping or not self.gpu_perspective_crop:
            return False
        if not self.cuda:
            return False
        from inference.camera.fisheye_crop_cuda import supports_gpu_perspective_crop

        return supports_gpu_perspective_crop(getattr(camera, "model_name", None))

    def _crop_records_cpu(
        self,
        crop_jobs: list,
        *,
        pool: ThreadPoolExecutor | None = None,
    ) -> tuple[list[dict[str, Any]], list[np.ndarray], int]:
        if not crop_jobs:
            return [], [], 0
        pc = self.config.use_perspective_cropping
        camera_mode = self.config.camera_mode

        def build(job):
            return build_crop_record(
                job,
                use_perspective_cropping=pc,
                camera_mode=camera_mode,
            )

        records: list[dict[str, Any]] = []
        crops: list[np.ndarray] = []
        failed = 0
        with (
            contextlib.nullcontext(pool)
            if pool is not None
            else ThreadPoolExecutor(max_workers=self.config.crop_workers)
        ) as workers:
            for _, _, record in workers.map(build, crop_jobs):
                if record is None:
                    failed += 1
                    continue
                crops.append(record.pop("crop_u8"))
                records.append(record)
        return records, crops, failed

    def run(
        self, request: ClipRequest, crops_out: Callable | None = None
    ) -> PreparedClip:
        """Prepare one clip; errors are recorded on the returned clip.

        ``crops_out(clip, crops_list)`` may store the crops elsewhere (proc mode
        shared memory) and set ``clip.crops_path``; by default the list of
        uint8 crops is kept on the clip.
        """
        clip = PreparedClip(request=request)
        clip.times["s1_start"] = time.time()
        try:
            self._run(clip, crops_out)
        except Exception as exc:  # noqa: BLE001 - per-video isolation
            clip.fail("prepare", exc)
            clip.crops = None
            if is_fatal_cuda_error(exc):
                raise
        clip.times["s1_end"] = time.time()
        return clip

    def _run(self, clip: PreparedClip, crops_out) -> None:
        from inference.camera.square_pixel import compute_square_pixel_resize_params
        from inference.postprocessing.adaptive_smoothing import validate_frame_times

        config = self.config
        request = clip.request
        detector = self.bbox_detector
        pc = config.use_perspective_cropping
        out_root = Path(request.out_root)
        out_root.mkdir(parents=True, exist_ok=True)
        if not os.access(out_root, os.W_OK | os.X_OK):
            raise PermissionError(f"output root {out_root} is not writable")
        video_path = Path(request.video)
        clip.stem = video_path.stem
        num_frames_est = 0
        if request.frames is None:
            if request.intrinsics:
                with open(request.intrinsics) as fh:
                    clip.calibration = json.load(fh)
            meta = video_meta(str(video_path))
            check_video_decodable(video_path, meta)
            clip.width, clip.height = meta["width"], meta["height"]
            # The first decoded frame can later update the clip dimensions.
            clip.calibration_size = (clip.width, clip.height)
            K_original = resolve_clip_camera(clip, pc)
            fps = meta["fps"] or FPS_FALLBACK
            num_frames_est = int(meta.get("num_frames") or 0)
        else:
            K_original = request.camera
            fps = request.fps or FPS_FALLBACK
            if not request.frames:
                raise RuntimeError(f"[infer_video] {video_path}: no frames decoded.")
            clip.height, clip.width = request.frames[0].shape[:2]
        if not np.isfinite(fps) or fps <= 0:
            fps = FPS_FALLBACK
        clip.fps = fps
        max_frames = None
        if config.max_seconds is not None:
            max_frames = int(config.max_seconds * fps)
            if max_frames < 1:
                raise ValueError(f"--max_seconds selects no frames at {fps:g} fps")
            num_frames_est = (
                min(num_frames_est, max_frames) if num_frames_est > 0 else max_frames
            )
        if not pc and not isinstance(K_original, np.ndarray):
            raise UnsupportedOption("full-image undistortion (non-pinhole camera)")
        if not pc and config.rectify_pixel_aspect_ratio:
            params = compute_square_pixel_resize_params(
                K_original, clip.width, clip.height
            )
            if not params.is_identity:
                raise UnsupportedOption("pixel-aspect rectification")
        K_model = K_original
        if config.postprocessing_qc:
            from inference.postprocessing.clip_quality_control import (
                looks_like_estimated_K,
            )

            if set(config.hands) != {"left", "right"}:
                raise ValueError("QC requires both left and right hands")
            if looks_like_estimated_K(K_model, (clip.width, clip.height)):
                raise ValueError(
                    "QC requires real camera intrinsics, not the estimate_K fallback"
                )
        if hasattr(detector, "validate_inputs"):
            detector.validate_inputs([video_path], config.hands)
        if hasattr(detector, "prepare_clip"):
            detector.prepare_clip(video_path=video_path, K=K_original)

        out_dir = out_root / clip.stem
        clip.out_dir = out_dir
        check_queue_output_layout(out_dir, per_frame_results=config.per_frame_results)
        if detector.writes_bbox_json:
            for hand in config.hands:
                (out_dir / f"{clip.stem}_{hand}_bbox.json").unlink(missing_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        bbox_paths = {
            hand: out_dir / f"{out_dir.name}_{hand}_bbox.json" for hand in config.hands
        }

        # Explicit pre-decoded frames (tests and library callers): preserve the
        # direct detector.run + CPU ThreadPoolExecutor path cleanly.
        if request.frames is not None:
            clip.frame_regime = FrameStrategy.IN_MEMORY
            self._run_in_memory(
                clip,
                request.frames if max_frames is None else request.frames[:max_frames],
                K_model,
                bbox_paths,
                crops_out,
                use_gpu_crop=False,
                validate_frame_times=validate_frame_times,
            )
            return

        can_gpu_pc = self._use_gpu_perspective_crop(K_model)
        needs_whole_clip = getattr(detector, "requires_full_clip", None)
        if needs_whole_clip is False:
            self._run_stream(
                clip,
                video_path,
                K_model,
                bbox_paths,
                crops_out,
                max_frames=max_frames,
                can_gpu_pc=can_gpu_pc,
                validate_frame_times=validate_frame_times,
            )
            return

        # A run()-only backend without a chunking contract must see one clip.
        if needs_whole_clip is None or not isinstance(detector, WholeClipDetector):
            clip.frame_regime = FrameStrategy.FULL_DECODE
            self._run_in_memory(
                clip,
                decode_all_frames(str(video_path), max_frames),
                K_model,
                bbox_paths,
                crops_out,
                use_gpu_crop=can_gpu_pc,
                validate_frame_times=validate_frame_times,
            )
            return

        estimated_bytes = (
            num_frames_est * clip.height * clip.width * 3
            if num_frames_est > 0 and clip.height > 0 and clip.width > 0
            else None
        )
        cache_in_ram = (
            estimated_bytes is not None
            and estimated_bytes <= self.ram_cache_budget_bytes
        )
        self._run_full_clip(
            clip,
            video_path,
            K_model,
            bbox_paths,
            crops_out,
            max_frames=max_frames,
            cache_in_ram=cache_in_ram,
            can_gpu_pc=can_gpu_pc,
            validate_frame_times=validate_frame_times,
        )

    def _run_in_memory(
        self,
        clip: PreparedClip,
        frames: list,
        K_model,
        bbox_paths: dict[str, Path],
        crops_out,
        *,
        use_gpu_crop: bool,
        validate_frame_times,
    ) -> None:
        config = self.config
        detector = self.bbox_detector
        video_path = Path(clip.request.video)
        clip.times["decode_end"] = time.time()
        if not frames:
            raise RuntimeError(f"[infer_video] {video_path}: no frames decoded.")
        image_ids = [f"{idx:06d}" for idx in range(len(frames))]
        clip.image_ids = image_ids
        needs_times = getattr(detector, "requires_frame_times", False)
        frame_times = None
        if config.smooth or needs_times:
            frame_times = {f"{idx:06d}": idx / clip.fps for idx in range(len(frames))}
        clip.frame_times = frame_times

        bboxes_per_image = detector.run(
            image_ids=image_ids,
            images_bgr=frames,
            hands=config.hands,
            output_paths_per_hand=bbox_paths,
            **({"frame_times": frame_times} if needs_times else {}),
        )
        clip.bboxes_per_image = bboxes_per_image
        clip.times["detect_end"] = time.time()

        if config.smooth:
            if frame_times is None:
                raise ValueError("Adaptive smoothing requires frame_times in seconds")
            validate_frame_times([frame_times[i] for i in image_ids], len(image_ids))
        clip.intrinsics_per_image = dict.fromkeys(image_ids, K_model)
        if use_gpu_crop:
            gpu_crop_jobs = []
            for frame_idx, image_id in enumerate(image_ids):
                bboxes_per_hand = bboxes_per_image.get(image_id, {})
                for hand in config.hands:
                    bbox = bboxes_per_hand.get(hand)
                    if bbox is None:
                        log.info("[Skip] %s %s: no reliable hand bbox", image_id, hand)
                        continue
                    gpu_crop_jobs.append(
                        (frame_idx, image_id, hand, np.asarray(bbox, dtype=np.float32))
                    )
            clip.num_jobs = len(gpu_crop_jobs)
            records, crops, failed = _crop_frames_gpu_chunked(
                frames,
                gpu_crop_jobs,
                K_model,
                camera_mode=config.camera_mode,
                device=self.device,
                stream=self.stream,
                chunk_frames=self.stream_chunk_size,
            )
            clip.num_failed_crops += failed
            del gpu_crop_jobs, frames
        else:
            crop_jobs = []
            for image_bgr, image_id in zip(frames, image_ids):
                bboxes_per_hand = bboxes_per_image.get(image_id, {})
                for hand in config.hands:
                    bbox = bboxes_per_hand.get(hand)
                    if bbox is None:
                        log.info("[Skip] %s %s: no reliable hand bbox", image_id, hand)
                        continue
                    crop_jobs.append(
                        (
                            image_id,
                            hand,
                            image_bgr,
                            np.asarray(bbox, dtype=np.float32),
                            K_model,
                        )
                    )
            clip.num_jobs = len(crop_jobs)
            records, crops, failed = self._crop_records_cpu(crop_jobs)
            clip.num_failed_crops += failed
            del crop_jobs, frames

        clip.records = records
        if crops_out is not None:
            crops_out(clip, crops)
        else:
            clip.crops = crops
        clip.times["crop_end"] = time.time()

    def _run_stream(
        self,
        clip: PreparedClip,
        video_path: Path,
        K_model,
        bbox_paths: dict[str, Path],
        crops_out,
        *,
        max_frames: int | None,
        can_gpu_pc: bool,
        validate_frame_times,
    ) -> None:
        """Finalize each independent chunk before releasing its source pixels."""
        from inference.media._pyav_video import iter_video_chunks_pyav

        config = self.config
        detector = self.bbox_detector
        clip.frame_regime = FrameStrategy.STREAM

        all_bbox_per_hand: dict[str, dict[str, np.ndarray]] = {
            hand: {} for hand in config.hands
        }
        bboxes_per_image: dict[str, dict[str, np.ndarray]] = {}
        records: list[dict[str, Any]] = []
        crops: list[np.ndarray] = []
        total_frames = 0
        total_jobs = 0
        decode_s = 0.0
        detect_s = 0.0
        crop_s = 0.0
        t_loop_start = time.time()

        with (
            contextlib.closing(
                iter_video_chunks_pyav(
                    str(video_path),
                    chunk_size=self.stream_chunk_size,
                    threads=self.pyav_threads,
                    max_frames=max_frames,
                )
            ) as chunk_iter,
            contextlib.ExitStack() as stack,
        ):
            cpu_pool = (
                None
                if can_gpu_pc
                else stack.enter_context(
                    ThreadPoolExecutor(max_workers=config.crop_workers)
                )
            )
            while True:
                t_dec = time.perf_counter()
                try:
                    chunk_frames, _, _ = next(chunk_iter)
                except StopIteration:
                    break
                decode_s += time.perf_counter() - t_dec
                if not chunk_frames:
                    continue

                if total_frames == 0:
                    clip.height, clip.width = chunk_frames[0].shape[:2]

                chunk_image_ids = [
                    f"{total_frames + local_i:06d}"
                    for local_i in range(len(chunk_frames))
                ]
                total_frames += len(chunk_frames)

                t_det = time.perf_counter()
                options = {}
                if getattr(detector, "requires_frame_times", False):
                    options["frame_times"] = {
                        image_id: i / clip.fps
                        for i, image_id in enumerate(
                            chunk_image_ids, total_frames - len(chunk_frames)
                        )
                    }
                chunk_boxes = detector.run(
                    image_ids=chunk_image_ids,
                    images_bgr=chunk_frames,
                    hands=config.hands,
                    **options,
                )
                for img_id in chunk_image_ids:
                    bboxes_per_image[img_id] = {}
                    for hand, bbox in chunk_boxes.get(img_id, {}).items():
                        arr = np.asarray(bbox, dtype=np.float32)
                        all_bbox_per_hand[hand][img_id] = arr
                        bboxes_per_image[img_id][hand] = arr
                detect_s += time.perf_counter() - t_det

                t_crop = time.perf_counter()
                if can_gpu_pc:
                    chunk_gpu_jobs = []
                    for local_i, img_id in enumerate(chunk_image_ids):
                        frame_boxes = bboxes_per_image[img_id]
                        for hand in config.hands:
                            bbox = frame_boxes.get(hand)
                            if bbox is None:
                                log.info(
                                    "[Skip] %s %s: no reliable hand bbox", img_id, hand
                                )
                                continue
                            chunk_gpu_jobs.append((local_i, img_id, hand, bbox))
                    total_jobs += len(chunk_gpu_jobs)
                    if chunk_gpu_jobs:
                        chunk_recs, chunk_crops, n_failed = _crop_frames_gpu_chunked(
                            chunk_frames,
                            chunk_gpu_jobs,
                            K_model,
                            camera_mode=config.camera_mode,
                            device=self.device,
                            stream=self.stream,
                            chunk_frames=self.stream_chunk_size,
                        )
                        records.extend(chunk_recs)
                        crops.extend(chunk_crops)
                        clip.num_failed_crops += n_failed
                else:
                    chunk_cpu_jobs = []
                    for local_i, img_id in enumerate(chunk_image_ids):
                        frame_boxes = bboxes_per_image[img_id]
                        for hand in config.hands:
                            bbox = frame_boxes.get(hand)
                            if bbox is None:
                                log.info(
                                    "[Skip] %s %s: no reliable hand bbox", img_id, hand
                                )
                                continue
                            chunk_cpu_jobs.append(
                                (img_id, hand, chunk_frames[local_i], bbox, K_model)
                            )
                    total_jobs += len(chunk_cpu_jobs)
                    if chunk_cpu_jobs:
                        chunk_recs, chunk_crops, n_failed = self._crop_records_cpu(
                            chunk_cpu_jobs, pool=cpu_pool
                        )
                        records.extend(chunk_recs)
                        crops.extend(chunk_crops)
                        clip.num_failed_crops += n_failed
                crop_s += time.perf_counter() - t_crop
                del chunk_frames

        if total_frames == 0:
            raise RuntimeError(f"[infer_video] {video_path}: no frames decoded.")

        image_ids = [f"{idx:06d}" for idx in range(total_frames)]
        clip.image_ids = image_ids
        frame_times = (
            {f"{idx:06d}": idx / clip.fps for idx in range(total_frames)}
            if config.smooth
            else None
        )
        if config.smooth:
            assert frame_times is not None
            validate_frame_times([frame_times[i] for i in image_ids], len(image_ids))
        clip.frame_times = frame_times

        if detector.writes_bbox_json:
            _write_bbox_jsons(all_bbox_per_hand, config.hands, bbox_paths)
        for hand in config.hands:
            num_without = total_frames - len(all_bbox_per_hand[hand])
            if num_without:
                log.info(
                    "[Skip] %d image(s) had no reliable %s hand bbox", num_without, hand
                )

        clip.bboxes_per_image = bboxes_per_image
        clip.intrinsics_per_image = dict.fromkeys(image_ids, K_model)
        clip.num_jobs = total_jobs
        clip.records = records
        if crops_out is not None:
            crops_out(clip, crops)
        else:
            clip.crops = crops
        clip.times["decode_end"] = t_loop_start + decode_s
        clip.times["detect_end"] = clip.times["decode_end"] + detect_s
        clip.times["crop_end"] = clip.times["detect_end"] + crop_s

    def _run_full_clip(
        self,
        clip: PreparedClip,
        video_path: Path,
        K_model,
        bbox_paths: dict[str, Path],
        crops_out,
        *,
        max_frames: int | None,
        cache_in_ram: bool,
        can_gpu_pc: bool,
        validate_frame_times,
    ) -> None:
        """Collect detections across chunks, then crop using the final boxes."""
        from inference.media._pyav_video import (
            SeekablePyAVFrames,
            iter_video_chunks_pyav,
        )

        config = self.config
        detector = self.bbox_detector
        needs_images = getattr(detector, "requires_images_for_finalize", False)

        ram_frames: list[np.ndarray] | None = [] if cache_in_ram else None
        ram_bytes = 0
        all_dets: list = []
        all_pts: list[int] = []
        all_kf_pts: list[int] = []
        total_frames = 0
        decode_s = 0.0
        detect_s = 0.0
        t_pass1_start = time.time()

        with contextlib.closing(
            iter_video_chunks_pyav(
                str(video_path),
                chunk_size=self.stream_chunk_size,
                threads=self.pyav_threads,
                max_frames=max_frames,
            )
        ) as chunk_iter:
            while True:
                t_dec = time.perf_counter()
                try:
                    chunk_frames, chunk_pts, chunk_kf = next(chunk_iter)
                except StopIteration:
                    break
                decode_s += time.perf_counter() - t_dec
                if not chunk_frames:
                    continue

                if total_frames == 0:
                    clip.height, clip.width = chunk_frames[0].shape[:2]

                t_det = time.perf_counter()
                all_dets.extend(detector.detect_frames(chunk_frames))
                detect_s += time.perf_counter() - t_det

                if needs_images:
                    all_pts.extend(chunk_pts)
                    all_kf_pts.extend(chunk_kf)
                total_frames += len(chunk_frames)

                if ram_frames is not None:
                    ram_bytes += sum(f.nbytes for f in chunk_frames)
                    if ram_bytes <= self.ram_cache_budget_bytes:
                        ram_frames.extend(chunk_frames)
                    else:
                        log.info(
                            "[PrepareStage] %s exceeded RAM cache budget (%d > %d B); "
                            "switching to REDECODE",
                            clip.stem,
                            ram_bytes,
                            self.ram_cache_budget_bytes,
                        )
                        ram_frames = None
                del chunk_frames

        if total_frames == 0:
            raise RuntimeError(f"[infer_video] {video_path}: no frames decoded.")

        image_ids = [f"{idx:06d}" for idx in range(total_frames)]
        clip.image_ids = image_ids
        frame_times = {
            image_id: idx / clip.fps for idx, image_id in enumerate(image_ids)
        }
        clip.frame_times = frame_times
        if config.smooth:
            validate_frame_times([frame_times[i] for i in image_ids], len(image_ids))

        t_track = time.perf_counter()
        with contextlib.ExitStack() as stack:
            images = None
            if needs_images:
                images = (
                    ram_frames
                    if ram_frames is not None
                    else stack.enter_context(
                        SeekablePyAVFrames(str(video_path), all_pts, all_kf_pts)
                    )
                )
            bbox_per_hand = detector.finalize_detections(
                image_ids,
                all_dets,
                config.hands,
                (clip.width, clip.height),
                frame_times=frame_times,
                images_bgr=images,
            )
        detect_s += time.perf_counter() - t_track
        del images, all_dets

        if detector.writes_bbox_json:
            _write_bbox_jsons(bbox_per_hand, config.hands, bbox_paths)
        bboxes_per_image = _bboxes_per_image_from_hand_dict(
            image_ids, bbox_per_hand, config.hands
        )
        clip.bboxes_per_image = bboxes_per_image
        clip.intrinsics_per_image = dict.fromkeys(image_ids, K_model)
        clip.times["decode_end"] = t_pass1_start + decode_s
        clip.times["detect_end"] = clip.times["decode_end"] + detect_s

        t_crop_start = time.perf_counter()
        records: list[dict[str, Any]] = []
        crops: list[np.ndarray] = []

        if ram_frames is not None:
            clip.frame_regime = FrameStrategy.CACHE_FRAMES
            if can_gpu_pc:
                gpu_crop_jobs = []
                for frame_idx, image_id in enumerate(image_ids):
                    bboxes_per_hand = bboxes_per_image.get(image_id, {})
                    for hand in config.hands:
                        bbox = bboxes_per_hand.get(hand)
                        if bbox is None:
                            log.info(
                                "[Skip] %s %s: no reliable hand bbox", image_id, hand
                            )
                            continue
                        gpu_crop_jobs.append((frame_idx, image_id, hand, bbox))
                clip.num_jobs = len(gpu_crop_jobs)
                records, crops, failed = _crop_frames_gpu_chunked(
                    ram_frames,
                    gpu_crop_jobs,
                    K_model,
                    camera_mode=config.camera_mode,
                    device=self.device,
                    stream=self.stream,
                    chunk_frames=self.stream_chunk_size,
                )
                clip.num_failed_crops += failed
            else:
                cpu_crop_jobs = []
                for image_bgr, image_id in zip(ram_frames, image_ids):
                    bboxes_per_hand = bboxes_per_image.get(image_id, {})
                    for hand in config.hands:
                        bbox = bboxes_per_hand.get(hand)
                        if bbox is None:
                            log.info(
                                "[Skip] %s %s: no reliable hand bbox", image_id, hand
                            )
                            continue
                        cpu_crop_jobs.append((image_id, hand, image_bgr, bbox, K_model))
                clip.num_jobs = len(cpu_crop_jobs)
                records, crops, failed = self._crop_records_cpu(cpu_crop_jobs)
                clip.num_failed_crops += failed
            del ram_frames
        else:
            clip.frame_regime = FrameStrategy.REDECODE
            total_jobs = 0
            for image_id in image_ids:
                bboxes_per_hand = bboxes_per_image.get(image_id, {})
                for hand in config.hands:
                    if bboxes_per_hand.get(hand) is None:
                        log.info("[Skip] %s %s: no reliable hand bbox", image_id, hand)
                    else:
                        total_jobs += 1
            clip.num_jobs = total_jobs

            if total_jobs > 0:
                frame_offset = 0
                with (
                    contextlib.closing(
                        iter_video_chunks_pyav(
                            str(video_path),
                            chunk_size=self.stream_chunk_size,
                            threads=self.pyav_threads,
                            max_frames=max_frames,
                        )
                    ) as pass2_iter,
                    contextlib.ExitStack() as stack,
                ):
                    cpu_pool = (
                        None
                        if can_gpu_pc
                        else stack.enter_context(
                            ThreadPoolExecutor(max_workers=config.crop_workers)
                        )
                    )
                    for chunk_frames, _, _ in pass2_iter:
                        chunk_len = len(chunk_frames)
                        if can_gpu_pc:
                            chunk_gpu_jobs = []
                            for local_i in range(chunk_len):
                                global_i = frame_offset + local_i
                                if global_i >= total_frames:
                                    break
                                img_id = image_ids[global_i]
                                frame_boxes = bboxes_per_image.get(img_id, {})
                                for hand in config.hands:
                                    bbox = frame_boxes.get(hand)
                                    if bbox is not None:
                                        chunk_gpu_jobs.append(
                                            (local_i, img_id, hand, bbox)
                                        )
                            if chunk_gpu_jobs:
                                chunk_recs, chunk_crops, n_failed = (
                                    _crop_frames_gpu_chunked(
                                        chunk_frames,
                                        chunk_gpu_jobs,
                                        K_model,
                                        camera_mode=config.camera_mode,
                                        device=self.device,
                                        stream=self.stream,
                                        chunk_frames=self.stream_chunk_size,
                                    )
                                )
                                records.extend(chunk_recs)
                                crops.extend(chunk_crops)
                                clip.num_failed_crops += n_failed
                        else:
                            chunk_cpu_jobs = []
                            for local_i in range(chunk_len):
                                global_i = frame_offset + local_i
                                if global_i >= total_frames:
                                    break
                                img_id = image_ids[global_i]
                                frame_boxes = bboxes_per_image.get(img_id, {})
                                for hand in config.hands:
                                    bbox = frame_boxes.get(hand)
                                    if bbox is not None:
                                        chunk_cpu_jobs.append(
                                            (
                                                img_id,
                                                hand,
                                                chunk_frames[local_i],
                                                bbox,
                                                K_model,
                                            )
                                        )
                            if chunk_cpu_jobs:
                                chunk_recs, chunk_crops, n_failed = (
                                    self._crop_records_cpu(
                                        chunk_cpu_jobs, pool=cpu_pool
                                    )
                                )
                                records.extend(chunk_recs)
                                crops.extend(chunk_crops)
                                clip.num_failed_crops += n_failed
                        frame_offset += chunk_len
                        del chunk_frames
                if frame_offset != total_frames:
                    raise RuntimeError(
                        f"[PrepareStage] {video_path}: Pass 2 decoded {frame_offset} "
                        f"frame(s), expected {total_frames}"
                    )

        clip.records = records
        if crops_out is not None:
            crops_out(clip, crops)
        else:
            clip.crops = crops
        clip.times["crop_end"] = clip.times["detect_end"] + (
            time.perf_counter() - t_crop_start
        )


# --------------------------------------------------------------------------- stage 2


class HeadStage:
    """Stage 2: batch assembly, upload and ``forward_step_head``."""

    def __init__(self, predictor, config: StageConfig, *, own_stream: bool = False):
        self.predictor = predictor
        self.config = config
        self.device = torch.device(predictor.device)
        self.cuda = self.device.type == "cuda"
        if self.cuda and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        # One stream for the whole run (a new stream per clip makes the caching
        # allocator keep a separate block pool per stream).
        self.stream = (
            torch.cuda.Stream(device=self.device)
            if (self.cuda and own_stream)
            else None
        )
        if self.stream is not None:
            # Order the first forward after model setup, even without warmup.
            self.stream.wait_stream(torch.cuda.current_stream(self.device))

    @torch.no_grad()
    def run(
        self, clip: PreparedClip, emit: Callable[[HeadBatch], None], crops=None
    ) -> int:
        """Run every forward batch of ``clip``; ``emit`` each one. Returns the count."""
        from .crop_stream import StreamedCropBatches
        from inference.preprocessing.crop import normalize_crop

        predictor = self.predictor
        crops = clip.crops if crops is None else crops
        records = clip.records
        if len(records) != (0 if crops is None else len(crops)):
            raise RuntimeError(
                f"{clip.stem}: {len(records)} crop records but "
                f"{0 if crops is None else len(crops)} crops"
            )
        dtype = predictor.dtype

        def build(index):
            record = dict(records[index])
            record["crop_tensor"] = normalize_crop(np.asarray(crops[index]))
            return record["image_id"], record["real_hand_side"], record

        stream_ctx = (
            torch.cuda.stream(self.stream)
            if self.stream is not None
            else contextlib.nullcontext()
        )
        count = 0
        start = 0
        with stream_ctx:
            with StreamedCropBatches(
                range(len(records)),
                build,
                batch_size=predictor.batch_size,
                device=predictor.device,
                workers=self.config.norm_workers,
                copy_stream=predictor._crop_copy_stream(),
            ) as crop_batches:
                for staged in crop_batches:
                    batch_hand_data = staged.hand_data
                    batch = predictor._assemble_batch(batch_hand_data, staged)
                    with torch.autocast(
                        self.device.type, dtype=dtype, enabled=(dtype != torch.float32)
                    ):
                        head = predictor.model.forward_step_head(batch, train=False)
                    batch.pop("img")
                    # The head's reads of the images are queued; reuse the slot.
                    staged.release()
                    ready_event = None
                    if self.cuda:
                        ready_event = torch.cuda.Event()
                        ready_event.record(torch.cuda.current_stream(self.device))
                    emit(HeadBatch(start, batch_hand_data, batch, head, ready_event))
                    start += len(batch_hand_data)
                    count += 1
        if start != len(records):
            raise RuntimeError(
                f"{clip.stem}: forward batches covered {start} of {len(records)} crops"
            )
        return count


# --------------------------------------------------------------------------- stage 3


def _record_stream(obj, stream) -> None:
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, dict):
        for value in obj.values():
            _record_stream(value, stream)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _record_stream(value, stream)


def save_clip_outputs(
    clip: PreparedClip, results_per_hand: dict, hands: list, *, per_frame_results=False
) -> dict:
    """Write the same prediction layout as process_video, including empty hands."""
    from .results_io import save_predictions

    total_frames = len(clip.image_ids)
    inference_results = {"left": {}, "right": {}, **results_per_hand}
    for hand in hands:
        n_inferred = len(inference_results[hand])
        print(
            f"[infer_video] {clip.stem} {hand}: {n_inferred}/{total_frames} frames "
            f"inferred ({total_frames - n_inferred} skipped — no prediction)"
        )
    if not any(inference_results[hand] for hand in hands):
        raise RuntimeError(
            f"[infer_video] {clip.request.video}: 0/{total_frames} frames inferred across "
            "the requested hands. Check bbox inputs, frame IDs, and detector confidence."
        )
    save_predictions(
        clip.out_dir, inference_results, per_frame_results=per_frame_results
    )
    return {hand: len(inference_results[hand]) for hand in hands}


#: What the perf.json latencies of a three-stage clip measure (written into its
#: metadata): the stages overlap other videos, so these are per-frame wall times
#: of this clip's stage spans, including waits, not the single-video meanings of
#: ``inference.perf.STAGE_DESCRIPTIONS``.
THREE_STAGE_PERF_MEANING = {
    "bbox_detection": "stage 1: detection + tracking of the decoded clip",
    "preprocessing": "stage 1: uint8 crops of every hand",
    "model_forward": "stage 2 wall time for the clip: waiting for crop slots, "
    "normalization, upload, forward_step_head",
    "post_forward": "stage 3 from its first head batch of the clip to the last, "
    "including waits for stage 2 (SOMA decode, mirror)",
    "adaptive_smoothing": "stage 3: results assembly and smoothing",
    "overlay_rendering": "optional source re-decode and overlay export after inference",
    "total_wall": "stage 1 start to stage 3 end of the clip (overlaps other clips)",
}


class SomaStage:
    """Stage 3: SOMA decode, mirror, results, smoothing, export."""

    def __init__(
        self,
        predictor,
        config: StageConfig,
        *,
        writer: Callable | None = None,
        model_load_ms: float | None = None,
    ):
        self.predictor = predictor
        self.config = config
        self.device = torch.device(predictor.device)
        self.cuda = self.device.type == "cuda"
        if self.cuda and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.writer = writer
        self.model_load_ms = model_load_ms
        self._batcher = None
        self._perf_writer = None

    def begin(self, clip: PreparedClip) -> None:
        from .soma_batching import SomaBatcher

        self._batcher = SomaBatcher(
            self.predictor,
            getattr(self.predictor, "soma_batch_size", 0),
            defer_geometry=bool(self.config.smooth),
        )
        clip.times.setdefault("s3_start", time.time())

    def discard(self) -> None:
        self._batcher = None

    @torch.no_grad()
    def add(self, head_batch: HeadBatch) -> None:
        if head_batch.ready_event is not None:
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(head_batch.ready_event)
            # Stage 2's tensors were allocated on its stream; keep the
            # allocator from reusing them while this stream may read them.
            _record_stream((head_batch.batch, head_batch.head), stream)
        self._batcher.add(head_batch.batch, head_batch.hand_data, head_batch.head)

    @torch.no_grad()
    def finish(self, clip: PreparedClip) -> dict:
        predictor = self.predictor
        hands = self.config.hands
        clip.times["s3_batches_end"] = time.time()
        try:
            predictions = self._batcher.finish()
        finally:
            self.discard()
        prepared_inputs_by_image: dict = {}
        for record in clip.records:
            prepared_inputs_by_image.setdefault(record["image_id"], {})[
                record["real_hand_side"]
            ] = record
        results_per_hand = predictor._results_per_hand(
            predictions, hands, prepared_inputs_by_image
        )
        t_smooth = time.time()
        predictor.postprocess_results(
            results_per_hand,
            clip.image_ids,
            clip.bboxes_per_image,
            frame_times=clip.frame_times,
            intrinsics_per_image=clip.intrinsics_per_image,
            source_cameras_per_image=None,
        )
        clip.times["s3_smooth_end"] = time.time()
        clip.times["smooth_s"] = clip.times["s3_smooth_end"] - t_smooth
        with (
            staged_exports(clip.out_dir)
            if self.writer is None
            else contextlib.nullcontext(clip.out_dir)
        ) as output:
            if self.config.postprocessing_qc:
                from .results_io import write_quality_report

                report_dir = output
                # Keep a diagnostic for an empty first run, but never replace
                # the QC belonging to an older, successfully published pair.
                if not any(results_per_hand.values()) and not any(
                    clip.out_dir.glob("*_results.npz")
                ):
                    report_dir = clip.out_dir
                write_quality_report(
                    report_dir / "quality_control.json",
                    results_per_hand,
                    num_frames=len(clip.image_ids),
                    K=clip.intrinsics_per_image[clip.image_ids[0]],
                    image_size=(clip.width, clip.height),
                    fps=clip.fps,
                    max_bad_frac=self.config.qc_max_bad_frac,
                    clip=clip.stem,
                )
            if self.writer is not None:
                counts = self.writer(clip, results_per_hand, hands)
            else:
                counts = self._export(
                    dataclasses.replace(clip, out_dir=output), results_per_hand
                )
        clip.times["s3_end"] = time.time()
        self._write_perf(clip)
        return counts

    def _export(self, clip, results_per_hand):
        if self.config.save_npzs:
            self.predictor.save_results(
                results_per_hand,
                {
                    hand: {
                        image_id: clip.out_dir / f"frame{image_id}_{hand}_soma.npz"
                        for image_id in results
                    }
                    for hand, results in results_per_hand.items()
                },
            )
        counts = save_clip_outputs(
            clip,
            results_per_hand,
            self.config.hands,
            per_frame_results=self.config.per_frame_results,
        )
        if self.config.save_videos or self.config.save_images:
            from inference.visualization.three_stage import render_prepared_clip

            clip.times["overlay_start"] = time.time()
            render_prepared_clip(clip, results_per_hand, self.predictor, self.config)
            clip.times["overlay_end"] = time.time()
        return counts

    def _write_perf(self, clip: PreparedClip) -> None:
        if clip.out_dir is None or not clip.image_ids:
            return
        from inference.perf import LocalPerfWriter, PerfStage

        n = len(clip.image_ids)
        t = clip.times
        writer = self._perf_writer
        if writer is None:
            writer = LocalPerfWriter(
                output_path=self.config.perf_output or clip.out_dir / "perf.json",
                metadata={
                    **(self.config.perf_metadata or {}),
                    "three_stage": True,
                    "three_stage_latencies": dict(THREE_STAGE_PERF_MEANING),
                },
            )
            if self.model_load_ms is not None:
                writer.record_latency(PerfStage.MODEL_LOAD, self.model_load_ms)
            if self.config.perf_output:
                self._perf_writer = writer
        writer.record_frames(n)

        def per_frame(a, b):
            return (t[b] - t[a]) * 1000.0 / n if a in t and b in t else None

        for stage, value in (
            (PerfStage.BBOX_DETECTION, per_frame("decode_end", "detect_end")),
            (PerfStage.PREPROCESSING, per_frame("detect_end", "crop_end")),
            (PerfStage.MODEL_FORWARD, per_frame("s2_start", "s2_end")),
            (PerfStage.POST_FORWARD, per_frame("s3_start", "s3_batches_end")),
            (
                PerfStage.ADAPTIVE_SMOOTHING,
                per_frame("s3_batches_end", "s3_smooth_end"),
            ),
            (PerfStage.OVERLAY_RENDERING, per_frame("overlay_start", "overlay_end")),
            (PerfStage.TOTAL_WALL, per_frame("s1_start", "s3_end")),
        ):
            if value is not None:
                writer.record_latency(stage, value)
        if not self.config.perf_output:
            writer.write()

    def finish_queue(self) -> None:
        """Publish an explicit --perf_output once, with successful items only."""
        writer, self._perf_writer = self._perf_writer, None
        if writer is not None:
            writer.write()


# --------------------------------------------------------------------------- records


def clip_record(clip: PreparedClip, status: str | None = None) -> dict:
    """Per-video summary record (driver JSON)."""
    request = clip.request
    t = dict(clip.times)
    start = t.get("s1_start")
    end = t.get("s3_end") or t.get("failed_at") or time.time()
    record = {
        "i": request.index,
        "name": request.name,
        "video": request.video,
        "out_root": request.out_root,
        "status": status or ("ok" if clip.error is None else "error"),
        "frames": len(clip.image_ids),
        "crop_jobs": clip.num_jobs,
        "crops": len(clip.records),
        "failed_crops": clip.num_failed_crops,
        "t_start_epoch": start,
        "t_end_epoch": end,
        "wall_s": (end - start) if start else None,
        "times": t,
    }
    if clip.frame_regime is not None:
        record["frame_regime"] = clip.frame_regime.value
        record["frame_strategy"] = clip.frame_regime.name
    if clip.error is not None:
        record.update(
            error=clip.error,
            error_class=clip.error_class,
            error_stage=clip.error_stage,
            traceback=clip.error_traceback,
        )
    return record


# --------------------------------------------------------------------------- thr mode


class _Stopped(Exception):
    pass


class ThreadedThreeStage:
    """thr mode: stage 1 and 2 on worker threads, stage 3 on the calling thread.

    Args:
        prepare_ahead: 1 (default): stage 1 starts decoding the next clip
            only after stage 2 has taken the previous one (at most one prepared
            clip waits). 2: one more clip may be prepared while one waits.
        soma_videos: Clips stage 2 may have handed to stage 3 and stage 3 has
            not finished (bounds the GPU memory held by queued head batches).
        warp_mempool: Enable Warp's memory pool on the device while running.
            py-soma-x disables it; then every Warp temporary is freed with
            ``cudaFree``, which waits for the whole device (also for stage 2).
            Only the allocation method changes.
    """

    def __init__(
        self,
        prepare: PrepareStage,
        head: HeadStage,
        soma: SomaStage,
        *,
        prepare_ahead: int = 1,
        soma_videos: int = 2,
        warp_mempool: bool = False,
        poll_s: float = 0.1,
    ):
        if prepare_ahead < 1 or soma_videos < 1:
            raise ValueError("prepare_ahead and soma_videos must be >= 1")
        self.prepare = prepare
        self.head = head
        self.soma = soma
        self.prepare_ahead = prepare_ahead
        self.soma_videos = soma_videos
        self.warp_mempool = warp_mempool
        self.poll_s = poll_s
        self._stop = threading.Event()
        self.fatal: BaseException | None = None
        self.fatal_traceback: str | None = None
        self.in_flight: dict[int, PreparedClip] = {}
        self._lock = threading.Lock()

    # queue helpers that give up when the run stops
    def _put(self, q: queue.Queue, item) -> None:
        while True:
            if self._stop.is_set():
                raise _Stopped()
            try:
                q.put(item, timeout=self.poll_s)
                return
            except queue.Full:
                continue

    def _get(self, q: queue.Queue):
        while True:
            if self._stop.is_set():
                raise _Stopped()
            try:
                return q.get(timeout=self.poll_s)
            except queue.Empty:
                continue

    def _wait(self, waitable) -> None:
        while not waitable(self.poll_s):
            if self._stop.is_set():
                raise _Stopped()

    def _set_fatal(self, exc: BaseException) -> None:
        with self._lock:
            if self.fatal is None:
                self.fatal = exc
                self.fatal_traceback = traceback.format_exc()[-4000:]
        self._stop.set()

    def _prepare_loop(self, requests: Iterable[ClipRequest], q12: queue.Queue) -> None:
        try:
            pending = iter(requests)
            while not self._stop.is_set():
                # Advancing the iterator can claim a video for this worker.
                request = next(pending, None)
                if request is None:
                    self._put(q12, _END)
                    return
                claimed = PreparedClip(request=request)
                with self._lock:
                    self.in_flight[request.index] = claimed
                if self._stop.is_set():
                    return
                try:
                    clip = self.prepare.run(request)
                except BaseException as exc:
                    claimed.fail("prepare", exc)
                    raise
                with self._lock:
                    if request.index not in self.in_flight:
                        return  # already reported after a timed-out join
                    self.in_flight[request.index] = clip
                taken = threading.Event()
                self._put(q12, (clip, taken))
                if self.prepare_ahead <= 1:
                    self._wait(taken.wait)
        except _Stopped:
            return
        except BaseException as exc:  # noqa: BLE001
            self._set_fatal(exc)

    def _head_loop(
        self, q12: queue.Queue, q23: queue.Queue, slots: threading.Semaphore
    ) -> None:
        try:
            while True:
                item = self._get(q12)
                if item == _END:
                    self._put(q23, ("end_of_queue", None, None))
                    return
                clip, taken = item
                taken.set()
                if clip.error is not None:
                    self._put(q23, ("fail", clip, None))
                    continue
                self._wait(lambda timeout: slots.acquire(timeout=timeout))
                clip.began = True
                clip.times["s2_start"] = time.time()
                self._put(q23, ("begin", clip, None))
                try:
                    self.head.run(
                        clip, lambda hb, clip=clip: self._put(q23, ("batch", clip, hb))
                    )
                except _Stopped:
                    raise
                except Exception as exc:  # noqa: BLE001
                    clip.fail("head", exc)
                    clip.times["failed_at"] = time.time()
                    self._put(q23, ("fail", clip, None))
                    if is_fatal_cuda_error(exc):
                        self._set_fatal(exc)
                        return
                    if isinstance(exc, torch.cuda.OutOfMemoryError):
                        torch.cuda.empty_cache()
                    continue
                finally:
                    clip.crops = None  # the uint8 crops are no longer needed
                clip.times["s2_end"] = time.time()
                self._put(q23, ("end", clip, None))
        except _Stopped:
            return
        except BaseException as exc:  # noqa: BLE001
            self._set_fatal(exc)

    def run(
        self, requests: Iterable[ClipRequest], on_record: Callable[[dict], None]
    ) -> None:
        """Process ``requests``; ``on_record`` gets one record per finished clip."""
        q12: queue.Queue = queue.Queue(maxsize=1)
        q23: queue.Queue = queue.Queue()
        slots = threading.Semaphore(self.soma_videos)
        wp_restore = None
        if self.warp_mempool and self.soma.cuda:
            wp_restore = _enable_warp_mempool(self.soma.device)
        threads = [
            threading.Thread(
                target=self._prepare_loop,
                args=(requests, q12),
                name="egopost-t3-prepare",
                daemon=True,
            ),
            threading.Thread(
                target=self._head_loop,
                args=(q12, q23, slots),
                name="egopost-t3-head",
                daemon=True,
            ),
        ]
        for thread in threads:
            thread.start()
        current = None
        try:
            while True:
                kind, clip, payload = self._get(q23)
                if kind == "end_of_queue":
                    self.soma.finish_queue()
                    break
                if kind == "begin":
                    current = clip
                    try:
                        self.soma.begin(clip)
                    except Exception as exc:  # noqa: BLE001
                        clip.fail("soma", exc)
                elif kind == "batch":
                    if clip.error is None:
                        try:
                            self.soma.add(payload)
                        except Exception as exc:  # noqa: BLE001
                            clip.fail("soma", exc)
                            clip.times["failed_at"] = time.time()
                            self.soma.discard()
                            if is_fatal_cuda_error(exc):
                                raise
                            if isinstance(exc, torch.cuda.OutOfMemoryError):
                                torch.cuda.empty_cache()
                    del payload
                elif kind in ("end", "fail"):
                    if kind == "end" and clip.error is None:
                        try:
                            self.soma.finish(clip)
                        except Exception as exc:  # noqa: BLE001
                            clip.fail("soma", exc)
                            clip.times["failed_at"] = time.time()
                            self.soma.discard()
                            if is_fatal_cuda_error(exc):
                                raise
                            if isinstance(exc, torch.cuda.OutOfMemoryError):
                                torch.cuda.empty_cache()
                    else:
                        clip.times.setdefault("failed_at", time.time())
                        self.soma.discard()
                    if clip.began:
                        slots.release()
                    current = None
                    with self._lock:
                        self.in_flight.pop(clip.request.index, None)
                    clip.crops = None
                    on_record(clip_record(clip))
        except _Stopped:
            pass
        except BaseException as exc:  # noqa: BLE001
            if current is not None:
                current.fail("soma", exc)
            self._set_fatal(exc)
        finally:
            for thread in threads:
                thread.join(timeout=None if self.fatal is None else 60)
            if wp_restore is not None:
                wp_restore()
        if self.fatal is not None:
            with self._lock:
                unfinished = list(self.in_flight.values())
                self.in_flight.clear()
            for clip in unfinished:
                if clip.error is None:
                    clip.error = f"aborted: {type(self.fatal).__name__}: {self.fatal}"[
                        :2000
                    ]
                    clip.error_class = "Aborted"
                    clip.error_stage = "run"
                clip.times.setdefault("failed_at", time.time())
                on_record(clip_record(clip, status="aborted"))


def _enable_warp_mempool(device: torch.device):
    try:
        import warp as wp
    except ImportError:
        return None
    wp_device = wp.device_from_torch(device)
    was = wp.is_mempool_enabled(wp_device)
    wp.set_mempool_enabled(wp_device, True)

    def restore():
        wp.set_mempool_enabled(wp_device, was)

    return restore


def run_serial(
    prepare: PrepareStage,
    head: HeadStage,
    soma: SomaStage,
    requests: Iterable[ClipRequest],
    on_record: Callable[[dict], None],
    *,
    warp_mempool: bool = False,
) -> None:
    """The three stages one after the other per clip, in the calling thread."""
    wp_restore = (
        _enable_warp_mempool(soma.device) if warp_mempool and soma.cuda else None
    )
    try:
        for request in requests:
            try:
                clip = prepare.run(request)
            except Exception as exc:  # noqa: BLE001
                clip = PreparedClip(
                    request=request,
                    stem=Path(request.video).stem,
                    out_dir=Path(request.out_root) / Path(request.video).stem,
                )
                clip.fail("prepare", exc)
                clip.times["failed_at"] = time.time()
                if is_fatal_cuda_error(exc):
                    on_record(clip_record(clip, status="aborted"))
                    raise
            if clip.error is None:
                clip.began = True
                clip.times["s2_start"] = time.time()
                try:
                    try:
                        soma.begin(clip)
                        head.run(clip, soma.add)
                    finally:
                        clip.crops = None
                    clip.times["s2_end"] = time.time()
                    soma.finish(clip)
                except Exception as exc:  # noqa: BLE001
                    clip.fail("head/soma", exc)
                    clip.times["failed_at"] = time.time()
                    soma.discard()
                    if is_fatal_cuda_error(exc):
                        on_record(clip_record(clip, status="aborted"))
                        raise
                    if isinstance(exc, torch.cuda.OutOfMemoryError):
                        torch.cuda.empty_cache()
            on_record(clip_record(clip))
        soma.finish_queue()
    finally:
        if wp_restore is not None:
            wp_restore()


# --------------------------------------------------------------------------- proc mode


def tensors_to(obj, device, non_blocking: bool = False):
    """Copy every tensor in a nested dict / list / tuple to ``device``."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=non_blocking)
    if isinstance(obj, dict):
        return {
            key: tensors_to(value, device, non_blocking) for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [tensors_to(value, device, non_blocking) for value in obj]
    if isinstance(obj, tuple):
        return tuple(tensors_to(value, device, non_blocking) for value in obj)
    return obj


def pack_head_batch(head_batch: HeadBatch) -> bytes:
    """Host bytes of one head batch for another process (dtype and strides kept)."""
    payload = {
        "start": head_batch.start,
        "rows": len(head_batch.hand_data),
        "batch": tensors_to(head_batch.batch, "cpu"),
        "head": tensors_to(head_batch.head, "cpu"),
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def unpack_head_batch(data: bytes, records: list, device) -> HeadBatch:
    """Inverse of ``pack_head_batch``; ``hand_data`` is the records' slice."""
    payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    start, rows = payload["start"], payload["rows"]
    return HeadBatch(
        start=start,
        hand_data=records[start : start + rows],
        batch=tensors_to(payload["batch"], device),
        head=tensors_to(payload["head"], device),
        ready_event=None,
    )


def claim_requests(
    requests: list[ClipRequest], claim_dir: str | None
) -> Iterator[ClipRequest]:
    """Yield the requests this worker claims (all of them without ``claim_dir``).

    Several workers sharing ``claim_dir`` take the queue in order, each item
    once: a claim is an exclusively created file ``<index>.claim``.
    """
    for request in requests:
        if claim_dir:
            path = os.path.join(claim_dir, f"{request.index:05d}.claim")
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                continue
            with os.fdopen(fd, "w") as fh:
                fh.write(f"{os.getpid()} {time.time():.6f}\n")
        yield request


def warm_detector(bbox_detector) -> list:
    warmup = getattr(bbox_detector, "warmup", None)
    return warmup() if warmup is not None else []


_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def load_predictor(settings: dict):
    """``EgoHandPredictor.from_checkpoint`` (+ backbone options) from driver settings.

    ``settings["mhr_presorted_sparse"]`` (default True) is passed on:
    ``from_checkpoint`` coalesces the MHR sparse matrix once
    (``mhr_presort.py``); ``predictor.mhr_presort`` records what it patched.
    The backbone options (``configure_backbone``) are applied here, so the load
    time includes them; their setup facts are on ``predictor.backbone_setup``.
    """
    from .predictor import EgoHandPredictor

    t = time.perf_counter()
    predictor = EgoHandPredictor.from_checkpoint(
        egohand_ckpt_path=settings["egohand_ckpt"],
        soma_hand_data_folder=settings["soma_hand_assets"],
        batch_size=settings["batch_size"],
        device=settings["device"],
        dtype=_DTYPES[settings["dtype"]],
        smooth=settings["smooth"],
        use_perspective_cropping=settings["use_perspective_cropping"],
        soma_batch_size=settings["soma_batch_size"],
        mhr_presorted_sparse=settings.get("mhr_presorted_sparse", True),
    )
    predictor.backbone_setup = configure_backbone(predictor, settings)
    return predictor, (time.perf_counter() - t) * 1000.0


# --------------------------------------------------------------------------- backbone options

BACKBONE_COMPILE_SCOPES = ("off", "block", "whole")
# Fix Inductor reduction configs so concurrent cold compiles pick identical
# block sizes and reduction orders. Passed via torch.compile(options=...)
# because PyTorch Dynamo resets the process-global deterministic flag after
# each traced frame (convert_frame -> use_deterministic_algorithms).
DETERMINISTIC_INDUCTOR_OPTIONS = {"dynamic_scale_rblock": False, "deterministic": True}


def backbone_compile_scope(settings: dict) -> str:
    """``backbone_compile`` if set, else ``"block"`` for the legacy ``dino_compile``."""
    scope = settings.get("backbone_compile")
    if scope in (None, ""):
        scope = "block" if settings.get("dino_compile") else "off"
    if scope not in BACKBONE_COMPILE_SCOPES:
        raise ValueError(f"backbone_compile must be one of {BACKBONE_COMPILE_SCOPES}")
    return scope


def backbone_options_active(settings: dict) -> bool:
    return backbone_compile_scope(settings) != "off" or bool(
        settings.get("backbone_bf16_weights")
    )


def without_backbone_options(settings: dict) -> dict:
    """Settings for a process that never runs the backbone (proc mode P3)."""
    return {
        **settings,
        "dino_compile": False,
        "backbone_compile": "off",
        "backbone_bf16_weights": False,
    }


def configure_backbone(predictor, settings: dict) -> dict:
    """Apply the backbone options of ``settings`` to a loaded predictor.

    Order: weights first (``backbone_bf16_weights`` stores the Linear / Conv2d
    weights in bf16), then the compile settings (lazy: the compile itself
    happens on the first full batch, see ``warm_backbone``).
    All options off: nothing is touched.
    """
    scope = backbone_compile_scope(settings)
    bf16 = bool(settings.get("backbone_bf16_weights"))
    info: dict = {"compile": scope, "bf16_weights": bf16}
    if scope == "off" and not bf16:
        return info
    if bf16 and getattr(predictor, "dtype", None) != torch.bfloat16:
        # The weights only give the same values when the backbone runs under
        # bf16 autocast; float32 (no autocast) fails on the dtype mismatch and
        # float16 autocast would round the bf16 weights again.
        raise ValueError(
            "backbone_bf16_weights needs the bfloat16 inference dtype, got "
            f"{getattr(predictor, 'dtype', None)}"
        )
    backbone = getattr(predictor.model, "backbone", None)
    t = time.perf_counter()
    if bf16:
        cast = getattr(backbone, "cast_matmul_weights_bf16", None)
        if cast is None:
            raise RuntimeError(
                "backbone_bf16_weights requires a backbone with cast_matmul_weights_bf16()"
            )
        info["bf16_modules"] = cast()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    info["weights_s"] = time.perf_counter() - t
    if scope != "off":
        predictor.enable_backbone_compile(
            scope, options=dict(DETERMINISTIC_INDUCTOR_OPTIONS)
        )
        info["compile_options"] = dict(DETERMINISTIC_INDUCTOR_OPTIONS)
        info["full_batch_size"] = predictor.batch_size
    return info


def dynamo_counters() -> dict:
    """Graphs torch.compile has built so far in this process, recompiles, and
    the Inductor / AOTAutograd cache hits and misses (cache_*)."""
    try:
        from torch._dynamo.utils import counters
    except Exception:  # noqa: BLE001
        return {}
    out = {
        "unique_graphs": int(counters["stats"].get("unique_graphs", 0)),
        "recompiles": int(sum(counters["recompiles"].values()))
        if "recompiles" in counters
        else 0,
    }
    for group in ("inductor", "aot_autograd"):
        if group in counters:
            for key, value in counters[group].items():
                if "cache" in key:
                    out[f"cache_{key}"] = int(value)
    return out


@torch.no_grad()
def warm_backbone(predictor, calls: int = 3) -> dict | None:
    """Compile the backbone before the queue starts (once per process).

    Runs ``calls`` full batches of random crops through the backbone the way
    stage 2 calls it (``forward_step_head``: same batch size, the same
    ``_backbone_crop_w`` view of a float32 ``[B, 3, 256, 256]`` batch, no_grad,
    the same autocast), so the first real batch finds the compiled code and
    every timing after "ready" excludes compilation. The crops come from a
    private generator (the global RNG is untouched); outputs are discarded.
    Returns the first-call time (compile + Inductor's first-call tuning) and the
    later call times, or ``None`` when the backbone is not compiled.
    """
    from inference.preprocessing.crop import IMG_SIZE

    if calls < 1:
        raise ValueError(f"warm_backbone requires calls >= 1, got {calls}")
    model = getattr(predictor, "model", None)
    backbone = getattr(model, "backbone", None)
    batch = getattr(backbone, "_compiled_full_batch_size", None)
    if backbone is None or batch is None:
        return None
    device = torch.device(predictor.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device)
    generator.manual_seed(0)
    img = torch.randn(
        (batch, 3, IMG_SIZE, IMG_SIZE),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )
    crop = getattr(model, "_backbone_crop_w", None)
    x = img[:, :, :, crop[0] : crop[1]] if crop is not None else img
    dtype = predictor.dtype
    before = dynamo_counters()
    times = []
    for _ in range(calls):
        t = time.perf_counter()
        with torch.autocast(device.type, dtype=dtype, enabled=(dtype != torch.float32)):
            out = backbone(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t)
        del out
    after = dynamo_counters()
    try:
        import torch._inductor.config as inductor_config

        rblock = bool(inductor_config.dynamic_scale_rblock)
    except Exception:  # noqa: BLE001
        rblock = None
    return {
        "batch": batch,
        "input_shape": list(x.shape),
        "first_call_s": times[0],
        "later_calls_ms": [t * 1000.0 for t in times[1:]],
        "warmup_total_s": sum(times),
        "dynamo_before": before,
        "dynamo_after": after,
        "inductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
        "env_dynamic_scale_rblock": os.environ.get(
            "TORCHINDUCTOR_DYNAMIC_SCALE_RBLOCK"
        ),
        "global_config_dynamic_scale_rblock": rblock,
        "env_deterministic": os.environ.get("TORCHINDUCTOR_DETERMINISTIC"),
    }


def trim_for_stage(predictor, stage: str) -> None:
    """Drop the modules a proc-mode stage never calls and return their GPU memory.

    head: the SOMA hand layers (only ``forward_step`` / decode use them).
    soma: the DINOv3 backbone and the hand head (only ``forward_step_head``).
    """
    import gc

    model = predictor.model
    if stage == "head":
        model.soma_hand = None
    elif stage == "soma":
        model.backbone = None
        model.hand_head = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def stage_config_from_settings(settings: dict, camera_mode: str) -> StageConfig:
    return StageConfig(
        hands=list(settings["hands"]),
        use_perspective_cropping=settings["use_perspective_cropping"],
        camera_mode=camera_mode,
        batch_size=settings["batch_size"],
        smooth=settings["smooth"],
        crop_workers=settings.get("crop_workers", 8),
        norm_workers=settings.get("norm_workers", 4),
        rectify_pixel_aspect_ratio=settings.get("rectify_pixel_aspect_ratio", True),
        perf_metadata=settings.get("perf_metadata"),
        max_seconds=settings.get("max_seconds"),
        postprocessing_qc=settings.get("postprocessing_qc", False),
        qc_max_bad_frac=settings.get("qc_max_bad_frac", 0.02),
        per_frame_results=settings.get("per_frame_results", False),
        save_npzs=settings.get("save_npzs", False),
        perf_output=settings.get("perf_output"),
        save_videos=settings.get("save_videos", False),
        save_images=settings.get("save_images", False),
        save_crop_overlays=settings.get("save_crop_overlays", False),
        draw_skeleton=settings.get("draw_skeleton", True),
        no_mesh=settings.get("no_mesh", False),
    )


def _factory(settings: dict, kind: str):
    """Optional ``"module:function"`` replacing ``build_detector`` / ``load_predictor``
    in the proc-mode processes (``settings["factories"][kind]``; tests use fakes)."""
    import importlib

    spec = (settings.get("factories") or {}).get(kind)
    if not spec:
        return None
    module, function = spec.split(":")
    return getattr(importlib.import_module(module), function)


def _cuda_mem(device: str | torch.device | None = None) -> dict:
    if not torch.cuda.is_available():
        return {}
    dev = torch.device(device) if device is not None else None
    if dev is not None and dev.type != "cuda":
        return {}
    return {
        "allocated_mib": torch.cuda.memory_allocated(dev) / 2**20,
        "reserved_mib": torch.cuda.memory_reserved(dev) / 2**20,
        "max_reserved_mib": torch.cuda.max_memory_reserved(dev) / 2**20,
    }


def _mp_get(q, stop, poll_s=0.2):
    while True:
        if stop.is_set():
            raise _Stopped()
        try:
            return pickle.loads(q.get(timeout=poll_s))
        except queue.Empty:
            continue


def _mp_put(q, item, stop, poll_s=0.2):
    # Pickled here, not in the queue's feeder thread, so a pickling error
    # raises in the sender instead of silently dropping the message.
    data = pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL)
    while True:
        if stop.is_set():
            raise _Stopped()
        try:
            q.put(data, timeout=poll_s)
            return
        except queue.Full:
            continue


def _mp_acquire(sem, stop, poll_s=0.2):
    while not sem.acquire(timeout=poll_s):
        if stop.is_set():
            raise _Stopped()


def _proc_setup(settings: dict) -> None:
    import sys

    for path in settings.get("sys_path", []):
        if path not in sys.path:
            sys.path.insert(0, path)
    if settings.get("switch_interval"):
        sys.setswitchinterval(float(settings["switch_interval"]))


def _write_shared_crops(shm_dir: str, clip: PreparedClip, crops: list) -> None:
    """Publish a read-only mmap input to P2 only after all writes succeed."""
    if not crops:
        return
    path = Path(shm_dir) / f"{clip.request.index:05d}_{clip.stem}.u8.npy"
    shape = crops[0].shape
    header = {
        "descr": np.dtype(np.uint8).str,
        "fortran_order": False,
        "shape": (len(crops), *shape),
    }
    # Buffered writes report ENOSPC to PrepareStage. A writable mmap can
    # instead kill P1 with SIGBUS when tmpfs runs out of space mid-clip.
    output = path.open("xb")
    try:
        with output:
            np.lib.format.write_array_header_1_0(output, header)
            for crop in crops:
                if crop.shape != shape:
                    raise ValueError(f"Expected crop shape {shape}, got {crop.shape}")
                output.write(np.ascontiguousarray(crop, dtype=np.uint8))
    except BaseException:
        with contextlib.suppress(OSError):
            path.unlink()
        raise
    clip.crops_path = str(path)
    crops.clear()


def _p1_main(settings, requests, camera_mode, q12, taken, ctrl, stop):
    """proc mode, process P1: decode + detect + crop; crops to shared memory."""
    _proc_setup(settings)
    bbox_detector = None
    try:
        try:
            import warp as wp

            wp.init()
        except ImportError:
            # CPU-only crop paths do not require Warp.
            pass
        t = time.perf_counter()
        make = _factory(settings, "detector")
        bbox_detector = (
            make(settings)
            if make is not None
            else build_detector(
                settings["detector_cfg"], settings["device"], settings["batch_size"]
            )
        )
        warm = (
            warm_detector(bbox_detector) if settings.get("warm_detector", True) else []
        )
        config = stage_config_from_settings(settings, camera_mode)
        prepare = PrepareStage(
            bbox_detector,
            config,
            device=settings.get("device"),
            own_stream=True,
        )
        if settings.get("warp_mempool") and prepare.cuda:
            _enable_warp_mempool(prepare.device)
        ctrl.put(
            ("ready", "prepare", os.getpid(), (time.perf_counter() - t) * 1000.0, warm)
        )
        to_shm = partial(_write_shared_crops, settings["shm_dir"])
        claimed = 0
        for request in claim_requests(requests, settings.get("claim_dir")):
            claimed += 1
            clip = prepare.run(request, crops_out=to_shm)
            _mp_put(q12, clip.without_pixels(), stop)
            if settings.get("prepare_ahead", 1) <= 1:
                _mp_acquire(taken, stop)
        _mp_put(q12, (_END, claimed), stop)
        ctrl.put(("done", "prepare", claimed))
    except _Stopped:
        q12.cancel_join_thread()
    except BaseException as exc:  # noqa: BLE001
        q12.cancel_join_thread()
        ctrl.put(
            (
                "fatal",
                "prepare",
                f"{type(exc).__name__}: {exc}",
                traceback.format_exc()[-4000:],
            )
        )
        raise
    finally:
        if bbox_detector is not None and hasattr(bbox_detector, "close"):
            with contextlib.suppress(Exception):
                bbox_detector.close()


def _p2_main(settings, q12, q23, taken, slots, ctrl, stop):
    """proc mode, process P2: DINOv3 + heads; head batches to P3 through host memory."""
    _proc_setup(settings)
    try:
        make = _factory(settings, "predictor")
        predictor, load_ms = (make or load_predictor)(settings)
        if settings.get("trim_models", True):
            trim_for_stage(predictor, "head")
        camera_mode = getattr(predictor.model, "camera_mode", "weak_perspective")
        config = stage_config_from_settings(settings, camera_mode)
        head = HeadStage(predictor, config)
        backbone = {
            "setup": getattr(predictor, "backbone_setup", None),
            "warmup": warm_backbone(predictor)
            if settings.get("backbone_warmup", True)
            else None,
        }
        ctrl.put(
            (
                "ready",
                "head",
                os.getpid(),
                load_ms,
                camera_mode,
                _cuda_mem(head.device),
                backbone,
            )
        )
        while True:
            item = _mp_get(q12, stop)
            if isinstance(item, tuple) and item and item[0] == _END:
                _mp_put(q23, ("end_of_queue", item[1], None), stop)
                break
            clip = item
            if settings.get("prepare_ahead", 1) <= 1:
                taken.release()
            if clip.error is not None:
                _mp_put(q23, ("fail", clip, None), stop)
                continue
            _mp_acquire(slots, stop)
            clip.began = True
            clip.times["s2_start"] = time.time()
            _mp_put(q23, ("begin", clip, None), stop)
            crops = None
            try:
                if clip.crops_path:
                    crops = np.load(clip.crops_path, mmap_mode="r")
                head.run(
                    clip,
                    lambda hb, index=clip.request.index: _mp_put(
                        q23, ("batch", index, pack_head_batch(hb)), stop
                    ),
                    crops=crops if crops is not None else [],
                )
            except _Stopped:
                raise
            except Exception as exc:  # noqa: BLE001
                clip.fail("head", exc)
                clip.times["failed_at"] = time.time()
                _mp_put(q23, ("fail", clip.light(), None), stop)
                if is_fatal_cuda_error(exc):
                    raise
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                continue
            finally:
                del crops
                if clip.crops_path:
                    with contextlib.suppress(OSError):
                        os.unlink(clip.crops_path)
            clip.times["s2_end"] = time.time()
            _mp_put(q23, ("end", clip.light(), None), stop)
        ctrl.put(("done", "head", _cuda_mem(head.device), dynamo_counters()))
    except _Stopped:
        q23.cancel_join_thread()
    except BaseException as exc:  # noqa: BLE001
        q23.cancel_join_thread()
        ctrl.put(
            (
                "fatal",
                "head",
                f"{type(exc).__name__}: {exc}",
                traceback.format_exc()[-4000:],
            )
        )
        raise


def _p3_main(settings, q23, slots, ctrl, stop):
    """proc mode, process P3: SOMA decode, mirror, smoothing and export, on the main thread."""
    _proc_setup(settings)
    try:
        make = _factory(settings, "predictor")
        # P3 drops the backbone: do not prepare or compile it here.
        predictor, load_ms = (make or load_predictor)(
            without_backbone_options(settings)
        )
        if settings.get("trim_models", True):
            trim_for_stage(predictor, "soma")
        camera_mode = getattr(predictor.model, "camera_mode", "weak_perspective")
        config = stage_config_from_settings(settings, camera_mode)
        soma = SomaStage(predictor, config, model_load_ms=load_ms)
        if settings.get("warp_mempool") and soma.cuda:
            _enable_warp_mempool(soma.device)
        ctrl.put(
            (
                "ready",
                "soma",
                os.getpid(),
                load_ms,
                camera_mode,
                _cuda_mem(soma.device),
                {"mhr_presort": getattr(predictor, "mhr_presort", None)},
            )
        )
        clips: dict[int, PreparedClip] = {}
        while True:
            kind, clip, payload = _mp_get(q23, stop)
            if kind == "end_of_queue":
                soma.finish_queue()
                ctrl.put(("done", "soma", clip, _cuda_mem(soma.device)))
                break
            if kind == "begin":
                clips[clip.request.index] = clip
                try:
                    if not clip.intrinsics_per_image:
                        camera = resolve_clip_camera(
                            clip, config.use_perspective_cropping
                        )
                        clip.intrinsics_per_image = dict.fromkeys(
                            clip.image_ids, camera
                        )
                    soma.begin(clip)
                except Exception as exc:  # noqa: BLE001
                    clip.fail("soma", exc)
                continue
            if kind == "batch":
                current = clips.get(clip)
                if current is not None and current.error is None:
                    try:
                        soma.add(
                            unpack_head_batch(payload, current.records, soma.device)
                        )
                    except Exception as exc:  # noqa: BLE001
                        current.fail("soma", exc)
                        current.times["failed_at"] = time.time()
                        soma.discard()
                        if is_fatal_cuda_error(exc):
                            raise
                        if isinstance(exc, torch.cuda.OutOfMemoryError):
                            torch.cuda.empty_cache()
                continue
            # end / fail: the message carries P2's copy of the clip (times, error)
            began = clips.pop(clip.request.index, None)
            if began is not None:
                began.times.update(clip.times)
                if clip.error is not None and began.error is None:
                    began.error, began.error_class = clip.error, clip.error_class
                    began.error_stage, began.error_traceback = (
                        clip.error_stage,
                        clip.error_traceback,
                    )
                clip = began
            if kind == "end" and clip.error is None:
                try:
                    soma.finish(clip)
                except Exception as exc:  # noqa: BLE001
                    clip.fail("soma", exc)
                    clip.times["failed_at"] = time.time()
                    soma.discard()
                    if is_fatal_cuda_error(exc):
                        raise
                    if isinstance(exc, torch.cuda.OutOfMemoryError):
                        torch.cuda.empty_cache()
            else:
                clip.times.setdefault("failed_at", time.time())
                soma.discard()
            if clip.began:
                slots.release()
            record = clip_record(clip)
            record["cuda_p3"] = _cuda_mem(soma.device)
            ctrl.put(("record", record))
    except _Stopped:
        pass
    except BaseException as exc:  # noqa: BLE001
        ctrl.put(
            (
                "fatal",
                "soma",
                f"{type(exc).__name__}: {exc}",
                traceback.format_exc()[-4000:],
            )
        )
        raise


def run_process_pipeline(
    settings: dict,
    requests: list[ClipRequest],
    on_record: Callable[[dict], None],
    on_event: Callable[[tuple], None] | None = None,
    *,
    ready_timeout_s: float = 900.0,
) -> dict:
    """proc mode: run the three stages as three processes (P1 prepare, P2 head,
    P3 SOMA); returns process info."""
    import multiprocessing as mp
    import shutil

    soma_videos = int(settings.get("soma_videos", 2))
    if soma_videos < 1:
        raise ValueError(f"soma_videos must be >= 1, got {soma_videos}")
    ctx = mp.get_context("spawn")
    shm_dir = settings["shm_dir"]
    created_shm_dir = False
    if not os.path.exists(shm_dir):
        os.makedirs(shm_dir, mode=0o700, exist_ok=False)
        created_shm_dir = True
    else:
        os.chmod(shm_dir, 0o700)
    q12 = ctx.Queue(maxsize=1)
    q23 = ctx.Queue()
    ctrl = ctx.Queue()
    taken = ctx.Semaphore(0)
    slots = ctx.Semaphore(soma_videos)
    stop = ctx.Event()
    pending_procs = {
        "soma": ctx.Process(
            target=_p3_main, args=(settings, q23, slots, ctrl, stop), name="t3-p3"
        ),
        "head": ctx.Process(
            target=_p2_main,
            args=(settings, q12, q23, taken, slots, ctrl, stop),
            name="t3-p2",
        ),
    }
    procs: dict[str, Any] = {}
    info: dict = {"ready": {}, "done": {}, "fatal": None, "exitcodes": {}}
    recorded: set = set()
    claimed_total = None
    reporting_failed = False

    def abort(exc: BaseException) -> None:
        info.setdefault("abort", f"{type(exc).__name__}: {exc}")
        stop.set()

    def report(callback, value) -> None:
        nonlocal reporting_failed
        if callback is None or reporting_failed:
            return
        try:
            callback(value)
        except BaseException as exc:  # noqa: BLE001 - keep draining without callbacks
            reporting_failed = True
            abort(exc)

    def handle(message) -> None:
        nonlocal claimed_total
        kind = message[0]
        report(on_event, message)
        if kind == "record":
            report(on_record, message[1])
            if not reporting_failed:
                recorded.add(message[1]["i"])
        elif kind == "ready":
            stage = message[1]
            entry: dict[str, Any] = {
                "pid": message[2],
                "load_ms": message[3],
                "epoch": time.time(),
            }
            if len(message) > 5:
                entry["camera_mode"] = message[4]
                entry["cuda"] = message[5]
            else:
                entry["warmup"] = message[4]
            if len(message) > 6 and message[6] is not None:
                if stage == "head":
                    entry["backbone"] = message[6]
                elif isinstance(message[6], dict):
                    entry.update(message[6])
            info["ready"][stage] = entry
        elif kind == "done":
            info["done"][message[1]] = {
                "epoch": time.time(),
                "detail": list(message[2:]),
            }
            if message[1] == "prepare":
                claimed_total = message[2]
        elif kind == "fatal":
            info["fatal"] = {
                "stage": message[1],
                "error": message[2],
                "traceback": message[3],
            }

    def poll(timeout: float, *, draining: bool = False) -> bool:
        try:
            message = ctrl.get(timeout=timeout)
        except queue.Empty:
            return False
        handle(message)
        if reporting_failed and not draining:
            raise _Stopped()
        return True

    def drain_ctrl() -> None:
        while poll(0.05, draining=True):
            pass

    def dead() -> list:
        return [n for n, p in procs.items() if p.exitcode not in (None, 0)]

    def join_workers() -> None:
        # Drain between joins so a child's queue feeder cannot block on a full pipe.
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            alive = [p for p in procs.values() if p.pid is not None and p.is_alive()]
            if not alive:
                break
            drain_ctrl()
            for proc in alive:
                proc.join(timeout=0.05)
        drain_ctrl()

    def reap_workers() -> None:
        for name, proc in procs.items():
            try:
                if proc.pid is not None and proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=10)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=5)
                info["exitcodes"][name] = proc.exitcode
            except BaseException as exc:  # noqa: BLE001 - still reap the other workers
                abort(exc)

    prev_sigterm = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    t0 = time.time()
    try:
        if in_main_thread:
            prev_sigterm = signal.getsignal(signal.SIGTERM)

            def _on_sigterm(_signum, _frame):
                raise SystemExit(143)

            signal.signal(signal.SIGTERM, _on_sigterm)

        for stage_name, proc in pending_procs.items():
            proc.start()
            procs[stage_name] = proc
        while not {"head", "soma"} <= set(info["ready"]):
            poll(0.5)
            if dead() or info["fatal"] or time.time() - t0 > ready_timeout_s:
                drain_ctrl()
                raise RuntimeError(
                    f"proc mode start failed: dead={dead()} fatal={info['fatal']}"
                )
            for stage_name in ("head", "soma"):
                if procs[stage_name].exitcode == 0 and stage_name not in info["ready"]:
                    drain_ctrl()
                    if stage_name not in info["ready"]:
                        raise RuntimeError(
                            f"proc mode start failed: {stage_name} exited 0 without ready"
                        )
        camera_mode = info["ready"]["head"]["camera_mode"]
        p1_proc = ctx.Process(
            target=_p1_main,
            args=(settings, requests, camera_mode, q12, taken, ctrl, stop),
            name="t3-p1",
        )
        p1_proc.start()
        procs["prepare"] = p1_proc
        while True:
            poll(0.5)
            if info["fatal"] or dead():
                drain_ctrl()
                raise RuntimeError(
                    f"proc mode stage failed: dead={dead()} fatal={info['fatal']}"
                )
            if "soma" in info["done"]:
                break
            if procs["soma"].exitcode is not None:
                drain_ctrl()
                if "soma" in info["done"]:
                    break
                raise RuntimeError(
                    f"proc mode stage failed: soma exited {procs['soma'].exitcode} without done"
                )
    except BaseException as exc:  # noqa: BLE001
        abort(exc)
    finally:
        try:
            join_workers()
        except BaseException as exc:  # noqa: BLE001
            abort(exc)
        finally:
            reap_workers()
            if created_shm_dir:
                shutil.rmtree(shm_dir, ignore_errors=True)
            if in_main_thread and prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
    info["claimed"] = claimed_total
    info["recorded"] = sorted(recorded)
    if "abort" in info and not reporting_failed:
        # Clips this worker claimed (all, without a claim dir) and did not
        # finish are lost with the failed process.
        claim_dir = settings.get("claim_dir")
        p1_pid = info["ready"].get("prepare", {}).get("pid")
        for request in requests:
            if request.index in recorded:
                continue
            if claim_dir:
                if p1_pid is None:
                    continue
                claim = os.path.join(claim_dir, f"{request.index:05d}.claim")
                try:
                    with open(claim) as fh:
                        owner = int(fh.read().split()[0])
                except (OSError, ValueError, IndexError):
                    continue
                if owner != p1_pid:
                    continue
            report(
                on_record,
                {
                    "i": request.index,
                    "name": request.name,
                    "video": request.video,
                    "out_root": request.out_root,
                    "status": "aborted",
                    "error": info["abort"],
                    "t_start_epoch": None,
                    "t_end_epoch": time.time(),
                },
            )
            if reporting_failed:
                break
    return info
