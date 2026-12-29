# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Stream hand crops in forward batches while earlier batches run on the GPU.

A worker pool builds crops up to ``prefetch_batches * batch_size`` jobs ahead;
a stager thread drops failed crops, packs each batch into one of two pinned
host slots, and uploads it on a reused copy stream to the matching device slot.
CPU devices and non-uniform batches fall back to ``torch.stack(...).to(device)``.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np
import torch

from inference.camera.camera_models import CameraModel
from inference.camera.perspective_crop_cuda import crop_chunk_gpu
from inference.preprocessing.crop import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

_DONE = object()
# Crop dtypes copied through numpy into the pinned slot; others use torch.stack.
_NUMPY_DTYPES = (torch.float32, torch.float64, torch.float16, torch.uint8)

#: Upper bound on unique source frames cropped per GPU chunk in single-video
#: perspective mode (~268 MiB for 32 x 1920x1456x3 uint8 frames + ~12 MiB for
#: up to 64 x 256x256x3 uint8 hand crops, released after each chunk).
GPU_PERSPECTIVE_CROP_CHUNK_FRAMES = 32

#: Transient GPU source-frame byte budget per chunk (256 MiB -> 32 frames at
#: 1920x1456, 10 frames at 4K, 2 frames at 8K) to bound VRAM on high-res video.
GPU_PERSPECTIVE_CROP_MAX_SOURCE_BYTES = 256 * 1024 * 1024


class _Slot:
    __slots__ = ("consumed", "device", "host", "ready", "uploaded", "used")

    def __init__(self) -> None:
        self.host: torch.Tensor | None = None
        self.device: torch.Tensor | None = None
        self.ready = torch.cuda.Event()
        self.consumed = torch.cuda.Event()
        self.uploaded = False
        self.used = False


class StagedCropBatch:
    """One forward batch: prepared records (without crops) and their images."""

    def __init__(
        self,
        hand_data: list[dict],
        images: torch.Tensor,
        slot_index: int,
        owner: StreamedCropBatches,
        on_device: bool,
    ) -> None:
        self.hand_data = hand_data
        self._images: torch.Tensor | None = images
        self._slot_index = slot_index
        self._owner = owner
        self._on_device = on_device
        self._released = False
        self._read_streams: list[torch.cuda.Stream] = []

    def images(self, device: str | torch.device) -> torch.Tensor:
        """Return the batch images on ``device``, ordered on its current stream."""
        if self._released or self._images is None:
            raise RuntimeError("StagedCropBatch has already been released")
        if not self._on_device:
            return self._images.to(device)
        slot = self._owner._slots[self._slot_index]
        stream = torch.cuda.current_stream(self._images.device)
        stream.wait_event(slot.ready)
        # The device slot was allocated on the copy stream; keep the allocator
        # from reusing it while this stream may still read it.
        slot.device.record_stream(stream)
        self._read_streams.append(stream)
        target = torch.device(device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        return (
            self._images if self._images.device == target else self._images.to(target)
        )

    def release(self) -> None:
        """Mark the images consumed; their slot may then be refilled."""
        if self._released:
            return
        self._released = True
        self._images = None
        read_streams = self._read_streams
        self._read_streams = []
        self._owner._release(self._slot_index, self._on_device, read_streams)


class StreamedCropBatches:
    """Iterate forward batches of valid crops while later crops are prepared.

    Use as a context manager around the forward loop. Each yielded
    ``StagedCropBatch`` must be ``release()``-d after its forward pass, before the
    next one is requested; exiting the context stops the threads and waits for
    pending copies, also on early exit or error. Errors raised by
    ``build_input`` are re-raised in the consuming thread.

    Args:
        jobs: Crop jobs in model order.
        build_input: ``job -> (image_id, hand, prepared or None)``; ``None``
            drops the job (a failed crop).
        batch_size: Valid crops per forward batch (the last one may be short).
        device: Forward device. CUDA devices use pinned slots and a copy stream.
        workers: Crop threads.
        prefetch_batches: Crop jobs in flight, in units of ``batch_size``.
        copy_stream: Stream for the uploads. Reuse one per device across clips
            so the allocator does not keep a separate block pool per clip.
        on_prepared: Called in job order with ``(image_id, hand, prepared)`` for
            every valid crop, before it is batched.
    """

    def __init__(
        self,
        jobs: Iterable[Any],
        build_input: Callable[[Any], tuple],
        *,
        batch_size: int,
        device,
        workers: int,
        prefetch_batches: int = 2,
        copy_stream: torch.cuda.Stream | None = None,
        on_prepared: Callable[[Any, str, dict], None] | None = None,
    ):
        for name, value in (
            ("batch_size", batch_size),
            ("workers", workers),
            ("prefetch_batches", prefetch_batches),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self._jobs = list(jobs)
        self._build_input = build_input
        self._batch_size = batch_size
        self._device = torch.device(device)
        self._cuda = self._device.type == "cuda"
        if self._cuda and self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        self._workers = workers
        self._window = prefetch_batches * batch_size
        self._copy_stream = copy_stream
        self._on_prepared = on_prepared
        self._slots = [_Slot() for _ in range(2)] if self._cuda else [None, None]
        self._free: queue.Queue = queue.Queue()
        self._ready: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._pool: ThreadPoolExecutor | None = None
        self._thread: threading.Thread | None = None
        self._iterated = False
        # Main-thread seconds spent waiting for the next batch (crop not hidden).
        self.wait_s = 0.0
        self.num_valid = 0
        self.num_failed = 0

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> "StreamedCropBatches":
        if self._thread is not None:
            raise RuntimeError("StreamedCropBatches can only be entered once")
        if self._cuda and self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=self._device)
        for index in range(2):
            self._free.put(index)
        self._pool = ThreadPoolExecutor(max_workers=self._workers)
        self._thread = threading.Thread(
            target=self._stage_loop, name="egohand-crop-stager", daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        """Stop cropping, then wait for pending uploads and forward reads."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if self._cuda:
            if self._copy_stream is not None:
                self._copy_stream.synchronize()
            for slot in self._slots:
                if slot.used:
                    slot.consumed.synchronize()
                slot.host = slot.device = None
        while not self._ready.empty():
            self._ready.get_nowait()

    # ------------------------------------------------------------------ consumer
    def __iter__(self) -> Iterator[StagedCropBatch]:
        if self._thread is None:
            raise RuntimeError("use StreamedCropBatches as a context manager")
        if self._iterated:
            raise RuntimeError("StreamedCropBatches can only be iterated once")
        self._iterated = True
        while True:
            start = time.perf_counter()
            item = self._ready.get()
            self.wait_s += time.perf_counter() - start
            if item is _DONE:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def _release(
        self,
        slot_index: int,
        on_device: bool,
        read_streams: Sequence[torch.cuda.Stream] = (),
    ) -> None:
        if on_device:
            slot = self._slots[slot_index]
            if read_streams:
                # Fence slot reuse on the actual stream(s) that read images(),
                # even if release() is invoked after exiting that stream context.
                unique = list(dict.fromkeys(read_streams))
                if len(unique) == 1:
                    slot.consumed.record(unique[0])
                else:
                    fence_stream = unique[-1]
                    for s in unique[:-1]:
                        ev = torch.cuda.Event()
                        ev.record(s)
                        fence_stream.wait_event(ev)
                    slot.consumed.record(fence_stream)
            else:
                slot.consumed.record(torch.cuda.current_stream(self._device))
            slot.used = True
        self._free.put(slot_index)

    # ------------------------------------------------------------------ producer
    def _stage_loop(self) -> None:
        try:
            pending: deque = deque()
            next_job = 0

            def top_up() -> None:
                nonlocal next_job
                while next_job < len(self._jobs) and len(pending) < self._window:
                    pending.append(
                        self._pool.submit(self._build_input, self._jobs[next_job])
                    )
                    next_job += 1

            top_up()
            batch: list[dict] = []
            while pending:
                if self._stop.is_set():
                    return
                image_id, hand, prepared = pending.popleft().result()
                top_up()
                if prepared is None:
                    self.num_failed += 1
                    continue
                self.num_valid += 1
                if self._on_prepared is not None:
                    self._on_prepared(image_id, hand, prepared)
                batch.append(prepared)
                if len(batch) == self._batch_size:
                    if not self._stage(batch):
                        return
                    batch = []
            if batch and not self._stage(batch):
                return
            self._ready.put(_DONE)
        except BaseException as exc:  # noqa: BLE001 - re-raised by the consumer
            self._ready.put(exc)

    def _stage(self, batch: list[dict]) -> bool:
        while True:
            if self._stop.is_set():
                return False
            try:
                slot_index = self._free.get(timeout=0.05)
                break
            except queue.Empty:
                continue
        images = [prepared.pop("crop_tensor") for prepared in batch]
        first = images[0]
        uniform = first.dtype in _NUMPY_DTYPES and all(
            image.device.type == "cpu"
            and image.shape == first.shape
            and image.dtype == first.dtype
            for image in images
        )
        if not (self._cuda and uniform):
            # Fallback assembly for CPU or non-uniform crops.
            self._ready.put(
                StagedCropBatch(batch, torch.stack(images), slot_index, self, False)
            )
            return True
        slot = self._slots[slot_index]
        count = len(images)
        if (
            slot.host is None
            or slot.host.shape[1:] != first.shape
            or slot.host.dtype != first.dtype
        ):
            if slot.uploaded:
                slot.ready.synchronize()
            with torch.cuda.device(self._device):
                slot.host = torch.empty(
                    (self._batch_size, *first.shape),
                    dtype=first.dtype,
                    pin_memory=True,
                )
                with torch.cuda.stream(self._copy_stream):
                    if slot.used:
                        self._copy_stream.wait_event(slot.consumed)
                    slot.device = torch.empty(
                        (self._batch_size, *first.shape),
                        dtype=first.dtype,
                        device=self._device,
                    )
        elif slot.uploaded:
            # The previous upload must have finished reading this pinned buffer.
            slot.ready.synchronize()
        host = slot.host[:count]
        host_array = host.numpy()
        for index, image in enumerate(images):
            # Single-threaded copy: no OpenMP team in this thread.
            np.copyto(host_array[index], image.detach().numpy())
        del images, first
        with torch.cuda.device(self._device), torch.cuda.stream(self._copy_stream):
            if slot.used:
                # The forward that read this device slot must have finished.
                self._copy_stream.wait_event(slot.consumed)
            device_images = slot.device[:count]
            device_images.copy_(host, non_blocking=True)
            slot.ready.record(self._copy_stream)
        slot.uploaded = True
        self._ready.put(StagedCropBatch(batch, device_images, slot_index, self, True))
        return True


class GpuStagedCropBatch:
    """One forward batch of uint8 RGB perspective crops already on ``device``.

    Mirrors ``StagedCropBatch``'s interface (``.hand_data``, ``.images(device)``,
    ``.release()``) so ``EgoHandPredictor._run_imagebased_predictions`` shares
    the same forward loop across CPU and GPU crop streams.
    """

    def __init__(
        self,
        hand_data: list[dict[str, Any]],
        crops_u8: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> None:
        self.hand_data = hand_data
        self._crops_u8: torch.Tensor | None = crops_u8
        self._mean = mean
        self._std = std

    def images(self, device: str | torch.device) -> torch.Tensor:
        if self._crops_u8 is None:
            raise RuntimeError("Batch images already released")
        torch_device = torch.device(device)
        crops = self._crops_u8
        if crops.device != torch_device:
            crops = crops.to(device=torch_device)
        crops_f = crops.permute(0, 3, 1, 2).contiguous().to(torch.float32)
        mean = (
            self._mean
            if self._mean.device == torch_device
            else self._mean.to(device=torch_device)
        )
        std = (
            self._std
            if self._std.device == torch_device
            else self._std.to(device=torch_device)
        )
        return ((crops_f / 255.0) - mean) / std

    def release(self) -> None:
        self._crops_u8 = None


class GpuPerspectiveCropBatches:
    """Chunked GPU perspective cropper yielding ``GpuStagedCropBatch`` slices."""

    def __init__(
        self,
        images_bgr: Any,
        gpu_crop_jobs: list[tuple[int, str, str, np.ndarray]],
        camera: CameraModel,
        *,
        batch_size: int,
        device: str | torch.device,
        camera_mode: str,
        on_prepared: Callable[[str, str, dict[str, Any]], None] | None = None,
        chunk_frames: int = GPU_PERSPECTIVE_CROP_CHUNK_FRAMES,
        max_source_bytes: int | None = GPU_PERSPECTIVE_CROP_MAX_SOURCE_BYTES,
    ) -> None:
        self._images_bgr = images_bgr
        self._gpu_crop_jobs = gpu_crop_jobs
        self._camera = camera
        self._batch_size = int(batch_size)
        self._device = torch.device(device)
        self._camera_mode = camera_mode
        self._on_prepared = on_prepared
        self._chunk_frames = max(1, int(chunk_frames))
        self._max_source_bytes = (
            None if max_source_bytes is None else max(1, int(max_source_bytes))
        )
        self._mean = torch.tensor(
            IMAGENET_MEAN, device=self._device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            IMAGENET_STD, device=self._device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self.crop_s = 0.0

    def _effective_chunk_frames(self) -> int:
        limit = self._chunk_frames
        if self._max_source_bytes is None or not self._gpu_crop_jobs:
            return limit
        first_frame = self._images_bgr[self._gpu_crop_jobs[0][0]]
        frame_bytes = int(getattr(first_frame, "nbytes", 0))
        if frame_bytes > 0:
            budget_frames = max(1, self._max_source_bytes // frame_bytes)
            limit = min(limit, budget_frames)
        return limit

    def _iter_job_chunks(self) -> Iterator[list[tuple[int, str, str, np.ndarray]]]:
        max_frames = self._effective_chunk_frames()
        chunk: list[tuple[int, str, str, np.ndarray]] = []
        chunk_frames: set[int] = set()
        for job in self._gpu_crop_jobs:
            frame_idx = job[0]
            if frame_idx not in chunk_frames and len(chunk_frames) >= max_frames:
                yield chunk
                chunk = []
                chunk_frames = set()
            chunk.append(job)
            chunk_frames.add(frame_idx)
        if chunk:
            yield chunk

    def __iter__(self) -> Iterator[GpuStagedCropBatch]:
        pending_records: list[dict[str, Any]] = []
        pending_crops: list[torch.Tensor] = []
        pending_count = 0

        for chunk_jobs in self._iter_job_chunks():
            t0 = time.perf_counter()
            chunk_records, chunk_crops_u8, _ = crop_chunk_gpu(
                self._images_bgr,
                chunk_jobs,
                self._camera,
                IMG_SIZE,
                camera_mode=self._camera_mode,
                device=self._device,
                return_gpu_crops=True,
            )
            self.crop_s += time.perf_counter() - t0
            if not chunk_records:
                continue
            if self._on_prepared is not None:
                for rec in chunk_records:
                    self._on_prepared(rec["image_id"], rec["real_hand_side"], rec)
            pending_records.extend(chunk_records)
            pending_crops.append(chunk_crops_u8)
            pending_count += len(chunk_records)

            if pending_count >= self._batch_size:
                combined = (
                    pending_crops[0]
                    if len(pending_crops) == 1
                    else torch.cat(pending_crops, dim=0)
                )
                offset = 0
                while pending_count - offset >= self._batch_size:
                    end = offset + self._batch_size
                    batch_records = pending_records[offset:end]
                    batch_crops = combined[offset:end]
                    yield GpuStagedCropBatch(
                        batch_records, batch_crops, self._mean, self._std
                    )
                    offset = end
                if offset < pending_count:
                    pending_records = pending_records[offset:]
                    # Clone tiny remainder (< batch_size) so the full chunk can be freed.
                    pending_crops = [combined[offset:].clone()]
                    pending_count = len(pending_records)
                else:
                    pending_records = []
                    pending_crops = []
                    pending_count = 0

        if pending_records:
            combined = (
                pending_crops[0]
                if len(pending_crops) == 1
                else torch.cat(pending_crops, dim=0)
            )
            yield GpuStagedCropBatch(pending_records, combined, self._mean, self._std)
