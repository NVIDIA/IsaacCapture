# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""RT-DETRv2 R18 egocentric hand detector, ONNX runtime only.

Vendored from the standalone ``hand_detector`` package
(``hand_detector/hand_detector.py``). Only the library
surface is kept: the CLI, the video reader, and the PIL drawing helpers are
dropped because EgoHand feeds already-decoded frames and renders overlays itself.

When ``cuda_preprocess=True`` and both ``CUDAExecutionProvider`` and PyTorch
CUDA are available, the BGR-frame path uses a Pillow-exact GPU preprocessor and ONNX Runtime I/O
Binding to avoid copying the resized image tensor back through host memory.
PyTorch remains optional (for example in the standalone ``Dockerfile.detector``
image): if PyTorch or PyTorch CUDA is absent, ``cuda_input_enabled`` stays
``False`` and execution cleanly uses the Pillow/NumPy CPU preprocessing path.
``onnxruntime-gpu`` is pinned in requirements.txt, and this module is still
imported lazily (see ``detector.py``) so a checkout without it can still import
the rest of the package and run with ground-truth or saved boxes.

Class ids come from the training config (``num_classes: 3``, index 0 unused):
1 = ``left_hand``, 2 = ``right_hand``, anatomical to the *wearer* rather than
left/right position in the frame.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

log = logging.getLogger("isaaccapture.egopost.rtdetr.onnx_model")

__all__ = ["Detection", "HandDetector", "LABELS", "PreparedBatch", "refine_box"]

LABELS = {1: "left_hand", 2: "right_hand"}
# Maps the ONNX class id onto the hand-side strings EgoHand uses everywhere else.
LABEL_ID_TO_HAND = {1: "left", 2: "right"}
INPUT_SIZE = 640  # the ONNX graph was traced at 640x640


#: Globs under ``site-packages/nvidia/`` holding the shared objects ORT needs,
#: in load order -- cuBLAS first, because cuDNN resolves against its symbols.
#:
#: The CUDA 12 and CUDA 13 wheels do not agree on layout, and getting this wrong
#: costs an 8x silent slowdown rather than an error:
#:
#:   nvidia-cublas-cu12  -> nvidia/cublas/lib/libcublas.so.12
#:   nvidia-cudnn-cu12   -> nvidia/cudnn/lib/libcudnn.so.9
#:   nvidia-cublas       -> nvidia/cu13/lib/libcublas.so.13   <-- NOT nvidia/cublas
#:   nvidia-cudnn-cu13   -> nvidia/cudnn/lib/libcudnn.so.9
#:
#: (``nvidia-cublas-cu13`` on PyPI is an unrelated 0.0.1 stub; the real CUDA 13
#: cuBLAS wheel is the unsuffixed ``nvidia-cublas``.)
_CUDA_LIB_GLOBS = (
    "cublas/lib/lib*.so*",  # CUDA 12
    "cu13/lib/lib*.so*",  # CUDA 13 (cuBLAS and friends share one directory)
    "cudnn/lib/lib*.so*",  # both
)


def _preload_cuda_libs() -> None:
    """dlopen the pip-installed NVIDIA libs so ORT's CUDA provider can find them.

    onnxruntime-gpu links against libcudnn/libcublas by soname and relies on the
    dynamic loader. When CUDA came from pip wheels (nvidia-cudnn-cu12 etc., which
    is what ``pip install torch`` pulls in) those live under site-packages/nvidia/
    and are not on the default search path, so the CUDA provider silently falls
    back to CPU. Loading them here with RTLD_GLOBAL puts them in the process's
    symbol table before ORT looks. No-op if the wheels aren't installed, which is
    the normal case in an image whose base already ships CUDA system-wide.
    """
    import ctypes
    import glob
    import site

    roots = [Path(p) / "nvidia" for p in site.getsitepackages()]
    roots += [Path(site.getusersitepackages()) / "nvidia"]
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in _CUDA_LIB_GLOBS:
            for so in sorted(glob.glob(str(root / pattern))):
                try:
                    ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                except OSError as e:
                    # Best effort: ORT falls back to the system loader path.
                    log.debug("Could not preload %s: %s", so, e)
        break


@dataclass
class Detection:
    label: str
    label_id: int
    score: float
    xyxy: tuple[float, float, float, float]

    @property
    def xywh(self) -> tuple[float, float, float, float]:
        """COCO order: (x, y, width, height)."""
        x1, y1, x2, y2 = self.xyxy
        return (x1, y1, x2 - x1, y2 - y1)

    @property
    def cxcys(self) -> tuple[float, float, float]:
        """(centre_x, centre_y, size) -- the square-crop convention EgoHand consumes.

        ``size`` is the longer side, so this is only a faithful description of
        the box when the box is already square (``square=True``).
        """
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1))

    def as_dict(self) -> dict:
        d = asdict(self)
        d["xyxy"] = [round(v, 2) for v in self.xyxy]
        d["score"] = round(self.score, 4)
        return d


@dataclass
class PreparedBatch:
    """Raw CUDA inputs plus the CPU staging storage used to create them.

    CUDA batches retain pinned CPU tensors until their asynchronous H2D
    copies complete. ``h2d_ready_event`` establishes the dependency between
    the copy and preprocessing streams.
    """

    raw_images: Any
    orig_target_sizes: Any
    orig_target_sizes_cpu: np.ndarray
    h2d_ready_event: Any
    host_staging: tuple[Any, ...]
    slot: Any = None

    def wait(self) -> None:
        """Synchronize only this batch's H2D completion event."""
        self.h2d_ready_event.synchronize()


@dataclass
class _CudaInputSlot:
    """Reusable page-locked host and CUDA storage for one in-flight batch."""

    host_images: Any
    cuda_images: Any
    host_sizes: Any
    cuda_sizes: Any
    h2d_ready_event: Any
    consume_done_event: Any
    preprocess_ready_event: Any
    has_h2d_event: bool = False
    has_consume_event: bool = False


def refine_box(
    xyxy,
    img_w: float,
    img_h: float,
    pad: float = 0.0,
    square: bool = False,
    min_size: float = 0.0,
    clip: bool = True,
):
    """Expand / squarify / clamp one box. Returns a new (x1, y1, x2, y2).

    Order is deliberate: pad -> square -> min_size -> clip. Squaring after
    padding keeps the pad symmetric; clipping last guarantees the final box is
    inside the image whatever the earlier steps did.

    Note the ``pad`` convention: each side grows by ``pad`` of the box, so the
    side length is multiplied by ``1 + 2 * pad``. The EgoHand convention
    elsewhere instead multiplies the side by ``1 + padding``; ``detector.py``
    converts between them.
    """
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2

    if pad:
        w, h = w * (1 + 2 * pad), h * (1 + 2 * pad)
    if square:
        w = h = max(w, h)
    if min_size:
        w, h = max(w, min_size), max(h, min_size)

    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    if clip:
        # Shift the box back inside before resorting to shrinking it -- a shift
        # preserves the size (and squareness) that padding just established,
        # which matters when the crop feeds a pose model expecting a fixed
        # aspect. Only a box larger than the image itself gets shrunk.
        if x1 < 0:
            x2 -= x1
            x1 = 0.0
        if y1 < 0:
            y2 -= y1
            y1 = 0.0
        if x2 > img_w:
            x1 -= x2 - img_w
            x2 = float(img_w)
        if y2 > img_h:
            y1 -= y2 - img_h
            y2 = float(img_h)
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(img_w), x2), min(float(img_h), y2)

    return (x1, y1, x2, y2)


class HandDetector:
    """RT-DETRv2 hand detector.

    Args:
        weights: path to the .onnx file.
        score_thr: minimum confidence to return.
        providers: onnxruntime execution providers. ``None`` selects CUDA if
            available, else CPU.
        top1_per_class: keep only the highest-scoring box per hand.
        pad: expand each side by this fraction of the box (side x (1 + 2 * pad)).
        square: expand the shorter side so the box is square.
        min_size: enforce a minimum box side in pixels.
        clip: keep boxes inside the image.
        cuda_batch_size: Configured detector batch D. CUDA execution uses a
            static compiled resize graph for full B=D batches (unless
            ``EGOHAND_RUNTIME_PROFILE=release``) and the same Pillow-exact
            eager implementation for an arbitrary B<D tail.
        cuda_preprocess: Opt in to GPU resize and I/O Binding. False preserves
            CPU Pillow preprocessing, including when ORT itself uses CUDA.
    """

    def __init__(
        self,
        weights: str | Path,
        score_thr: float = 0.5,
        providers: list | None = None,
        top1_per_class: bool = False,
        pad: float = 0.0,
        square: bool = False,
        min_size: float = 0.0,
        clip: bool = True,
        cuda_batch_size: int = 1,
        cuda_preprocess: bool = False,
    ):
        if not isinstance(cuda_preprocess, bool):
            raise ValueError("cuda_preprocess must be a boolean")
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "The rtdetr hand detector needs onnxruntime-gpu, which requirements.txt "
                "pins alongside nvidia-cudnn-cu13. Install them with "
                "`pip install -r requirements.txt`, or pick a build matching your CUDA "
                "major (<=1.26 is CUDA 12, >=1.27 is CUDA 13), or use "
                "--bbox_detector_config .../saved_bboxes.yaml with your own boxes."
            ) from exc

        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(
                f"RT-DETR hand detector weights not found: {weights}"
            )

        if providers is None:
            if "CUDAExecutionProvider" in ort.get_available_providers():
                _preload_cuda_libs()
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
        elif any(
            (p[0] if isinstance(p, tuple) else p) == "CUDAExecutionProvider"
            for p in providers
        ):
            _preload_cuda_libs()

        self.cuda_device_id = 0
        for provider in providers:
            if isinstance(provider, tuple) and provider[0] == "CUDAExecutionProvider":
                self.cuda_device_id = int(provider[1].get("device_id", 0))
                break

        self.copy_stream = None
        self.inference_stream = None
        self._cuda_slots = None
        self._cuda_slot_shape = None
        cuda_requested = any(
            (provider[0] if isinstance(provider, tuple) else provider)
            == "CUDAExecutionProvider"
            for provider in providers
        )
        log.info("[RTDetr] requested ONNX Runtime providers: %s", providers)
        try:
            self.session = ort.InferenceSession(str(weights), providers=providers)
        except Exception as exc:
            if cuda_requested:
                raise RuntimeError(
                    "RT-DETR ONNX Runtime CUDA initialization failed"
                ) from exc
            raise
        self.score_thr = score_thr
        self.providers = self.session.get_providers()
        self.cuda_io_enabled = "CUDAExecutionProvider" in self.providers
        if self.cuda_io_enabled and cuda_preprocess:
            try:
                import torch
            except ImportError:
                log.info(
                    "[RTDetr] PyTorch not installed; CUDA input pipeline disabled, "
                    "using Pillow CPU preprocessing"
                )
            else:
                if not torch.cuda.is_available():
                    log.warning(
                        "[RTDetr] PyTorch CUDA unavailable; CUDA input pipeline "
                        "disabled, using Pillow CPU preprocessing"
                    )
                else:
                    try:
                        with torch.cuda.device(self.cuda_device_id):
                            self.copy_stream = torch.cuda.Stream(
                                device=self.cuda_device_id
                            )
                            self.inference_stream = torch.cuda.Stream(
                                device=self.cuda_device_id
                            )
                    except Exception as exc:
                        raise RuntimeError(
                            "RT-DETR CUDA copy stream initialization failed"
                        ) from exc
        self.cuda_input_enabled = bool(
            self.cuda_io_enabled
            and self.copy_stream is not None
            and self.inference_stream is not None
        )
        self._cuda_preprocessor = None
        if self.cuda_input_enabled:
            from .pillow_exact_cuda import (
                INPUT_SIZE as EXACT_INPUT_SIZE,
            )
            from .pillow_exact_cuda import (
                PillowExactCudaPreprocessor,
            )

            if EXACT_INPUT_SIZE != INPUT_SIZE:
                raise RuntimeError(
                    "RT-DETR ONNX input size and Pillow-exact output size differ: "
                    f"{INPUT_SIZE} != {EXACT_INPUT_SIZE}"
                )
            self._cuda_preprocessor = PillowExactCudaPreprocessor(
                full_batch_size=cuda_batch_size,
            )
        log.info("[RTDetr] active ONNX Runtime providers: %s", self.providers)
        if self.cuda_input_enabled:
            preprocessing_path = (
                f"CUDA input pipeline on device {self.cuda_device_id} + "
                "Pillow-exact GPU resize + ORT I/O Binding"
            )
        elif self.cuda_io_enabled:
            preprocessing_path = "legacy Pillow/CPU resize + CUDA session.run"
        else:
            preprocessing_path = "legacy Pillow/CPU resize + CPU session.run"
        log.info("[RTDetr] preprocessing/I/O path: %s", preprocessing_path)
        log.info(
            "[RTDetr] CUDA N/N+1 raw-image H2D overlap: %s",
            "enabled" if self.cuda_input_enabled else "disabled",
        )
        self.top1_per_class = top1_per_class
        self.pad = pad
        self.square = square
        self.min_size = min_size
        self.clip = clip

    # ---------------------------------------------------------------- preproc

    def synchronize_cuda_inputs(self) -> None:
        """Drain private input streams before failed or abandoned slots are reused."""
        first_error = None
        for stream in (self.copy_stream, self.inference_stream):
            if stream is not None:
                try:
                    stream.synchronize()
                except BaseException as error:
                    if first_error is None:
                        first_error = error
        if first_error is not None:
            raise first_error

    def initialize_cuda_slots(
        self, max_batch_size: int, image_shape: tuple[int, ...]
    ) -> None:
        """Allocate the two fixed host/device buffers used by CUDA input.

        Allocation happens before B0 starts, keeping both pinned-host allocation
        and CUDA allocation out of the steady-state A(N+1) submission path.
        """
        if not self.cuda_input_enabled:
            return
        if len(image_shape) != 3:
            raise ValueError(f"expected HWC images, got shape {image_shape}")

        import torch

        shape_key = (int(max_batch_size), *map(int, image_shape))
        if (
            self._cuda_preprocessor is None
            or max_batch_size != self._cuda_preprocessor.full_batch_size
        ):
            raise RuntimeError(
                "CUDA input slot batch must match the configured exact "
                f"preprocessor batch, got slot={max_batch_size} and "
                f"preprocessor={getattr(self._cuda_preprocessor, 'full_batch_size', None)}"
            )
        if self._cuda_slot_shape == shape_key:
            return
        if self._cuda_slot_shape is not None:
            self.copy_stream.synchronize()
            self.inference_stream.synchronize()

        device = torch.device("cuda", self.cuda_device_id)
        slots = []
        with torch.cuda.device(self.cuda_device_id):
            for _ in range(2):
                slots.append(
                    _CudaInputSlot(
                        host_images=torch.empty(
                            shape_key, dtype=torch.uint8, pin_memory=True
                        ),
                        cuda_images=torch.empty(
                            shape_key, dtype=torch.uint8, device=device
                        ),
                        host_sizes=torch.empty(
                            (max_batch_size, 2), dtype=torch.int64, pin_memory=True
                        ),
                        cuda_sizes=torch.empty(
                            (max_batch_size, 2), dtype=torch.int64, device=device
                        ),
                        h2d_ready_event=torch.cuda.Event(),
                        consume_done_event=torch.cuda.Event(),
                        preprocess_ready_event=torch.cuda.Event(),
                    )
                )
        self._cuda_slots = slots
        self._cuda_slot_shape = shape_key
        log.info(
            "[RTDetr] allocated 2 CUDA input slots: max_batch=%d image_shape=%s "
            "(page-locked host staging + fixed device buffers)",
            max_batch_size,
            image_shape,
        )

    @staticmethod
    def _preprocess(img: Image.Image) -> np.ndarray:
        """Resize to 640x640 and scale to [0,1] CHW float32.

        Deliberately a plain resize, NOT letterboxing: the model was trained on
        squashed 640x640 crops (RT-DETR's default Resize transform), so
        preserving aspect ratio here would introduce a train/test mismatch.
        The postprocessor rescales boxes back to original size for us.
        """
        arr = (
            np.asarray(
                img.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
        return arr.transpose(2, 0, 1)[None]  # 1,3,H,W

    @classmethod
    def _preprocess_pil_batch(
        cls, images: list[Image.Image]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert RGB PIL images into the two CPU arrays consumed by ONNX."""
        batch = np.concatenate([cls._preprocess(image) for image in images], axis=0)
        sizes = np.array(
            [[image.size[0], image.size[1]] for image in images], dtype=np.int64
        )
        return batch, sizes

    @classmethod
    def _preprocess_bgr_batch_cpu(
        cls, images_bgr: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build CPU ONNX inputs from decoded OpenCV BGR frames.

        This owns the complete image preprocessing boundary: contiguous BGR,
        BGR-to-RGB conversion, PIL wrapping, bilinear resize to 640x640,
        float32 scaling to [0, 1], HWC-to-CHW conversion, and batch stacking.

        Returns:
            images: C-contiguous float32 array shaped ``(B, 3, 640, 640)``.
            orig_target_sizes: int64 array shaped ``(B, 2)`` in ``(width, height)`` order.
        """
        import cv2

        pil_images = [
            Image.fromarray(
                cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2RGB)
            )
            for image in images_bgr
        ]
        return cls._preprocess_pil_batch(pil_images)

    def prepare_bgr_batch_async(
        self, images_bgr: list[np.ndarray], slot_index: int | None = None
    ) -> PreparedBatch:
        """Stage decoded BGR frames and submit only H2D copies.

        The raw uint8 NHWC BGR data is copied from pinned staging memory on the
        dedicated copy stream. All GPU preprocessing is deliberately deferred
        to the inference stream. No device-wide synchronization is performed.
        """
        if not images_bgr:
            raise ValueError("prepare_bgr_batch_async requires at least one image")

        if not self.cuda_input_enabled or self.copy_stream is None:
            raise RuntimeError("asynchronous H2D preparation requires the CUDA path")

        if slot_index is not None:
            return self._prepare_bgr_batch_in_slot(images_bgr, slot_index)

        import torch

        device = torch.device("cuda", self.cuda_device_id)
        sizes_cpu = np.asarray(
            [[image.shape[1], image.shape[0]] for image in images_bgr],
            dtype=np.int64,
        )
        sizes_host = torch.from_numpy(sizes_cpu).pin_memory()
        host_staging = [sizes_host]

        # Video frames normally share a shape. Batching before the upload keeps
        # this fast path to one H2D copy; the mixed-resolution path preserves
        # the public behavior without padding or changing resize semantics.
        shapes = {image.shape for image in images_bgr}
        if len(shapes) == 1:
            batch_cpu = np.stack(
                [np.ascontiguousarray(image) for image in images_bgr], axis=0
            )
            batch_host = torch.from_numpy(batch_cpu).pin_memory()
            host_staging.append(batch_host)
            with (
                torch.cuda.device(self.cuda_device_id),
                torch.cuda.stream(self.copy_stream),
            ):
                h2d_ready_event = torch.cuda.Event()
                raw_images = batch_host.to(device=device, non_blocking=True)
                sizes = sizes_host.to(device=device, non_blocking=True)
                h2d_ready_event.record(self.copy_stream)
        else:
            image_hosts = [
                torch.from_numpy(np.ascontiguousarray(image)).pin_memory()
                for image in images_bgr
            ]
            host_staging.extend(image_hosts)
            with (
                torch.cuda.device(self.cuda_device_id),
                torch.cuda.stream(self.copy_stream),
            ):
                h2d_ready_event = torch.cuda.Event()
                raw_images = tuple(
                    image_host.to(device=device, non_blocking=True)
                    for image_host in image_hosts
                )
                sizes = sizes_host.to(device=device, non_blocking=True)
                h2d_ready_event.record(self.copy_stream)

        return PreparedBatch(
            raw_images=raw_images,
            orig_target_sizes=sizes,
            orig_target_sizes_cpu=sizes_cpu,
            h2d_ready_event=h2d_ready_event,
            host_staging=tuple(host_staging),
        )

    def _prepare_bgr_batch_in_slot(
        self, images_bgr: list[np.ndarray], slot_index: int
    ) -> PreparedBatch:
        """Fill one persistent pinned slot and enqueue copies into fixed buffers."""
        import torch

        if self._cuda_slots is None or self._cuda_slot_shape is None:
            raise RuntimeError("CUDA input slots must be initialized before use")
        slot = self._cuda_slots[slot_index]
        max_batch_size, height, width, channels = self._cuda_slot_shape
        actual_batch_size = len(images_bgr)
        if actual_batch_size > max_batch_size:
            raise ValueError(
                f"batch of {actual_batch_size} exceeds CUDA slot capacity "
                f"{max_batch_size}"
            )
        expected_shape = (height, width, channels)
        if any(tuple(image.shape) != expected_shape for image in images_bgr):
            raise ValueError(
                f"CUDA input slot expects image shape {expected_shape}; "
                "mixed-resolution batches must use the dynamic fallback"
            )

        # Ensure any prior async DMA reading from this slot's pinned host memory
        # has finished before the CPU overwrites host_images/host_sizes.
        if slot.has_h2d_event:
            slot.h2d_ready_event.synchronize()

        host_images = slot.host_images[:actual_batch_size]
        host_sizes = slot.host_sizes[:actual_batch_size]
        # np.copyto writes decoded pageable frames into storage that was page
        # locked once at slot creation. There is no pin/register operation here.
        host_images_numpy = host_images.numpy()
        host_sizes_numpy = host_sizes.numpy()
        for index, image in enumerate(images_bgr):
            np.copyto(host_images_numpy[index], image, casting="no")
            host_sizes_numpy[index] = (image.shape[1], image.shape[0])
        sizes_cpu = host_sizes_numpy.copy()
        cuda_images = slot.cuda_images[:actual_batch_size]
        cuda_sizes = slot.cuda_sizes[:actual_batch_size]
        with (
            torch.cuda.device(self.cuda_device_id),
            torch.cuda.stream(self.copy_stream),
        ):
            # On reuse, do not overwrite the raw device buffer until the
            # inference stream has finished every preprocessing read from it.
            if slot.has_consume_event:
                self.copy_stream.wait_event(slot.consume_done_event)
            cuda_images.copy_(host_images, non_blocking=True)
            cuda_sizes.copy_(host_sizes, non_blocking=True)
            slot.h2d_ready_event.record(self.copy_stream)
            slot.has_h2d_event = True

        return PreparedBatch(
            raw_images=cuda_images,
            orig_target_sizes=cuda_sizes,
            orig_target_sizes_cpu=sizes_cpu,
            h2d_ready_event=slot.h2d_ready_event,
            host_staging=(host_images, host_sizes),
            slot=slot,
        )

    def prepare_cuda_tensor(
        self,
        raw_bgr,
        orig_target_sizes=None,
        *,
        ready_event=None,
    ) -> PreparedBatch:
        """Wrap an already-resident CUDA uint8 BGR batch without a second H2D copy.

        Callers that decode or stage frames directly onto the GPU can hand their
        contiguous ``(B, H, W, 3)`` ``uint8`` CUDA tensor here and pass the
        returned :class:`PreparedBatch` straight to :meth:`run_onnx_prepared`.
        ``ready_event`` must cover both images and any CUDA sizes; when omitted,
        both must be ready on the calling thread's current stream for this device.
        """
        if not self.cuda_input_enabled or self.copy_stream is None:
            raise RuntimeError("prepare_cuda_tensor requires the CUDA input pipeline")

        import torch

        if not isinstance(raw_bgr, torch.Tensor):
            raise TypeError(f"expected a torch.Tensor, got {type(raw_bgr)!r}")
        if raw_bgr.ndim != 4 or raw_bgr.shape[-1] != 3:
            raise ValueError(f"expected BGR [B,H,W,3], got {tuple(raw_bgr.shape)}")
        batch_size = int(raw_bgr.shape[0])
        if batch_size <= 0:
            raise ValueError("prepare_cuda_tensor requires a non-empty batch")
        if raw_bgr.dtype != torch.uint8 or not raw_bgr.is_cuda:
            raise ValueError("expected a CUDA uint8 BGR tensor")
        expected_device = torch.device("cuda", self.cuda_device_id)
        if raw_bgr.device != expected_device:
            raise ValueError(
                f"expected CUDA tensor on {expected_device}, got {raw_bgr.device}"
            )
        if not raw_bgr.is_contiguous():
            raise ValueError("expected contiguous BGR input")

        if ready_event is None:
            with torch.cuda.device(self.cuda_device_id):
                source_ready_event = torch.cuda.Event()
                source_ready_event.record(
                    torch.cuda.current_stream(self.cuda_device_id)
                )
        else:
            source_ready_event = ready_event

        height, width = int(raw_bgr.shape[1]), int(raw_bgr.shape[2])
        host_staging: list[Any] = []
        sizes_cuda = None

        if orig_target_sizes is None:
            sizes_cpu = np.broadcast_to(
                np.array([[width, height]], dtype=np.int64), (batch_size, 2)
            ).copy()
        elif isinstance(orig_target_sizes, torch.Tensor) and orig_target_sizes.is_cuda:
            if orig_target_sizes.dtype != torch.int64 or tuple(
                orig_target_sizes.shape
            ) != (batch_size, 2):
                raise ValueError(
                    f"expected orig_target_sizes int64 {(batch_size, 2)}, "
                    f"got {orig_target_sizes.dtype} {tuple(orig_target_sizes.shape)}"
                )
            if orig_target_sizes.device != expected_device:
                raise ValueError(
                    f"expected orig_target_sizes on {expected_device}, "
                    f"got {orig_target_sizes.device}"
                )
            if not orig_target_sizes.is_contiguous():
                raise ValueError("expected contiguous orig_target_sizes tensor")
            sizes_cuda = orig_target_sizes
            # The host mirror is consumed by postprocessing, so its D2H copy
            # must wait for the same producer event as the GPU inputs.
            with torch.cuda.device(self.cuda_device_id):
                torch.cuda.current_stream(self.cuda_device_id).wait_event(
                    source_ready_event
                )
                sizes_cpu = orig_target_sizes.detach().cpu().numpy()
        else:
            if isinstance(orig_target_sizes, torch.Tensor):
                sizes_cpu = np.ascontiguousarray(
                    orig_target_sizes.detach().cpu().numpy(), dtype=np.int64
                )
            else:
                sizes_cpu = np.ascontiguousarray(orig_target_sizes, dtype=np.int64)
            if sizes_cpu.shape != (batch_size, 2):
                raise ValueError(
                    f"expected orig_target_sizes shape {(batch_size, 2)}, "
                    f"got {sizes_cpu.shape}"
                )

        if sizes_cuda is None:
            sizes_host = torch.from_numpy(sizes_cpu).pin_memory()
            host_staging.append(sizes_host)
            with (
                torch.cuda.device(self.cuda_device_id),
                torch.cuda.stream(self.copy_stream),
            ):
                h2d_ready_event = torch.cuda.Event()
                self.copy_stream.wait_event(source_ready_event)
                sizes_cuda = sizes_host.to(device=expected_device, non_blocking=True)
                h2d_ready_event.record(self.copy_stream)
        else:
            h2d_ready_event = source_ready_event

        return PreparedBatch(
            raw_images=raw_bgr,
            orig_target_sizes=sizes_cuda,
            orig_target_sizes_cpu=sizes_cpu,
            h2d_ready_event=h2d_ready_event,
            host_staging=tuple(host_staging),
            slot=None,
        )

    def _preprocess_raw_cuda(self, raw_images):
        """Apply Pillow-exact GPU preprocessing on the current CUDA stream."""
        if self._cuda_preprocessor is None:
            raise RuntimeError(
                "Pillow-exact CUDA preprocessing requires an active "
                "CUDAExecutionProvider"
            )
        return self._cuda_preprocessor(raw_images)

    def preprocess_prepared_batch(self, prepared: PreparedBatch, stream):
        """Run GPU preprocessing after H2D, entirely on ``stream``."""
        import torch

        with torch.cuda.device(self.cuda_device_id), torch.cuda.stream(stream):
            stream.wait_event(prepared.h2d_ready_event)
            images = self._preprocess_raw_cuda(prepared.raw_images)
            if prepared.slot is not None:
                ready_event = prepared.slot.preprocess_ready_event
                prepared.slot.consume_done_event.record(stream)
                prepared.slot.has_consume_event = True
            else:
                ready_event = torch.cuda.Event()
            ready_event.record(stream)
        return images, ready_event

    def _preprocess_bgr_batch_cuda(self, images_bgr: list[np.ndarray]):
        """Synchronously prepare one batch with the CUDA input pipeline."""
        if not self.cuda_input_enabled:
            raise RuntimeError("CUDA preprocessing is not available")
        prepared = self.prepare_bgr_batch_async(images_bgr)
        images, ready_event = self.preprocess_prepared_batch(
            prepared, self.inference_stream
        )
        ready_event.synchronize()
        return images, prepared.orig_target_sizes

    def preprocess_bgr_batch(self, images_bgr: list[np.ndarray]):
        """Create ONNX inputs for the active execution provider.

        CUDA execution preserves Pillow uint8 resize and NumPy float32 scaling
        bit for bit. CPU execution (or environments without PyTorch CUDA) uses
        the original Pillow path.
        """
        if self.cuda_input_enabled:
            return self._preprocess_bgr_batch_cuda(images_bgr)
        return self._preprocess_bgr_batch_cpu(images_bgr)

    # ---------------------------------------------------------- runtime/postproc

    def _run_onnx_cuda(self, images, orig_target_sizes):
        """Run ORT with CUDA tensors bound directly as graph inputs."""
        io_binding = self.session.io_binding()
        io_binding.bind_input(
            name="images",
            device_type="cuda",
            device_id=self.cuda_device_id,
            element_type=np.float32,
            shape=tuple(images.shape),
            buffer_ptr=images.data_ptr(),
        )
        io_binding.bind_input(
            name="orig_target_sizes",
            device_type="cuda",
            device_id=self.cuda_device_id,
            element_type=np.int64,
            shape=tuple(orig_target_sizes.shape),
            buffer_ptr=orig_target_sizes.data_ptr(),
        )
        for output_name in ("labels", "boxes", "scores"):
            io_binding.bind_output(output_name, "cpu")
        self.session.run_with_iobinding(io_binding)
        return tuple(io_binding.copy_outputs_to_cpu())

    def run_onnx(self, images, orig_target_sizes):
        """Run only ONNX Runtime; CUDA tensors use zero-copy I/O Binding."""
        if isinstance(images, np.ndarray):
            labels, boxes, scores = self.session.run(
                ["labels", "boxes", "scores"],
                {"images": images, "orig_target_sizes": orig_target_sizes},
            )
            return labels, boxes, scores
        return self._run_onnx_cuda(images, orig_target_sizes)

    def run_onnx_prepared(self, prepared: PreparedBatch):
        """Preprocess and run ORT sequentially on the inference stream."""
        if not self.cuda_input_enabled or self.inference_stream is None:
            raise RuntimeError("run_onnx_prepared requires the CUDA input pipeline")
        images, preprocess_ready_event = self.preprocess_prepared_batch(
            prepared, self.inference_stream
        )
        # ORT keeps its default CUDA stream. Moving the entire EP onto a user
        # stream changes B1 numerics, so retain the reference execution path
        # and synchronize only the exact resize.
        preprocess_ready_event.synchronize()
        return self._run_onnx_cuda(images, prepared.orig_target_sizes)

    def postprocess(
        self,
        labels: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
        orig_target_sizes: np.ndarray,
    ) -> list[list[Detection]]:
        """Convert raw CPU ONNX outputs into filtered per-image detections."""
        if not isinstance(orig_target_sizes, np.ndarray):
            orig_target_sizes = orig_target_sizes.detach().cpu().numpy()
        out = []
        for lab, box, sc, (iw, ih) in zip(labels, boxes, scores, orig_target_sizes):
            keep = sc > self.score_thr
            dets = [
                Detection(
                    LABELS.get(int(label), str(int(label))),
                    int(label),
                    float(score),
                    tuple(float(v) for v in bbox),
                )
                for label, bbox, score in zip(lab[keep], box[keep], sc[keep])
            ]
            dets.sort(key=lambda d: -d.score)

            if self.top1_per_class:
                # dets is already score-sorted, so the first hit per class wins.
                seen, best = set(), []
                for d in dets:
                    if d.label_id not in seen:
                        seen.add(d.label_id)
                        best.append(d)
                dets = best

            if self.pad or self.square or self.min_size or self.clip:
                for d in dets:
                    d.xyxy = refine_box(
                        d.xyxy, iw, ih, self.pad, self.square, self.min_size, self.clip
                    )
            out.append(dets)
        return out

    def _run(self, batch: np.ndarray, sizes: np.ndarray) -> list[list[Detection]]:
        """Compatibility wrapper composing ONNX execution and postprocessing."""
        labels, boxes, scores = self.run_onnx(batch, sizes)
        return self.postprocess(labels, boxes, scores, sizes)

    # ------------------------------------------------------------------- api

    def detect(self, image: str | Path | Image.Image) -> list[Detection]:
        """Detect hands in one image. Returns detections sorted by score."""
        img = Image.open(image) if not isinstance(image, Image.Image) else image
        batch, sizes = self._preprocess_pil_batch([img])
        return self._run(batch, sizes)[0]

    def detect_preprocessed(
        self, inputs: list[np.ndarray], sizes: np.ndarray
    ) -> list[list[Detection]]:
        """``detect_batch`` on inputs already made by ``_preprocess``.

        Args:
            inputs: One ``(1, 3, 640, 640)`` float32 array per image, in order.
            sizes: int64 ``(B, 2)`` original ``(width, height)`` per image.
        """
        return self._run(np.concatenate(inputs, axis=0), sizes)

    def detect_batch(self, images: list) -> list[list[Detection]]:
        """Detect on several images at once.

        Images may differ in size: each is resized to 640 independently and the
        model rescales each result with its own ``orig_target_size``.
        """
        pil = [Image.open(i) if not isinstance(i, Image.Image) else i for i in images]
        batch, sizes = self._preprocess_pil_batch(pil)
        return self._run(batch, sizes)
