# SPDX-FileCopyrightText: Copyright © 1997-2011 by Secret Labs AB
# SPDX-FileCopyrightText: Copyright © 1995-2011 by Fredrik Lundh and contributors
# SPDX-FileCopyrightText: Copyright © 2010 by Jeffrey 'Alex' Clark and contributors
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1 AND MIT-CMU

"""Pillow-exact RT-DETR image resize implemented with PyTorch tensors.

The legacy detector preprocesses every uint8 RGB image with Pillow BILINEAR,
keeps a uint8 intermediate after each separable pass, and only then converts
the 640x640 result to float32 in [0, 1]. A floating-point ``interpolate`` call
is close but not bitwise equivalent; thresholding, NMS, and tracking can amplify
that sub-LSB input difference into a different hand box.

This module reproduces Pillow's uint8 resampling contract with 22-bit
fixed-point coefficients, including Pillow 13.0+'s vertical-before-horizontal
pass-order selection. Full detector batches at the first resolution use one
static ``torch.compile`` graph (disabled under ``EGOHAND_RUNTIME_PROFILE=release``).
Another resolution and every arbitrary tail use the same eager math, so a long
process does not create a family of compiled shape specializations.
Mixed-resolution input is also eager.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from dataclasses import dataclass

import numpy as np
import PIL

# Fixed-point coefficient/resampling semantics are derived from Pillow
# src/libImaging/Resample.c under the MIT-CMU terms copied beside this file in
# PILLOW_LICENSE_NOTICE.


INPUT_SIZE = 640
PRECISION_BITS = 22
_MAX_TABLE_CACHE_ENTRIES = 4

log = logging.getLogger("isaaccapture.egopost.rtdetr.pillow_exact_cuda")


def _is_release_profile() -> bool:
    """Return True when ``EGOHAND_RUNTIME_PROFILE`` disables compilation."""
    return os.environ.get("EGOHAND_RUNTIME_PROFILE", "full") == "release"


def _is_cuda_runtime_failure(error: BaseException) -> bool:
    """Compiler wrappers must not turn CUDA failures into an eager retry."""
    import torch

    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, torch.cuda.OutOfMemoryError):
            return True
        accelerator_error = getattr(torch, "AcceleratorError", None)
        if accelerator_error is not None and isinstance(error, accelerator_error):
            return True
        message = str(error).lower()
        if any(
            marker in message
            for marker in (
                "cuda error",
                "cudaerror",
                "cuda out of memory",
                "illegal memory access",
                "device-side assert",
                "unspecified launch failure",
                "cublas_status_execution_failed",
                "cudnn_status_execution_failed",
            )
        ):
            return True
        error = error.__cause__ or error.__context__
    return False


def _pillow_uses_vertical_first(height: int, width: int) -> bool:
    """Return True when the installed Pillow runs the vertical pass before horizontal.

    Pillow 13.0.0 selects vertical-first resampling when downsampling vertically
    produces a smaller intermediate buffer than horizontal-first resampling.
    Because each separable pass rounds to uint8, matching the pass order is
    required for bit-exact equivalence.
    """
    major = int(PIL.__version__.split(".", 1)[0])
    return (
        major >= 13
        and height > INPUT_SIZE
        and width != INPUT_SIZE
        and (2 * width < height + INPUT_SIZE)
    )


def pillow_bilinear_coefficients(
    input_size: int,
    output_size: int = INPUT_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Pillow-compatible bounds and quantized bilinear coefficients.

    For each output coordinate, ``bounds[x]`` stores the first source index and
    tap count. ``coefficients[x]`` stores the corresponding 22-bit quantized
    int32 weights. This follows Pillow ``precompute_coeffs`` and
    ``normalize_coeffs_8bpc``.
    """
    input_size = int(input_size)
    output_size = int(output_size)
    if input_size <= 0 or output_size <= 0:
        raise ValueError(
            f"resize dimensions must be positive, got {input_size}->{output_size}"
        )

    scale = input_size / output_size
    filter_scale = max(scale, 1.0)
    support = filter_scale
    kernel_size = math.ceil(support) * 2 + 1
    bounds = np.zeros((output_size, 2), dtype=np.int64)
    coefficients = np.zeros((output_size, kernel_size), dtype=np.int32)
    inverse_filter_scale = 1.0 / filter_scale

    for output_index in range(output_size):
        center = (output_index + 0.5) * scale
        minimum = max(int(center - support + 0.5), 0)
        maximum = min(int(center + support + 0.5), input_size)
        count = maximum - minimum
        weights = []
        for tap in range(count):
            distance = abs((tap + minimum - center + 0.5) * inverse_filter_scale)
            weights.append(1.0 - distance if distance < 1.0 else 0.0)
        weight_sum = sum(weights)
        if weight_sum:
            weights = [weight / weight_sum for weight in weights]

        bounds[output_index] = (minimum, count)
        for tap, weight in enumerate(weights):
            scaled = weight * (1 << PRECISION_BITS)
            coefficients[output_index, tap] = int(
                -0.5 + scaled if scaled < 0 else 0.5 + scaled
            )
    return bounds, coefficients


def _fixed_point_pass(
    images,
    bounds,
    coefficients,
    *,
    horizontal: bool,
):
    """Apply one Pillow uint8 pass using int32 accumulation on the same device."""
    import torch

    input_size = images.shape[-1] if horizontal else images.shape[-2]
    output_shape = list(images.shape)
    output_shape[-1 if horizontal else -2] = INPUT_SIZE
    accumulator = torch.full(
        output_shape,
        1 << (PRECISION_BITS - 1),
        dtype=torch.int32,
        device=images.device,
    )
    for tap in range(coefficients.shape[1]):
        indices = (bounds[:, 0] + tap).clamp(max=input_size - 1)
        values = torch.index_select(
            images,
            -1 if horizontal else -2,
            indices,
        ).to(torch.int32)
        weights = coefficients[:, tap]
        if horizontal:
            weights = weights.view(1, 1, 1, INPUT_SIZE)
        else:
            weights = weights.view(1, 1, INPUT_SIZE, 1)
        accumulator.add_(values * weights)
    return (accumulator >> PRECISION_BITS).clamp_(0, 255).to(torch.uint8)


def pillow_exact_preprocess_eager_hv(
    raw_bgr,
    horizontal_bounds,
    horizontal_coefficients,
    vertical_bounds,
    vertical_coefficients,
    normalized_lut,
):
    """BGR uint8 ``[B,H,W,3]`` -> Pillow-exact RGB FP32 ``[B,3,640,640]`` (H then V)."""
    # Change layout and channel order without converting to float. Pillow's
    # uint8 rounding after each separable pass is part of the exact contract.
    rgb_uint8 = raw_bgr.permute(0, 3, 1, 2)[:, [2, 1, 0], :, :]
    horizontal = _fixed_point_pass(
        rgb_uint8,
        horizontal_bounds,
        horizontal_coefficients,
        horizontal=True,
    )
    resized_uint8 = _fixed_point_pass(
        horizontal,
        vertical_bounds,
        vertical_coefficients,
        horizontal=False,
    )
    # Use the NumPy-generated 256-value lookup table so GPU division does not
    # introduce a last-bit difference from the legacy CPU path.
    return normalized_lut[resized_uint8.long()].contiguous()


def pillow_exact_preprocess_eager_vh(
    raw_bgr,
    horizontal_bounds,
    horizontal_coefficients,
    vertical_bounds,
    vertical_coefficients,
    normalized_lut,
):
    """BGR uint8 ``[B,H,W,3]`` -> Pillow-exact RGB FP32 ``[B,3,640,640]`` (V then H)."""
    rgb_uint8 = raw_bgr.permute(0, 3, 1, 2)[:, [2, 1, 0], :, :]
    vertical = _fixed_point_pass(
        rgb_uint8,
        vertical_bounds,
        vertical_coefficients,
        horizontal=False,
    )
    resized_uint8 = _fixed_point_pass(
        vertical,
        horizontal_bounds,
        horizontal_coefficients,
        horizontal=True,
    )
    return normalized_lut[resized_uint8.long()].contiguous()


def pillow_exact_preprocess_eager(
    raw_bgr,
    horizontal_bounds,
    horizontal_coefficients,
    vertical_bounds,
    vertical_coefficients,
    normalized_lut,
):
    """BGR uint8 ``[B,H,W,3]`` -> Pillow-exact RGB FP32 ``[B,3,640,640]``."""
    height, width = int(raw_bgr.shape[-3]), int(raw_bgr.shape[-2])
    if _pillow_uses_vertical_first(height, width):
        return pillow_exact_preprocess_eager_vh(
            raw_bgr,
            horizontal_bounds,
            horizontal_coefficients,
            vertical_bounds,
            vertical_coefficients,
            normalized_lut,
        )
    return pillow_exact_preprocess_eager_hv(
        raw_bgr,
        horizontal_bounds,
        horizontal_coefficients,
        vertical_bounds,
        vertical_coefficients,
        normalized_lut,
    )


@dataclass(frozen=True)
class _ResizeTables:
    horizontal_bounds: object
    horizontal_coefficients: object
    vertical_bounds: object
    vertical_coefficients: object
    normalized_lut: object

    def arguments(self) -> tuple:
        return (
            self.horizontal_bounds,
            self.horizontal_coefficients,
            self.vertical_bounds,
            self.vertical_coefficients,
            self.normalized_lut,
        )


class PillowExactCudaPreprocessor:
    """Route configured full batches to static compile and arbitrary tails eager."""

    def __init__(self, full_batch_size: int):
        full_batch_size = int(full_batch_size)
        if full_batch_size <= 0:
            raise ValueError(f"full_batch_size must be positive, got {full_batch_size}")
        self.full_batch_size = full_batch_size
        self._tables: dict[tuple, _ResizeTables] = {}
        self._tables_lock = threading.Lock()
        self._compiled_resolution: tuple | None = None
        self._compiled = None
        self._compile_disabled = _is_release_profile()
        self._compile_lock = threading.Lock()

    @staticmethod
    def _resolution_key(image) -> tuple:
        import torch

        height, width = int(image.shape[-3]), int(image.shape[-2])
        device = image.device
        if device.index is not None:
            device_index = device.index
        elif device.type == "cuda":
            device_index = torch.cuda.current_device()
        else:
            device_index = 0
        return device.type, device_index, height, width

    def _compiled_function(self, image):
        import torch

        if self._compile_disabled or _is_release_profile():
            return None
        key = self._resolution_key(image)
        if self._compiled is None:
            with self._compile_lock:
                if (
                    self._compiled is None
                    and not self._compile_disabled
                    and not _is_release_profile()
                ):
                    try:
                        # A user-mapped container UID may be absent from
                        # /etc/passwd. TorchInductor needs a stable cache name.
                        os.environ.setdefault("USER", f"uid_{os.getuid()}")
                        os.environ.setdefault("LOGNAME", os.environ["USER"])
                        _, _, height, width = key
                        target_fn = (
                            pillow_exact_preprocess_eager_vh
                            if _pillow_uses_vertical_first(height, width)
                            else pillow_exact_preprocess_eager_hv
                        )
                        self._compiled = torch.compile(
                            target_fn,
                            fullgraph=True,
                            dynamic=False,
                        )
                        self._compiled_resolution = key
                    except Exception as error:
                        if _is_cuda_runtime_failure(error):
                            raise
                        self._compile_disabled = True
                        log.warning(
                            "Pillow-exact CUDA compile unavailable; using eager: %s",
                            error,
                        )
        if key != self._compiled_resolution:
            return None
        return self._compiled

    def _disable_compiled_function(self, error: Exception) -> None:
        with self._compile_lock:
            self._compiled = None
            self._compiled_resolution = None
            if not self._compile_disabled:
                log.warning(
                    "Pillow-exact compiled CUDA call failed; using eager: %s",
                    error,
                )
            self._compile_disabled = True

    def _get_tables(self, image) -> _ResizeTables:
        import torch

        key = self._resolution_key(image)
        _, _, height, width = key
        device = image.device
        cached = self._tables.get(key)
        if cached is not None:
            return cached

        with self._tables_lock:
            cached = self._tables.get(key)
            if cached is not None:
                return cached
            horizontal_bounds, horizontal_coefficients = pillow_bilinear_coefficients(
                width
            )
            vertical_bounds, vertical_coefficients = pillow_bilinear_coefficients(
                height
            )
            # Generate normalized values with the same NumPy float32 expression
            # used by the legacy path.
            normalized_lut = np.arange(256, dtype=np.float32) / 255.0
            cached = _ResizeTables(
                horizontal_bounds=torch.from_numpy(horizontal_bounds).to(device),
                horizontal_coefficients=torch.from_numpy(horizontal_coefficients).to(
                    device
                ),
                vertical_bounds=torch.from_numpy(vertical_bounds).to(device),
                vertical_coefficients=torch.from_numpy(vertical_coefficients).to(
                    device
                ),
                normalized_lut=torch.from_numpy(normalized_lut).to(device),
            )
            if len(self._tables) >= _MAX_TABLE_CACHE_ENTRIES:
                self._tables.pop(next(iter(self._tables)))
            self._tables[key] = cached
            return cached

    @staticmethod
    def _validate_batch(raw_bgr) -> None:
        import torch

        if not isinstance(raw_bgr, torch.Tensor):
            raise TypeError(f"expected a torch.Tensor, got {type(raw_bgr)!r}")
        if raw_bgr.ndim != 4 or raw_bgr.shape[-1] != 3:
            raise ValueError(f"expected BGR [B,H,W,3], got {tuple(raw_bgr.shape)}")
        if raw_bgr.shape[0] <= 0:
            raise ValueError("Pillow-exact preprocessing requires a non-empty batch")
        if raw_bgr.dtype != torch.uint8 or not raw_bgr.is_cuda:
            raise ValueError("expected a CUDA uint8 BGR tensor")
        if not raw_bgr.is_contiguous():
            raise ValueError("expected contiguous BGR input")

    def _preprocess_one_batch(self, raw_bgr):
        self._validate_batch(raw_bgr)
        batch_size = int(raw_bgr.shape[0])
        tables = self._get_tables(raw_bgr)
        if batch_size == self.full_batch_size:
            operation = self._compiled_function(raw_bgr)
            if operation is not None:
                try:
                    return operation(raw_bgr, *tables.arguments())
                except Exception as error:
                    if _is_cuda_runtime_failure(error):
                        raise
                    self._disable_compiled_function(error)
        return pillow_exact_preprocess_eager(raw_bgr, *tables.arguments())

    def __call__(self, raw_images):
        """Preprocess a batched tensor or a mixed-resolution tuple exactly."""
        import torch

        if isinstance(raw_images, tuple):
            if not raw_images:
                raise ValueError("mixed-resolution input tuple must not be empty")
            # Mixed-resolution batches cannot share coefficient tensor shapes;
            # eager each image and concatenate without creating compile variants.
            outputs = []
            for image in raw_images:
                batched = image.unsqueeze(0)
                self._validate_batch(batched)
                outputs.append(
                    pillow_exact_preprocess_eager(
                        batched,
                        *self._get_tables(batched).arguments(),
                    )
                )
            return torch.cat(outputs, dim=0).contiguous()
        return self._preprocess_one_batch(raw_images)
