# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sender's RGBA to NV12 conversion, which the GStreamer encoder runs
on every frame of every source."""

import pytest


def _cuda_available() -> bool:
    try:
        import cupy as cp
    except ImportError:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


requires_gpu = pytest.mark.skipif(
    not _cuda_available(), reason="needs cupy + a CUDA device"
)

WIDTH, HEIGHT = 8, 6


def _convert(rgba):
    """The Y and UV planes the conversion writes for ``rgba``."""
    import cupy as cp
    from isaaccapture_examples.televiz_cameras.transports._nv12_convert import (
        build_rgba_to_nv12_kernel,
        launch_rgba_to_nv12,
    )

    y = cp.zeros((HEIGHT, WIDTH), dtype=cp.uint8)
    uv = cp.zeros((HEIGHT // 2, WIDTH), dtype=cp.uint8)
    stream = cp.cuda.Stream()
    launch_rgba_to_nv12(
        build_rgba_to_nv12_kernel(),
        rgba,
        y,
        uv,
        stream=stream,
        width=WIDTH,
        height=HEIGHT,
    )
    stream.synchronize()
    return cp.asnumpy(y), cp.asnumpy(uv)


@requires_gpu
def test_an_argus_frame_converts_like_a_cupy_array_with_its_row_pitch():
    """An Argus frame is not a CuPy array: it exposes the driver's memory
    through ``__cuda_array_interface__``, and its rows are padded."""
    import cupy as cp
    import numpy as np
    from isaaccapture_examples.televiz_cameras.sources.argus import _CudaFrameView

    rng = np.random.default_rng(7)
    picture = rng.integers(0, 256, (HEIGHT, WIDTH, 4), dtype=np.uint8)
    pitch = WIDTH * 4 + 16
    padded = np.full((HEIGHT, pitch), 255, dtype=np.uint8)
    padded[:, : WIDTH * 4] = picture.reshape(HEIGHT, WIDTH * 4)
    memory = cp.asarray(padded)
    frame = _CudaFrameView(
        memory.data.ptr, WIDTH, HEIGHT, pitch, gpu_id=cp.cuda.Device().id
    )

    y, uv = _convert(frame)

    wanted_y, wanted_uv = _convert(cp.asarray(picture))
    np.testing.assert_array_equal(y, wanted_y)
    np.testing.assert_array_equal(uv, wanted_uv)
    # The picture itself, not its padding: BT.601 full-range luma.
    r, g, b = (picture[..., i].astype(np.float32) for i in range(3))
    luma = np.clip(0.299 * r + 0.587 * g + 0.114 * b + 0.5, 0, 255).astype(np.uint8)
    assert np.abs(y.astype(int) - luma.astype(int)).max() <= 1
