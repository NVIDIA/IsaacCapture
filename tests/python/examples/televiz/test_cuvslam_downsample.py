# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cuVSLAM input downsampling: kernel correctness, exact intrinsics rescale,
auto factor selection, config validation. GPU tests self-skip without CUDA."""

import runpy

import numpy as np
import pytest

from isaaccapture_examples.televiz.pipeline.config import ConfigError, PoseConfig
from isaaccapture_examples.televiz.pipeline.messages import CameraModel
from isaaccapture_examples.televiz.stages.pose_cuvslam import (
    _GpuBoxDownsampler,
    auto_downsample_factor,
    downsampled_model,
)

try:
    import cupy as cp

    _HAS_GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # noqa: BLE001 — no cupy / no device
    _HAS_GPU = False


def test_auto_factor_targets_near_vga():
    assert auto_downsample_factor(2560) == 4  # -> 640 (the validated size)
    assert auto_downsample_factor(1920) == 2  # -> 960 (4x would drop below VGA)
    assert auto_downsample_factor(1280) == 2  # -> 640
    assert auto_downsample_factor(848) == 1  # already near VGA: off
    assert auto_downsample_factor(640) == 1


def test_downsampled_model_is_projection_consistent():
    """A 3D point's full-res pixel u maps to (u+0.5)/F - 0.5 in the
    downsampled image (pixel-center convention); the rescaled model must
    reproduce exactly that — the naive cx/F is half an output pixel off."""
    m = CameraModel(
        width=2560, height=1982, fx=822.4907, fy=822.4907, cx=1197.3331, cy=1003.9144
    )
    for factor in (2, 4):
        d = downsampled_model(m, factor)
        assert (d.width, d.height) == (2560 // factor, 1982 // factor)
        for X, Y, Z in ((0.3, -0.2, 1.5), (-1.0, 0.8, 4.0), (0.0, 0.0, 2.0)):
            u = m.fx * X / Z + m.cx
            v = m.fy * Y / Z + m.cy
            u_expect = (u + 0.5) / factor - 0.5
            v_expect = (v + 0.5) / factor - 0.5
            assert abs(d.fx * X / Z + d.cx - u_expect) < 1e-9
            assert abs(d.fy * Y / Z + d.cy - v_expect) < 1e-9


def test_numpy_fallback_matches_block_mean():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (34, 46), dtype=np.uint8)
    for factor in (2, 4):
        ds = _GpuBoxDownsampler(factor)
        out, _ = ds(img, img)
        h, w = img.shape[0] // factor * factor, img.shape[1] // factor * factor
        blocks = (
            img[:h, :w]
            .reshape(h // factor, factor, w // factor, factor)
            .astype(np.uint32)
        )
        ref = (
            (blocks.sum(axis=(1, 3)) + factor * factor // 2) // (factor * factor)
        ).astype(np.uint8)
        assert np.array_equal(out, ref)


def test_a_cuda_runtime_that_counts_no_device_is_no_gpu(monkeypatch):
    cupy = pytest.importorskip("cupy")
    monkeypatch.setattr(cupy.cuda.runtime, "getDeviceCount", lambda: 0)
    assert runpy.run_path(__file__)["_HAS_GPU"] is False


@pytest.mark.skipif(not _HAS_GPU, reason="no CUDA device")
def test_gpu_kernel_matches_numpy_reference():
    rng = np.random.default_rng(1)
    left = rng.integers(0, 256, (495, 641), dtype=np.uint8)
    right = rng.integers(0, 256, (495, 641), dtype=np.uint8)
    for factor in (2, 4):
        ds = _GpuBoxDownsampler(factor)
        gl, gr = ds(cp.asarray(left), cp.asarray(right))
        assert np.array_equal(cp.asnumpy(gl), ds._numpy_down(left))
        assert np.array_equal(cp.asnumpy(gr), ds._numpy_down(right))
        # non-contiguous view (offset column start, same row stride)
        sub = cp.asarray(left)[:, 3:]
        g2, _ = _GpuBoxDownsampler(factor)(sub, sub)
        assert np.array_equal(cp.asnumpy(g2), ds._numpy_down(left[:, 3:]))


def test_config_validation():
    for ok in (0, 1, 2, 4):
        PoseConfig(downsample=ok)
    for bad in (3, 8, -1, True, "4"):
        with pytest.raises(ConfigError):
            PoseConfig(downsample=bad)
