# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""CPU unit tests for Stage 3 single-pass SOMA deferral, FP64 smoothing,
vectorized projection, and GEP de8e8a86 fused right-hand cropping.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from egohand.models.egohand import EgoHand
from egohand.utils.cam_utils import compute_transl_full_cam
from inference.camera.camera_models import load_camera_calibration
from inference.pipeline.predictor import EgoHandPredictor
from inference.pipeline.results_io import save_hand_results_clip
from inference.pipeline.soma_batching import SomaBatcher
from inference.postprocessing.adaptive_smoothing import (
    AdaptiveSmoothingConfig,
    _decode_soma_batches,
    _local_noise,
    _neighbors,
    _project_batch_to_crop_frame,
    _project_to_crop_frame,
    _quadratic_fit,
    _smooth_rotations_torch,
    _smooth_shape,
    _smooth_translation_torch,
    _torch_local_noise,
    _torch_project_so3,
    _torch_quadratic_fit,
    _torch_rotmat_to_rotvec,
    _torch_rotvec_to_rotmat,
    smooth_adaptive_hand_results,
    smooth_rotations,
    smooth_translation,
)
from inference.preprocessing.crop import crop_and_preprocess
from inference.preprocessing.mirroring import (
    _crop_mirrored_full_image_uint8,
    mirror_full_image_camera_horizontal,
    mirror_left_poses_to_right,
    prepare_right_hand_model_input,
    prepare_right_hand_model_input_uint8,
)


# ---------------------------------------------------------------------------
# 1. Vectorized _smooth_shape
# ---------------------------------------------------------------------------


def _reference_smooth_shape(values, times, sigma):
    values = np.asarray(values)
    out = values.astype(np.float64, copy=True)
    for i in range(len(times)):
        lo, hi, delta = _neighbors(times, i, sigma)
        weights = np.exp(-0.5 * (delta / sigma) ** 2)
        out[i] = np.tensordot(weights / weights.sum(), values[lo:hi], axes=(0, 0))
    return out


@pytest.mark.parametrize("shape_tail", [(), (5,), (26,)])
@pytest.mark.parametrize("non_uniform", [False, True])
def test_vectorized_smooth_shape_matches_reference(shape_tail, non_uniform):
    rng = np.random.default_rng(42)
    n = 75
    if non_uniform:
        dt = rng.uniform(0.01, 0.08, size=n - 1)
        times = np.concatenate(([0.0], np.cumsum(dt)))
    else:
        times = np.arange(n, dtype=np.float64) / 30.0
    values = rng.normal(size=(n, *shape_tail)).astype(np.float32)

    got = _smooth_shape(values, times, sigma=0.2)
    want = _reference_smooth_shape(values, times, sigma=0.2)
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_vectorized_smooth_shape_edge_lengths(n):
    rng = np.random.default_rng(7)
    times = np.arange(n, dtype=np.float64) / 30.0
    values = rng.normal(size=(n, 5))
    got = _smooth_shape(values, times, sigma=0.2)
    want = _reference_smooth_shape(values, times, sigma=0.2)
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-14)


# ---------------------------------------------------------------------------
# 2. Torch FP64 smoothing primitives and full parity vs CPU NumPy/SciPy
# ---------------------------------------------------------------------------


def test_torch_project_so3_newton_schulz_and_svd_fallback():
    rng = np.random.default_rng(123)
    base_rots = Rotation.random(20, random_state=rng).as_matrix()

    # Near-SO(3) matrices (simulating BF16 quantization noise) -> Newton-Schulz.
    noisy = base_rots + rng.normal(scale=0.02, size=base_rots.shape)

    # Degenerate / negative-det / scaled / rank-deficient matrices -> SVD fallback.
    reflection = base_rots[0].copy()
    reflection[:, 0] *= -1.0
    large_scale = base_rots[1] * 5.0
    small_scale = base_rots[2] * 1e-4
    singular = np.zeros((3, 3), dtype=np.float64)
    singular[0, 0] = 1.0
    singular[1, 1] = 1.0
    all_mats = np.concatenate(
        [noisy, np.stack([reflection, large_scale, small_scale, singular], axis=0)],
        axis=0,
    )

    got = _torch_project_so3(torch.as_tensor(all_mats, dtype=torch.float64)).numpy()

    # Every output must be a proper SO(3) rotation matrix.
    eye = np.broadcast_to(np.eye(3), got.shape)
    np.testing.assert_allclose(got.swapaxes(-1, -2) @ got, eye, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(got), np.ones(len(got)), atol=1e-12)
    assert np.isfinite(got).all()

    # Matches SciPy on all positive-det cases (noisy Newton-Schulz + scaled SVD fallback).
    pos_det_indices = list(range(len(noisy))) + [len(noisy) + 1, len(noisy) + 2]
    want_pos = Rotation.from_matrix(all_mats[pos_det_indices]).as_matrix()
    np.testing.assert_allclose(got[pos_det_indices], want_pos, rtol=0, atol=1e-12)


def test_torch_shepperd_rotmat_rotvec_roundtrip_and_scipy_parity():
    rng = np.random.default_rng(99)
    # Cover identity, tiny angles, moderate angles, and near-pi / pi along all axes.
    axes = rng.normal(size=(60, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    angles = np.concatenate(
        [
            np.array([0.0, 1e-12, 1e-9, 1e-7, 1e-6, 1e-4, np.pi - 1e-7, np.pi - 1e-4]),
            rng.uniform(0.01, np.pi - 0.01, size=52),
        ]
    )
    rotvecs = axes * angles[:, None]
    # Include exact pi rotations about X, Y, Z to hit all 4 Shepperd branches.
    pi_vecs = np.array(
        [[np.pi, 0.0, 0.0], [0.0, np.pi, 0.0], [0.0, 0.0, np.pi]],
        dtype=np.float64,
    )
    rotvecs = np.concatenate([rotvecs, pi_vecs], axis=0)

    mats_scipy = Rotation.from_rotvec(rotvecs).as_matrix()
    mats_torch = _torch_rotvec_to_rotmat(
        torch.as_tensor(rotvecs, dtype=torch.float64)
    ).numpy()
    np.testing.assert_allclose(mats_torch, mats_scipy, rtol=0, atol=1e-14)

    rv_torch = _torch_rotmat_to_rotvec(
        torch.as_tensor(mats_scipy, dtype=torch.float64)
    ).numpy()
    rv_scipy = Rotation.from_matrix(mats_scipy).as_rotvec()

    # For angles strictly < pi, rotation vector is unique; for exact pi, +v and -v
    # represent the identical rotation matrix.
    strict = np.linalg.norm(rotvecs, axis=-1) < np.pi - 1e-9
    np.testing.assert_allclose(rv_torch[strict], rv_scipy[strict], rtol=0, atol=1e-12)
    rebuilt = _torch_rotvec_to_rotmat(
        torch.as_tensor(rv_torch, dtype=torch.float64)
    ).numpy()
    np.testing.assert_allclose(rebuilt, mats_scipy, rtol=0, atol=1e-13)


@pytest.mark.parametrize("non_uniform", [False, True])
@pytest.mark.parametrize("n_frames", [8, 13, 45])
def test_torch_fp64_smoothing_matches_cpu_exact(non_uniform, n_frames):
    rng = np.random.default_rng(2026 + n_frames + int(non_uniform))
    if non_uniform:
        dt = rng.uniform(0.015, 0.055, size=n_frames - 1)
        times = np.concatenate(([0.0], np.cumsum(dt)))
    else:
        times = np.arange(n_frames, dtype=np.float64) / 30.0
    config = AdaptiveSmoothingConfig()

    # Smooth trajectory + fast burst + outlier + sensor noise.
    transl = np.stack(
        [
            0.1 * np.sin(2.5 * times) + 0.004 * rng.normal(size=n_frames),
            0.05 * np.cos(4.0 * times) + 0.004 * rng.normal(size=n_frames),
            0.6 + 0.03 * times + 0.004 * rng.normal(size=n_frames),
        ],
        axis=-1,
    )
    if n_frames >= 20:
        transl[n_frames // 2] += np.array([0.08, -0.05, 0.04])

    joints = 25
    rotvecs = 0.4 * np.sin(3.0 * times)[:, None, None] * rng.normal(
        size=(1, joints, 3)
    ) + 0.02 * rng.normal(size=(n_frames, joints, 3))
    poses = (
        Rotation.from_rotvec(rotvecs.reshape(-1, 3))
        .as_matrix()
        .reshape(n_frames, joints, 3, 3)
    )
    # Add tiny BF16-like non-orthogonality.
    poses = poses + rng.normal(scale=1e-3, size=poses.shape)

    cpu_t = smooth_translation(transl, times, config)
    torch_t = _smooth_translation_torch(transl, times, config, device="cpu")
    np.testing.assert_allclose(torch_t, cpu_t, rtol=0, atol=1e-11)

    cpu_r = smooth_rotations(poses, times, config)
    torch_r = _smooth_rotations_torch(poses, times, config, device="cpu")
    np.testing.assert_allclose(torch_r, cpu_r, rtol=0, atol=1e-10)


def test_torch_local_noise_and_quadratic_fit_match_cpu():
    rng = np.random.default_rng(55)
    n = 30
    times = np.arange(n, dtype=np.float64) / 30.0
    values = rng.normal(size=(n, 5, 3))

    cpu_noise = _local_noise(values, times, 0.0015, 0.2, rotations=False)
    torch_noise = _torch_local_noise(
        torch.as_tensor(values, dtype=torch.float64),
        times,
        0.0015,
        0.2,
        rotations=False,
        device="cpu",
    ).numpy()
    np.testing.assert_allclose(torch_noise, cpu_noise, rtol=0, atol=1e-14)

    # Test _torch_quadratic_fit with partial valid mask and robust=True.
    w, num_traj = 11, 7
    v_win = rng.normal(size=(w, num_traj, 3))
    delta = np.linspace(-0.15, 0.15, w)[:, None] * np.ones((1, num_traj))
    sigma = rng.uniform(0.03, 0.08, size=num_traj)
    noise = rng.uniform(0.01, 0.05, size=num_traj)
    valid = np.ones((w, num_traj), dtype=bool)
    valid[-2:, 0] = False
    valid[0, 3] = False

    for robust in (False, True):
        c_est, c_score = _quadratic_fit(
            v_win, delta, sigma, noise, robust=robust, valid=valid
        )
        t_est, t_score = _torch_quadratic_fit(
            torch.as_tensor(v_win, dtype=torch.float64),
            torch.as_tensor(delta, dtype=torch.float64),
            torch.as_tensor(sigma, dtype=torch.float64),
            torch.as_tensor(noise, dtype=torch.float64),
            robust=robust,
            valid=torch.as_tensor(valid, dtype=torch.bool),
        )
        np.testing.assert_allclose(t_est.numpy(), c_est, rtol=0, atol=1e-13)
        np.testing.assert_allclose(t_score.numpy(), c_score, rtol=0, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Vectorized _project_batch_to_crop_frame
# ---------------------------------------------------------------------------


class _SpyCamera:
    """Wraps a CameraModel and records every batch size passed to .project()."""

    def __init__(self, inner):
        self._inner = inner
        self.call_sizes = []

    def project(self, rays):
        self.call_sizes.append(len(np.asarray(rays).reshape(-1, 3)))
        return self._inner.project(rays)


def test_project_batch_to_crop_frame_matches_scalar_and_groups_by_camera():
    rng = np.random.default_rng(314)
    n, j = 16, 25
    joints = rng.normal(scale=0.05, size=(n, j, 3)).astype(np.float32)
    transl = np.stack(
        [
            rng.uniform(-0.2, 0.2, size=n),
            rng.uniform(-0.2, 0.2, size=n),
            rng.uniform(0.4, 1.2, size=n),
        ],
        axis=-1,
    ).astype(np.float32)
    # Inject edge cases: behind-camera joint, NaN joint, NaN transl, zero-size bbox.
    joints[1, 3, 2] = -2.0
    joints[2, 5, :] = np.nan
    transl[4, :] = np.nan
    bboxes = np.stack(
        [
            rng.uniform(200.0, 500.0, size=n),
            rng.uniform(200.0, 500.0, size=n),
            rng.uniform(100.0, 300.0, size=n),
        ],
        axis=-1,
    ).astype(np.float32)
    bboxes[6, 2] = 0.0

    kb4 = _SpyCamera(
        load_camera_calibration(
            {
                "model": "KB4",
                "image_width": 1408,
                "image_height": 1408,
                "camera_matrix": {
                    "matrix_3x3": [
                        [600.0, 0.0, 704.0],
                        [0.0, 600.0, 704.0],
                        [0.0, 0.0, 1.0],
                    ]
                },
                "distortion_coefficients": [-0.02, 0.005, -0.001, 0.0002],
            }
        )
    )
    pinhole_cam = _SpyCamera(
        load_camera_calibration(
            {
                "model": "PINHOLE",
                "image_width": 640,
                "image_height": 480,
                "camera_matrix": {
                    "matrix_3x3": [
                        [500.0, 0.0, 320.0],
                        [0.0, 510.0, 240.0],
                        [0.0, 0.0, 1.0],
                    ]
                },
                "distortion_coefficients": [],
            }
        )
    )
    # Mix two CameraModel objects (each reused across frames) and pinhole 3x3 Ks.
    cameras = []
    for i in range(n):
        if i % 3 == 0:
            cameras.append(kb4)
        elif i % 3 == 1:
            cameras.append(pinhole_cam)
        else:
            cameras.append(
                np.array(
                    [
                        [550.0 + i, 2.0, 310.0 + i],
                        [0.0, 560.0 + i, 250.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                )
            )

    kp2d_batch, valid_batch = _project_batch_to_crop_frame(
        joints, transl, cameras, bboxes
    )

    # Each unique CameraModel must have been called exactly once!
    assert len(kb4.call_sizes) == 1
    assert len(pinhole_cam.call_sizes) == 1

    for i in range(n):
        want_kp2d, want_valid = _project_to_crop_frame(
            joints[i], transl[i], cameras[i], bboxes[i]
        )
        np.testing.assert_array_equal(valid_batch[i], want_valid)
        np.testing.assert_allclose(
            kp2d_batch[i], want_kp2d, rtol=1e-13, atol=1e-13, equal_nan=True
        )

    # Empty batch returns cleanly shaped arrays.
    empty_kp2d, empty_valid = _project_batch_to_crop_frame(
        np.empty((0, j, 3)), np.empty((0, 3)), [], np.empty((0, 3))
    )
    assert empty_kp2d.shape == (0, j, 2)
    assert empty_valid.shape == (0, j)


# ---------------------------------------------------------------------------
# 4. Uncovered NaN-transl & NaN-pose records in smooth_adaptive_hand_results
# ---------------------------------------------------------------------------


class _RowwiseStubSomaHand:
    def __init__(self, num_verts=11, expose_layers=True):
        self.num_verts = num_verts
        self.calls = []
        if expose_layers:
            layer = SimpleNamespace(
                bind_shape=torch.zeros(num_verts, 3),
                bind_pose_world=torch.eye(4).expand(25, 4, 4).clone(),
            )
            self.left = layer
            self.right = layer

    def __call__(
        self,
        poses,
        identity_coeffs,
        hand_type,
        transl=None,
        pose2rot=False,
        global_scale=1.0,
        scale_params=None,
    ):
        assert torch.isfinite(poses).all(), "soma_hand must not receive NaN poses"
        assert torch.isfinite(identity_coeffs).all()
        assert torch.isfinite(global_scale).all()
        if scale_params is not None:
            assert torch.isfinite(scale_params).all()
        bsz = poses.shape[0]
        self.calls.append((hand_type, bsz))
        joints = (
            poses[:, :, :, 0] * global_scale[:, None, None]
            + identity_coeffs[:, :1, None]
        )
        verts = (
            joints[:, : self.num_verts]
            if self.num_verts <= 25
            else torch.zeros(bsz, self.num_verts, 3, device=poses.device)
        )
        if scale_params is not None:
            verts = verts + scale_params[:, :1, None]
        return {"vertices": verts, "joints": joints}


def _make_record(
    *,
    transl,
    poses=None,
    identity_coeffs=None,
    global_scale=1.0,
    scale_params="default",
    K_fullimg=None,
    deferred=True,
    num_verts=11,
):
    if poses is None:
        poses = np.broadcast_to(np.eye(3, dtype=np.float32), (25, 3, 3)).copy()
    if identity_coeffs is None:
        identity_coeffs = np.full((5,), 0.1, dtype=np.float32)
    if scale_params == "default":
        scale_params = np.full((26,), 0.05, dtype=np.float32)
    if K_fullimg is None:
        K_fullimg = np.array(
            [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
    return {
        "pred_vertices": None if deferred else np.zeros((num_verts, 3), np.float32),
        "transl": np.asarray(transl, dtype=np.float32),
        "pred_keypoints_3d": None if deferred else np.zeros((25, 3), np.float32),
        "pred_keypoints_2d": None if deferred else np.zeros((25, 2), np.float32),
        "pred_projection_valid": None if deferred else np.ones((25,), np.bool_),
        "poses": np.asarray(poses, dtype=np.float32),
        "identity_coeffs": np.asarray(identity_coeffs, dtype=np.float32),
        "scale_params": None
        if scale_params is None
        else np.asarray(scale_params, dtype=np.float32),
        "global_scale": float(global_scale),
        "K_fullimg": K_fullimg,
    }


def test_smooth_adaptive_handles_uncovered_nan_transl_and_nan_pose_records(tmp_path):
    image_ids = [f"f{i:03d}" for i in range(6)]
    frame_times = [i / 30.0 for i in range(6)]
    bboxes = {
        fid: {"left": np.array([320.0, 240.0, 200.0], dtype=np.float32)}
        for fid in image_ids
    }

    nan_pose = np.full((25, 3, 3), np.nan, dtype=np.float32)
    results_per_hand = {
        "left": {
            # Covered segment frames:
            "f000": _make_record(transl=[0.0, 0.0, 0.8], deferred=True),
            "f001": _make_record(transl=[0.01, 0.0, 0.8], deferred=True),
            "f002": _make_record(transl=[0.02, 0.0, 0.8], deferred=True),
            # Uncovered: NaN transl, finite poses/shape -> must decode verts/joints, NaN kp2d.
            "f003": _make_record(transl=[np.nan, 0.0, 0.8], deferred=True),
            # Uncovered: NaN poses, finite transl -> must NOT call soma_hand, populate NaNs.
            "f004": _make_record(transl=[0.0, 0.0, 0.8], poses=nan_pose, deferred=True),
            # Uncovered: NaN identity -> also invalid geometry, populate NaNs.
            "f005": _make_record(
                transl=[0.0, 0.0, 0.8],
                identity_coeffs=np.full((5,), np.nan, dtype=np.float32),
                deferred=True,
            ),
        }
    }

    soma_hand = _RowwiseStubSomaHand(num_verts=11)
    smooth_adaptive_hand_results(
        results_per_hand,
        image_ids,
        bboxes,
        frame_times=frame_times,
        soma_hand=soma_hand,
        device="cpu",
        batch_size=16,
    )

    # Segment frames decoded + projected.
    for fid in ("f000", "f001", "f002"):
        r = results_per_hand["left"][fid]
        assert r["pred_vertices"].shape == (11, 3)
        assert np.isfinite(r["pred_vertices"]).all()
        assert r["pred_keypoints_3d"].shape == (25, 3)
        assert r["pred_keypoints_2d"].shape == (25, 2)
        assert r["pred_projection_valid"].shape == (25,)
        assert r["pred_projection_valid"].all()

    # Uncovered NaN-transl frame: geometry decoded (finite), projection NaN + False.
    r_nan_t = results_per_hand["left"]["f003"]
    assert r_nan_t["pred_vertices"].shape == (11, 3)
    assert np.isfinite(r_nan_t["pred_vertices"]).all()
    assert r_nan_t["pred_keypoints_3d"].shape == (25, 3)
    assert np.isfinite(r_nan_t["pred_keypoints_3d"]).all()
    assert r_nan_t["pred_keypoints_2d"].shape == (25, 2)
    assert np.isnan(r_nan_t["pred_keypoints_2d"]).all()
    assert r_nan_t["pred_projection_valid"].shape == (25,)
    assert not r_nan_t["pred_projection_valid"].any()

    # Uncovered NaN-pose & NaN-identity frames: NaN geometry & False mask, never None.
    for fid in ("f004", "f005"):
        r_bad = results_per_hand["left"][fid]
        assert r_bad["pred_vertices"].shape == (11, 3)
        assert r_bad["pred_vertices"].dtype == np.float32
        assert np.isnan(r_bad["pred_vertices"]).all()
        assert r_bad["pred_keypoints_3d"].shape == (25, 3)
        assert np.isnan(r_bad["pred_keypoints_3d"]).all()
        assert r_bad["pred_keypoints_2d"].shape == (25, 2)
        assert np.isnan(r_bad["pred_keypoints_2d"]).all()
        assert r_bad["pred_projection_valid"].shape == (25,)
        assert r_bad["pred_projection_valid"].dtype == np.bool_
        assert not r_bad["pred_projection_valid"].any()

    # Verify save_hand_results_clip succeeds cleanly with zero None values.
    clip_records = []
    for fid in image_ids:
        rec = dict(results_per_hand["left"][fid])
        rec["hand_poses"] = rec["poses"]
        rec["pred_cam_t"] = rec["transl"]
        clip_records.append(rec)
    out_npz = tmp_path / "left_results.npz"
    save_hand_results_clip(out_npz, image_ids, clip_records)
    loaded = np.load(out_npz)
    assert loaded["vertices"].shape == (6, 11, 3)
    assert loaded["joints"].shape == (6, 25, 3)


@pytest.mark.parametrize("expose_layers", [True, False])
def test_smooth_adaptive_all_nan_pose_clip_infers_shapes(expose_layers):
    image_ids = ["f000", "f001"]
    frame_times = [0.0, 1.0 / 30.0]
    bboxes = {
        fid: {"right": np.array([320.0, 240.0, 200.0], dtype=np.float32)}
        for fid in image_ids
    }
    nan_pose = np.full((25, 3, 3), np.nan, dtype=np.float32)
    results_per_hand = {
        "right": {
            "f000": _make_record(
                transl=[0.0, 0.0, 0.8],
                poses=nan_pose,
                scale_params=None,
                deferred=True,
            ),
            "f001": _make_record(
                transl=[0.0, 0.0, 0.8],
                poses=nan_pose,
                scale_params=None,
                deferred=True,
            ),
        }
    }
    soma_hand = _RowwiseStubSomaHand(num_verts=13, expose_layers=expose_layers)
    smooth_adaptive_hand_results(
        results_per_hand,
        image_ids,
        bboxes,
        frame_times=frame_times,
        soma_hand=soma_hand,
        device="cpu",
        batch_size=8,
    )
    for fid in image_ids:
        r = results_per_hand["right"][fid]
        assert r["pred_vertices"].shape == (13, 3)
        assert np.isnan(r["pred_vertices"]).all()
        assert r["pred_keypoints_3d"].shape == (25, 3)
        assert r["pred_keypoints_2d"].shape == (25, 2)
        assert not r["pred_projection_valid"].any()


# ---------------------------------------------------------------------------
# 5. GEP de8e8a86 bit-exact right-hand crop vs full-frame flip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "height, width, bbox",
    [
        # Interior right-side box (small prefix ROI — common egocentric right-hand case).
        (1080, 1920, [1520.3, 612.7, 295.5]),
        # Interior left-side box (large prefix ROI).
        (1080, 1920, [210.4, 480.2, 260.0]),
        # Odd dimensions, centered.
        (481, 643, [321.1, 240.9, 177.25]),
        # Partially outside all four borders.
        (400, 600, [15.5, 20.25, 180.0]),
        (400, 600, [590.2, 390.8, 220.0]),
        (400, 600, [595.0, 5.0, 150.0]),
        # Completely outside image (all 4 directions).
        (400, 600, [-200.0, 200.0, 100.0]),
        (400, 600, [900.0, 200.0, 100.0]),
        (400, 600, [300.0, -200.0, 100.0]),
        (400, 600, [300.0, 700.0, 100.0]),
        # Very large scale larger than the full image.
        (300, 400, [180.5, 150.25, 900.0]),
        # Small zoomed-in box.
        (400, 600, [488.6, 211.4, 33.0]),
    ],
)
def test_fused_right_hand_crop_bit_exact_with_full_frame_flip(height, width, bbox):
    rng = np.random.default_rng(height * 1000 + width)
    img_bgr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    bbx = np.asarray(bbox, dtype=np.float32)
    K = np.array(
        [[810.0, 11.5, width * 0.48], [0.0, 825.0, height * 0.51], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )

    # Reference: materialize full horizontally flipped image, then crop_and_preprocess.
    ref_bbox, ref_K = mirror_full_image_camera_horizontal(bbx, K, width)
    ref_tensor, ref_uint8 = crop_and_preprocess(
        np.ascontiguousarray(img_bgr[:, ::-1]),
        ref_bbox,
    )

    got_uint8, got_bbox, got_K = prepare_right_hand_model_input_uint8(
        img_bgr, bbx, K, calibrated_full_image=True
    )
    direct_uint8 = _crop_mirrored_full_image_uint8(img_bgr, ref_bbox)
    got_tensor, got_bbox_f, got_K_f = prepare_right_hand_model_input(
        img_bgr, bbx, K, calibrated_full_image=True
    )

    assert got_uint8.dtype == np.uint8
    assert got_uint8.shape == (256, 256, 3)
    assert (
        int(np.max(np.abs(got_uint8.astype(np.int16) - ref_uint8.astype(np.int16))))
        == 0
    )
    np.testing.assert_array_equal(direct_uint8, ref_uint8)
    np.testing.assert_array_equal(got_bbox, ref_bbox)
    np.testing.assert_array_equal(got_K, ref_K)
    np.testing.assert_array_equal(got_bbox_f, ref_bbox)
    np.testing.assert_array_equal(got_K_f, ref_K)
    torch.testing.assert_close(got_tensor, ref_tensor, rtol=0, atol=0)

    # Also verify legacy calibrated_full_image=False uint8 path is bit-exact.
    leg_ref_tensor, leg_ref_uint8 = crop_and_preprocess(img_bgr, bbx)
    leg_uint8, _, _ = prepare_right_hand_model_input_uint8(
        img_bgr, bbx, K, calibrated_full_image=False
    )
    leg_tensor, _, _ = prepare_right_hand_model_input(
        img_bgr, bbx, K, calibrated_full_image=False
    )
    np.testing.assert_array_equal(leg_uint8, leg_ref_uint8[:, ::-1])
    torch.testing.assert_close(leg_tensor, leg_ref_tensor.flip(-1), rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 6. mirror_left_poses_to_right bit-exactness on a real BatchedSkinning rig
# ---------------------------------------------------------------------------


def _build_synthetic_soma_hand_pair():
    """Build a paired left/right 25-joint BatchedSkinning rig using py-soma-x."""
    from soma.geometry.batched_skinning import BatchedSkinning
    from soma.geometry.rig_utils import PoseMirror_SOMA

    # 1 wrist (0) + 5 fingers x 4-5 joints = 25 joints (chain tree matching hand topology).
    parent_ids = [0]
    for finger_idx in range(5):
        base = len(parent_ids)
        parent_ids.append(0)  # metacarpal/MCP attached to wrist
        for seg in range(1, 4 if finger_idx == 0 else 5):
            parent_ids.append(base + seg - 1)
    # Trim/pad to exactly 25 joints: 1 + 4 + 5 + 5 + 5 + 5 = 25.
    assert len(parent_ids) == 25

    left_names = ["LeftHand"] + [f"LeftFinger{i:02d}" for i in range(1, 25)]
    right_names = ["RightHand"] + [f"RightFinger{i:02d}" for i in range(1, 25)]

    rng = np.random.default_rng(777)

    def make_layer(side, joint_names):
        # Distinct non-zero bone offsets and non-trivial joint orientations.
        bind_world = torch.eye(4, dtype=torch.float32).repeat(25, 1, 1)
        t_pose_world = torch.eye(4, dtype=torch.float32).repeat(25, 1, 1)
        rots_bind = Rotation.random(25, random_state=rng).as_matrix().astype(np.float32)
        rots_t = Rotation.random(25, random_state=rng).as_matrix().astype(np.float32)
        bind_world[:, :3, :3] = torch.from_numpy(rots_bind)
        t_pose_world[:, :3, :3] = torch.from_numpy(rots_t)
        sign = 1.0 if side == "left" else -1.0
        for j in range(1, 25):
            bind_world[j, :3, 3] = torch.tensor(
                [sign * 0.02 * j, 0.01 * (j % 5), -0.005 * j], dtype=torch.float32
            )
            t_pose_world[j, :3, 3] = bind_world[j, :3, 3]

        skinning_weights = torch.zeros(10, 25, dtype=torch.float32)
        skinning_weights[:, 0] = 1.0
        bind_shape = torch.zeros(10, 3, dtype=torch.float32)
        skinning = BatchedSkinning(
            joint_parent_ids=parent_ids,
            skinning_weights=skinning_weights,
            bind_world_transforms=bind_world,
            bind_shapes=bind_shape,
            joint_orient=t_pose_world,
            mode="torch",
            global_translation_joint_idx=0,
        )

        class _Layer:
            def __init__(self):
                self.batched_skinning = skinning
                self.bind_pose_world = bind_world
                self.t_pose_world = t_pose_world
                self.joint_parent_ids = torch.tensor(parent_ids, dtype=torch.long)
                self.rig_data = {"joint_names": joint_names}
                self.prepare_identity_called = False
                self.pose_called = False

            def prepare_identity(self, *args, **kwargs):
                self.prepare_identity_called = True
                raise AssertionError("prepare_identity must not be called")

            def pose(self, *args, **kwargs):
                self.pose_called = True
                raise AssertionError("pose must not be called")

        return _Layer()

    left_layer = make_layer("left", left_names)
    right_layer = make_layer("right", right_names)
    paired_names = ["Root"] + left_names + right_names
    pose_mirror = PoseMirror_SOMA(paired_names, root_name="Root")
    return left_layer, right_layer, pose_mirror


def test_mirror_left_poses_to_right_bit_exact_without_prepare_identity():
    from soma.geometry.rig_utils import (
        joint_world_to_local,
        precompute_joint_orient,
        remove_joint_orient_local,
    )

    left_layer, right_layer, pose_mirror = _build_synthetic_soma_hand_pair()
    rng = np.random.default_rng(888)
    bsz = 11
    poses = torch.from_numpy(
        Rotation.random(bsz * 25, random_state=rng)
        .as_matrix()
        .astype(np.float32)
        .reshape(bsz, 25, 3, 3)
    )
    transl = torch.from_numpy(rng.normal(size=(bsz, 3)).astype(np.float32))

    # Simulate a previously cached batched rebind on left_layer with a DIFFERENT
    # batch size (B=4 != 11) and scaled bone lengths, proving mirror_left_poses_to_right
    # is independent of mutable cached state on left_layer.batched_skinning!
    scaled_bind = left_layer.bind_pose_world.unsqueeze(0).expand(4, -1, -1, -1).clone()
    scaled_bind[..., :3, 3] *= 1.37
    left_layer.batched_skinning.rebind(
        scaled_bind, torch.zeros(4, 10, 3, dtype=torch.float32)
    )

    got_poses, got_transl = mirror_left_poses_to_right(
        left_layer, right_layer, poses, transl, pose_mirror=pose_mirror
    )
    assert not left_layer.prepare_identity_called
    assert not left_layer.pose_called

    # Reference: run full forward_kinematics with non-zero bone lengths + PoseMirror_SOMA.
    left_layer.batched_skinning.rebind(
        left_layer.bind_pose_world, torch.zeros(10, 3, dtype=torch.float32)
    )
    left_transforms = left_layer.batched_skinning.forward_kinematics(
        local_rotations=poses,
        global_translation=transl,
        absolute_pose=False,
    )
    paired = torch.eye(4, dtype=torch.float32).expand(bsz, 51, 4, 4).clone()
    paired[:, 1:26] = left_transforms
    right_transforms = pose_mirror(paired)[:, 26:]
    right_local = joint_world_to_local(right_transforms, right_layer.joint_parent_ids)
    ref_transl = right_transforms[:, 0, :3, 3].clone()
    orient, orient_parent_T = precompute_joint_orient(
        right_layer.t_pose_world, right_layer.joint_parent_ids
    )
    ref_poses = remove_joint_orient_local(
        right_local[:, :, :3, :3], orient, orient_parent_T
    )

    torch.testing.assert_close(got_poses, ref_poses, rtol=0, atol=0)
    torch.testing.assert_close(got_transl, ref_transl, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 7. defer_geometry=True contract: EgoHand.forward_step_decode, SomaBatcher, Predictor
# ---------------------------------------------------------------------------


def test_egohand_forward_step_decode_guards_none_pred_vertices():
    model = EgoHand.__new__(EgoHand)
    torch.nn.Module.__init__(model)
    model.camera_mode = "sam3db_perspective"
    model.camera_depth_mode = "s"
    model.camera_log_value_bounds = (-10.0, 10.0)
    model.use_kp2d_translation = False
    model.kp2d_min_depth = 1e-4
    model.focal_length = 5000.0
    model.image_size = 256

    bsz = 2
    K = torch.tensor(
        [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
    ).expand(bsz, 3, 3)
    joints = torch.zeros(bsz, 25, 3)
    verts = torch.ones(bsz, 7, 3)

    def make_head():
        return {
            "output": {},
            "pred_cam": torch.tensor([[1.0, 0.1, -0.2], [0.8, -0.1, 0.3]]),
            "direct_kp2d_output": None,
            "batch_size": bsz,
            "device": torch.device("cpu"),
            "train": False,
            "un_rotate": True,
            "aug_rot": torch.tensor([15.0, -30.0]),
            "is_full_perspective": True,
            "img_wh": torch.tensor([[640.0, 480.0], [640.0, 480.0]]),
            "box_center": torch.tensor([[320.0, 240.0], [300.0, 220.0]]),
            "box_size": torch.tensor([200.0, 180.0]),
            "focal": torch.tensor([500.0, 500.0]),
            "K_fullimg": K.clone(),
        }

    out_none = model.forward_step_decode(make_head(), joints.clone(), None)
    out_real = model.forward_step_decode(make_head(), joints.clone(), verts.clone())

    assert out_none["pred_vertices"] is None
    assert out_real["pred_vertices"].shape == (bsz, 7, 3)
    torch.testing.assert_close(
        out_none["pred_cam_t"], out_real["pred_cam_t"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        out_none["pred_keypoints_2d"], out_real["pred_keypoints_2d"], rtol=0, atol=0
    )


class _DeferContractModel:
    def __init__(self, *, camera_mode="sam3db_perspective", use_kp2d_translation=False):
        self.camera_mode = camera_mode
        self.use_kp2d_translation = use_kp2d_translation
        self.kp2d_min_depth = 1e-4
        self.soma_hand = _TrackingSomaHand()

    def forward_step_head(self, batch, train=False):
        value = batch["img"][:, 0, 0, 0]
        bsz = value.shape[0]
        # Deterministic proper rotations from axis-angle so smoothing is well-posed.
        angles = value.cpu().numpy() * 0.05
        mats = np.stack(
            [
                np.broadcast_to(
                    Rotation.from_rotvec([a, -0.5 * a, 0.25 * a])
                    .as_matrix()
                    .astype(np.float32),
                    (25, 3, 3),
                ).copy()
                for a in angles
            ],
            axis=0,
        )
        poses = torch.from_numpy(mats).to(value.device)
        scale_params = torch.stack(
            [1.0 + 0.01 * value, 0.02 * value, -0.01 * value], dim=1
        ).float()
        identity = torch.stack([0.05 * value] * 5, dim=1).float()
        params = {
            "wrist_orient": poses[:, :1].clone(),
            "hand_pose": poses[:, 1:].clone(),
            "identity_coeffs": identity,
            "scale_params": scale_params,
        }
        pred_cam = torch.stack(
            [torch.full_like(value, 1.2), 0.01 * value, -0.01 * value], dim=1
        ).float()
        cam_t = torch.stack(
            [0.02 * value, -0.01 * value, 0.8 + 0.01 * value], dim=1
        ).float()
        return {
            "batch_size": bsz,
            "soma_inputs": {
                "poses": poses.clone(),
                "identity_coeffs": identity.clone(),
                "global_scale": scale_params[:, 0].clone(),
                "scale_params": scale_params[:, 1:].clone(),
            },
            "params": params,
            "pred_cam": pred_cam,
            "cam_t": cam_t,
        }

    def forward_step(self, batch, train=False):
        head = self.forward_step_head(batch, train=train)
        out = self.soma_hand(hand_type="left", pose2rot=False, **head["soma_inputs"])
        return self.forward_step_decode(head, out["joints"], out["vertices"])

    def forward_step_decode(self, head, joints, vertices):
        bsz = head["batch_size"]
        cam_t = head["cam_t"]
        if self.use_kp2d_translation:
            # Depend on FK joints to verify real FK joints were provided!
            cam_t = cam_t + joints[:, 0] * 0.1
        kp2d = joints[..., :2] * 0.01
        valid = torch.ones(bsz, 25, dtype=torch.bool)
        return {
            "pred_vertices": vertices,
            "pred_keypoints_3d": joints,
            "pred_cam": head["pred_cam"],
            "pred_cam_t": cam_t,
            "pred_keypoints_2d": kp2d,
            "pred_projection_valid": valid,
            "pred_hand_params": head["params"],
        }


class _TrackingSomaLayer:
    def __init__(self, side):
        self.side = side
        self.prepare_calls = []
        self.pose_calls = []
        self.bind_shape = torch.zeros(7, 3)
        self.bind_pose_world = torch.eye(4).expand(25, 4, 4).clone()
        self._cached_gs = None

    def prepare_identity(
        self,
        identity_coeffs,
        scale_params=None,
        repose_to_bind_pose=True,
        global_scale=1.0,
    ):
        self.prepare_calls.append(
            {
                "rows": identity_coeffs.shape[0],
                "repose_to_bind_pose": repose_to_bind_pose,
            }
        )
        self._cached_id = identity_coeffs
        self._cached_gs = global_scale

    def pose(
        self,
        poses,
        pose2rot=True,
        apply_correctives=False,
        absolute_pose=False,
        global_translation=None,
        fk_only=False,
    ):
        self.pose_calls.append(
            {
                "rows": poses.shape[0],
                "apply_correctives": apply_correctives,
                "fk_only": fk_only,
            }
        )
        joints = (
            poses[:, :, :, 0] * self._cached_gs[:, None, None]
            + self._cached_id[:, :1, None]
        )
        return {"joints": joints}


class _TrackingSomaHand:
    def __init__(self):
        self.left = _TrackingSomaLayer("left")
        self.right = _TrackingSomaLayer("right")
        self.forward_calls = []

    def __call__(
        self,
        poses,
        identity_coeffs,
        hand_type,
        transl=None,
        pose2rot=False,
        global_scale=1.0,
        scale_params=None,
    ):
        self.forward_calls.append((hand_type, poses.shape[0]))
        joints = (
            poses[:, :, :, 0] * global_scale[:, None, None]
            + identity_coeffs[:, :1, None]
        )
        verts = joints[:, :7] + (
            scale_params[:, :1, None] if scale_params is not None else 0.0
        )
        return {"joints": joints, "vertices": verts}


def _make_batch_inputs(hands):
    K = np.array(
        [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    return [
        {
            "image_id": f"f{i // 2:03d}",
            "real_hand_side": hand,
            "crop_tensor": torch.full((3, 8, 8), float(i + 1)),
            "model_bbx_xys": np.array([320.0, 240.0, 150.0], np.float32),
            "model_K": K.copy(),
            "model_img_size": np.array([640.0, 480.0], np.float32),
            "output_bbx_xys": np.array([320.0, 240.0, 150.0], np.float32),
            "output_K": K.copy(),
        }
        for i, hand in enumerate(hands)
    ]


@pytest.mark.parametrize("group_rows", [0, 6])
@pytest.mark.parametrize("camera_mode", ["sam3db_perspective", "weak_perspective"])
def test_soma_batcher_defer_geometry_no_kp2d(monkeypatch, group_rows, camera_mode):
    mirror_pose_calls = []

    def _fake_mirror_poses(left_layer, right_layer, poses, transl, *, pose_mirror=None):
        mirror_pose_calls.append(poses.shape[0])
        return poses.clone(), transl * torch.tensor([-1.0, 1.0, 1.0])

    monkeypatch.setattr(
        "inference.pipeline.soma_batching.mirror_left_poses_to_right",
        _fake_mirror_poses,
    )

    predictor = EgoHandPredictor.__new__(EgoHandPredictor)
    predictor.batch_size = 3
    predictor.device = "cpu"
    predictor.dtype = torch.float32
    predictor.model = _DeferContractModel(
        camera_mode=camera_mode, use_kp2d_translation=False
    )
    predictor._pose_mirror = None
    predictor.soma_batch_size = group_rows

    hands = ["left", "right", "left", "left", "left", "right", "right"]
    batcher = SomaBatcher(predictor, group_rows=group_rows, defer_geometry=True)
    for batch_hand_data, staged in predictor._batch_source(_make_batch_inputs(hands)):
        batch = predictor._assemble_batch(batch_hand_data, staged)
        head = predictor.model.forward_step_head(batch, train=False)
        batch.pop("img")
        batcher.add(batch, batch_hand_data, head)
    preds = batcher.finish()

    # Zero SOMA forward/FK calls!
    assert batcher.left_calls == 0
    assert predictor.model.soma_hand.forward_calls == []
    assert predictor.model.soma_hand.left.prepare_calls == []
    # Right poses mirrored WITHOUT padding to group_rows!
    assert sum(mirror_pose_calls) == 3
    if group_rows > 0:
        assert mirror_pose_calls == [3]

    assert len(preds) == len(hands)
    for p in preds:
        assert p["pred_vertices"] is None
        assert p["pred_keypoints_3d"] is None
        assert p["pred_keypoints_2d"] is None
        assert p["pred_projection_valid"] is None
        assert p["poses"].shape == (25, 3, 3)
        assert p["transl"].shape == (3,)
        assert np.isfinite(p["transl"]).all()

    if camera_mode == "weak_perspective":
        # Verify pred_cam_t was still converted via compute_transl_full_cam for left hand.
        K_t = torch.from_numpy(preds[0]["K_fullimg"]).unsqueeze(0).float()
        bbx_t = torch.tensor([[320.0, 240.0, 150.0]], dtype=torch.float32)
        pred_cam_0 = torch.tensor([[1.2, 0.01, -0.01]], dtype=torch.float32)
        expected_t = compute_transl_full_cam(pred_cam_0, bbx_t, K_t)[0].numpy()
        np.testing.assert_allclose(preds[0]["transl"], expected_t, rtol=1e-6, atol=1e-6)


def test_soma_batcher_defer_geometry_with_kp2d_uses_fk_only(monkeypatch):
    def _fake_mirror_poses(left_layer, right_layer, poses, transl, *, pose_mirror=None):
        return poses.clone(), transl * torch.tensor([-1.0, 1.0, 1.0])

    monkeypatch.setattr(
        "inference.pipeline.soma_batching.mirror_left_poses_to_right",
        _fake_mirror_poses,
    )

    predictor = EgoHandPredictor.__new__(EgoHandPredictor)
    predictor.batch_size = 2
    predictor.device = "cpu"
    predictor.dtype = torch.float32
    predictor.model = _DeferContractModel(
        camera_mode="sam3db_perspective", use_kp2d_translation=True
    )
    predictor._pose_mirror = None
    predictor.soma_batch_size = 4

    hands = ["left", "right", "left", "right"]
    batcher = SomaBatcher(predictor, group_rows=4, defer_geometry=True)
    for batch_hand_data, staged in predictor._batch_source(_make_batch_inputs(hands)):
        batch = predictor._assemble_batch(batch_hand_data, staged)
        head = predictor.model.forward_step_head(batch, train=False)
        batch.pop("img")
        batcher.add(batch, batch_hand_data, head)
    preds = batcher.finish()

    # LBS soma_hand() was never called; left_layer ran prepare_identity(repose=False)
    # + pose(apply_correctives=False, fk_only=True) exactly once for 4 rows.
    assert predictor.model.soma_hand.forward_calls == []
    assert predictor.model.soma_hand.left.prepare_calls == [
        {"rows": 4, "repose_to_bind_pose": False}
    ]
    assert predictor.model.soma_hand.left.pose_calls == [
        {"rows": 4, "apply_correctives": False, "fk_only": True}
    ]
    assert batcher.left_calls == 1
    assert len(preds) == 4
    for p in preds:
        assert p["pred_vertices"] is None
        assert p["pred_keypoints_3d"] is None
        assert p["pred_keypoints_2d"] is None
        assert p["pred_projection_valid"] is None


def test_predictor_run_single_pass_smooth_perspective_skips_duplicate_projection(
    monkeypatch,
):
    def _fake_mirror_poses(left_layer, right_layer, poses, transl, *, pose_mirror=None):
        return poses.clone(), transl * torch.tensor([-1.0, 1.0, 1.0])

    def _fake_mirror_full(
        model,
        poses,
        transl,
        identity_coeffs,
        global_scale,
        K_fullimg,
        bbx_xys,
        scale_params=None,
        pose_mirror=None,
    ):
        r_poses, r_transl = _fake_mirror_poses(
            model.soma_hand.left, model.soma_hand.right, poses, transl
        )
        out = model.soma_hand(
            poses=r_poses,
            identity_coeffs=identity_coeffs,
            hand_type="right",
            transl=None,
            pose2rot=False,
            global_scale=global_scale,
            scale_params=scale_params,
        )
        return {
            "pred_vertices": out["vertices"],
            "transl": r_transl,
            "pred_keypoints_3d": out["joints"],
            "pred_keypoints_2d": torch.zeros(poses.shape[0], 25, 2),
            "pred_projection_valid": torch.ones(poses.shape[0], 25, dtype=torch.bool),
            "poses": r_poses,
        }

    monkeypatch.setattr(
        "inference.pipeline.soma_batching.mirror_left_poses_to_right",
        _fake_mirror_poses,
    )
    monkeypatch.setattr(
        "inference.pipeline.soma_batching.mirror_left_prediction_to_right",
        _fake_mirror_full,
    )
    monkeypatch.setattr(
        "inference.pipeline.predictor.mirror_left_prediction_to_right",
        _fake_mirror_full,
    )

    inner_camera = load_camera_calibration(
        {
            "model": "PINHOLE",
            "image_width": 640,
            "image_height": 480,
            "camera_matrix": {
                "matrix_3x3": [
                    [500.0, 0.0, 320.0],
                    [0.0, 500.0, 240.0],
                    [0.0, 0.0, 1.0],
                ]
            },
            "distortion_coefficients": [],
        }
    )

    class _CountingCamera:
        def __init__(self, inner):
            self._inner = inner
            self.K = inner.K
            self.width = inner.width
            self.height = inner.height
            self.model_name = inner.model_name
            self.project_calls = 0

        def project(self, rays):
            self.project_calls += 1
            return self._inner.project(rays)

        def unproject(self, pixels):
            return self._inner.unproject(pixels)

    rng = np.random.default_rng(11)
    n_frames = 6
    image_ids = [f"f{i:03d}" for i in range(n_frames)]
    images = [rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in image_ids]
    bboxes = {
        fid: {
            "left": np.array([220.0 + i, 240.0, 160.0], dtype=np.float32),
            "right": np.array([420.0 - i, 240.0, 160.0], dtype=np.float32),
        }
        for i, fid in enumerate(image_ids)
    }
    frame_times = {fid: i / 30.0 for i, fid in enumerate(image_ids)}

    cam_single = _CountingCamera(inner_camera)
    predictor = EgoHandPredictor.__new__(EgoHandPredictor)
    predictor.batch_size = 2
    predictor.soma_batch_size = 8
    predictor.device = "cpu"
    predictor.dtype = torch.float32
    predictor.smooth = True
    predictor.perf_reporter = None
    predictor.model = _DeferContractModel(
        camera_mode="sam3db_perspective", use_kp2d_translation=False
    )
    predictor._pose_mirror = None
    predictor._use_perspective_cropping = True
    predictor._model_wrist_orients = {"left": np.eye(3), "right": np.eye(3)}
    predictor.stream_crops = False

    got = predictor.run(
        images,
        image_ids,
        {k: dict(v) for k, v in bboxes.items()},
        ["left", "right"],
        intrinsics_per_image=dict.fromkeys(image_ids, cam_single),
        frame_times=frame_times,
    )

    # Single-pass SOMA: soma_hand ran ONLY in smooth_adaptive_hand_results, with
    # batch_size = max(2, 8) = 8 -> 1 call per hand of size 6 (not B=2 -> 3 calls!).
    assert predictor.model.soma_hand.forward_calls == [("left", 6), ("right", 6)]

    # Verify duplicate per-frame projection in postprocess_results was SKIPPED:
    # each perspective_crop calls camera.project? Let's check postprocess_results alone!
    cam_post = _CountingCamera(inner_camera)
    predictor.postprocess_results(
        {h: {fid: dict(r) for fid, r in d.items()} for h, d in got.items()},
        image_ids,
        {k: dict(v) for k, v in bboxes.items()},
        frame_times=frame_times,
        intrinsics_per_image=dict.fromkeys(image_ids, cam_post),
    )
    # 1 batched camera.project call per hand inside smooth_adaptive_hand_results,
    # 0 duplicate calls after smoothing!
    assert cam_post.project_calls == 2

    # Compare against defer_smoothing=True + postprocess_results (two-pass reference).
    ref_predictor = EgoHandPredictor.__new__(EgoHandPredictor)
    ref_predictor.batch_size = 2
    ref_predictor.soma_batch_size = 8
    ref_predictor.device = "cpu"
    ref_predictor.dtype = torch.float32
    ref_predictor.smooth = True
    ref_predictor.perf_reporter = None
    ref_predictor.model = _DeferContractModel(
        camera_mode="sam3db_perspective", use_kp2d_translation=False
    )
    ref_predictor._pose_mirror = None
    ref_predictor._use_perspective_cropping = True
    ref_predictor._model_wrist_orients = {"left": np.eye(3), "right": np.eye(3)}
    ref_predictor.stream_crops = False

    ref = ref_predictor.run(
        images,
        image_ids,
        {k: dict(v) for k, v in bboxes.items()},
        ["left", "right"],
        intrinsics_per_image=dict.fromkeys(image_ids, inner_camera),
        defer_smoothing=True,
    )
    ref_predictor.postprocess_results(
        ref,
        image_ids,
        {k: dict(v) for k, v in bboxes.items()},
        frame_times=frame_times,
        intrinsics_per_image=dict.fromkeys(image_ids, inner_camera),
    )

    for hand in ("left", "right"):
        for fid in image_ids:
            for key in (
                "pred_vertices",
                "pred_keypoints_3d",
                "pred_keypoints_2d",
                "pred_projection_valid",
                "poses",
                "transl",
            ):
                np.testing.assert_allclose(
                    got[hand][fid][key],
                    ref[hand][fid][key],
                    rtol=0,
                    atol=1e-6,
                    equal_nan=True,
                )


def test_postprocess_vectorized_source_projection_runs_when_needed():
    inner_camera = load_camera_calibration(
        {
            "model": "KB4",
            "image_width": 640,
            "image_height": 480,
            "camera_matrix": {
                "matrix_3x3": [
                    [400.0, 0.0, 320.0],
                    [0.0, 400.0, 240.0],
                    [0.0, 0.0, 1.0],
                ]
            },
            "distortion_coefficients": [-0.02, 0.004, -0.001, 0.0001],
        }
    )
    K_pinhole = np.array(
        [[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    image_ids = [f"f{i:03d}" for i in range(5)]
    frame_times = {fid: i / 30.0 for i, fid in enumerate(image_ids)}
    bboxes = {
        fid: {"left": np.array([320.0, 240.0, 180.0], dtype=np.float32)}
        for fid in image_ids
    }

    # Case A: smooth=False + _use_perspective_cropping=True -> vectorized projection runs once.
    spy_a = _SpyCamera(inner_camera)
    predictor_a = EgoHandPredictor.__new__(EgoHandPredictor)
    predictor_a.batch_size = 2
    predictor_a.soma_batch_size = 0
    predictor_a.device = "cpu"
    predictor_a.smooth = False
    predictor_a.perf_reporter = None
    predictor_a.model = SimpleNamespace(kp2d_min_depth=1e-4)
    predictor_a._use_perspective_cropping = True

    res_a = {
        "left": {
            fid: _make_record(transl=[0.01 * i, 0.0, 0.7], deferred=False)
            for i, fid in enumerate(image_ids)
        }
    }
    predictor_a.postprocess_results(
        res_a,
        image_ids,
        {k: dict(v) for k, v in bboxes.items()},
        intrinsics_per_image=dict.fromkeys(image_ids, spy_a),
    )
    assert spy_a.call_sizes == [5 * 25]
    for fid in image_ids:
        assert res_a["left"][fid]["K_fullimg"] is None
        assert res_a["left"][fid]["pred_projection_valid"].all()

    # Case B: smooth=True + source_cameras_per_image != None -> smoothing runs
    # through pinhole K, then source camera projection runs once for all 5 frames!
    spy_b = _SpyCamera(inner_camera)
    predictor_b = EgoHandPredictor.__new__(EgoHandPredictor)
    predictor_b.batch_size = 2
    predictor_b.soma_batch_size = 8
    predictor_b.device = "cpu"
    predictor_b.smooth = True
    predictor_b.perf_reporter = None
    predictor_b.model = SimpleNamespace(
        kp2d_min_depth=1e-4, soma_hand=_RowwiseStubSomaHand(num_verts=11)
    )
    predictor_b._use_perspective_cropping = False

    res_b = {
        "left": {
            fid: _make_record(
                transl=[0.01 * i, 0.0, 0.7], K_fullimg=K_pinhole, deferred=True
            )
            for i, fid in enumerate(image_ids)
        }
    }
    predictor_b.postprocess_results(
        res_b,
        image_ids,
        {k: dict(v) for k, v in bboxes.items()},
        frame_times=frame_times,
        intrinsics_per_image=dict.fromkeys(image_ids, K_pinhole),
        source_cameras_per_image=dict.fromkeys(image_ids, spy_b),
    )
    # 5 bbox-conversion calls (17x17=289 rays each) + 1 batched joint projection (5*25=125 rays).
    assert spy_b.call_sizes[-1] == 5 * 25
    assert spy_b.call_sizes.count(5 * 25) == 1
    for fid in image_ids:
        assert res_b["left"][fid]["K_fullimg"] is None
        assert res_b["left"][fid]["pred_projection_valid"].all()


def test_predictor_run_smooth_with_soma_batch_size_zero_still_defers_geometry(
    monkeypatch,
):
    def _fake_mirror_poses(left_layer, right_layer, poses, transl, *, pose_mirror=None):
        return poses.clone(), transl * torch.tensor([-1.0, 1.0, 1.0])

    monkeypatch.setattr(
        "inference.pipeline.soma_batching.mirror_left_poses_to_right",
        _fake_mirror_poses,
    )
    K = np.array(
        [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    rng = np.random.default_rng(19)
    image_ids = [f"f{i:03d}" for i in range(4)]
    images = [rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in image_ids]
    bboxes = {
        fid: {
            "left": np.array([220.0, 240.0, 160.0], dtype=np.float32),
            "right": np.array([420.0, 240.0, 160.0], dtype=np.float32),
        }
        for fid in image_ids
    }
    frame_times = {fid: i / 30.0 for i, fid in enumerate(image_ids)}

    predictor = EgoHandPredictor.__new__(EgoHandPredictor)
    predictor.batch_size = 2
    predictor.soma_batch_size = 0
    predictor.device = "cpu"
    predictor.dtype = torch.float32
    predictor.smooth = True
    predictor.perf_reporter = None
    predictor.model = _DeferContractModel(
        camera_mode="sam3db_perspective", use_kp2d_translation=False
    )
    predictor._pose_mirror = None
    predictor._use_perspective_cropping = False
    predictor._model_wrist_orients = None
    predictor.stream_crops = False

    out = predictor.run(
        images,
        image_ids,
        bboxes,
        ["left", "right"],
        intrinsics_per_image=dict.fromkeys(image_ids, K),
        frame_times=frame_times,
    )
    # Only smoothing pass called soma_hand (with batch_size=2 -> two 2-row calls per hand).
    assert predictor.model.soma_hand.forward_calls == [
        ("left", 2),
        ("left", 2),
        ("right", 2),
        ("right", 2),
    ]
    for hand in ("left", "right"):
        for fid in image_ids:
            assert out[hand][fid]["pred_vertices"].shape == (7, 3)
            assert out[hand][fid]["pred_keypoints_2d"].shape == (25, 2)


def test_soma_decode_and_batcher_disable_torchscript_optimized_execution():
    """SOMA decode & SomaBatcher must disable TorchScript's thread-local
    profiling optimizer during MHR calls and restore caller state after."""
    observed = []

    class _CheckingSomaHand:
        def __call__(self, *, poses, identity_coeffs, hand_type, **kwargs):
            observed.append(
                ("decode", hand_type, torch._C._get_graph_executor_optimize())
            )
            n = poses.shape[0]
            return {
                "vertices": torch.zeros((n, 7, 3), dtype=torch.float32),
                "joints": torch.zeros((n, 25, 3), dtype=torch.float32),
            }

    records = [
        {
            "poses": np.broadcast_to(np.eye(3, dtype=np.float32), (25, 3, 3)).copy(),
            "identity_coeffs": np.zeros(5, dtype=np.float32),
            "global_scale": np.array(1.0, dtype=np.float32),
            "scale_params": np.zeros(26, dtype=np.float32),
            "pred_vertices": None,
            "pred_keypoints_3d": None,
        }
        for _ in range(3)
    ]
    with torch.jit.optimized_execution(True):
        assert torch._C._get_graph_executor_optimize() is True
        _decode_soma_batches(records, "left", _CheckingSomaHand(), "cpu", 4)
        assert torch._C._get_graph_executor_optimize() is True

    assert observed == [("decode", "left", False)]

    # Verify SomaBatcher._flush_left disables optimized_execution during
    # prepare_identity/pose (defer_geometry=True, use_kp2d_translation=True).
    batcher_observed = []

    class _CheckingLeftLayer:
        def prepare_identity(self, *args, **kwargs):
            batcher_observed.append(
                ("prepare_identity", torch._C._get_graph_executor_optimize())
            )

        def pose(self, poses, *args, **kwargs):
            batcher_observed.append(("pose", torch._C._get_graph_executor_optimize()))
            return {
                "joints": torch.zeros(
                    (poses.shape[0], poses.shape[1], 3), dtype=torch.float32
                )
            }

    model = _DeferContractModel(
        camera_mode="sam3db_perspective", use_kp2d_translation=True
    )
    model.soma_hand.left = _CheckingLeftLayer()
    predictor = EgoHandPredictor.__new__(EgoHandPredictor)
    predictor.batch_size = 2
    predictor.soma_batch_size = 0
    predictor.device = "cpu"
    predictor.dtype = torch.float32
    predictor.model = model
    predictor._pose_mirror = None

    batcher = SomaBatcher(predictor, group_rows=0, defer_geometry=True)
    batch = {
        "bbx_xys": torch.tensor([[100.0, 100.0, 80.0]], dtype=torch.float32),
        "K_fullimg": torch.eye(3, dtype=torch.float32).unsqueeze(0),
        "img_size": torch.tensor([[256.0, 256.0]], dtype=torch.float32),
    }
    hand_data = [
        {
            "image_id": "000000",
            "real_hand_side": "left",
            "output_K": np.eye(3, dtype=np.float32),
        }
    ]
    head = model.forward_step_head(
        {"img": torch.zeros((1, 3, 256, 256), dtype=torch.float32), **batch},
        train=False,
    )
    with torch.jit.optimized_execution(True):
        batcher.add(batch, hand_data, head)
        batcher.finish()
        assert torch._C._get_graph_executor_optimize() is True

    assert batcher_observed == [("prepare_identity", False), ("pose", False)]


def test_project_batch_rational_polynomial_matches_per_frame_across_256_threshold():
    """Grouped projection (>=256 rays -> Warp CPU kernel) matches per-frame (<256 -> OpenCV).

    Covers interior points, nonzero thin-prism/tilt terms, points straddling a
    finite RATIONAL_POLYNOMIAL valid projection-domain boundary, rear-facing
    points, and non-finite inputs.
    """
    from inference.camera.camera_models import (
        _CPU_KERNEL_MIN_RAYS,
        load_camera_calibration,
    )
    from inference.postprocessing.adaptive_smoothing import (
        _project_batch_to_crop_frame,
        _project_to_crop_frame,
    )

    camera = load_camera_calibration(
        {
            "model": "RATIONAL_POLYNOMIAL",
            "image_width": 1920,
            "image_height": 1456,
            "camera_matrix": {
                "matrix_3x3": [
                    [900.0, 0.0, 960.0],
                    [0.0, 900.0, 728.0],
                    [0.0, 0.0, 1.0],
                ]
            },
            # Chosen to exercise a finite physical branch boundary (_max_radius_squared
            # ~ 1.43) plus nonzero thin-prism (s1..s4) and sensor-tilt (tau_x, tau_y).
            "distortion_coefficients": [
                -0.25,
                0.04,
                0.0005,
                -0.0004,
                -0.01,
                0.10,
                -0.02,
                0.005,
                0.0008,
                -0.0002,
                -0.0006,
                0.00015,
                0.015,
                -0.012,
            ],
        }
    )
    assert np.isfinite(camera._max_radius_squared), "expected finite branch boundary"

    # 16 frames x 25 joints = 400 rays (> _CPU_KERNEL_MIN_RAYS=256 grouped,
    # whereas each per-frame call has only 25 rays < 256).
    n_frames, n_joints = 16, 25
    assert n_joints < _CPU_KERNEL_MIN_RAYS < n_frames * n_joints

    rng = np.random.default_rng(2026)
    joints = rng.normal(scale=0.08, size=(n_frames, n_joints, 3))
    trans = np.tile(np.array([0.0, 0.0, 0.65], dtype=np.float64), (n_frames, 1))
    bboxes = np.tile(np.array([960.0, 728.0, 320.0], dtype=np.float64), (n_frames, 1))

    # Exercise domain boundary (just inside vs just outside), rear-facing, and NaN rays.
    max_r = float(np.sqrt(camera._max_radius_squared))
    for k, scale in enumerate((0.92, 0.995, 1.005, 1.35)):
        joints[0, k] = np.array([scale * max_r * 0.65, 0.0, 0.0])
    joints[1, 0] = np.array([0.0, 0.0, -0.70])  # behind camera (z <= 0)
    joints[1, 1] = np.array([float("nan"), 0.0, 0.0])  # non-finite

    cameras = [camera] * n_frames
    grouped_kp2d, grouped_valid = _project_batch_to_crop_frame(
        joints, trans, cameras, bboxes
    )

    assert grouped_valid[0, :2].all(), "interior/near-boundary rays must be valid"
    assert (~grouped_valid[0, 2:4]).all(), "outside-domain rays must be rejected"
    assert not grouped_valid[1, 0] and not grouped_valid[1, 1]

    for i in range(n_frames):
        ref_kp2d, ref_valid = _project_to_crop_frame(
            joints[i], trans[i], camera, bboxes[i]
        )
        assert np.array_equal(grouped_valid[i], ref_valid), f"mask mismatch frame {i}"
        if ref_valid.any():
            np.testing.assert_allclose(
                grouped_kp2d[i][ref_valid],
                ref_kp2d[ref_valid],
                atol=1e-11,
                rtol=1e-11,
            )
        assert np.isnan(grouped_kp2d[i][~grouped_valid[i]]).all()


def test_torch_project_so3_out_of_convergence_ball_uses_svd():
    """Matrices outside Newton-Schulz's convergence ball (e.g. diag(2,2,1)) return nearest SO(3)."""
    from inference.postprocessing.adaptive_smoothing import _torch_project_so3

    mat = torch.diag(torch.tensor([2.0, 2.0, 1.0], dtype=torch.float64)).unsqueeze(0)
    proj = _torch_project_so3(mat)[0]
    np.testing.assert_allclose(proj.numpy(), np.eye(3), atol=1e-12)
