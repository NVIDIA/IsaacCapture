# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""CPU unit tests for fisheye_crop_cuda and PyAV chunked/seekable video streaming."""

from __future__ import annotations

import shutil
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from inference.camera.camera_models import (
    create_perspective_remap,
    load_camera_calibration,
)
from inference.camera.fisheye_crop_cuda import (
    compute_perspective_crop_params_batch,
    crop_chunk_gpu,
    fisheye_unproject_torch,
    supports_gpu_perspective_crop,
)
from inference.camera.perspective_crop import perspective_crop
from inference.media import _pyav_video as pyav_video
from inference.media._pyav_video import SeekablePyAVFrames, iter_video_chunks_pyav
from inference.preprocessing.mirroring import mirror_full_image_camera_horizontal

# Synthetic 1920x1456 FISHEYE624 calibration for unit testing.
_SYNTHETIC_FISHEYE624 = {
    "model": "FISHEYE624",
    "image_width": 1920,
    "image_height": 1456,
    "camera_matrix": {
        "matrix_3x3": [
            [880.0, 0.0, 960.0],
            [0.0, 879.5, 728.0],
            [0.0, 0.0, 1.0],
        ]
    },
    "distortion_coefficients": [
        -0.06,
        0.04,
        -0.018,
        0.008,
        -0.0025,
        0.0004,
        -0.0005,
        0.0003,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
}

# Synthetic FISHEYE624 with non-zero thin-prism coefficients s0..s3 as well as p0, p1.
_PRISM_FISHEYE624 = {
    "model": "FISHEYE624",
    "image_width": 1920,
    "image_height": 1456,
    "camera_matrix": {
        "matrix_3x3": [
            [880.0, 0.0, 960.0],
            [0.0, 879.5, 728.0],
            [0.0, 0.0, 1.0],
        ]
    },
    "distortion_coefficients": [
        -0.06,
        0.04,
        -0.018,
        0.008,
        -0.0025,
        0.0004,
        -0.0005,
        0.0003,
        0.00042,
        -0.00018,
        -0.00031,
        0.00015,
    ],
}

_KB4_CAMERA = {
    "model": "KB4",
    "image_width": 1920,
    "image_height": 1456,
    "camera_matrix": {
        "matrix_3x3": [
            [720.5, 0.0, 960.0],
            [0.0, 720.2, 728.0],
            [0.0, 0.0, 1.0],
        ]
    },
    "distortion_coefficients": [-0.041, 0.012, -0.004, 0.0008],
}

_PINHOLE_1920X1456 = {
    "model": "PINHOLE",
    "image_width": 1920,
    "image_height": 1456,
    "camera_matrix": {
        "matrix_3x3": [
            [880.0, 0.0, 960.0],
            [0.0, 879.5, 728.0],
            [0.0, 0.0, 1.0],
        ]
    },
    "distortion_coefficients": [],
}

_RATIONAL_CAMERA = {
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
    "distortion_coefficients": [
        -0.08,
        0.02,
        0.0002,
        -0.0003,
        0.001,
        0.01,
        0.005,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
}


def _reference_perspective_crop_uint8(
    image_bgr: np.ndarray,
    bbox: np.ndarray,
    camera,
    crop_side_pixels: int,
    hand: str,
) -> tuple[np.ndarray, dict]:
    """Reference CPU uint8 perspective crop + right-hand flip matching predictor.py."""
    crop_f32, K_virtual, bbox_virtual, crop_to_source_rotation = perspective_crop(
        image_bgr, bbox, camera, crop_side_pixels
    )
    focal_length = float(K_virtual[0, 0])
    remap_pixels = create_perspective_remap(
        camera, crop_to_source_rotation, focal_length, crop_side_pixels
    )
    crop_bgr = cv2.remap(
        image_bgr,
        remap_pixels,
        None,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    crop_rgb_u8 = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    # Sanity check: float32 perspective_crop is exact crop_rgb_u8 / 255.0.
    assert np.array_equal(np.round(crop_f32 * 255.0).astype(np.uint8), crop_rgb_u8)

    model_bbx_xys = bbox_virtual
    model_K = K_virtual
    if hand == "right":
        crop_rgb_u8 = np.ascontiguousarray(crop_rgb_u8[:, ::-1])
        model_bbx_xys, model_K = mirror_full_image_camera_horizontal(
            model_bbx_xys, model_K, crop_rgb_u8.shape[1]
        )

    record = {
        "real_hand_side": hand,
        "model_bbx_xys": model_bbx_xys,
        "model_K": model_K,
        "model_img_size": np.array(
            [crop_side_pixels, crop_side_pixels], dtype=np.float32
        ),
        "output_bbx_xys": bbox_virtual,
        "output_K": K_virtual,
        "crop_to_source_camera_rotation": crop_to_source_rotation,
    }
    return crop_rgb_u8, record


# ---------------------------------------------------------------------------
# fisheye_unproject_torch parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "calib",
    [_SYNTHETIC_FISHEYE624, _PRISM_FISHEYE624, _KB4_CAMERA],
    ids=["synthetic_fisheye624", "prism_fisheye624", "kb4"],
)
def test_fisheye_unproject_torch_matches_cpu_to_1e_12(calib):
    camera = load_camera_calibration(calib)
    rng = np.random.default_rng(42)

    xs = np.linspace(-100.0, camera.width + 100.0, 41)
    ys = np.linspace(-100.0, camera.height + 100.0, 33)
    gx, gy = np.meshgrid(xs, ys)
    grid_pixels = np.stack([gx, gy], axis=-1).reshape(-1, 2)
    extra_pixels = np.array(
        [
            [camera.K[0, 2], camera.K[1, 2]],  # exact principal point (r == 0)
            [0.0, 0.0],
            [camera.width - 1.0, camera.height - 1.0],
            [float("nan"), 500.0],
            [500.0, float("inf")],
            [1.0e5, 1.0e5],  # outside lens domain
            [-1.0e5, 700.0],
            [1.0e100, -1.0e100],  # extreme overflow coordinates
        ],
        dtype=np.float64,
    )
    rand_pixels = np.column_stack(
        [
            rng.uniform(0.0, camera.width, size=500),
            rng.uniform(0.0, camera.height, size=500),
        ]
    )
    pixels_np = np.concatenate([grid_pixels, extra_pixels, rand_pixels], axis=0)

    ref_rays = camera.unproject(pixels_np)
    got_rays = fisheye_unproject_torch(torch.from_numpy(pixels_np), camera).numpy()

    ref_valid = np.isfinite(ref_rays).all(axis=1)
    got_valid = np.isfinite(got_rays).all(axis=1)
    assert np.array_equal(got_valid, ref_valid)
    assert int(ref_valid.sum()) > 1000
    assert int((~ref_valid).sum()) >= 4

    max_diff = float(np.max(np.abs(got_rays[ref_valid] - ref_rays[ref_valid])))
    assert max_diff < 1e-12, f"max_diff={max_diff}"


def test_fisheye_unproject_torch_shapes_and_empty():
    camera = load_camera_calibration(_SYNTHETIC_FISHEYE624)
    empty = torch.empty((0, 2), dtype=torch.float64)
    out_empty = fisheye_unproject_torch(empty, camera)
    assert out_empty.shape == (0, 3)
    assert out_empty.dtype == torch.float64

    shaped = torch.tensor(
        [[[960.0, 728.0], [400.0, 500.0]], [[1500.0, 900.0], [100.0, 1200.0]]],
        dtype=torch.float32,
    )
    ref = camera.unproject(shaped.numpy())
    got = fisheye_unproject_torch(shaped, camera).numpy()
    assert got.shape == (2, 2, 3)
    assert float(np.max(np.abs(got - ref))) < 1e-12


# ---------------------------------------------------------------------------
# crop_chunk_gpu bit-exactness and metadata parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_warp", [False, True], ids=["pytorch_cpu", "warp_cpu"])
@pytest.mark.parametrize(
    "calib",
    [_SYNTHETIC_FISHEYE624, _PRISM_FISHEYE624, _KB4_CAMERA, _PINHOLE_1920X1456],
    ids=["fisheye624", "prism_fisheye624", "kb4", "pinhole"],
)
def test_crop_chunk_gpu_bit_exact_vs_cpu_reference(calib, use_warp):
    camera = load_camera_calibration(calib)
    rng = np.random.default_rng(12345)
    # Two synthetic 1920x1456 uint8 BGR frames + one unreferenced frame.
    frames_bgr = [
        rng.integers(0, 256, size=(1456, 1920, 3), dtype=np.uint8) for _ in range(3)
    ]

    crop_jobs = [
        # Frame 0: both left and right hands (tests unique frame upload + fused flip).
        (0, "frame0000", "left", np.array([620.5, 810.25, 340.0], dtype=np.float32)),
        (0, "frame0000", "right", np.array([1290.75, 780.5, 310.0], dtype=np.float32)),
        # Frame 0: top-border-straddling ROI (exercises out-of-bounds black border & edge blend).
        (
            0,
            "frame0000_top_edge",
            "right",
            np.array([960.0, 35.0, 220.0], dtype=np.float32),
        ),
        # Frame 0: corner border-straddling ROI (valid on FISHEYE624/PINHOLE, outside KB4 domain).
        (
            0,
            "frame0000_corner_edge",
            "right",
            np.array([45.0, 50.0, 220.0], dtype=np.float32),
        ),
        # Invalid ROI: NaN center.
        (
            0,
            "frame0000_nan",
            "left",
            np.array([float("nan"), 700.0, 300.0], dtype=np.float32),
        ),
        # Invalid ROI: behind-camera on PINHOLE / out-of-domain on FISHEYE624 & KB4.
        (
            1,
            "frame0001_bad",
            "right",
            np.array([1.0e5, 734.0, 2.0e5], dtype=np.float32),
        ),
        # Frame 1: near-corner valid ROI (strong fisheye distortion).
        (1, "frame0001", "left", np.array([260.0, 1220.0, 280.0], dtype=np.float32)),
        (1, "frame0001", "right", np.array([1680.0, 260.0, 290.0], dtype=np.float32)),
    ]

    # Compute CPU reference per job so success/failure masks are verified identically.
    expected_valid: list[tuple[str, np.ndarray, dict]] = []
    expected_failed = 0
    for f_idx, img_id, hand, bbox in crop_jobs:
        try:
            crop_ref, rec_ref = _reference_perspective_crop_uint8(
                frames_bgr[f_idx], bbox, camera, 256, hand
            )
        except (FloatingPointError, ValueError):
            expected_failed += 1
        else:
            expected_valid.append((img_id, crop_ref, rec_ref))

    assert expected_failed >= 2
    assert len(expected_valid) >= 5
    if camera.model_name in ("FISHEYE624", "PINHOLE"):
        assert "frame0000_corner_edge" in [img_id for img_id, _, _ in expected_valid]

    records, crops_u8, num_failed = crop_chunk_gpu(
        frames_bgr,
        crop_jobs,
        camera,
        256,
        camera_mode="sam3db_perspective",
        device="cpu",
        use_warp=use_warp,
    )

    assert num_failed == expected_failed
    assert len(records) == len(crops_u8) == len(expected_valid)

    for rec, crop_got, (img_id, crop_ref, rec_ref) in zip(
        records, crops_u8, expected_valid
    ):
        assert crop_got.dtype == np.uint8
        assert crop_got.shape == (256, 256, 3)
        max_u8_diff = int(
            np.max(np.abs(crop_got.astype(np.int32) - crop_ref.astype(np.int32)))
        )
        assert max_u8_diff == 0, (
            f"Non-zero pixel diff {max_u8_diff} for {calib['model']} {img_id} {rec['real_hand_side']}"
        )

        assert rec["image_id"] == img_id
        assert rec["real_hand_side"] == rec_ref["real_hand_side"]
        for key in (
            "model_bbx_xys",
            "model_K",
            "model_img_size",
            "output_bbx_xys",
            "output_K",
            "crop_to_source_camera_rotation",
        ):
            assert rec[key].dtype == rec_ref[key].dtype, (
                key,
                rec[key].dtype,
                rec_ref[key].dtype,
            )
            assert rec[key].shape == rec_ref[key].shape
            if rec[key].dtype == np.float32:
                np.testing.assert_allclose(rec[key], rec_ref[key], rtol=1e-6, atol=1e-6)
            else:
                np.testing.assert_allclose(
                    rec[key], rec_ref[key], rtol=1e-12, atol=1e-12
                )


def test_crop_chunk_gpu_reuses_preuploaded_images_and_returns_tensor():
    camera = load_camera_calibration(_SYNTHETIC_FISHEYE624)
    rng = np.random.default_rng(7)
    frames_np = rng.integers(0, 256, size=(2, 1456, 1920, 3), dtype=np.uint8)
    frames_t = torch.from_numpy(frames_np)
    jobs = [
        {
            "frame_idx": 1,
            "image_id": "f1",
            "hand": "right",
            "bbox": np.array([1100.0, 700.0, 260.0], np.float32),
        },
        {
            "frame_idx": 0,
            "image_id": "f0",
            "hand": "left",
            "bbox": np.array([700.0, 680.0, 280.0], np.float32),
        },
    ]

    records_list, crops_list, failed_list = crop_chunk_gpu(
        [frames_np[0], frames_np[1]],
        jobs,
        camera,
        256,
        camera_mode="sam3db_perspective",
        device="cpu",
    )
    records_gpu, crops_tensor, failed_gpu = crop_chunk_gpu(
        None,
        jobs,
        camera,
        256,
        camera_mode="sam3db_perspective",
        device="cpu",
        images_bgr_gpu=frames_t,
        return_gpu_crops=True,
    )

    assert failed_list == failed_gpu == 0
    assert isinstance(crops_tensor, torch.Tensor)
    assert crops_tensor.dtype == torch.uint8
    assert crops_tensor.shape == (2, 256, 256, 3)
    for i in range(2):
        assert np.array_equal(crops_tensor[i].numpy(), crops_list[i])
        assert records_gpu[i]["image_id"] == records_list[i]["image_id"]

    with pytest.raises(IndexError, match="out of bounds"):
        crop_chunk_gpu(
            None,
            [(5, "bad", "left", np.array([700.0, 680.0, 280.0], np.float32))],
            camera,
            256,
            camera_mode="sam3db_perspective",
            device="cpu",
            images_bgr_gpu=frames_t,
        )


def test_crop_chunk_gpu_all_failed_and_empty_and_rational_fallback():
    pinhole = load_camera_calibration(_PINHOLE_1920X1456)
    frame = np.zeros((1456, 1920, 3), dtype=np.uint8)

    records, crops, failed = crop_chunk_gpu(
        [frame], [], pinhole, 256, camera_mode="sam3db_perspective", device="cpu"
    )
    assert records == [] and crops == [] and failed == 0

    bad_jobs = [
        (0, "f0", "left", np.array([1.0e5, 734.0, 2.0e5], dtype=np.float32)),
        (0, "f0", "right", np.array([float("nan"), 734.0, 200.0], dtype=np.float32)),
    ]
    records, crops, failed = crop_chunk_gpu(
        [frame], bad_jobs, pinhole, 256, camera_mode="sam3db_perspective", device="cpu"
    )
    assert records == [] and crops == [] and failed == 2

    # RATIONAL_POLYNOMIAL exercises CPU unproject + OpenCV fallback cleanly.
    rational = load_camera_calibration(_RATIONAL_CAMERA)
    rng = np.random.default_rng(99)
    tex = rng.integers(0, 256, size=(1456, 1920, 3), dtype=np.uint8)
    bbox = np.array([920.0, 710.0, 260.0], dtype=np.float32)
    records, crops, failed = crop_chunk_gpu(
        [tex],
        [(0, "rat0", "right", bbox)],
        rational,
        128,
        camera_mode="sam3db_perspective",
        device="cpu",
    )
    assert failed == 0 and len(records) == 1
    ref_crop, _ = _reference_perspective_crop_uint8(tex, bbox, rational, 128, "right")
    assert np.array_equal(crops[0], ref_crop)


def test_compute_perspective_crop_params_batch_behind_camera_fisheye_and_pinhole():
    pinhole = load_camera_calibration(_PINHOLE_1920X1456)
    params, valid_idx, rots, focals, flips = compute_perspective_crop_params_batch(
        np.array(
            [
                [960.0, 728.0, 300.0],  # valid
                [1.0e5, 728.0, 2.0e5],  # behind virtual pinhole camera (z <= 0)
                [float("nan"), 728.0, 300.0],  # non-finite center ray
                [960.0, 728.0, float("nan")],  # empty valid perimeter
                [960.0, 728.0, 0.0],  # degenerate zero extent (focal = inf)
            ],
            dtype=np.float64,
        ),
        ["left", "right", "left", "right", "left"],
        pinhole,
        256,
        "cpu",
    )
    assert len(params) == 5
    assert params[0] is not None
    assert all(p is None for p in params[1:])
    assert list(valid_idx) == [0]
    assert rots.shape == (1, 3, 3) and focals.shape == (1,) and list(flips) == [0]

    # Also test FISHEYE624 failure modes: valid, empty valid perimeter, behind camera, NaN center.
    fisheye = load_camera_calibration(_SYNTHETIC_FISHEYE624)
    fe_params, fe_valid_idx, _, _, _ = compute_perspective_crop_params_batch(
        np.array(
            [
                [960.0, 728.0, 300.0],  # valid
                [
                    960.0,
                    728.0,
                    1.0e6,
                ],  # valid center, perimeter entirely outside lens domain
                [
                    150.0,
                    728.0,
                    3400.0,
                ],  # wide ROI whose far perimeter reaches behind virtual camera
                [float("nan"), 728.0, 300.0],  # non-finite center ray
            ],
            dtype=np.float64,
        ),
        ["left", "right", "left", "right"],
        fisheye,
        256,
        "cpu",
    )
    assert fe_params[0] is not None
    assert fe_params[1] is None and fe_params[2] is None and fe_params[3] is None
    assert list(fe_valid_idx) == [0]


# ---------------------------------------------------------------------------
# PyAV chunked streamer and SeekablePyAVFrames tests
# ---------------------------------------------------------------------------


def _read_all_opencv(video_path: str | Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames


def _make_synthetic_h264_mp4(
    path: Path,
    *,
    width: int = 128,
    height: int = 96,
    rate: int = 15,
    duration: int = 3,
    gop: int = 10,
    bframes: int = 2,
) -> Path:
    subprocess.run(  # noqa: S603
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={rate}:duration={duration}",
            "-c:v",
            "libx264",
            "-g",
            str(gop),
            "-bf",
            str(bframes),
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_iter_video_chunks_pyav_and_seekable_match_opencv_bit_exact(tmp_path):
    video_path = _make_synthetic_h264_mp4(tmp_path / "synthetic_clip.mp4")

    cv_frames = _read_all_opencv(video_path)
    assert len(cv_frames) > 0

    av_frames: list[np.ndarray] = []
    all_pts: list[int] = []
    all_kf_pts: list[int] = []
    chunk_sizes: list[int] = []

    for frames_chunk, pts_chunk, kf_chunk in iter_video_chunks_pyav(
        str(video_path), chunk_size=32, threads=8
    ):
        assert len(frames_chunk) == len(pts_chunk) == len(kf_chunk)
        assert 0 < len(frames_chunk) <= 32
        chunk_sizes.append(len(frames_chunk))
        av_frames.extend(frames_chunk)
        all_pts.extend(pts_chunk)
        all_kf_pts.extend(kf_chunk)

    assert len(av_frames) == len(cv_frames)
    assert sum(chunk_sizes) == len(cv_frames)
    for idx, (got, ref) in enumerate(zip(av_frames, cv_frames)):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert np.array_equal(got, ref), f"Sequential frame {idx} differs from OpenCV"

    # Verify SeekablePyAVFrames random access, negative indexing, slicing & bounded LRU.
    n = len(cv_frames)
    cache_size = 8
    with SeekablePyAVFrames(
        str(video_path),
        np.asarray(all_pts, dtype=np.int64),
        np.asarray(all_kf_pts, dtype=np.int64),
        cache_size=cache_size,
    ) as seekable:
        assert len(seekable) == n
        rng = np.random.default_rng(2026)
        # Mix consecutive forward, backward jumps, endpoints, and random indices.
        indices = [0, 1, 2, n - 1, n - 2, n // 2, n // 2 + 1, 0, -1] + [
            int(i) for i in rng.integers(0, n, size=20)
        ]
        for idx in indices:
            got = seekable[idx]
            ref = cv_frames[idx]
            assert np.array_equal(got, ref), f"Seekable frame {idx} differs from OpenCV"
            assert len(seekable._cache) <= cache_size

        # Slice indexing.
        sliced = seekable[3:6]
        assert len(sliced) == 3
        for off, got in enumerate(sliced):
            assert np.array_equal(got, cv_frames[3 + off])

    with pytest.raises(RuntimeError, match="closed"):
        _ = seekable[0]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_pyav_multi_gop_bframes_and_early_exit(tmp_path):
    video_path = _make_synthetic_h264_mp4(
        tmp_path / "bframes_multi_gop.mp4",
        width=96,
        height=64,
        rate=10,
        duration=4,
        gop=10,
        bframes=2,
    )
    cv_frames = _read_all_opencv(video_path)
    assert len(cv_frames) == 40

    all_pts: list[int] = []
    all_kf: list[int] = []
    av_frames: list[np.ndarray] = []
    for frames, pts, kfs in iter_video_chunks_pyav(
        str(video_path), chunk_size=12, threads=4
    ):
        av_frames.extend(frames)
        all_pts.extend(pts)
        all_kf.extend(kfs)

    assert len(set(all_kf)) >= 3  # Multiple GOP keyframes recorded.
    assert len(av_frames) == len(cv_frames)
    for idx in range(len(cv_frames)):
        assert np.array_equal(av_frames[idx], cv_frames[idx])

    # Every frame in reverse order across GOPs must match OpenCV bit-identically.
    with SeekablePyAVFrames(str(video_path), all_pts, all_kf, cache_size=4) as seekable:
        for idx in reversed(range(len(cv_frames))):
            assert np.array_equal(seekable[idx], cv_frames[idx])
            assert len(seekable._cache) <= 4

    # Early exit stops prefetch worker thread cleanly without hanging.
    before_threads = {t.ident for t in threading.enumerate()}
    gen = iter_video_chunks_pyav(str(video_path), chunk_size=4, threads=4)
    first_chunk, _, _ = next(gen)
    assert len(first_chunk) == 4
    gen.close()
    after_names = [
        t.name for t in threading.enumerate() if t.ident not in before_threads
    ]
    assert "egohand-pyav-prefetch" not in after_names


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_pyav_rotated_video_falls_back_and_matches_opencv(
    tmp_path, monkeypatch, rotation
):
    base = _make_synthetic_h264_mp4(
        tmp_path / "base.mp4", width=64, height=32, rate=5, duration=1, gop=5, bframes=0
    )
    rot_path = tmp_path / f"rot_{rotation}.mp4"
    subprocess.run(  # noqa: S603
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-display_rotation",
            str(rotation),
            "-i",
            str(base),
            "-c",
            "copy",
            str(rot_path),
        ],
        check=True,
    )
    # OpenCV's auto-rotation default varies by build. Rotate the original
    # pixels explicitly so this reference catches missing and double rotations.
    cv_frames = [np.rot90(frame, rotation // 90) for frame in _read_all_opencv(base)]

    fallback_called = False
    orig_read_batched = pyav_video.video_io.read_video_frames_batched

    def spy_read_batched(*args, **kwargs):
        nonlocal fallback_called
        fallback_called = True
        yield from orig_read_batched(*args, **kwargs)

    monkeypatch.setattr(
        pyav_video.video_io, "read_video_frames_batched", spy_read_batched
    )

    av_frames: list[np.ndarray] = []
    all_pts: list[int] = []
    all_kf: list[int] = []
    for frames, pts, kfs in iter_video_chunks_pyav(
        str(rot_path), chunk_size=3, threads=2
    ):
        av_frames.extend(frames)
        all_pts.extend(pts)
        all_kf.extend(kfs)

    assert fallback_called is True
    assert len(av_frames) == len(cv_frames)
    for got, ref in zip(av_frames, cv_frames):
        assert np.array_equal(got, ref)

    with SeekablePyAVFrames(str(rot_path), all_pts, all_kf, cache_size=2) as seekable:
        for idx in (len(cv_frames) - 1, 0, 2):
            assert np.array_equal(seekable[idx], cv_frames[idx])
        assert seekable._mode == "opencv"


def test_iter_video_chunks_pyav_release_profile_uses_video_io(monkeypatch):
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", "release")
    dummy_frame = np.full((16, 16, 3), 7, dtype=np.uint8)
    called_with = []

    def fake_read_batched(path, batch_size, max_frames=None):
        called_with.append((path, batch_size, max_frames))
        yield [(0, dummy_frame), (1, dummy_frame)]

    def fail_av_open(*args, **kwargs):
        raise AssertionError("PyAV must not be opened in release profile")

    monkeypatch.setattr(
        pyav_video.video_io, "read_video_frames_batched", fake_read_batched
    )
    if pyav_video.av is not None:
        monkeypatch.setattr(pyav_video.av, "open", fail_av_open)

    chunks = list(iter_video_chunks_pyav("fake.mp4", chunk_size=8, threads=4))
    assert called_with == [("fake.mp4", 8, None)]
    assert len(chunks) == 1
    frames, pts, kfs = chunks[0]
    assert len(frames) == 2 and pts == [0, 1] and kfs == [0, 0]
    assert np.array_equal(frames[0], dummy_frame)


def test_seekable_pyav_release_profile_sequential_is_linear_and_rewinds(monkeypatch):
    """Sequential access in release/no-PyAV mode opens video_io once (O(N), not O(N^2))."""
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", "release")
    n_frames = 10
    synth = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(n_frames)]
    opens = 0
    closes = 0

    def fake_read_batched(path, batch_size, max_frames=None):
        nonlocal opens, closes
        opens += 1
        try:
            for start in range(0, n_frames, 3):
                yield [(i, synth[i]) for i in range(start, min(start + 3, n_frames))]
        finally:
            closes += 1

    monkeypatch.setattr(
        pyav_video.video_io, "read_video_frames_batched", fake_read_batched
    )

    pts = list(range(n_frames))
    with SeekablePyAVFrames("fake.mp4", pts, [0] * n_frames, cache_size=2) as seekable:
        # Full sequential traversal must only open the video_io stream once.
        for i in range(n_frames):
            assert np.array_equal(seekable[i], synth[i])
        assert opens == 1
        assert seekable._mode == "video_io"

        # Backward jump past the LRU cache rewinds cleanly (closing prior generator).
        assert np.array_equal(seekable[1], synth[1])
        assert opens == 2
        assert closes == 1

        # Subsequent forward jump reuses the new stream without reopening.
        assert np.array_equal(seekable[7], synth[7])
        assert opens == 2

    # Exiting context closes the active generator.
    assert closes == 2


def test_crop_chunk_gpu_custom_camera_wrapper_falls_back_to_opencv():
    """A CameraModel wrapper around KB4 delegates to OpenCV fallback rather than zeroing distortion."""
    inner = load_camera_calibration(_KB4_CAMERA)

    class _CameraWrapper:
        K = inner.K
        width = inner.width
        height = inner.height
        model_name = inner.model_name

        def project(self, rays):
            return inner.project(rays)

        def unproject(self, pixels):
            return inner.unproject(pixels)

    wrapper = _CameraWrapper()
    rng = np.random.default_rng(77)
    frame = rng.integers(0, 256, (1456, 1920, 3), dtype=np.uint8)
    jobs = [(0, "000000", "left", np.array([420.0, 460.0, 260.0], np.float32))]

    ref_recs, ref_crops, ref_fail = crop_chunk_gpu(
        [frame], jobs, inner, 256, camera_mode="sam3db_perspective", device="cpu"
    )
    got_recs, got_crops, got_fail = crop_chunk_gpu(
        [frame], jobs, wrapper, 256, camera_mode="sam3db_perspective", device="cpu"
    )
    assert ref_fail == got_fail == 0
    assert np.array_equal(got_crops[0], ref_crops[0])
    np.testing.assert_allclose(got_recs[0]["model_K"], ref_recs[0]["model_K"])


def test_supports_gpu_perspective_crop_classification():
    assert supports_gpu_perspective_crop(
        load_camera_calibration(_SYNTHETIC_FISHEYE624).model_name
    )
    assert supports_gpu_perspective_crop(
        load_camera_calibration(_KB4_CAMERA).model_name
    )
    assert supports_gpu_perspective_crop(
        load_camera_calibration(_PINHOLE_1920X1456).model_name
    )
    assert not supports_gpu_perspective_crop(
        load_camera_calibration(_RATIONAL_CAMERA).model_name
    )
    assert not supports_gpu_perspective_crop("")
    assert not supports_gpu_perspective_crop(None)


def test_gpu_perspective_crop_batches_matches_cpu_predictor_path():
    """Chunked GpuPerspectiveCropBatches yields bit-exact batches vs CPU path."""
    from inference.pipeline.crop_stream import GpuPerspectiveCropBatches
    from inference.preprocessing.crop import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

    camera = load_camera_calibration(_SYNTHETIC_FISHEYE624)
    rng = np.random.default_rng(123)
    frames = [rng.integers(0, 256, (1456, 1920, 3), dtype=np.uint8) for _ in range(5)]
    image_ids = [f"{i:06d}" for i in range(5)]
    jobs = []
    for i, img_id in enumerate(image_ids):
        jobs.append(
            (i, img_id, "left", np.array([750.0 + 10 * i, 700.0, 260.0], np.float32))
        )
        if i == 2:
            # Invalid ROI (NaN) must be skipped without shifting valid batch order.
            jobs.append(
                (i, img_id, "right", np.array([float("nan"), 700.0, 260.0], np.float32))
            )
        else:
            jobs.append(
                (
                    i,
                    img_id,
                    "right",
                    np.array([1150.0 - 8 * i, 720.0, 240.0], np.float32),
                )
            )

    prepared_map: dict[str, dict[str, dict]] = {}
    batches = GpuPerspectiveCropBatches(
        dict(enumerate(frames)),
        jobs,
        camera,
        batch_size=3,
        device="cpu",
        camera_mode="sam3db_perspective",
        on_prepared=lambda img_id, hand, rec: prepared_map.setdefault(
            img_id, {}
        ).__setitem__(hand, rec),
        chunk_frames=2,
    )

    got_tensors = []
    got_records = []
    batch_sizes = []
    for staged in batches:
        imgs = staged.images("cpu")
        batch_sizes.append(len(staged.hand_data))
        for k, rec in enumerate(staged.hand_data):
            got_tensors.append(imgs[k].numpy())
            got_records.append(rec)
        staged.release()

    # 10 jobs - 1 NaN = 9 valid crops -> 3 batches of 3 across chunk_frames=2.
    assert batch_sizes == [3, 3, 3]
    assert "right" not in prepared_map["000002"]

    ref_idx = 0
    for f_idx, _img_id, hand, bbox in jobs:
        if not np.isfinite(bbox).all():
            continue
        crop_rgb, K_v, bbx_v, rot = perspective_crop(
            frames[f_idx], bbox, camera, IMG_SIZE
        )
        model_bbx, model_K = bbx_v, K_v
        if hand == "right":
            crop_rgb = np.ascontiguousarray(crop_rgb[:, ::-1])
            model_bbx, model_K = mirror_full_image_camera_horizontal(
                model_bbx, model_K, crop_rgb.shape[1]
            )
        ref_t = ((crop_rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
        np.testing.assert_allclose(got_tensors[ref_idx], ref_t, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(got_records[ref_idx]["model_K"], model_K, atol=1e-5)
        np.testing.assert_allclose(
            got_records[ref_idx]["model_bbx_xys"], model_bbx, atol=1e-5
        )
        np.testing.assert_allclose(
            got_records[ref_idx]["crop_to_source_camera_rotation"], rot, atol=1e-6
        )
        ref_idx += 1
    assert ref_idx == len(got_records)


def test_gpu_perspective_crop_batches_respects_byte_budget():
    """High-res source frames shrink chunk size automatically to stay under budget."""
    from inference.pipeline.crop_stream import GpuPerspectiveCropBatches

    camera = load_camera_calibration(_PINHOLE_1920X1456)
    # 1920x1456x3 = 8,386,560 bytes -> 256 MiB allows 32 frames; 20 MiB allows 2 frames.
    frames = {i: np.zeros((1456, 1920, 3), dtype=np.uint8) for i in range(5)}
    jobs = [
        (i, f"{i:06d}", "left", np.array([960.0, 728.0, 240.0], np.float32))
        for i in range(5)
    ]
    default_b = GpuPerspectiveCropBatches(
        frames,
        jobs,
        camera,
        batch_size=4,
        device="cpu",
        camera_mode="sam3db_perspective",
    )
    assert default_b._effective_chunk_frames() == 32

    tight_b = GpuPerspectiveCropBatches(
        frames,
        jobs,
        camera,
        batch_size=4,
        device="cpu",
        camera_mode="sam3db_perspective",
        max_source_bytes=20 * 1024 * 1024,
    )
    assert tight_b._effective_chunk_frames() == 2
    assert [len(c) for c in tight_b._iter_job_chunks()] == [2, 2, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "cam_spec",
    [_PINHOLE_1920X1456, _KB4_CAMERA, _SYNTHETIC_FISHEYE624],
    ids=["pinhole", "kb4", "fisheye624"],
)
def test_crop_chunk_gpu_cuda_matches_cpu_bit_exact(cam_spec):
    """Real CUDA path (Warp + images_bgr_gpu + return_gpu_crops) matches CPU bit-for-bit."""
    camera = load_camera_calibration(cam_spec)
    rng = np.random.default_rng(77)
    frames = [rng.integers(0, 256, (1456, 1920, 3), dtype=np.uint8) for _ in range(2)]
    jobs = [
        (0, "000000", "left", np.array([760.0, 700.0, 260.0], np.float32)),
        (0, "000000", "right", np.array([1160.0, 720.0, 240.0], np.float32)),
        (1, "000001", "left", np.array([820.0, 680.0, 220.0], np.float32)),
    ]

    rec_cpu, crops_cpu, fail_cpu = crop_chunk_gpu(
        frames, jobs, camera, 256, camera_mode="sam3db_perspective", device="cpu"
    )
    frames_gpu = torch.from_numpy(np.stack(frames, axis=0)).cuda()
    for use_warp in (True, False):
        rec_cuda, crops_cuda, fail_cuda = crop_chunk_gpu(
            None,
            jobs,
            camera,
            256,
            camera_mode="sam3db_perspective",
            device="cuda",
            images_bgr_gpu=frames_gpu,
            return_gpu_crops=True,
            use_warp=use_warp,
        )
        assert fail_cpu == fail_cuda == 0
        assert crops_cuda.is_cuda and crops_cuda.dtype == torch.uint8
        assert crops_cuda.shape == (len(jobs), 256, 256, 3)
        got_np = crops_cuda.cpu().numpy()
        for i in range(len(jobs)):
            assert np.array_equal(got_np[i], crops_cpu[i])
            np.testing.assert_allclose(
                rec_cuda[i]["model_K"], rec_cpu[i]["model_K"], atol=1e-5
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_perspective_crop_batches_cuda_matches_cpu():
    """GpuPerspectiveCropBatches on CUDA matches CPU normalized crops exactly."""
    from inference.pipeline.crop_stream import GpuPerspectiveCropBatches

    camera = load_camera_calibration(_SYNTHETIC_FISHEYE624)
    rng = np.random.default_rng(99)
    frames = {
        i: rng.integers(0, 256, (1456, 1920, 3), dtype=np.uint8) for i in range(3)
    }
    jobs = [
        (i, f"{i:06d}", hand, np.array([800.0 + 50 * i, 700.0, 240.0], np.float32))
        for i in range(3)
        for hand in ("left", "right")
    ]
    cpu_out = []
    for batch in GpuPerspectiveCropBatches(
        frames,
        jobs,
        camera,
        batch_size=4,
        device="cpu",
        camera_mode="sam3db_perspective",
        chunk_frames=2,
    ):
        cpu_out.append(batch.images("cpu").numpy())
        batch.release()

    cuda_out = []
    for batch in GpuPerspectiveCropBatches(
        frames,
        jobs,
        camera,
        batch_size=4,
        device="cuda",
        camera_mode="sam3db_perspective",
        chunk_frames=2,
    ):
        imgs = batch.images("cuda")
        assert imgs.is_cuda
        cuda_out.append(imgs.cpu().numpy())
        batch.release()

    assert len(cpu_out) == len(cuda_out) == 2
    for c_arr, g_arr in zip(cpu_out, cuda_out):
        np.testing.assert_allclose(g_arr, c_arr, atol=1e-6, rtol=0.0)
