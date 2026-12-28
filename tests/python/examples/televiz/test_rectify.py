# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibration-load consistency for sources/_rectify.py, focused on the
alpha=-1 (stored rectification) path: the advertised CameraModel and the
remap tables must always describe the same camera — in particular for
crop-variant calibs, whose rectified_cx/cy are crop-relative while P1/P2
stay full-frame. Also the undistortion of a camera's separate picture."""

import copy

import cv2
import numpy as np
import pytest
import yaml

from _app import EXAMPLE_DIR
from isaaccapture_examples.televiz.pipeline.config import ConfigError, SourceConfig
from isaaccapture_examples.televiz.sources._rectify import (
    build_rectification,
    load_calib,
    picture_undistortion,
)

CALIB = "configs/stabilized/calibrations/calibration_params.yaml"
CROP = (544, 606, 1390, 790)  # the adopted alpha=1 crop convention


def _base_calib():
    path = str(EXAMPLE_DIR / CALIB)
    with open(path) as f:
        text = f.read()
    # The FileStorage header + !!opencv-matrix tags round-trip through the
    # app loader; for editing we want plain python structures.
    calib = load_calib(path)
    return {
        k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in calib.items()
    }, text


def _write(tmp_path, calib, name="calib.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump(calib))
    return str(p)


def _config(calib_path, alpha=-1.0):
    return SourceConfig(calibration=calib_path, rectify_alpha=alpha)


def _crop_calib(tmp_path):
    calib, _ = _base_calib()
    x0, y0, w, h = CROP
    calib["crop_rect"] = [x0, y0, w, h]
    # Crop yamls write rectified_cx/cy CROP-relative (P1/P2 stay full-frame).
    calib["rectified_cx"] = float(np.asarray(calib["P1"])[0, 2]) - x0
    calib["rectified_cy"] = float(np.asarray(calib["P1"])[1, 2]) - y0
    return calib


def test_stored_path_intrinsics_unchanged(tmp_path):
    """Non-crop yaml at alpha=-1: bit-identical to the historical loader."""
    calib, _ = _base_calib()
    path = _write(tmp_path, calib)
    rect = build_rectification(_config(path), "test")
    assert rect.model.fx == calib["rectified_fx"]
    assert rect.model.fy == calib["rectified_fy"]
    assert rect.model.cx == calib["rectified_cx"]
    assert rect.model.cy == calib["rectified_cy"]
    assert rect.baseline_m == calib["baseline_m"]
    assert rect.out_wh == (calib["image_width"], calib["image_height"])
    # Maps identical to a direct OpenCV build from the stored rectification.
    mLx, mLy = cv2.initUndistortRectifyMap(
        np.asarray(calib["K1"]),
        np.asarray(calib["D1"]),
        np.asarray(calib["R1"]),
        np.asarray(calib["P1"]),
        (calib["image_width"], calib["image_height"]),
        cv2.CV_32FC1,
    )
    np.testing.assert_array_equal(rect.mapLx, mLx)
    np.testing.assert_array_equal(rect.mapLy, mLy)


def test_crop_yaml_maps_match_advertised_intrinsics(tmp_path):
    """THE item-1 regression: for a crop yaml the maps must be the crop
    slice of the full-frame maps, and the advertised cx/cy must be the
    crop-shifted principal point — i.e. maps and intrinsics agree."""
    calib = _crop_calib(tmp_path)
    path = _write(tmp_path, calib)
    rect = build_rectification(_config(path), "test")
    x0, y0, w, h = CROP
    assert rect.out_wh == (w, h)
    assert rect.model.width == w and rect.model.height == h
    assert rect.model.cx == pytest.approx(np.asarray(calib["P1"])[0, 2] - x0)
    assert rect.model.cy == pytest.approx(np.asarray(calib["P1"])[1, 2] - y0)
    assert rect.model.fx == pytest.approx(np.asarray(calib["P1"])[0, 0])
    assert rect.model.fy == pytest.approx(np.asarray(calib["P1"])[1, 1])
    # Map/intrinsics consistency: crop-shifted-P-at-crop-size must equal
    # build-full-then-slice exactly (same src pixel for every output pixel).
    for eye, (mx, my) in (
        ("L", (rect.mapLx, rect.mapLy)),
        ("R", (rect.mapRx, rect.mapRy)),
    ):
        K = np.asarray(calib["K1" if eye == "L" else "K2"])
        D = np.asarray(calib["D1" if eye == "L" else "D2"])
        R = np.asarray(calib["R1" if eye == "L" else "R2"])
        P = np.asarray(calib["P1" if eye == "L" else "P2"])
        fx_full, fy_full = cv2.initUndistortRectifyMap(
            K,
            D,
            R,
            P,
            (calib["image_width"], calib["image_height"]),
            cv2.CV_32FC1,
        )
        np.testing.assert_allclose(mx, fx_full[y0 : y0 + h, x0 : x0 + w], atol=1e-3)
        np.testing.assert_allclose(my, fy_full[y0 : y0 + h, x0 : x0 + w], atol=1e-3)


def test_crop_yaml_with_stale_full_frame_cx_fails_loudly(tmp_path):
    """The historical silent misload (uncropped rectified_cx/cy trusted
    while maps came from full-frame P1) must now raise."""
    calib = _crop_calib(tmp_path)
    calib["rectified_cx"] = float(np.asarray(calib["P1"])[0, 2])  # NOT shifted
    path = _write(tmp_path, calib)
    with pytest.raises(ConfigError, match="rectified_cx"):
        build_rectification(_config(path), "test")


def test_inconsistent_rectified_fx_fails_loudly(tmp_path):
    calib, _ = _base_calib()
    calib["rectified_fx"] = calib["rectified_fx"] + 10.0
    path = _write(tmp_path, calib)
    with pytest.raises(ConfigError, match="rectified_fx"):
        build_rectification(_config(path), "test")


def test_crop_rect_out_of_bounds_fails(tmp_path):
    calib = _crop_calib(tmp_path)
    calib["crop_rect"] = [2000, 606, 1390, 790]  # x0+w > image_width
    calib.pop("rectified_cx")
    calib.pop("rectified_cy")
    path = _write(tmp_path, calib)
    with pytest.raises(ConfigError, match="crop_rect"):
        build_rectification(_config(path), "test")


def test_missing_baseline_falls_back_to_projection(tmp_path):
    calib, _ = _base_calib()
    expected = -np.asarray(calib["P2"])[0, 3] / np.asarray(calib["P1"])[0, 0]
    del calib["baseline_m"]
    path = _write(tmp_path, calib)
    rect = build_rectification(_config(path), "test")
    assert rect.baseline_m == pytest.approx(expected)


@pytest.mark.parametrize(
    "T",
    [
        [0.0, -0.07, 0.0],  # one eye above the other
        [0.07, 0.0, 0.0],  # the right eye first
    ],
)
def test_a_pair_that_is_not_side_by_side_left_first_is_refused(tmp_path, T):
    """OpenCV rectifies either, but the frame has no place for a vertical
    or a negative baseline."""
    calib, _ = _base_calib()
    calib["R"] = np.eye(3).tolist()
    calib["T"] = [[value] for value in T]
    path = _write(tmp_path, calib)
    with pytest.raises(ConfigError, match="no positive baseline"):
        build_rectification(_config(path, alpha=0.0), "test")


@pytest.mark.parametrize(
    "shift",
    [
        [0.0, -57.4, 0.0],  # one eye above the other
        [57.4, 0.0, 0.0],  # the right eye first
    ],
)
def test_a_stored_rectification_of_such_a_pair_is_refused_too(tmp_path, shift):
    """Whatever baseline the file states for it."""
    calib, _ = _base_calib()
    for row, value in zip(calib["P2"], shift):
        row[3] = value
    path = _write(tmp_path, calib)
    with pytest.raises(ConfigError, match="no positive baseline"):
        build_rectification(_config(path), "test")


def test_a_stated_baseline_other_than_the_stored_rectification_s_is_refused(tmp_path):
    calib, _ = _base_calib()
    calib["baseline_m"] = 0.12
    path = _write(tmp_path, calib)
    with pytest.raises(ConfigError, match=r"baseline_m=0\.12 disagrees"):
        build_rectification(_config(path), "test")


def test_a_stored_rectification_with_a_mirrored_focal_length_is_refused(tmp_path):
    """With its shift negative as well, it would give a negative baseline."""
    calib, _ = _base_calib()
    for key in ("P1", "P2"):
        calib[key][0][0] = -calib[key][0][0]
    for stated in ("baseline_m", "rectified_fx"):
        calib.pop(stated, None)
    with pytest.raises(ConfigError, match="P1 holds no positive focal length"):
        build_rectification(_config(_write(tmp_path, calib)), "test")


def test_a_stored_rectification_with_two_principal_points_is_refused(tmp_path):
    """The frame carries one camera model for both eyes."""
    calib, _ = _base_calib()
    calib["P2"][0][2] += 32.0
    path = _write(tmp_path, calib)
    with pytest.raises(ConfigError, match="P1 and P2 differ"):
        build_rectification(_config(path), "test")


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_eyes_that_share_no_valid_region_are_refused(tmp_path, alpha):
    """OpenCV finds no valid pixel in an eye rolled 60 degrees against the
    other, and the full frame is not one either."""
    calib, _ = _base_calib()
    roll = np.array([0.0, 0.0, np.radians(60.0)])
    calib["R"] = cv2.Rodrigues(roll)[0].tolist()
    path = _write(tmp_path, calib)
    with pytest.raises(
        ConfigError,
        match=rf"calib\.yaml.*rectify_alpha {alpha:g} .*no common valid region",
    ):
        build_rectification(_config(path, alpha=alpha), "test")


@pytest.mark.parametrize(
    "alpha, size", [(0.0, (2560, 1982)), (0.5, (2388, 1408)), (1.0, (1374, 810))]
)
def test_the_shipped_calibration_is_cropped_to_what_both_eyes_see(alpha, size):
    rect = build_rectification(_config(str(EXAMPLE_DIR / CALIB), alpha), "test")
    # OpenCV releases differ by a pixel or two in the region they report.
    assert rect.out_wh == pytest.approx(size, abs=4)
    # Valid: every pixel is taken from inside the camera's image.
    for maps, limit in (
        ((rect.mapLx, rect.mapRx), rect.src_wh[0]),
        ((rect.mapLy, rect.mapRy), rect.src_wh[1]),
    ):
        for source in maps:
            assert -2 < source.min() and source.max() < limit + 1


@pytest.mark.parametrize(
    "alpha, dropped, needs",
    [
        (0.0, ["D2"], "K1, D1, K2, D2, R, T"),
        (-1.0, ["R1", "P2"], "K1, D1, K2, D2, R1, R2, P1, P2"),
    ],
    ids=["computed", "stored"],
)
def test_a_calibration_that_lacks_a_key_is_refused_with_what_is_needed(
    tmp_path, alpha, dropped, needs
):
    calib, _ = _base_calib()
    for key in dropped:
        del calib[key]
    path = _write(tmp_path, calib)
    lacks = rf"calib\.yaml.* lacks {', '.join(dropped)}: .* needs .*{needs}"
    with pytest.raises(ConfigError, match=lacks):
        build_rectification(_config(path, alpha=alpha), "test")


def test_by_default_the_picture_keeps_the_sensor_s_resolution():
    """Alpha 1 leaves a wide lens a fraction of its pixels, and the stored
    rectification ignores a crop."""
    default = SourceConfig(calibration=str(EXAMPLE_DIR / CALIB))
    rect = build_rectification(default, "test")
    assert rect.out_wh == pytest.approx(rect.src_wh, abs=4)
    assert default.rectify_alpha == 0.0


def test_opencv_matrix_crop_rect_roundtrip(tmp_path):
    """crop_rect written as a raw FileStorage !!opencv-matrix (dt: i) loads
    the same as a plain list."""
    calib = _crop_calib(tmp_path)
    plain = build_rectification(_config(_write(tmp_path, calib)), "test")
    x0, y0, w, h = CROP
    ocv = copy.deepcopy(calib)
    ocv["crop_rect"] = None
    text = yaml.safe_dump(ocv)
    text = text.replace(
        "crop_rect: null",
        "crop_rect: !!opencv-matrix\n"
        "  rows: 1\n  cols: 4\n  dt: i\n"
        f"  data: [{x0}, {y0}, {w}, {h}]",
    )
    p = tmp_path / "ocv.yaml"
    p.write_text(text)
    tagged = build_rectification(_config(str(p)), "test")
    assert tagged.model == plain.model
    np.testing.assert_array_equal(tagged.mapLx, plain.mapLx)


def test_a_file_written_by_opencv_loads_like_the_plain_one(tmp_path):
    """FileStorage starts its file with ``%YAML:1.0``, which is no YAML."""
    plain = load_calib(str(EXAMPLE_DIR / CALIB))
    path = str(tmp_path / "opencv.yaml")
    storage = cv2.FileStorage(path, cv2.FILE_STORAGE_WRITE)
    for key, value in plain.items():
        storage.write(key, value)
    storage.release()
    with open(path) as f:
        assert f.readline() == "%YAML:1.0\n"
    written = load_calib(path)
    assert written.keys() == plain.keys()
    for key, value in plain.items():
        np.testing.assert_array_equal(written[key], value, err_msg=key)


@pytest.mark.parametrize(
    "matrix",
    [
        "{rows: 3, cols: 3, dt: d}",
        "{rows: 1, cols: 3, dt: d, data: [a, b, c]}",
        "{rows: x, cols: 3, dt: d, data: [1, 2, 3]}",
    ],
    ids=["no data", "not numbers", "no row count"],
)
def test_a_malformed_matrix_is_a_calibration_error_that_names_the_file(
    tmp_path, matrix
):
    path = tmp_path / "calib.yaml"
    path.write_text(f"%YAML:1.0\n---\nK1: !!opencv-matrix {matrix}\n")
    with pytest.raises(ConfigError, match=r"calib\.yaml.* holds a malformed matrix"):
        load_calib(str(path))


# -- a camera's separate picture -------------------------------------------------

PICTURE = (1280, 800)


def test_an_undistorted_picture_comes_out_unchanged():
    K = [[500.0, 0.0, 639.5], [0.0, 500.0, 399.5], [0.0, 0.0, 1.0]]
    map_x, map_y, model = picture_undistortion(
        K, [0.0] * 5, np.eye(3), PICTURE, alpha=0.0
    )
    xs, ys = np.meshgrid(np.arange(PICTURE[0]), np.arange(PICTURE[1]))
    np.testing.assert_allclose(map_x, xs, atol=1e-3)
    np.testing.assert_allclose(map_y, ys, atol=1e-3)
    assert (model.width, model.height) == PICTURE
    assert model.fx == pytest.approx(500.0, abs=0.5) and model.fx == model.fy


def test_a_wide_lens_gives_square_pixels_and_no_pixel_outside_the_lens():
    """Also with the small rotation into the left rectified eye's frame."""
    K = [[566.0, 0.0, 634.8], [0.0, 566.0, 392.9], [0.0, 0.0, 1.0]]
    barrel = [-0.3, 0.09, 0.0, 0.0, -0.012]
    a = np.radians(1.0)
    R = np.array(
        [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
    )
    map_x, map_y, model = picture_undistortion(K, barrel, R, PICTURE, alpha=0.0)
    assert model.fx == model.fy
    assert map_x.min() >= 0 and map_x.max() <= PICTURE[0] - 1
    assert map_y.min() >= 0 and map_y.max() <= PICTURE[1] - 1


def test_a_picture_sensor_that_does_not_see_where_the_output_looks_is_refused():
    """Zooming in cannot bring a view of 70 degrees to the side into a lens
    that looks ahead. With alpha above 0 the unseen part is left black."""
    size = (320, 200)
    K = [[125.0, 0.0, 159.5], [0.0, 125.0, 99.5], [0.0, 0.0, 1.0]]
    a = np.radians(70.0)
    R = np.array(
        [[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]]
    )
    with pytest.raises(ConfigError, match="cannot fill the output at rectify_alpha 0"):
        picture_undistortion(K, [0.0] * 5, R, size, alpha=0.0)
    picture_undistortion(K, [0.0] * 5, R, size, alpha=1.0)
