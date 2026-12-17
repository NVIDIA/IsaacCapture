# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rigid-transform and convention validation, calibration parameters and frame size, fixed extrinsics."""

import copy

import numpy as np
import pytest
import synth

import egocap_to_human1m as converter


def _convert(take, out, delivery):
    return converter.convert(take, out, metadata=delivery)


def _blocked(report, out_dir, *codes):
    assert not report.ok
    assert set(codes) <= synth.blocking_codes(report), synth.codes(report)
    assert not out_dir.exists() and synth.leftovers(out_dir.parent) == []


def _scaled():
    m = np.eye(4)
    m[:3, :3] *= 1.01
    return m.tolist()


def _reflection():
    m = np.eye(4)
    m[0, 0] = -1.0
    return m.tolist()


def _bad_row():
    m = np.eye(4)
    m[3] = [0, 0, 0.5, 1.0]
    return m.tolist()


def _nan():
    m = np.eye(4)
    m[0, 3] = float("nan")
    return m.tolist()


BAD = {"scaled": _scaled, "reflection": _reflection, "bottom_row": _bad_row, "nan": _nan}


@pytest.mark.parametrize("kind", BAD)
def test_non_rigid_head_T_camera_blocks(make_take, out_dir, delivery, kind):
    delivery["transforms"]["head_T_camera"] = BAD[kind]()
    _blocked(_convert(make_take(), out_dir, delivery), out_dir, "evidence.missing")


_MALFORMED = pytest.mark.xfail(
    strict=True,
    reason="a present but malformed transform is treated like an absent one: the hand geometry is delivered as "
    "unavailable with a warning instead of the take being blocked",
)


@_MALFORMED
@pytest.mark.parametrize("kind", BAD)
def test_non_rigid_controller_T_glove_blocks(make_take, out_dir, delivery, kind):
    delivery["transforms"]["controller_T_glove"]["right"] = BAD[kind]()
    report = _convert(make_take(), out_dir, delivery)
    _blocked(report, out_dir, "evidence.missing")
    assert any(f.detail.get("evidence") == "controller_to_glove_offsets" for f in report.takes[0].findings)


@_MALFORMED
def test_non_rigid_joint_basis_and_wrong_shape_block(make_take, out_dir, delivery):
    take = make_take()
    basis = np.broadcast_to(np.eye(4), (21, 4, 4)).copy()
    basis[5, :3, :3] *= 2.0
    delivery["transforms"]["joint_basis"] = basis.tolist()
    _blocked(_convert(take, out_dir, delivery), out_dir, "evidence.missing")
    delivery["transforms"]["joint_basis"] = basis[:20].tolist()
    _blocked(_convert(take, out_dir, delivery), out_dir, "evidence.missing")


def test_session_extrinsics_must_be_rigid_too(make_take, out_dir, delivery):
    take = make_take()
    path = take.parent / "head_camera_extrinsics.json"
    import json
    import os
    import stat

    os.chmod(path, stat.S_IMODE(path.stat().st_mode) | stat.S_IWUSR)
    path.write_text(json.dumps({"T_headset_camera_openxr": _scaled()}))
    _blocked(_convert(take, out_dir, delivery), out_dir, "evidence.missing")


@_MALFORMED
@pytest.mark.parametrize("convention", [None, "unity", "OpenXR"])
def test_explicit_transforms_need_the_openxr_convention(make_take, out_dir, delivery, convention):
    if convention is None:
        delivery["transforms"].pop("convention")
    else:
        delivery["transforms"]["convention"] = convention
    _blocked(_convert(make_take(), out_dir, delivery), out_dir, "evidence.missing")


def test_explicit_rigid_head_T_camera_is_used(make_take, out_dir, delivery):
    explicit = synth.rigid([0.0, 0.1, 0.0], [0.0, 0.1, 0.05])
    delivery["transforms"]["head_T_camera"] = explicit.tolist()
    assert _convert(make_take(), out_dir, delivery).ok
    pos = synth.column(synth.read_data(out_dir / "shard-0000"), "observation.state.camera_position")
    assert pos[3] == pytest.approx((synth.head_pose(3 / 30) @ explicit)[:3, 3], abs=1e-5)


def test_explicit_21_joint_basis_is_applied(make_take, out_dir, delivery):
    basis = np.broadcast_to(np.eye(4), (21, 4, 4)).copy()
    basis[:] = synth.rigid([0, 0, 0.3], [0, 0, 0])
    delivery["transforms"]["joint_basis"] = basis.tolist()
    assert _convert(make_take(), out_dir, delivery).ok


def _episode(out_dir):
    return synth.read_episodes(out_dir / "shard-0000").to_pylist()[0]


@pytest.mark.parametrize(
    ("model", "coeffs", "names"),
    [
        ("pinhole", (0.1, -0.02, 0.001, 0.002, 0.003), ["k1", "k2", "p1", "p2", "k3"]),
        ("fisheye", (0.1, 0.01, 0.002, 0.003), ["k1", "k2", "k3", "k4"]),
        ("pinhole", (), []),
    ],
)
def test_session_distortion_becomes_ordered_parameters(make_take, out_dir, delivery, model, coeffs, names):
    take = make_take(synth.Spec(model=model, dist_coeffs=coeffs))
    assert _convert(take, out_dir, delivery).ok
    row = _episode(out_dir)
    for view, size in (("main", (64, 48)), ("wrist_left", (80, 60))):
        assert row[f"camera_model/{view}"] == model
        assert row[f"camera_intrinsics_parameter_names/{view}"] == ["fx", "fy", "cx", "cy", *names]
        assert row[f"camera_intrinsics/{view}"] == pytest.approx([50.0, 51.0, size[0] / 2, size[1] / 2, *coeffs])
    features = synth.read_info(out_dir / "shard-0000")["features"]
    assert features["camera_intrinsics/main"]["shape"] == [4 + len(names)]
    assert features["camera_intrinsics/main"]["frame"] == {"width": 64, "height": 48}
    assert features["camera_intrinsics/wrist_left"]["frame"] == {"width": 80, "height": 60}


def test_unknown_camera_model_is_unusable(make_take, out_dir, delivery):
    take = make_take(synth.Spec(model="kannala"))
    _blocked(_convert(take, out_dir, delivery), out_dir, "calibration.invalid")


def test_calibration_frame_must_equal_the_decoded_video_size(make_take, out_dir, delivery):
    take = make_take(synth.Spec(intrinsics_size=(128, 96)))  # e.g. calibrated at another resolution
    report = _convert(take, out_dir, delivery)
    _blocked(report, out_dir, "calibration.invalid")
    assert "128x96" in next(f.message for f in report.takes[0].findings if f.code == "calibration.invalid")


def test_explicit_calibration_needs_a_frame_that_matches(make_take, out_dir, delivery):
    take = make_take()

    def entry(frame):
        out = {"model": "pinhole", "parameter_names": ["fx", "fy", "cx", "cy"], "intrinsics": [50.0, 51.0, 32.0, 24.0]}
        return out if frame is None else {**out, "frame": frame}

    delivery["calibration"] = {"main": entry(None), "wrist_left": entry({"width": 80, "height": 60})}
    _blocked(_convert(take, out_dir, delivery), out_dir, "calibration.invalid")
    delivery["calibration"]["main"] = entry({"width": 63, "height": 48})
    _blocked(_convert(take, out_dir, delivery), out_dir, "calibration.invalid")
    delivery["calibration"]["main"] = entry({"width": 64, "height": 48})
    assert _convert(take, out_dir, delivery).ok
    assert _episode(out_dir)["camera_intrinsics/main"] == [50.0, 51.0, 32.0, 24.0]


def test_explicit_calibration_may_leave_a_view_null_with_a_warning(make_take, out_dir, delivery):
    delivery["calibration"] = {
        "main": {
            "model": "pinhole",
            "parameter_names": ["fx", "fy", "cx", "cy"],
            "intrinsics": [50.0, 51.0, 32.0, 24.0],
            "frame": {"width": 64, "height": 48},
        }
    }
    report = _convert(make_take(), out_dir, delivery)
    assert report.ok
    assert [f.message for f in report.takes[0].findings if f.code == "backfill.calibration"] == [
        "observation.images.wrist_left calibration unavailable; delivered as null"
    ]


def test_fixed_extrinsics_are_delivered(make_take, out_dir, delivery):
    t = synth.rigid([0.0, 0.0, 0.2], [0.1, 0.0, 0.02])
    delivery["extrinsics"] = {"T_main_wrist_left": t.tolist()}
    assert _convert(make_take(), out_dir, delivery).ok
    assert _episode(out_dir)["camera_extrinsics/T_main_wrist_left"] == pytest.approx(t.ravel().tolist())


@pytest.mark.parametrize(
    "extrinsics",
    [
        {"T_main_wrist_left": _scaled()},
        {"T_main_wrist_right": np.eye(4).tolist()},  # not a delivered view
        {"T_main_main": np.eye(4).tolist()},
        {"main_T_wrist": np.eye(4).tolist()},
        {"T_main_wrist_left": np.eye(3).tolist()},
    ],
    ids=["non_rigid", "undelivered_view", "same_view", "bad_name", "wrong_shape"],
)
def test_invalid_fixed_extrinsics_block(make_take, out_dir, delivery, extrinsics):
    delivery["extrinsics"] = copy.deepcopy(extrinsics)
    _blocked(_convert(make_take(), out_dir, delivery), out_dir, "calibration.invalid")
