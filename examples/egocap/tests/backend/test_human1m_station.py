# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The station's calibration files read into a Human-1M take's inputs, built with the real writers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from egocap.calibration.camera_lag import CAMERA_LAG_KEY, TRACKING_LATENCY_KEY, CameraLagError
from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    OPENXR_POSES,
    POSE_SOURCE_KEY,
    WRIST_OFFSETS,
    CalibrationFileError,
    Intrinsics,
)
from egocap.calibration.frames import R_OPENXR_FROM_FLU, homogeneous, openxr_poses_to_flu
from egocap.calibration.wrist_offset import (
    SIDES,
    SKELETON_IN_WRIST,
    WristOffset,
    joints_in_wrist,
    offsets_record,
    wrist_in_controller,
)
from egocap.recording.episode_store import VideoSourceSpec
from egocap_web import human1m_station as station
from egocap_web.human1m_station import StationInputsError
from egocap_web.operator_settings import EPISODE_WRITER_ENV
from egocap_web.recording_adapter import MANUS_GLOVE_SPEC, PICO_CONTROLLER_SPEC
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import NumericSample, PixelFormat, ServiceConfig, StateError, VideoSample
from recording_service.human1m_fields import HAND_LABEL_FIELDS, ViewIntrinsics
from recording_service.human1m_recorder import Human1MDataRecorder
from recording_service.recorder import TakeContext

from .test_recording_session import ALWAYS_READY

_OFFSETS = {
    "left": WristOffset(rot_deg=(10.0, -20.0, 30.0), trans_m=(0.01, -0.02, 0.03)),
    "right": WristOffset(rot_deg=(-15.0, 25.0, 5.0), trans_m=(-0.03, 0.02, 0.01)),
}
_P = homogeneous(R_OPENXR_FROM_FLU, np.zeros(3))


def _rigid(seed: int) -> np.ndarray:
    """A deterministic rigid pose with a generic rotation and translation."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return homogeneous(q, rng.normal(size=3))


def _head_record(**changes) -> dict:
    """A head-camera extrinsics record shaped as the solver writes it, with the two spellings of one pose."""
    flu = _rigid(1)
    record = {
        POSE_SOURCE_KEY: OPENXR_POSES,
        "camera": "cam0",
        "T_headset_camera": flu.tolist(),
        "T_headset_camera_openxr": (_P @ flu).tolist(),
    }
    record.update(changes)
    return record


def _write(path: Path, record: dict) -> Path:
    """Write ``record`` as JSON and return the path."""
    path.write_text(json.dumps(record))
    return path


def _wrist_record(**changes) -> dict:
    """A wrist-offsets record from the real writer."""
    record = offsets_record(_OFFSETS, n_samples=5)
    record.update(changes)
    return record


def test_head_extrinsics_returns_the_openxr_pose_and_the_file_hash(tmp_path):
    record = _head_record()
    path = _write(tmp_path / HEAD_EXTRINSICS, record)
    pose, _, digest = station.head_extrinsics(path, "cam0")
    np.testing.assert_allclose(pose, np.asarray(record["T_headset_camera_openxr"]))
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def test_head_extrinsics_returns_the_record_from_the_same_read(tmp_path):
    record = _head_record()
    path = _write(tmp_path / HEAD_EXTRINSICS, record)
    _, parsed, digest = station.head_extrinsics(path, "cam0")
    assert parsed == json.loads(path.read_text())
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()


def test_head_extrinsics_refuses_no_camera_and_names_the_file(tmp_path):
    path = _write(tmp_path / HEAD_EXTRINSICS, _head_record())
    with pytest.raises(StationInputsError, match=rf"{HEAD_EXTRINSICS}.*assign it"):
        station.head_extrinsics(path, None)


def test_head_extrinsics_refuses_an_unstamped_file_with_its_remedy(tmp_path):
    record = {k: v for k, v in _head_record().items() if k != "camera"}
    path = _write(tmp_path / HEAD_EXTRINSICS, record)
    with pytest.raises(StationInputsError, match="not stamped for camera 'cam0'.*calibrate this camera"):
        station.head_extrinsics(path, "cam0")


def _scaled(flu: np.ndarray) -> list:
    """``flu`` with its rotation scaled, so it is orthogonal-looking nowhere."""
    out = flu.copy()
    out[:3, :3] *= 1.5
    return out.tolist()


def _reflected(flu: np.ndarray) -> list:
    """``flu`` with one rotation axis mirrored: orthonormal but left-handed."""
    out = flu.copy()
    out[:3, 0] *= -1
    return out.tolist()


def _zeroed(flu: np.ndarray) -> list:
    """``flu`` with a zero rotation."""
    out = flu.copy()
    out[:3, :3] = 0.0
    return out.tolist()


def _bad_bottom_row(flu: np.ndarray) -> list:
    """``flu`` with a projective bottom row."""
    out = flu.copy()
    out[3] = [0.0, 0.0, 0.5, 1.0]
    return out.tolist()


@pytest.mark.parametrize("breaker", [_scaled, _reflected, _zeroed, _bad_bottom_row])
@pytest.mark.parametrize("which", ["flu", "openxr"])
def test_head_extrinsics_refuses_a_consistent_pair_that_is_not_rigid(tmp_path, breaker, which):
    flu = _rigid(1)
    # Break one spelling and derive the other from it, so the pair agrees and only rigidity can refuse it.
    broken = np.asarray(breaker(flu))
    pair = (
        {"T_headset_camera": broken.tolist(), "T_headset_camera_openxr": (_P @ broken).tolist()}
        if which == "flu"
        else {
            "T_headset_camera": (np.linalg.pinv(_P) @ broken).tolist(),
            "T_headset_camera_openxr": broken.tolist(),
        }
    )
    path = _write(tmp_path / HEAD_EXTRINSICS, _head_record(**pair))
    with pytest.raises(StationInputsError, match="not a rigid 4x4 pose; calibrate again"):
        station.head_extrinsics(path, "cam0")


@pytest.mark.parametrize(
    ("record", "camera", "match"),
    [
        (_head_record(**{POSE_SOURCE_KEY: None}), "cam0", "does not state its pose source: calibrate again"),
        (_head_record(**{POSE_SOURCE_KEY: "other"}), "cam0", "another tracking source.*calibrate again"),
        (_head_record(), "cam1", "was solved for camera.*calibrate this camera"),
        (_head_record(T_headset_camera_openxr=np.eye(4).tolist()), "cam0", "disagree; calibrate again"),
        (_head_record(T_headset_camera_openxr=np.eye(3).tolist()), "cam0", "not a rigid 4x4 pose"),
        (_head_record(T_headset_camera=[[float("nan")] * 4] * 4), "cam0", "not a rigid 4x4 pose"),
        (_head_record(T_headset_camera="nope"), "cam0", "missing or not a matrix"),
        (_head_record(T_headset_camera=[[1, 2], [3]]), "cam0", "missing or not a matrix"),
        ({k: v for k, v in _head_record().items() if k != "T_headset_camera"}, "cam0", "missing or not a matrix"),
        (_head_record(schema_version=999), "cam0", "update the software.*calibrate again"),
    ],
    ids=[
        "no-pose-source",
        "other-pose-source",
        "other-camera",
        "inconsistent-pair",
        "not-4x4",
        "nan",
        "not-a-matrix",
        "ragged",
        "missing-key",
        "newer-layout",
    ],
)
def test_head_extrinsics_refuses_a_file_it_cannot_trust(tmp_path, record, camera, match):
    path = _write(tmp_path / HEAD_EXTRINSICS, record)
    with pytest.raises(StationInputsError, match=match):
        station.head_extrinsics(path, camera)


def test_head_extrinsics_refuses_a_missing_file(tmp_path):
    with pytest.raises(StationInputsError, match="calibrate again"):
        station.head_extrinsics(tmp_path / HEAD_EXTRINSICS, "cam0")


def test_glove_offsets_equal_the_axis_turn_wrist_and_skeleton_seat(tmp_path):
    path = _write(tmp_path / WRIST_OFFSETS, _wrist_record())
    glove, digest = station.glove_offsets(path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert set(glove) == set(SIDES)
    for side in SIDES:
        expected = _P @ wrist_in_controller(_OFFSETS[side]) @ SKELETON_IN_WRIST[side]
        np.testing.assert_allclose(glove[side], expected, atol=1e-9)


@pytest.mark.parametrize("side", SIDES)
def test_glove_offsets_put_take_joints_where_the_calibration_puts_them(tmp_path, side):
    glove, _ = station.glove_offsets(_write(tmp_path / WRIST_OFFSETS, _wrist_record()))
    controller_openxr = _rigid(7)
    rng = np.random.default_rng(3)
    local = np.tile(np.eye(4), (25, 1, 1))
    local[:, :3, 3] = rng.normal(size=(25, 3)) * 0.05
    # The calibration's own route: conjugate the controller into FLU, seat the wrist, read the joints.
    controller_flu = openxr_poses_to_flu(controller_openxr)
    wrist_flu = controller_flu @ wrist_in_controller(_OFFSETS[side])
    joints = joints_in_wrist(side, local)
    flu_points = joints @ wrist_flu[:3, :3].T + wrist_flu[:3, 3]
    expected = flu_points @ R_OPENXR_FROM_FLU.T
    # The take's route: recorded OpenXR controller pose, the delivered transform, the take-style local position.
    homog = np.concatenate([local[:, :3, 3], np.ones((25, 1))], axis=1)
    actual = (controller_openxr @ glove[side] @ homog.T).T[:, :3]
    np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_glove_offsets_refuse_another_pose_source(tmp_path):
    path = _write(tmp_path / WRIST_OFFSETS, _wrist_record(**{POSE_SOURCE_KEY: "other"}))
    with pytest.raises(StationInputsError, match="another tracking source.*calibrate again"):
        station.glove_offsets(path)


def test_glove_offsets_refuse_a_missing_hand_entry(tmp_path):
    record = _wrist_record()
    del record["left"]
    with pytest.raises(StationInputsError, match="left hand's entry is missing.*calibrate again"):
        station.glove_offsets(_write(tmp_path / WRIST_OFFSETS, record))


def test_glove_offsets_refuse_a_missing_file(tmp_path):
    with pytest.raises(StationInputsError, match="calibrate again"):
        station.glove_offsets(tmp_path / WRIST_OFFSETS)


def test_load_station_reads_both_files_with_their_hashes(tmp_path):
    head = _write(tmp_path / HEAD_EXTRINSICS, _head_record())
    wrist = _write(tmp_path / WRIST_OFFSETS, _wrist_record())
    loaded = station.load_station(tmp_path, "cam0")
    assert loaded.sha256 == {
        HEAD_EXTRINSICS: hashlib.sha256(head.read_bytes()).hexdigest(),
        WRIST_OFFSETS: hashlib.sha256(wrist.read_bytes()).hexdigest(),
    }
    assert loaded.head_T_camera.shape == (4, 4)
    assert loaded.head_record == json.loads(head.read_text())
    assert set(loaded.controller_T_glove) == set(SIDES)


def _calibration_dir(path: Path) -> Path:
    """``path`` holding valid head-camera and wrist-offset files."""
    path.mkdir(parents=True, exist_ok=True)
    _write(path / HEAD_EXTRINSICS, _head_record())
    _write(path / WRIST_OFFSETS, _wrist_record())
    return path


def test_station_inputs_supplies_the_files_the_basis_and_declares_the_labels_unavailable(tmp_path):
    loaded = station.load_station(_calibration_dir(tmp_path), "cam0")
    inputs = station.station_inputs(lambda: tmp_path, lambda: "cam0")(_MANIFEST)
    np.testing.assert_allclose(inputs.head_T_camera, loaded.head_T_camera)
    assert set(inputs.controller_T_glove) == set(SIDES)
    np.testing.assert_array_equal(inputs.joint_basis, station.JOINT_BASIS)
    assert inputs.hand_evidence is None
    assert inputs.unavailable_fields == HAND_LABEL_FIELDS and inputs.labels_unavailable
    assert inputs.missing() == []


def test_the_joint_basis_is_the_identity_and_each_take_gets_its_own_copy(tmp_path):
    _calibration_dir(tmp_path)
    provide = station.station_inputs(lambda: tmp_path, lambda: "cam0")
    first, second = provide(_MANIFEST).joint_basis, provide(_MANIFEST).joint_basis
    np.testing.assert_array_equal(first, np.broadcast_to(np.eye(4), (21, 4, 4)))
    first[0, 0, 0] = 5.0
    assert second[0, 0, 0] == 1.0 and station.JOINT_BASIS[0, 0, 0] == 1.0


def test_station_inputs_reads_the_files_again_on_every_call(tmp_path):
    _calibration_dir(tmp_path)
    provide = station.station_inputs(lambda: tmp_path, lambda: "cam0")
    first = provide(_MANIFEST).head_T_camera
    flu = _rigid(2)
    _write(
        tmp_path / HEAD_EXTRINSICS,
        _head_record(T_headset_camera=flu.tolist(), T_headset_camera_openxr=(_P @ flu).tolist()),
    )
    assert not np.allclose(provide(_MANIFEST).head_T_camera, first)


def test_station_inputs_raises_the_station_refusal_for_a_file_it_will_not_build_on(tmp_path):
    _calibration_dir(tmp_path)
    (tmp_path / WRIST_OFFSETS).unlink()
    with pytest.raises(StationInputsError, match="calibrate again"):
        station.station_inputs(lambda: tmp_path, lambda: "cam0")(_MANIFEST)


def _coordinator(root: Path, calibration: Path, camera="cam0", recorded="cam0") -> RecordingSessionCoordinator:
    """A coordinator on the normal path: the Human-1M format, with the station's provider and nothing patched."""
    config = ServiceConfig(
        output_root=root / "out",
        numeric_sources=(PICO_CONTROLLER_SPEC, MANUS_GLOVE_SPEC),
        video_sources=(VideoSourceSpec(recorded, 64, 48, 30.0),),
    )
    return RecordingSessionCoordinator(
        lambda: config,
        queue_capacity=8,
        readiness_check=ALWAYS_READY,
        human1m_inputs=station.station_inputs(lambda: calibration, lambda: camera),
    )


async def _refusal(coordinator: RecordingSessionCoordinator) -> str:
    """Open a session, try a take, and return the refusal text with the service left idle."""
    await coordinator.open()
    coordinator.set_task("t")
    with pytest.raises(StateError) as failure:
        await coordinator.start_episode()
    return str(failure.value)


def _written(root: Path) -> set[str]:
    """Every take-level entry under the output root: nothing but the session scaffolding may be there."""
    return {
        p.name for p in (root / "out").rglob("*") if p.name.startswith("episode_") or p.name == "identity.json"
    }


async def test_a_take_through_the_coordinator_names_the_file_the_station_refuses(tmp_path, monkeypatch):
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    calibration = _calibration_dir(tmp_path / "cal")
    (calibration / WRIST_OFFSETS).unlink()
    coordinator = _coordinator(tmp_path, calibration)
    text = await _refusal(coordinator)
    assert WRIST_OFFSETS in text and "calibrate again" in text
    assert _written(tmp_path) == set()
    await coordinator.close()


async def test_a_calibration_replaced_between_takes_is_re_read_by_the_second(tmp_path, monkeypatch):
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    calibration = _calibration_dir(tmp_path / "cal")
    (calibration / WRIST_OFFSETS).unlink()
    coordinator = _coordinator(tmp_path, calibration)
    assert "calibrate again" in await _refusal(coordinator)
    _write(calibration / WRIST_OFFSETS, _wrist_record(**{POSE_SOURCE_KEY: "other"}))
    with pytest.raises(StateError, match=rf"{WRIST_OFFSETS}.*another tracking source"):
        await coordinator.start_episode()
    await coordinator.close()


def test_station_inputs_use_the_ego_camera_as_the_reference_view_and_hold_the_files_to_it(tmp_path):
    _calibration_dir(tmp_path)
    assert station.station_inputs(lambda: tmp_path, lambda: "cam0")(_MANIFEST).reference_view == "cam0"
    # The head-camera file is stamped cam0, so a different ego camera, even one called head, is refused.
    with pytest.raises(StationInputsError, match="cam0.*calibrate"):
        station.station_inputs(lambda: tmp_path, lambda: "head")(_MANIFEST)


def test_station_inputs_resolve_the_ego_camera_once_per_take(tmp_path):
    _calibration_dir(tmp_path)
    asked = []

    def ego():
        asked.append(1)
        return "cam0"

    station.station_inputs(lambda: tmp_path, ego)(_MANIFEST)
    assert len(asked) == 1


_MANIFEST = SimpleNamespace(
    sources=[
        {"kind": "numeric", "name": "pico_controller"},
        {"kind": "video", "name": "cam0", "width": 64, "height": 48},
        {"kind": "video", "name": "side", "width": 64, "height": 48},
    ]
)


def _lag_inputs(tmp_path, tracking_latency=None, **record):
    """The provider's inputs for a head file carrying ``record`` extras, recorded under ``tracking_latency``."""
    _write(tmp_path / HEAD_EXTRINSICS, _head_record(**record))
    _write(tmp_path / WRIST_OFFSETS, _wrist_record())
    return station.station_inputs(lambda: tmp_path, lambda: "cam0", tracking_latency)(_MANIFEST)


def test_station_inputs_provenance_is_the_file_hashes_and_the_lag_taken_off(tmp_path):
    inputs = _lag_inputs(tmp_path, **{CAMERA_LAG_KEY: 0.031})
    assert inputs.provenance == {
        "calibration_sha256": {
            HEAD_EXTRINSICS: hashlib.sha256((tmp_path / HEAD_EXTRINSICS).read_bytes()).hexdigest(),
            WRIST_OFFSETS: hashlib.sha256((tmp_path / WRIST_OFFSETS).read_bytes()).hexdigest(),
        },
        "camera_lag_taken_off_s": 0.031,
    }


def test_a_lag_stored_without_its_latency_is_used_as_stored_for_every_camera(tmp_path):
    inputs = _lag_inputs(tmp_path, {"pico_controller": 0.05}, **{CAMERA_LAG_KEY: 0.03})
    assert inputs.offsets == {"cam0": pytest.approx(-0.03), "side": pytest.approx(-0.03)}
    assert inputs.provenance["camera_lag_taken_off_s"] == pytest.approx(0.03)


def test_a_lag_stored_with_the_latency_it_was_measured_under_is_unchanged_when_it_matches(tmp_path):
    inputs = _lag_inputs(tmp_path, {"pico_controller": 0.05}, **{CAMERA_LAG_KEY: 0.03, TRACKING_LATENCY_KEY: 0.05})
    assert inputs.offsets == {"cam0": pytest.approx(-0.03), "side": pytest.approx(-0.03)}


def test_a_lag_is_shifted_by_how_far_the_recorded_latency_differs_from_the_solved_one(tmp_path):
    inputs = _lag_inputs(tmp_path, {"pico_controller": 0.08}, **{CAMERA_LAG_KEY: 0.03, TRACKING_LATENCY_KEY: 0.05})
    assert inputs.offsets["cam0"] == pytest.approx(-(0.03 + (0.08 - 0.05)))
    assert inputs.provenance["camera_lag_taken_off_s"] == pytest.approx(0.06)


def test_an_unconfigured_tracking_latency_counts_as_zero(tmp_path):
    inputs = _lag_inputs(tmp_path, None, **{CAMERA_LAG_KEY: 0.03, TRACKING_LATENCY_KEY: 0.05})
    assert inputs.offsets["cam0"] == pytest.approx(-(0.03 + (0.0 - 0.05)))


def test_no_stated_lag_means_no_offsets_and_zero_taken_off(tmp_path):
    inputs = _lag_inputs(tmp_path, {"pico_controller": 0.05})
    assert inputs.offsets == {} and inputs.provenance["camera_lag_taken_off_s"] == 0.0


def test_an_unusable_lag_rule_failure_is_a_station_refusal(tmp_path, monkeypatch):
    def refuse(record, recorded_under):
        raise CameraLagError("latency unknown")

    monkeypatch.setattr(station, "camera_lag_of_take", refuse)
    with pytest.raises(StationInputsError, match="latency unknown"):
        _lag_inputs(tmp_path, **{CAMERA_LAG_KEY: 0.03})


def test_the_provided_offsets_pair_a_delayed_camera_with_tracking_at_the_right_time(tmp_path):
    lag = 0.04
    inputs = _lag_inputs(tmp_path, **{CAMERA_LAG_KEY: lag})
    ctx = TakeContext(
        tmp_path / "p",
        _MANIFEST,
        (PICO_CONTROLLER_SPEC, MANUS_GLOVE_SPEC),
        (VideoSourceSpec("cam0", 64, 48, 30.0), VideoSourceSpec("side", 64, 48, 30.0)),
    )
    aligner = Human1MDataRecorder(ctx, inputs)._aligner
    image = np.zeros((48, 64, 3), np.uint8)
    rows = []
    # The picture of the instant 100.0 is stamped 100.0 + lag; tracking carries the true instant's value.
    for source in ("cam0", "side"):
        rows += aligner.push(VideoSample(source, image, PixelFormat.RGB8, 100.0 + lag, 100.0 + lag))
    for source in ("pico_controller", "manus_glove"):
        for t, value in ((99.9, 1.0), (100.0, 2.0), (100.1, 3.0)):
            rows += aligner.push(NumericSample(source, t, t, {"v": value}, continuity=("clock_mapping", 1)))
    rows += aligner.finish()
    assert rows[0].numeric["pico_controller"].exact
    assert rows[0].numeric["pico_controller"].before.fields["v"] == 2.0


async def test_the_coordinator_admits_against_the_ego_camera_not_a_camera_named_head(tmp_path, monkeypatch):
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    calibration = _calibration_dir(tmp_path / "cal")
    coordinator = _coordinator(tmp_path, calibration, camera="cam0", recorded="head")
    assert "reference camera 'cam0'" in await _refusal(coordinator)
    assert _written(tmp_path) == set()
    await coordinator.close()


async def test_the_coordinator_holds_the_files_to_the_ego_camera(tmp_path, monkeypatch):
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    calibration = _calibration_dir(tmp_path / "cal")
    coordinator = _coordinator(tmp_path, calibration, camera="head", recorded="head")
    text = await _refusal(coordinator)
    assert HEAD_EXTRINSICS in text and "cam0" in text and "calibrate" in text
    await coordinator.close()


# --- the ego camera's intrinsics ---------------------------------------------------------------------------------

_SIZE = (64, 48)
_DIST5 = [0.1, -0.2, 0.001, 0.002, 0.03]


def _intrinsics_record(size=_SIZE, dist=None, camera="cam0", model=None, **changes) -> dict:
    """An intrinsics record shaped as the solver writes it."""
    record = {
        "K": [[50.0, 0.0, 32.0], [0.0, 51.0, 24.0], [0.0, 0.0, 1.0]],
        "dist_coeffs": list(_DIST5) if dist is None else dist,
        "image_size_wh": list(size),
    }
    if camera is not None:
        record["camera"] = camera
    if model is not None:
        record["model"] = model
    record.update(changes)
    return record


def _corrected(size=_SIZE) -> Intrinsics:
    """The launcher's ideal camera for a corrected video: no distortion left."""
    record = {
        "K": [[40.0, 0.0, 32.0], [0.0, 41.0, 24.0], [0.0, 0.0, 1.0]],
        "dist_coeffs": [0.0] * 5,
        "image_size_wh": list(size),
    }
    return Intrinsics(np.asarray(record["K"]), np.zeros(5), size, record)


def test_ego_intrinsics_reads_the_stamped_file_for_the_delivered_size(tmp_path):
    path = _write(tmp_path / HEAD_INTRINSICS, _intrinsics_record())
    view, used = station.ego_intrinsics(path, "cam0", _SIZE, None)
    assert view == ViewIntrinsics(
        "pinhole",
        ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"),
        (50.0, 51.0, 32.0, 24.0, *_DIST5),
        64,
        48,
    )
    assert used == (HEAD_INTRINSICS, hashlib.sha256(path.read_bytes()).hexdigest())


def test_ego_intrinsics_is_none_without_a_file_and_without_a_corrected_record(tmp_path):
    assert station.ego_intrinsics(tmp_path / HEAD_INTRINSICS, "cam0", _SIZE, None) == (None, None)


def test_ego_intrinsics_refuses_a_file_that_cannot_be_read(tmp_path):
    path = tmp_path / HEAD_INTRINSICS
    path.write_text("{not json")
    with pytest.raises(StationInputsError, match=rf"{HEAD_INTRINSICS}.*calibrate again"):
        station.ego_intrinsics(path, "cam0", _SIZE, None)


def test_ego_intrinsics_refuses_a_file_that_is_not_intrinsics(tmp_path):
    path = _write(tmp_path / HEAD_INTRINSICS, _intrinsics_record(K="nope"))
    with pytest.raises(StationInputsError, match="K is not numeric; calibrate again"):
        station.ego_intrinsics(path, "cam0", _SIZE, None)


def test_ego_intrinsics_refuses_an_unreadable_path_that_is_not_absent(tmp_path):
    (tmp_path / HEAD_INTRINSICS).mkdir()
    with pytest.raises(StationInputsError, match="calibrate again"):
        station.ego_intrinsics(tmp_path / HEAD_INTRINSICS, "cam0", _SIZE, None)


def test_ego_intrinsics_refuses_a_file_stamped_for_another_camera(tmp_path):
    path = _write(tmp_path / HEAD_INTRINSICS, _intrinsics_record(camera="cam1"))
    with pytest.raises(StationInputsError, match="was solved for camera 'cam1'.*calibrate this camera"):
        station.ego_intrinsics(path, "cam0", _SIZE, None)


def test_ego_intrinsics_refuses_an_unstamped_file_with_its_remedy(tmp_path):
    path = _write(tmp_path / HEAD_INTRINSICS, _intrinsics_record(camera=None))
    with pytest.raises(StationInputsError, match="not stamped for camera 'cam0'.*calibrate this camera"):
        station.ego_intrinsics(path, "cam0", _SIZE, None)


def test_ego_intrinsics_refuses_a_file_for_another_picture_size(tmp_path):
    path = _write(tmp_path / HEAD_INTRINSICS, _intrinsics_record(size=(128, 96)))
    with pytest.raises(
        StationInputsError, match="128x96 picture and 'cam0' delivers 64x48: calibrate this camera again"
    ):
        station.ego_intrinsics(path, "cam0", _SIZE, None)


def test_corrected_video_uses_the_corrected_record_and_names_it_in_the_hashes(tmp_path):
    corrected = _corrected()
    view, used = station.ego_intrinsics(tmp_path / HEAD_INTRINSICS, "cam0", _SIZE, corrected)
    assert view.values[:4] == (40.0, 41.0, 32.0, 24.0) and view.values[4:] == (0.0,) * 5
    expected = hashlib.sha256(json.dumps(corrected.record, sort_keys=True).encode()).hexdigest()
    assert used == (station.RECTIFIED_CAMERA, expected) and station.RECTIFIED_CAMERA == "rectified_camera"


def test_corrected_video_is_used_even_when_a_station_file_stands_there(tmp_path):
    # The station file is for the lens; the corrected picture is of the ideal camera, so it is not consulted,
    # not even to refuse it for another camera or size.
    path = _write(tmp_path / HEAD_INTRINSICS, _intrinsics_record(camera="cam1", size=(1, 1)))
    view, used = station.ego_intrinsics(path, "cam0", _SIZE, _corrected())
    assert used[0] == station.RECTIFIED_CAMERA and view.values[0] == 40.0


def test_a_corrected_video_of_another_size_than_the_camera_delivers_is_refused(tmp_path):
    with pytest.raises(
        StationInputsError, match="corrected video of 'cam0' is 128x96 and it delivers 64x48: restart"
    ):
        station.ego_intrinsics(tmp_path / HEAD_INTRINSICS, "cam0", _SIZE, _corrected((128, 96)))


@pytest.mark.parametrize("count", [5, 8, 12, 14])
def test_pinhole_distortion_terms_are_named_in_the_writers_order(count):
    found = Intrinsics(np.diag([10.0, 20.0, 1.0]), np.arange(1.0, count + 1), _SIZE, {})
    view = station._view_intrinsics(found, _SIZE)
    terms = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4", "tau_x", "tau_y")
    assert view.model == "pinhole"
    assert view.parameter_names == ("fx", "fy", "cx", "cy", *terms[:count])
    assert view.values == (10.0, 20.0, 0.0, 0.0, *map(float, range(1, count + 1)))
    assert len(view.parameter_names) == len(view.values)


def test_fisheye_distortion_terms_are_four_radial_ones():
    found = Intrinsics(np.diag([10.0, 20.0, 1.0]), np.array([0.1, 0.2, 0.3, 0.4]), _SIZE, {}, model="fisheye")
    view = station._view_intrinsics(found, _SIZE)
    assert view.model == "fisheye"
    assert view.parameter_names == ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4")
    assert view.values[4:] == (0.1, 0.2, 0.3, 0.4)


def test_the_view_describes_the_delivered_size_not_the_solved_one():
    found = Intrinsics(np.diag([10.0, 20.0, 1.0]), np.zeros(5), (1, 1), {})
    view = station._view_intrinsics(found, (640, 480))
    assert (view.width, view.height) == (640, 480)


def _provided(tmp_path, corrected_camera=None, tracking_latency=None):
    """The provider's inputs over a valid station directory."""
    _calibration_dir(tmp_path)
    return (
        station.station_inputs(lambda: tmp_path, lambda: "cam0", tracking_latency, corrected_camera)
        if corrected_camera
        else station.station_inputs(lambda: tmp_path, lambda: "cam0", tracking_latency)
    )(_MANIFEST)


def test_station_inputs_without_an_intrinsics_file_supplies_none_and_hashes_two_files(tmp_path):
    inputs = _provided(tmp_path)
    assert inputs.intrinsics == {}
    assert set(inputs.provenance["calibration_sha256"]) == {HEAD_EXTRINSICS, WRIST_OFFSETS}


def test_station_inputs_with_an_intrinsics_file_supplies_it_for_the_ego_camera_and_hashes_it(tmp_path):
    path = _write(tmp_path / HEAD_INTRINSICS, _intrinsics_record())
    inputs = _provided(tmp_path)
    assert set(inputs.intrinsics) == {"cam0"} and inputs.intrinsics["cam0"].width == 64
    assert (
        inputs.provenance["calibration_sha256"][HEAD_INTRINSICS] == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert inputs.reference_view == "cam0"


def test_station_inputs_with_a_corrected_camera_records_it_instead_of_the_file(tmp_path):
    _write(tmp_path / HEAD_INTRINSICS, _intrinsics_record())
    asked = []

    def corrected(camera):
        asked.append(camera)
        return _corrected()

    inputs = _provided(tmp_path, corrected)
    assert asked == ["cam0"]
    hashes = inputs.provenance["calibration_sha256"]
    assert station.RECTIFIED_CAMERA in hashes and HEAD_INTRINSICS not in hashes
    assert inputs.intrinsics["cam0"].values[0] == 40.0


def test_station_inputs_with_no_corrected_record_for_the_camera_reads_the_file(tmp_path):
    _write(tmp_path / HEAD_INTRINSICS, _intrinsics_record())
    inputs = _provided(tmp_path, lambda camera: None)
    assert HEAD_INTRINSICS in inputs.provenance["calibration_sha256"]


def test_a_corrected_record_that_cannot_be_read_is_a_station_refusal(tmp_path):
    def corrected(camera):
        raise CalibrationFileError("streams state: image_size_wh is missing")

    with pytest.raises(
        StationInputsError, match="corrected video of 'cam0' is not described by the launcher: .*streams state"
    ):
        _provided(tmp_path, corrected)


def test_a_corrected_record_of_another_size_than_the_manifest_declares_is_refused(tmp_path):
    with pytest.raises(StationInputsError, match="restart the capture"):
        _provided(tmp_path, lambda camera: _corrected((128, 96)))


def test_an_ego_camera_the_manifest_does_not_record_has_no_intrinsics_and_no_size_error(tmp_path):
    # The missing camera is the admission's refusal; the provider neither invents a 0x0 size nor reads a lens.
    _calibration_dir(tmp_path)
    _write(tmp_path / HEAD_INTRINSICS, _intrinsics_record())
    manifest = SimpleNamespace(sources=[{"kind": "numeric", "name": "pico_controller"}])
    inputs = station.station_inputs(lambda: tmp_path, lambda: "cam0")(manifest)
    assert inputs.intrinsics == {} and inputs.reference_view == "cam0"
    assert HEAD_INTRINSICS not in inputs.provenance["calibration_sha256"]
    assert inputs.offsets == {}


def test_a_corrected_record_for_an_ego_camera_the_manifest_does_not_record_is_not_held_to_a_size(tmp_path):
    _calibration_dir(tmp_path)
    manifest = SimpleNamespace(sources=[{"kind": "video", "name": "side", "width": 64, "height": 48}])
    provide = station.station_inputs(lambda: tmp_path, lambda: "cam0", None, lambda camera: _corrected((128, 96)))
    inputs = provide(manifest)
    assert inputs.intrinsics == {}
    assert "rectified_camera" not in inputs.provenance["calibration_sha256"]


def test_the_calibration_directory_is_resolved_once_per_take(tmp_path):
    _calibration_dir(tmp_path)
    asked = []

    def directory():
        asked.append(1)
        return tmp_path

    provide = station.station_inputs(directory, lambda: "cam0")
    provide(_MANIFEST)
    assert len(asked) == 1
    provide(_MANIFEST)
    assert len(asked) == 2


async def test_the_coordinator_refuses_a_missing_reference_camera_without_an_intrinsics_error(
    tmp_path, monkeypatch
):
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    calibration = _calibration_dir(tmp_path / "cal")
    # A lens file for the camera that is not recorded would be a size error if it were read.
    _write(calibration / HEAD_INTRINSICS, _intrinsics_record(size=(128, 96)))
    coordinator = _coordinator(tmp_path, calibration, camera="cam0", recorded="head")
    text = await _refusal(coordinator)
    assert "reference camera 'cam0'" in text and HEAD_INTRINSICS not in text
    assert _written(tmp_path) == set()
    await coordinator.close()


def test_station_inputs_offsets_name_only_the_videos(tmp_path):
    inputs = _lag_inputs(tmp_path, **{CAMERA_LAG_KEY: 0.02})
    assert set(inputs.offsets) == {"cam0", "side"}


async def test_the_coordinator_refuses_a_corrected_record_of_the_wrong_size_with_its_remedy(tmp_path, monkeypatch):
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    calibration = _calibration_dir(tmp_path / "cal")
    config = ServiceConfig(
        output_root=tmp_path / "out",
        numeric_sources=(PICO_CONTROLLER_SPEC, MANUS_GLOVE_SPEC),
        video_sources=(VideoSourceSpec("cam0", 64, 48, 30.0),),
    )
    coordinator = RecordingSessionCoordinator(
        lambda: config,
        queue_capacity=8,
        readiness_check=ALWAYS_READY,
        human1m_inputs=station.station_inputs(
            lambda: calibration, lambda: "cam0", None, lambda camera: _corrected((128, 96))
        ),
    )
    assert "restart the capture" in await _refusal(coordinator)
    assert _written(tmp_path) == set()
    await coordinator.close()
