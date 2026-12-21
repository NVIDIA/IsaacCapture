# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A Human-1M take recorded through the launcher's own path, from the station's calibration files to the shard.

The coordinator is built as the launcher builds it: ``EPISODE_WRITER_ENV=human1m`` and the station's input provider
over a real calibration directory, with no override of the format's input source. Samples are submitted to the
open service directly (the capture-frame conversion is covered elsewhere); they are real numeric and video samples.
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from synthetic import tree
from test_human1m_recorder import MANUS, PICO, glove_spec, pico_spec, video_specs

from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    OPENXR_POSES,
    POSE_SOURCE_KEY,
    WRIST_OFFSETS,
    CalibrationFileError,
    camera_stamp,
    file_sha256,
    intrinsics_from_record,
    write_json,
)
from egocap.calibration.frames import R_OPENXR_FROM_FLU, homogeneous
from egocap.calibration.wrist_offset import (
    SIDES,
    SKELETON_IN_WRIST,
    WristOffset,
    offsets_record,
    wrist_in_controller,
)
from egocap.recording.episode_layout import read_manifest
from egocap_web.human1m_station import station_inputs
from egocap_web.operator_settings import EPISODE_WRITER_ENV
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import NumericSample, PixelFormat, QcConfig, ServiceConfig, StateError, VideoSample
from recording_service.human1m_fields import JOINT_SLOTS
from recording_service.human1m_recorder import DELIVERY_FILE, Human1MFormat

pq = pytest.importorskip("pyarrow.parquet")

pytestmark = pytest.mark.skipif(
    shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None, reason="ffprobe/ffmpeg are not on PATH"
)

EGO, OTHER = "head", "side"
ROWS, FPS = 8, 30.0
HEAD_T_CAMERA_FLU = homogeneous(
    Rotation.from_euler("xyz", [3, -5, 7], degrees=True).as_matrix(), [0.05, 0.01, 0.08]
)
OFFSETS = {
    "left": WristOffset((10.0, -20.0, 30.0), (0.02, -0.01, 0.03)),
    "right": WristOffset((-15.0, 25.0, 5.0), (-0.03, 0.02, 0.01)),
}
K = [[52.0, 0.0, 31.5], [0.0, 53.0, 23.5], [0.0, 0.0, 1.0]]
DIST = [0.01, -0.02, 0.001, 0.002, 0.003]
LATENCY = {PICO: 0.0}


def _write_calibration(directory: Path, *, extrinsics_extra=None, offsets_extra=None, intrinsics_size=(64, 48)):
    """The station's three calibration files, written by the project's own helpers."""
    directory.mkdir(parents=True, exist_ok=True)
    head_openxr = homogeneous(R_OPENXR_FROM_FLU, np.zeros(3)) @ HEAD_T_CAMERA_FLU
    write_json(
        directory / HEAD_EXTRINSICS,
        {
            POSE_SOURCE_KEY: OPENXR_POSES,
            **camera_stamp(EGO),
            "T_headset_camera": HEAD_T_CAMERA_FLU.tolist(),
            "T_headset_camera_openxr": head_openxr.tolist(),
            **(extrinsics_extra or {}),
        },
    )
    write_json(directory / WRIST_OFFSETS, {**offsets_record(OFFSETS, n_samples=10), **(offsets_extra or {})})
    write_json(
        directory / HEAD_INTRINSICS,
        {
            **camera_stamp(EGO),
            "model": "pinhole",
            "K": K,
            "dist_coeffs": DIST,
            "image_size_wh": list(intrinsics_size),
        },
    )
    return head_openxr


def _rigid(rng) -> np.ndarray:
    """A random rigid transform that is never the untracked identity placeholder."""
    return homogeneous(Rotation.random(random_state=rng).as_matrix(), rng.uniform(-1, 1, 3))


class World:
    """The tracked world of one take: poses that move linearly in time, so interpolation is exact."""

    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)
        self.pose = {k: _rigid(rng) for k in ("head_pose", "left_pose", "right_pose")}
        self.velocity = {k: rng.uniform(-0.1, 0.1, 3) for k in self.pose}
        self.local = {s: np.stack([_rigid(rng) for _ in range(25)]) for s in SIDES}

    def at(self, name: str, t: float) -> np.ndarray:
        """The pose ``name`` at capture time ``t``."""
        pose = self.pose[name].copy()
        pose[:3, 3] += self.velocity[name] * (t - 10.0)
        return pose


def _samples(world: World, *, left_lost_from: float | None = None, camera_delay: float = 0.0) -> list:
    """Both cameras at the reference rate and both trackers at 100 Hz, in capture order, with margin after."""
    out: list = []
    for k in range(ROWS):
        # A picture is stamped ``camera_delay`` after the instant it shows.
        t = 10.0 + k / FPS + camera_delay
        image = np.full((48, 64, 3), 20 * (k % 10) + 10, np.uint8)
        out.append(VideoSample(EGO, image, PixelFormat.RGB8, t, t, intrinsics=np.array(K), source_sequence=k))
        out.append(VideoSample(OTHER, image, PixelFormat.BGR8, t, t, intrinsics=np.array(K), source_sequence=k))
    for j in range(int(((ROWS - 1) / FPS + 0.2) * 100) + 1):
        t = 10.0 + j / 100.0
        out.append(NumericSample(PICO, t, t, {n: world.at(n, t) for n in world.pose}, ("test", 1)))
        fields = {}
        for side in SIDES:
            lost = side == "left" and left_lost_from is not None and t >= left_lost_from
            fields[f"{side}_hand_pose"] = np.zeros((25, 4, 4)) if lost else world.local[side]
            fields[f"{side}_hand_joint_valid"] = np.full(25, not lost)
        out.append(NumericSample(MANUS, t, t, fields, ("test", 1)))
    out.sort(key=lambda s: s.capture_time)
    return out


def _coordinator(root: Path, calibration: Path, monkeypatch, corrected=lambda camera: None, latency=LATENCY):
    """The launcher's coordinator for a Human-1M station: the format is chosen by the environment."""
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    config = ServiceConfig(
        root, (pico_spec(), glove_spec()), video_specs(), qc=QcConfig(required_sources=(PICO, MANUS, EGO, OTHER))
    )
    return RecordingSessionCoordinator(
        lambda: config,
        queue_capacity=8192,
        readiness_check=lambda: (True, None),
        human1m_inputs=station_inputs(lambda: calibration, lambda: EGO, latency, corrected),
    )


async def _record(coordinator, samples):
    """Start a take, feed it ``samples`` and stop it; returns the result."""
    coordinator.set_task("wipe")
    episode = await coordinator.start_episode()
    service = coordinator._service
    for sample in samples:
        service.submit_sample(episode.episode_id, sample)
    return await coordinator.stop_episode(episode.episode_id)


@pytest.fixture
def delivery_spy(monkeypatch):
    """Capture each take's delivery record just before its container (which holds it) is deleted."""
    seen = []
    original = Human1MFormat.finalize

    def finalize(self, session_path, manifest):
        pending = self._pending(session_path, manifest)
        seen.append(json.loads((pending / DELIVERY_FILE).read_text()))
        return original(self, session_path, manifest)

    monkeypatch.setattr(Human1MFormat, "finalize", finalize)
    return seen


def _evidence(root: Path) -> dict:
    """The calibration evidence in the one episode manifest on disk under ``root``, after the take finished."""
    (path,) = root.rglob(".recording/episode_*.json")
    return read_manifest(path).evidence


def _column(files, name):
    return np.asarray(files.column(name).to_pylist(), dtype=np.float64)


async def test_a_take_through_the_launcher_path_publishes_the_stations_geometry(
    tmp_path, monkeypatch, delivery_spy
):
    calibration, root, world = tmp_path / "cal", tmp_path / "out", World()
    head_openxr = _write_calibration(calibration)
    coordinator = _coordinator(root, calibration, monkeypatch)
    await coordinator.open()
    result = await _record(coordinator, _samples(world))
    await coordinator.close()
    assert result.disposition.name == "KEPT", result
    data = pq.read_table(result.final_path / "data/chunk-000/file-000.parquet")
    episodes = pq.read_table(result.final_path / "meta/episodes/chunk-000/file-000.parquet")

    # The four hand label fields are null and declared unavailable.
    labels = ("left_hand_mask", "right_hand_mask", "left_hand_confidence", "right_hand_confidence")
    assert episodes.column("unavailable_fields").to_pylist() == [sorted(labels)]
    assert all(data.column(name).null_count == data.num_rows for name in labels)

    # Camera pose is head pose @ head_T_camera, at the frame's time.
    k, t = 3, 10.0 + 3 / FPS
    camera = world.at("head_pose", t) @ head_openxr
    np.testing.assert_allclose(_column(data, "observation.state.camera_position")[k], camera[:3, 3], atol=1e-5)
    got = Rotation.from_quat(_column(data, "observation.state.camera_rotation")[k]).as_matrix()
    np.testing.assert_allclose(got, camera[:3, :3], atol=1e-5)

    # A hand joint is inverse(camera) @ controller @ controller_T_glove @ glove joint.
    for side in SIDES:
        glove = homogeneous(R_OPENXR_FROM_FLU, np.zeros(3)) @ wrist_in_controller(OFFSETS[side])
        glove = glove @ SKELETON_IN_WRIST[side]
        joint = 5
        expected = (
            np.linalg.inv(camera) @ world.at(f"{side}_pose", t) @ glove @ world.local[side][JOINT_SLOTS[joint]]
        )
        position = _column(data, f"observation.state.hand_{side}_cam")[k].reshape(21, 3)[joint]
        rotation = _column(data, f"observation.state.hand_{side}_cam_rotation")[k].reshape(21, 4)[joint]
        np.testing.assert_allclose(position, expected[:3, 3], atol=1e-5)
        np.testing.assert_allclose(Rotation.from_quat(rotation).as_matrix(), expected[:3, :3], atol=1e-5)

    # The final manifest names the files the take was built on, by the hash of their bytes: the delivery record
    # is deleted at publication, so the manifest is where the evidence survives.
    stated = _evidence(root)["calibration"]
    assert stated["calibration_sha256"] == {
        name: file_sha256(calibration / name) for name in (HEAD_EXTRINSICS, WRIST_OFFSETS, HEAD_INTRINSICS)
    }
    assert stated["camera_lag_taken_off_s"] == 0.0
    assert stated["camera_lag_stated_s"] is None
    assert stated["camera_offsets_s"] == {}

    # The validator's findings carry nothing that blocked or refused the take.
    (delivery,) = delivery_spy
    assert {f["effect"] for f in delivery["findings"]} == {"continues"}, delivery["findings"]
    unavailable = " ".join(f["message"] for f in delivery["findings"] if f["code"] == "backfill.calibration")
    assert "observation.images.side" in unavailable and "observation.images.main" not in unavailable

    # The ego camera's intrinsics are the file's; the other camera has none and the writer says so.
    ego = data.column("camera_intrinsics/main").to_pylist()
    assert all(np.allclose(row, [52.0, 53.0, 31.5, 23.5, *DIST]) for row in ego)
    assert "camera_intrinsics/side" not in data.column_names


async def test_a_glove_losing_a_whole_hand_with_no_labels_blocks_the_take_and_publishes_nothing(
    tmp_path, monkeypatch
):
    calibration, root, world = tmp_path / "cal", tmp_path / "out", World()
    _write_calibration(calibration)
    coordinator = _coordinator(root, calibration, monkeypatch)
    await coordinator.open()
    result = await _record(coordinator, _samples(world, left_lost_from=10.1))
    await coordinator.close()
    assert result.disposition.name != "KEPT", result
    assert any("tracking failed and no confidence is recorded to carry it" in i for i in result.issues), result
    assert not list(root.rglob("*.parquet"))
    # The retained take's manifest still says which calibration it was recorded under.
    stated = _evidence(root)["calibration"]
    assert set(stated["calibration_sha256"]) == {HEAD_EXTRINSICS, WRIST_OFFSETS, HEAD_INTRINSICS}
    assert stated["camera_lag_taken_off_s"] == 0.0


async def test_a_station_file_of_another_pose_source_refuses_the_take_naming_the_file(tmp_path, monkeypatch):
    calibration, root = tmp_path / "cal", tmp_path / "out"
    _write_calibration(calibration, offsets_extra={POSE_SOURCE_KEY: "other"})
    coordinator = _coordinator(root, calibration, monkeypatch)
    await coordinator.open()
    before = tree(root)
    coordinator.set_task("wipe")
    with pytest.raises(StateError, match=WRIST_OFFSETS):
        await coordinator.start_episode()
    assert tree(root) == before
    await coordinator.close()


async def test_intrinsics_for_another_picture_size_refuse_the_take_with_nothing_written(tmp_path, monkeypatch):
    calibration, root = tmp_path / "cal", tmp_path / "out"
    _write_calibration(calibration, intrinsics_size=(128, 96))
    coordinator = _coordinator(root, calibration, monkeypatch)
    await coordinator.open()
    before = tree(root)
    coordinator.set_task("wipe")
    with pytest.raises(StateError, match=HEAD_INTRINSICS):
        await coordinator.start_episode()
    assert tree(root) == before
    await coordinator.close()


def _corrected(size=(64, 48), k=((60.0, 0.0, 30.0), (0.0, 61.0, 22.0), (0.0, 0.0, 1.0))):
    """The ideal camera of the launcher's corrected video, built as the launcher builds it."""
    record = {"model": "pinhole", "K": [list(r) for r in k], "dist_coeffs": [0.0] * 5, "image_size_wh": list(size)}
    return intrinsics_from_record(record, "rectified")


async def test_a_corrected_video_is_delivered_with_the_corrected_cameras_intrinsics_not_the_station_file(
    tmp_path, monkeypatch
):
    calibration, root = tmp_path / "cal", tmp_path / "out"
    _write_calibration(calibration)
    corrected = _corrected()
    coordinator = _coordinator(root, calibration, monkeypatch, lambda camera: corrected)
    await coordinator.open()
    result = await _record(coordinator, _samples(World()))
    await coordinator.close()
    assert result.disposition.name == "KEPT", result
    data = pq.read_table(result.final_path / "data/chunk-000/file-000.parquet")
    # Same picture size as the station's file but other numbers: the corrected camera's are the ones delivered.
    ego = data.column("camera_intrinsics/main").to_pylist()
    assert all(np.allclose(row, [60.0, 61.0, 30.0, 22.0, 0, 0, 0, 0, 0]) for row in ego)
    hashes = _evidence(root)["calibration"]["calibration_sha256"]
    assert (
        hashes["rectified_camera"]
        == hashlib.sha256(json.dumps(corrected.record, sort_keys=True).encode()).hexdigest()
    )
    assert HEAD_INTRINSICS not in hashes


@pytest.mark.parametrize(
    ("corrected", "named"),
    [
        (lambda camera: _corrected(size=(128, 96)), "corrected video"),
        (lambda camera: (_ for _ in ()).throw(CalibrationFileError("no record")), "corrected video"),
    ],
    ids=["another-size", "no-description"],
)
async def test_a_corrected_video_the_launcher_cannot_describe_for_the_delivered_size_refuses_the_take(
    tmp_path, monkeypatch, corrected, named
):
    calibration, root = tmp_path / "cal", tmp_path / "out"
    _write_calibration(calibration)
    coordinator = _coordinator(root, calibration, monkeypatch, corrected)
    await coordinator.open()
    before = tree(root)
    coordinator.set_task("wipe")
    with pytest.raises(StateError, match=named):
        await coordinator.start_episode()
    assert tree(root) == before
    await coordinator.close()


def _camera_and_hand(world: World, head_openxr, side: str, t: float, joint: int = 5):
    """The camera pose and one hand joint's pose in the camera, from the tracked world at time ``t``."""
    camera = world.at("head_pose", t) @ head_openxr
    glove = (
        homogeneous(R_OPENXR_FROM_FLU, np.zeros(3)) @ wrist_in_controller(OFFSETS[side]) @ SKELETON_IN_WRIST[side]
    )
    in_camera = np.linalg.inv(camera) @ world.at(f"{side}_pose", t) @ glove @ world.local[side][JOINT_SLOTS[joint]]
    return camera, in_camera


async def test_a_nonzero_camera_lag_is_taken_off_once_so_each_row_is_the_world_at_its_true_instant(
    tmp_path, monkeypatch
):
    # Stored 0.050 solved under 0.020 and recorded under 0.030: the lag of this take is 0.050 + 0.010 = 0.060.
    lag = 0.050 + (0.030 - 0.020)
    calibration, root, world = tmp_path / "cal", tmp_path / "out", World()
    head_openxr = _write_calibration(
        calibration, extrinsics_extra={"camera_latency_s": 0.050, "tracking_latency_s": 0.020}
    )
    coordinator = _coordinator(root, calibration, monkeypatch, latency={PICO: 0.030})
    await coordinator.open()
    # The pictures are stamped ``lag`` after the instants they show, while tracking is stamped true.
    result = await _record(coordinator, _samples(world, camera_delay=lag))
    await coordinator.close()
    assert result.disposition.name == "KEPT", result
    stated = _evidence(root)["calibration"]
    assert stated["camera_lag_taken_off_s"] == pytest.approx(lag)
    assert stated["camera_lag_stated_s"] == pytest.approx(0.050)
    assert stated["camera_offsets_s"] == {EGO: pytest.approx(-lag), OTHER: pytest.approx(-lag)}
    data = pq.read_table(result.final_path / "data/chunk-000/file-000.parquet")
    assert data.num_rows == ROWS
    position = _column(data, "observation.state.camera_position")

    # What a take would hold if the lag were not taken off (+lag), taken off twice (-lag) or added (+2 lag).
    shifts = {"right": 0.0, "not applied": lag, "applied twice": -lag, "sign flipped": 2 * lag}
    for k in range(ROWS):
        true_t = 10.0 + k / FPS
        for label, shift in shifts.items():
            camera, _ = _camera_and_hand(world, head_openxr, "left", true_t + shift)
            close = np.allclose(position[k], camera[:3, 3], atol=1e-5)
            assert close == (label == "right"), (k, label)
        camera, _ = _camera_and_hand(world, head_openxr, "left", true_t)
        for side in SIDES:
            # The hand joint's position in the camera carries both the camera's and the hand's motion.
            joint = _column(data, f"observation.state.hand_{side}_cam")[k].reshape(21, 3)[5]
            for label, shift in shifts.items():
                _, expected = _camera_and_hand(world, head_openxr, side, true_t + shift)
                assert np.allclose(joint, expected[:3, 3], atol=1e-5) == (label == "right"), (k, side, label)
