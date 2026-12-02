# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercises the `__enter__`/`__exit__` pairing guard in the two
acquisition adapters directly: an object whose own `__enter__()` raised
must never see a matching `__exit__()` call, while an object that *did*
enter must still be released. See isaac_capture.py's `close()` and
depthai.py's `close()` for the guard these tests cover."""

from __future__ import annotations

import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from capture_server import protocol as p
from capture_server.acquisition.depthai import DepthAIAdapter
from capture_server.acquisition.errors import CameraSourceError, SourceError
from capture_server.acquisition.isaac_capture import IsaacCaptureAdapter, TrackingSelection
from capture_server.mock import mock_depthai, mock_isaac_capture


async def test_isaac_capture_skips_session_exit_when_session_enter_raised():
    """`startup_error` fails TeleopSession.__enter__() specifically, after
    CloudXRLauncher.__enter__() has already succeeded -- close() must
    still release the launcher it entered, but must not call __exit__ on
    the session whose own __enter__() never returned."""
    selection = TrackingSelection(
        head=True, controller_left=False, controller_right=False, hand_left=False, hand_right=False
    )
    adapter = IsaacCaptureAdapter(
        sdk=mock_isaac_capture,
        session_factory=partial(
            mock_isaac_capture.TeleopSession, scenario="demo", seed=1, faults={"startup_error"}
        ),
        selection=selection,
        rate_hz=30,
    )

    with (
        patch.object(mock_isaac_capture.TeleopSession, "__exit__") as session_exit,
        patch.object(mock_isaac_capture.NoopContext, "__exit__") as launcher_exit,
    ):
        with pytest.raises(SourceError):
            await adapter.enter()

        await adapter.close()

        launcher_exit.assert_called_once()
        session_exit.assert_not_called()


async def test_depthai_skips_pipeline_exit_when_pipeline_enter_raised():
    """`camera_required_failure` fails Pipeline.__enter__() itself -- close()
    must not call __exit__ on a pipeline that never successfully entered."""
    camera = p.CameraStreamConfig(
        stream_id=1,
        name="cam-1",
        type=p.CameraType.OAK_D_COLOR,
        required=True,
        width=1280,
        height=720,
        fps=30.0,
        jpeg_quality=80,
    )
    adapter = DepthAIAdapter(
        sdk=mock_depthai,
        pipeline_factory=partial(
            mock_depthai.Pipeline, device_id="mock-oakd-1", faults={"camera_required_failure"}
        ),
        camera=camera,
    )

    with patch.object(mock_depthai.Pipeline, "__exit__") as pipeline_exit:
        with pytest.raises(CameraSourceError):
            await adapter.enter()

        await adapter.close()

        pipeline_exit.assert_not_called()


def _raw_tip(index: int) -> SimpleNamespace:
    return SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=index, y=index + 0.25, z=index + 0.5),
            orientation=SimpleNamespace(x=0.0, y=0.5, z=0.0, w=1.0),
        )
    )


async def test_isaac_capture_reads_the_manus_raw_sensors_of_each_glove():
    frames = {
        "manus_sensors_left": SimpleNamespace(lookup={i: _raw_tip(i) for i in range(5)}.get),
        "manus_sensors_right": None,
    }

    class FakeTracker:
        def __init__(self, collection_id: str) -> None:
            self.collection_id = collection_id

        def get_data(self, _session: object) -> SimpleNamespace | None:
            return frames[self.collection_id]

    sdk = SimpleNamespace(**{name: getattr(mock_isaac_capture, name) for name in mock_isaac_capture.__all__})
    sdk.JointSe3PoseTracker = FakeTracker
    sdk.JointName = SimpleNamespace(
        HAND_RAW_THUMB_TIP=0,
        HAND_RAW_INDEX_TIP=1,
        HAND_RAW_MIDDLE_TIP=2,
        HAND_RAW_RING_TIP=3,
        HAND_RAW_LITTLE_TIP=4,
    )
    selection = TrackingSelection(
        head=True,
        controller_left=False,
        controller_right=False,
        hand_left=False,
        hand_right=False,
        manus_enabled=True,
        manus_sensors=True,
    )
    adapter = IsaacCaptureAdapter(
        sdk=sdk,
        session_factory=partial(mock_isaac_capture.TeleopSession, scenario="demo", seed=1),
        selection=selection,
        rate_hz=120,
    )
    await adapter.enter()
    try:
        _, fields = await adapter.next_tracking_sample()
    finally:
        await adapter.close()

    assert fields["manus_left.sensor_present"] == 1
    np.testing.assert_allclose(fields["manus_left.sensor_positions"][4], [4.0, 4.25, 4.5])
    np.testing.assert_allclose(fields["manus_left.sensor_orientations"][4], [0.0, 0.5, 0.0, 1.0])
    assert fields["manus_right.sensor_present"] == 0


async def _mock_manus_fields(**selection: bool) -> tuple[list, dict]:
    configs = []

    def session_factory(config):
        configs.append(config)
        return mock_isaac_capture.TeleopSession(config, scenario="demo", seed=1)

    adapter = IsaacCaptureAdapter(
        sdk=mock_isaac_capture,
        session_factory=session_factory,
        selection=TrackingSelection(
            head=True, controller_left=False, controller_right=False, hand_left=True, hand_right=True, **selection
        ),
        rate_hz=120,
    )
    await adapter.enter()
    try:
        _, fields = await adapter.next_tracking_sample()
    finally:
        await adapter.close()
    return configs, fields


async def test_manus_raw_sensors_are_off_unless_requested():
    configs, fields = await _mock_manus_fields(manus_enabled=True)

    assert configs[0].trackers == []
    assert configs[0].plugins[0].plugin_args == []
    assert fields["manus_left.sensor_present"] == 0
    assert fields["manus_right.sensor_present"] == 0


async def test_requested_manus_raw_sensors_select_the_plugin_datasets_and_are_mocked():
    configs, fields = await _mock_manus_fields(manus_enabled=True, manus_sensors=True)

    assert [tracker.collection_id for tracker in configs[0].trackers] == [
        "manus_sensors_left",
        "manus_sensors_right",
    ]
    assert configs[0].plugins[0].plugin_args == ["--datasets=human,sensors"]
    for prefix, hand in (("manus_left", "hand_left"), ("manus_right", "hand_right")):
        assert fields[f"{prefix}.sensor_present"] == 1
        tips = [joint for joint in mock_isaac_capture.HandJointIndex if joint.name.endswith("_TIP")]
        np.testing.assert_allclose(fields[f"{prefix}.sensor_positions"], fields[f"{hand}.joint_positions"][tips])


def test_a_sensor_frame_that_stops_changing_is_no_longer_reported():
    clock = SimpleNamespace(now=10.0)
    clock.monotonic = lambda: clock.now
    adapter = IsaacCaptureAdapter(
        sdk=mock_isaac_capture,
        session_factory=mock_isaac_capture.TeleopSession,
        selection=TrackingSelection(
            head=False, controller_left=False, controller_right=False, hand_left=False, hand_right=False
        ),
        rate_hz=120,
        clock=clock,
    )
    frame = mock_isaac_capture.sensor_frame(np.tile([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0], (5, 1)))

    def present(data) -> int:
        return int(adapter._live_sensor_fields("manus_left", data)["manus_left.sensor_present"])

    assert present(None) == 0
    assert present(frame) == 1
    clock.now += 0.4
    assert present(frame) == 1, "a tick between two pushes repeats the frame"
    clock.now += 0.2
    assert present(frame) == 0, "the plugin stopped pushing: the retained frame is not live"
    moved = mock_isaac_capture.sensor_frame(np.tile([0.1, 0.2, 0.4, 0.0, 0.0, 0.0, 1.0], (5, 1)))
    assert present(moved) == 1


def test_sensor_constants_match_the_plugin_and_the_schema():
    from capture_server.acquisition import isaac_capture

    repo = Path(__file__).resolve().parents[4]
    header = (repo / "src/plugins/manus/core/inc/manus/manus_glove_collection.hpp").read_text()
    schema = (repo / "src/core/schema/fbs/joint_se3_pose.fbs").read_text()

    collections = dict(re.findall(r'MANUS_SENSORS_(LEFT|RIGHT)_COLLECTION_ID\s*=\s*"([^"]+)"', header))
    assert isaac_capture._MANUS_SENSOR_COLLECTIONS == {
        "manus_left": collections["LEFT"],
        "manus_right": collections["RIGHT"],
    }
    joints = re.findall(r"(HAND_RAW_(\w+)_TIP)\s*=\s*(\d+)", schema)
    assert tuple(tip for _, tip, _ in joints) == isaac_capture._SENSOR_TIPS
    assert {name: int(value) for name, _, value in joints} == {
        joint.name: joint.value for joint in mock_isaac_capture.JointName
    }
