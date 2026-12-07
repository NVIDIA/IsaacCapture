# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import pytest

from egocap.calibration.rectification_files import CameraStream, read_streams_state, write_streams_state


def _stream(name: str) -> CameraStream:
    return CameraStream(name, name, None, (1280, 960), 2, (640, 480), None)


def test_the_senders_backend_and_each_cameras_device_are_written_beside_the_cameras_and_read_back(tmp_path):
    path = tmp_path / "streams_state.json"
    cameras = [_stream("cam_a"), _stream("cam_b")]
    write_streams_state(
        path, cameras, no_rectify=False, capture_backend="argus", devices={"cam_a": "0", "cam_b": "4"}
    )
    written = json.loads(path.read_text())
    assert written["sender"] == {"capture_backend": "argus", "devices": {"cam_a": "0", "cam_b": "4"}}
    # A camera's own entry says what it is published as, and nothing of the sender.
    assert "device" not in written["cameras"]["cam_a"]
    state = read_streams_state(path)
    assert state.capture_backend == "argus" and state.devices == {"cam_a": "0", "cam_b": "4"}


def test_a_run_that_states_no_sender_writes_none_and_reads_as_none(tmp_path):
    path = tmp_path / "streams_state.json"
    write_streams_state(path, [_stream("cam_a")], no_rectify=False)
    assert "sender" not in json.loads(path.read_text())
    state = read_streams_state(path)
    assert state.capture_backend is None and state.devices == {}
    # A backend alone is stated without devices.
    write_streams_state(path, [_stream("cam_a")], no_rectify=False, capture_backend="sipl")
    assert json.loads(path.read_text())["sender"] == {"capture_backend": "sipl", "devices": {}}


@pytest.mark.parametrize(
    ("sender", "backend", "devices"),
    [
        ("argus", None, {}),
        ({"capture_backend": 3, "devices": ["0"]}, None, {}),
        ({"capture_backend": "", "devices": {"cam_a": 0, "cam_b": "", "other": "7"}}, None, {}),
        ({"capture_backend": "sipl", "devices": {"cam_a": "2", "other": "7"}}, "sipl", {"cam_a": "2"}),
    ],
)
def test_only_text_stated_for_a_camera_of_the_file_is_taken_for_a_device(tmp_path, sender, backend, devices):
    path = tmp_path / "streams_state.json"
    write_streams_state(path, [_stream("cam_a"), _stream("cam_b")], no_rectify=False)
    path.write_text(json.dumps({**json.loads(path.read_text()), "sender": sender}))
    state = read_streams_state(path)
    assert (state.capture_backend, dict(state.devices)) == (backend, devices)
