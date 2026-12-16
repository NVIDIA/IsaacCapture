# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# A station with gloves records the raw fingertip sensors in every take, split fields included. What it recorded
# before that still stands: a take left waiting is finished as it was written, whichever of the two earlier glove
# layouts it has, and a session opened before goes on recording, its next take with the sensors.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr

from egocap.recording.episode_layout import read_manifest
from egocap_web import app as app_module
from egocap_web import recording_adapter
from egocap_web.recording_adapter import MANUS_GLOVE_EARLIER_SPECS, MANUS_GLOVE_SENSORS_SPEC, MANUS_GLOVE_SPEC
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import native_recorder
from tests.backend import qc_takes
from tests.backend.test_takes_left_behind_wire import _context, _send, _take

SENSOR_FIELDS = {f.name for f in MANUS_GLOVE_SENSORS_SPEC.fields} - {f.name for f in MANUS_GLOVE_SPEC.fields}


def _backend(root: Path, sensors: bool) -> RecordingSessionCoordinator:
    """A station's backend: one that records the gloves' raw sensors, or one that does not."""

    def configuration(opens_sessions: bool = True):
        return app_module._recording_config_factory(
            qc_takes.monitor_offering(),
            qc_takes.STATION,
            root,
            video_encoder="opencv_mp4v",
            opens_sessions=opens_sessions,
            manus_sensors=sensors,
        )

    return RecordingSessionCoordinator(
        configuration(),
        scan_config_factory=configuration(opens_sessions=False),
        queue_capacity=8192,
        readiness_check=qc_takes.ALWAYS_READY,
        watch_seconds=0.0,
        manus_sensors=sensors,
    )


def _as_built_before(monkeypatch, layout) -> None:
    """Make the backend record the glove as an earlier build laid it out."""
    names = {field.name for field in layout.fields}
    build = recording_adapter.build_manus_glove_row

    def earlier_row(tracking, sensors=False):
        row, reasons = build(tracking, sensors)
        return ({name: value for name, value in row.items() if name in names} if row else row), reasons

    monkeypatch.setattr(app_module, "MANUS_GLOVE_SENSORS_SPEC", layout)
    monkeypatch.setattr(recording_adapter, "build_manus_glove_row", earlier_row)


async def _left_waiting(context) -> dict:
    """One good take stopped between its checks and its rename, which leaves it to be recovered."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(
            native_recorder, "write_episode_attributes", lambda *_: (_ for _ in ()).throw(OSError("io error"))
        )
        (left,) = (await _take(context))["pending_takes"]
    assert (left["phase"], left["recoverable"]) == ("CHECKED", True)
    return left


def _glove_arrays(episode: Path) -> set[str]:
    return {name for name, _ in zarr.open_group(str(episode), mode="r")["manus_glove"].arrays()}


def _bytes_of(directory: Path) -> dict[str, bytes]:
    return {str(p.relative_to(directory)): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("sensors_before", [False, True], ids=["no-sensors", "sensor-transforms-only"])
async def test_a_take_left_waiting_by_an_earlier_build_is_recovered_as_it_was_written(
    tmp_path, monkeypatch, sensors_before
):
    root = tmp_path / "out"
    layout = MANUS_GLOVE_EARLIER_SPECS[int(sensors_before)]
    with monkeypatch.context() as earlier_build:
        _as_built_before(earlier_build, layout)
        earlier = _context(_backend(root, sensors_before))
        left = await _left_waiting(earlier)
        await earlier.coordinator.close(final=True)
    episode = left["episode_id"]
    (waiting,) = root.glob("session_*/episode_0*")
    written = _bytes_of(waiting / "manus_glove")

    later = _context(_backend(root, True))
    await later.coordinator.refresh_pending()
    (row,) = later.snapshot()["pending_takes"]
    assert (row["episode_id"], row["recoverable"]) == (episode, True)
    reply = await _send(later, "recover_pending", episode_id=episode)

    assert reply["outcome"] == "ok", reply["reason"]
    assert reply["snapshot"]["last_result"]["disposition"] == "KEPT" and later.snapshot()["pending_takes"] == []
    (kept,) = root.glob("session_*/episode_0")
    assert _glove_arrays(kept) >= {field.name for field in layout.fields}
    assert not _glove_arrays(kept) & {"left_sensor_position", "right_sensor_orientation"}
    assert _bytes_of(kept / "manus_glove") == written, "nothing recorded before is rewritten"
    await later.coordinator.close(final=True)


async def test_after_the_upgrade_the_next_take_holds_the_sensors_and_the_session_before_is_as_it_was(
    tmp_path, monkeypatch
):
    root = tmp_path / "out"
    with monkeypatch.context() as earlier_build:
        _as_built_before(earlier_build, MANUS_GLOVE_SPEC)
        earlier = _context(_backend(root, False))
        first = await _take(earlier)
        assert first["last_result"]["disposition"] == "KEPT"
        await earlier.coordinator.close(final=True)
    (before,) = root.glob("session_*")
    recorded = _bytes_of(before)

    later = _context(_backend(root, True))
    second = await _take(later)
    await later.coordinator.close(final=True)

    assert second["last_result"]["disposition"] == "KEPT", second["last_result"]
    assert _bytes_of(before) == recorded and not _glove_arrays(before / "episode_0") & SENSOR_FIELDS
    # A backend opens a session of its own for new takes; one from before is reopened only to finish a take.
    (session,) = (path for path in root.glob("session_*") if path != before)
    glove = zarr.open_group(str(session / "episode_0"), mode="r")["manus_glove"]
    assert {name for name, _ in glove.arrays()} >= SENSOR_FIELDS
    rows = glove["left_sensor_count"].shape[0]
    assert rows > 0 and glove["left_sensor_count"][:].tolist() == [5] * rows
    assert glove["left_sensor_position"].shape == (rows, 15) and glove["left_sensor_position"].dtype == np.float64
    assert glove["right_sensor_orientation"].shape == (rows, 20)
    # Unit quaternions, w first: the test's gloves send the identity.
    np.testing.assert_array_equal(glove["right_sensor_orientation"][0].reshape(5, 4), [[1.0, 0.0, 0.0, 0.0]] * 5)
    recorded_take = read_manifest(session / ".recording" / "episode_0.json")
    glove_source = next(s for s in recorded_take.sources if s["name"] == "manus_glove")
    assert [f["name"] for f in glove_source["fields"]] == [f.name for f in MANUS_GLOVE_SENSORS_SPEC.fields]
    assert json.loads((session / "episode_0" / "zarr.json").read_text())["attributes"]["bad_episode"] is False
