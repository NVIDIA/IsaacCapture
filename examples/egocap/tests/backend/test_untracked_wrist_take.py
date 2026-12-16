# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# A station with gloves keeps a glove row while a wrist is untracked, since the glove still reports its raw
# sensors. Such a take is judged as it was when the row was omitted: a tracking gap is warned of, the hand is not
# taken for one that held still, and a hand that really held still still marks the take bad.

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import zarr

from capture_server import protocol as capture_protocol
from capture_server.client import CaptureFrame
from egocap.recording.capture_qc_policy import resolve_policy
from egocap_web import app as app_module
from egocap_web.recording_session import RecordingSessionCoordinator
from recording_service import Disposition, QcDecision
from tests.backend import qc_takes

POLICY = resolve_policy({}, {"guardrails": {"gloves_expected": True, "quarantine": False}})


def _coordinator(root) -> RecordingSessionCoordinator:
    """A backend at a station that expects gloves and runs their plugin."""
    return RecordingSessionCoordinator(
        app_module._recording_config_factory(
            qc_takes.monitor_offering(),
            qc_takes.STATION,
            root,
            video_encoder="opencv_mp4v",
            qc_policy=POLICY,
            manus_sensors=True,
        ),
        queue_capacity=8192,
        readiness_check=qc_takes.ALWAYS_READY,
        watch_seconds=0.0,
        manus_sensors=True,
    )


def _wrists_untracked(frame: CaptureFrame, sides: tuple[str, ...]) -> CaptureFrame:
    """The same tracking frame with the wrist joint of ``sides`` invalid; the gloves still report sensors."""
    values = dict(capture_protocol.decode_tracking_frame(frame.payload))
    for side in sides:
        valid = np.array(values[f"hand_{side}.joint_valid"])
        valid[1] = 0
        values[f"hand_{side}.joint_valid"] = valid
    return dataclasses.replace(frame, payload=capture_protocol.encode_tracking_frame(values))


def _frames(untracked: tuple[float, float] | None = None, sides: tuple[str, ...] = ("right",), **kwargs):
    """A three-second take; between the two times of ``untracked`` the wrists of ``sides`` are not tracked."""
    frames = qc_takes.take_frames(seconds=3.0, **kwargs)
    if untracked is None:
        return frames
    start, end = (qc_takes.START_NS + int(seconds * 1e9) for seconds in untracked)
    return [
        _wrists_untracked(frame, sides)
        if isinstance(frame, CaptureFrame) and start <= frame.capture_time_ns < end
        else frame
        for frame in frames
    ]


async def test_a_wrist_untracked_for_over_a_second_is_warned_of_as_a_gap_and_does_not_mark_the_take_bad(tmp_path):
    coordinator = _coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    result = await qc_takes.record(coordinator, _frames(untracked=(1.0, 2.2)))

    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.PASSED
    results = {r.name: r for r in result.capture_quality.check_results}
    assert not results["sustained_freeze:manus_glove/right_hand_pose"].issues
    assert not results["sustained_freeze:manus_glove/left_hand_pose"].issues
    assert results["tracking_gap_warning:manus_glove"].issues == ("manus_glove: no row for 1.22s (limit 1.0s)",)
    assert "manus_glove: no row for 1.22s (limit 1.0s)" in result.capture_quality.warnings
    assert not results["zero_pose:manus_glove/right_hand_pose"].issues
    assert not any("zeroed pose" in warning for warning in result.capture_quality.warnings)
    # The rows are in the take, with the sensors the glove went on reporting.
    glove = zarr.open_group(str(result.final_path), mode="r")["manus_glove"]
    untracked = ~glove["right_hand_pose"][:].reshape(glove["right_hand_pose"].shape[0], -1).any(axis=1)
    assert untracked.sum() == 72 and glove["right_sensor_count"][:][untracked].tolist() == [5] * 72
    assert glove["right_sensor_pose"][:][untracked][:, :, 3, 3].all()
    assert zarr.open_group(str(result.final_path), mode="r").attrs["bad_episode"] is False
    await coordinator.close()


async def test_a_tracked_hand_that_holds_still_still_marks_the_take_bad(tmp_path):
    coordinator = _coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    result = await qc_takes.record(coordinator, _frames(frozen_hands=True))

    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.FLAGGED_BAD
    assert result.capture_quality.issues == (
        "manus_glove/left_hand_pose: no motion for 3.00s (limit 1.0s, eps 1e-06)",
        "manus_glove/right_hand_pose: no motion for 3.00s (limit 1.0s, eps 1e-06)",
    )
    await coordinator.close()


@pytest.mark.parametrize("sides", [("right",), ("left", "right")], ids=["one-wrist", "both-wrists"])
async def test_a_wrist_never_tracked_in_the_take_marks_it_bad_under_the_default_gap_rule(tmp_path, sides):
    assert POLICY.tracking_gap_marks_bad is False
    coordinator = _coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    result = await qc_takes.record(coordinator, _frames(untracked=(-1.0, 10.0), sides=sides))

    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.FLAGGED_BAD
    assert result.capture_quality.issues == tuple(
        f"manus_glove/{side}_hand_pose: only 0 of 181 rows hold a pose" for side in sides
    )
    # The rows were recorded, sensors and all; it is the hand that is missing from them.
    glove = zarr.open_group(str(result.final_path), mode="r")["manus_glove"]
    assert glove["right_sensor_count"][:].tolist() == [5] * 181 and not glove["right_hand_pose"][:].any()
    assert zarr.open_group(str(result.final_path), mode="r").attrs["bad_episode"] is True
    await coordinator.close()
