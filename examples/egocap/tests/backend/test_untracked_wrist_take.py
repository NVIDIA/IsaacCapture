# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# A station with gloves keeps a glove row while a wrist is untracked, since the glove still reports its raw
# sensors; that hand's pose is all zero on the row. What counts as the gloves' data is unchanged: a row in which
# both hands hold a pose. A take with no such row is rejected by the integrity check, which no capture switch
# turns off. In a take that has them, a stretch without one is a tracking gap, and each hand is judged for
# holding still over the rows it holds a pose in.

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
from egocap_web.take_outcome import describe_result
from recording_service import Disposition, QcDecision
from tests.backend import qc_takes

#: The station's switches a take is judged under: the shipped rule, and each switch that loosens or tightens it.
POLICIES = {
    "default": {},
    "freeze-off": {"freeze_enabled": False},
    "checks-off": {"enabled": False},
    "gap-marks-bad": {"tracking_gap_marks_bad": True},
}
NEVER_BOTH_TRACKED = (
    "The take holds no moment with a pose for both hands. Check that both gloves are tracked and sending, then "
    "record the take again."
)


def _policy(**switches):
    return resolve_policy({}, {"guardrails": {"gloves_expected": True, "quarantine": False, **switches}})


def _coordinator(root, **switches) -> RecordingSessionCoordinator:
    """A backend at a station that expects gloves and runs their plugin."""
    return RecordingSessionCoordinator(
        app_module._recording_config_factory(
            qc_takes.monitor_offering(),
            qc_takes.STATION,
            root,
            video_encoder="opencv_mp4v",
            qc_policy=_policy(**switches),
            manus_plugin=True,
        ),
        queue_capacity=8192,
        readiness_check=qc_takes.ALWAYS_READY,
        watch_seconds=0.0,
        manus_plugin=True,
    )


def _wrists_untracked(frame: CaptureFrame, sides: tuple[str, ...]) -> CaptureFrame:
    """The same tracking frame with the wrist joint of ``sides`` invalid; the gloves still report sensors."""
    values = dict(capture_protocol.decode_tracking_frame(frame.payload))
    for side in sides:
        valid = np.array(values[f"hand_{side}.joint_valid"])
        valid[1] = 0
        values[f"hand_{side}.joint_valid"] = valid
    return dataclasses.replace(frame, payload=capture_protocol.encode_tracking_frame(values))


def _frames(lost, **kwargs):
    """A three-second take. ``lost`` says, for a tracking frame's index and its seconds into the take, which
    wrists are not tracked in it."""
    frames, index = [], 0
    for frame in qc_takes.take_frames(seconds=3.0, **kwargs):
        if isinstance(frame, CaptureFrame):
            sides = lost(index, (frame.capture_time_ns - qc_takes.START_NS) / 1e9)
            frame = _wrists_untracked(frame, sides) if sides else frame
            index += 1
        frames.append(frame)
    return frames


#: Takes with no moment in which both wrists are tracked, by which wrist is lost when.
NO_ROW_FOR_BOTH_HANDS = {
    "one-wrist-never": lambda index, at: ("right",),
    "both-never": lambda index, at: ("left", "right"),
    "one-then-the-other": lambda index, at: ("right",) if at < 1.5 else ("left",),
    "alternating": lambda index, at: ("left",) if index % 2 else ("right",),
}


@pytest.mark.parametrize("switches", POLICIES.values(), ids=POLICIES.keys())
@pytest.mark.parametrize("lost", NO_ROW_FOR_BOTH_HANDS.values(), ids=NO_ROW_FOR_BOTH_HANDS.keys())
async def test_a_take_with_no_row_holding_both_hands_is_rejected_whatever_the_capture_switches(
    tmp_path, lost, switches
):
    coordinator = _coordinator(tmp_path / "out", **switches)
    coordinator.set_task("pour water")
    result = await qc_takes.record(coordinator, _frames(lost))

    assert result.disposition is Disposition.REJECTED and result.qc_decision is QcDecision.SKIPPED
    assert result.quality.issues == (
        "manus_glove: required source has no row in which left_hand_pose and right_hand_pose both hold a pose",
    )
    described = describe_result(result)
    assert described["outcome"] == "rejected_data_kept" and described["reasons"] == [NEVER_BOTH_TRACKED]
    assert described["warnings"] == []
    await coordinator.close()


async def test_a_wrist_untracked_for_over_a_second_is_warned_of_as_a_gap_and_does_not_mark_the_take_bad(tmp_path):
    coordinator = _coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    result = await qc_takes.record(coordinator, _frames(lambda index, at: ("right",) if 1.0 <= at < 2.2 else ()))

    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.PASSED
    results = {r.name: r for r in result.capture_quality.check_results}
    assert not results["sustained_freeze:manus_glove/right_hand_pose"].issues
    assert not results["sustained_freeze:manus_glove/left_hand_pose"].issues
    gap = "manus_glove: no row with a pose for 1.22s (limit 1.0s)"
    assert results["tracking_gap_warning:manus_glove"].issues == (gap,)
    assert gap in result.capture_quality.warnings
    assert not results["zero_pose:manus_glove/right_hand_pose"].issues
    described = describe_result(result)
    assert (
        described["reasons"] == []
        and "The gloves went 1.2 s without a pose for both hands (limit 1 s)." in described["warnings"]
    )
    assert not any("sent no data" in warning or "battery" in warning for warning in described["warnings"])
    # The rows are in the take, with the sensors the glove went on reporting.
    glove = zarr.open_group(str(result.final_path), mode="r")["manus_glove"]
    untracked = ~glove["right_hand_pose"][:].reshape(glove["right_hand_pose"].shape[0], -1).any(axis=1)
    assert untracked.sum() == 72 and glove["right_sensor_count"][:][untracked].tolist() == [5] * 72
    assert glove["right_sensor_pose"][:][untracked][:, :, 3, 3].all()
    assert zarr.open_group(str(result.final_path), mode="r").attrs["bad_episode"] is False
    await coordinator.close()


@pytest.mark.parametrize(
    "switches, decision", [({}, QcDecision.PASSED), ({"tracking_gap_marks_bad": True}, QcDecision.FLAGGED_BAD)]
)
async def test_one_row_holding_both_hands_is_data_enough_to_keep_and_is_judged_as_one_row(
    tmp_path, switches, decision
):
    coordinator = _coordinator(tmp_path / "out", **switches)
    coordinator.set_task("pour water")
    result = await qc_takes.record(
        coordinator, _frames(lambda index, at: () if index == 90 else ("left", "right"))
    )

    assert result.disposition is Disposition.KEPT and result.qc_decision is decision
    sentence = "The gloves held a pose for both hands in 1 of 181 rows of the take."
    described = describe_result(result)
    flagged = decision is QcDecision.FLAGGED_BAD
    assert described["reasons"] == ([sentence] if flagged else [])
    assert described["warnings"] == ([] if flagged else [sentence])
    await coordinator.close()


async def test_a_tracked_hand_that_holds_still_still_marks_the_take_bad(tmp_path):
    coordinator = _coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    result = await qc_takes.record(coordinator, _frames(lambda index, at: (), frozen_hands=True))

    assert result.disposition is Disposition.KEPT and result.qc_decision is QcDecision.FLAGGED_BAD
    assert result.capture_quality.issues == (
        "manus_glove/left_hand_pose: no motion for 3.00s (limit 1.0s, eps 1e-06)",
        "manus_glove/right_hand_pose: no motion for 3.00s (limit 1.0s, eps 1e-06)",
    )
    await coordinator.close()
