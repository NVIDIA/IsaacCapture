# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from isaaccapture import schema
from isaaccapture_examples.mcap_record_replay import (
    record_joint_state,
    replay_joint_state,
)
from isaaccapture_examples.mcap_record_replay.joint_state_common import sample_counts


def gripper(position, valid=True, device="serial"):
    return schema.JointStateOutput(
        joints=[schema.JointState("gripper", position, valid=valid)], device_id=device
    )


def test_replay_multiple_collections_and_recovery(joint_state_mcap, capsys):
    arm = schema.JointStateOutput(
        joints=[
            schema.JointState("elbow", -0.5),
            schema.JointState("wrist", 1.0, valid=False),
        ],
        device_id="leader",
    )
    path = joint_state_mcap(
        {
            "left": [gripper(0.0), gripper(0.045, False), None, gripper(0.025)],
            "arm": [arm],
        }
    )
    assert sample_counts(path, None) == {"left": (5, 4), "arm": (2, 1)}
    assert replay_joint_state.main(["replay", str(path)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "0: left serial gripper=0.000000",
        "0: arm leader elbow=-0.500000 wrist=invalid",
        "1: left serial gripper=invalid",
        "2: left missing",
        "3: left serial gripper=0.025000",
    ]


def test_replay_selected_collection_from_latest_take(
    joint_state_mcap, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    joint_state_mcap(
        {"left": [gripper(0.05)], "right": [gripper(0.01)]},
        recordings / "joint_state_take.mcap",
    )
    (recordings / "hands_other.mcap").touch()
    assert replay_joint_state.main(["replay", "--collections", "right"]) == 0
    assert capsys.readouterr().out.strip() == "0: right serial gripper=0.010000"
    with pytest.raises(ValueError, match="unknown"):
        replay_joint_state.main(["replay", "--collections", "unknown"])


def test_reject_device_change_within_collection(joint_state_mcap):
    path = joint_state_mcap({"left": [gripper(0.01), gripper(0.02, device="other")]})
    with pytest.raises(ValueError, match="device_id"):
        replay_joint_state.main(["replay", str(path)])


def test_existing_output_is_untouched(tmp_path):
    path = tmp_path / "run.mcap"
    path.write_bytes(b"previous run")
    with pytest.raises(SystemExit) as error:
        record_joint_state.main(["record", "1", str(path), "--collections", "left"])
    assert error.value.code == 2
    assert path.read_bytes() == b"previous run"


@pytest.mark.parametrize(
    "duration,ids",
    [
        ("0", "left"),
        ("nan", "left"),
        ("inf", "left"),
        ("1", "left,left"),
        ("1", "left,"),
    ],
)
def test_reject_invalid_record_arguments(duration, ids):
    with pytest.raises(SystemExit) as error:
        record_joint_state.main(["record", duration, "--collections", ids])
    assert error.value.code == 2
