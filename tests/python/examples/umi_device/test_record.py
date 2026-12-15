# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import sys
from pathlib import Path

import pytest
from mcap.writer import CompressionType, Writer

from isaaccapture import schema
from isaaccapture_examples.umi_device import __main__ as recorder

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from repo_paths import repo_root  # noqa: E402


def test_existing_output_is_untouched(tmp_path):
    output = tmp_path / "run.mcap"
    output.write_bytes(b"previous run")
    with pytest.raises(FileExistsError):
        recorder.record(argparse.Namespace(mcap=output))
    assert output.read_bytes() == b"previous run"


def test_replay_tracked_openings_across_signal_loss(tmp_path, capsys):
    path = tmp_path / "run.mcap"
    bfbs = (repo_root() / "src/core/schema/golden/joint_state.bfbs").read_bytes()
    with path.open("wb") as stream:
        writer = Writer(stream, compression=CompressionType.NONE)
        writer.start()
        schema_id = writer.register_schema(
            "core.JointStateOutputRecord", "flatbuffer", bfbs
        )
        raw = writer.register_channel("left/joint_state", "flatbuffer", schema_id)
        tracked = writer.register_channel(
            "left/joint_state_tracked", "flatbuffer", schema_id
        )
        # The initial raw reading precedes the first tracker update.
        for i, opening in enumerate([0.08, 0.0, None, 0.045]):
            joint = schema.JointState(
                "gripper", opening or 0.0, valid=opening is not None
            )
            data = schema.JointStateOutput(joints=[joint], device_id="test-device")
            t = 1_000_000_000 + i * 10_000_000
            stamp = schema.DeviceDataTimestamp(t, t, i * 10_000_000)
            payload = schema.JointStateOutputRecord(data, stamp).to_bytes()
            writer.add_message(raw, t, payload, t)
            if i > 0:
                writer.add_message(tracked, t, payload, t)
        writer.finish()

    assert recorder.sample_counts(path, "left") == (4, 3)
    recorder.replay(argparse.Namespace(mcap=path, collection_id="left"))
    assert capsys.readouterr().out.splitlines() == [
        "0: test-device gripper=0.000000 m",
        "1: test-device gripper=invalid",
        "2: test-device gripper=0.045000 m",
    ]


def test_reject_device_change():
    data = schema.JointStateOutput(
        joints=[schema.JointState("gripper", 0.05)], device_id="other"
    )
    with pytest.raises(ValueError, match="device_id"):
        recorder.gripper_distance(data, "expected")
