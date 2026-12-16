# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The replay tool carries per-joint validity masks and source sequences through the service unchanged."""

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

from egocap.recording.dataset_reader import EpisodeReader
from egocap.recording.episode_layout import write_episode_attributes
from egocap.recording.episode_store import EpisodeStore, FieldSpec, NumericSourceSpec
from recording_service import Disposition

TOOL = Path(__file__).resolve().parents[2] / "recording" / "tools" / "replay_episode.py"
ROWS = 5
SEQUENCES = [3, 4, None, 8, 9]
SPEC = NumericSourceSpec(
    "glove",
    (
        FieldSpec("left_hand_pose", "float64", (25, 4, 4)),
        FieldSpec("left_hand_joint_valid", "bool", (25,)),
        FieldSpec("right_hand_joint_valid", "bool", (25,)),
    ),
)


@pytest.fixture
def tool():
    """The replay tool module, imported by path."""
    sys.path.insert(0, str(TOOL.parent))
    pytest.importorskip("egocap")
    import replay_episode  # noqa: PLC0415

    return replay_episode


def _masks(row: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-specific masks, including an all-invalid one and an all-valid one."""
    left = np.ones(25, dtype=bool)
    left[row] = False
    right = np.zeros(25, dtype=bool) if row == 0 else np.ones(25, dtype=bool)
    return left, right


def _input_episode(path: Path) -> Path:
    """A sealed glove episode with masks and sequences, carrying the attribute the tool reads."""
    store = EpisodeStore(path, (SPEC,), ())
    for i in range(ROWS):
        left, right = _masks(i)
        pose = np.zeros((25, 4, 4))
        pose[left] = np.eye(4) * (i + 1)  # invalid slots stay zero, as the recorder stores them
        fields = {"left_hand_pose": pose, "left_hand_joint_valid": left, "right_hand_joint_valid": right}
        store.append_numeric("glove", float(i), float(i) + 0.01, fields, source_sequence=SEQUENCES[i])
    store.seal()
    write_episode_attributes(path, {"task_description": "replay"})
    return path


def test_masks_and_sequences_round_trip_through_the_replay(tool, tmp_path):
    source = EpisodeReader(_input_episode(tmp_path / "in"))
    _selection, result = asyncio.run(tool.replay(source, tmp_path / "out", None))
    assert result.disposition is Disposition.KEPT
    output = EpisodeReader(result.final_path)
    assert output.has_joint_validity("glove", "left") and output.has_joint_validity("glove", "right")
    before, after = list(source.numeric_rows("glove")), list(output.numeric_rows("glove"))
    assert [r.source_sequence for r in after] == SEQUENCES == [r.source_sequence for r in before]
    for b, a in zip(before, after, strict=True):
        for name in ("left_hand_joint_valid", "right_hand_joint_valid", "left_hand_pose"):
            assert a.fields[name].dtype == b.fields[name].dtype
            assert np.array_equal(a.fields[name], b.fields[name])
