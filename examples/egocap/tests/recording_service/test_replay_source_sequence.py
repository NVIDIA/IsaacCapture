# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""``sample_stream`` carries the stored source sequence into the service samples as a plain int."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[2] / "recording" / "tools" / "replay_episode.py"


@pytest.fixture
def tool():
    sys.path.insert(0, str(TOOL.parent))
    pytest.importorskip("egocap")
    import replay_episode  # noqa: PLC0415

    return replay_episode


class FakeReader:
    def is_video(self, name):
        return name == "cam"

    def numeric_rows(self, name, start, stop):
        for seq in (5, None):
            yield SimpleNamespace(capture_time=1.0, receive_time=2.0, fields={"v": 1}, source_sequence=seq)

    def video_frames(self, name, start, stop):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        for seq in (7, None):
            yield SimpleNamespace(
                image_rgb=image, capture_time=1.0, receive_time=2.0, intrinsics=None, source_sequence=seq
            )


def test_numeric_samples_carry_source_sequence(tool):
    samples = list(tool.sample_stream(FakeReader(), "num", 2))
    assert [s.source_sequence for s in samples] == [5, None]
    assert type(samples[0].source_sequence) is int


def test_video_samples_carry_source_sequence(tool):
    samples = list(tool.sample_stream(FakeReader(), "cam", 2))
    assert [s.source_sequence for s in samples] == [7, None]
    assert type(samples[0].source_sequence) is int


def test_reader_values_are_plain_ints_not_numpy(tool, tmp_path):
    """The service validation rejects np.int64, so a real reader must hand over a builtin int."""
    from egocap.recording.dataset_reader import EpisodeReader  # noqa: PLC0415
    from egocap.recording.episode_store import EpisodeStore, FieldSpec, NumericSourceSpec  # noqa: PLC0415

    spec = NumericSourceSpec("t", (FieldSpec("v", "float64"),))
    store = EpisodeStore(tmp_path / "ep", (spec,), ())
    store.append_numeric("t", 0.0, 0.1, {"v": np.float64(1)}, source_sequence=9)
    store.seal()
    (sample,) = tool.sample_stream(EpisodeReader(tmp_path / "ep"), "t", 1)
    assert sample.source_sequence == 9 and type(sample.source_sequence) is int
