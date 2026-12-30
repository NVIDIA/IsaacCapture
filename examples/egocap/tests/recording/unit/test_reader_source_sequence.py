# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-row source sequence numbers as read back from an episode written by the real EpisodeStore."""

import numpy as np
import zarr

from egocap.recording.dataset_reader import EpisodeReader
from egocap.recording.episode_store import EpisodeStore, FieldSpec, NumericSourceSpec, VideoSourceSpec

SEQUENCES = [5, None, 7]
NUMERIC = NumericSourceSpec("tracker", (FieldSpec("flag", "bool"),))
CAMERA = VideoSourceSpec("cam", 64, 48, 30.0, intrinsics=False)


def _episode(path):
    store = EpisodeStore(path, (NUMERIC,), (CAMERA,))
    store.start_encoders()
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    for i, seq in enumerate(SEQUENCES):
        store.append_numeric("tracker", float(i), float(i) + 0.01, {"flag": np.bool_(True)}, source_sequence=seq)
        store.append_video("cam", frame, float(i), float(i) + 0.02, None, source_sequence=seq)
    store.seal()
    return path


def test_sequences_round_trip_as_plain_ints_with_none_for_unknown(tmp_path):
    reader = EpisodeReader(_episode(tmp_path / "ep"))
    rows = [r.source_sequence for r in reader.numeric_rows("tracker")]
    frames = [f.source_sequence for f in reader.video_frames("cam")]
    assert rows == frames == SEQUENCES
    assert all(type(v) is int for v in rows if v is not None)
    assert all(type(v) is int for v in frames if v is not None)


def test_slices_keep_their_own_sequences(tmp_path):
    reader = EpisodeReader(_episode(tmp_path / "ep"))
    assert [r.source_sequence for r in reader.numeric_rows("tracker", 1, 3)] == [None, 7]
    assert [f.source_sequence for f in reader.video_frames("cam", 2, 3)] == [7]


def test_legacy_episode_without_the_array_reads_none_everywhere(tmp_path):
    path = _episode(tmp_path / "ep")
    group = zarr.open_group(str(path), mode="r+")
    for source in ("tracker", "cam"):
        del group[source]["source_sequence"]
    reader = EpisodeReader(path)
    assert [r.source_sequence for r in reader.numeric_rows("tracker")] == [None] * 3
    assert [f.source_sequence for f in reader.video_frames("cam")] == [None] * 3
