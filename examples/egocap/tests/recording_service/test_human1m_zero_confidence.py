# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A visible hand with zero confidence publishes through the real shard writer; empty inputs fail before it exists.

The writer tests need ``data_quality_toolkit.human1m`` (pyarrow, OpenCV, ``ffprobe``, ``ffmpeg``) and are skipped
with the reason when it cannot be imported.
"""

import importlib
import shutil

import pytest
from test_human1m_recorder import (  # noqa: F401 - the fixture resets CountingEncoder.instances
    ROWS,
    CountingEncoder,
    _reset_encoders,
    context,
    feed,
    full_inputs,
)

from recording_service.human1m_fields import HandEvidence, Human1MInputs, MissingEvidence
from recording_service.human1m_recorder import SHARD_DIR, Human1MDataRecorder, Human1MFormat

try:
    importlib.import_module("data_quality_toolkit.human1m.writer")
    importlib.import_module("pyarrow")

    _REASON = None
except ImportError as exc:  # pragma: no cover - depends on the environment
    _REASON = f"the Human-1M writer is not importable: {exc}"
real_writer = pytest.mark.skipif(
    _REASON is not None or shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None,
    reason=_REASON or "ffprobe/ffmpeg are not on PATH",
)


@real_writer
def test_visible_zero_confidence_hand_publishes_with_zero_geometry(tmp_path, request):
    import pyarrow.parquet as pq
    from data_quality_toolkit.human1m import schema

    inputs = full_inputs()
    labels = HandEvidence({"left": 1, "right": 1}, {"left": 0.0, "right": 0.9})
    inputs.hand_evidence = lambda view, continuity, sequence: labels
    recorder = Human1MFormat(lambda m: inputs).open_recorder(context(tmp_path))
    recorder.start()
    request.addfinalizer(recorder.abandon)
    feed(recorder)
    recorder.seal()

    assert not [f for f in recorder.findings if f.effect == "publication_blocked"]
    shard = recorder.container / SHARD_DIR
    assert shard.is_dir() and not (recorder.container / "shard.partial").exists()
    table = pq.read_table(shard / schema.DATA_PATH.format(chunk_index=0, file_index=0)).to_pydict()
    assert len(table["left_hand_mask"]) == ROWS
    for k in range(ROWS):
        assert not any(table["observation.state.hand_left_cam"][k])
        assert not any(table["observation.state.hand_left_cam_rotation"][k])
        assert table["left_hand_mask"][k] == 1
        assert table["left_hand_confidence"][k] == 0.0
        assert any(table["observation.state.hand_right_cam_rotation"][k])  # identity pose: unit quaternion
        assert table["right_hand_confidence"][k] == pytest.approx(0.9)


def test_start_with_empty_inputs_raises_before_any_shard_or_encoder(tmp_path):
    ctx = context(tmp_path)
    ctx.pending_dir.mkdir(parents=True)
    begun = []
    recorder = Human1MDataRecorder(
        ctx,
        Human1MInputs(),
        make_encoder=CountingEncoder,
        begin_shard=lambda *args, **kwargs: begun.append(args),
    )
    with pytest.raises(MissingEvidence) as caught:
        recorder.start()
    assert "head_camera_extrinsics" in caught.value.what
    assert begun == [] and CountingEncoder.instances == []
    assert not (ctx.pending_dir / SHARD_DIR).exists()
    assert not (ctx.pending_dir / f"{SHARD_DIR}.partial").exists()
    assert list(ctx.pending_dir.iterdir()) == []
