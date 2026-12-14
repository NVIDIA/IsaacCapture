# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import synth

import egocap_to_human1m as converter


@pytest.fixture
def delivered(take, out_dir, delivery):
    assert converter.convert(take, out_dir, metadata=delivery).ok
    return out_dir


@pytest.fixture
def copy_of(delivered, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(delivered, copy)
    return copy


def test_validate_without_source_notes_comparison_not_performed(delivered):
    report = converter.validate(delivered)
    assert report.ok
    infos = [f for f in report.findings if f.severity == "info"]
    assert infos and "not performed" in infos[0].message


def test_validate_with_source_ok(delivered, take):
    report = converter.validate(delivered, source=take)
    assert report.ok, synth.codes(report)
    assert not any(f.severity == "info" and "not performed" in f.message for f in report.findings)


def test_validate_writes_nothing(delivered, take):
    before = synth.sha_tree(delivered)
    converter.validate(delivered, source=take)
    assert synth.sha_tree(delivered) == before


def test_validate_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        converter.validate(tmp_path / "nope")


def test_validate_corrupt_video_blocks(copy_of):
    video = next(iter(synth.videos(copy_of / "shard-0000").values()))[0]
    video.write_bytes(video.read_bytes()[:50])
    report = converter.validate(copy_of)
    assert not report.ok
    assert synth.blocking_codes(report) & {"verify.video", "verify.video_frames", "verify.video_span"}


def test_validate_missing_video_blocks(copy_of):
    video = next(iter(synth.videos(copy_of / "shard-0000").values()))[0]
    video.unlink()
    assert "verify.video_missing" in synth.blocking_codes(converter.validate(copy_of))


def test_validate_corrupt_parquet_blocks(copy_of):
    path = min((copy_of / "shard-0000" / "data").glob("chunk-*/file-*.parquet"))
    path.write_bytes(b"not parquet")
    try:
        report = converter.validate(copy_of)
    except Exception as error:  # noqa: BLE001 - recorded: an unreadable table should be a finding, not a traceback
        pytest.fail(f"validate raised {type(error).__name__}: {error}")
    assert not report.ok


def test_validate_detects_altered_values_against_source(copy_of, take):
    path = min((copy_of / "shard-0000" / "data").glob("chunk-*/file-*.parquet"))
    table = pq.read_table(path)
    index = table.column_names.index("observation.state.camera_position")
    rows = table.column(index).to_pylist()
    rows[3] = [v + 1.0 for v in rows[3]]
    table = table.set_column(index, table.schema.field(index), pa.array(rows, type=table.schema.field(index).type))
    pq.write_table(table, path)
    report = converter.validate(copy_of, source=take)
    assert "verify.values" in synth.blocking_codes(report)


def test_validate_with_wrong_source_blocks(delivered, make_take):
    other = make_take(synth.Spec(episode_id="other"), session="elsewhere")
    report = converter.validate(delivered, source=other)
    assert not report.ok


def test_validate_without_delivery_record_warns(copy_of):
    (copy_of / "delivery.json").unlink()
    report = converter.validate(copy_of)
    assert report.ok
    assert any(f.code == "verify.record" and f.severity == "warning" for f in report.findings)
