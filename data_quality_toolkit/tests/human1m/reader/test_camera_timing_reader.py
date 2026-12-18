# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""``Episode.camera_timing``: the optional acquisition summary of a shard, read lazily and checked on first use."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from data_quality_toolkit.human1m import reader
from data_quality_toolkit.human1m.acquisition import CAMERA_TIMING_PATH, CameraTiming, write_camera_timing
from data_quality_toolkit.human1m.reader import shard as shard_module

REPO_ROOT = Path(__file__).resolve().parents[4]
CAM, WRIST, UNAVAILABLE = "cam0", "wrist_left", "wrist_right"


def rows_for(episode):
    return [
        CameraTiming(episode, CAM, 301, 100.0, 105.0, "capture"),
        CameraTiming(episode, WRIST, 259, 450.0, 455.0, "mapped_capture"),
        CameraTiming(episode, UNAVAILABLE, 300, None, None, "unavailable", "receive_only"),
    ]


@pytest.fixture
def timed(copy_of, rich):
    """A private copy of the rich shard with timing rows for ``ep-a`` and ``ep-b`` (not ``ep-c``)."""
    copy = copy_of(rich.path, "timed")
    write_camera_timing(copy, rows_for("ep-a") + [CameraTiming("ep-b", CAM, 0, None, None, "capture")])
    return copy


def ref_of(shard, episode_id):
    return next(r for r in shard.episodes() if r.episode_id == episode_id)


def timing(path, episode_id):
    with reader.open_shard(path) as shard, shard.open_episode(ref_of(shard, episode_id)) as episode:
        return episode.camera_timing


def test_the_error_is_a_reader_error():
    assert issubclass(reader.AcquisitionError, reader.ReaderError)


def test_a_shard_without_the_file_gives_none(rich):
    assert timing(rich.path, "ep-a") is None


def test_a_shard_with_the_file_gives_the_rows_by_source_name(timed):
    found = timing(timed, "ep-a")
    assert set(found) == {CAM, WRIST, UNAVAILABLE}
    assert found[CAM] == CameraTiming("ep-a", CAM, 301, 100.0, 105.0, "capture")
    assert found[UNAVAILABLE].reason == "receive_only" and found[UNAVAILABLE].first_capture_s is None


def test_an_episode_gets_only_its_own_rows(timed):
    found = timing(timed, "ep-b")
    assert list(found) == [CAM] and found[CAM].sample_count == 0 and found[CAM].episode_id == "ep-b"


def test_an_episode_without_rows_gets_an_empty_mapping(timed):
    found = timing(timed, "ep-c")
    assert found is not None and len(found) == 0


def test_the_mapping_is_read_only(timed):
    found = timing(timed, "ep-a")
    with pytest.raises(TypeError):
        found["other"] = found[CAM]
    with pytest.raises(TypeError):
        del found[CAM]


def test_changing_the_returned_mapping_does_not_reach_the_cache(timed):
    with reader.open_shard(timed) as shard:
        first = shard.camera_timing_of("ep-a")
        first.clear()
        assert len(shard.camera_timing_of("ep-a")) == 3


def test_an_unknown_or_missing_episode_id_has_an_empty_summary(timed):
    with reader.open_shard(timed) as shard:
        assert shard.camera_timing_of("not-there") == {}
        assert shard.camera_timing_of(None) == {}


def test_a_shard_without_the_file_has_no_summary_for_any_id(rich):
    with reader.open_shard(rich.path) as shard:
        assert shard.camera_timing_of("ep-a") is None and shard.camera_timing_of(None) is None


def test_an_episode_without_an_id_gets_an_empty_mapping(timed, monkeypatch):
    with reader.open_shard(timed) as shard:
        episode = shard.open_episode(ref_of(shard, "ep-a"))
        monkeypatch.setattr(episode, "ref", type(episode.ref)(**{**episode.ref.__dict__, "episode_id": None}))
        assert len(episode.camera_timing) == 0


# -- the standard data does not depend on the file -----------------------------------------------------------
def test_removing_the_file_leaves_the_standard_data_unchanged(timed, copy_of):
    bare = copy_of(timed, "bare")
    (bare / CAMERA_TIMING_PATH).unlink()
    with reader.open_shard(timed) as with_file, reader.open_shard(bare) as without:
        assert with_file.revision != without.revision
        assert with_file.frame_count == without.frame_count
        for ref in with_file.episodes():
            a = with_file.open_episode(ref).read()
            b = without.open_episode(ref_of(without, ref.episode_id)).read()
            assert list(a) == list(b)
            for name in a:
                assert a[name].dtype == b[name].dtype and a[name].shape == b[name].shape, name
                assert np.array_equal(np.ma.getmaskarray(a[name]), np.ma.getmaskarray(b[name])), name
                assert np.array_equal(np.ma.getdata(a[name]), np.ma.getdata(b[name])), name


def test_the_file_extends_the_revision_only_through_its_own_path(rich, timed):
    with reader.open_shard(rich.path) as bare, reader.open_shard(timed) as with_file:
        assert bare.revision != with_file.revision


# -- stale references ----------------------------------------------------------------------------------------
def test_a_reference_is_stale_after_the_file_appears(copy_of, rich):
    copy = copy_of(rich.path, "appear")
    with reader.open_shard(copy) as shard:
        ref = ref_of(shard, "ep-a")
    write_camera_timing(copy, rows_for("ep-a"))
    with reader.open_shard(copy) as fresh, pytest.raises(reader.StaleReferenceError):
        fresh.open_episode(ref)


def test_a_reference_is_stale_after_the_file_disappears(timed):
    with reader.open_shard(timed) as shard:
        ref = ref_of(shard, "ep-a")
    (timed / CAMERA_TIMING_PATH).unlink()
    with reader.open_shard(timed) as fresh, pytest.raises(reader.StaleReferenceError):
        fresh.open_episode(ref)


def test_writing_no_rows_removes_the_evidence_and_changes_the_revision(timed):
    with reader.open_shard(timed) as shard:
        ref = ref_of(shard, "ep-a")
        before = shard.revision
    assert write_camera_timing(timed, []) is None
    assert not (timed / CAMERA_TIMING_PATH).exists() and list(timed.rglob("*.part")) == []
    with reader.open_shard(timed) as fresh:
        assert fresh.revision != before
        assert fresh.camera_timing_of("ep-a") is None
        with pytest.raises(reader.StaleReferenceError):
            fresh.open_episode(ref)
    assert timing(timed, "ep-a") is None


def test_a_reference_is_stale_after_the_file_is_replaced(timed):
    with reader.open_shard(timed) as shard:
        ref = ref_of(shard, "ep-a")
    write_camera_timing(timed, rows_for("ep-a")[:1])
    with reader.open_shard(timed) as fresh, pytest.raises(reader.StaleReferenceError):
        fresh.open_episode(ref)


def test_a_reference_survives_when_the_file_is_untouched(timed):
    with reader.open_shard(timed) as shard:
        ref = ref_of(shard, "ep-a")
    with reader.open_shard(timed) as again:
        assert len(again.open_episode(ref).camera_timing) == 3


# -- damaged evidence ----------------------------------------------------------------------------------------
def assert_ordinary_reads_work(shard, episode_id="ep-a"):
    episode = shard.open_episode(ref_of(shard, episode_id))
    assert len(episode.read()["index"]) > 0
    assert episode.observations


def test_a_damaged_file_raises_only_on_camera_timing(timed):
    (timed / CAMERA_TIMING_PATH).write_bytes(b"garbage")
    with reader.open_shard(timed) as shard:
        assert_ordinary_reads_work(shard)
        episode = shard.open_episode(ref_of(shard, "ep-a"))
        with pytest.raises(reader.AcquisitionError, match="cannot be read") as caught:
            _ = episode.camera_timing
        assert isinstance(caught.value.__cause__, ValueError)
        assert_ordinary_reads_work(shard)
        with pytest.raises(reader.AcquisitionError):
            _ = episode.camera_timing


def test_an_invalid_stored_row_raises_acquisition_error(timed):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(timed / CAMERA_TIMING_PATH)
    bogus = pa.array(["bogus"] * table.num_rows)
    pq.write_table(
        table.set_column(table.schema.get_field_index("basis"), "basis", bogus), timed / CAMERA_TIMING_PATH
    )
    with reader.open_shard(timed) as shard:
        assert_ordinary_reads_work(shard)
        with pytest.raises(reader.AcquisitionError, match="basis"):
            _ = shard.open_episode(ref_of(shard, "ep-a")).camera_timing


def test_an_orphan_episode_id_raises_acquisition_error(timed):
    write_camera_timing(timed, rows_for("ep-a") + [CameraTiming("ep-zzz", CAM, 3, 1.0, 2.0, "capture")])
    with reader.open_shard(timed) as shard:
        assert_ordinary_reads_work(shard)
        with pytest.raises(reader.AcquisitionError, match="ep-zzz") as caught:
            _ = shard.open_episode(ref_of(shard, "ep-a")).camera_timing
        assert caught.value.location["source_name"] == CAM
        assert_ordinary_reads_work(shard, "ep-b")


def assert_only_camera_timing_fails(path, match="not a regular file|cannot be read"):
    with reader.open_shard(path) as shard:
        assert_ordinary_reads_work(shard)
        episode = shard.open_episode(ref_of(shard, "ep-a"))
        with pytest.raises(reader.AcquisitionError, match=match):
            _ = episode.camera_timing
        assert_ordinary_reads_work(shard)


def test_a_directory_at_the_path_raises_only_on_camera_timing(timed):
    (timed / CAMERA_TIMING_PATH).unlink()
    (timed / CAMERA_TIMING_PATH).mkdir()
    assert_only_camera_timing_fails(timed)


def test_a_broken_symlink_at_the_path_raises_only_on_camera_timing(timed):
    target = timed / CAMERA_TIMING_PATH
    target.unlink()
    try:
        target.symlink_to(timed / "does-not-exist")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not supported here")
    assert_only_camera_timing_fails(timed)


# -- caching and laziness ------------------------------------------------------------------------------------
@pytest.fixture
def loads(monkeypatch):
    calls = []
    real = shard_module.read_camera_timing

    def spy(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(shard_module, "read_camera_timing", spy)
    return calls


def test_the_table_is_read_once_per_open_shard(timed, loads):
    with reader.open_shard(timed) as shard:
        for episode_id in ("ep-a", "ep-b", "ep-c", "ep-a"):
            _ = shard.open_episode(ref_of(shard, episode_id)).camera_timing
    assert len(loads) == 1


def test_a_missing_file_is_looked_up_once_and_remembered(rich, loads):
    with reader.open_shard(rich.path) as shard:
        for _ in range(3):
            assert shard.open_episode(ref_of(shard, "ep-a")).camera_timing is None
    assert loads == []


def test_close_drops_the_cache_and_the_table_reloads(timed, loads):
    shard = reader.open_shard(timed)
    ref = ref_of(shard, "ep-a")
    assert len(shard.open_episode(ref).camera_timing) == 3
    shard.close()
    assert shard._timing is None
    assert len(shard.open_episode(ref).camera_timing) == 3
    shard.close()
    assert len(loads) == 2


def test_a_cached_absence_is_dropped_by_close(timed, loads):
    (timed / CAMERA_TIMING_PATH).rename(timed / "moved")
    shard = reader.open_shard(timed)
    ref = ref_of(shard, "ep-a")
    assert shard.camera_timing_of("ep-a") is None
    (timed / "moved").rename(timed / CAMERA_TIMING_PATH)
    assert shard.camera_timing_of("ep-a") is None
    shard.close()
    assert len(shard.camera_timing_of("ep-a")) == 3
    assert ref


def test_discovery_and_open_episode_do_not_read_the_table(timed, loads):
    list(reader.discover_shards(timed.parent))
    list(reader.discover_episodes(timed.parent))
    with reader.open_shard(timed) as shard:
        for ref in shard.episodes():
            shard.open_episode(ref)
    assert loads == []


def test_opening_episodes_does_not_import_the_decoder_or_read_the_table(timed):
    code = (
        "import sys\n"
        "from data_quality_toolkit.human1m import reader\n"
        "from data_quality_toolkit.human1m.reader import shard as m\n"
        "m.read_camera_timing = lambda p: sys.exit('timing table read')\n"
        "s = reader.open_shard(sys.argv[1])\n"
        "[s.open_episode(r) for r in s.episodes()]\n"
        "sys.exit('av imported' if 'av' in sys.modules else 0)\n"
    )
    _run(code, timed)


def _run(code, path):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr or done.stdout


def test_reading_timing_does_not_import_the_decoder(timed):
    code = (
        "import sys\n"
        "from data_quality_toolkit.human1m import reader\n"
        "s = reader.open_shard(sys.argv[1])\n"
        "ep = s.open_episode(next(iter(s.episodes())))\n"
        "assert ep.camera_timing is not None\n"
        "sys.exit('av imported' if 'av' in sys.modules else 0)\n"
    )
    _run(code, timed)


def test_camera_timing_opens_no_video(timed, mp4_opens):
    mp4_opens.clear()
    assert len(timing(timed, "ep-a")) == 3
    assert mp4_opens == []
