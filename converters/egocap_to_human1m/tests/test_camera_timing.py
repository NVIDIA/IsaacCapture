# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import synth
import yaml
import zarr
from data_quality_toolkit import sdk
from data_quality_toolkit.human1m.acquisition import CAMERA_TIMING_PATH, read_camera_timing
from data_quality_toolkit.human1m.reader import open_shard

import egocap_to_human1m as converter
from egocap_to_human1m import camera_timing
from egocap_to_human1m.native import Take

HEAD, WRIST = "head_camera", "left_cam"


def _entries(**meanings):
    """A ``timing`` attribute whose camera entries are the given ``{camera: entry}`` mapping."""
    streams = {s: {"qualified": True} for s in ("pico_controller", "manus_glove")}
    return {"timing": {"event_time": {**streams, **meanings}}}


def _qualified(*cameras):
    return {c: {"qualified": True, "meaning": "sensor_capture"} for c in cameras}


def _spec(**kwargs):
    attrs = kwargs.pop("attrs", None) or _entries(**_qualified(HEAD, WRIST))
    return synth.Spec(attrs=attrs, **kwargs)


def _convert(take, out, delivery, flag=True, accept=()):
    delivery["clock"]["accept_unqualified"] = list(accept)
    report = converter.convert(take, out, metadata=delivery, camera_timing=flag)
    assert report.ok, synth.codes(report)
    return report


def _rows(out, shard="shard-0000"):
    return {r.key: r for r in read_camera_timing(out / shard / CAMERA_TIMING_PATH)}


def _times(spec, camera):
    return synth.camera_times(spec, camera)


# --- default off -------------------------------------------------------------------------------------------------


def test_default_off_writes_no_summary_and_leaves_the_output_unchanged(make_take, tmp_path, delivery):
    take = make_take(_spec())
    plain, off = tmp_path / "plain" / "batch", tmp_path / "off" / "batch"
    plain.parent.mkdir()
    off.parent.mkdir()
    assert converter.convert(take, plain, metadata=delivery).ok
    assert converter.convert(take, off, metadata=delivery, camera_timing=False).ok
    for out in (plain, off):
        assert not (out / "shard-0000" / "extensions").exists()
        assert not list(out.rglob("camera_timing*"))
    assert _shard_tree(plain) == _shard_tree(off)


def _shard_tree(out):
    return {p: h for p, h in synth.sha_tree(out).items() if p.startswith("shard-")}


def test_enabled_output_differs_only_by_the_summary(make_take, tmp_path, delivery):
    take = make_take(_spec())
    off, on = tmp_path / "off" / "batch", tmp_path / "on" / "batch"
    off.parent.mkdir()
    on.parent.mkdir()
    _convert(take, off, delivery, flag=False)
    _convert(take, on, delivery, flag=True)
    off_tree, on_tree = _shard_tree(off), _shard_tree(on)
    extra = set(on_tree) - set(off_tree)
    assert extra and all("camera_timing" in p for p in extra)
    assert all(on_tree[p] == off_tree[p] for p in off_tree if p.startswith("shard-0000/data"))
    assert set(off_tree) <= set(on_tree)


# --- rows ----------------------------------------------------------------------------------------------------------


def test_qualified_camera_counts_the_whole_recording_not_the_selected_rows(make_take, out_dir, delivery):
    spec = _spec(frames=12, track_start_frame=3, track_stop_frames=3, margin_s=0.01)
    take = make_take(spec)
    _convert(take, out_dir, delivery)
    delivered = synth.read_info(out_dir / "shard-0000")["total_frames"]
    assert delivered < 12  # the alignment dropped frames the camera still recorded
    rows = _rows(out_dir)
    for camera in (HEAD, WRIST):
        row = rows[("ep-0001", camera)]
        times = _times(spec, camera)
        assert (row.basis, row.reason) == ("mapped_capture", None)
        assert row.sample_count == times.size == 12
        assert row.first_capture_s == pytest.approx(times[0]) and row.last_capture_s == pytest.approx(times[-1])


class _FakeTake:
    """A take whose capture times are in memory; reading the whole array or an unqualified camera's ends fails."""

    def __init__(self, times, entries, cameras=None):
        self.times = {c: np.asarray(v, dtype=float) for c, v in times.items()}
        self.entries = entries
        self.cameras = list(cameras if cameras is not None else times)
        self.endpoint_reads = []

    def has(self, camera, name):
        return camera in self.times and name == "capture_time"

    def rows(self, camera):
        return int(self.times[camera].size)

    def shape(self, camera, name):
        return self.times[camera].shape

    def endpoints(self, camera, name):
        self.endpoint_reads.append(camera)
        return float(self.times[camera][0]), float(self.times[camera][-1])

    def array(self, camera, name):
        raise AssertionError("the whole capture_time array must not be loaded")

    def timing(self):
        return self.entries

    def qualified(self, camera):
        entry = self.entries.get(camera)
        return isinstance(entry, dict) and entry.get("qualified") is True


_CAPTURE = {"qualified": True, "meaning": "sensor_capture"}


def _one(times, entry=_CAPTURE, delivered=("c",)):
    take = _FakeTake({"c": times}, {"c": entry} if entry is not None else {})
    return camera_timing.rows_of(SimpleNamespace(episode_id="e", cameras=list(delivered), take=take)), take


def test_repeated_and_reversed_endpoints_are_kept_as_recorded():
    (row,), _ = _one([5.0, 3.0, 9.0, 4.0, 5.0])
    assert (row.sample_count, row.first_capture_s, row.last_capture_s) == (5, 5.0, 5.0)
    assert row.basis == "mapped_capture"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("end", ["first", "last"])
def test_non_finite_endpoint_on_a_qualified_camera_is_invalid_endpoint(bad, end):
    times = np.array([1.0, 2.0, 3.0])
    times[0 if end == "first" else -1] = bad
    (row,), _ = _one(times)
    assert (row.basis, row.reason) == ("unavailable", "invalid_endpoint")
    assert (row.sample_count, row.first_capture_s, row.last_capture_s) == (3, None, None)
    row.validate()


def test_non_finite_interior_sample_does_not_change_the_endpoints():
    (row,), _ = _one([1.0, np.nan, 3.0])
    assert (row.basis, row.first_capture_s, row.last_capture_s) == ("mapped_capture", 1.0, 3.0)


def test_a_qualified_camera_with_no_samples_has_no_endpoints_and_is_not_read():
    (row,), take = _one([])
    assert (row.sample_count, row.first_capture_s, row.last_capture_s) == (0, None, None)
    assert take.endpoint_reads == []


@pytest.mark.parametrize(
    "entry, reason",
    [
        ({"qualified": True}, "unknown_clock"),
        ({"qualified": True, "meaning": "something_else"}, "unknown_clock"),
        ({"qualified": True, "meaning": None}, "unknown_clock"),
        ({"qualified": True, "meaning": "frame_ready"}, "frame_ready_time"),
        ({"qualified": False, "meaning": "sensor_capture"}, "unknown_clock"),
        ({"qualified": "yes", "meaning": "sensor_capture"}, "unknown_clock"),
        (None, "unknown_clock"),
    ],
    ids=[
        "no-meaning",
        "other-meaning",
        "null-meaning",
        "frame-ready",
        "unqualified-capture",
        "non-literal",
        "no-entry",
    ],
)
def test_only_qualified_sensor_capture_is_mapped_and_nothing_else_reads_endpoints(entry, reason):
    (row,), take = _one([1.0, 2.0, 3.0], entry)
    assert (row.basis, row.reason) == ("unavailable", reason)
    assert (row.sample_count, row.first_capture_s, row.last_capture_s) == (3, None, None)
    assert take.endpoint_reads == []


def test_every_recorded_camera_with_capture_times_gets_a_row_whatever_was_delivered():
    take = _FakeTake({"a": [1.0, 2.0], "b": [3.0, 4.0, 5.0]}, {"a": _CAPTURE, "b": _CAPTURE}, ["a", "b", "nodata"])
    rows = camera_timing.rows_of(SimpleNamespace(episode_id="e", cameras=["a"], take=take))
    assert [(r.source_name, r.sample_count) for r in rows] == [("a", 2), ("b", 3)]  # no array, no row
    assert take.endpoint_reads == ["a", "b"]


def test_undelivered_malformed_capture_time_is_skipped_but_an_empty_1d_one_is_kept():
    take = _FakeTake(
        {"bad": np.zeros((3, 2)), "empty": [], "ok": [1.0, 2.0]}, {c: _CAPTURE for c in ("bad", "empty", "ok")}
    )
    rows = camera_timing.rows_of(SimpleNamespace(episode_id="e", cameras=[], take=take))
    assert [(r.source_name, r.sample_count) for r in rows] == [("empty", 0), ("ok", 2)]
    assert take.endpoint_reads == ["ok"]


def test_frame_ready_is_unavailable_with_the_real_count(make_take, out_dir, delivery):
    entries = _qualified(HEAD)
    entries[WRIST] = {"qualified": False, "meaning": "frame_ready"}
    spec = _spec(frames=12, attrs=_entries(**entries))
    take = make_take(spec)
    _convert(take, out_dir, delivery, accept=[WRIST])
    row = _rows(out_dir)[("ep-0001", WRIST)]
    assert (row.basis, row.reason) == ("unavailable", "frame_ready_time")
    assert (row.first_capture_s, row.last_capture_s) == (None, None)
    assert row.sample_count == _times(spec, WRIST).size
    assert _rows(out_dir)[("ep-0001", HEAD)].basis == "mapped_capture"


@pytest.mark.parametrize(
    "entry",
    [
        None,
        {"qualified": False},
        {"qualified": "yes", "meaning": "sensor_capture"},
        {"meaning": "sensor_capture"},
        {"qualified": True},
        {"qualified": True, "meaning": "other"},
    ],
    ids=["no-entry", "unqualified", "non-literal-true", "no-qualified-key", "qualified-no-meaning", "qualified-other"],
)
def test_unqualified_or_missing_entry_is_unknown_clock(make_take, out_dir, delivery, entry):
    entries = _qualified(HEAD)
    if entry is not None:
        entries[WRIST] = entry
    spec = _spec(frames=12, attrs=_entries(**entries))
    take = make_take(spec)
    _convert(take, out_dir, delivery, accept=[WRIST])
    row = _rows(out_dir)[("ep-0001", WRIST)]
    assert (row.basis, row.reason) == ("unavailable", "unknown_clock")
    assert (row.first_capture_s, row.last_capture_s) == (None, None) and row.sample_count == 12


def test_recorded_but_undelivered_camera_gets_a_row_with_its_real_count(make_take, out_dir, delivery):
    spec = _spec(frames=12, wrist_frames=9)
    take = make_take(spec)
    delivery["cameras"]["views"] = {HEAD: "main"}
    report = _convert(take, out_dir, delivery)
    assert "source.camera_unexpected" in synth.codes(report)
    rows = _rows(out_dir)
    assert set(rows) == {("ep-0001", HEAD), ("ep-0001", WRIST)}
    wrist = rows[("ep-0001", WRIST)]
    times = _times(spec, WRIST)
    assert (wrist.basis, wrist.reason, wrist.sample_count) == ("mapped_capture", None, 9)
    assert wrist.first_capture_s == pytest.approx(times[0]) and wrist.last_capture_s == pytest.approx(times[-1])


def test_undelivered_unqualified_camera_gets_an_unavailable_row(make_take, out_dir, delivery):
    spec = _spec(frames=12, attrs=_entries(**_qualified(HEAD)))
    delivery["cameras"]["views"] = {HEAD: "main"}
    _convert(make_take(spec), out_dir, delivery)
    row = _rows(out_dir)[("ep-0001", WRIST)]
    assert (row.basis, row.reason, row.sample_count) == ("unavailable", "unknown_clock", 12)


def test_qualified_without_a_capture_meaning_is_unknown_clock_end_to_end(make_take, out_dir, delivery):
    spec = _spec(frames=12, attrs=_entries(**{HEAD: _qualified(HEAD)[HEAD], WRIST: {"qualified": True}}))
    take = make_take(spec)
    _convert(take, out_dir, delivery)
    row = _rows(out_dir)[("ep-0001", WRIST)]
    assert (row.basis, row.reason) == ("unavailable", "unknown_clock")
    assert (row.first_capture_s, row.last_capture_s) == (None, None) and row.sample_count == 12


def test_frame_ready_meaning_with_qualified_true_is_frame_ready_time_end_to_end(make_take, out_dir, delivery):
    entries = {**_qualified(HEAD), WRIST: {"qualified": True, "meaning": "frame_ready"}}
    _convert(make_take(_spec(attrs=_entries(**entries))), out_dir, delivery)
    assert _rows(out_dir)[("ep-0001", WRIST)].reason == "frame_ready_time"


@pytest.fixture
def guard_reads(monkeypatch):
    """While the summary rows are computed, whole-array reads fail and the camera whose ends are read is logged."""
    ends = []
    real_rows_of, real_endpoints = camera_timing.rows_of, Take.endpoints

    def refuse(self, source, name):
        raise AssertionError(f"{source}/{name} was loaded whole")

    def spy(self, source, name):
        ends.append(source)
        return real_endpoints(self, source, name)

    def guarded(item):
        with monkeypatch.context() as scope:
            scope.setattr(Take, "array", refuse)
            scope.setattr(Take, "endpoints", spy)
            return real_rows_of(item)

    monkeypatch.setattr(camera_timing, "rows_of", guarded)
    return ends


def test_summary_never_loads_the_whole_array_and_reads_only_qualified_ends(make_take, out_dir, delivery, guard_reads):
    entries = {**_qualified(HEAD), WRIST: {"qualified": False, "meaning": "frame_ready"}}
    take = make_take(_spec(attrs=_entries(**entries)))
    _convert(take, out_dir, delivery, accept=[WRIST])
    assert guard_reads and set(guard_reads) == {HEAD}


def test_unqualified_cameras_never_have_their_ends_read(make_take, out_dir, delivery, monkeypatch):
    def refuse(self, source, name):
        raise AssertionError("endpoints read")

    monkeypatch.setattr(Take, "endpoints", refuse)
    take = make_take(_spec(attrs=_entries()))
    _convert(take, out_dir, delivery, accept=[HEAD, WRIST])
    assert {r.reason for r in _rows(out_dir).values()} == {"unknown_clock"}


def test_take_without_any_timing_attribute_is_all_unknown_clock(make_take, out_dir, delivery):
    take = make_take(_spec(unqualified=(HEAD, WRIST)))
    group = zarr.open_group(str(take), mode="r+")
    del group.attrs["timing"]
    _convert(take, out_dir, delivery, accept=[HEAD, WRIST, "pico_controller", "manus_glove"])
    assert {r.reason for r in _rows(out_dir).values()} == {"unknown_clock"}


def test_non_finite_endpoint_end_to_end_never_publishes_a_bad_summary(make_take, out_dir, delivery):
    take = make_take(_spec(frames=12))
    group = zarr.open_group(str(take), mode="r+")
    times = np.array(group[WRIST]["capture_time"][:])
    times[-1] = np.nan
    group[WRIST]["capture_time"][:] = times
    report = converter.convert(take, out_dir, metadata=delivery, camera_timing=True)
    if report.ok:
        row = _rows(out_dir)[("ep-0001", WRIST)]
        assert (row.basis, row.reason) == ("unavailable", "invalid_endpoint")
    else:
        assert not out_dir.exists()


def test_several_takes_in_one_shard_have_rows_for_every_take(make_take, out_dir, delivery):
    make_take(_spec(episode_id="a"), session="s", episode="episode_0")
    make_take(_spec(episode_id="b", frames=14), session="s", episode="episode_1")
    unqualified = _spec(episode_id="c", attrs=_entries(**_qualified(HEAD)))
    make_take(unqualified, session="s", episode="episode_2")
    _convert(make_take.archive / "s", out_dir, delivery, accept=[WRIST])
    rows = _rows(out_dir)
    assert set(rows) == {(e, c) for e in "abc" for c in (HEAD, WRIST)}
    assert rows[("b", HEAD)].sample_count == 14
    assert rows[("c", WRIST)].reason == "unknown_clock" and rows[("a", WRIST)].basis == "mapped_capture"
    assert len(list(out_dir.glob("shard-*"))) == 1


def test_split_shards_each_carry_their_own_takes_rows(make_take, out_dir, delivery):
    delivery["shard"] = {"max_episodes": 1}
    make_take(_spec(episode_id="a"), session="s", episode="episode_0")
    make_take(_spec(episode_id="b"), session="s", episode="episode_1")
    _convert(make_take.archive / "s", out_dir, delivery)
    shards = sorted(p.name for p in out_dir.glob("shard-*"))
    assert len(shards) == 2
    assert {e for s in shards for (e, _) in _rows(out_dir, s)} == {"a", "b"}
    assert all(len({e for (e, _) in _rows(out_dir, s)}) == 1 for s in shards)


# --- reader --------------------------------------------------------------------------------------------------------


def test_the_reader_exposes_the_summary_of_each_episode(make_take, out_dir, delivery):
    make_take(_spec(episode_id="a"), session="s", episode="episode_0")
    make_take(_spec(episode_id="b", attrs=_entries(**_qualified(HEAD))), session="s", episode="episode_1")
    _convert(make_take.archive / "s", out_dir, delivery, accept=[WRIST])
    expected = _rows(out_dir)
    seen = {}
    with open_shard(out_dir / "shard-0000") as shard:
        for ref in shard.episodes():
            with shard.open_episode(ref) as episode:
                assert episode.camera_timing is not None
                assert {k: v for k, v in episode.camera_timing.items()} == {
                    c: expected[(ref.episode_id, c)] for c in (HEAD, WRIST)
                }
                seen[ref.episode_id] = dict(episode.camera_timing)
    assert set(seen) == {"a", "b"}


def test_the_reader_reports_none_without_the_summary(make_take, out_dir, delivery):
    take = make_take(_spec())
    _convert(take, out_dir, delivery, flag=False)
    with open_shard(out_dir / "shard-0000") as shard:
        ref = next(shard.episodes())
        with shard.open_episode(ref) as episode:
            assert episode.camera_timing is None


# --- CLI -----------------------------------------------------------------------------------------------------------


@pytest.fixture
def run(repo_root):
    def go(*args):
        return subprocess.run(
            [sys.executable, "-W", "ignore", "-m", "egocap_to_human1m.cli", *map(str, args)],
            capture_output=True,
            text=True,
            env=synth.env_for_cli(repo_root),
            check=False,
        )

    return go


@pytest.fixture
def delivery_file(tmp_path, delivery):
    path = tmp_path / "delivery.yaml"
    path.write_text(yaml.safe_dump(delivery))
    return path


def test_cli_camera_timing_flag_writes_the_summary(run, make_take, delivery_file, out_dir):
    take = make_take(_spec())
    done = run("convert", take, "--metadata", delivery_file, "--output", out_dir, "--camera-timing")
    assert done.returncode == 0, done.stderr
    assert (out_dir / "shard-0000" / CAMERA_TIMING_PATH).is_file()


def test_cli_without_the_flag_writes_no_summary(run, make_take, delivery_file, out_dir):
    take = make_take(_spec())
    done = run("convert", take, "--metadata", delivery_file, "--output", out_dir)
    assert done.returncode == 0, done.stderr
    assert not (out_dir / "shard-0000" / CAMERA_TIMING_PATH).exists()


# --- a write failure blocks only its take ------------------------------------------------------------------------


def test_a_timing_write_failure_blocks_that_take_only(make_take, out_dir, delivery, monkeypatch):
    for name in "abc":
        make_take(_spec(episode_id=name), session=f"s-{name}")
    delivery["shard"] = {"max_episodes": 3}
    real = camera_timing.write

    def write(shard, group):
        if any(item.episode_id == "b" for item in group):
            raise OSError("disk full")
        real(shard, group)

    monkeypatch.setattr(camera_timing, "write", write)
    report = converter.convert(make_take.archive, out_dir, metadata=delivery, camera_timing=True)
    assert sorted(t.episode_id for t in report.takes if t.output) == ["a", "c"]
    (b,) = [t for t in report.takes if t.episode_id == "b"]
    assert any(f.code == "convert.failed" and f.blocking and "disk full" in f.message for f in b.findings)
    assert not any(f.blocking for t in report.takes if t.episode_id != "b" for f in t.findings)
    delivered = {e for s in sorted(out_dir.glob("shard-*")) for (e, _) in _rows(out_dir, s.name)}
    assert delivered == {"a", "c"}


# --- the benchmark reads the summary -----------------------------------------------------------------------------


def _judge(out, cameras=(HEAD, WRIST), required=False):
    """Each criterion and the timing gate over the one episode of ``out``'s shard, through the SDK."""
    prof = sdk.Profile(
        profile_id="t/v1",
        camera_streams=tuple(cameras),
        streams={c: sdk.StreamProfile(required=required, expected_hz=30.0) for c in cameras},
    )
    dataset = sdk.open_dataset(out / "shard-0000", prof)
    (ref,) = dataset.episodes
    run = {
        name: asyncio.run(dataset.get_criterion(name).run(episode_id=ref.episode_id))
        for name in ("minimum_camera_rate", "timestamp_integrity", "no_mock_data")
    }
    run["timing"] = asyncio.run(dataset.get_gate("timing").run(episode_id=ref.episode_id))
    return run


def test_converted_shards_are_judged_by_the_benchmark_with_and_without_the_summary(make_take, tmp_path, delivery):
    spec = _spec(frames=12)
    take = make_take(spec)
    plain, timed = tmp_path / "plain" / "batch", tmp_path / "timed" / "batch"
    plain.parent.mkdir()
    timed.parent.mkdir()
    _convert(take, plain, delivery, flag=False)
    _convert(take, timed, delivery, flag=True)

    bare = _judge(plain)
    assert bare["minimum_camera_rate"]["status"] == "unavailable"
    assert bare["timing"]["verdict"] == "Incomplete"

    full = _judge(timed)
    rate = full["minimum_camera_rate"]
    assert rate["status"] == "completed" and rate["evidence"]["coverage"]["assessed"] == 2
    for camera in (HEAD, WRIST):
        times = _times(spec, camera)
        got = next(e for e in rate["evidence"]["cameras"] if e["stream"] == camera)
        assert got["assessed"] and got["basis"] == "mapped_capture" and got["sample_count"] == times.size
        assert got["measured_hz"] == pytest.approx((times.size - 1) / (times[-1] - times[0]))
    assert rate["level"] is not None

    for name in ("timestamp_integrity", "no_mock_data"):  # independent of whether the summary exists
        assert bare[name]["status"] == full[name]["status"] == "completed"
        assert bare[name]["metrics"] == full[name]["metrics"]


def test_a_camera_whose_clock_is_not_qualified_stays_unavailable_with_its_reason(make_take, out_dir, delivery):
    entries = {**_qualified(HEAD), WRIST: {"qualified": False, "meaning": "frame_ready"}}
    _convert(make_take(_spec(attrs=_entries(**entries))), out_dir, delivery, accept=[WRIST])
    cameras = {e["stream"]: e for e in _judge(out_dir)["minimum_camera_rate"]["evidence"]["cameras"]}
    assert cameras[HEAD]["assessed"] is True
    assert cameras[WRIST]["assessed"] is False and "frame_ready_time" in cameras[WRIST]["reason"]
    required = _judge(out_dir, required=True)
    assert required["timing"]["verdict"] == "Incomplete"
    assert any(WRIST in gap and "frame_ready_time" in gap for gap in required["timing"]["coverage"]["missing_evidence"])


def test_a_damaged_summary_only_affects_the_camera_rate(make_take, out_dir, delivery):
    _convert(make_take(_spec()), out_dir, delivery)
    healthy = _judge(out_dir)
    (out_dir / "shard-0000" / CAMERA_TIMING_PATH).write_bytes(b"not parquet")
    damaged = _judge(out_dir)
    assert damaged["minimum_camera_rate"]["status"] == "error"
    for name in ("timestamp_integrity", "no_mock_data"):
        assert damaged[name]["status"] == "completed" and damaged[name]["metrics"] == healthy[name]["metrics"]


def test_the_summary_is_not_written_when_the_extension_write_fails(make_take, out_dir, delivery, monkeypatch):
    """``timing.write`` follows ``extension.write`` inside the publish step, so an earlier failure never reaches it."""
    calls = []
    real = camera_timing.write
    monkeypatch.setattr(camera_timing, "write", lambda shard, group: (calls.append(shard), real(shard, group)))

    def fail(shard, group):
        raise OSError("extension disk full")

    monkeypatch.setattr(sys.modules["egocap_to_human1m.convert"].extension, "write", fail)
    report = converter.convert(make_take(_spec()), out_dir, metadata=delivery, camera_timing=True)
    assert not report.ok and calls == []
