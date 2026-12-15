# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The camera timing summary of a live Human-1M take: the accumulator, the request/seal/verify record in the
container's identity file, and the recorder and take-format operations that carry it."""

import dataclasses
import hashlib
import json
import math
import shutil
from pathlib import Path

import pytest
from test_human1m_recorder import (  # noqa: F401 - the fixture resets CountingEncoder.instances
    EPISODE_ID,
    FPS,
    ROWS,
    CountingEncoder,
    _reset_encoders,
    context,
    feed,
    fmt,
    full_inputs,
    glove_spec,
    make_container,
    manifest,
    pico_spec,
    real_writer,
    samples,
    scripted,
    video_specs,
)

from egocap.recording.dataset_check import Outcome
from egocap.recording.episode_layout import IDENTITY_ATTR, write_json_atomic
from recording_service import PixelFormat, VideoSample
from recording_service import human1m_camera_timing as ct
from recording_service.human1m_fields import MANUS, PICO, Human1MError, Human1MInputs
from recording_service.human1m_recorder import DELIVERY_FILE, IDENTITY_FILE, SHARD_DIR, Human1MFormat

pytest.importorskip("pyarrow")
acq = pytest.importorskip("data_quality_toolkit.human1m.acquisition")

BASIS = {"head": ("mapped_capture", None), "side": ("capture", None)}
PATH = acq.CAMERA_TIMING_PATH


def timed_inputs(basis=BASIS) -> Human1MInputs:
    return dataclasses.replace(full_inputs(), camera_time_basis=basis)


def timed_fmt(basis=BASIS) -> Human1MFormat:
    return Human1MFormat(lambda m: timed_inputs(basis))


def row(source="head", count=3, first=1.0, last=2.0, basis="capture", reason=None):
    return acq.CameraTiming(EPISODE_ID, source, count, first, last, basis, reason)


def request(identity: Path) -> None:
    """The identity record open_recorder writes for a take that asks for the summary."""
    write_json_atomic(identity, ct.requested_identity(EPISODE_ID, IDENTITY_ATTR))


def identity_of(container: Path) -> dict:
    return json.loads((container / IDENTITY_FILE).read_text())


# -- the accumulator --
def test_the_accumulator_keeps_the_first_and_last_as_they_arrived_not_the_smallest_and_largest():
    acc = ct.CameraTimingAccumulator(["a"])
    for t in (5.0, 3.0, 9.0, 4.0):
        acc.add("a", t)
    (r,) = acc.rows(EPISODE_ID, {"a": ("capture", None)})
    assert (r.sample_count, r.first_capture_s, r.last_capture_s) == (4, 5.0, 4.0)


def test_repeated_and_reversed_endpoints_are_kept_as_measured():
    acc = ct.CameraTimingAccumulator(["same", "back"])
    for t in (7.0, 7.0):
        acc.add("same", t)
    for t in (8.0, 2.0):
        acc.add("back", t)
    same, back = acc.rows(EPISODE_ID, dict.fromkeys(("same", "back"), ("capture", None)))
    assert (same.first_capture_s, same.last_capture_s) == (7.0, 7.0)
    assert (back.first_capture_s, back.last_capture_s) == (8.0, 2.0)


def test_a_camera_with_no_sample_has_a_count_of_zero_and_no_endpoints():
    (r,) = ct.CameraTimingAccumulator(["a"]).rows(EPISODE_ID, {"a": ("capture", None)})
    assert (r.sample_count, r.first_capture_s, r.last_capture_s, r.basis) == (0, None, None, "capture")
    r.validate()


def test_a_one_sample_camera_has_identical_endpoints():
    acc = ct.CameraTimingAccumulator(["a"])
    acc.add("a", 1.5)
    (r,) = acc.rows(EPISODE_ID, {"a": ("capture", None)})
    assert (r.first_capture_s, r.last_capture_s) == (1.5, 1.5)
    r.validate()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("position", ["first", "last"])
def test_a_non_finite_endpoint_makes_the_camera_unavailable_for_an_invalid_endpoint(bad, position):
    acc = ct.CameraTimingAccumulator(["a"])
    times = [bad, 1.0] if position == "first" else [1.0, bad]
    for t in times:
        acc.add("a", t)
    (r,) = acc.rows(EPISODE_ID, {"a": ("mapped_capture", None)})
    assert (r.basis, r.reason) == ("unavailable", "invalid_endpoint")
    assert (r.first_capture_s, r.last_capture_s) == (None, None) and r.sample_count == 2
    r.validate()


def test_a_non_finite_middle_sample_does_not_disturb_finite_endpoints():
    acc = ct.CameraTimingAccumulator(["a"])
    for t in (1.0, math.nan, 3.0):
        acc.add("a", t)
    (r,) = acc.rows(EPISODE_ID, {"a": ("capture", None)})
    assert (r.basis, r.first_capture_s, r.last_capture_s) == ("capture", 1.0, 3.0)


def test_an_unavailable_basis_keeps_its_own_reason_and_drops_the_endpoints():
    acc = ct.CameraTimingAccumulator(["a"])
    acc.add("a", math.nan)
    acc.add("a", 2.0)
    (r,) = acc.rows(EPISODE_ID, {"a": ("unavailable", "frame_ready_time")})
    assert (r.basis, r.reason, r.first_capture_s, r.last_capture_s) == (
        "unavailable",
        "frame_ready_time",
        None,
        None,
    )


def test_a_camera_the_provider_does_not_list_is_unavailable_for_an_unknown_clock():
    acc = ct.CameraTimingAccumulator(["a"])
    acc.add("a", 1.0)
    (r,) = acc.rows(EPISODE_ID, {})
    assert (r.basis, r.reason) == ct.UNVERIFIED and r.first_capture_s is None


def test_non_numeric_and_boolean_endpoints_are_invalid():
    for bad in ("1.0", None, True):
        acc = ct.CameraTimingAccumulator(["a"])
        acc.add("a", bad)
        (r,) = acc.rows(EPISODE_ID, {"a": ("capture", None)})
        assert (r.basis, r.reason) == ("unavailable", "invalid_endpoint")


def test_the_counts_follow_the_samples_added():
    acc = ct.CameraTimingAccumulator(["a", "b"])
    acc.add("a", 1.0)
    acc.add("a", 2.0)
    assert acc.counts() == {"a": 2, "b": 0}


def test_an_unknown_source_is_a_key_error_not_a_silent_new_camera():
    with pytest.raises(KeyError):
        ct.CameraTimingAccumulator(["a"]).add("zzz", 1.0)


def test_integer_endpoints_seal_and_verify_and_digest_the_same_as_floats(tmp_path):
    int_shard, float_shard = tmp_path / "i", tmp_path / "f"
    digests = []
    for shard, (first, last) in ((int_shard, (100, 105)), (float_shard, (100.0, 105.0))):
        shard.mkdir()
        acc = ct.CameraTimingAccumulator(["a"])
        acc.add("a", first)
        acc.add("a", last)
        rows = acc.rows(EPISODE_ID, {"a": ("capture", None)})
        identity = tmp_path / f"{shard.name}.json"
        write_json_atomic(identity, {IDENTITY_ATTR: EPISODE_ID})
        request(identity)
        ct.seal(identity, shard, rows)
        ct.verify(identity, shard, EPISODE_ID)
        digests.append(identity_of_file(identity)["camera_timing"]["sha256"])
    assert digests[0] == digests[1]


def identity_of_file(path: Path) -> dict:
    return json.loads(path.read_text())


# -- request, seal and verify on the identity record --
@pytest.fixture
def pair(tmp_path):
    shard = tmp_path / "shard"
    shard.mkdir()
    identity = tmp_path / "identity.json"
    write_json_atomic(identity, {IDENTITY_ATTR: EPISODE_ID})
    return identity, shard


def test_the_requested_identity_holds_the_ownership_key_and_the_block_together():
    assert ct.requested_identity(EPISODE_ID, IDENTITY_ATTR) == {
        IDENTITY_ATTR: EPISODE_ID,
        "camera_timing": {"requested": True},
    }


def test_the_standalone_request_function_is_gone():
    assert not hasattr(ct, "request")


def test_seal_records_the_digest_of_the_file_it_wrote(pair):
    identity, shard = pair
    request(identity)
    ct.seal(identity, shard, [row("a"), row("b", count=2, first=3.0, last=4.0)])
    digest = hashlib.sha256((shard / PATH).read_bytes()).hexdigest()
    assert identity_of_file(identity)["camera_timing"] == {"requested": True, "sha256": digest}
    ct.verify(identity, shard, EPISODE_ID)


def test_seal_with_no_rows_writes_no_file_and_records_a_null_digest(pair):
    identity, shard = pair
    request(identity)
    ct.seal(identity, shard, [])
    assert not (shard / PATH).exists()
    assert identity_of_file(identity)["camera_timing"] == {"requested": True, "sha256": None}
    ct.verify(identity, shard, EPISODE_ID)


def test_seal_refuses_rows_the_format_rejects_and_records_no_digest(pair):
    identity, shard = pair
    request(identity)
    with pytest.raises(Human1MError, match="could not be written"):
        ct.seal(identity, shard, [row(count=2, first=None, last=None)])
    assert identity_of_file(identity)["camera_timing"] == {"requested": True}


def test_a_crash_between_the_summary_write_and_the_digest_record_leaves_the_request_incomplete(pair, monkeypatch):
    identity, shard = pair
    request(identity)
    real = ct.write_json_atomic

    def crash(path, data):
        raise OSError("crash before the digest is recorded")

    monkeypatch.setattr(ct, "write_json_atomic", crash)
    with pytest.raises(OSError):
        ct.seal(identity, shard, [row()])
    monkeypatch.setattr(ct, "write_json_atomic", real)
    assert (shard / PATH).exists()
    with pytest.raises(Human1MError, match="requested for the take and not completed"):
        ct.verify(identity, shard, EPISODE_ID)


def test_seal_refuses_a_file_that_reads_back_differently_from_the_rows(pair, monkeypatch):
    identity, shard = pair
    request(identity)
    # the module imports the reader lazily, so the format module's reader is the one to replace
    monkeypatch.setattr(acq, "read_camera_timing", lambda path: [row(count=9)])
    with pytest.raises(Human1MError, match="read back differs"):
        ct.seal(identity, shard, [row()])
    assert identity_of_file(identity)["camera_timing"] == {"requested": True}


def test_verify_passes_without_a_block_and_without_a_file(pair):
    identity, shard = pair
    ct.verify(identity, shard, EPISODE_ID)


def test_verify_refuses_a_summary_the_take_never_asked_for(pair):
    identity, shard = pair
    acq.write_camera_timing(shard, [row()])
    with pytest.raises(Human1MError, match="holds no record of asking"):
        ct.verify(identity, shard, EPISODE_ID)


def test_verify_refuses_a_summary_when_the_record_says_there_were_no_rows(pair):
    identity, shard = pair
    request(identity)
    ct.seal(identity, shard, [])
    acq.write_camera_timing(shard, [row()])
    with pytest.raises(Human1MError, match="did not record"):
        ct.verify(identity, shard, EPISODE_ID)


def test_verify_is_a_no_op_once_the_identity_record_is_gone(pair):
    identity, shard = pair
    request(identity)
    identity.unlink()
    ct.verify(identity, shard, EPISODE_ID)


def test_verify_refuses_a_missing_summary(pair):
    identity, shard = pair
    request(identity)
    ct.seal(identity, shard, [row()])
    (shard / PATH).unlink()
    with pytest.raises(Human1MError, match="unusable"):
        ct.verify(identity, shard, EPISODE_ID)


def test_verify_refuses_an_unreadable_summary(pair):
    identity, shard = pair
    request(identity)
    ct.seal(identity, shard, [row()])
    (shard / PATH).write_bytes(b"not parquet")
    with pytest.raises(Human1MError, match="unusable"):
        ct.verify(identity, shard, EPISODE_ID)


def test_verify_refuses_changed_endpoints_with_unchanged_counts(pair):
    identity, shard = pair
    request(identity)
    ct.seal(identity, shard, [row(count=3, first=1.0, last=2.0)])
    acq.write_camera_timing(shard, [row(count=3, first=1.0, last=2.5)])
    with pytest.raises(Human1MError, match="differs from what the take recorded"):
        ct.verify(identity, shard, EPISODE_ID)


def test_verify_refuses_a_summary_of_another_episode(pair):
    identity, shard = pair
    request(identity)
    other = acq.CameraTiming("other", "head", 3, 1.0, 2.0, "capture")
    ct.seal(identity, shard, [other])
    with pytest.raises(Human1MError, match="other than the take"):
        ct.verify(identity, shard, EPISODE_ID)


@pytest.mark.parametrize(
    "block",
    [
        "yes",
        [],
        {},
        {"requested": False, "sha256": None},
        {"requested": "true", "sha256": None},
        {"sha256": None},
        {"requested": True, "sha256": 5},
        {"requested": True, "sha256": "0" * 64},
    ],
)
def test_verify_refuses_a_damaged_block(pair, block):
    identity, shard = pair
    request(identity)
    ct.seal(identity, shard, [row()])
    write_json_atomic(identity, {IDENTITY_ATTR: EPISODE_ID, "camera_timing": block})
    with pytest.raises(Human1MError):
        ct.verify(identity, shard, EPISODE_ID)


def test_an_explicitly_null_block_is_malformed(pair):
    identity, shard = pair
    write_json_atomic(identity, {IDENTITY_ATTR: EPISODE_ID, "camera_timing": None})
    with pytest.raises(Human1MError, match="malformed"):
        ct.verify(identity, shard, EPISODE_ID)


def test_a_missing_block_with_no_summary_file_is_fine(pair):
    identity, shard = pair
    ct.verify(identity, shard, EPISODE_ID)
    (shard / "extensions").mkdir()
    ct.verify(identity, shard, EPISODE_ID)


# -- published: the summary is still in the shard after the rename --
def test_published_is_a_no_op_when_the_identity_record_is_gone(pair):
    identity, shard = pair
    request(identity)
    ct.seal(identity, shard, [row()])
    identity.unlink()
    (shard / PATH).unlink()
    ct.published(identity, shard)


def test_published_is_a_no_op_when_the_option_is_off(pair):
    identity, shard = pair
    ct.published(identity, shard)


def test_published_is_a_no_op_for_a_request_that_was_not_sealed(pair):
    identity, shard = pair
    request(identity)
    ct.published(identity, shard)


def test_published_accepts_a_shard_holding_the_summary(pair):
    identity, shard = pair
    request(identity)
    ct.seal(identity, shard, [row()])
    ct.published(identity, shard)


def test_published_refuses_a_shard_that_lost_the_summary(pair):
    identity, shard = pair
    request(identity)
    ct.seal(identity, shard, [row()])
    (shard / PATH).unlink()
    with pytest.raises(Human1MError, match="lost its camera timing"):
        ct.published(identity, shard)


def test_verify_refuses_an_unreadable_identity_record(pair):
    identity, shard = pair
    identity.write_text("{not json")
    with pytest.raises(Human1MError, match="identity record"):
        ct.verify(identity, shard, EPISODE_ID)


# -- the recorder (scripted shard) --
def scripted_timed(tmp_path, basis=BASIS, **kw):
    recorder, holder = scripted(tmp_path, inputs=timed_inputs(basis), **kw)
    # open_recorder writes the request; the scripted fixture does not go through it
    request(recorder.container / IDENTITY_FILE)
    return recorder, holder


def test_open_recorder_records_the_request_before_any_data(tmp_path):
    recorder = timed_fmt().open_recorder(context(tmp_path))
    assert identity_of(recorder.container) == {IDENTITY_ATTR: EPISODE_ID, "camera_timing": {"requested": True}}
    assert not (recorder.container / SHARD_DIR).exists()


def test_open_recorder_writes_the_identity_once_and_never_without_the_block_when_the_option_is_on(
    tmp_path, monkeypatch
):
    import recording_service.human1m_recorder as rec

    writes = []
    real = rec.write_json_atomic

    def spy(path, data):
        if Path(path).name == IDENTITY_FILE:
            writes.append(json.loads(json.dumps(data)))
        real(path, data)

    monkeypatch.setattr(rec, "write_json_atomic", spy)
    timed_fmt().open_recorder(context(tmp_path))
    assert writes == [{IDENTITY_ATTR: EPISODE_ID, "camera_timing": {"requested": True}}]


def test_open_recorder_never_leaves_an_identity_record_without_the_block_when_the_write_is_interrupted(
    tmp_path, monkeypatch
):
    import recording_service.human1m_recorder as rec

    seen = []
    real = rec.write_json_atomic

    def spy(path, data):
        real(path, data)
        if Path(path).name == IDENTITY_FILE:
            seen.append(json.loads(Path(path).read_text()))

    monkeypatch.setattr(rec, "write_json_atomic", spy)
    timed_fmt().open_recorder(context(tmp_path))
    assert seen and all("camera_timing" in record for record in seen)


def test_open_recorder_with_the_option_off_writes_no_block(tmp_path):
    recorder = fmt().open_recorder(context(tmp_path))
    assert identity_of(recorder.container) == {IDENTITY_ATTR: EPISODE_ID}


def test_a_scripted_take_counts_every_camera_sample_and_seals_the_summary(tmp_path):
    recorder, _ = scripted_timed(tmp_path)
    recorder.start()
    feed(recorder)
    recorder.seal()
    summary = acq.read_camera_timing(recorder.container / SHARD_DIR / PATH)
    by = {r.source_name: r for r in summary}
    assert set(by) == {"head", "side"}
    t0, t1 = 10.0, 10.0 + (ROWS - 1) / FPS
    for name, basis in (("head", "mapped_capture"), ("side", "capture")):
        r = by[name]
        assert (r.episode_id, r.sample_count, r.basis, r.reason) == (EPISODE_ID, ROWS, basis, None)
        assert r.first_capture_s == pytest.approx(t0) and r.last_capture_s == pytest.approx(t1)
    digest = hashlib.sha256((recorder.container / SHARD_DIR / PATH).read_bytes()).hexdigest()
    assert identity_of(recorder.container)["camera_timing"] == {"requested": True, "sha256": digest}


def test_seal_logs_one_summary_line_and_does_not_verify_again(tmp_path, caplog, monkeypatch):
    recorder, _ = scripted_timed(tmp_path, basis={"head": ("mapped_capture", None)})
    calls = []
    monkeypatch.setattr(ct, "verify", lambda *a, **k: calls.append(a))
    recorder.start()
    feed(recorder)
    with caplog.at_level("INFO"):
        recorder.seal()
    lines = [r.getMessage() for r in caplog.records if "camera timing summary" in r.getMessage()]
    assert lines == ["camera timing summary: 1 qualified, 1 unavailable, 0 omitted"]
    rows = acq.read_camera_timing(recorder.container / SHARD_DIR / PATH)
    assert len(rows) == 2 and sum(r.basis != "unavailable" for r in rows) == 1
    assert calls == []


def test_the_rate_of_the_sealed_summary_is_n_minus_one_over_the_span(tmp_path):
    recorder, _ = scripted_timed(tmp_path)
    recorder.start()
    feed(recorder, rows=ROWS)
    recorder.seal()
    for r in acq.read_camera_timing(recorder.container / SHARD_DIR / PATH):
        rate = (r.sample_count - 1) / (r.last_capture_s - r.first_capture_s)
        assert rate == pytest.approx(FPS)


def test_a_camera_the_provider_does_not_know_is_sealed_as_unavailable(tmp_path):
    recorder, _ = scripted_timed(tmp_path, basis={"head": ("mapped_capture", None)})
    recorder.start()
    feed(recorder)
    recorder.seal()
    by = {r.source_name: r for r in acq.read_camera_timing(recorder.container / SHARD_DIR / PATH)}
    assert (by["side"].basis, by["side"].reason, by["side"].sample_count) == ("unavailable", "unknown_clock", ROWS)
    assert by["side"].first_capture_s is None and by["head"].basis == "mapped_capture"


def test_extra_frames_the_aligner_consumes_but_no_row_uses_are_counted(tmp_path):
    recorder, _ = scripted_timed(tmp_path)
    recorder.start()
    stream = samples()
    last_t = 10.0 + (ROWS - 1) / FPS
    image = next(s.image for s in stream if isinstance(s, VideoSample))
    extra = [VideoSample("side", image, PixelFormat.BGR8, last_t + k / FPS, last_t + k / FPS) for k in (1, 2)]
    for s in sorted([*stream, *extra], key=lambda s: s.capture_time):
        recorder.append(s)
    recorder.seal()
    by = {r.source_name: r for r in acq.read_camera_timing(recorder.container / SHARD_DIR / PATH)}
    assert by["head"].sample_count == ROWS
    assert by["side"].sample_count == ROWS + 2
    assert by["side"].last_capture_s == pytest.approx(last_t + 2 / FPS)


def test_the_option_off_writes_no_block_no_file_and_nothing_in_the_shard_of_a_scripted_take(tmp_path):
    recorder, _ = scripted(tmp_path)
    recorder.start()
    feed(recorder)
    recorder.seal()
    assert not (recorder.container / SHARD_DIR / PATH).exists()
    assert recorder._timing is None


def test_a_count_that_disagrees_with_the_ledger_names_the_source(tmp_path):
    recorder, _ = scripted_timed(tmp_path)
    recorder.start()
    feed(recorder)
    recorder._timing.add("side", 99.0)
    with pytest.raises(Human1MError, match="'side'.*ledger"):
        recorder.seal()
    assert not (recorder.container / SHARD_DIR / PATH).exists()


def test_a_camera_missing_from_the_ledger_names_the_source(tmp_path):
    recorder, _ = scripted_timed(tmp_path)
    recorder.start()
    feed(recorder)
    real = recorder._aligner.ledger
    recorder._aligner.ledger = lambda: {k: v for k, v in real().items() if k != "head"}
    with pytest.raises(Human1MError, match="'head'.*ledger"):
        recorder.seal()


def test_a_failed_summary_write_leaves_the_request_incomplete_and_the_take_unpublished(tmp_path, monkeypatch):
    recorder, _ = scripted_timed(tmp_path)
    recorder.start()
    feed(recorder)

    def refuse(shard, rows):
        raise acq.AcquisitionFormatError("refused")

    monkeypatch.setattr(acq, "write_camera_timing", refuse)
    with pytest.raises(Human1MError, match="could not be written"):
        recorder.seal()
    assert identity_of(recorder.container)["camera_timing"] == {"requested": True}
    assert not (recorder.container / DELIVERY_FILE).exists()


# -- the take format over the real writer --
@pytest.fixture
def real_timed(tmp_path, request):
    format_ = timed_fmt()
    recorder = format_.open_recorder(context(tmp_path))
    recorder.start()
    request.addfinalizer(recorder.abandon)
    return format_, recorder


def integrity(format_, container, consumed):
    return format_.check_integrity(container, (pico_spec(), glove_spec()), video_specs(), (PICO, MANUS), consumed)


@real_writer
def test_a_sealed_shard_opens_with_the_reader_and_passes_integrity_and_finalize(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    consumed = recorder.seal()
    container = recorder.container
    summary = acq.read_camera_timing(container / SHARD_DIR / PATH)
    assert {r.source_name for r in summary} == {"head", "side"}
    for r in summary:
        assert (r.sample_count - 1) / (r.last_capture_s - r.first_capture_s) == pytest.approx(FPS)
    assert integrity(format_, container, consumed).outcome is Outcome.PASSED
    final = format_.finalize(tmp_path, manifest())
    assert (final / PATH).exists() and not container.exists()
    assert acq.read_camera_timing(final / PATH) == summary


@real_writer
def test_the_standard_shard_is_identical_with_the_option_off_and_the_summary_only_adds_its_file(tmp_path):
    shards = {}
    for label, format_ in (("off", fmt()), ("on", timed_fmt())):
        session = tmp_path / label
        session.mkdir()
        recorder = format_.open_recorder(context(session))
        recorder.start()
        try:
            feed(recorder)
            recorder.seal()
        finally:
            recorder.abandon()
        shard = recorder.container / SHARD_DIR
        shards[label] = shard

    def names(shard):
        return {p.relative_to(shard).as_posix() for p in shard.rglob("*") if p.is_file()}

    extra = names(shards["on"]) - names(shards["off"])
    assert extra == {PATH} and names(shards["off"]) <= names(shards["on"])
    assert not (shards["off"] / "extensions").exists() or PATH not in names(shards["off"])
    # Parquet/metadata files other than videos and the summary hold the same rows either way.
    import pyarrow.parquet as pq

    for p in sorted(shards["off"].rglob("*.parquet")):
        other = shards["on"] / p.relative_to(shards["off"])
        assert pq.read_table(p).equals(pq.read_table(other)), p.name


@real_writer
def test_a_requested_but_unsealed_take_fails_integrity_and_finalize(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    consumed = recorder.seal()
    container = recorder.container
    write_json_atomic(container / IDENTITY_FILE, {IDENTITY_ATTR: EPISODE_ID, "camera_timing": {"requested": True}})
    report = integrity(format_, container, consumed)
    assert report.outcome is Outcome.FAILED and any("not completed" in i for i in report.issues)
    with pytest.raises(Human1MError, match="not completed"):
        format_.finalize(tmp_path, manifest())
    assert (container / SHARD_DIR).exists() and not (tmp_path / "episode_0").exists()


@real_writer
def test_a_requested_take_whose_summary_is_missing_fails_integrity_and_finalize(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    consumed = recorder.seal()
    (recorder.container / SHARD_DIR / PATH).unlink()
    report = integrity(format_, recorder.container, consumed)
    assert report.outcome is Outcome.FAILED
    with pytest.raises(Human1MError):
        format_.finalize(tmp_path, manifest())


@real_writer
def test_a_summary_with_changed_endpoints_and_unchanged_counts_is_refused_by_finalize(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    consumed = recorder.seal()
    path = recorder.container / SHARD_DIR / PATH
    rows = acq.read_camera_timing(path)
    acq.write_camera_timing(
        recorder.container / SHARD_DIR,
        [dataclasses.replace(r, last_capture_s=r.last_capture_s + 1.0) for r in rows],
    )
    assert integrity(format_, recorder.container, consumed).outcome is Outcome.FAILED
    with pytest.raises(Human1MError, match="differs"):
        format_.finalize(tmp_path, manifest())


@real_writer
def test_a_summary_of_another_episode_is_refused_by_finalize(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    recorder.seal()
    shard = recorder.container / SHARD_DIR
    rows = acq.read_camera_timing(shard / PATH)
    acq.write_camera_timing(shard, [dataclasses.replace(r, episode_id="other") for r in rows])
    with pytest.raises(Human1MError):
        format_.finalize(tmp_path, manifest())


@real_writer
def test_a_damaged_block_fails_finalize_but_not_the_ownership_check_or_a_discard(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    recorder.seal()
    container = recorder.container
    identity = container / IDENTITY_FILE
    write_json_atomic(identity, {IDENTITY_ATTR: EPISODE_ID, "camera_timing": "garbage"})
    assert Human1MFormat._marker(container) == EPISODE_ID
    format_._owned_container(container, manifest())
    assert format_.locate(tmp_path, manifest()) == "pending"
    assert format_.discardable_pending(tmp_path, manifest()) == container
    with pytest.raises(Human1MError):
        format_.finalize(tmp_path, manifest())
    format_.remove(tmp_path, manifest())
    assert not container.exists()


@real_writer
def test_retry_after_cleanup_removed_the_identity_and_left_an_empty_pending_dir_succeeds(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    recorder.seal()
    container = recorder.container
    (container / SHARD_DIR).rename(tmp_path / "episode_0")
    for child in container.iterdir():
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    assert list(container.iterdir()) == []
    assert format_.finalize(tmp_path, manifest()) == tmp_path / "episode_0"
    assert not container.exists()
    assert format_.finalize(tmp_path, manifest()) == tmp_path / "episode_0"


@real_writer
def test_retry_after_cleanup_removed_the_whole_container_succeeds(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    recorder.seal()
    format_.finalize(tmp_path, manifest())
    assert not recorder.container.exists()
    assert format_.finalize(tmp_path, manifest()) == tmp_path / "episode_0"


@real_writer
def test_a_renamed_retry_with_the_identity_present_verifies_the_final_file_first(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    recorder.seal()
    container = recorder.container
    final = tmp_path / "episode_0"
    (container / SHARD_DIR).rename(final)
    rows = acq.read_camera_timing(final / PATH)
    acq.write_camera_timing(final, [dataclasses.replace(r, last_capture_s=r.last_capture_s + 1.0) for r in rows])
    with pytest.raises(Human1MError, match="differs"):
        format_.finalize(tmp_path, manifest())
    # the container is kept so the evidence of the refusal stays
    assert (container / IDENTITY_FILE).exists() and (container / DELIVERY_FILE).exists()


@real_writer
def test_a_renamed_retry_with_an_intact_summary_clears_the_container(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    recorder.seal()
    container = recorder.container
    (container / SHARD_DIR).rename(tmp_path / "episode_0")
    assert format_.finalize(tmp_path, manifest()) == tmp_path / "episode_0"
    assert not container.exists()


@real_writer
def test_a_renamed_retry_refuses_a_missing_final_summary(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    recorder.seal()
    container = recorder.container
    final = tmp_path / "episode_0"
    (container / SHARD_DIR).rename(final)
    (final / PATH).unlink()
    with pytest.raises(Human1MError):
        format_.finalize(tmp_path, manifest())
    assert container.exists()


@real_writer
def test_the_option_off_take_has_no_block_no_file_and_integrity_passes(tmp_path):
    format_ = fmt()
    recorder = format_.open_recorder(context(tmp_path))
    recorder.start()
    try:
        feed(recorder)
        consumed = recorder.seal()
        assert "camera_timing" not in identity_of(recorder.container)
        assert not (recorder.container / SHARD_DIR / PATH).exists()
        assert integrity(format_, recorder.container, consumed).outcome is Outcome.PASSED
        final = format_.finalize(tmp_path, manifest())
        assert not (final / PATH).exists()
    finally:
        recorder.abandon()


@real_writer
def test_a_take_whose_cameras_have_no_known_clock_seals_unavailable_rows_and_finalizes(tmp_path):
    format_ = timed_fmt({})
    recorder = format_.open_recorder(context(tmp_path))
    recorder.start()
    try:
        feed(recorder)
        recorder.seal()
        assert (recorder.container / SHARD_DIR / PATH).exists()
        rows = acq.read_camera_timing(recorder.container / SHARD_DIR / PATH)
        assert {(r.basis, r.reason) for r in rows} == {ct.UNVERIFIED}
        format_.finalize(tmp_path, manifest())
    finally:
        recorder.abandon()


@real_writer
def test_finalize_raises_when_the_published_shard_lost_the_summary_and_keeps_the_container(
    tmp_path, real_timed, monkeypatch
):
    format_, recorder = real_timed
    feed(recorder)
    recorder.seal()
    container = recorder.container
    final = tmp_path / "episode_0"
    real_rename = Path.rename

    def rename_then_lose(self, target):
        result = real_rename(self, target)
        if Path(target) == final:
            (final / PATH).unlink()
        return result

    monkeypatch.setattr(Path, "rename", rename_then_lose)
    with pytest.raises(Human1MError, match="lost its camera timing"):
        format_.finalize(tmp_path, manifest())
    monkeypatch.setattr(Path, "rename", real_rename)
    assert (container / IDENTITY_FILE).exists() and final.exists()
    # the retry verifies the final shard and fails too
    with pytest.raises(Human1MError):
        format_.finalize(tmp_path, manifest())
    assert (container / IDENTITY_FILE).exists()


@real_writer
def test_a_null_block_fails_finalize_but_not_the_ownership_check_or_a_discard(tmp_path, real_timed):
    format_, recorder = real_timed
    feed(recorder)
    recorder.seal()
    container = recorder.container
    write_json_atomic(container / IDENTITY_FILE, {IDENTITY_ATTR: EPISODE_ID, "camera_timing": None})
    assert Human1MFormat._marker(container) == EPISODE_ID
    format_._owned_container(container, manifest())
    assert format_.discardable_pending(tmp_path, manifest()) == container
    with pytest.raises(Human1MError, match="malformed"):
        format_.finalize(tmp_path, manifest())
    format_.remove(tmp_path, manifest())
    assert not container.exists()
