# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Special cases (missing timing, playback PTS, sentinels, discard, retry) and the thread and close guarantees."""

from __future__ import annotations

import shutil
import threading
import time

import pytest
from data_quality_toolkit.human1m.types import ClockSegment, Interpolated, Measured, VideoTiming
from data_quality_toolkit.human1m.writer import UsageError, media, tables
from data_quality_toolkit.human1m.writer.validator import closing
from support import MAIN, VIEW_IDS, WRIST_L, calibration, hand, metadata, read_shard, timestamps
from vsupport import (
    CLEAN,
    LEVELS,
    MONITOR,
    THREAD,
    TRACKING,
    approx,
    begin,
    capture,
    clean_episode,
    covers,
    finish,
    mp4_bytes,
    only,
    open_world,
    pose,
    put_videos,
    validator_threads,
    wait_for,
    write_rows,
    writer_threads,
)

FAST = {"monitor_interval_s": 0.02}
CAPTURE_CODES = {
    "timing.mapping_age",
    "timing.mapping_uncertainty",
    "timing.segment_boundary",
    "timing.alignment",
    "video.rate_span",
    "video.capture_rate",
    "video.capture_coverage",
    "video.capture_gap",
    "video.rate_deviation",
}


# -- missing and playback timing --------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
def test_missing_timing_leaves_the_assessments_unknown(tmp_path, level):
    """No source_timing and no video timing: no finding, recording and publication unharmed."""
    world = open_world(tmp_path, level)
    assert finish(world, clean_episode(world)) is not None
    assert world.settle() == []


@pytest.mark.parametrize("level", LEVELS)
def test_a_mapping_without_synced_at_or_uncertainty_leaves_those_rules_unknown(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = clean_episode(world, timing={MAIN: capture()})  # a bare segment: no synced_at, no uncertainty
    assert finish(world, episode) is not None
    assert only(world, "timing.mapping_age") == [] and only(world, "timing.mapping_uncertainty") == []
    # without a stated uncertainty the reference-offset check cannot judge, and says so at capture and above
    skipped = [(f.code, f.expected) for f in world.settle()]
    assert skipped == ([] if level == "integrity" else [("validation.skipped", "timing.reference_offset")])


@pytest.mark.parametrize("level", LEVELS)
def test_playback_timing_makes_no_capture_cadence_finding(tmp_path, level):
    """The same slow, gappy, uncertain video under ``basis="playback"`` triggers none of the capture rules."""
    n = 60
    segment = ClockSegment(0, n, 0.0, 0.0, synced_at=99.0, uncertainty=0.5)
    world = open_world(tmp_path, level)
    episode = clean_episode(
        world,
        n,
        timing={MAIN: VideoTiming("playback", [segment]), WRIST_L: VideoTiming("playback", [])},
        per_view={MAIN: {"gaps": ((30, 30),)}, WRIST_L: {"rate": 20}},
    )
    finish(world, episode)
    assert not CAPTURE_CODES & {f.code for f in world.settle()}
    assert only(world, "tracking.stale") == []


@pytest.mark.parametrize("level", LEVELS)
def test_the_same_video_under_capture_basis_is_reported(tmp_path, level):
    """Control for the playback test: the identical media is flagged once it claims capture spacing."""
    n = 60
    segment = ClockSegment(0, n, 0.0, 0.0, synced_at=99.0, uncertainty=0.5)
    world = open_world(tmp_path, level)
    episode = clean_episode(
        world, n, timing={MAIN: VideoTiming("capture", [segment])}, per_view={MAIN: {"gaps": ((30, 30),)}}
    )
    finish(world, episode)
    found = CAPTURE_CODES & {f.code for f in world.settle()}
    assert (found >= {"video.capture_gap", "timing.mapping_age", "timing.mapping_uncertainty"}) == (
        level != "integrity"
    )
    assert (found == set()) == (level == "integrity")


@pytest.mark.parametrize("level", LEVELS)
@covers("timing.invalid@video/input_rejected", "timing.invalid@observation/input_rejected")
def test_malformed_timing_is_refused_at_every_level(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    stamps = timestamps(CLEAN)
    bad_sources = [
        {
            "left_hand": Interpolated(before=stamps[0] + 0.01, after=stamps[0] + 0.02)
        },  # bracket ends after ... starts after
        {"left_hand": Measured(at=float("nan"))},
        {"left_hand": 0.5},
    ]
    for source in bad_sources:
        result = episode.begin_frame(0, stamps[0], source_timing=source)
        assert result is None
    write_rows(episode)
    put_videos(episode, skip=(MAIN,))
    path = episode.reserve_video_path(MAIN)
    path.write_bytes(mp4_bytes(MAIN, CLEAN))
    for timing in (
        VideoTiming("bogus", []),
        VideoTiming("capture", [ClockSegment(0, CLEAN + 5, 0.0, 0.0)]),
        VideoTiming("capture", [ClockSegment(0, CLEAN, 0.0, 0.0, rate=-1.0)]),
        "capture",
    ):
        result = episode.submit_video_file(MAIN, CLEAN, timing=timing)
        assert result is False
    result = episode.submit_video_file(MAIN, CLEAN, timing=capture())
    assert result is True  # nothing was consumed
    assert finish(world, episode) is not None
    codes = [(f.code, f.phase, f.effect) for f in world.settle()]
    assert codes.count(("timing.invalid", "observation", "input_rejected")) == 3
    assert codes.count(("timing.invalid", "video", "input_rejected")) == 4


@pytest.mark.parametrize("level", LEVELS)
def test_timing_on_a_failed_video_is_a_usage_error(tmp_path, level):
    world = open_world(tmp_path, level)
    episode = begin(world)
    episode.reserve_video_path(MAIN)
    with pytest.raises(UsageError):  # misuse of the arguments: raised, no finding, nothing consumed
        episode.submit_video_file(MAIN, failure_reason="encoder died", timing=capture())
    assert world.settle() == []
    result = episode.submit_video_file(MAIN, failure_reason="encoder died")
    assert result is True
    assert world.blocked() == ["video.capture_failed"]


# -- sentinel ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
def test_a_missing_data_sentinel_is_not_a_finding_at_any_level(tmp_path, level):
    """Confidence 0 with all-zero geometry is the valid way to say 'hand not tracked'. A hand that is a sentinel
    for the whole take but shorter than the liveness interval raises no flat, liveness or numeric finding."""
    world = open_world(tmp_path, level)
    episode = clean_episode(world, fields=lambda i: pose(i, right="sentinel"))
    assert finish(world, episode) is not None
    for code in (
        "tracking.flat_pose",
        "tracking.hand_liveness",
        "episode.numeric_integrity",
        "observation.invalid",
    ):
        assert only(world, code) == [], code
    assert world.settle() == []
    shard = read_shard(world.destination)
    column = shard.data.column("right_hand_confidence").to_pylist()
    assert set(column) == {0.0}  # the sentinel really was stored


@pytest.mark.parametrize("level", LEVELS)
def test_a_sentinel_interrupting_a_live_hand_is_quiet(tmp_path, level):
    """A hand that drops out for a few frames inside an interval that also holds varying samples is live."""

    def fields(i):
        out = pose(i)
        if 5 <= i < 12:
            out.update(hand(i, "right", tracked=False))
        return out

    world = open_world(tmp_path, level, policy={"hand_liveness_s": 0.3, "flat_s": 0.3})
    assert finish(world, clean_episode(world, fields=fields)) is not None
    assert world.settle() == []


# -- interpolated tracker gap -----------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
def test_a_tracker_that_interpolates_across_a_long_gap_is_reported_once(tmp_path, level):
    def source(i, ts):
        # a 250 ms hole in the tracker's samples, bridged by interpolation for ten frames in a row
        if 8 <= i < 18:
            return {"right_hand": Interpolated(before=ts - 0.1, after=ts + 0.15)}
        return {"right_hand": Measured(at=ts - 0.005)}

    world = open_world(tmp_path, level)
    assert finish(world, clean_episode(world, source=source)) is not None
    found = only(world, "tracking.interpolation_gap")
    assert len(found) == (0 if level == "integrity" else 1)  # once per source, not per frame
    if found:
        assert found[0].frame_index == 8 and found[0].observed == approx(0.25, abs=1e-6)
    assert only(world, "tracking.stale") == []


# -- discard and retry ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
def test_a_discarded_frame_leaves_no_state_and_its_index_is_reusable(tmp_path, level):
    stamps = timestamps(CLEAN)
    world = open_world(tmp_path, level)
    episode = begin(world)
    frame = episode.begin_frame(0, stamps[0], source_timing={"right_hand": Measured(at=stamps[0] - 0.5)})
    for name, value in pose(0).items():
        frame.write(name, value)
    frame.discard()  # a stale-looking frame that never counted
    write_rows(episode)  # index 0 is accepted again
    put_videos(episode)
    assert finish(world, episode) is not None
    assert world.settle() == []  # in particular no tracking.stale from the discarded frame


@pytest.mark.parametrize("level", LEVELS)
def test_a_discarded_shard_then_retry_of_the_same_destination_starts_fresh(tmp_path, level):
    policy = {"freeze_s": 0.2, "first_output_deadline_s": 0.1, **FAST}
    frozen = lambda i: pose(i, camera="const")  # noqa: E731
    first = open_world(tmp_path, level, policy=policy)
    episode = begin(first)
    write_rows(episode, 12, fields=frozen)
    episode.reserve_video_path(MAIN)  # a reserved, never written file
    if level != "integrity":
        assert wait_for(lambda: {"tracking.freeze", "video.first_output_late"} <= {f.code for f in first.findings})
    first.shard.discard()
    seen = len(first.findings)
    time.sleep(0.3)
    assert len(first.findings) == seen  # nothing arrives after discard returned
    assert writer_threads() == [] and not first.destination.exists()
    assert not first.destination.with_name("shard.partial").exists()
    freeze_first = [f.frame_index for f in first.findings if f.code == "tracking.freeze"]

    second = open_world(tmp_path, level, policy=policy)  # the same destination, immediately
    episode = clean_episode(second, fields=frozen)
    assert finish(second, episode) is not None
    assert episode.index == 0  # episode index restarted
    freeze_second = [f.frame_index for f in second.findings if f.code == "tracking.freeze"]
    assert freeze_second == freeze_first and len(freeze_second) == (0 if level == "integrity" else 1)
    assert only(second, "video.first_output_late") == []  # no inherited reservation or monitor state
    assert all(f.episode_index == 0 for f in second.findings)
    assert writer_threads() == []


@pytest.mark.parametrize("level", LEVELS)
def test_a_discarded_shard_with_a_retry_of_the_same_episode_id(tmp_path, level):
    for _ in range(2):
        world = open_world(tmp_path, level, name="shard")
        episode = begin(world, "same-id")
        write_rows(episode, 5)
        world.shard.discard()
        assert not (tmp_path / "shard.partial").exists()
    world = open_world(tmp_path, level)
    episode = clean_episode(world, episode_id="same-id")
    assert finish(world, episode) is not None and world.settle() == []


# -- levels and threads -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("level", LEVELS)
def test_the_validator_threads_exist_only_at_capture_and_above(tmp_path, level):
    def names():
        return sorted(t.name for t in validator_threads())

    assert validator_threads() == []
    world = open_world(tmp_path, level)
    expected = [] if level == "integrity" else [THREAD, MONITOR, TRACKING]
    assert names() == expected  # an analysis thread, a file monitor and a tracking thread, never more
    episode = clean_episode(world)
    assert names() == expected  # one pair per shard, not per episode or video
    assert (world.shard.validator._worker is None) == (level == "integrity")
    assert (episode.tracking is None) == (level == "integrity")
    finish(world, episode)
    assert validator_threads() == []  # both gone as soon as end_shard returns

    other = open_world(tmp_path, level, name="other")
    assert names() == expected
    other.shard.discard()
    assert validator_threads() == []  # and as soon as discard returns


@pytest.mark.parametrize("level", LEVELS)
def test_readback_and_capture_closing_run_only_at_their_level(tmp_path, level, monkeypatch):
    calls = {"audit_episode": 0, "audit_shard": 0, "close_capture": 0, "disk_usage": 0}

    def spy(name, real):
        def wrapper(*args, **kwargs):
            calls[name] += 1
            return real(*args, **kwargs)

        return wrapper

    for name in ("audit_episode", "audit_shard", "close_capture"):
        monkeypatch.setattr(closing, name, spy(name, getattr(closing, name)))
    monkeypatch.setattr(shutil, "disk_usage", spy("disk_usage", shutil.disk_usage))
    world = open_world(tmp_path, level)
    assert finish(world, clean_episode(world)) is not None
    audit = level == "audit"
    assert calls == {
        "audit_episode": 1 if audit else 0,
        "audit_shard": 1 if audit else 0,
        "close_capture": 0 if level == "integrity" else 1,
        "disk_usage": 0 if level == "integrity" else 1,
    }


@pytest.mark.parametrize("level", LEVELS)
def test_probing_and_readback_never_run_on_the_capture_thread(tmp_path, level, monkeypatch):
    """Every ffprobe call and every readback happens on a writer thread, never on the thread that feeds frames."""
    callers: list[tuple[str, str]] = []

    def watch(owner, name):
        real = getattr(owner, name)

        def wrapper(*args, **kwargs):
            callers.append((name, threading.current_thread().name))
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapper)

    for name in ("presentation_times", "probe", "_packets"):
        watch(media, name)
    for name in ("audit_episode", "audit_shard"):
        watch(closing, name)
    world = open_world(tmp_path, level)
    episode = clean_episode(world, timing={MAIN: capture(), WRIST_L: capture()})
    finish(world, episode)
    assert callers and all(thread.startswith("human1m-") for _, thread in callers), callers
    assert {name for name, _ in callers} >= {"probe"}
    assert ("presentation_times" in {n for n, _ in callers}) == (level != "integrity")
    assert ("audit_episode" in {n for n, _ in callers}) == (level == "audit")


@pytest.mark.parametrize("level", ["capture", "audit"])
def test_submit_video_file_does_not_wait_for_ffprobe(tmp_path, level, monkeypatch):
    release = threading.Event()
    real = media.presentation_times
    entered = threading.Event()

    def blocked(path):
        entered.set()
        assert release.wait(30)
        return real(path)

    monkeypatch.setattr(media, "presentation_times", blocked)
    world = open_world(tmp_path, level)
    episode = begin(world)
    write_rows(episode)
    began = time.monotonic()
    put_videos(episode, timing={v: capture() for v in VIEW_IDS})
    assert time.monotonic() - began < 2.0  # three submissions returned while the helper is blocked in ffprobe
    assert entered.wait(10)
    stamps = timestamps(CLEAN)
    began = time.monotonic()
    episode.end_episode()
    assert time.monotonic() - began < 2.0
    next_episode = begin(world, "ep-2")  # the next take can start while analysis is still pending
    frame = next_episode.begin_frame(0, stamps[0])
    for name, value in pose(0).items():
        frame.write(name, value)
    frame.end()
    assert time.monotonic() - began < 2.0
    release.set()
    next_episode.end_episode()
    world.shard.end_shard()
    assert world.shard._thread.is_alive() is False and validator_threads() == []


def test_frame_calls_do_not_wait_for_audit_readback(tmp_path, monkeypatch):
    release = threading.Event()
    real = closing.audit_episode
    entered = threading.Event()

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(closing, "audit_episode", blocked)
    world = open_world(tmp_path, "audit")
    episode = clean_episode(world)
    episode.end_episode()
    assert entered.wait(10)
    began = time.monotonic()
    second = begin(world, "ep-2")
    write_rows(second, 10)
    put_videos(second, 10)
    assert time.monotonic() - began < 2.0  # the capture thread carried on while the verifier read back
    release.set()
    second.end_episode()
    world.shard.end_shard()


# -- callbacks, draining and exceptions --------------------------------------------------------------------------
def _slow_handler(delay=0.05):
    started, finished = [], []

    def handler(finding):
        started.append(finding.code)
        time.sleep(delay)
        finished.append(finding.code)

    return handler, started, finished


@pytest.mark.parametrize("level", LEVELS)
def test_end_shard_drains_every_callback_and_nothing_fires_afterwards(tmp_path, level):
    handler, started, finished = _slow_handler()
    world = open_world(tmp_path, level, handler=handler, policy={"freeze_s": 0.2, **FAST})
    episode = world.shard.begin_episode(metadata("ep-1", country=None), calibration())  # a backfill warning
    write_rows(episode, fields=lambda i: pose(i, camera="const"))  # a freeze at capture and above
    put_videos(episode, timing={MAIN: capture(uncertainty=0.02)})  # an uncertainty warning from the helper thread
    assert finish(world, episode) is not None
    assert len(started) == len(finished) >= 1
    assert "backfill.country" in finished
    assert ("tracking.freeze" in finished) == (level != "integrity")
    assert ("timing.mapping_uncertainty" in finished) == (level != "integrity")
    count = len(finished)
    time.sleep(0.4)
    assert len(finished) == len(started) == count  # no handler call after end_shard returned
    assert writer_threads() == []


@pytest.mark.parametrize("level", LEVELS)
def test_discard_waits_for_a_running_callback_and_nothing_fires_afterwards(tmp_path, level, monkeypatch):
    def broken(episode, rows):
        raise OSError(28, "No space left on device", str(episode.shard.staging / ".rows" / "x.parquet"))

    monkeypatch.setattr(tables, "append_rows", broken)
    handler, started, finished = _slow_handler(0.4)
    world = open_world(tmp_path, level, handler=handler)
    episode = begin(world)
    write_rows(episode, 2)
    assert wait_for(lambda: started)  # the writer thread is inside the handler
    world.shard.discard()
    assert len(finished) == len(started) >= 1  # discard returned only after the callback did
    count = len(finished)
    time.sleep(0.5)
    assert len(finished) == len(started) == count
    assert writer_threads() == [] and not (tmp_path / "shard.partial").exists()


@pytest.mark.parametrize("level", LEVELS)
def test_discard_drains_the_helper_thread_findings(tmp_path, level):
    handler, started, finished = _slow_handler(0.3)
    world = open_world(tmp_path, level, handler=handler, policy={"first_output_deadline_s": 0.05, **FAST})
    episode = begin(world)
    episode.reserve_video_path(MAIN)
    if level == "integrity":
        episode.reserve_video_path(WRIST_L)
        world.shard.discard()
        assert started == [] and writer_threads() == []
        return
    assert wait_for(lambda: started)  # first_output_late is being delivered from the helper thread
    world.shard.discard()
    assert len(finished) == len(started) >= 1
    count = len(finished)
    time.sleep(0.5)
    assert len(finished) == count and writer_threads() == []


@pytest.mark.parametrize("level", LEVELS)
def test_handler_exceptions_never_change_a_decision(tmp_path, level):
    def raising(finding):
        raise RuntimeError(f"handler blew up on {finding.code}")

    def scenario(world):
        episode = world.shard.begin_episode(metadata("ep-1", country=None), calibration())
        write_rows(episode, 3)
        result = episode.begin_frame(3, -1.0)
        assert result is None  # a rejection still returns None, not the handler's error
        write_rows(episode, CLEAN - 3, first=3)
        put_videos(episode, skip=(WRIST_L,))  # one required source is never delivered: publication is blocked
        finish(world, episode)

    recorded = open_world(tmp_path, level, name="recorded")
    scenario(recorded)
    scenario(open_world(tmp_path, level, name="raising", handler=raising))
    assert recorded.published is None and "episode.required_source" in recorded.rules()
    assert not (tmp_path / "raising").exists() and (tmp_path / "raising.partial").is_dir()
    assert (tmp_path / "recorded.partial").is_dir()  # identical outcome with and without a failing handler


@pytest.mark.parametrize("level", LEVELS)
def test_a_raising_handler_still_lets_a_good_shard_publish(tmp_path, level):
    def raising(finding):
        raise RuntimeError("boom")

    world = open_world(
        tmp_path, level, handler=raising, policy={"freeze_s": 0.2, "first_output_deadline_s": 0.05, **FAST}
    )
    episode = world.shard.begin_episode(metadata("ep-1", country=None), calibration())
    write_rows(episode, fields=lambda i: pose(i, camera="const"))
    path = episode.reserve_video_path(MAIN)
    time.sleep(0.3)  # let the helper thread try to deliver
    path.write_bytes(mp4_bytes(MAIN, CLEAN))
    episode.submit_video_file(MAIN, CLEAN)
    put_videos(episode, skip=(MAIN,))
    assert finish(world, episode) is not None
    assert writer_threads() == []


@pytest.mark.parametrize("level", LEVELS)
def test_handler_is_called_only_on_the_delivery_thread(tmp_path, level):
    """Findings raised on the caller, writer and validator threads all arrive on the one delivery thread."""
    threads = set()
    lock = threading.Lock()

    def handler(finding):
        with lock:
            threads.add(threading.current_thread().name)

    world = open_world(tmp_path, level, handler=handler, policy={"freeze_s": 0.2, **FAST})
    episode = world.shard.begin_episode(metadata("ep-1", country=None), calibration())  # caller thread
    write_rows(episode, fields=lambda i: pose(i, camera="const"))  # writer thread at capture and above
    put_videos(episode)
    finish(world, episode)
    assert threads == {"human1m-findings"}
