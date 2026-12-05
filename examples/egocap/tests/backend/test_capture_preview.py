# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The preview cache: the newest tracking sample and camera picture as every reader has them, and the short,
bounded run of tracking samples kept for a reader that takes each one in order."""

from __future__ import annotations

import pytest

from egocap_web import capture_preview
from egocap_web.capture_preview import (
    MAX_CAMERA_JPEG_BYTES,
    MAX_TRACKING_HISTORY_BYTES,
    MAX_TRACKING_HISTORY_SAMPLES,
    MAX_TRACKING_PAYLOAD_BYTES,
    TRACKING_HISTORY_SECONDS,
    LatestPreviewCache,
)


class Clock:
    """The clock a cache stamps receipts on, moved by the test."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def track(cache: LatestPreviewCache, sequence: int, payload: bytes = b"pose") -> None:
    """Deliver one tracking sample, stamped by the capture server a hundredth of a second after the one before."""
    cache.set_tracking(
        sequence=sequence, capture_time_ns=sequence * 10_000_000, receive_time_ns=sequence, payload=payload
    )


def sequences(samples) -> list[int]:
    return [sample.sequence for sample in samples]


@pytest.fixture
def clock() -> Clock:
    return Clock()


def test_the_newest_tracking_sample_is_what_every_reader_of_the_slot_gets(clock):
    cache = LatestPreviewCache(clock)
    assert cache.tracking() is None and cache.tracking_diagnostic() is None and cache.tracking_after(None) == ()
    payload = b"first"
    track(cache, 7, payload)
    slot = cache.tracking()
    assert (slot.sequence, slot.capture_time_ns, slot.receive_time_ns) == (7, 70_000_000, 7)
    # The callback's own value, stamped with when this backend received it.
    assert slot.payload is payload and slot.received_monotonic == 100.0
    clock.now = 100.5
    track(cache, 8)
    assert cache.tracking().sequence == 8 and cache.tracking().received_monotonic == 100.5
    cache.clear()
    assert cache.tracking() is None and cache.tracking_diagnostic() is None


def test_without_a_clock_of_its_own_a_cache_stamps_receipts_on_the_monotonic_clock_as_it_reads_then(monkeypatch):
    cache = LatestPreviewCache()
    monkeypatch.setattr(capture_preview.time, "monotonic", lambda: 42.0)
    track(cache, 1)
    cache.set_camera("head", sequence=1, capture_time_ns=1, receive_time_ns=1, jpeg=b"jpeg")
    assert cache.tracking().received_monotonic == 42.0 and cache.camera("head").received_monotonic == 42.0


def test_a_reader_that_takes_every_sample_gets_those_that_arrived_after_the_last_one_it_was_given(clock):
    cache = LatestPreviewCache(clock)
    for sequence in range(1, 6):
        track(cache, sequence)
    # Oldest first, each the very value the slot held when it was the newest.
    everything = cache.tracking_after(None)
    assert sequences(everything) == [1, 2, 3, 4, 5] and everything[-1] is cache.tracking()
    assert sequences(cache.tracking_after(3)) == [4, 5]
    # Nothing arrived since the newest one.
    assert cache.tracking_after(5) == ()
    track(cache, 6)
    assert sequences(cache.tracking_after(5)) == [6]
    # Asking takes nothing away: the same question has the same answer.
    assert sequences(cache.tracking_after(3)) == [4, 5, 6]


def test_a_reader_whose_last_sample_is_no_longer_kept_is_handed_everything_that_still_is(clock):
    cache = LatestPreviewCache(clock)
    for sequence in (10, 11, 12):
        track(cache, sequence)
    # One it never saw, one from before anything kept, and none at all: a gap is the reader's to notice.
    for unknown in (9, 3, 99, None):
        assert sequences(cache.tracking_after(unknown)) == [10, 11, 12]
    # The capture server's numbering began again: the samples after the reader's last are not found by number.
    for sequence in (1, 2):
        track(cache, sequence)
    assert sequences(cache.tracking_after(12)) == [1, 2]
    assert sequences(cache.tracking_after(11)) == [12, 1, 2]


def test_samples_older_than_a_few_seconds_are_dropped_when_one_arrives_and_when_a_reader_asks(clock):
    cache = LatestPreviewCache(clock)
    track(cache, 1)
    clock.now += 2.0
    track(cache, 2)
    clock.now += TRACKING_HISTORY_SECONDS - 2.0
    # Exactly at the bound the oldest is still kept.
    track(cache, 3)
    assert sequences(cache.tracking_after(None)) == [1, 2, 3]
    clock.now += 0.001
    track(cache, 4)
    assert sequences(cache.tracking_after(None)) == [2, 3, 4]
    # Tracking stopped arriving: what is kept still ages, and a reader is never handed a sample past the bound.
    clock.now += 2.0
    assert sequences(cache.tracking_after(None)) == [3, 4]
    clock.now += TRACKING_HISTORY_SECONDS
    assert cache.tracking_after(None) == () and cache.tracking_after(4) == ()
    # The slot is not the history's to clear: its readers judge its age themselves, as they always did.
    assert cache.tracking().sequence == 4
    assert TRACKING_HISTORY_SECONDS == 5.0


def test_no_more_samples_are_kept_than_the_count_bound_however_fast_they_arrive(clock):
    cache = LatestPreviewCache(clock)
    for sequence in range(1, MAX_TRACKING_HISTORY_SAMPLES + 4):
        track(cache, sequence)
    kept = cache.tracking_after(None)
    assert len(kept) == MAX_TRACKING_HISTORY_SAMPLES == 1024
    assert (kept[0].sequence, kept[-1].sequence) == (4, MAX_TRACKING_HISTORY_SAMPLES + 3)


def test_no_more_bytes_are_kept_than_the_byte_bound_and_the_count_of_them_is_kept_as_samples_go(clock):
    cache = LatestPreviewCache(clock)
    largest = b"x" * MAX_TRACKING_PAYLOAD_BYTES
    fit = MAX_TRACKING_HISTORY_BYTES // MAX_TRACKING_PAYLOAD_BYTES
    for sequence in range(1, fit + 3):
        track(cache, sequence, largest)
    kept = cache.tracking_after(None)
    # A run of payloads at the size limit is cut to what the bytes allow, far below the count bound.
    assert len(kept) == fit == 64 and sum(len(sample.payload) for sample in kept) == MAX_TRACKING_HISTORY_BYTES
    assert kept[-1].sequence == fit + 2 and all(sample.payload is largest for sample in kept)
    # Small samples after them push the large ones out one for one until the bytes fit again.
    for sequence in range(1000, 1010):
        track(cache, sequence, b"small")
    assert len(cache.tracking_after(None)) == fit + 9
    # The byte count follows what is dropped by age too: a fresh run of large payloads fits whole again.
    clock.now += TRACKING_HISTORY_SECONDS + 1.0
    for sequence in range(2000, 2000 + fit):
        track(cache, sequence, largest)
    assert sequences(cache.tracking_after(None)) == list(range(2000, 2000 + fit))


def test_an_oversized_sample_clears_the_slot_and_the_history_and_says_why(clock):
    cache = LatestPreviewCache(clock)
    for sequence in (1, 2, 3):
        track(cache, sequence)
    track(cache, 4, b"x" * (MAX_TRACKING_PAYLOAD_BYTES + 1))
    # The previous sample is not left standing as if it were current, and the samples before the one that was
    # dropped are not handed over as if nothing were missing.
    assert cache.tracking() is None and cache.tracking_after(None) == () and cache.tracking_after(3) == ()
    assert cache.tracking_diagnostic() == "tracking sample exceeded the preview size limit and was dropped"
    # A payload at the limit is taken, and the run begins again with it.
    track(cache, 5, b"x" * MAX_TRACKING_PAYLOAD_BYTES)
    assert cache.tracking_diagnostic() is None and sequences(cache.tracking_after(3)) == [5]


def test_clearing_the_cache_drops_the_history_with_the_slots(clock):
    cache = LatestPreviewCache(clock)
    for sequence in (1, 2):
        track(cache, sequence, b"x" * MAX_TRACKING_PAYLOAD_BYTES)
    cache.set_camera("head", sequence=1, capture_time_ns=1, receive_time_ns=1, jpeg=b"jpeg")
    cache.clear()
    assert cache.tracking_after(None) == () and cache.tracking() is None and cache.camera("head") is None
    # Nothing of what was dropped still counts against the bounds.
    fit = MAX_TRACKING_HISTORY_BYTES // MAX_TRACKING_PAYLOAD_BYTES
    for sequence in range(10, 10 + fit):
        track(cache, sequence, b"x" * MAX_TRACKING_PAYLOAD_BYTES)
    assert len(cache.tracking_after(None)) == fit


def test_a_camera_picture_replaces_the_one_before_and_an_oversized_one_clears_its_slot(clock):
    cache = LatestPreviewCache(clock)
    assert cache.camera("head") is None and cache.camera_diagnostic("head") is None
    jpeg = b"jpeg"
    cache.set_camera("head", sequence=3, capture_time_ns=30, receive_time_ns=31, jpeg=jpeg)
    slot = cache.camera("head")
    assert (slot.sequence, slot.capture_time_ns, slot.receive_time_ns, slot.received_monotonic) == (
        3,
        30,
        31,
        100.0,
    )
    assert slot.jpeg is jpeg and cache.camera("wrist") is None
    cache.set_camera(
        "head", sequence=4, capture_time_ns=40, receive_time_ns=41, jpeg=b"x" * (MAX_CAMERA_JPEG_BYTES + 1)
    )
    assert cache.camera("head") is None
    assert cache.camera_diagnostic("head") == "camera image exceeded the preview size limit and was dropped"
    cache.set_camera("head", sequence=5, capture_time_ns=50, receive_time_ns=51, jpeg=jpeg)
    assert cache.camera("head").sequence == 5 and cache.camera_diagnostic("head") is None
    # Camera pictures have no history: the newest is all there is.
    assert cache.tracking_after(None) == ()
