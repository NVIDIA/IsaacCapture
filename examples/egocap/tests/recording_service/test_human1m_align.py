# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Alignment of independent camera and tracker streams into observation rows, with hand-built samples."""

import dataclasses
import math
import random
from collections import deque

import numpy as np
import pytest

from recording_service import NumericSample, PixelFormat, VideoSample
from recording_service.human1m_align import _WAIT, MAX_BRACKET_S, Aligner, AlignmentError, Bracket

REF = "ref"
SIDE = "side"
TRK = "trk"
IMAGE = np.zeros((2, 2, 3), np.uint8)


def vid(source: str, t: float) -> VideoSample:
    return VideoSample(source, IMAGE, PixelFormat.RGB8, t, t)


def num(t: float, value: float = 0.0, continuity=("clock_mapping", 1)) -> NumericSample:
    return NumericSample(TRK, t, t, {"v": value}, continuity=continuity)


def ref_only(**kwargs) -> Aligner:
    return Aligner(REF, 30.0, [], [], **kwargs)


def with_view(rate: float = 30.0, **kwargs) -> Aligner:
    return Aligner(REF, rate, [SIDE], [], **kwargs)


def with_numeric(**kwargs) -> Aligner:
    return Aligner(REF, 30.0, [], [TRK], **kwargs)


def assert_ledgers_consistent(aligner: Aligner) -> None:
    held = 0
    for ledger in aligner.ledger().values():
        assert ledger.selected + ledger.unused + ledger.held == ledger.consumed
        assert ledger.held >= 0
        held += ledger.held
    assert held <= aligner.held()


def test_reference_alone_makes_one_row_per_exposure():
    aligner = ref_only()
    rows = []
    for k in range(5):
        rows += aligner.push(vid(REF, 100.0 + k / 30))
    assert [r.index for r in rows] == [0, 1, 2, 3, 4]
    assert rows[0].time == 0.0
    for k, row in enumerate(rows):
        assert row.time == pytest.approx(k / 30)
        assert row.reference.capture_time == pytest.approx(100.0 + k / 30)
        assert row.views == {} and row.numeric == {}
    assert aligner.finish() == []
    ledger = aligner.ledger()[REF]
    assert (ledger.consumed, ledger.selected, ledger.unused, ledger.held) == (5, 5, 0, 0)


def test_reference_row_time_is_relative_to_the_first_exposure_after_offset():
    aligner = ref_only(offsets={REF: 0.5})
    rows = aligner.push(vid(REF, 7.0)) + aligner.push(vid(REF, 7.1))
    assert [r.time for r in rows] == [0.0, pytest.approx(0.1)]


def test_faster_secondary_view_takes_nearest_and_counts_the_surplus_unused():
    aligner = with_view()
    rows = []
    # Reference at 30 Hz; the side camera at 60 Hz, half a frame late: every other side frame is the nearest.
    for k in range(6):
        rows += aligner.push(vid(REF, k / 30))
    for j in range(14):
        rows += aligner.push(vid(SIDE, j / 60))
    rows += aligner.finish()
    assert [r.index for r in rows] == list(range(6))
    picked = [r.views[SIDE].capture_time for r in rows]
    assert len(set(picked)) == len(picked)
    for row, ts in zip(rows, picked, strict=True):
        assert abs(ts - row.reference.capture_time) < 1e-9
    ledger = aligner.ledger()[SIDE]
    assert ledger.selected == 6
    assert ledger.consumed == 14
    assert ledger.unused == 8 and ledger.held == 0
    assert_ledgers_consistent(aligner)


def test_slower_secondary_view_leaves_a_gap():
    aligner = with_view()
    for k in range(4):
        aligner.push(vid(REF, k / 30))
    with pytest.raises(AlignmentError) as caught:
        for j in range(6):
            aligner.push(vid(SIDE, j / 20))
        aligner.finish()
    assert caught.value.code == "align.view"
    assert caught.value.source == SIDE


def test_secondary_tie_goes_to_the_earlier_exposure():
    aligner = Aligner(REF, 10.0, [SIDE], [])
    aligner.push(vid(REF, 10.0))
    aligner.push(vid(SIDE, 9.98))
    aligner.push(vid(SIDE, 10.02))
    rows = aligner.push(vid(SIDE, 10.06))
    assert len(rows) == 1
    assert rows[0].views[SIDE].capture_time == 9.98
    assert aligner.ledger()[SIDE].selected == 1


def test_secondary_nearest_beats_earlier_when_not_a_tie():
    aligner = Aligner(REF, 10.0, [SIDE], [])
    aligner.push(vid(REF, 10.0))
    aligner.push(vid(SIDE, 9.97))
    aligner.push(vid(SIDE, 10.01))
    rows = aligner.push(vid(SIDE, 10.06))
    assert rows[0].views[SIDE].capture_time == 10.01


def test_a_frame_is_never_reused_for_two_rows():
    # One side frame sits between two reference exposures and is within tolerance of both.
    aligner = Aligner(REF, 10.0, [SIDE], [])
    aligner.push(vid(REF, 0.0))
    aligner.push(vid(REF, 0.08))
    aligner.push(vid(SIDE, 0.04))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(vid(SIDE, 0.2))
        aligner.finish()
    assert caught.value.code == "align.view"
    assert caught.value.time == pytest.approx(0.08)


def test_row_waits_until_the_secondary_view_passes_the_upper_boundary():
    aligner = with_view()
    assert aligner.push(vid(REF, 0.0)) == []
    assert aligner.push(vid(SIDE, 0.0)) == []  # nothing yet says no closer frame is coming
    assert aligner.held() == 2
    rows = aligner.push(vid(SIDE, 0.05))
    assert [r.index for r in rows] == [0]


def test_row_waits_until_the_secondary_view_ends():
    aligner = with_view()
    aligner.push(vid(REF, 0.0))
    aligner.push(vid(SIDE, 0.0))
    rows = aligner.finish()
    assert [r.index for r in rows] == [0]


def test_secondary_view_that_jumped_past_the_row_fails_it():
    aligner = with_view()
    aligner.push(vid(REF, 0.0))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(vid(SIDE, 5.0))
    assert caught.value.code == "align.view"
    assert caught.value.source == SIDE
    assert caught.value.time == pytest.approx(0.0)
    assert SIDE in str(caught.value)


def test_gap_in_a_secondary_view_names_source_and_time():
    aligner = with_view()
    aligner.push(vid(REF, 0.0))
    aligner.push(vid(REF, 1 / 30))
    aligner.push(vid(SIDE, 0.0))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(vid(SIDE, 0.5))
    err = caught.value
    assert err.code == "align.view"
    assert err.source == SIDE
    assert err.time == pytest.approx(1 / 30)
    assert "0.033333s" in str(err)


def test_exact_numeric_sample_gives_an_exact_bracket():
    aligner = with_numeric()
    aligner.push(num(0.0, 1.0))
    rows = aligner.push(vid(REF, 0.0))
    assert len(rows) == 1
    bracket = rows[0].numeric[TRK]
    assert bracket.exact and bracket.after is None and bracket.weight == 0.0
    assert bracket.before.fields["v"] == 1.0


def test_numeric_pair_brackets_with_linear_weight():
    aligner = with_numeric()
    aligner.push(num(0.0, 1.0))
    aligner.push(vid(REF, 0.0))
    aligner.push(vid(REF, 0.03))
    rows = aligner.push(num(0.1, 2.0))
    assert [r.index for r in rows] == [1] or [r.index for r in rows] == [0, 1]
    last = rows[-1].numeric[TRK]
    assert not last.exact
    assert last.before.capture_time == 0.0 and last.after.capture_time == 0.1
    assert last.weight == pytest.approx(0.3)


def test_numeric_bracket_wider_than_the_limit_fails():
    aligner = with_numeric()
    aligner.push(num(0.0))
    aligner.push(vid(REF, 0.1))
    aligner.push(vid(REF, 0.2))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(num(0.1 + MAX_BRACKET_S + 0.1))
    assert caught.value.code == "align.tracking"
    assert caught.value.source == TRK


def test_numeric_bracket_at_exactly_the_limit_is_accepted():
    aligner = with_numeric()
    aligner.push(num(0.0))
    aligner.push(vid(REF, 0.0))
    aligner.push(vid(REF, 0.1))
    rows = aligner.push(num(MAX_BRACKET_S))
    assert rows[-1].numeric[TRK].weight == pytest.approx(0.1 / MAX_BRACKET_S)


def test_numeric_samples_of_different_continuity_never_bracket():
    aligner = with_numeric()
    aligner.push(num(0.0, continuity=("clock_mapping", 1)))
    aligner.push(vid(REF, 0.0))
    aligner.push(vid(REF, 0.05))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(num(0.1, continuity=("clock_mapping", 2)))
    assert caught.value.code == "align.tracking"


@pytest.mark.parametrize("pair", [(None, None), (None, ("clock_mapping", 1)), (("clock_mapping", 1), None)])
def test_numeric_samples_without_continuity_evidence_never_bracket(pair):
    aligner = with_numeric()
    aligner.push(num(0.0, continuity=pair[0]))
    aligner.push(vid(REF, 0.05))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(num(0.1, continuity=pair[1]))
    assert caught.value.code == "align.tracking"


def test_a_sample_without_continuity_evidence_still_gives_an_exact_bracket():
    aligner = with_numeric()
    aligner.push(num(0.0, continuity=None))
    rows = aligner.push(vid(REF, 0.0))
    aligner.push(num(0.1, continuity=None))
    assert rows[-1].numeric[TRK].exact


def test_equal_reference_capture_times_raise_duplicate():
    aligner = ref_only()
    aligner.push(vid(REF, 1.0))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(vid(REF, 1.0))
    assert caught.value.code == "align.duplicate"
    assert caught.value.source == REF


def test_equal_secondary_capture_times_are_still_accepted():
    aligner = with_view()
    aligner.push(vid(SIDE, 1.0))
    aligner.push(vid(SIDE, 1.0))


def test_finish_counts_every_sample_still_held_so_nothing_is_left_held():
    aligner = Aligner(REF, 30.0, [SIDE], [TRK])
    aligner.push(num(0.0))
    aligner.push(vid(REF, 0.0))
    aligner.push(vid(SIDE, 0.0))
    aligner.push(vid(SIDE, 0.02))
    aligner.push(num(0.01))
    aligner.push(num(0.02))
    aligner.finish()
    assert aligner.held() == 0
    for ledger in aligner.ledger().values():
        assert ledger.held == 0
        assert ledger.consumed == ledger.selected + ledger.unused
    assert aligner.ledger()[TRK].consumed == 3


def test_numeric_is_not_extrapolated_before_the_first_sample():
    aligner = with_numeric()
    aligner.push(vid(REF, 0.0))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(num(0.05))
    assert caught.value.code == "align.tracking"


def test_numeric_is_not_extrapolated_after_the_last_sample_and_fails_at_finish():
    aligner = with_numeric()
    aligner.push(num(0.0))
    rows = aligner.push(vid(REF, 0.0)) + aligner.push(vid(REF, 0.05))
    assert [r.index for r in rows] == [0]
    with pytest.raises(AlignmentError) as caught:
        aligner.finish()
    assert caught.value.code == "align.tracking"
    assert caught.value.time == pytest.approx(0.05)


def test_clock_offset_is_applied_once_before_matching():
    aligner = Aligner(REF, 30.0, [SIDE], [], offsets={SIDE: 0.02})
    rows = aligner.push(vid(REF, 0.0)) + aligner.push(vid(REF, 0.1))
    # The side camera's clock reads 0.02 s behind; raw 0.0/0.1 land on 0.02/0.12, both within 1/60 s of the rows
    # only if the offset is applied (raw 0.1 would otherwise be exact, 0.12 is 0.02 off).
    rows += aligner.push(vid(SIDE, -0.02))
    rows += aligner.push(vid(SIDE, 0.08))
    rows += aligner.finish()
    assert [r.views[SIDE].capture_time for r in rows] == [-0.02, 0.08]


def test_offset_shifts_numeric_times_too():
    aligner = Aligner(REF, 30.0, [], [TRK], offsets={TRK: -1.0})
    aligner.push(num(1.0, 5.0))
    rows = aligner.push(vid(REF, 0.0))
    assert rows[0].numeric[TRK].exact


def test_samples_past_max_samples_raise_a_bound_naming_the_busiest():
    aligner = with_view(max_samples=5)
    seen = []
    with pytest.raises(AlignmentError) as caught:
        for k in range(20):
            aligner.push(vid(REF, k / 30))
            seen.append(aligner.held())
    assert caught.value.code == "align.bound"
    assert caught.value.source == REF
    assert max(seen) <= 5
    assert len(seen) == 5
    assert "samples are waiting to be matched" in caught.value.reason


def test_bound_names_the_numeric_stream_when_it_is_the_busiest():
    aligner = Aligner(REF, 30.0, [SIDE], [TRK], max_samples=4)
    with pytest.raises(AlignmentError) as caught:
        for k in range(10):
            aligner.push(num(k * 0.01))
    assert caught.value.source == TRK


def test_stream_span_past_max_seconds_raises_a_bound_naming_it():
    aligner = with_view(max_seconds=1.0, max_samples=100)
    aligner.push(vid(REF, 0.0))
    aligner.push(vid(REF, 1.0))  # a span of exactly the limit is allowed
    with pytest.raises(AlignmentError) as caught:
        aligner.push(vid(REF, 1.5))
    assert caught.value.code == "align.bound"
    assert caught.value.source == REF
    assert "wait more than" in caught.value.reason


def test_numeric_stream_span_past_max_seconds_raises_a_bound_naming_it():
    aligner = Aligner(REF, 30.0, [], [TRK], max_seconds=0.5, max_samples=100)
    aligner.push(num(0.0))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(num(0.6))
    assert (caught.value.code, caught.value.source) == ("align.bound", TRK)


def test_held_image_bytes_past_max_image_bytes_raise_a_bound():
    aligner = with_view(max_image_bytes=2 * IMAGE.nbytes, max_samples=100, max_seconds=100.0)
    aligner.push(vid(REF, 0.0))
    aligner.push(vid(REF, 0.01))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(vid(REF, 0.02))
    assert caught.value.code == "align.bound"
    assert caught.value.source == REF
    assert "bytes of images wait" in caught.value.reason


def test_image_bytes_count_secondary_views_but_not_numeric_samples():
    aligner = Aligner(REF, 30.0, [SIDE], [TRK], max_image_bytes=IMAGE.nbytes, max_samples=100)
    for k in range(5):
        aligner.push(num(k * 0.01))
    aligner.push(vid(SIDE, 0.0))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(vid(SIDE, 0.01))
    assert caught.value.code == "align.bound"


def test_unknown_source_is_rejected():
    with pytest.raises(AlignmentError) as caught:
        ref_only().push(vid("elsewhere", 0.0))
    assert caught.value.code == "align.source"


def test_backwards_capture_time_raises_order():
    aligner = ref_only()
    aligner.push(vid(REF, 1.0))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(vid(REF, 0.9))
    assert caught.value.code == "align.order"
    assert caught.value.source == REF


def test_backwards_time_after_the_offset_raises_order():
    aligner = with_view(offsets={SIDE: 0.0})
    aligner.push(vid(SIDE, 1.0))
    with pytest.raises(AlignmentError) as caught:
        aligner.push(vid(SIDE, 0.5))
    assert caught.value.code == "align.order"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_capture_time_raises_time(bad):
    aligner = ref_only()
    with pytest.raises(AlignmentError) as caught:
        aligner.push(vid(REF, bad))
    assert caught.value.code == "align.time"


@pytest.mark.parametrize("rate", [0.0, -1.0, math.nan, math.inf])
def test_invalid_reference_rate_is_rejected(rate):
    with pytest.raises(ValueError, match="reference_rate"):
        Aligner(REF, rate, [], [])


def test_finish_flushes_resolvable_rows():
    aligner = with_view()
    rows = aligner.push(vid(REF, 0.0)) + aligner.push(vid(REF, 1 / 30))
    rows += aligner.push(vid(SIDE, 0.0)) + aligner.push(vid(SIDE, 1 / 30))
    rows += aligner.finish()
    assert [r.index for r in rows] == [0, 1]
    assert aligner.held() == 0
    assert_ledgers_consistent(aligner)


def test_finish_fails_an_unresolved_row():
    aligner = with_view()
    aligner.push(vid(REF, 0.0))
    with pytest.raises(AlignmentError) as caught:
        aligner.finish()
    assert caught.value.code == "align.view"


def test_numeric_samples_used_by_many_rows_count_selected_once():
    aligner = with_numeric()
    aligner.push(num(0.0))
    aligner.push(num(MAX_BRACKET_S))
    rows = []
    for t in (0.05, 0.1, 0.15, 0.2):
        rows += aligner.push(vid(REF, t))
    rows += aligner.finish()
    assert len(rows) == 4
    assert all(r.numeric[TRK].before.capture_time == 0.0 for r in rows)
    ledger = aligner.ledger()[TRK]
    assert ledger.selected == 2 and ledger.consumed == 2 and ledger.unused == 0 and ledger.held == 0


def test_numeric_samples_between_rows_are_counted_unused():
    aligner = with_numeric()
    for t in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06):
        aligner.push(num(t))
    aligner.push(vid(REF, 0.0))
    aligner.push(vid(REF, 0.06))
    aligner.finish()
    ledger = aligner.ledger()[TRK]
    assert ledger.consumed == 7
    assert ledger.selected == 2
    assert ledger.unused == 5
    assert_ledgers_consistent(aligner)


@pytest.mark.parametrize("seed", range(8))
def test_random_cadences_keep_the_invariants(seed):
    rng = random.Random(seed)
    rate = rng.choice([20.0, 24.0, 30.0, 45.0, 60.0])
    period = 1 / rate
    n = 40
    t0 = rng.uniform(0, 100)
    events: list[tuple[float, int, VideoSample | NumericSample]] = []
    for k in range(n):
        events.append((t0 + k * period, 0, vid(REF, t0 + k * period)))
        ts = t0 + k * period + rng.uniform(-0.3, 0.3) * period
        events.append((ts, 1, vid(SIDE, ts)))
    # Extra side frames at random times, which can only compete for rows or go unused.
    for _ in range(rng.randint(0, 20)):
        ts = t0 + rng.uniform(0, n * period)
        events.append((ts, 1, vid(SIDE, ts)))
    tracker_rate = rng.uniform(1.5, 4.0) * rate
    k = 0
    while t0 - period + k / tracker_rate < t0 + (n + 1) * period:
        ts = t0 - period + k / tracker_rate
        events.append((ts, 2, num(ts, continuity=("capture_session", "a"))))
        k += 1
    # Per-source capture order is what the aligner guarantees; interleave sources by capture time.
    events.sort(key=lambda e: (e[0], e[1]))

    aligner = Aligner(REF, rate, [SIDE], [TRK], max_samples=10_000, max_seconds=1e9)
    rows = []
    for _, _, sample in events:
        rows += aligner.push(sample)
        assert_ledgers_consistent(aligner)
    rows += aligner.finish()
    assert_ledgers_consistent(aligner)
    assert len(rows) == n

    assert [r.index for r in rows] == list(range(len(rows)))
    times = [r.time for r in rows]
    assert all(b > a for a, b in zip(times, times[1:], strict=False))
    side_frames = [id(r.views[SIDE]) for r in rows]
    assert len(set(side_frames)) == len(side_frames)
    for row in rows:
        assert abs(row.views[SIDE].capture_time - row.reference.capture_time) <= 0.5 * period + 1e-6
        bracket = row.numeric[TRK]
        assert bracket.before.capture_time <= row.reference.capture_time + 1e-6
        if not bracket.exact:
            assert bracket.after.capture_time >= row.reference.capture_time - 1e-6
            assert 0.0 <= bracket.weight <= 1.0
    ledgers = aligner.ledger()
    assert ledgers[REF].selected == len(rows)
    assert ledgers[SIDE].selected == len(rows)


def test_a_long_healthy_stream_stays_within_the_default_bounds_and_reconciles():
    """Exact tracker samples at every exposure, one reference camera: nothing old is held between rows."""
    aligner = with_numeric()
    rows = []
    for k in range(600):
        t = 10.0 + k / 30.0
        rows += aligner.push(num(t))
        rows += aligner.push(num(t + 0.001))
        rows += aligner.push(vid(REF, t))
        assert aligner.held() <= 4
    rows += aligner.finish()
    assert len(rows) == 600 and aligner.held() == 0
    assert_ledgers_consistent(aligner)
    ledger = aligner.ledger()
    assert ledger[REF].selected == 600 and ledger[TRK].consumed == 1200
    assert ledger[TRK].selected + ledger[TRK].unused == 1200


# -- bounded work: operation counts and equality with the straightforward implementation ------------------------
class _Counting(deque):
    """A deque that counts the entries iterated over."""

    scanned = 0

    def __iter__(self):
        for entry in super().__iter__():
            type(self).scanned += 1
            yield entry


class _Image:
    """Stands in for an image; counts how often its size is read."""

    reads = 0

    def __init__(self, nbytes: int) -> None:
        self._nbytes = nbytes

    @property
    def nbytes(self) -> int:
        _Image.reads += 1
        return self._nbytes


class _Reference(Aligner):
    """The unoptimised searches and byte rescan, as the behaviour to match."""

    def _held_bytes(self) -> int:
        return sum(s.image.nbytes for st in [self._ref, *self._views.values()] for _, s in st.items)

    def _nearest_unused(self, stream, t):
        best, best_d = None, math.inf
        for i, (ts, _) in enumerate(stream.items):
            d = abs(ts - t)
            if d < best_d - 1e-9 and d <= self.tolerance + 1e-9:
                best, best_d = i, d
        if not self._final and stream.last < t + self.tolerance - 1e-9:
            return _WAIT
        return best

    def _bracket(self, stream, t):
        before = after = None
        for ts, sample in stream.items:
            if abs(ts - t) <= 1e-9:
                return Bracket(sample, None, 0.0)
            if ts < t:
                before = (ts, sample)
            elif after is None:
                after = (ts, sample)
        if after is None:
            return None if self._final else _WAIT
        if before is None:
            return None
        (t0, a), (t1, b) = before, after
        if t1 - t0 > MAX_BRACKET_S + 1e-9 or a.continuity is None or a.continuity != b.continuity:
            return None
        return Bracket(a, b, (t - t0) / (t1 - t0))


def _row_key(row):
    return (
        row.index,
        row.time,
        id(row.reference),
        {n: id(v) for n, v in row.views.items()},
        {n: (id(b.before), id(b.after), b.weight) for n, b in row.numeric.items()},
    )


def _ledger_key(aligner):
    return {n: (c.consumed, c.selected, c.unused) for n, c in aligner.ledger().items()}


def _random_pushes(rng):
    """Samples of one reference, one view and one tracker, in an arrival order with jitter, gaps and ties."""
    period = 1 / 30
    pushes = []
    for k in range(rng.randint(5, 60)):
        t = k * period
        pushes.append(vid(REF, t))
        if rng.random() < 0.9:
            pushes.append(
                vid(SIDE, t + rng.choice([0.0, 0.0, 0.5 * period, -0.5 * period, rng.uniform(-1, 1) * period]))
            )
        if rng.random() < 0.15:
            pushes.append(vid(SIDE, t + period / 4))
        for j in range(rng.choice([0, 1, 2, 3])):
            pushes.append(num(t + j * period / 3, rng.random(), ("clock_mapping", rng.choice([1, 1, 1, 2]))))
    # Per-source time order must hold; arrival order across sources is shuffled a little.
    by_source = {}
    for p in pushes:
        by_source.setdefault(p.source, []).append(p)
    for items in by_source.values():
        items.sort(key=lambda p: p.capture_time)
    out = []
    pending = [list(v) for v in by_source.values()]
    while any(pending):
        out.append(rng.choice([q for q in pending if q]).pop(0))
    return out


@pytest.mark.parametrize("seed", range(60))
def test_optimised_search_and_byte_total_match_the_reference_implementation(seed):
    rng = random.Random(seed)
    pushes = _random_pushes(rng)
    size = rng.choice([4, 12, 64])
    kwargs = dict(
        max_seconds=rng.choice([0.2, 2.0]),
        max_samples=rng.choice([6, 512]),
        max_image_bytes=rng.choice([40, 100, 1 << 20]) * size,
    )
    new = Aligner(REF, 30.0, [SIDE], [TRK], **kwargs)
    ref = _Reference(REF, 30.0, [SIDE], [TRK], **kwargs)
    for sample in pushes:
        sample = dataclasses.replace(sample, image=_Image(size)) if isinstance(sample, VideoSample) else sample
        out = []
        for aligner in (new, ref):
            try:
                out.append(("rows", [_row_key(r) for r in aligner.push(sample)]))
            except AlignmentError as error:
                out.append(("error", error.code, error.source, error.time, error.reason))
        assert out[0] == out[1]
        assert _ledger_key(new) == _ledger_key(ref) and new.held() == ref.held()
        if out[0][0] == "error":
            return
        assert new._held_bytes() == sum(
            s.image.nbytes for st in (new._ref, *new._views.values()) for _, s in st.items
        )
    outs = []
    for aligner in (new, ref):
        try:
            outs.append(("rows", [_row_key(r) for r in aligner.finish()]))
        except AlignmentError as error:
            outs.append(("error", error.code, error.source, error.time))
    assert outs[0] == outs[1]
    assert _ledger_key(new) == _ledger_key(ref)
    assert new._held_bytes() == 0


def test_a_push_inspects_a_bounded_number_of_entries_while_one_source_lags():
    backlog = 200
    aligner = with_view(max_seconds=1e6, max_samples=10_000, max_image_bytes=1 << 40)
    for stream in aligner._all():
        stream.items = _Counting(stream.items)
    for k in range(backlog):
        aligner.push(vid(SIDE, k / 30))
    _Counting.scanned = 0
    _Image.reads = 0
    worst = 0
    for k in range(backlog - 2):
        before = _Counting.scanned
        rows = aligner.push(VideoSample(REF, _Image(4), PixelFormat.RGB8, k / 30, k / 30))
        assert len(rows) == 1
        worst = max(worst, _Counting.scanned - before)
    assert worst <= 3  # not the ~backlog entries the full scan visited
    assert _Image.reads <= 3 * backlog  # a size is read on enqueue, selection and retirement, not per push


def test_the_old_search_would_have_scanned_the_whole_backlog():
    backlog = 200
    aligner = _Reference(REF, 30.0, [SIDE], [], max_seconds=1e6, max_samples=10_000, max_image_bytes=1 << 40)
    for stream in aligner._all():
        stream.items = _Counting(stream.items)
    for k in range(backlog):
        aligner.push(vid(SIDE, k / 30))
    _Counting.scanned = 0
    aligner.push(vid(REF, 0.0))
    assert _Counting.scanned >= backlog - 1
