# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bounded alignment of independent camera and tracker streams into observation rows.

One exposure of the reference view makes one row, in capture order. A secondary view contributes the nearest
unused exposure within half a reference period (ties go to the earlier one); a numeric stream contributes an exact
sample or the nearest bracketing pair of one continuity segment. Nothing is extrapolated, reused or bridged over a
break, and a row that cannot be resolved raises :class:`AlignmentError` naming the source, time and reason.

The aligner never touches disk. Everything it holds is bounded: samples that can no longer be matched are dropped
(and counted as unused), and the lookahead per stream and in total is capped.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from .models import NumericSample, VideoSample

#: A tracker bracket wider than this is never interpolated.
MAX_BRACKET_S = 0.25
_EPS = 1e-9

S = TypeVar("S", NumericSample, VideoSample)


class AlignmentError(RuntimeError):
    """A row cannot be resolved, or a bound was exceeded. Carries what failed so a finding can name it."""

    def __init__(self, code: str, source: str, time: float | None, reason: str) -> None:
        """Record the stable ``code``, the ``source`` and corrected ``time`` involved, and the ``reason``."""
        super().__init__(f"{code}: {source}" + ("" if time is None else f" at {time:.6f}s") + f": {reason}")
        self.code, self.source, self.time, self.reason = code, source, time, reason


@dataclass(frozen=True)
class Bracket:
    """The samples a numeric stream contributes to a row: ``before`` alone when exact, else the pair and weight."""

    before: NumericSample
    after: NumericSample | None
    weight: float

    @property
    def exact(self) -> bool:
        """True when one sample sits at the row time and nothing is interpolated."""
        return self.after is None


@dataclass(frozen=True)
class Row:
    """One resolved observation row; ``time`` is seconds since the first reference exposure."""

    index: int
    time: float
    reference: VideoSample
    views: Mapping[str, VideoSample]
    numeric: Mapping[str, Bracket]


@dataclass
class Ledger:
    """Per-source accounting: every consumed sample is selected, unused or still held."""

    consumed: int = 0
    selected: int = 0
    unused: int = 0

    @property
    def held(self) -> int:
        """Samples consumed but neither selected nor discarded yet."""
        return self.consumed - self.selected - self.unused


class _Stream(Generic[S]):
    """The held samples of one source, in corrected-time order."""

    def __init__(self, name: str, offset: float, *, strict: bool = False) -> None:
        self.name = name
        self.offset = offset
        # A strict stream refuses two samples at one corrected time (the reference: one exposure, one row).
        self.strict = strict
        self.items: deque[tuple[float, S]] = deque()
        self.ended = False
        self.last = -math.inf
        self.ledger = Ledger()

    def add(self, sample: S) -> None:
        t = sample.capture_time + self.offset
        if not math.isfinite(t):
            raise AlignmentError("align.time", self.name, None, "capture time is not finite")
        if t < self.last - _EPS:
            raise AlignmentError("align.order", self.name, t, "capture times go backwards")
        if self.strict and t <= self.last + _EPS:
            raise AlignmentError("align.duplicate", self.name, t, "two exposures share one capture time")
        self.last = t
        self.items.append((t, sample))
        self.ledger.consumed += 1


class Aligner:
    """Turns admission-ordered samples of several sources into resolved rows.

    ``reference`` is the view whose exposures define the rows, at ``reference_rate`` Hz. ``views`` are the other
    required cameras and ``numeric`` the required tracker sources. ``offsets`` holds the session's per-source clock
    corrections in seconds, applied once to each capture time before any matching.
    """

    def __init__(
        self,
        reference: str,
        reference_rate: float,
        views: Sequence[str],
        numeric: Sequence[str],
        *,
        offsets: Mapping[str, float] | None = None,
        max_samples: int = 512,
        max_seconds: float = 2.0,
        max_image_bytes: int = 512 << 20,
    ) -> None:
        """Declare the sources: the other required cameras and the required tracker sources."""
        if not (math.isfinite(reference_rate) and reference_rate > 0):
            raise ValueError("reference_rate must be a positive number")
        offsets = offsets or {}
        self.reference = reference
        self.tolerance = 0.5 / reference_rate
        self.max_samples = max_samples
        self.max_seconds = max_seconds
        self.max_image_bytes = max_image_bytes
        self._ref: _Stream[VideoSample] = _Stream(reference, offsets.get(reference, 0.0), strict=True)
        self._views = {v: _Stream[VideoSample](v, offsets.get(v, 0.0)) for v in views}
        self._num = {n: _Stream[NumericSample](n, offsets.get(n, 0.0)) for n in numeric}
        self._origin: float | None = None
        self._next = 0
        self._used: dict[str, set[int]] = {n: set() for n in self._num}

    # -- input ------------------------------------------------------------------------------------------------
    def push(self, sample: VideoSample | NumericSample) -> list[Row]:
        """Consume one sample; the rows that became resolvable, in order."""
        stream = self._stream(sample.source)
        stream.add(sample)  # type: ignore[arg-type]
        if stream is self._ref and self._origin is None:
            self._origin = stream.items[0][0]
        self._enforce_bounds()
        return self._drain(final=False)

    def end(self, source: str) -> list[Row]:
        """Mark ``source`` finished so rows that waited for it can resolve or fail."""
        self._stream(source).ended = True
        return self._drain(final=False)

    def finish(self) -> list[Row]:
        """No more samples at all: resolve what can be, and fail any row that still cannot."""
        for stream in self._all():
            stream.ended = True
        rows = self._drain(final=True)
        self._flush_remaining()
        return rows

    # -- accounting -------------------------------------------------------------------------------------------
    def ledger(self) -> dict[str, Ledger]:
        """Per-source accounting, for the seal-time reconciliation."""
        return {s.name: s.ledger for s in self._all()}

    def held(self) -> int:
        """Samples currently held across every stream."""
        return sum(len(s.items) for s in self._all())

    # -- internals --------------------------------------------------------------------------------------------
    def _all(self) -> list[_Stream]:
        return [self._ref, *self._views.values(), *self._num.values()]

    def _stream(self, source: str) -> _Stream:
        if source == self.reference:
            return self._ref
        if source in self._views:
            return self._views[source]
        if source in self._num:
            return self._num[source]
        raise AlignmentError("align.source", source, None, "not a source of this take")

    def _enforce_bounds(self) -> None:
        """Fail, naming the source, when a stream holds too many samples, too long a span or too many bytes."""
        for stream in self._all():
            if len(stream.items) > 1 and stream.items[-1][0] - stream.items[0][0] > self.max_seconds:
                raise AlignmentError(
                    "align.bound", stream.name, None, f"samples wait more than {self.max_seconds} s for a match"
                )
        held = sum(sample.image.nbytes for s in [self._ref, *self._views.values()] for _, sample in s.items)
        if held > self.max_image_bytes:
            raise AlignmentError(
                "align.bound", self._ref.name, None, f"more than {self.max_image_bytes} bytes of images wait"
            )
        if self.held() > self.max_samples:
            raise AlignmentError(
                "align.bound",
                self._busiest().name,
                None,
                f"more than {self.max_samples} samples are waiting to be matched; a source has stalled",
            )

    def _busiest(self) -> _Stream:
        return max(self._all(), key=lambda s: len(s.items))

    def _drain(self, *, final: bool) -> list[Row]:
        rows: list[Row] = []
        while self._ref.items:
            t_abs, ref = self._ref.items[0]
            t = t_abs - (self._origin or 0.0)
            chosen = self._resolve(t_abs, final)
            if chosen is None:
                break
            views, numeric = chosen
            self._ref.items.popleft()
            self._ref.ledger.selected += 1
            rows.append(Row(self._next, t, ref, views, numeric))
            self._next += 1
        self._discard_stale()
        return rows

    def _resolve(self, t: float, final: bool) -> tuple[dict[str, VideoSample], dict[str, Bracket]] | None:
        """The contributions for a row at absolute time ``t``, or None to wait. Raises when it cannot resolve."""
        picks: dict[str, int] = {}
        for name, stream in self._views.items():
            pick = self._nearest_unused(stream, t)
            if pick is _WAIT:
                if final or stream.ended:
                    raise AlignmentError(
                        "align.view", name, t - (self._origin or 0.0), "no exposure within tolerance"
                    )
                return None
            if pick is None:
                raise AlignmentError("align.view", name, t - (self._origin or 0.0), "no exposure within tolerance")
            picks[name] = pick  # type: ignore[assignment]
        brackets: dict[str, Bracket] = {}
        for name, stream in self._num.items():
            found = self._bracket(stream, t)
            if found is _WAIT:
                if final or stream.ended:
                    raise AlignmentError("align.tracking", name, t - (self._origin or 0.0), "no bracketing sample")
                return None
            if found is None:
                raise AlignmentError(
                    "align.tracking", name, t - (self._origin or 0.0), "no bracketing sample within the gap limit"
                )
            brackets[name] = found  # type: ignore[assignment]
        for name, bracket in brackets.items():
            for sample in (bracket.before, bracket.after):
                if sample is not None and id(sample) not in self._used[name]:
                    self._used[name].add(id(sample))
                    self._num[name].ledger.selected += 1
        views = {}
        for name, index in picks.items():
            stream = self._views[name]
            _, sample = stream.items[index]
            views[name] = sample
            del stream.items[index]
            stream.ledger.selected += 1
        return views, brackets

    def _nearest_unused(self, stream: _Stream, t: float):
        """Index of the nearest held exposure within tolerance, ``None`` if none can be, or ``_WAIT``."""
        best, best_d = None, math.inf
        for i, (ts, _) in enumerate(stream.items):
            d = abs(ts - t)
            if d < best_d - _EPS and d <= self.tolerance + _EPS:
                best, best_d = i, d
        # Undecided until the stream has passed the upper boundary, or ended.
        if not stream.ended and stream.last < t + self.tolerance - _EPS:
            return _WAIT
        return best

    def _bracket(self, stream: _Stream, t: float):
        """The exact sample or the bracketing pair of one continuity segment; ``None`` or ``_WAIT`` as above."""
        before = after = None
        for ts, sample in stream.items:
            if abs(ts - t) <= _EPS:
                return Bracket(sample, None, 0.0)
            if ts < t:
                before = (ts, sample)
            elif after is None:
                after = (ts, sample)
        if after is None:
            return None if stream.ended else _WAIT
        if before is None:
            return None
        (t0, a), (t1, b) = before, after
        # Unknown continuity on either side is no evidence of one segment, so it is never interpolated across.
        if t1 - t0 > MAX_BRACKET_S + _EPS or a.continuity is None or a.continuity != b.continuity:
            return None
        return Bracket(a, b, (t - t0) / (t1 - t0))

    def _flush_remaining(self) -> None:
        """After the last sample, count what a stream still holds so ``held`` is zero and the ledger exact."""
        for name, stream in self._num.items():
            while stream.items:
                _, gone = stream.items.popleft()
                if id(gone) in self._used[name]:
                    self._used[name].discard(id(gone))
                else:
                    stream.ledger.unused += 1
        for stream in [self._ref, *self._views.values()]:
            stream.ledger.unused += len(stream.items)
            stream.items.clear()

    def _discard_stale(self) -> None:
        """Drop samples no pending row can still use, counting them as unused."""
        if not self._ref.items:
            horizon = math.inf if all(s.ended for s in self._all()) else None
        else:
            horizon = self._ref.items[0][0]
        for name, stream in self._views.items():
            if horizon is None:
                continue
            while stream.items and stream.items[0][0] < horizon - self.tolerance - _EPS:
                stream.items.popleft()
                stream.ledger.unused += 1
        for name, stream in self._num.items():
            if horizon is None:
                continue
            # Keep the last sample at or before the horizon: it is the lower end of the next bracket.
            while len(stream.items) > 1 and stream.items[1][0] <= horizon + _EPS:
                _, gone = stream.items.popleft()
                if id(gone) in self._used[name]:
                    self._used[name].discard(id(gone))
                else:
                    stream.ledger.unused += 1


_WAIT = object()
