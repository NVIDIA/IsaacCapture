# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-stage rate and latency accounting.

Each stage records one sample per completed step into a fixed ring, and
:meth:`StageStats.summary` derives the rate and the step latency over the
samples kept. It is cheap enough to stay on.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class StatsSummary:
    name: str
    samples: int
    rate_hz: float
    step_ms_mean: float
    step_ms_p95: float
    last_timestamp_ns: Optional[int]
    #: Processing time, from the input being in hand to the end of the
    #: step. The rest of the step was spent waiting on inputs or pacing.
    work_ms_mean: float = 0.0
    work_ms_p95: float = 0.0
    #: Frame age when the step completed: the latency accumulated up to
    #: and including this stage. On the view stage's line it is the
    #: end-to-end number.
    age_ms_mean: float = 0.0
    age_ms_p95: float = 0.0
    age_samples: int = 0  # samples whose age is on this machine's clock

    def format(self) -> str:
        wait = max(0.0, self.step_ms_mean - self.work_ms_mean)
        if self.age_ms_mean < 0.0:
            age = "age      - (no host anchor)"
        else:
            age = f"age {self.age_ms_mean:6.1f} ms (p95 {self.age_ms_p95:6.1f})"
        n = (
            f"n={self.samples}"
            if self.age_samples in (0, self.samples)
            else f"n={self.samples}(age {self.age_samples})"
        )
        return (
            f"{self.name:<16} {self.rate_hz:7.2f} Hz  "
            f"work {self.work_ms_mean:6.2f} ms (p95 {self.work_ms_p95:6.2f})  "
            f"wait {wait:6.2f} ms  {age}  {n}"
        )


class StageStats:
    """Fixed-size ring of (t_in, t_out, payload timestamp) samples."""

    def __init__(self, name: str, capacity: int = 256) -> None:
        self.name = name
        self._capacity = capacity
        self._lock = threading.Lock()
        self._t_in: List[float] = []
        self._t_out: List[float] = []
        self._t_work: List[float] = []  # work start (== t_in when unmarked)
        self._payload_ts: List[Optional[int]] = []
        self._host_ns: List[Optional[int]] = []  # host receipt (age anchor)
        self._next = 0
        self._count = 0

    def record(
        self,
        t_in: float,
        t_out: float,
        payload_timestamp_ns: Optional[int] = None,
        t_work: Optional[float] = None,
        host_recv_ns: Optional[int] = None,
    ) -> None:
        tw = t_work if t_work is not None else t_in
        with self._lock:
            if self._count < self._capacity:
                self._t_in.append(t_in)
                self._t_out.append(t_out)
                self._t_work.append(tw)
                self._payload_ts.append(payload_timestamp_ns)
                self._host_ns.append(host_recv_ns)
                self._count += 1
            else:
                self._t_in[self._next] = t_in
                self._t_out[self._next] = t_out
                self._t_work[self._next] = tw
                self._payload_ts[self._next] = payload_timestamp_ns
                self._host_ns[self._next] = host_recv_ns
            self._next = (self._next + 1) % self._capacity

    def summary(self) -> StatsSummary:
        with self._lock:
            n = self._count
            if n == 0:
                return StatsSummary(self.name, 0, 0.0, 0.0, 0.0, None)
            t_in = list(self._t_in)
            t_out = list(self._t_out)
            t_work = list(self._t_work)
            payload_ts = list(self._payload_ts)
            host_ns = list(self._host_ns)
            newest = (self._next - 1) % n
            last_ts = self._payload_ts[newest]

        steps_ms = sorted((o - i) * 1e3 for i, o in zip(t_in, t_out))
        works_ms = sorted((o - w) * 1e3 for w, o in zip(t_work, t_out))
        # The age is measured from when this machine received the frame
        # (host_recv_ns), else from the frame's own timestamp, which is on
        # this machine's clock for some sources only. An age over 60 s is a
        # clock mismatch and is dropped.
        ages_ms = sorted(
            a
            for o, ts, h in zip(t_out, payload_ts, host_ns)
            for anchor in [h if h is not None else ts]
            if anchor is not None
            for a in [(o - anchor * 1e-9) * 1e3]
            if 0.0 <= a < 60_000.0
        )
        na = len(ages_ms)  # may be below n: only valid ages count
        mean_ms = sum(steps_ms) / n
        p95_ms = steps_ms[min(n - 1, math.ceil(0.95 * n) - 1)]
        wmean_ms = sum(works_ms) / n
        wp95_ms = works_ms[min(n - 1, math.ceil(0.95 * n) - 1)]
        if na:
            amean_ms = sum(ages_ms) / na
            ap95_ms = ages_ms[min(na - 1, math.ceil(0.95 * na) - 1)]
        else:
            amean_ms = ap95_ms = -1.0  # no valid age in the window
        span = max(t_out) - min(t_out)
        rate = (n - 1) / span if n > 1 and span > 0 else 0.0
        return StatsSummary(
            self.name,
            n,
            rate,
            mean_ms,
            p95_ms,
            last_ts,
            wmean_ms,
            wp95_ms,
            amean_ms,
            ap95_ms,
            na,
        )


def format_report(stats: List[StageStats], clock: Optional[float] = None) -> str:
    """One report block covering all stages."""
    now = clock if clock is not None else time.monotonic()
    lines = [f"--- pipeline stats @ monotonic {now:.1f}s ---"]
    lines += [s.summary().format() for s in stats]
    return "\n".join(lines)
