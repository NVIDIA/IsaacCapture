# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Terminal progress for a run. Only the coordinator ever draws; workers never touch the terminal or the log.

On a terminal the status redraws in place. When output is redirected it prints timestamped lines at a fixed
interval and once at the end, with the same counts, so a log file shows how far the run got.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TextIO


@dataclass
class Counts:
    """What the display shows; the denominators are fixed once the plan is known."""

    episodes_total: int = 0
    episodes_settled: int = 0
    jobs_total: int = 0
    outcomes: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(("produced", "reused", "unavailable", "failed"), 0)
    )
    active: list[str] = field(default_factory=list)

    @property
    def jobs_settled(self) -> int:
        """Jobs that reached a terminal outcome, whatever it was; a retry is not counted twice."""
        return sum(self.outcomes.values())


class Progress:
    """Draws scan and run progress to one stream."""

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        interval: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Write to ``stream`` (stderr by default); ``interval`` spaces the lines of a redirected stream."""
        self.stream = stream if stream is not None else sys.stderr
        self.tty = self.stream.isatty()
        self.interval = interval
        self._clock = clock
        self._last = float("-inf")
        self._open_line = False

    def _line(self, text: str, *, final: bool) -> None:
        """Print one status line: in place on a terminal, as a stamped line otherwise."""
        if self.tty:
            self.stream.write("\r\x1b[2K" + text + ("\n" if final else ""))
            self._open_line = not final
        else:
            self.stream.write(time.strftime("%H:%M:%S ") + text + "\n")
        self.stream.flush()

    def scan(self, folders: int, episodes: int, *, final: bool = False) -> None:
        """Report scan progress; throttled so a large tree does not flood a log."""
        now = self._clock()
        if not final and now - self._last < (0.1 if self.tty else self.interval):
            return
        self._last = now
        self._line(f"Scanning  {folders} folders visited  {episodes} episodes found", final=final)

    def run(self, counts: Counts, *, final: bool = False) -> None:
        """Report run progress with the fixed episode and job denominators and the separate outcome counts."""
        now = self._clock()
        if not final and now - self._last < (0.1 if self.tty else self.interval):
            return
        self._last = now
        total = max(counts.episodes_total, 1)
        filled = int(20 * counts.episodes_settled / total)
        bar = "#" * filled + "-" * (20 - filled)
        outcomes = " · ".join(f"{n} {name}" for name, n in counts.outcomes.items())
        active = f"  active: {', '.join(counts.active[:3])}" if counts.active and not final else ""
        self._line(
            f"Processing [{bar}] {counts.episodes_settled}/{counts.episodes_total} episodes  "
            f"{counts.jobs_settled}/{counts.jobs_total} jobs settled  ({outcomes}){active}",
            final=final,
        )

    def message(self, text: str) -> None:
        """Print a warning or note on its own line without leaving a half-drawn status line behind."""
        if self._open_line:
            self.stream.write("\n")
            self._open_line = False
        self.stream.write(text + "\n")
        self.stream.flush()
