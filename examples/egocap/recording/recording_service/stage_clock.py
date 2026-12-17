# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""How long the named stages of one operation took, for the one log line that says where its time went.

Starting and finishing a take are what an operator waits for. Each is reported in one line with its stages, as a
warning when it took longer than the caller's limit, so a slow station says which stage is slow without a
profiler: the line is in the backend's log.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable, Iterator


class StageClock:
    """Times one operation from its creation and the stages it is told of."""

    def __init__(self, now: Callable[[], float] = time.monotonic) -> None:
        """Start the operation's own time now; ``now`` is a monotonic clock in seconds."""
        self._now = now
        self._began = now()
        self._stages: dict[str, float] = {}

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time the block as stage ``name``, however it ends; a stage entered again adds to its time."""
        began = self._now()
        try:
            yield
        finally:
            self._stages[name] = self._stages.get(name, 0.0) + self._now() - began

    def seconds(self) -> float:
        """How long the operation has taken so far."""
        return self._now() - self._began

    def line(self) -> str:
        """The operation's time, each stage's in the order the stages were first entered, and what is left over:
        the steps between the stages that no stage names."""
        total = self.seconds()
        parts = [f"{name} {seconds * 1e3:.0f} ms" for name, seconds in self._stages.items()]
        if parts:
            parts.append(f"the rest {max(0.0, total - sum(self._stages.values())) * 1e3:.0f} ms")
        return f"{total * 1e3:.0f} ms" + (f" ({', '.join(parts)})" if parts else "")

    def log(self, logger: logging.Logger, slow_after: float, what: str) -> None:
        """Log ``what`` with its times: a warning when it took longer than ``slow_after`` seconds, else info."""
        level = logging.WARNING if self.seconds() > slow_after else logging.INFO
        logger.log(level, "%s took %s", what, self.line())
