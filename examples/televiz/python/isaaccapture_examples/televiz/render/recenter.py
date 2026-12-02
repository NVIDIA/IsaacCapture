# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RecenterCoordinator: the one registry of every recenter trigger.

Everything that can re-seat the view (render/viewpoint.py) is named here,
so this file answers "what can recenter, and when". A recenter reaches a
Viewpoint by one of three routes:

* Automatic and shared: :meth:`request` bumps a generation counter, and
  every Viewpoint recenters once when it sees the counter change. The
  headset-jump and drift detectors use it, and the view controls when the
  stabilization goes back on.
* The operator's: the controller and the space key post a RECENTER
  action (pipeline/actions.py), which every Viewpoint reads once and
  reports here through :meth:`note`.
* One Viewpoint's own: the recenter onto the first tracked pose, which
  it reports through :meth:`note` as well.

The counters answer "why did the view just move?" (``stats_line()``).
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from enum import Enum
from typing import Optional, Tuple

log = logging.getLogger("isaaccapture.televiz.render.recenter")


class RecenterSource(Enum):
    """Every known recenter trigger. Values are the log/stat labels."""

    # Once, onto the first tracked camera pose
    # (viewpoint.recenter_on_first_pose).
    FIRST_POSE = "first-pose"
    # The operator's, which arrive as RECENTER actions: the controller
    # button bound to recenter, pressed while holding;
    CHORD = "chord"
    # space on the run terminal;
    TTY_KEY = "tty-key"
    # space in the desktop window (display.mode window).
    WINDOW_KEY = "window-key"
    # The headset recentered its own origin (viewpoint.auto_relatch).
    CLIENT_JUMP = "client-jump"
    # The head stayed far from its anchor
    # (viewpoint.auto_recenter_threshold_m).
    DRIFT = "drift"
    # The operator switched the stabilization back on
    # (render/view_controls.py).
    STABILIZATION = "stabilization"
    # A caller of request_recenter() that did not name itself.
    EXTERNAL = "external"


class RecenterCoordinator:
    """Owns the shared recenter generation and the per-source counters.

    ``request`` takes no lock. The generation is a plain int increment;
    the counters tolerate a lost race, because they are diagnostics.
    Readers poll :attr:`generation` and compare it with the value they
    last saw.
    """

    def __init__(self) -> None:
        self._generation = 0
        self._counts: Counter = Counter()
        self._last: Optional[Tuple[RecenterSource, str]] = None
        # Monotonic time of the last trigger of any kind.
        self._last_t: float = float("-inf")

    @property
    def generation(self) -> int:
        return self._generation

    def request(self, source: RecenterSource, reason: str = "") -> None:
        """Ask every Viewpoint to recenter. Safe from any thread."""
        self._generation += 1
        self._counts[source] += 1
        self._last = (source, reason)
        self._last_t = time.monotonic()
        log.info(
            "viewpoint: recenter[%s]%s",
            source.value,
            f" — {reason}" if reason else "",
        )

    def note(self, source: RecenterSource, reason: str = "") -> None:
        """Record a recenter that did not come through :meth:`request`:
        the log line and the counters only."""
        self._counts[source] += 1
        self._last = (source, reason)
        self._last_t = time.monotonic()
        log.info(
            "viewpoint: recenter[%s]%s",
            source.value,
            f" — {reason}" if reason else "",
        )

    @property
    def seconds_since_last(self) -> float:
        """Monotonic seconds since the last trigger (inf before the first)."""
        return time.monotonic() - self._last_t

    def stats_line(self) -> Optional[str]:
        """One line counting the triggers so far; None before the first."""
        if not self._counts:
            return None
        census = ", ".join(f"{src.value}={n}" for src, n in self._counts.most_common())
        last = self._last[0].value if self._last else "-"
        return f"recenter triggers: {census} (last: {last})"


#: The process-wide instance.
COORDINATOR = RecenterCoordinator()
