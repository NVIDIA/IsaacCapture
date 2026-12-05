# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stop request a signal sets, and the last resort when shutdown
itself hangs.

A normal stop is the pipeline's job (pipeline/pipeline.py). The watchdog
covers what that cannot: a native call that never returns, in a stage or
in the display session's teardown on the main thread, which leaves a
process that ignores Ctrl-C until it is killed.

Once armed, if the process is still alive after the deadline, the watchdog
prints every thread's stack to stderr and exits non-zero.
"""

from __future__ import annotations

import faulthandler
import logging
import time

log = logging.getLogger("isaaccapture.televiz.pipeline.lifecycle")

#: How long StopFlag.wait() sleeps between looks at the flag.
_POLL_S = 0.01


class StopFlag:
    """A stop request that a signal handler may set.

    It stands in for a ``threading.Event`` as a pipeline's ``stop_event``.
    An Event's set() takes a lock that wait() holds for an instant on
    every call, so a handler that runs in the waiting thread at that
    instant never returns. This takes no lock.
    """

    def __init__(self) -> None:
        self._set = False

    def set(self) -> None:
        self._set = True

    def is_set(self) -> bool:
        return self._set

    def wait(self, timeout: float) -> bool:
        """Pause for ``timeout`` seconds, or until set. True when set."""
        deadline = time.monotonic() + timeout
        while not self._set:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            time.sleep(min(remaining, _POLL_S))
        return self._set


class ShutdownWatchdog:
    """Arm when shutdown begins; cancel when it has finished.

    The timer is C-level (``faulthandler``): it fires even while a thread
    holds the GIL inside a native call, which a Python timer cannot.
    """

    def __init__(self, timeout_s: float) -> None:
        self.timeout_s = float(timeout_s)
        self.armed = False

    def arm(self) -> None:
        if self.armed:
            return
        log.info("shutting down (hard deadline %.1f s)", self.timeout_s)
        faulthandler.dump_traceback_later(self.timeout_s, exit=True)
        self.armed = True

    def cancel(self) -> None:
        if self.armed:
            faulthandler.cancel_dump_traceback_later()
            self.armed = False
