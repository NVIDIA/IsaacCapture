# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The sentences the backend writes for why capture cannot be recorded right now.

The readiness check composes them, and the same sentences are the only capture reasons passed on when a take
is interrupted: a reason that reaches the recorder from anywhere else (an error raised inside CaptureServer, a
device's own message) is not one of these and never leaves the log.
"""

from __future__ import annotations

import re

__all__ = [
    "CAPTURE_NOT_RUNNING",
    "NO_CAMERA_SELECTED",
    "TRACKING_NOT_ACCEPTED",
    "TRACKING_STALE",
    "TRACKING_UNSUPPORTED",
    "camera_stale",
    "readiness_sentence",
]

TRACKING_NOT_ACCEPTED = "tracking source not yet accepted"
#: Followed, in the readiness check, by a colon and what the descriptor lacks.
TRACKING_UNSUPPORTED = "tracking descriptor unsupported for recording"
CAPTURE_NOT_RUNNING = "capture is not running"
TRACKING_STALE = "tracking source is stale or has no sample yet"
NO_CAMERA_SELECTED = "no camera selected"

_FIXED = (TRACKING_NOT_ACCEPTED, CAPTURE_NOT_RUNNING, TRACKING_STALE, NO_CAMERA_SELECTED)
#: A stale camera, named as the station file names it: letters, digits and the three marks used in such names.
_CAMERA_STALE = re.compile(r"camera '[A-Za-z0-9_.\-]{1,64}' is stale or has no sample yet")


def camera_stale(name: str) -> str:
    """The sentence for a camera that stopped delivering, or has not delivered yet."""
    return f"camera {name!r} is stale or has no sample yet"


def readiness_sentence(text: str) -> str | None:
    """The readiness sentence that ``text`` begins with, or None when it does not begin with one.

    What follows the sentence is dropped: the recorder appends its own notes to a reason, and an unsupported
    descriptor is followed by detail that is not written for the page.
    """
    for sentence in (*_FIXED, TRACKING_UNSUPPORTED):
        if text.startswith(sentence):
            return sentence
    found = _CAMERA_STALE.match(text)
    return found.group(0) if found else None
