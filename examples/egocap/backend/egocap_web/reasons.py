# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A reason another program gave, made fit to put in a sentence for the operator.

CaptureServer and the operating system word their failures for a log: several lines, a folder, an address. What
the page shows is one bounded line that names no path. One function does that, for every module that passes
such a reason on.
"""

from __future__ import annotations

import re

#: What stands in for a reason that cannot be shown.
SEE_LOG = "see the capture server's log"
#: The longest a reason quoted from another program is shown.
_MAX_REASON_CHARS = 240
#: A slash between digits is a ratio or a date ("3/4 frames", "2026/12/03"), not a path.
_BETWEEN_DIGITS = re.compile(r"(?<=\d)/(?=\d)")


def quoted(reason: str | None) -> str:
    """A reason CaptureServer gave, made fit to show: one bounded line, and never one that names a path."""
    text = " ".join((reason or "").split())
    # CaptureServer words some failures with the folder or the program they concern. The whole reason is then
    # withheld: a path can hold spaces, so cutting out the word with the slash could leave part of it.
    if not text or "/" in _BETWEEN_DIGITS.sub("", text) or "\\" in text:
        return SEE_LOG
    return text[:_MAX_REASON_CHARS]
