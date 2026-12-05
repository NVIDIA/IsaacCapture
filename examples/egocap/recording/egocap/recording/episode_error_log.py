# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Persistent per-session failure log for egocap recordings.

One JSON object per line (JSONL) in ``<session_root>/errors.jsonl`` for every take a check refused, so
operators have a single tail-able, greppable record of what went wrong. Each line looks like::

    {"ts": "2026-06-26T14:33:01.123456-07:00", "episode_id": 7, "episode": "session_a/episode_7",
     "kind": "data_check", "reasons": ["tracker/pose: no motion for 2.00s ..."], "verdict": "quarantined"}

The recording service writes two kinds: ``live_abort`` (the take was interrupted while it was recorded) and
``data_check`` (the checks after the take flagged, quarantined or rejected it). Writing is best-effort and
never raises into the recording loop. See ``recording/README.md`` for what is and is not logged.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional, Union

logger = logging.getLogger("isaaccapture.egocap.episode_error_log")

ERROR_LOG_FILENAME = "errors.jsonl"

#: How much of the log's end is read to find a take's newest record; an older record is not looked for.
_TAIL_BYTES = 1 << 16
#: Never through a link, and never waiting for the other end of a pipe someone put in the log's place.
_OPEN_FLAGS = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
#: What a record says of a take, as opposed to which take and when.
_SAID = ("kind", "reasons", "verdict")


def _open_log(path: Path) -> int:
    """Open the log to read its end and append to it; anything but a regular file is refused."""
    descriptor = os.open(path, _OPEN_FLAGS, 0o644)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise OSError(f"{path.name} is not a regular file")
    return descriptor


def _tail(descriptor: int) -> tuple[str, bool]:
    """The lines at the log's end, within ``_TAIL_BYTES``, and whether the last one was cut short.

    Bytes that are not text do not stop the read.
    """
    size = os.fstat(descriptor).st_size
    start = max(0, size - _TAIL_BYTES)
    os.lseek(descriptor, start, os.SEEK_SET)
    text = os.read(descriptor, size - start).decode("utf-8", errors="replace")
    torn = bool(text) and not text.endswith("\n")
    # Read from the middle of the file, the first line is the end of one: only whole lines are records.
    return (text.partition("\n")[2] if start else text), torn


def _last_record(tail: str, episode_id: int) -> Optional[dict[str, Any]]:
    """The newest record ``tail`` holds for ``episode_id``; lines that are not records are passed over."""
    last = None
    for line in tail.splitlines():
        # A line cut short by a crash, or nested deeper than the parser goes, must not hide the records around it.
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(record, dict) and record.get("episode_id") == episode_id:
            last = record
    return last


def log_episode_errors(
    session_root: Union[str, Path],
    episode_id: Optional[int],
    kind: str,
    reasons: Iterable[str],
    verdict: Optional[str] = None,
    episode: Optional[str] = None,
) -> None:
    """Append one episode-failure record to ``<session_root>/errors.jsonl``.

    A record that repeats the episode's newest one (same kind, reasons and verdict) is not written again,
    so a take judged once has one line however often its finishing is resumed.

    Args:
        session_root: Recording session directory the log lives under.
        episode_id: Failing episode's index in the session (``None`` if not yet assigned).
        kind: ``live_abort`` | ``data_check``.
        reasons: Human-readable failure reasons.
        verdict: What the checks made of the take (``flagged``, ``quarantined``, ...), when the caller knows.
        episode: The recorder's own name for the take, when the caller has one.
    """
    try:
        path = Path(session_root) / ERROR_LOG_FILENAME
        said: dict[str, Any] = {"kind": kind, "reasons": [str(r) for r in reasons]}
        if verdict is not None:
            said["verdict"] = verdict
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = _open_log(path)
        try:
            tail, torn = _tail(descriptor)
            # Without an id there is no earlier line to compare with.
            last = _last_record(tail, episode_id) if episode_id is not None else None
            if last is not None and {k: last[k] for k in _SAID if k in last} == said:
                return
            named = {"episode": episode} if episode is not None else {}
            record = {"ts": datetime.now().astimezone().isoformat(), "episode_id": episode_id, **named, **said}
            # A last line a crash or a full disk cut short is ended first, so the record is a line of its own.
            ended = "\n" if torn else ""
            # One write on a descriptor that appends: two takes logged at once never share a line.
            line = f"{ended}{json.dumps(record)}\n".encode("utf-8")
            written = os.write(descriptor, line)
            # A disk with no room takes part of a line and says so only in the count.
            if written != len(line):
                raise OSError(f"only {written} of {len(line)} bytes of the record were written")
        finally:
            os.close(descriptor)
    except Exception as exc:  # noqa: BLE001 - never let logging break a recording session
        logger.warning("Failed to append episode error log: %s", exc)
