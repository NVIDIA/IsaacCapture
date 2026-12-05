# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Persistent per-session failure log for egocap recordings.

One JSON object per line (JSONL) in ``<session_root>/errors.jsonl`` for every take a check refused, so
operators have a single tail-able, greppable record of what went wrong. Each line looks like::

    {"ts": "2026-06-26T14:33:01.123456-07:00", "episode_id": 7, "kind": "data_check",
     "reasons": ["tracker/pose: no motion for 2.00s ..."], "verdict": "quarantined"}

The recording service writes two kinds: ``live_abort`` (the take was interrupted while it was recorded) and
``data_check`` (the checks after the take flagged, quarantined or rejected it). Writing is best-effort and
never raises into the recording loop.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional, Union

logger = logging.getLogger("isaaccapture.egocap.episode_error_log")

ERROR_LOG_FILENAME = "errors.jsonl"


def _last_record(path: Path, episode_id: int) -> Optional[dict[str, Any]]:
    """The newest record the log holds for ``episode_id``; lines that are not records are passed over."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    last = None
    for line in lines:
        # A line cut short by a crash must not hide the records around it.
        try:
            record = json.loads(line)
        except ValueError:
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
) -> None:
    """Append one episode-failure record to ``<session_root>/errors.jsonl``.

    A record that repeats the episode's newest one (same kind, reasons and verdict) is not written again,
    so a take judged once has one line however often its finishing is resumed.

    Args:
        session_root: Recording session directory the log lives under.
        episode_id: Failing episode's index in the session (``None`` if not yet assigned).
        kind: ``live_abort`` | ``data_check``.
        reasons: Human-readable failure reasons.
        verdict: What became of the take (``flagged``, ``quarantined``, ...), when the caller knows.
    """
    try:
        path = Path(session_root) / ERROR_LOG_FILENAME
        said: dict[str, Any] = {"kind": kind, "reasons": [str(r) for r in reasons]}
        if verdict is not None:
            said["verdict"] = verdict
        # Without an id there is no earlier line to compare with.
        last = _last_record(path, episode_id) if episode_id is not None else None
        if last is not None and {k: v for k, v in last.items() if k not in ("ts", "episode_id")} == said:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": datetime.now().astimezone().isoformat(), "episode_id": episode_id, **said}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except Exception as exc:  # noqa: BLE001 - never let logging break a recording session
        logger.warning("Failed to append episode error log: %s", exc)
