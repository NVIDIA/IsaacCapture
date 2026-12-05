# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a recorded session says of the software that recorded it.

A session's ``config.yaml`` holds, under ``produced_by``, the software's name and version and, when the
software runs from a git checkout, the commit it runs from and whether that checkout's tracked files were
changed. Software that runs installed, with no checkout around it, states no revision: none is guessed.

The record names no machine, account or path. A session from before the record existed has none, and
:func:`read` gives None throughout for it.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

from egocap.calibration.provenance import SOFTWARE, software_version

logger = logging.getLogger("isaaccapture.egocap.produced_by")

#: The key of the record in a session's ``config.yaml``.
PRODUCED_BY_KEY = "produced_by"
#: The time all of the questions asked of git may take together. A session opens without a revision past it.
GIT_BUDGET_S = 3.0
#: A commit id as git prints it in full (SHA-1 or SHA-256).
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}", re.ASCII)


def _git(directory: Path, deadline: float, *arguments: str) -> str | None:
    """What git prints for ``arguments`` asked in ``directory``; None when git is missing, fails, or is not
    done by ``deadline`` (a ``time.monotonic`` value)."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    # A question must not take the index lock from someone working in the checkout, nor wait for a prompt.
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"}
    try:
        done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
            ["git", "-C", str(directory), *arguments],  # noqa: S607 - the git on the path is the checkout's own
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=remaining,
            env=environment,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return done.stdout if done.returncode == 0 else None


def source_revision(source_file: Path, budget_s: float = GIT_BUDGET_S) -> dict[str, Any]:
    """The commit ``source_file`` runs from and whether its checkout was changed: ``{"revision", "modified"}``.

    ``revision`` is the full commit id, or None when the file is not a tracked file of a git checkout (installed
    software, an ignored environment inside some other checkout) or git could not say in time. ``modified`` is
    True when a tracked file of the checkout differs from that commit, False when none does, and None when
    there is no revision or git could not say. Files git does not track are not looked at.
    """
    absent: dict[str, Any] = {"revision": None, "modified": None}
    deadline = time.monotonic() + budget_s
    directory = source_file.parent
    # A file git does not track belongs to no commit, whatever checkout its directory happens to lie in.
    if _git(directory, deadline, "ls-files", "--error-unmatch", "--", source_file.name) is None:
        return absent
    commit = (_git(directory, deadline, "rev-parse", "--verify", "HEAD") or "").strip()
    if not _COMMIT.fullmatch(commit):
        return absent
    changed = _git(directory, deadline, "status", "--porcelain", "--untracked-files=no")
    return {"revision": commit, "modified": None if changed is None else bool(changed.strip())}


@cache
def produced_by() -> dict[str, Any]:
    """The record of this running software, asked of git once in the life of the process.

    The answer is that of the first call, so a checkout changed under a running process is not seen.
    """
    record = {"software": SOFTWARE, "version": software_version(), **source_revision(Path(__file__))}
    logger.info(
        "sessions are recorded as made by %s %s, revision %s%s",
        record["software"],
        record["version"],
        record["revision"] or "absent",
        " (modified)" if record["modified"] else "",
    )
    return record


def stamp(config: dict[str, Any]) -> None:
    """State this running software in a new session's ``config``, in place, beside its own keys."""
    # A copy: the cached record must not be changed through a configuration someone edits later.
    config[PRODUCED_BY_KEY] = dict(produced_by())


def read(config: Any) -> dict[str, Any]:
    """What a session's ``config.yaml`` content states of the software that recorded it, whatever it holds.

    Every field is present: ``software``, ``version`` and ``revision`` as text or None, ``modified`` as True,
    False or None. A session from before the record existed, or a damaged record, gives None throughout.
    """
    record = config.get(PRODUCED_BY_KEY) if isinstance(config, Mapping) else None
    record = record if isinstance(record, Mapping) else {}

    def text(key: str) -> str | None:
        """The value under ``key`` when it is text, else None: a file edited by hand can hold anything."""
        value = record.get(key)
        return value if isinstance(value, str) else None

    modified = record.get("modified")
    return {
        "software": text("software"),
        "version": text("version"),
        "revision": text("revision"),
        "modified": modified if isinstance(modified, bool) else None,
    }
