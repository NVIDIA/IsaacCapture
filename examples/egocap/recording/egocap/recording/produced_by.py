# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a recorded session says of the software that recorded it.

A session's ``config.yaml`` holds, under ``produced_by``, the software's name and version and, when the
software runs from a git checkout, the commit it runs from and whether that checkout's tracked files were
changed. Software that runs installed, with no checkout around it, states no revision: none is guessed.

git is asked on a thread of its own, started before a session is opened (:func:`resolve_early`). Opening a
session only reads what that thread found, and a session opened before it is done states no revision.

The record names no machine, account or path. A session from before the record existed has none, and
:func:`read` gives None throughout for it.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from egocap.calibration.provenance import SOFTWARE, software_version

logger = logging.getLogger("isaaccapture.egocap.produced_by")

#: The key of the record in a session's ``config.yaml``.
PRODUCED_BY_KEY = "produced_by"
#: The time all of the questions asked of git may take together; no revision is stated past it.
GIT_BUDGET_S = 3.0
#: A commit id as git prints it in full (SHA-1 or SHA-256).
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}", re.ASCII)

#: The record once git has answered, and the thread that asks. Both are set once in the life of a process.
_resolved: dict[str, Any] | None = None
_resolving: threading.Thread | None = None
_resolve_lock = threading.Lock()
_start_lock = threading.Lock()


def _git_environment() -> dict[str, str]:
    """The environment git is asked in: this process's, without any of git's own variables.

    ``GIT_DIR``, ``GIT_WORK_TREE``, ``GIT_INDEX_FILE`` and their like, which git sets for the hooks it runs,
    name a repository other than the one the directory asked about lies in.
    """
    environment = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    # A question must not take the index lock from someone working in the checkout, nor wait for a prompt.
    return {**environment, "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"}


def _git(directory: Path, deadline: float, *arguments: str) -> str | None:
    """What git prints for ``arguments`` asked in ``directory``; None when git is missing, fails, or is not
    done by ``deadline`` (a ``time.monotonic`` value)."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    try:
        done = subprocess.run(  # noqa: S603 - fixed arguments, no shell
            ["git", "-C", str(directory), *arguments],  # noqa: S607 - the git on the path is the checkout's own
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=remaining,
            env=_git_environment(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return done.stdout if done.returncode == 0 else None


def source_revision(source_file: Path, budget_s: float = GIT_BUDGET_S) -> dict[str, Any]:
    """The commit ``source_file`` runs from and whether its checkout was changed: ``{"revision", "modified"}``.

    ``revision`` is the full commit id, or None when the file is not a tracked file of a git checkout (installed
    software, an ignored environment inside some other checkout) or git is missing, refuses (a checkout owned
    by another user, for one) or could not say in time. ``modified`` is
    True when a tracked file of the checkout differs from that commit, False when none does, and None when
    there is no revision, git could not say, or the checkout moved to another commit while it was asked.
    Files git does not track are not looked at.
    """
    absent: dict[str, Any] = {"revision": None, "modified": None}
    deadline = time.monotonic() + budget_s
    directory = source_file.parent
    # A file git does not track belongs to no commit, whatever checkout its directory happens to lie in.
    if _git(directory, deadline, "ls-files", "--error-unmatch", "--", source_file.name) is None:
        return absent
    head = ("rev-parse", "--verify", "HEAD")
    commit = (_git(directory, deadline, *head) or "").strip()
    if not _COMMIT.fullmatch(commit):
        return absent
    changed = _git(directory, deadline, "status", "--porcelain", "--untracked-files=no")
    # The changes were read against whatever commit was checked out by then: they are this commit's only
    # when it still is, and a clean answer about another commit says nothing of this one.
    if changed is None or (_git(directory, deadline, *head) or "").strip() != commit:
        return {"revision": commit, "modified": None}
    return {"revision": commit, "modified": bool(changed.strip())}


def produced_by() -> dict[str, Any]:
    """The record of this running software, asked of git once in the life of the process; waits for git.

    The answer is that of the first call, so a checkout changed under a running process is not seen. Not for
    a thread that must not wait: see :func:`resolve_early` and :func:`stamp`.
    """
    global _resolved
    # One caller asks git; any other waits for that answer and takes it.
    with _resolve_lock:
        if _resolved is None:
            record = {"software": SOFTWARE, "version": software_version(), **source_revision(Path(__file__))}
            logger.info(
                "sessions are recorded as made by %s %s, revision %s%s",
                record["software"],
                record["version"],
                record["revision"] or "absent",
                " (modified)" if record["modified"] else "",
            )
            _resolved = record
        return _resolved


def resolve_early() -> None:
    """Start asking git on a thread of its own, once in the life of the process, and return at once.

    Called where a recorder is made, well before its first session opens, so that opening one finds the answer.
    """
    global _resolving
    with _start_lock:
        if _resolving is None:
            # A daemon: a process that ends does not wait for git.
            _resolving = threading.Thread(target=produced_by, name="produced-by", daemon=True)
            _resolving.start()


def stamp(config: dict[str, Any]) -> None:
    """State this running software in a new session's ``config``, in place, beside its own keys.

    Never asks git and never waits for it: this runs where a take is being started. A session opened before
    git has answered states the software and its version with no revision.
    """
    resolve_early()
    record = _resolved
    if record is None:
        logger.warning("git has not said which revision this is yet: the session states the version only")
        record = {"software": SOFTWARE, "version": software_version(), "revision": None, "modified": None}
    # A copy: the kept record must not be changed through a configuration someone edits later.
    config[PRODUCED_BY_KEY] = dict(record)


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
