# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Which batches an operator holds back from upload, kept in upload's own files outside every session.

One small private file per held batch under the hidden ``.egocap/held-batches/`` directory of the recording
output, named after the batch's session; nothing is written into a session. There are two readings, and they
are not one: :meth:`BatchHolds.is_held` is what a send goes by (a mark that cannot be looked at counts as
there), :meth:`BatchHolds.is_marked` what a hold is acknowledged by (only a mark that was seen).
"""

from __future__ import annotations

import logging
import os
import stat
from collections.abc import Iterable
from pathlib import Path

from .upload_settings import write_private

logger = logging.getLogger("isaaccapture.egocap.upload_hold")

HOLD_DIR = Path(".egocap") / "held-batches"


class BatchHolds:
    """Reads and writes the marks of the batches that are held back. Any thread may ask or change."""

    def __init__(self, output_root: Path) -> None:
        """The marks live under ``output_root``, beside the sessions and never inside one."""
        self._directory = output_root / HOLD_DIR
        #: The batches whose mark could not be looked at when last asked, each said once in the log.
        self._unread: set[str] = set()

    def unread_among(self, session_ids: Iterable[str]) -> bool:
        """Whether the mark of one of these batches could not be looked at when it was last asked for, so
        that the batch counts as held back unseen. A name asked for once and never again does not count."""
        return not self._unread.isdisjoint(session_ids)

    def is_held(self, session_id: str) -> bool:
        """Whether a batch is held back, by its mark on disk.

        A mark that cannot be looked at is taken for one that is there: a batch nobody can vouch for stays on
        the station, and the page says it is held back. Where the marks' folder is not a folder there is none.
        """
        try:
            os.lstat(self._directory / session_id)
        except (FileNotFoundError, NotADirectoryError):
            self._unread.discard(session_id)
            return False
        except OSError as error:
            if session_id not in self._unread:
                self._unread.add(session_id)
                logger.warning("whether a batch is held back could not be read (%s)", type(error).__name__)
            return True
        self._unread.discard(session_id)
        return True

    def is_marked(self, session_id: str) -> bool:
        """Whether a batch's mark was seen on the disk. Unlike :meth:`is_held`, a mark that cannot be looked
        at is not one that was seen: this is what a hold is acknowledged by, never what a send goes by."""
        try:
            os.lstat(self._directory / session_id)
        except OSError:
            return False
        return True

    def hold(self, session_id: str) -> None:
        """Leave the mark of a held batch, whole and on the disk. Raises ``OSError`` when a step fails, which
        can be after the mark is in place: ask :meth:`is_marked` for whether it is."""
        self._directory.mkdir(mode=stat.S_IRWXU, parents=True, exist_ok=True)
        write_private(self._directory / session_id, "held back\n")
        self._sync()

    def release(self, session_id: str) -> None:
        """Take a batch's mark away. Raises ``OSError`` when a step fails, which can be after the mark is
        gone: ask :meth:`is_held` for what the disk says then."""
        mark = self._directory / session_id
        try:
            os.unlink(mark)
        except (FileNotFoundError, NotADirectoryError):
            # No mark is there, which is what a release asks for.
            return
        except (IsADirectoryError, PermissionError):
            # A folder standing in the mark's place reads as a hold, so it must have a way out too: an empty
            # one is removed. Anything else that refused the unlink refuses this as well, and is raised.
            os.rmdir(mark)
        self._sync()

    def _sync(self) -> None:
        """Have the folder's own change on the disk, so that a power cut does not undo a hold or a release."""
        folder = os.open(self._directory, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)
