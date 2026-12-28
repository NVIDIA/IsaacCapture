# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What stands in upload's place when it could not start, and the one guarded step that starts it.

The application starts and records whatever becomes of upload. Everything upload needs of its own (the storage
client's library, its settings' place, its saved state, its keychain, a thread) is asked for inside
:func:`started`, and whatever fails there leaves an :class:`UnavailableUpload`, which says so on the page and
refuses every command with a sentence. This module imports none of the modules that can fail that way.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from . import upload_status as status

logger = logging.getLogger("isaaccapture.egocap.upload_unavailable")

# Reasons a command is refused.
NO_SETTINGS = "no_settings"
NO_KEY = "no_key"
NOT_READY = "not_ready"
KEY_NOT_ACCEPTED = "key_not_accepted"
KEYCHAIN_FAILED = "keychain_failed"
UNAVAILABLE = "unavailable"
NO_SUCH_BATCH = "no_such_batch"
#: A hold that could not be written to the recordings disk, and one that could not be removed from it.
HOLD_NOT_NOTED = "hold_not_noted"
HOLD_NOT_CLEARED = "hold_not_cleared"


class UploadRefused(Exception):
    """A command that cannot be carried out now. ``reason`` is one of this module's reasons, worded by the
    routes; it carries no value."""

    def __init__(self, reason: str) -> None:
        """Keep the reason."""
        super().__init__(reason)
        self.reason = reason


class UnavailableUpload:
    """What stands in the uploader's place when it could not start.

    The application starts and records whatever becomes of upload: this answers the page with "upload could
    not start", refuses every command with a sentence, and does nothing else.
    """

    def describe(self, at_station: bool, station_problem: str | None = None) -> dict[str, Any]:
        """The page's answer: upload needs attention, and nothing of it can be used."""
        return status.unavailable(at_station, station_problem)

    def observe(
        self,
        *,
        recording: bool,
        open_session: str | None,
        mock_capture: Any = None,
        practice: Any = None,
        checking: Any = None,
    ) -> None:
        """Nothing listens: there is no worker to tell."""

    def take_asked_for(self) -> None:
        """Nothing listens: there is no worker to hold."""

    def start(self) -> None:
        """Nothing to start."""

    def close(self, timeout: float = 0.0) -> None:
        """Nothing to stop."""

    def take_states(self, session_id: str) -> None:
        """Nothing is known about what was uploaded, so the day's report says nothing of it."""
        return None

    def takes_changed(self, group: Path, names: Iterable[str]) -> None:
        """Nothing to tell: when upload starts again it reads the takes as they are then."""

    def _refuse(self, *_arguments: Any, **_named: Any) -> None:
        """Every command is refused with the same reason."""
        raise UploadRefused(UNAVAILABLE)

    save_settings = save_key = forget_key = set_auto = upload_now = pause = resume = start_test = stop_test = (
        _refuse
    )
    hold_batch = release_batch = _refuse


def started(make: Callable[[], Any], tell: Callable[[Any], None]) -> Any:
    """The uploader, built by ``make``, told by ``tell`` what the recorder is doing, and started.

    Whatever fails on the way is logged by its kind and answered with an :class:`UnavailableUpload`: upload's
    own library, files, keychain or threads must never keep the application, and with it recording, from
    starting. ``make`` is where the uploader's modules are imported, so a library that is missing fails here.
    """
    try:
        service = make()
        # Told before its thread starts, so that it never begins during a take it has not heard of.
        tell(service)
        service.start()
        return service
    except Exception as error:  # noqa: BLE001 - see the docstring
        logger.error("upload could not start (%s); recording is not affected", type(error).__name__)
        return UnavailableUpload()
