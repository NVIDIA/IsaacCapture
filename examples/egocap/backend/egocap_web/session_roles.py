# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The record every session carries of which camera filled each camera role when it was opened.

A session's role-named calibration files say which lens is "the left wrist's", and nothing else in a session of
uncorrected video says which camera that was. The roles can change between sessions, and a lens file then
follows its camera to another name, so each session states the roles it was recorded with: ``camera_roles.json``,
handed to the recorder among the session's calibration assets, which copies it, records its hash and uploads
it with the session. The recording batch ends with every change of the roles in effect (station_service.py), so
a session never outlives the roles it states.

The file is never required: a take is not held for it, and a session opened before it existed is reopened as
it is. Nor is its name part of the configuration a take is held to, so a take left interrupted before the file
existed is recovered as ever.

``recorded_roles`` is the one reader of the record: the take tools ask it which role a recorded camera filled
before they ask the station's roles of today. The time-aligned copy of a session carries the file with the
calibration files it explains (``aligned_writer.ALIGNED_SESSION_SIDECARS``).
"""

from __future__ import annotations

import contextlib
import logging
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from egocap.calibration.files import (
    ROLE_INTRINSICS,
    SESSION_CAMERA_ROLES,
    CalibrationFileError,
    absent,
    read_json_object,
    write_json,
)
from egocap.calibration.rectification_files import StreamsState, take_sessions, unread_reason
from recording_service import CalibrationAsset

logger = logging.getLogger("isaaccapture.egocap.session_roles")

#: The name a session carries its record of the camera roles under; the library names it, since the
#: time-aligned copy of a session carries the file.
SESSION_ROLES_NAME = SESSION_CAMERA_ROLES
#: The layout of the record, for a reader that meets a later one.
RECORD_VERSION = 1
#: What the run's copy is named beside the launcher's file, as the run's other session files are.
_SOURCE_NAME = f"session_{SESSION_ROLES_NAME}"
#: A path that is never a file: the recorder then records the asset as absent.
_NEVER_A_FILE = Path(os.devnull)


def roles_record(roles: Mapping[str, str | None], streams: StreamsState) -> dict[str, Any]:
    """What a session states of its cameras: the camera in each role, as saved when the session opened, and
    for a run the launcher bridges, the role each bridged stream was started as (None for none), which is what
    its track and any correction of its picture went by."""
    record: dict[str, Any] = {"version": RECORD_VERSION, "camera_roles": dict(roles)}
    if streams.cameras:
        record["started_as"] = {name: stream.role for name, stream in streams.cameras.items()}
    return record


def recorded_roles(episode: Path) -> dict[str, str]:
    """The camera that filled each role when a take's session was opened, by the session's own record: role
    to camera, for the roles that had one. A role the saved roles left empty is the stream's that the run was
    started as that role (``_with_started``). Empty for a session that carries no record, one that cannot be
    read or is of a later layout than this software reads, and one that names no camera. The record is looked
    for in the take's session directories in their order, and never read through a link. Reads files."""
    for session in take_sessions(episode):
        path = session / SESSION_ROLES_NAME
        # A link or a pipe under the record's name is not followed or opened, as with a session's lens file.
        if absent(path) or unread_reason(path) is not None:
            continue
        try:
            record = read_json_object(path)
        except CalibrationFileError:
            continue
        version, roles = record.get("version"), record.get("camera_roles")
        # A later layout may mean something else by the same keys, so none of it is taken.
        known = isinstance(version, int) and not isinstance(version, bool) and version <= RECORD_VERSION
        if known and isinstance(roles, dict):
            saved = {role: roles[role] for role in ROLE_INTRINSICS if isinstance(roles.get(role), str)}
            return _with_started(saved, record.get("started_as"))
    return {}


def _with_started(saved: dict[str, str], started_as: Any) -> dict[str, str]:
    """A session's saved roles with what its run was started as where they say nothing: a role with no saved
    camera goes to the stream started as it, unless the saved roles give that stream another role. A profile's
    only stream is started as the head camera with no role saved (``camera_assignment.launch_roles``), and
    its track and the session's head lens went by that."""
    roles = dict(saved)
    for stream, role in started_as.items() if isinstance(started_as, dict) else ():
        named = isinstance(stream, str) and role in ROLE_INTRINSICS
        if named and role not in roles and stream not in roles.values():
            roles[role] = stream
    return roles


class SessionRoles:
    """Hands the recorder the roles record of the session it is opening."""

    def __init__(
        self, roles: Callable[[], Mapping[str, str | None]], streams: StreamsState, directory: Path | None = None
    ) -> None:
        """``roles`` answers the camera roles in effect now, from memory. The copy the recorder takes is
        written into ``directory``, else beside the launcher's file, whose directory is the run's own, else
        into a directory made for this process when the first session opens."""
        self._roles = roles
        self._streams = streams
        named = streams.path
        self._directory = Path(directory) if directory is not None else named.resolve().parent if named else None

    def _source(self) -> Path:
        """Where the copy for the session being opened lies."""
        if self._directory is None:
            # A backend started by hand has no run directory to write beside.
            self._directory = Path(tempfile.mkdtemp(prefix="egocap-run-"))
        return self._directory / _SOURCE_NAME

    def session_asset(self) -> tuple[CalibrationAsset, ...]:
        """The record for a session that is opening now, written as the roles stand at this moment; asked as
        the session opens. When it cannot be written the session records it as absent, with the cause in the
        log: a take is never held for this file, and a copy of other roles is never left to be taken."""
        source: Path | None = None
        try:
            source = self._source()
            write_json(source, roles_record(self._roles(), self._streams))
        except OSError:
            logger.exception("The record of the camera roles could not be written; this session has none")
            if source is not None:
                # An earlier session's copy may still lie there, stating the roles of that session.
                with contextlib.suppress(OSError):
                    source.unlink()
            return self.named()
        return (self._asset(source),)

    def named(self) -> tuple[CalibrationAsset, ...]:
        """The record by name alone, for a configuration that looks at what earlier sessions left and reopens
        one to resolve a take: nothing is written, and a session that has no such file is reopened as it is."""
        return (self._asset(_NEVER_A_FILE / SESSION_ROLES_NAME),)

    @staticmethod
    def _asset(path: Path) -> CalibrationAsset:
        """The record as the recorder is handed it: never required, and no part of the configuration a take
        is held to. It describes a session and changes nothing about its data, so a take recorded before the
        record existed is still this backend's to recover."""
        return CalibrationAsset(name=SESSION_ROLES_NAME, path=path, required=False, in_configuration=False)
