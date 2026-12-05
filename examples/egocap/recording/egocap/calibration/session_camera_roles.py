# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reading the record a session carries of which camera filled each camera role when it was opened.

The backend writes the record (``camera_roles.json``) into every session it opens. ``recorded_roles`` is its
one reader, here in the library so that the backend and the command-line tools ask a take's roles the same
way, before they ask the station's roles of today.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .files import ROLE_INTRINSICS, SESSION_CAMERA_ROLES, CalibrationFileError, absent, read_json_object
from .rectification_files import take_sessions, unread_reason

__all__ = ["RECORD_VERSION", "recorded_roles"]

#: The layout of the record, for a reader that meets a later one.
RECORD_VERSION = 1


def recorded_roles(episode: Path) -> dict[str, str]:
    """The camera that filled each role when a take's session was opened, by the session's own record: role
    to camera, for the roles that had one. A role the saved roles left empty is the stream's that the run was
    started as that role (``_with_started``). Empty for a session that carries no record, one that cannot be
    read or is of a later layout than this software reads, and one that names no camera. The record is looked
    for in the take's session directories in their order, and never read through a link. Reads files."""
    for session in take_sessions(episode):
        path = session / SESSION_CAMERA_ROLES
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
    only stream is started as the head camera with no role saved, and the session's head lens went by that."""
    roles = dict(saved)
    for stream, role in started_as.items() if isinstance(started_as, dict) else ():
        named = isinstance(stream, str) and role in ROLE_INTRINSICS
        if named and role not in roles and stream not in roles.values():
            roles[role] = stream
    return roles
