# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What the launcher did to each camera's stream in this run, read once, and the files every session of the run
carries because of it.

The launcher (tools/start_system.py) starts the camera bridge and writes down what it publishes each bridged
camera as; the file's name in the environment, its layout and its reader are the library's
(``egocap.calibration.rectification_files``). The bridge reads its arguments only when it starts, so what was
applied cannot change under a running backend: the file is read once and stands for the run.

What a run can be: no file named, when the backend was not started by the launcher and there is nothing to
know; a file read, which is what it says; or a file named that cannot be used, which is unknown
(``UnreadStreams``) and never taken for "nothing corrected", since a take recorded then could not say whether
its video is corrected.

A session of a run that corrects a camera carries the run's record of it, and for each corrected camera's role
the corrected camera under the role's intrinsics name and the lens it was built from under the role's lens
name: a reader of the session's video finds, under the usual name, the camera that video was recorded with.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import tempfile
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from egocap.calibration.files import ROLE_INTRINSICS, ROLE_LENS_INTRINSICS, CalibrationFileError, write_json
from egocap.calibration.rectification_files import (
    RECORD_NAME,
    STREAMS_STATE_ENV,
    CameraStream,
    StreamsState,
    read_streams_state,
)

#: The library's names are handed on with the backend's own, so the rest of the backend asks one module about
#: the run.
__all__ = [
    "SESSION_RECORD_NAME",
    "STREAMS_STATE_ENV",
    "CameraStream",
    "SessionFile",
    "SessionFiles",
    "StreamsState",
    "UnreadStreams",
    "streams_state_from_env",
    "streams_unknown",
]

logger = logging.getLogger("isaaccapture.egocap.streams_state")

#: The name a session carries its record of the run's rectification under.
SESSION_RECORD_NAME = RECORD_NAME
#: What the run's copy of a session file is named beside the launcher's file. Not the session's name: the
#: launcher's directory is its own, and a file of that name there would be taken for the launcher's.
_SOURCE_PREFIX = "session_"
#: The key of a stream's rectification that is the launcher's own, about its table file: every other key is
#: the plan's record of the corrected camera.
_TABLE_KEY = "table"

#: Why no take is recorded while a session file of the run cannot be had. The recorder's own refusal names the
#: file's directory, so the tools say these before it is asked.
SESSION_FILE_MISSING = (
    "the record of this run's rectification is missing, so no take can be recorded; start the capture stack again"
)
LENS_CHANGED = (
    "{name} is no longer the lens calibration this run's correction was built from, so no take can be recorded; "
    "start the capture stack again"
)
#: Why no take is recorded in a run whose report cannot be used, for the recording page and the tools alike.
STREAMS_UNREAD_HOLDS_RECORDING = (
    "the launcher's report of the camera streams could not be read, so a take could not say whether its video is "
    "corrected; start the capture stack again"
)


@dataclass(frozen=True)
class UnreadStreams(StreamsState):
    """What is known of a run whose launcher named a report of its camera streams that could not be used:
    nothing. It holds no camera, and that is not a run that bridges or corrects none."""

    #: Why the report could not be used, in the words of whoever refused it; for the log.
    problem: str = ""


def streams_unknown(streams: StreamsState) -> bool:
    """Whether what this run does to each camera's video is unknown: the launcher named a report and it could
    not be used. False for a backend that was given no report at all, which has nothing to know."""
    return isinstance(streams, UnreadStreams)


def _role_problem(state: StreamsState, name: str) -> str | None:
    """Why a report that reads cannot stand for the run: a corrected camera whose role it does not name, or two
    corrected cameras under one role. A session names the files of a corrected camera by its role."""
    filled: dict[str, str] = {}
    for camera, stream in state.cameras.items():
        if not stream.rectified:
            continue
        if stream.role not in ROLE_INTRINSICS:
            return f"{name} names no camera role for the corrected camera {camera!r}"
        if stream.role in filled:
            return f"{name} names the role {stream.role} for two corrected cameras"
        filled[stream.role] = camera
    return None


def streams_state_from_env(environ: Mapping[str, str] = os.environ) -> StreamsState:
    """The streams state the launcher named in the environment; empty when it named none, as when the backend
    is started by hand. A file that is missing, damaged, of another layout, or that corrects a camera without
    saying as which role, is ``UnreadStreams`` and says so in the log."""
    named = environ.get(STREAMS_STATE_ENV)
    if not named:
        return StreamsState()
    path = Path(named)
    try:
        state = read_streams_state(path)
        problem = _role_problem(state, path.name)
    except CalibrationFileError as unreadable:
        problem = str(unreadable)
    if problem is not None:
        logger.error(
            "The launcher's streams state could not be used (%s): what this run does to each camera's video is "
            "unknown, and no take is recorded until the capture stack is started again",
            problem,
        )
        return UnreadStreams(path=path, problem=problem)
    corrected = sorted(name for name, stream in state.cameras.items() if stream.rectified)
    logger.info(
        "Streams state: %d camera stream(s), corrected: %s%s",
        len(state.cameras),
        ", ".join(corrected) or "none",
        # Said apart from a plan that asks for none: started the same way again, a saved choice stays unapplied.
        "; the run was started with rectification switched off" if state.no_rectify else "",
    )
    return state


@dataclass(frozen=True)
class SessionFile:
    """One file every session of a corrected run carries."""

    #: The name the session carries it under.
    name: str
    #: The run's copy of it, which the recorder copies and hashes like a calibration file.
    source: Path


def _write_bytes(path: Path, data: bytes) -> None:
    """Write a file whole: beside its destination, then renamed over it, so the recorder never copies half of
    one. As the library's writer of JSON files does it, for bytes that must stay as they are: the file has
    the permissions of any new file, since a session's files are read by other accounts than the recorder's."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        # Renamed away by now, or left by a failure: it never stays beside the file it was for.
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)


class SessionFiles:
    """The files every session of this run carries because the run corrects a camera's video, as the run's own
    copies beside the launcher's file. None when no camera is corrected.

    ``files`` and ``problem`` answer from memory. ``ensure`` writes what is not there yet and is file work,
    for a worker thread or for startup.
    """

    def __init__(
        self, state: StreamsState, calibration_dir: Callable[[], Path], directory: Path | None = None
    ) -> None:
        """``state`` is the run's streams state and ``calibration_dir`` where the station's lens files are,
        read at each use. The copies go into ``directory``, else beside the launcher's file, whose directory
        is this run's own and is kept with the run's logs."""
        self._record = state.session_record()
        self._calibration_dir = calibration_dir
        # A corrected camera whose role the state does not name has no files to be named by; a state read from
        # the launcher's file never holds one (``streams_state_from_env``).
        self._corrected = {
            stream.role: stream
            for stream in state.cameras.values()
            if stream.rectified and stream.role in ROLE_INTRINSICS
        }
        if directory is None and self._record is not None:
            # A state that was not read from a file has no run directory to write beside.
            named = state.path
            directory = (
                named.resolve().parent if named is not None else Path(tempfile.mkdtemp(prefix="egocap-run-"))
            )
        self._directory = None if directory is None else Path(directory)
        self._problem: str | None = None

    @property
    def problem(self) -> str | None:
        """Why no session of this run can be opened, as the last ``ensure`` found it: the sentence for the
        operator, or None when every copy was there or could be written. From memory."""
        return self._problem

    def _source(self, name: str) -> Path:
        """Where the run's copy of the session file ``name`` lies."""
        return self._directory / f"{_SOURCE_PREFIX}{name}"

    @property
    def files(self) -> tuple[SessionFile, ...]:
        """Every file a session of this run carries, by the name the session gives it: the run's record, then
        for each corrected role the corrected camera and the lens it was built from. Empty when the run corrects
        nothing. A file is named here whether or not its copy could be written: the recorder is told to require
        it, so no session of corrected video opens without it."""
        if self._record is None:
            return ()
        names = [SESSION_RECORD_NAME]
        for role in self._corrected:
            names += [ROLE_INTRINSICS[role], ROLE_LENS_INTRINSICS[role]]
        return tuple(SessionFile(name, self._source(name)) for name in names)

    def _corrected_camera(self, role: str) -> dict[str, Any]:
        """The corrected camera of a role as the plan recorded it, which reads as an intrinsics file of the
        recorded video: the stream's rectification less what the launcher added about its table."""
        applied = self._corrected[role].rectification
        return {key: value for key, value in applied.items() if key != _TABLE_KEY}

    def _lens_bytes(self, role: str) -> bytes | None:
        """The station's lens file of a role as it is now, when it is still the one the run's correction was
        built from; None when it cannot be read or is another file by now."""
        applied = self._corrected[role].rectification
        calibration = applied.get("calibration")
        built_from = calibration.get("sha256") if isinstance(calibration, dict) else None
        try:
            data = (Path(self._calibration_dir()) / ROLE_INTRINSICS[role]).read_bytes()
        except OSError:
            return None
        # A record that states no hash has nothing to hold the file against, and the file is carried as it is.
        if isinstance(built_from, str) and hashlib.sha256(data).hexdigest() != built_from:
            return None
        return data

    def ensure(self) -> str | None:
        """Write every copy that is not there yet; the sentence for the operator when one cannot be had, else
        None, which ``problem`` then repeats. Called when the backend starts, when a session opens and before
        a calibration take, so a copy that could not be made, or that went away since, holds the take in
        words the recorder's own refusal does not have."""
        self._problem = self._written()
        return self._problem

    def _written(self) -> str | None:
        """Write every copy that is not there yet; the sentence for the operator when one cannot be had."""
        if self._record is None:
            return None
        try:
            if not os.path.isfile(self._source(SESSION_RECORD_NAME)):
                write_json(self._source(SESSION_RECORD_NAME), self._record)
            for role in self._corrected:
                camera, lens = self._source(ROLE_INTRINSICS[role]), self._source(ROLE_LENS_INTRINSICS[role])
                if not os.path.isfile(camera):
                    write_json(camera, self._corrected_camera(role))
                if os.path.isfile(lens):
                    continue
                data = self._lens_bytes(role)
                # Carried byte for byte or not at all: another lens beside this correction would describe
                # glass the recorded video never passed through.
                if data is None:
                    logger.error("The lens file of %s is not the one this run's correction was built from", role)
                    return LENS_CHANGED.format(name=ROLE_INTRINSICS[role])
                _write_bytes(lens, data)
        except OSError:
            # Said with its cause: the tools' sentence names neither the file's place nor why it is missing.
            logger.exception("A session file of this run's rectification could not be written")
            return SESSION_FILE_MISSING
        return None
