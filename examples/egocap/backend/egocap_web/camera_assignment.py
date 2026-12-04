# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Which camera fills each camera role: the one answer, as it is saved, and what follows from it.

The assignment is saved by the page: with the station in use in the station registry (stations.py), and with no
station in use in the operator settings (operator_settings.py). This module reads and seeds it from the files
alone, so the launcher (tools/start_system.py) can ask before any backend runs, and holds the rules both go by:
which role each bridged stream gets at a start (``launch_roles``), whether a new start would differ from the run
that is up (``restart_note``), and whether a role's calibration is the camera's that now fills it
(``lens_state``).

A lens file follows its camera when the roles change, and only the running backend moves one
(calibration_moves.py). The launcher's seed therefore never causes a move: ``write_assignment`` refuses roles
that would change a calibration file. A file that names no camera only warns, and is given a camera's name by
nothing but an operator's answer on the page; one that names another camera than the one in its role holds a take.

A camera is known by its stream's name. What is printed beside its connector is never known to software: a
station states that label itself (``Station.camera_labels``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    ROLE_INTRINSICS,
    CalibrationFileError,
    absent,
    camera_stamp_note,
    other_camera_problem,
    read_json_object,
)
from egocap.core.data_root import calibration_dir

from .calibration_moves import (
    ODD_STAMP,
    ROLE_WORDS,
    directory_held,
    file_words,
    head_position_words,
    move_in_progress,
    odd_stamp,
    plan_moves_in_hold,
    quoted,
)
from .operator_settings import (
    CAMERA_ROLES,
    OperatorSettingsError,
    OperatorSettingsStore,
    operator_settings_path,
    parse_camera_roles,
)
from .station_config import StationConfigError, load_station_config, recording_output_root
from .stations import REQUIRED_ROLE, StationStore, station_store_path

#: The role a profile's only stream fills when nothing says otherwise: the camera on the headset.
HEAD_ROLE = REQUIRED_ROLE

#: Why takes are held, and what the Station tab says, while a new start would give the bridged streams other
#: roles than this run was started with. A reason is carried without its closing full stop.
ROLES_CHANGED = (
    "the camera roles were changed after the capture stack started; start the capture stack again before recording"
)

#: What each sender backend calls the number a profile names a camera by.
_DEVICE_WORDS = {"argus": "Argus device", "sipl": "SIPL pipeline"}


class AssignmentUnreadable(Exception):
    """The saved assignment cannot be read. The message is one sentence for an operator, with no path."""


@dataclass(frozen=True)
class StoredAssignment:
    """The assignment as it is saved, and where."""

    #: The camera in each role; every role is present, None where no camera is assigned.
    roles: dict[str, str | None]
    #: What holds it, in words for a sentence: the station in use by name, or the camera setup.
    holder: str
    #: The id of the station in use that holds it; None when the operator settings do.
    station_id: str | None = None
    #: The port labels that station states, by camera name.
    labels: dict[str, str] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        """Whether no role has a camera yet, as at a station nobody has assigned."""
        return all(camera is None for camera in self.roles.values())


def assignment_file(station_config: Path | None, base: Path) -> Path:
    """The operator settings file of a backend started in the directory ``base`` with this station file; the
    station registry lies beside it. A station file that cannot be used names no recordings directory, to the
    backend as here."""
    try:
        station = load_station_config(station_config)
    except StationConfigError:
        station = None
    root = recording_output_root(station.data_dir if station is not None else None)
    # A relative place is the backend's own directory's; an absolute one stays as it is.
    return Path(base) / operator_settings_path(root)


def read_assignment(settings_file: Path) -> StoredAssignment:
    """The saved assignment: the station in use's, else the operator settings' camera setup.

    ``AssignmentUnreadable`` for a registry or settings file that is there and cannot be used; files that are
    not there yet assign nothing.
    """
    try:
        selected = StationStore(station_store_path(settings_file)).load().selected
        if selected is not None:
            return StoredAssignment(
                dict(selected.camera_roles),
                f"station {selected.name!r}",
                selected.station_id,
                dict(selected.camera_labels),
            )
        settings = OperatorSettingsStore(settings_file).load()
    except OperatorSettingsError as unusable:
        raise AssignmentUnreadable(f"the saved camera roles cannot be read ({unusable.public_message})") from None
    except OSError as unreadable:
        raise AssignmentUnreadable(f"the saved camera roles cannot be read ({unreadable.strerror})") from None
    return StoredAssignment(dict(settings.camera_roles), "the camera setup", labels=dict(settings.camera_labels))


#: Why a start's roles are not saved when a calibration file would have to follow them.
SEED_WOULD_MOVE = (
    "the camera roles cannot be saved (a calibration file would have to change with them, which only a save on "
    "the page does)"
)


def write_assignment(
    settings_file: Path, roles: Mapping[str, str], calibration: Path | None = None
) -> StoredAssignment:
    """Save ``roles`` (role to camera) as the whole assignment where ``read_assignment`` reads it, and answer
    with what is then saved. For a start that was told the roles while none were saved; the page saves its own.

    A start never changes a calibration file: roles that a file in ``calibration`` (the station's
    calibration directory when none is given) would have to follow are refused, as is any save while a move
    is half-done. A file that names no camera is no reason to refuse: a start fills only roles nobody
    holds, so it is not asked about and stays as it is, with its warning.
    """
    whole = {role: roles.get(role) for role in CAMERA_ROLES}
    directory = Path(calibration) if calibration is not None else calibration_dir()
    half_done = move_in_progress(directory)
    if half_done is not None:
        raise AssignmentUnreadable(f"the camera roles cannot be saved ({half_done})")
    try:
        store, settings = StationStore(station_store_path(settings_file)), OperatorSettingsStore(settings_file)
        # The directory is held from the question to the save, as it is for an install: none comes in between.
        with directory_held(directory):
            selected = store.load().selected
            saved = selected.camera_roles if selected is not None else settings.current().camera_roles
            # The same question the page asks before a save; here any answer but "no file changes" is a
            # refusal. Asked with no answer for a file that names no camera: a start never says that one follows.
            plan = plan_moves_in_hold(directory, saved, parse_camera_roles(whole))
            if plan.steps or plan.refusal is not None:
                raise AssignmentUnreadable(SEED_WOULD_MOVE)
            if selected is not None:
                store.change(lambda registry: registry.updated(selected.station_id, {"camera_roles": whole}))
            else:
                settings.update({"camera_roles": whole}, None, None)
    except OperatorSettingsError as refused:
        raise AssignmentUnreadable(f"the camera roles cannot be saved ({refused.public_message})") from None
    except OSError as failed:
        raise AssignmentUnreadable(f"the camera roles cannot be saved ({failed.strerror})") from None
    return read_assignment(settings_file)


def launch_roles(assigned: Mapping[str, str | None], streams: Sequence[str]) -> dict[str, str]:
    """The role each bridged stream gets at a start, by stream name, from the saved assignment.

    A stream no role is assigned to has none. The one exception is as old as the launcher: a profile's only
    stream is the head camera, unless the assignment gives it another role or names another camera as the head.
    """
    roles = {camera: role for role, camera in assigned.items() if camera is not None and camera in streams}
    if len(streams) == 1 and streams[0] not in roles and assigned.get(HEAD_ROLE) is None:
        roles[streams[0]] = HEAD_ROLE
    return roles


def restart_note(assigned: Mapping[str, str | None], launched: Mapping[str, str | None]) -> str | None:
    """``ROLES_CHANGED`` when a new start would give the bridged streams other roles than this run was started
    with (``launched``, role by stream, None for none); None when it would give the same."""
    started = {stream: role for stream, role in launched.items() if role is not None}
    return None if launch_roles(assigned, list(launched)) == started else ROLES_CHANGED


def device_words(capture_backend: str | None, device: str | None) -> str | None:
    """A camera's device as the sender knows it, in words: "Argus device 0", "SIPL pipeline 2". None when the
    launcher stated no device."""
    if device is None:
        return None
    return f"{_DEVICE_WORDS.get(capture_backend or '', 'device')} {device}"


@dataclass(frozen=True)
class UnconfirmedLens:
    """A calibration file of an assigned role that names no camera: the role's lens file, or the head
    camera's position. It cannot be held against the camera in the role, so it warns until it is confirmed or
    replaced; it holds no take."""

    file: str
    role: str
    #: The camera now in the role, which a confirmation stamps the file for.
    camera: str

    @property
    def kind(self) -> str:
        """What the file is to its camera, for a page that words its own button: ``lens`` or
        ``head_position``."""
        return "head_position" if self.file == HEAD_EXTRINSICS else "lens"

    @property
    def sentence(self) -> str:
        """What is wrong and where it is cleared: the Station tab and the checklist say this."""
        if self.file == HEAD_EXTRINSICS:
            return (
                f"{self.file} names no camera; confirm on Settings, Station that it is where the camera in the "
                "head role sits on the headset, or run the headset calibration again"
            )
        return (
            f"{self.file} names no camera; confirm on Settings, Station that it is the lens of the camera in "
            "this role, or calibrate that camera's lens"
        )

    @property
    def ask(self) -> str:
        """What confirming asserts, shown before the operator confirms."""
        instead = "run the headset calibration" if self.file == HEAD_EXTRINSICS else "calibrate the lens"
        return (
            f"Confirming says that {self.file} was made with the camera now in the {ROLE_WORDS[self.role]} "
            f"role. If unsure, {instead} again instead"
        )

    def mismatch(self, shown: str) -> str:
        """Why a confirmation that was shown this file as the camera ``shown``'s confirms nothing: another
        camera fills the role by now."""
        return (
            f"{self.file} was shown as the {file_words(self.file)} of {quoted(shown)}, and {quoted(self.camera)} "
            f"fills the {ROLE_WORDS[self.role]} role now; nothing was confirmed"
        )

    def to_json(self) -> dict[str, str]:
        """The wire form."""
        return {"file": self.file, "role": self.role, "camera": self.camera, "ask": self.ask, "kind": self.kind}


def odd_stamp_note(file: str) -> str:
    """What is said of a file of an assigned role whose ``camera`` entry is not a camera's name. It cannot
    be confirmed: nothing writes over the entry, so the file is replaced by calibrating again."""
    if file == HEAD_EXTRINSICS:
        against, cure = "the camera in the head role", "run the headset calibration again"
    else:
        against, cure = "the camera in this role", "calibrate that camera's lens"
    return (
        f"{file} {ODD_STAMP}, so it cannot be checked against {against} and nothing is recorded in it; "
        f"{cure} to replace it"
    )


@dataclass(frozen=True)
class LensState:
    """What the calibration files say of the cameras now in the roles."""

    #: A sentence for each file solved for another camera than the one in its role: each holds a take.
    problems: tuple[str, ...] = ()
    #: Each file that names no camera and can be confirmed: each only warns.
    unconfirmed: tuple[UnconfirmedLens, ...] = ()
    #: A sentence for each file whose ``camera`` entry is no name: each only warns, and none is confirmed.
    odd: tuple[str, ...] = ()

    @property
    def warnings(self) -> list[str]:
        """A sentence for each file that names no camera."""
        return [*(lens.sentence for lens in self.unconfirmed), *self.odd]

    @property
    def notes(self) -> list[str]:
        """Everything the Station tab says of the files, most serious first."""
        return [*self.problems, *self.warnings]


def _records(directory: Path, roles: Mapping[str, str | None]) -> list[tuple[str, str, str, dict]]:
    """Each assigned role and its camera with every file of the role that can be read: its lens, and for the
    head camera its position on the headset. Reads the files."""
    found = []
    for role, name in ROLE_INTRINSICS.items():
        camera = roles.get(role)
        if camera is None:
            continue
        for file in (name, HEAD_EXTRINSICS) if role == HEAD_ROLE else (name,):
            # A file that is missing or damaged is the checklist's to report, in its own words.
            if absent(Path(directory) / file):
                continue
            try:
                found.append((role, camera, file, read_json_object(Path(directory) / file)))
            except CalibrationFileError:
                continue
    return found


def lens_state(
    directory: Path, roles: Mapping[str, str | None], labels: Mapping[str, str] | None = None
) -> LensState:
    """What the calibration files in ``directory`` say of the cameras in ``roles``, from one reading of them.

    A lens file follows its camera, so one solved for another camera stands under a role only where the files
    were put there by something else; the head camera's position never moves, and is another camera's from
    the moment the head role changes hands until the headset calibration is run again. Neither is ever used
    for the camera in the role: a take is held and a correction refused. A file that names no camera is not
    held: it warns, with however many cameras assigned, until it is confirmed or replaced, and a change of
    hands asks about it and leaves it as it is unless told that it follows its camera (calibration_moves.py).
    """
    problems: list[str] = []
    unconfirmed: list[UnconfirmedLens] = []
    odd: list[str] = []
    for role, camera, file, record in _records(directory, roles):
        elsewhere = other_camera_problem(record, camera, file)
        if elsewhere is not None:
            if file == HEAD_EXTRINSICS:
                # Said as the plan of a change says it, with what follows while it stands.
                position = head_position_words(record["camera"], camera, labels)
                elsewhere = f"{file} stays: {position}; takes are held until then"
            problems.append(elsewhere)
        elif odd_stamp(record):
            odd.append(odd_stamp_note(file))
        elif camera_stamp_note(record, file) is not None:
            unconfirmed.append(UnconfirmedLens(file, role, camera))
    return LensState(tuple(problems), tuple(unconfirmed), tuple(odd))


def lens_problems(directory: Path, roles: Mapping[str, str | None]) -> list[str]:
    """A sentence for each calibration file of an assigned role that was solved for another camera than the
    one now in the role. Reads the files."""
    return list(lens_state(directory, roles).problems)


def lens_warnings(directory: Path, roles: Mapping[str, str | None]) -> list[str]:
    """A sentence for each calibration file of an assigned role that names no camera. Reads the files."""
    return lens_state(directory, roles).warnings
