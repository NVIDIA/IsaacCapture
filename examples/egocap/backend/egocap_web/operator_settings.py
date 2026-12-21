# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Operator-adjustable station setup kept by the backend, and the operator tools it knows about.

Unlike the deployment settings (settings_routes.py), these are the operator's to change from the page:
camera type, roles and port labels, task catalog, preselected task, and whether calibration files are required
before recording. They live in one JSON file under a hidden
``.egocap/`` directory in the recording output
(``EGOCAP_OPERATOR_SETTINGS_FILE`` overrides the location) so every browser sees the same value and it survives a
restart. A change needs the run's control token, the same credential that admits recording commands, so a stray
page cannot relabel a station.

The tools list is a registry only: the names and descriptions the page lists, and whether this build can launch
each. The tools themselves are the calibration routes (calibration_routes.py) and, for the glove maker's own
calibration, the glove routes (glove_routes.py). One that could not be launched would be listed disabled with
its reason, never hidden. Two entries open the one camera calibration tool, each set to its job: the head
camera with its position on the headset, and a wrist camera.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .request_body import read_authorized_json
from .task_files import is_catalog_name

logger = logging.getLogger("isaaccapture.egocap.operator_settings")

router = APIRouter()

_NO_STORE = {"Cache-Control": "no-store"}

OPERATOR_SETTINGS_FILE_ENV = "EGOCAP_OPERATOR_SETTINGS_FILE"
#: Set by the launcher for the backend it starts: which episode format the recorder writes for the whole run.
EPISODE_WRITER_ENV = "EGOCAP_EPISODE_WRITER"
EPISODE_WRITERS = ("egocap", "human1m")
#: Set to "1" by the launcher when each Human-1M shard should carry the per-camera timing summary.
CAMERA_TIMING_ENV = "EGOCAP_HUMAN1M_CAMERA_TIMING"

#: The camera types a station can be built with. The value is a label for the operator and for tools; it does
#: not itself open any camera (the station's LiveKit tracks own that).
CAMERA_TYPES = ("sensing_gmsl",)

#: Camera types an older settings file may hold. Reading one gives no camera type; every other setting is kept.
#: A write that names one is refused.
STORED_CAMERA_TYPES_READ_AS_UNSET = ("oak_d",)

#: The camera roles a station fills, whatever the camera type: the operator's view and each wrist.
CAMERA_ROLES = ("ego", "wrist_left", "wrist_right")

#: A port label is what is printed beside a connector, and a station has a handful of cameras.
MAX_LABEL_CHARS = 24
MAX_CAMERA_LABELS = 16
#: The longest camera name a label is kept for.
MAX_CAMERA_NAME_CHARS = 64

#: Operator tools the page offers. ``applies_to`` names the camera type a tool is for, or ``None`` for all;
#: ``camera_roles`` names the camera roles a tool calibrates, or ``None`` for a tool that is not about one
#: camera: the page offers such a tool only at a station that assigns a camera to one of them, and says so
#: otherwise. ``unavailable_reason`` says why a tool with ``available`` false cannot be launched.
TOOLS: tuple[dict[str, Any], ...] = (
    {
        "id": "headset_calibration",
        "name": "Headset calibration",
        "description": (
            "Record a ChArUco board with live guidance, then solve, grade and install the head camera's "
            "intrinsics and its position on the headset."
        ),
        "applies_to": None,
        "camera_roles": ["ego"],
        "available": True,
        "unavailable_reason": None,
    },
    {
        "id": "wrist_camera_calibration",
        "name": "Wrist camera calibration",
        "description": (
            "Record a ChArUco board with live guidance, then solve, grade and install a wrist camera's "
            "intrinsics; the left or the right camera is chosen in the tool."
        ),
        "applies_to": None,
        "camera_roles": ["wrist_left", "wrist_right"],
        "available": True,
        "unavailable_reason": None,
    },
    {
        "id": "glove_calibration",
        "name": "Glove calibration",
        "description": (
            "Calibrate the gloves to the operator's hands with the glove maker's own steps, each started on the "
            "operator's word, and save the result under the operator's name; the cameras and tracking pause while "
            "it runs."
        ),
        "applies_to": None,
        "camera_roles": None,
        "available": True,
        "unavailable_reason": None,
    },
    {
        "id": "glove_offset",
        "name": "Controller–glove offset",
        "description": (
            "Record both gloved hands in the head camera's view, click the true fingertips on sampled frames, "
            "then fit and install where each glove's wrist sits relative to its controller."
        ),
        "applies_to": None,
        "camera_roles": None,
        "available": True,
        "unavailable_reason": None,
    },
    {
        "id": "rectification",
        "name": "Rectification",
        "description": (
            "Choose, preview and save how each camera's picture is corrected into an ideal pinhole picture; the "
            "capture stack applies what is saved the next time it starts; also look through a kept take frame by "
            "frame and write a corrected copy of it."
        ),
        "applies_to": None,
        "camera_roles": None,
        "available": True,
        "unavailable_reason": None,
    },
)


class OperatorSettingsError(ValueError):
    """A validation failure with an intentionally public, path-free explanation."""

    def __init__(self, public_message: str) -> None:
        """Keep the safe domain message separate from chained implementation exceptions."""
        super().__init__(public_message)
        self.public_message = public_message


@dataclass(frozen=True)
class OperatorSettings:
    """The operator's station setup; every field is optional so a fresh station starts with nothing asserted."""

    camera_type: str | None = None
    #: Which offered camera (a LiveKit stream name) fills each role; unassigned is
    #: ``None``. Every role is always present so the page can show the gaps.
    camera_roles: dict[str, str | None] = field(default_factory=lambda: {role: None for role in CAMERA_ROLES})
    #: The port label stated for a camera, by camera name, for a computer with no station in use; only the
    #: cameras somebody labelled are present. A station in use states its own.
    camera_labels: dict[str, str] = field(default_factory=dict)
    #: The catalog the recording panel's task picker offers, by file name; ``None`` means free text only.
    task_file: str | None = None
    #: The task (by its catalog name) the picker preselects when the current task is still unset.
    preselected_task: str | None = None
    #: Whether a station in use is held from recording while a calibration file of its cameras is missing.
    #: Off by default: calibration files are optional unless the deployment requires them.
    require_calibration: bool = False
    #: Whether the backend time-aligns kept takes by itself, on a station whose file names an index camera.
    #: On by default: aligned copies are what those who use the recordings usually want, and a station that
    #: never touched the switch behaves as it always did.
    auto_align: bool = True

    def to_json(self) -> dict[str, Any]:
        """The wire form, with the accepted camera types and roles so the page needs no second copy of either."""
        return {
            "camera_type": self.camera_type,
            "camera_types": list(CAMERA_TYPES),
            "camera_roles": dict(self.camera_roles),
            "camera_labels": dict(self.camera_labels),
            "roles": list(CAMERA_ROLES),
            "task_file": self.task_file,
            "preselected_task": self.preselected_task,
            "require_calibration": self.require_calibration,
            "auto_align": self.auto_align,
        }

    def stored(self) -> dict[str, Any]:
        """The fields a PUT may change, as written to the file."""
        record: dict[str, Any] = {
            "camera_type": self.camera_type,
            "camera_roles": dict(self.camera_roles),
            "task_file": self.task_file,
            "preselected_task": self.preselected_task,
            "require_calibration": self.require_calibration,
        }
        if self.camera_labels:
            # Written only when a camera is labelled, so settings without labels store what they always did.
            record["camera_labels"] = dict(self.camera_labels)
        if not self.auto_align:
            # Written only when switched off, for the same reason.
            record["auto_align"] = False
        return record

    def updated(self, changes: dict[str, Any]) -> OperatorSettings:
        """These settings with the fields named in ``changes`` replaced; a PUT names only what it changes. A
        ``camera_roles`` change may itself name only some roles; the rest keep their assignment."""
        merged = self.stored()
        partial = ("camera_roles", "camera_labels")
        merged.update({key: changes[key] for key in merged if key in changes and key not in partial})
        # Stored only while it is off, so it is taken from the change by name.
        if "auto_align" in changes:
            merged["auto_align"] = changes["auto_align"]
        # A catalog change must not preserve a task from its predecessor.
        if merged["task_file"] != self.task_file and "preselected_task" not in changes:
            merged["preselected_task"] = None
        if "camera_roles" in changes:
            roles = changes["camera_roles"]
            if not isinstance(roles, dict):
                raise OperatorSettingsError("camera_roles must be an object of role to camera name or null")
            merged["camera_roles"] = {**self.camera_roles, **roles}
        # Like the roles, a label change may name only some cameras; the rest keep their label.
        merged["camera_labels"] = clean_camera_labels(changes.get("camera_labels"), self.camera_labels)
        return _parse(merged)


def parse_camera_roles(raw: Any) -> dict[str, str | None]:
    """Role assignments: known roles only, each a non-empty camera name or null, no camera in two roles."""
    if raw is None:
        return {role: None for role in CAMERA_ROLES}
    if not isinstance(raw, dict):
        raise OperatorSettingsError("camera_roles must be an object of role to camera name or null")
    unknown = sorted(set(raw) - set(CAMERA_ROLES))
    if unknown:
        raise OperatorSettingsError(
            f"unknown camera role(s): {', '.join(unknown)}; roles are {', '.join(CAMERA_ROLES)}"
        )
    roles: dict[str, str | None] = {}
    for role in CAMERA_ROLES:
        value = raw.get(role)
        if value is not None and (not isinstance(value, str) or value.strip() == ""):
            raise OperatorSettingsError(f"camera_roles.{role} must be a camera name or null")
        roles[role] = value
    # Name the camera and both roles, so the operator knows which assignment to change.
    holder: dict[str, str] = {}
    for role, camera in roles.items():
        if camera is None:
            continue
        if camera in holder:
            raise OperatorSettingsError(f"camera {camera!r} cannot fill both {holder[camera]} and {role}")
        holder[camera] = role
    return roles


def clean_camera_labels(raw: Any, current: dict[str, str] | None = None) -> dict[str, str]:
    """The port labels stated for cameras, by camera name, with ``raw`` laid over ``current``: the one rule
    for a station's labels and the camera setup's.

    A label is whatever is printed on the station's board, typed by its operator: software cannot read it, so
    none is ever made up here. A camera written with null or an empty label has none.
    """
    if raw is None:
        return dict(current or {})
    if not isinstance(raw, dict):
        raise OperatorSettingsError("camera_labels must be an object of camera name to label or null")
    labels = dict(current or {})
    for camera, label in raw.items():
        if not isinstance(camera, str) or camera.strip() == "" or len(camera) > MAX_CAMERA_NAME_CHARS:
            raise OperatorSettingsError("camera_labels names a camera that is no camera name")
        if label is not None and not isinstance(label, str):
            raise OperatorSettingsError("a camera label must be text or null")
        # Shown beside the camera wherever it is listed, so it is kept as one short printable line.
        text = " ".join(label.split()) if label is not None else ""
        if len(text) > MAX_LABEL_CHARS:
            raise OperatorSettingsError(f"a camera label is limited to {MAX_LABEL_CHARS} characters")
        if not text.isprintable():
            raise OperatorSettingsError("a camera label cannot contain control characters")
        if text == "":
            labels.pop(camera, None)
        else:
            labels[camera] = text
    if len(labels) > MAX_CAMERA_LABELS:
        raise OperatorSettingsError(f"a station holds at most {MAX_CAMERA_LABELS} camera labels")
    return labels


def _optional_text(raw: dict[str, Any], key: str, *, check=None, what: str = "") -> str | None:
    """Validate a nullable text field using its optional domain predicate."""
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or (check is not None and not check(value)):
        raise OperatorSettingsError(f"{key} must be {what or 'a string'} or null")
    return value


def _parse(raw: Any, *, stored: bool = False) -> OperatorSettings:
    """An object as settings; an unknown value is an error, an unknown key is ignored. A ``stored`` object (read
    from disk) holding a type in STORED_CAMERA_TYPES_READ_AS_UNSET reads as unset; a submitted one is refused."""
    if not isinstance(raw, dict):
        raise OperatorSettingsError("operator settings must be an object")
    camera_type = raw.get("camera_type")
    if stored and camera_type in STORED_CAMERA_TYPES_READ_AS_UNSET:
        camera_type = None
    if camera_type is not None and camera_type not in CAMERA_TYPES:
        raise OperatorSettingsError(f"camera_type must be one of {', '.join(CAMERA_TYPES)} or null")
    # Absent in a file saved before the setting existed, which keeps the default.
    require_calibration = raw.get("require_calibration", False)
    if not isinstance(require_calibration, bool):
        raise OperatorSettingsError("require_calibration must be true or false")
    # Absent in a file that never switched it off, which keeps the default: on.
    auto_align = raw.get("auto_align", True)
    if not isinstance(auto_align, bool):
        raise OperatorSettingsError("auto_align must be true or false")
    return OperatorSettings(
        require_calibration=require_calibration,
        auto_align=auto_align,
        camera_type=camera_type,
        camera_roles=parse_camera_roles(raw.get("camera_roles")),
        camera_labels=clean_camera_labels(raw.get("camera_labels")),
        task_file=_optional_text(raw, "task_file", check=is_catalog_name, what="a plain *.csv file name"),
        preselected_task=_optional_text(
            raw, "preselected_task", check=lambda v: v.strip() != "", what="a task name"
        ),
    )


class OperatorSettingsStore:
    """One JSON file holding the operator settings; absent means defaults, and writes replace it atomically."""

    def __init__(self, path: Path) -> None:
        """Bind storage and its mutation lock for this backend process."""
        self.path = path
        self.lock = threading.RLock()

    def load(self) -> OperatorSettings:
        """The stored settings, or the defaults when nothing has been saved yet."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return OperatorSettings()
        except UnicodeError as exc:
            raise OperatorSettingsError("operator settings are not valid UTF-8") from exc
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise OperatorSettingsError("operator settings are not valid JSON") from exc
        return _parse(raw, stored=True)

    def calibration_required(self) -> bool:
        """Whether the deployment holds a station from recording until its calibration files exist. Settings
        that cannot be read keep the default, not required: an unreadable file must not start blocking takes.
        Reads the file, so not for the event loop."""
        try:
            return self.load().require_calibration
        except (OperatorSettingsError, OSError):
            return False

    def auto_align_on(self) -> bool:
        """Whether the backend time-aligns kept takes by itself. Settings that cannot be read keep the default,
        on: an unreadable file must not stop takes from being aligned. Reads the file, so not for the event
        loop."""
        try:
            return self.load().auto_align
        except (OperatorSettingsError, OSError):
            return True

    def save(self, settings: OperatorSettings) -> None:
        """Write the settings, through a temporary file so a crash never leaves a half-written one."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Unique files prevent overlapping writers from sharing or replacing each other's staging file.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.path.parent, prefix=f".{self.path.name}.", delete=False
        ) as handle:
            tmp = Path(handle.name)
            try:
                handle.write(json.dumps(settings.stored(), indent=2) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                handle.close()
                os.replace(tmp, self.path)
            finally:
                tmp.unlink(missing_ok=True)

    def current(self) -> OperatorSettings:
        """The stored settings as a change builds on them: the defaults where the file holds none that can
        be used, which the next save then replaces. Reads the file, so not for the event loop."""
        try:
            return self.load()
        except (OperatorSettingsError, UnicodeError):
            logger.warning("Replacing invalid operator settings at %s", self.path)
            return OperatorSettings()

    def update(
        self,
        changes: dict[str, Any],
        root: Path | None,
        imported: Path | None,
        *,
        save_through: Callable[[OperatorSettings, Callable[[], None]], None] | None = None,
    ) -> OperatorSettings:
        """Validate and persist a partial change under the same lock as catalog removal.

        ``save_through``, when given, is handed the validated settings and the call that writes them, and
        decides when that call is made: a change of the camera roles is saved as the last step of moving the
        lens files (see station_service.py). Nothing is written when it raises before making the call.
        """
        from .task_files import TaskFileError, read_available_task_file

        # The whole transaction stays in one thread so cancellation cannot release its lock early.
        with self.lock:
            current = self.current()
            settings = current.updated(changes)
            # Validate task choices against the same imported-first catalog that the picker reads.
            if settings.task_file is not None and root is not None:
                try:
                    catalog = read_available_task_file(root, imported, settings.task_file)
                except TaskFileError as exc:
                    raise OperatorSettingsError(exc.public_message) from exc
                if settings.preselected_task is not None and not any(
                    task.name == settings.preselected_task for task in catalog.tasks
                ):
                    raise OperatorSettingsError("preselected_task must name a task in the selected catalog")
            elif settings.task_file is None and settings.preselected_task is not None:
                raise OperatorSettingsError("preselected_task needs a selected catalog")
            if save_through is None:
                self.save(settings)
            else:
                save_through(settings, lambda: self.save(settings))
            return settings


def operator_settings_path(recording_output_root: Path) -> Path:
    """Resolve the override or a hidden config directory excluded from the recordings browser."""
    override = os.environ.get(OPERATOR_SETTINGS_FILE_ENV)
    return (
        Path(override).expanduser() if override else recording_output_root / ".egocap" / "operator_settings.json"
    )


def _store(request: Request) -> OperatorSettingsStore | None:
    """The settings store, or None until the lifespan has set it."""
    return getattr(request.app.state, "operator_settings_store", None)


def _station_service(request: Request) -> Any:
    """The station service (station_service.py), or None in an application built without one. Read from the
    application state rather than imported: that module builds on this one."""
    return getattr(request.app.state, "station_service", None)


def _effective(request: Request, settings: OperatorSettings) -> dict[str, Any]:
    """The wire form the page acts on: the station in use supplies the camera type, roles and port labels, so
    every reader sees that station's hardware; with no station in use the stored values apply as before."""
    payload = settings.to_json()
    service = _station_service(request)
    selected = service.registry.selected if service is not None else None
    if selected is not None:
        payload.update(
            camera_type=selected.camera_type,
            camera_roles=dict(selected.camera_roles),
            camera_labels=dict(selected.camera_labels),
        )
    # Whether the switch for time alignment has anything to switch: a station whose file names no index camera
    # aligns nothing either way, and the page says so beside the switch.
    payload["auto_align_available"] = getattr(request.app.state, "aligner", None) is not None
    return payload


#: The fields of the camera setup, which the station in use holds while there is one.
_CAMERA_SETUP_FIELDS = ("camera_type", "camera_roles", "camera_labels")
#: Why a change of them is refused while a station is in use.
SETUP_HELD_BY_STATION = "the station in use holds the camera setup; change it on the station"


@router.get("/api/operator-settings")
async def read_operator_settings(request: Request) -> JSONResponse:
    """Return saved settings, or defaults with a repair warning if the saved data is invalid."""
    store = _store(request)
    if store is None:
        return JSONResponse(
            {"detail": "operator settings are not available yet"}, status_code=503, headers=_NO_STORE
        )
    try:
        settings = await asyncio.to_thread(store.load)
    except OperatorSettingsError:
        # Defaults keep the form usable so an authenticated save can repair invalid storage.
        logger.warning("Invalid operator settings at %s; showing defaults for repair", store.path)
        return JSONResponse(
            {
                **_effective(request, OperatorSettings()),
                "warning": "Saved settings are invalid. Save to replace them.",
            },
            headers=_NO_STORE,
        )
    return JSONResponse(_effective(request, settings), headers=_NO_STORE)


@router.put("/api/operator-settings")
async def write_operator_settings(request: Request) -> JSONResponse:
    """Save a bounded partial update authenticated by a header or legacy body token.

    A change of the camera roles is a change of the roles in effect while no station is in use, so it goes
    through the station service, the one authority for that: refused during a take, the lens files follow
    their camera, and the reply's ``moved`` says what that did to them. ``unnamed`` answers for the files
    that name no camera, as on a change of the station in use; it is not a setting and is not stored.
    """
    store = _store(request)
    recording_context = getattr(request.app.state, "recording_context", None)
    if store is None or recording_context is None:
        return JSONResponse(
            {"detail": "operator settings are not available yet"}, status_code=503, headers=_NO_STORE
        )
    body, refused = await read_authorized_json(request, recording_context.control_token, 16 * 1024)
    if body is None:
        return refused  # type: ignore[return-value]
    # With a station in use its own record holds the camera setup. Saving these fields here would store
    # values nothing reads, so the caller is pointed at the station instead. Every other field, the
    # calibration requirement included, is the deployment's and is saved whether or not a station is in use.
    service = _station_service(request)
    in_use = service.registry.selected if service is not None else None
    if in_use is not None and any(key in body for key in _CAMERA_SETUP_FIELDS):
        return JSONResponse(
            {"detail": SETUP_HELD_BY_STATION},
            status_code=400,
            headers=_NO_STORE,
        )
    roots = (
        getattr(request.app.state, "task_file_root", None),
        getattr(request.app.state, "imported_task_file_root", None),
    )
    # An application built without the whole station service (a small one for a test) saves as it always did.
    named = any(key in body for key in ("camera_roles", "camera_labels", "unnamed"))
    through_roles = getattr(service, "save_camera_setup", None) if named else None
    moved: tuple[str, ...] = ()
    try:
        if through_roles is not None:
            settings, moved = await through_roles(store, body, *roots)
        else:
            # Only the station service asks about a file, so an answer here was given to nothing.
            if body.get("unnamed"):
                raise OperatorSettingsError("unnamed answers a change of the camera roles, and none is made here")
            settings = await asyncio.to_thread(store.update, body, *roots)
    except OperatorSettingsError as exc:
        # A move that stopped half-way is no refusal of what was sent: the files are being held. The body
        # says so, since a save that only failed is a 503 too and changed nothing.
        if getattr(exc, "half_done", False):
            unfinished = {"detail": exc.public_message, "half_done": True}
            return JSONResponse(unfinished, status_code=503, headers=_NO_STORE)
        return JSONResponse({"detail": exc.public_message}, status_code=400, headers=_NO_STORE)
    except OSError:
        logger.exception("Could not save operator settings")
        return JSONResponse({"detail": "could not save operator settings"}, status_code=503, headers=_NO_STORE)
    aligner = getattr(request.app.state, "aligner", None)
    if "auto_align" in body and aligner is not None:
        # Told at once, so switching it on takes up the takes kept meanwhile without waiting for its next look.
        await aligner.settings_changed()
    return JSONResponse({**_effective(request, settings), "moved": list(moved)}, headers=_NO_STORE)


@router.get("/api/tools")
async def list_tools() -> JSONResponse:
    """The operator tools this build knows about, each with whether it can be launched."""
    return JSONResponse({"tools": list(TOOLS)}, headers=_NO_STORE)
