# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Applies station registry changes to the running session.

The registry (stations.py) only stores values. This service decides when a change is allowed and what it does to
the live session: the station in use cannot change while a take is being recorded, and a change of the station in
use takes effect in process, without a restart. The capture session keeps running; the station label shown and
recorded changes at once, and the recording batch rotates so the next take opens a session carrying the new label.
Which cameras CaptureServer is asked for stays a deployment setting (see station_config.py).

The camera roles in effect are the one assignment every program goes by (camera_assignment.py): the station in
use's, else the camera setup's in the operator settings. The launcher reads them at each start, so a change made
while a run is up reaches the camera bridge only at the next start: until then the listing says so, and no take
is recorded.

Every way those roles can change goes through this service, under one lock: an edit of the station in use,
putting another station or none in use, deleting the station in use, and a save of the camera setup while no
station is in use. The lens files follow their camera with the change, all or nothing (calibration_moves.py).
A file that names no camera under a role that changes hands is asked about and stays as it is unless the
change carries the answer that it follows its camera (``unnamed``); a change the files cannot follow is refused
with nothing saved, and the recording batch ends with every change of the roles in effect, so
the next session carries the files and the roles as they then are. A calibration install holds the same lock
(``roles_held``), so the role it installs for cannot change hands under it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from egocap.calibration.files import HEAD_EXTRINSICS, ROLE_INTRINSICS
from egocap.calibration.rectification_files import StreamsState

from .calibration_moves import (
    MovePlan,
    MoveRefused,
    MoveUnfinished,
    apply_moves,
    choice_needed,
    confirm_lenses,
    move_in_progress,
    plan_moves_in_hold,
    refuse_answers,
)
from .calibration_moves import plan_moves as plan_lens_moves
from .camera_assignment import LensState, device_words, lens_state, restart_note
from .operator_settings import (
    CAMERA_ROLES,
    CAMERA_TYPES,
    SETUP_HELD_BY_STATION,
    OperatorSettings,
    OperatorSettingsStore,
    parse_camera_roles,
)
from .stations import TRACKING_DEVICES, Station, StationError, StationRegistry, StationStore

logger = logging.getLogger("isaaccapture.egocap.station_service")

#: Shown when a change would alter the station a take in progress is being recorded against.
TAKE_IN_PROGRESS = "finish or discard the current take before changing the station in use"
#: Why a take is held for the moment a change of the station in use is being applied.
STATION_CHANGING = "the station is being changed"


#: Why a confirmation is refused that names anything but files waiting for one, each with its camera.
NOT_WAITING = (
    "files must name calibration files that wait to be confirmed, each with the camera it is confirmed for"
)
#: The calibration files the listing reads: each role's lens and the head camera's position.
_READ_FILES = (*ROLE_INTRINSICS.values(), HEAD_EXTRINSICS)
#: The field of a change that answers what becomes of the files that name no camera; it is no field of a
#: station or of the settings, and is never stored.
ANSWERS_FIELD = "unnamed"


#: Added to the refusal of a delete that would ask about a file that names no camera: where that is answered.
DELETE_CANNOT_CHOOSE = (
    "a delete cannot carry that choice, so put another station or none in use first and choose there"
)


def split_answers(changes: Any) -> tuple[Any, Any]:
    """A change's own fields, and the answers it carries for the files that name no camera (None for none)."""
    if not isinstance(changes, dict) or ANSWERS_FIELD not in changes:
        return changes, None
    return {key: value for key, value in changes.items() if key != ANSWERS_FIELD}, changes[ANSWERS_FIELD]


class MoveHalfDone(StationError):
    """A change of roles whose lens files stopped half-way: not a refusal of what was asked. The journal
    holds recording until the backend is started again and ends the move."""

    #: Read by a route that answers every other ``OperatorSettingsError`` as a bad request.
    half_done = True


def station_lens_notes(directory: Path, roles: Mapping[str, str | None]) -> list[str]:
    """What the Station tab says of the calibration files of the roles as they are assigned now: each file
    solved for another camera than the one in its role, then each file that names no camera. Reads the files,
    so not for the event loop."""
    return lens_state(directory, roles).notes


def journal_saver(stations: StationStore, settings: OperatorSettingsStore) -> Callable[[Mapping], None]:
    """What a backend start hands ``calibration_moves.recover``: the save of the roles a journalled move was
    to end with. The journal holds who holds them (``holder``: a station id, or None for the camera setup) and
    the camera per role, and nothing else of the registry. They are put into the registry or the settings as
    those are on disk at that moment, so whatever else was saved since stays.

    A change that was more than its roles (a station renamed or deleted with them) is finished as far as the
    roles in effect go: that station, or none, is in use with those roles, which is what the lens files were
    moved for. The rest of it stopped with the backend that was making it.
    """

    def save(journal_roles: Mapping) -> None:
        """Give the holder its roles and put it in use; anything else is no journal of this service. What
        is refused here (a holder that is no station of the registry, roles that are no roles, a registry
        that is not valid) is refused at every start: the start then ends the move with its files in place
        and says so. A registry the disk does not give (``OSError``) is left as it is, with the move
        half-done for a later start."""
        kept = journal_roles if isinstance(journal_roles, Mapping) else {}
        holder, roles = kept.get("holder"), kept.get("roles")
        if not isinstance(roles, Mapping) or not (holder is None or isinstance(holder, str)):
            raise StationError("the journal of a move of lens files names no roles to save")
        # Loaded, not changed in place: ``change`` would set an unreadable registry aside and start an empty one.
        registry = stations.load()
        if holder is not None:
            stations.save(registry.updated(holder, {"camera_roles": dict(roles)}).selecting(holder))
            return
        # Refused before the registry is touched: roles the settings would not take must not leave the
        # station in use changed and the roles as they were.
        parse_camera_roles(dict(roles))
        if registry.selected is not None:
            stations.save(registry.selecting(None))
        settings.update({"camera_roles": dict(roles)}, None, None)

    return save


def _named_pairs(files: Any) -> list[tuple[str, str]]:
    """The file and camera pairs a confirmation names, as far as its body is a list of them; none for a body
    of any other shape, an entry that is no pair of two names, or a file named twice."""
    entries = files if isinstance(files, list) else []
    pairs = [
        (entry["file"], entry["camera"])
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("file"), str) and isinstance(entry.get("camera"), str)
    ]
    whole = len(pairs) == len(entries) and len({file for file, _camera in pairs}) == len(pairs)
    return pairs if whole else []


def _effective_roles(registry: StationRegistry, setup: OperatorSettings) -> dict[str, str | None]:
    """The camera roles in effect for a registry: the station in use's, else the camera setup's."""
    selected = registry.selected
    return dict(selected.camera_roles if selected is not None else setup.camera_roles)


def _effective_labels(registry: StationRegistry, setup: OperatorSettings) -> dict[str, str]:
    """The port labels that go with the roles in effect: the station in use's, else the camera setup's."""
    selected = registry.selected
    return dict(selected.camera_labels if selected is not None else setup.camera_labels)


def _file_stat(path: Path) -> tuple[int, int, int] | None:
    """What tells one version of a file from the next without reading it; None when it cannot be looked at."""
    try:
        found = os.stat(path)
    except OSError:
        return None
    return found.st_size, found.st_mtime_ns, found.st_ino


class _LensReadings:
    """What the calibration files say of the cameras in the roles, read again only when a file changed.

    The listing is asked for every few seconds by every page, one without the control token included; each
    request then costs a look at the files' size and time, not a read of their content.
    """

    def __init__(self) -> None:
        """Nothing is read until the first listing."""
        self._key: tuple | None = None
        self._state = LensState()

    def read(self, directory: Path, roles: Mapping[str, str | None], labels: Mapping[str, str]) -> LensState:
        """The state for these roles; file work, for a worker thread."""
        # Looked at before the files are read, so a file replaced meanwhile is read again at the next request.
        stats = tuple(_file_stat(Path(directory) / name) for name in _READ_FILES)
        key = (str(directory), tuple(sorted(roles.items())), tuple(sorted(labels.items())), stats)
        if key != self._key:
            self._state, self._key = lens_state(directory, roles, labels), key
        return self._state


class StationSession(Protocol):
    """What this service needs from the live session; the application wires the real objects in."""

    def offered_cameras(self) -> frozenset[str] | None:
        """Names of the cameras the capture session offers, or None before a session has been accepted."""

    def change_blocked(self) -> str | None:
        """Why the station in use cannot change now, or None when it can."""

    def reported_devices(self) -> frozenset[str] | None:
        """The tracking devices the capture session reports, by the names a station requires them under, or
        None while it has reported none of its devices yet."""

    def show_label(self, label: str) -> None:
        """Publish the station label every viewer sees."""

    async def rotate_batch(self) -> None:
        """End the current recording batch so the next take opens a session with the new label; raises
        :class:`StationError` when the session cannot rotate now."""

    def renamed(self, previous: str, name: str) -> None:
        """A station was renamed, in use or not: carry its day (time and notes) over to the new name and
        remember the old one, so that what it recorded under the old name stays its own."""


class StationService:
    """One owner for the station in use: the registry, the label it implies, and the rules for changing either."""

    def __init__(
        self,
        store: StationStore,
        session: StationSession,
        default_label: str,
        *,
        streams: StreamsState | None = None,
        calibration_dir: Callable[[], Path] | None = None,
        camera_setup: Callable[[], OperatorSettings] | None = None,
        finished: Sequence[str] = (),
        video_readiness: Callable[[], Mapping[str, Any] | None] | None = None,
    ) -> None:
        """``default_label`` is the deployment's own station label, used while no station is selected.
        ``streams`` is what the launcher started each bridged camera as in this run. ``calibration_dir`` is
        where the station's calibration files are, read at each use: without it no file is read or moved.
        ``camera_setup`` reads the stored operator settings, whose camera roles are in effect while no station
        is in use; it is asked once here. ``finished`` is what a move of lens files left half-done by an
        earlier run did, as this start ended it: the first listing a holder of the control token asks for
        says it. ``video_readiness`` reads what the recorder's video source has observed of the room and each
        camera: it is relayed as it is, and the listing has no ``video`` entry without it."""
        self._store = store
        self._session = session
        self._default_label = default_label
        self._streams = streams if streams is not None else StreamsState()
        self._calibration_dir = calibration_dir
        self._video_readiness = video_readiness
        self._lenses = _LensReadings()
        # The camera setup's roles and labels, kept in memory so the gate never reads a file: read at start,
        # and replaced by every save of them, all of which go through this service.
        self._setup = camera_setup() if camera_setup is not None else OperatorSettings()
        # Why no take is recorded while a move of lens files is not ended, in the sentence that says what
        # ends it; a start is what ends one.
        self._half_done = move_in_progress(calibration_dir()) if calibration_dir is not None else None
        self._finished = tuple(finished)
        # One change at a time: a rotation awaits, and a second change must not interleave with it.
        self._changing = asyncio.Lock()
        #: The plan of the change being saved, to be made once more where its roles are saved; under the lock.
        self._plan_again: Callable[[], MovePlan] | None = None
        # True while a change to the station in use is being applied; no take is admitted meanwhile.
        self._applying = False
        self._warning: str | None = None
        self._registry = self._load()
        self._label = self._label_of(self._registry)

    def _load(self) -> StationRegistry:
        """The stored registry; one that is invalid or cannot be read starts empty with a warning the page
        shows, which also holds recording (see :meth:`block_reason`). Capture preview does not depend on
        stations, so neither stops the backend from starting. A file that is absent is no stations at all."""
        try:
            return self._store.load()
        except StationError as exc:
            logger.warning("Station registry is unreadable (%s); starting with no stations", exc.public_message)
            self._warning = "Saved stations are unreadable. Adding a station replaces them."
        except OSError as exc:
            # Not set aside on the next change, unlike an invalid file: it may be valid and merely unreadable.
            logger.warning("Station registry cannot be read (%s); starting with no stations", exc.strerror)
            self._warning = "Saved stations cannot be read. Check the registry file's permissions."
        return StationRegistry()

    def _label_of(self, registry: StationRegistry) -> str:
        """The label recordings and viewers carry for a registry: the selected station's name, else the default."""
        selected = registry.selected
        return selected.name if selected is not None else self._default_label

    @property
    def registry(self) -> StationRegistry:
        """The registry as last loaded or changed by this process."""
        return self._registry

    def label(self) -> str:
        """The station label in effect now; read each time a recording session opens."""
        return self._label

    def block_reason(self) -> str | None:
        """Why recording is not allowed for station reasons, or None.

        An empty registry blocks nothing of its own: that is the configuration-free default. Once stations
        exist, one must be selected and able to record. While the station in use is being changed nothing may
        start: the take would open a session under the label, or record against the cameras, on their way out.

        Two things hold a take whatever the registry holds, because a take recorded then would carry the
        wrong calibration: a move of lens files that is not finished, and camera roles changed under a
        running capture stack.

        A stored registry that could not be read is not an empty one. It may name a station in use and the
        devices that station requires, so recording is held, with the sentence the Station tab shows, until
        a change from that tab has replaced or reread the file.
        """
        if self._applying:
            return STATION_CHANGING
        if self._half_done is not None:
            return self._half_done
        if self._warning is not None:
            # A reason is carried without its closing full stop, which each place that prints one adds.
            return self._warning.rstrip(".")
        if not self._registry.stations:
            # No station at all: the camera setup's roles are the ones in effect.
            return self._restart_note()
        selected = self._registry.selected
        if selected is None:
            return "select a station before recording"
        problems = selected.problems(self._session.offered_cameras())
        if problems:
            return f"station {selected.name!r}: {problems[0]}"
        # The bridge's correction and the files a session carries were fixed at the start.
        return self._restart_note()

    def roles_in_effect(self) -> dict[str, str | None]:
        """The camera in each role as every program goes by it now: the station in use's roles, else the
        camera setup's. From memory."""
        return _effective_roles(self._registry, self._setup)

    def _restart_note(self) -> str | None:
        """Why the capture stack must be started again for the roles in effect: a new start would give the
        bridged streams other roles than this run was started with. None when it would not.

        With no station in use a camera setup that assigns no role at all is not compared while the run was
        started with a role for at most one stream: that is the configuration-free default, which bridges one
        camera. A run started with roles for several streams had them from a saved assignment, and one that
        has since been cleared is a change like any other. A run whose streams were all started with no role,
        while none is assigned, needs no exemption: a new start would give them none again, so nothing is held
        for it here, and its video is recorded as received under no role.
        """
        roles = self.roles_in_effect()
        launched = {name: stream.role for name, stream in self._streams.cameras.items()}
        unassigned = self._registry.selected is None and all(camera is None for camera in roles.values())
        if unassigned and sum(role is not None for role in launched.values()) <= 1:
            return None
        return restart_note(roles, launched)

    async def _lens_state(self) -> LensState:
        """What the calibration files say of the cameras in the roles in effect; nothing without a
        calibration directory. The files are looked at in a thread."""
        if self._calibration_dir is None:
            return LensState()
        roles, labels = self.roles_in_effect(), _effective_labels(self._registry, self._setup)
        return await asyncio.to_thread(self._lenses.read, self._calibration_dir(), roles, labels)

    def _cameras(
        self, offered: frozenset[str] | None, video: Mapping[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Every camera the Station tab can assign: the streams the launcher bridges in this run, in its
        order, then whatever else the capture session offers, by name. ``video`` is what the recorder's video
        source observed; a camera it observed carries that as ``video``, and one it did not has none."""
        bridged = self._streams.cameras
        others = sorted(name for name in (offered or ()) if name not in bridged)
        # The observed facts by camera name, so each listed camera is matched to its own and no other.
        seen = {entry["name"]: entry for entry in (video or {}).get("cameras", ())}
        return [
            {
                "name": name,
                "bridged": name in bridged,
                "offered": offered is not None and name in offered,
                # The number the sender's profile names the camera by; nothing here knows a port.
                "device": device_words(self._streams.capture_backend, self._streams.devices.get(name)),
                "launched_role": bridged[name].role if name in bridged else None,
                # Only what was observed in the video room; absent when the source saw nothing of this camera.
                **(
                    {"video": {key: value for key, value in seen[name].items() if key != "name"}}
                    if name in seen
                    else {}
                ),
            }
            for name in (*bridged, *others)
        ]

    async def described(self, *, private: bool, moved: Sequence[str] = ()) -> dict[str, Any]:
        """``listing`` with what assigning cameras needs: each station's port labels, every camera that can be
        assigned, whether the roles in effect wait for a new start, and what the calibration files say of the
        cameras now in those roles, which is looked up in a thread. ``moved`` is what the change this listing
        answers did to the calibration files; a plain read says nothing there, but for the first one with the
        control token (``private``) after a start that ended a move an earlier run left half-done."""
        listing = self.listing(private=private)
        for record, station in zip(listing["stations"], self._registry.stations, strict=True):
            # The port labels the station states; software reads none off a board.
            record["camera_labels"] = dict(station.camera_labels)
        # Observed, never derived: absent while the source reports nothing, so an older page is unchanged.
        video = self._video_readiness() if self._video_readiness is not None else None
        listing["cameras"] = self._cameras(self._session.offered_cameras(), video)
        if video is not None:
            # The room-wide facts; each camera's own sit on its entry in ``cameras``.
            listing["video"] = {key: value for key, value in video.items() if key != "cameras"}
        note = self._restart_note()
        # Said once, and kept for a caller that may change the roles: a page without the token is not told.
        finished: tuple[str, ...] = ()
        if private:
            finished, self._finished = self._finished, ()
        # Awaited last: everything above speaks of one moment of the registry.
        lenses = await self._lens_state()
        listing["assignment"] = {
            "restart_needed": note is not None,
            "restart_note": note,
            "lens_notes": lenses.notes,
            "moved": [*finished, *moved],
            "unconfirmed": [lens.to_json() for lens in lenses.unconfirmed],
            "half_done": self._half_done,
        }
        return listing

    def listing(self, *, private: bool) -> dict[str, Any]:
        """The wire form of the registry. ``private`` adds each station's headset address, a LAN detail shown
        only to a caller holding the control token. Answers from memory: ``described`` adds what assigning
        cameras needs."""
        offered = self._session.offered_cameras()
        reported = self._session.reported_devices()
        stations = []
        for station in self._registry.stations:
            record = {
                "id": station.station_id,
                "name": station.name,
                "camera_type": station.camera_type,
                "camera_roles": dict(station.camera_roles),
                "required_devices": list(station.required_devices),
                # What the station requires that the capture session here does not report, and so cannot be
                # connected here: the checklist holds recording for it, and the Station tab says so beforehand.
                "unreported_devices": [
                    device
                    for device in station.required_devices
                    if reported is not None and device not in reported
                ],
                "problems": station.problems(offered),
            }
            if private:
                record["headset_address"] = station.headset_address
            stations.append(record)
        listing: dict[str, Any] = {
            "stations": stations,
            "selected": self._registry.selected_id,
            "roles": list(CAMERA_ROLES),
            "camera_types": list(CAMERA_TYPES),
            # The devices a station can require, with the names the page shows for them.
            "tracking_devices": [{"id": device, "name": name} for device, name in TRACKING_DEVICES.items()],
            "label": self._label,
            "locked_reason": self._session.change_blocked(),
        }
        if self._warning is not None:
            listing["warning"] = self._warning
        return listing

    async def add(self, fields: Any) -> Station:
        """Add a station; nothing about the session in use changes, so this is allowed during a take."""
        async with self._changing:
            after, _moved = await self._persist(
                lambda registry: registry.added(fields), touches_station_in_use=False
            )
            return after.stations[-1]

    async def update(self, station_id: str, changes: Any) -> tuple[str, ...]:
        """Change one station; changing the station in use is refused while a take is recorded. ``changes``
        may carry ``unnamed``, the answers for the files that name no camera. Answers with what the change
        did to the lens files, which is nothing for a station that is not in use."""
        fields, unnamed = split_answers(changes)
        async with self._changing:
            in_use = self._registry.selected_id == station_id
            _after, moved = await self._persist(
                lambda registry: registry.updated(station_id, fields),
                touches_station_in_use=in_use,
                unnamed=unnamed,
            )
            return moved

    async def remove(self, station_id: str) -> tuple[str, ...]:
        """Delete one station; deleting the station in use leaves nothing selected, and the camera setup's
        roles in effect. Answers with what that did to the lens files. A delete carries no answers, so one
        that would ask about a file that names no camera is refused, and says where the choice can be made."""
        async with self._changing:
            in_use = self._registry.selected_id == station_id
            _after, moved = await self._persist(
                lambda registry: registry.removed(station_id),
                touches_station_in_use=in_use,
                no_answers=DELETE_CANNOT_CHOOSE,
            )
            return moved

    async def select(self, station_id: str | None, unnamed: Any = None) -> tuple[str, ...]:
        """Put a station in use, or none for None. Answers with what that did to the lens files: every
        station of this registry shares the one calibration directory, so they follow the roles then in
        effect. ``unnamed`` answers for the files that name no camera."""
        async with self._changing:
            _after, moved = await self._persist(
                lambda registry: registry.selecting(station_id), touches_station_in_use=True, unnamed=unnamed
            )
            return moved

    async def remember_headset_address(self, station_id: str, observed: str | None, address: str) -> None:
        """Keep the capture host address a connected headset is evidently using, for the station in use.

        ``station_id`` and ``observed`` are the station the caller looked at and the address it had saved
        then. The caller decided across an await, so both are checked again here: another station put in use
        meanwhile, or an address the operator just entered, is left alone.

        It changes nothing about what is recorded, so unlike an edit of the station in use it is allowed while
        a take is being written.
        """
        async with self._changing:
            selected = self._registry.selected
            if selected is None or selected.station_id != station_id or selected.headset_address != observed:
                return
            await self._persist(
                lambda registry: registry.updated(station_id, {"headset_address": address}),
                touches_station_in_use=False,
            )

    async def save_camera_setup(
        self, store: OperatorSettingsStore, changes: dict[str, Any], root: Path | None, imported: Path | None
    ) -> tuple[OperatorSettings, tuple[str, ...]]:
        """Save a change of the operator settings that names the camera roles or labels, while no station is
        in use; answers with the settings saved and what the change did to the lens files.

        The camera setup's roles are the ones in effect then, so a change of them goes by the rules of a
        change of the station in use: refused while a take is recorded, the lens files follow, and the batch
        ends. Labels alone are saved as they always were. ``changes`` may carry ``unnamed``, the answers for
        the files that name no camera.
        """
        changes, unnamed = split_answers(changes)
        async with self._changing:
            if self._registry.selected is not None:
                raise StationError(SETUP_HELD_BY_STATION)
            if "camera_roles" in changes:
                blocked = self._session.change_blocked()
                if blocked is not None:
                    raise StationError(blocked)
            # Validated in memory first: a refused change must not have rotated the batch.
            setup = {key: changes[key] for key in ("camera_roles", "camera_labels") if key in changes}
            candidate = self._setup.updated(setup)
            before, after = dict(self._setup.camera_roles), dict(candidate.camera_roles)
            plan = await self._planned(before, after, candidate.camera_labels, unnamed, saving=True)
            if plan.refusal is not None:
                raise StationError(plan.refusal)

            def through(settings: OperatorSettings, save: Callable[[], None]) -> None:
                """The settings' own save, made as the last step of moving the files; in the store's thread."""
                self._moved(plan, save, {"holder": None, "roles": dict(settings.camera_roles)})

            self._applying = before != after
            try:
                if before != after:
                    await self._session.rotate_batch()
                settings = await asyncio.to_thread(store.update, changes, root, imported, save_through=through)
            except MoveHalfDone:
                # The settings may or may not have been written: what the file holds is what is in effect.
                self._setup = await asyncio.to_thread(store.current)
                raise
            finally:
                self._applying = False
            self._setup = settings
            return settings, plan.did

    @property
    def half_done(self) -> str | None:
        """Why no take is recorded while a move of lens files is not ended, or None. From memory."""
        return self._half_done

    @contextlib.asynccontextmanager
    async def roles_held(self) -> AsyncIterator[str | None]:
        """Hold the roles in effect as they are while a calibration is installed for one of them: no change
        of them, and so no move of the files, begins until this is left. Answers with why nothing may be
        installed now, a move of lens files that is not ended, or None."""
        async with self._changing:
            yield self._half_done

    async def confirm_lenses(self, files: Any) -> tuple[str, ...]:
        """Stamp each named calibration file, which names no camera, for the camera named with it; answers
        with the sentences of what was confirmed. ``files`` is a list of ``{"file", "camera"}``: the camera
        is the one the operator was shown, and a file whose role another camera fills by now is refused, as
        is any name that is not a file waiting to be confirmed, and everything while a take is recorded.
        The batch ends, since a session keeps the files it opened with."""
        async with self._changing:
            blocked = self._session.change_blocked()
            if blocked is not None:
                raise StationError(blocked)
            if self._half_done is not None:
                raise StationError(self._half_done)
            waiting = {lens.file: lens for lens in (await self._lens_state()).unconfirmed}
            # Checked whole before any file is touched: a list that names one wrong file confirms none.
            pairs = _named_pairs(files)
            if not pairs or any(file not in waiting for file, _camera in pairs):
                raise StationError(NOT_WAITING)
            for file, camera in pairs:
                # The roles changed between the question and the answer: the answer was about another camera.
                if waiting[file].camera != camera:
                    raise StationError(waiting[file].mismatch(camera))
            labels = _effective_labels(self._registry, self._setup)
            self._applying = True
            try:
                await self._session.rotate_batch()
                return await asyncio.to_thread(self._confirmed, [waiting[file] for file, _ in pairs], labels)
            finally:
                self._applying = False

    def _confirmed(self, lenses: Sequence[Any], labels: Mapping[str, str]) -> tuple[str, ...]:
        """Stamp each waiting file for its role's camera; file work, for a worker thread."""
        try:
            # One call for the whole request: every file is prepared before the first is changed.
            return confirm_lenses(self._calibration_dir(), [(lens.file, lens.camera) for lens in lenses], labels)
        except MoveRefused as refused:
            raise StationError(str(refused)) from None

    async def preview(
        self, station_id: str | None, roles: Any, *, selecting: bool = False, unnamed: Any = None
    ) -> dict[str, Any]:
        """What saving ``roles`` for a station (the camera setup for None) would do to the calibration files,
        and why it would be refused, without changing anything. With ``selecting`` the question is what
        putting that station, or none, in use would do. A station that is not in use changes no file when it
        is edited. ``asks`` is each file that names no camera the change asks about, and ``will`` is said for
        the answers given in ``unnamed``: a file with none refuses the change until it is answered."""
        before = self.roles_in_effect()
        if selecting:
            candidate, setup, touches = self._registry.selecting(station_id), self._setup, True
        elif station_id is not None:
            candidate = self._registry.updated(station_id, {"camera_roles": roles})
            setup, touches = self._setup, station_id == self._registry.selected_id
        elif self._registry.selected is not None:
            return {"will": [], "refusal": SETUP_HELD_BY_STATION, "asks": []}
        else:
            candidate, setup, touches = self._registry, self._setup.updated({"camera_roles": roles}), True
        blocked = self._session.change_blocked() if touches else None
        if blocked is not None:
            return {"will": [], "refusal": blocked, "asks": []}
        after, labels = _effective_roles(candidate, setup), _effective_labels(candidate, setup)
        plan = await self._planned(before, after, labels, unnamed)
        return {"will": list(plan.will), "refusal": plan.refusal, "asks": [ask.to_json() for ask in plan.asks]}

    async def _planned(
        self,
        before: Mapping[str, str | None],
        after: Mapping[str, str | None],
        labels: Mapping[str, str],
        unnamed: Any = None,
        *,
        saving: bool = False,
        no_answers: str | None = None,
    ) -> MovePlan:
        """What changing the roles in effect from ``before`` to ``after`` does to the lens files, with the
        answers ``unnamed`` gives for the files that name no camera; the files are read in a thread. A change
        that leaves the roles as they are plans nothing, and neither does a service with no calibration
        directory; while a move is half-done every other one is refused. ``StationError`` for answers of a
        wrong shape, and for an answer to a file the change does not ask about."""
        if saving:
            self._plan_again = None
        try:
            if self._calibration_dir is None or dict(before) == dict(after):
                # No file is read, so none is asked about: an answer was given to another change.
                refuse_answers(unnamed)
                return MovePlan()
            if self._half_done is not None:
                return MovePlan(refusal=self._half_done)
            directory = self._calibration_dir()
            plan = await asyncio.to_thread(plan_lens_moves, directory, before, after, labels, unnamed)
            # A file that names no camera gets no answer by default: the change waits for the operator's.
            choose = choice_needed(plan, unnamed) if plan.refusal is None else None
            if choose is not None:
                # Nothing is said to stay or to follow before it is chosen.
                return replace(plan, refusal=choose + (f"; {no_answers}" if no_answers else ""), will=())
            if saving:
                # For the save of this change: the same plan, made again in the save's hold of the directory.
                self._plan_again = partial(plan_moves_in_hold, directory, before, after, labels, unnamed)
            return plan
        except MoveRefused as refused:
            raise StationError(str(refused)) from None

    def _moved(self, plan: MovePlan, save: Callable[[], None], journal: Mapping[str, Any]) -> None:
        """Carry out the plan (files answered to follow recorded as their camera's, lens files moved) and save
        the roles as the last step of it, or only save where the plan has no step; file work, for a worker
        thread. A move that fails before its commit point is a refusal with nothing changed; one that stops
        after it holds recording until a start ends it."""
        again, self._plan_again = self._plan_again, None
        if again is None and not plan.steps:
            save()
            return
        try:
            # With the directory held from the plan's second making to the save: nothing comes in between.
            apply_moves(self._calibration_dir(), plan, save, journal, again=again)
        except MoveRefused as refused:
            raise StationError(str(refused)) from None
        except MoveUnfinished as unfinished:
            self._half_done = str(unfinished)
            raise MoveHalfDone(str(unfinished)) from None

    async def _persist(
        self,
        apply: Callable[[StationRegistry], StationRegistry],
        *,
        touches_station_in_use: bool,
        unnamed: Any = None,
        no_answers: str | None = None,
    ) -> tuple[StationRegistry, tuple[str, ...]]:
        """Persist one change and apply its effect on the live session; the caller holds the change lock.
        ``unnamed`` answers for the files that name no camera. Answers with the registry saved and what the
        change did to the lens files."""
        # Refused before anything is written, so a blocked change leaves the file as it was.
        if touches_station_in_use:
            blocked = self._session.change_blocked()
            if blocked is not None:
                raise StationError(blocked)
        # Validated in memory first: a refused change must not have rotated the batch.
        candidate = apply(self._registry)
        label = self._label_of(candidate)
        relabelled = label != self._label
        # The roles in effect change with the station in use's own, and with which station that is. The lens
        # files follow them, and a change they cannot follow is refused here, before anything is touched.
        before, after = self.roles_in_effect(), _effective_roles(candidate, self._setup)
        follows = before != after
        plan = await self._planned(
            before, after, _effective_labels(candidate, self._setup), unnamed, saving=True, no_answers=no_answers
        )
        if plan.refusal is not None:
            raise StationError(plan.refusal)
        # A station that keeps its place in the registry under another name was renamed, whether or not it is
        # the one in use. Anything else that changes the label is a different station.
        names_before = {station.station_id: station.name for station in self._registry.stations}
        saved: list[StationRegistry] = []

        def save() -> None:
            """Write the registry; in a worker thread, as the last step of moving the files when any move."""
            saved.append(self._store.change(apply)[1])

        # What a start needs to finish the move, and no more: who holds the new roles, and the roles.
        journal = {"holder": candidate.selected_id, "roles": after}
        # Held across the awaits below, for every change to the station in use: a take admitted between them
        # would open a session under the old label, or record against camera assignments being replaced.
        self._applying = touches_station_in_use
        try:
            # Rotated before the file is written: a session still open under the old label must never
            # receive a take attributed to the new one, and one opened under the old roles keeps the
            # calibration files and the roles it opened with. A refused rotation refuses the whole change.
            if relabelled or follows:
                await self._session.rotate_batch()
            try:
                await asyncio.to_thread(self._moved, plan, save, journal)
            finally:
                # Also for a move that stopped after the registry was written: memory follows the file.
                if saved:
                    self._registry = saved[0]
                    self._warning = None
                    if relabelled:
                        self._label = self._label_of(saved[0])
                        # The label is live from here; what follows only keeps the day's records in step.
                        self._session.show_label(self._label)
        finally:
            self._applying = False
        after_registry = saved[0]
        for station in after_registry.stations:
            previous = names_before.get(station.station_id)
            if previous is not None and previous != station.name:
                await self._carry_day(previous, station.name)
        return after_registry, plan.did

    async def _carry_day(self, previous: str, name: str) -> None:
        """Move the renamed station's day to its new name. A failure is logged, not raised: the rename itself
        is saved and live, and refusing it now would leave the page and the registry disagreeing."""
        try:
            await asyncio.to_thread(self._session.renamed, previous, name)
        except OSError:
            logger.exception("Could not carry the day's timeline from %r to %r", previous, name)


def session_adapter(
    *,
    offered_cameras: Callable[[], frozenset[str] | None],
    change_blocked: Callable[[], str | None],
    show_label: Callable[[str], None],
    rotate_batch: Callable[[], Awaitable[None]],
    renamed: Callable[[str, str], None],
    reported_devices: Callable[[], frozenset[str] | None] = lambda: None,
) -> StationSession:
    """A :class:`StationSession` built from plain callables, so the application can bind the real monitor,
    recording context and uptime log without this module importing any of them."""

    class _Adapter:
        """The callables above, under the protocol's method names."""

        def offered_cameras(self) -> frozenset[str] | None:
            """See :class:`StationSession`."""
            return offered_cameras()

        def change_blocked(self) -> str | None:
            """See :class:`StationSession`."""
            return change_blocked()

        def reported_devices(self) -> frozenset[str] | None:
            """See :class:`StationSession`."""
            return reported_devices()

        def show_label(self, label: str) -> None:
            """See :class:`StationSession`."""
            show_label(label)

        async def rotate_batch(self) -> None:
            """See :class:`StationSession`."""
            await rotate_batch()

        def renamed(self, previous: str, name: str) -> None:
            """See :class:`StationSession`."""
            renamed(previous, name)

    return _Adapter()
