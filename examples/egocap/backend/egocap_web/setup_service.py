# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The start-of-day flow: its steps, the live station checklist, and whether station setup allows a take.

The flow is station, devices, record, wrap-up. The checklist is judged continuously from the capture session, so
there is nothing to run. With a station in use it is the recording gate: a take is refused while any item fails;
an item that only warns never holds one. A tracking device holds a take only when the station requires it. With
no stations set up nothing here gates recording, the same configuration-free default the station registry keeps;
the checklist is then advisory. One thing is not: where the camera setup assigns a camera, a calibration file
of an assigned role that names another camera than the one in the role holds a take as it does with a station in
use, since the take would carry it. A file that names no camera only warns, with a station in use or with none.
A camera setup of one camera is held by that finding alone, and never for a look at the files that has not been
made yet.

The checklist reads the calibration directory and the recording disk, which can stall on a slow mount, so it is
judged in a worker thread (:meth:`SetupService.refresh`, run as a background duty and by the route). The gate and
every other synchronous reader take the last result from memory and never touch the filesystem.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from capture_server import protocol as p

from .capture_status import CaptureStatusMonitor
from .config import CaptureStatusConfig
from .livekit_recording import unrecordable_reason
from .setup_checks import (
    CALIBRATION_ITEM,
    FAIL,
    HELD_AT_THE_TAKE,
    SYSTEM,
    CameraFact,
    CaptureFacts,
    CheckItem,
    DeviceFact,
    GloveFact,
    checklist,
    first_failure,
    first_warning,
    free_bytes_under,
    tracking_device_kind,
)
from .station_service import StationService
from .stations import Station

logger = logging.getLogger("isaaccapture.egocap.setup_service")

DONE, TODO, ATTENTION, SKIPPED = "done", "todo", "attention", "skipped"

#: How old a sample may be and still count as arriving; the same window recording readiness uses.
_FRESH_SECONDS = 2.0
#: How often the application judges the checklist afresh (see app.py's duties).
CHECKLIST_SECONDS = 1.0
#: A result older than this no longer speaks for the station: the evaluation is stuck, on a stalled disk for one.
_STALE_SECONDS = 10.0
#: Why a take is held while no current result exists: before the first one, just after the station in use
#: changed, or while an evaluation is stuck.
CHECKS_PENDING = "the station checks are being evaluated"
#: What follows a warning in the Devices step: the finding is named, and it does not stop a take from starting.
#: Say it of recording: said of takes, "not held" reads as "not kept".
NOT_BLOCKED = "recording is not blocked"


def capture_facts(
    monitor: CaptureStatusMonitor, config: CaptureStatusConfig, livekit_seen: Mapping[str, str] | None = None
) -> CaptureFacts:
    """The capture session's current state, as the checklist reads it. ``livekit_seen`` is what operator pages
    last saw of each LiveKit stream: the backend itself receives none of their video between takes."""
    native = monitor.native
    now = time.monotonic()
    status = native.latest_status
    running = native.stopped is None and native.status is not None and native.status.running
    tracking = monitor.preview.tracking()
    cameras: dict[str, CameraFact] = {}
    for camera in status.cameras if status is not None else ():
        slot = monitor.preview.camera(camera.name)
        cameras[camera.name] = CameraFact(
            connected=camera.status is p.DeviceState.CONNECTED,
            fresh=slot is not None and now - slot.received_monotonic <= _FRESH_SECONDS,
            detail=camera.error or camera.status.name.lower(),
        )
    started = native.started
    livekit = [s for s in started.streams if isinstance(s, p.LiveKitCameraStream)] if started is not None else []
    devices = status.devices if status is not None else ()
    return CaptureFacts(
        running=running,
        error=None if running else (monitor.snapshot().error_message or "capture is not running"),
        mock=started is not None and started.mode is p.CaptureMode.MOCK,
        tracking_fresh=tracking is not None and now - tracking.received_monotonic <= _FRESH_SECONDS,
        devices=tuple(
            DeviceFact(
                label=device.description or device.id,
                connected=device.status is p.DeviceState.CONNECTED,
                detail=device.error or device.status.name.lower(),
                headset=device.type == "headset",
                kind=tracking_device_kind(device.type, device.path),
                degraded=device.status is p.DeviceState.DEGRADED,
                # The session's own reason for the state: a degraded device delivers only under some.
                reason=device.reason.name,
            )
            for device in devices
            # A device switched off by configuration is not part of this station, unless it requires it.
            if device.status is not p.DeviceState.DISABLED
        ),
        disabled=tuple(
            kind
            for device in devices
            if device.status is p.DeviceState.DISABLED
            and (kind := tracking_device_kind(device.type, device.path)) is not None
        ),
        cameras=cameras,
        livekit_cameras=frozenset(stream.name for stream in livekit),
        livekit_blocked=unrecordable_reason(started, config.capture_server_url) if livekit else None,
        livekit_seen=dict(livekit_seen or {}),
    )


def reported_tracking_devices(monitor: CaptureStatusMonitor) -> frozenset[str] | None:
    """The tracking devices the capture session reports, by the names a station requires them under; None
    while no status has arrived. A device switched off in the capture configuration is not reported: it
    cannot be connected until that configuration changes."""
    status = monitor.native.latest_status
    if status is None:
        return None
    return frozenset(
        kind
        for device in status.devices
        if device.status is not p.DeviceState.DISABLED
        and (kind := tracking_device_kind(device.type, device.path)) is not None
    )


def _step(step_id: str, label: str, status: str, detail: str | None = None) -> dict[str, Any]:
    """One step of the flow in its wire form."""
    return {"id": step_id, "label": label, "status": status, "detail": detail}


@dataclass(frozen=True)
class Evaluation:
    """One judgement of the checklist: what was judged, what was found, and when."""

    #: The camera per role of the station judged, as a comparable value; None with no station in use.
    key: tuple[tuple[str, str | None], ...] | None
    facts: CaptureFacts
    items: tuple[CheckItem, ...]
    #: Monotonic time its facts were sampled, so slow file checks age it.
    at: float
    #: The tracking devices the station judged required.
    required: tuple[str, ...] = ()
    #: The camera setup's camera per role whose calibration files were judged, as a comparable value; None
    #: when they were not asked about: a station in use, or a camera setup that assigns no camera.
    setup: tuple[tuple[str, str | None], ...] | None = None

    def judged(self, station: Station | None, setup: Mapping[str, str | None] | None = None) -> bool:
        """Whether this is a judgement of ``station`` as it stands now, its cameras and what it requires, and
        with no station in use of the camera setup's roles ``setup`` whose lens files hold a take."""
        return (self.key, self.required, self.setup) == (*_judged_by(station), _roles_key(setup))


def _judged_by(station: Station | None) -> tuple[tuple[tuple[str, str | None], ...] | None, tuple[str, ...]]:
    """What the checklist judges a station by, as a comparable value: its camera per role and the tracking
    devices it requires. A change to either makes an earlier judgement another station's."""
    if station is None:
        return None, ()
    return tuple(sorted(station.camera_roles.items())), station.required_devices


def _roles_key(roles: Mapping[str, str | None] | None) -> tuple[tuple[str, str | None], ...] | None:
    """A camera per role as a comparable value; None for none."""
    return None if roles is None else tuple(sorted(roles.items()))


#: The items that hold a take with no station in use, where the camera setup assigns several cameras: the
#: calibration item, which then fails only for a file that names another camera than the one in its role, and
#: the item that stands for a checklist that could not be evaluated at all. One camera is held by the first.
_HELD_WITHOUT_A_STATION = frozenset({CALIBRATION_ITEM, "checklist"})


class SetupService:
    """The start-of-day state for the station in use, and the gate recording asks."""

    def __init__(
        self,
        *,
        facts: Callable[[], CaptureFacts],
        stations: StationService,
        calibration_dir: Callable[[], Path],
        output_root: Path,
        require_calibration: Callable[[], bool] = lambda: False,
        free_bytes: Callable[[Path], int] = lambda path: free_bytes_under(path, shutil.disk_usage),
        monotonic: Callable[[], float] = time.monotonic,
        gloves: Callable[[], GloveFact | None] = lambda: None,
        unaligned_tracking: Callable[[bool], Collection[str]] = lambda gloves: (),
    ) -> None:
        """``facts`` reads the capture session now, on the event loop, and so does ``gloves``, which says how
        the glove calibration of the operator in use stands (None at a station without gloves).
        ``calibration_dir`` and ``require_calibration`` are read at each evaluation, in its worker thread: the
        directory is an environment setting a relaunch may change, and the requirement is a setting the page
        can change. ``unaligned_tracking`` is read there too: given whether the station records gloves, it
        names the tracking sources whose missing latency keeps the takes from being time-aligned (none while
        alignment is off or the station aligns nothing)."""
        self._facts = facts
        self._unaligned_tracking = unaligned_tracking
        self._gloves = gloves
        self._stations = stations
        self._calibration_dir = calibration_dir
        self._output_root = output_root
        self._require_calibration = require_calibration
        self._free_bytes = free_bytes
        self._monotonic = monotonic
        self._latest: Evaluation | None = None
        # One evaluation at a time, so a stalled disk holds one worker thread however many callers wait.
        self._refreshing = asyncio.Lock()
        self._finished = 0
        self._last_failure: str | None = None
        # Evaluations under way, held here because the event loop keeps only weak references to tasks.
        self._evaluations: set[asyncio.Task[Evaluation]] = set()

    def _station(self) -> Station | None:
        """The station in use, or None."""
        return self._stations.registry.selected

    def _setup_roles(self) -> dict[str, str | None] | None:
        """The camera setup's roles while their calibration files are asked about: no station is in use and
        they assign a camera. None otherwise, when nothing is asked of them. From memory."""
        if self._station() is not None:
            return None
        roles = self._stations.roles_in_effect()
        return roles if any(camera is not None for camera in roles.values()) else None

    async def refresh(self) -> Evaluation:
        """Judge the checklist now and keep the result for the synchronous readers.

        The evaluation is a task of its own: a caller that goes away (a page that closed its request) leaves it
        running to keep its result, and still holding its turn, so the worker thread it waits on stays the
        only one.
        """
        task = asyncio.ensure_future(self._evaluate(self._finished))
        self._evaluations.add(task)
        task.add_done_callback(self._evaluations.discard)
        return await asyncio.shield(task)

    async def _evaluate(self, asked: int) -> Evaluation:
        """One evaluation, asked for when ``asked`` evaluations had finished.

        A caller that waited for another evaluation takes that one's result when it is for the same station:
        it finished after this caller asked, so it is as fresh as its own would be.
        """
        async with self._refreshing:
            latest = self._latest
            if latest is not None and self._finished > asked and self._speaks_now(latest):
                return latest
            # Read once: the station in use, and the camera setup, can change while the files are being read.
            station, setup = self._station(), self._setup_roles()
            key, required = _judged_by(station)
            # Stamped when the facts are sampled, not when the files answer: a stalled disk must age the result.
            sampled = self._monotonic()
            try:
                # The capture facts are plain memory and belong to the event loop; only the files leave it.
                facts = self._facts()
                items = await asyncio.to_thread(self._judged, facts, station, self._gloves(), setup)
                self._last_failure = None
            except Exception as exc:  # noqa: BLE001 -- the gate must hold with a reason, never raise
                facts = CaptureFacts()
                items = [
                    CheckItem(
                        "checklist", SYSTEM, "Station checks", FAIL, "could not be evaluated; see backend logs"
                    )
                ]
                # Logged when the cause changes, not on every evaluation, or one fault would fill the log.
                if repr(exc) != self._last_failure:
                    self._last_failure = repr(exc)
                    logger.exception("The station checklist could not be evaluated")
            self._latest = Evaluation(key, facts, tuple(items), sampled, required, _roles_key(setup))
            self._finished += 1
            return self._latest

    def _speaks_now(self, evaluation: Evaluation) -> bool:
        """Whether an evaluation is of the station in use, or the camera setup, as they stand now."""
        return evaluation.judged(self._station(), self._setup_roles())

    def _judged(
        self,
        facts: CaptureFacts,
        station: Station | None,
        gloves: GloveFact | None = None,
        setup: Mapping[str, str | None] | None = None,
    ) -> list[CheckItem]:
        """The checklist of ``station`` for these facts, or with no station in use of the camera setup's roles
        ``setup``; blocking file work, run in a worker thread."""
        return checklist(
            facts,
            dict(station.camera_roles) if station is not None else None,
            calibration_dir=self._calibration_dir(),
            output_root=self._output_root,
            free_bytes=self._free_bytes,
            require_calibration=self._require_calibration(),
            required_devices=station.required_devices if station is not None else (),
            gloves=gloves,
            setup_roles=setup,
            unaligned_tracking=self._unaligned_tracking(gloves is not None),
        )

    def _current(self) -> Evaluation | None:
        """The last evaluation while it still speaks for the station in use, else None."""
        latest = self._latest
        if latest is None or not self._speaks_now(latest):
            return None
        return latest if self._monotonic() - latest.at <= _STALE_SECONDS else None

    def headset_connected(self) -> bool:
        """Whether a headset was connected at the last evaluation, which is what shows the host address it
        was given still works. The headset is the same whichever station is in use."""
        latest = self._latest
        return latest is not None and latest.facts.headset_connected

    def block_reason(
        self, ignore: frozenset[str] = frozenset(), unused_devices: frozenset[str] = frozenset()
    ) -> str | None:
        """Why station setup does not allow a take now, or None when it does. Reads memory only: it is asked
        on the event loop, by every viewer's sender and by the uptime sample.

        ``ignore`` names checklist items, by id, whose failure does not hold this take: a calibration take is
        what produces the calibration files, so it cannot wait for them. ``unused_devices`` names tracking
        devices this take does not record with: a station's requirement of one does not hold it, as a camera
        calibration is not held for a glove. A station problem, a result that is still pending and every
        other item hold it as they hold any take.

        With no station in use the checklist advises, with one exception: where the camera setup assigns a
        camera, a calibration file of an assigned role that names another camera holds a take, from the last
        evaluation's reading of the files (``_held_by_the_setup``). A calibration take, which ignores the
        calibration item, is not held by it: it is what replaces the file.
        """
        blocked = self._stations.block_reason()
        if blocked is not None:
            return blocked
        if self._stations.registry.selected is None:
            roles = self._setup_roles()
            # The configuration-free default and a calibration take record as before: nothing is asked of
            # the files or of the last evaluation.
            if roles is None or CALIBRATION_ITEM in ignore:
                return None
            return self._held_by_the_setup(roles)
        current = self._current()
        # Held rather than guessed: a take admitted on no result could fill a disk nobody measured.
        if current is None:
            return CHECKS_PENDING
        # An item held at the take itself is not held here: this result is of a moment ago and of the
        # operator in use, and the take's own gate knows the take's operator now.
        held_here = [
            item
            for item in current.items
            if item.id not in ignore | HELD_AT_THE_TAKE and item.device not in unused_devices
        ]
        return first_failure(held_here)

    def _held_by_the_setup(self, roles: Mapping[str, str | None]) -> str | None:
        """Why the calibration files of the camera setup's roles hold a take while no station is in use, or
        None. From memory.

        Where several cameras are assigned a take waits for a current look at the files, as with a station
        in use. A camera setup of one camera waits for no look and for no checklist, as it never did: it is
        held only by what the last look at these very roles found of its own files, however long ago.
        """
        if sum(camera is not None for camera in roles.values()) > 1:
            judged = self._current()
            # Held rather than guessed: the files have not been looked at yet, or not lately.
            if judged is None:
                return CHECKS_PENDING
            return first_failure([item for item in judged.items if item.id in _HELD_WITHOUT_A_STATION])
        latest = self._latest
        # No look at these roles yet: nothing is known against the one camera's files.
        if latest is None or not self._speaks_now(latest):
            return None
        return first_failure([item for item in latest.items if item.id == CALIBRATION_ITEM])

    def status(
        self, *, took_today: bool, saved_count: int, report_saved: bool, headset_address_changed: bool
    ) -> dict[str, Any]:
        """The flow's steps, the checklist and what holds a take, for the page.

        ``took_today`` is whether the station in use has recorded a take today; ``saved_count`` is the takes
        kept in the current batch, which is only a detail of the step.
        """
        current = self._current()
        items = list(current.items) if current is not None else []
        return {
            "steps": [
                self._station_step(headset_address_changed),
                # Without a current result nothing is known about the devices; "all checks pass" would be a guess.
                self._devices_step(items)
                if current is not None
                else _step("devices", "Devices", TODO, CHECKS_PENDING),
                self._record_step(took_today, saved_count),
                _step(
                    "wrap_up", "Wrap up", DONE if report_saved else TODO, "report saved" if report_saved else None
                ),
            ],
            "checks": [item.to_json() for item in items],
            "blocked_reason": self.block_reason(),
            # Whether the checklist gates recording, or only advises (no station in use).
            "enforced": self._stations.registry.selected is not None,
        }

    def _station_step(self, headset_address_changed: bool) -> dict[str, Any]:
        """Station: skipped with no stations set up, done once the station in use can record."""
        registry = self._stations.registry
        blocked = self._stations.block_reason()
        if not registry.stations:
            # No stations because none were saved is the configuration-free default; no stations because the
            # saved ones could not be read holds recording, and the step says so.
            if blocked is None:
                return _step("station", "Station", SKIPPED, "no stations set up")
            return _step("station", "Station", ATTENTION, blocked)
        if blocked is not None:
            return _step("station", "Station", TODO if registry.selected is None else ATTENTION, blocked)
        # Advisory: a headset pointed at an address this host no longer has cannot connect.
        if headset_address_changed:
            return _step("station", "Station", ATTENTION, "this host's address changed; update the headset")
        return _step("station", "Station", DONE, self._stations.label())

    @staticmethod
    def _record_step(took_today: bool, saved_count: int) -> dict[str, Any]:
        """Record: done once the station has recorded today. The batch's own count restarts with every new
        batch and outlives midnight, so it never decides the step."""
        if not took_today:
            return _step("record", "Record", TODO)
        batch = f" · {saved_count} saved in this batch" if saved_count else ""
        return _step("record", "Record", DONE, f"recorded today{batch}")

    @staticmethod
    def _devices_step(items: list[CheckItem]) -> dict[str, Any]:
        """Devices: needs attention while any item of the checklist fails. A warning leaves the step done
        and is named in its detail, since it does not hold a take."""
        failure = first_failure(items)
        if failure is not None:
            return _step("devices", "Devices", ATTENTION, failure)
        warning = first_warning(items)
        if warning is not None:
            return _step("devices", "Devices", DONE, f"{warning}; {NOT_BLOCKED}")
        return _step("devices", "Devices", DONE, "all checks pass")
