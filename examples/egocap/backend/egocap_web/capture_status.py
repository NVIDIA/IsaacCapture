# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CaptureClient callbacks and the one immutable status value the HTTP
endpoint serves.

``CaptureStatusMonitor`` owns the backend's one capture connection: it starts
an attempt at application startup (an owned task, so FastAPI can serve the
page while connection is still in progress) and republishes an immutable
snapshot every time a lifecycle callback fires. The HTTP endpoint only ever
reads the latest published snapshot -- it never opens a connection,
starts/stops capture or polls hardware per request.

One attempt runs at a time. The monitor ends it and starts another only when
the backend itself asks: ``restart`` (the glove calibration files to load
changed) and ``release``/``resume`` (CaptureServer runs a glove calibration or
a capture session, never both). Capture the backend asked for in one of these
ways is asked for again when its start fails or its session ends by itself, at
waits that grow; the first attempt of a run that ends stays ended and is
reported.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from websockets.exceptions import WebSocketException

from capture_server import protocol as p
from capture_server.client import (
    CameraImage,
    CaptureClient,
    CaptureFrame,
    CaptureStarted,
    CaptureStatus,
    CaptureStatusType,
    CaptureStopped,
    ManusPluginConfig,
    RequestRejectedError,
    StoppedBeforeAcceptedError,
)

from .capture_preview import LatestPreviewCache
from .config import CaptureStatusConfig
from .preview_protocol import MAX_MJPEG_VIEWERS_PER_CAMERA, MAX_WS_VIEWERS, NativeFacts, without_file_names
from .reasons import quoted

_logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


class RecordingCallbacks(Protocol):
    """The synchronous hooks a recording consumer needs from accepted
    native capture lifecycle events -- duck-typed (``RecordingSessionCoordinator``
    satisfies this without either module importing the other's concrete
    type) so this module stays decoupled from recording specifics; the two
    frame/image hooks only ever forward the SAME already-validated
    callback values preview already consumes, never a second capture
    connection. ``on_capture_lost`` forwards the one terminal signal
    (see ``_on_stopped``) a recording consumer needs to know the
    attempt itself ended, independent of any frame/image ever arriving
    again -- an active take must never silently admit a normal Stop once
    its real capture source is gone."""

    # Protocol method declarations: `...` is the standard stub body, not a no-op mistake.
    def on_capture_frame(self, frame: CaptureFrame) -> None: ...
    def on_capture_image(self, image: CameraImage) -> None: ...
    def on_capture_lost(self, reason: str) -> None: ...


# How long stop() may take to actually confirm on_stopped delivery before
# this reports completion as unconfirmed rather than hanging application
# shutdown indefinitely on a native resource that failed to release.
_STOP_CONFIRMATION_TIMEOUT_S = 10.0

#: How long a start the backend itself asked for waits before it is tried again, at first and at most. The
#: server frees its one owner connection a moment after the previous one closes, so the first wait is short.
_RETRY_FIRST_S = 0.25
_RETRY_MAX_S = 5.0
#: How long a session the backend asked for must have run before it is taken to hold. Only then do the waits
#: between tries start from the first again and is the log told that capture is back: a capture stack that
#: comes up and fails moments later is the same trouble going on, and is asked for at waits that grow to the
#: longest.
_STEADY_RUN_S = 30.0
#: How many different reasons the log is told while capture does not hold. CaptureServer words the reasons, and
#: one that differs at every try must not become a line at every try.
_MAX_REASONS_LOGGED = 4

#: What the backend is doing about capture when a session it had asked for, and that had come to run, ended by
#: itself: it names no change, since whatever change asked for that session was done when the session ran.
LOST_NOTE = "capture ended and is being asked for again"
#: What is shown when a restart had ended the session and the backend began to shut down before the next was
#: asked for.
ENDED_FOR_SHUTDOWN = "the backend is shutting down, so capture is not started again"

#: What one plugin of a Begin is: its type alone, or the Manus plugin with the calibration files to load.
PluginChoice = p.PluginType | ManusPluginConfig


@dataclass(frozen=True)
class CaptureStatusResponse:
    """The one value GET /api/capture-status returns. Every field here is
    an observed fact from a real CaptureClient callback or local connection
    state -- nothing is inferred/fabricated. See ``frontend/README.md``'s
    "Response fields" table for the meaning of each member. It is read
    without the control token, by the status route, the viewers' socket and
    the station checklist, so CaptureServer's own words in it carry no glove
    calibration file's name (``without_file_names``)."""

    schema_version: int
    backend_instance_id: str
    station_label: str
    profile_label: str
    mode: p.CaptureMode | None
    session_id: str | None
    connecting: bool
    status_type: CaptureStatusType | None
    running: bool
    startup_stage: p.StartupStage | None
    message: str | None
    terminal: bool
    stop_reason: p.StopReason | None
    error_message: str | None
    status: p.StatusSnapshot | None

    def to_json(self) -> dict:
        """JSON-serializable form. ``status.updated_at_ns`` is a decimal
        string, not a JSON number, to avoid JavaScript's float-precision
        loss on large nanosecond timestamps -- every other integer here
        stays within JSON's safe-integer range."""
        return {
            "schema_version": self.schema_version,
            "backend_instance_id": self.backend_instance_id,
            "station_label": self.station_label,
            "profile_label": self.profile_label,
            "mode": None if self.mode is None else int(self.mode),
            "session_id": self.session_id,
            "connecting": self.connecting,
            "status_type": None if self.status_type is None else int(self.status_type),
            "running": self.running,
            "startup_stage": None if self.startup_stage is None else int(self.startup_stage),
            "message": self.message,
            "terminal": self.terminal,
            "stop_reason": None if self.stop_reason is None else int(self.stop_reason),
            "error_message": self.error_message,
            "status": None if self.status is None else status_snapshot_to_json(self.status),
        }


def status_snapshot_to_json(status: p.StatusSnapshot) -> dict:
    """JSON form of a StatusSnapshot for the response, adjusted for what a browser can decode."""
    data = status.to_json()
    # The wire protocol's own to_json() keeps this an ordinary JSON integer
    # (correct for a 64-bit server/client exchange); the browser decodes
    # JSON numbers as float64, which loses precision above 2**53. Convert
    # only at this HTTP boundary, not in the shared protocol serializer.
    data["updated_at_ns"] = str(data["updated_at_ns"])
    # A provider or a device words its own error, and can name the calibration file it could not apply.
    return without_file_names(data)


@dataclass(frozen=True)
class _LocalFacts:
    """Transport-local facts the HTTP response needs that are not part of
    a native CaptureClient callback: whether the pre-acceptance attempt is
    still in flight, and a local diagnostic (a pre-acceptance failure, or
    an unconfirmed-shutdown note from ``stop()``'s own timeout). Paired
    with ``NativeFacts`` by ``_derive_response`` below -- the only two
    inputs ``CaptureStatusResponse`` is ever built from."""

    connecting: bool = True
    #: Why capture is not running: a failure, or what the backend itself is doing about capture meanwhile.
    error_message: str | None = None
    # Set only by stop()'s own confirmation timeout: on_stopped never fired
    # within the bound, so native.status's last-seen `running` can no
    # longer be trusted as current -- force the response to stop claiming
    # a native attempt is still running once this backend has given up
    # waiting for it to confirm otherwise.
    stop_timed_out: bool = False


def _derive_response(
    *,
    schema_version: int,
    backend_instance_id: str,
    station_label: str,
    profile_label: str,
    native: NativeFacts,
    local: _LocalFacts,
) -> CaptureStatusResponse:
    """The one place CaptureStatusResponse is built, from native +
    transport-local facts -- every callback updates ``native``/``local``
    and calls this, rather than hand-replacing a second, independently
    maintained response value field-by-field."""
    mode = native.started.mode if native.started is not None else None
    if native.stopped is not None:
        session_id = native.stopped.session_id
    elif native.status is not None:
        session_id = native.status.session_id
    elif native.started is not None:
        session_id = native.started.session_id
    else:
        session_id = None

    if native.stopped is not None:
        # Terminal: nothing from the pre-stop CaptureStatus (status_type/
        # startup_stage/message) is still meaningful, and running is
        # always false -- see _on_stopped.
        return CaptureStatusResponse(
            schema_version=schema_version,
            backend_instance_id=backend_instance_id,
            station_label=station_label,
            profile_label=profile_label,
            mode=mode,
            session_id=session_id,
            connecting=False,
            status_type=None,
            running=False,
            startup_stage=None,
            message=None,
            terminal=True,
            stop_reason=native.stopped.reason,
            error_message=without_file_names(local.error_message or native.stopped.error_message),
            status=native.latest_status,
        )

    status = native.status
    return CaptureStatusResponse(
        schema_version=schema_version,
        backend_instance_id=backend_instance_id,
        station_label=station_label,
        profile_label=profile_label,
        mode=mode,
        session_id=session_id,
        connecting=local.connecting,
        status_type=status.type if status is not None else None,
        running=False if local.stop_timed_out else (status.running if status is not None else False),
        startup_stage=status.startup_stage if status is not None else None,
        message=without_file_names(status.message) if status is not None else None,
        terminal=False,
        stop_reason=None,
        error_message=without_file_names(local.error_message),
        status=native.latest_status,
    )


def _shown(reason: str | None) -> str:
    """A reason CaptureServer gave, as the monitor shows it and hands it on: one bounded line that names no
    path (``quoted``) and no glove calibration file, whose name is its operator's."""
    return without_file_names(quoted(reason))


def _start_failure(exc: BaseException) -> str:
    """Why a start the backend asked for did not go through, in words fit to show beside what the backend is
    doing: CaptureServer's own reason for a refusal, and no exception text for a connection that failed."""
    if isinstance(exc, RequestRejectedError):
        return _shown(str(exc))
    if isinstance(exc, OSError):
        return "the capture server cannot be reached"
    return "the capture server did not answer as expected"


@dataclass(eq=False)
class _Attempt:
    """One capture attempt of the monitor: its own client, and how it is to end.

    Compared by identity: the monitor's current attempt is the only one whose callbacks may change what is
    published, so a callback of one that was replaced is recognised and dropped.
    """

    #: The client of the session being asked for or running; a session asked for again gets a new one.
    client: CaptureClient
    #: Whether capture is asked for again when a start fails, or when a session that was accepted ends by
    #: itself; only for a start the backend asked for.
    keep_trying: bool
    #: What the backend is doing, said while this attempt has no session: the change that asked for it, until a
    #: session of it has come to run, and ``LOST_NOTE`` from then on. None for the first attempt.
    note: str | None = None
    #: Set once the session in hand is over: its terminal callback fired, or it was never accepted and gave
    #: up. Cleared when capture is asked for again.
    ended: asyncio.Event = field(default_factory=asyncio.Event)
    #: Why the accepted session ended, in words fit to show, once it has.
    end_reason: str = ""
    #: When the session in hand came to run, on the monotonic clock; None while it does not run.
    running_since: float | None = None
    #: How long the session ran, once it is over; zero for one that never came to run.
    ran_for: float = 0.0
    #: Set when the monitor ends this attempt itself, which also cuts short a wait before another try.
    withdrawn: asyncio.Event = field(default_factory=asyncio.Event)
    #: Whether the monitor ended this attempt to start another or to pause; its end is then not published.
    replaced: bool = False
    #: The task running the attempt's start, held so it is not collected and its failure can be read; set as
    #: soon as the attempt exists.
    task: asyncio.Task[None] = field(init=False)


class CaptureStatusMonitor:
    """Owns the backend's one capture attempt at a time and the latest published status.

    The published status has no state machine: each callback replaces the immutable current value. What the
    monitor does about the attempt itself is this table; a change of attempt (``restart``, ``release``,
    ``resume``, ``stop``) holds one lock and withdraws the current attempt first.

    ================  ====================================  ==============================================
    Capture is        Entered by                            Goes on to
    ================  ====================================  ==============================================
    first attempt     ``start``                             running; ended, when the start fails
    asked for         ``restart``, ``resume``               running; asked again, when the start fails
    running           CaptureServer reports the session     ended (first attempt) or asked again (any
                                                            other), when the session ends by itself
    asked again       a start or session that did not hold  asked for, after a wait that doubles up to
                                                            ``_RETRY_MAX_S`` and starts over once a
                                                            session has held for ``_STEADY_RUN_S``
    released          ``release``                           asked for, by ``resume`` or ``restart``
    ended             the first attempt not holding         asked for, by ``restart``
    ================  ====================================  ==============================================

    ``wind_down`` ends the asking again and makes ``restart`` and ``resume`` do nothing; ``stop`` is final.
    """

    def __init__(
        self,
        config: CaptureStatusConfig,
        *,
        backend_instance_id: str,
        recording: RecordingCallbacks | None = None,
    ) -> None:
        self._config = config
        # What the next attempt asks CaptureServer to start as plugins; see set_plugins().
        self._plugins: tuple[PluginChoice, ...] = ()
        self.set_plugins(config.plugins)
        # Fans each accepted callback to preview (below) AND recording
        # consumption -- both share this one native connection; this
        # module never holds two CaptureClient attempts at once. None (the
        # default) means no recording consumer exists yet -- see
        # set_recording(), used when app.py constructs the monitor before
        # the real recording consumer (which itself needs this monitor to
        # construct).
        self._recording = recording
        self._schema_version = SCHEMA_VERSION
        self._backend_instance_id = backend_instance_id
        self._station_label = config.station_label
        self._profile_label = config.profile_label
        # The attempt whose callbacks are published, or None before the first and while capture is released.
        self._attempt: _Attempt | None = None
        # The one owner value for every native CaptureClient callback fact
        # (preview_protocol.NativeFacts): replaced atomically per callback
        # via dataclasses.replace(). Paired with ``_local`` (transport-local
        # facts a native callback never carries), these two values are the
        # only inputs _derive_response()/snapshot() ever read -- there is
        # no second, independently hand-updated CaptureStatusResponse.
        self.native = NativeFacts()
        self._local = _LocalFacts()
        # Bumped only on a meaningful lifecycle/status/descriptor change
        # (on_started/on_status/on_stopped and the two never-attempted
        # paths) -- sample arrival/heartbeats never advance it, matching the
        # preview snapshot's revision contract. Also doubles as the "what
        # native observation has this viewer actually been sent" marker
        # for WS binary-send eligibility -- see preview_routes.py.
        self.revision: int = 0
        #: Counts the attempts CaptureServer accepted. A viewer's binary frames carry it, so a frame of one
        #: session is never decoded with the descriptor of the next.
        self.generation: int = 0
        self.preview = LatestPreviewCache()
        self._ws_viewer_count = 0
        self._mjpeg_viewer_counts: dict[str, int] = {}
        # Set synchronously by stop(), checked before any attempt connects
        # -- closes the race where stop() runs before the startup task has
        # had a chance to run at all (so CaptureClient.stop() would find no
        # attempt to cancel yet): once this is set, nothing connects any more.
        self._stop_requested = asyncio.Event()
        # One change of attempt at a time: a restart, a release, a resume or the final stop.
        self._changing = asyncio.Lock()
        # Why capture is released, while it is; None while an attempt is wanted.
        self._released: str | None = None
        # What the backend itself is doing about capture that keeps it from running; see ``doing``.
        self._doing: str | None = None
        # Why the start the backend asked for last did not hold, while it is being asked again; see ``retrying``.
        self._retrying: str | None = None
        # The reasons the log was told since capture the backend asked for stopped holding; empty while it holds.
        self._troubles: set[str] = set()
        # Set once the backend begins to shut down: nothing is asked for again from then on; see ``wind_down``.
        self._winding_down = False
        #: Asked when CaptureServer refuses a Begin for its configuration, with the server's reason. True means
        #: the plugins were changed (``set_plugins``) and the start is to be tried again at once; see
        #: ``_run_attempt``. None, or False, leaves the refusal to be reported as any other.
        self.on_begin_refused: Callable[[str], bool] | None = None

    def try_admit_ws_viewer(self) -> bool:
        """Reserves a WS viewer slot if under MAX_WS_VIEWERS; returns whether it was admitted."""
        if self._ws_viewer_count >= MAX_WS_VIEWERS:
            return False
        self._ws_viewer_count += 1
        return True

    def release_ws_viewer(self) -> None:
        """Releases one previously-admitted WS viewer slot."""
        self._ws_viewer_count = max(0, self._ws_viewer_count - 1)

    def try_admit_mjpeg_viewer(self, camera_name: str) -> bool:
        """Reserves an MJPEG viewer slot for one camera if under the per-camera cap."""
        count = self._mjpeg_viewer_counts.get(camera_name, 0)
        if count >= MAX_MJPEG_VIEWERS_PER_CAMERA:
            return False
        self._mjpeg_viewer_counts[camera_name] = count + 1
        return True

    def release_mjpeg_viewer(self, camera_name: str) -> None:
        """Releases one previously-admitted MJPEG viewer slot for one camera."""
        count = self._mjpeg_viewer_counts.get(camera_name, 0)
        self._mjpeg_viewer_counts[camera_name] = max(0, count - 1)

    def snapshot(self) -> CaptureStatusResponse:
        """Returns the current immutable value, derived fresh from
        ``self.native``/``self._local``. Never awaits, never touches the
        network -- exactly what the HTTP endpoint needs per request."""
        return _derive_response(
            schema_version=self._schema_version,
            backend_instance_id=self._backend_instance_id,
            station_label=self._station_label,
            profile_label=self._profile_label,
            native=self.native,
            local=self._local,
        )

    @property
    def tracking_descriptor(self) -> p.TrackingStream | None:
        """The accepted tracking stream descriptor, if any."""
        if self.native.started is None:
            return None
        for stream in self.native.started.streams:
            if isinstance(stream, p.TrackingStream):
                return stream
        return None

    @property
    def camera_descriptors(self) -> tuple[p.CameraStream, ...]:
        """The accepted camera stream descriptors, if any."""
        if self.native.started is None:
            return ()
        return tuple(s for s in self.native.started.streams if isinstance(s, p.CameraStream))

    def offered_camera_names(self) -> frozenset[str] | None:
        """Names of every camera the accepted session offers, CaptureServer's own and LiveKit streams alike;
        None before a session has been accepted, when what it offers is not known yet."""
        if self.native.started is None:
            return None
        return frozenset(
            s.name for s in self.native.started.streams if isinstance(s, (p.CameraStream, p.LiveKitCameraStream))
        )

    def camera_size(self, name: str | None) -> tuple[int, int] | None:
        """The size of the picture the accepted session says the camera ``name`` sends, which is the size
        recorded: a CaptureServer camera's or a LiveKit stream's. None before a session has been accepted,
        for a camera it does not offer, and for a stream that states no size."""
        started = self.native.started
        for stream in started.streams if started is not None else ():
            offered = isinstance(stream, (p.CameraStream, p.LiveKitCameraStream)) and stream.name == name
            if offered and stream.width is not None and stream.height is not None:
                return (stream.width, stream.height)
        return None

    def livekit_stream(self, name: str | None) -> p.LiveKitCameraStream | None:
        """The LiveKit stream the accepted session offers under the camera name ``name``; None before a
        session has been accepted and for a camera that does not arrive over LiveKit."""
        started = self.native.started
        for stream in started.streams if started is not None else ():
            if isinstance(stream, p.LiveKitCameraStream) and stream.name == name:
                return stream
        return None

    async def run_network_check(self) -> None:
        """Ask CaptureServer to run its camera delivery check again; the result arrives in the next status."""
        attempt = self._attempt
        if attempt is None:
            raise RuntimeError("run_network_check needs an accepted capture session")
        await attempt.client.run_network_check()

    def set_station_label(self, label: str) -> None:
        """Replaces the station label every status and preview snapshot carries. The revision advances so
        each viewer is sent the change, the same as any other lifecycle fact."""
        if label == self._station_label:
            return
        self._station_label = label
        self.revision += 1

    def camera_descriptor_by_stream_id(self, stream_id: int) -> p.CameraStream | None:
        """The accepted camera descriptor advertising this stream ID, if any."""
        for cam in self.camera_descriptors:
            if cam.stream_id == stream_id:
                return cam
        return None

    def set_recording(self, recording: RecordingCallbacks) -> None:
        """Attaches the recording consumer after construction -- used when
        that consumer itself needs a reference to this monitor to build
        (e.g. its config/readiness closures read ``camera_descriptors``),
        so it cannot exist yet when this monitor is constructed."""
        self._recording = recording

    @property
    def plugins(self) -> tuple[PluginChoice, ...]:
        """The plugins the next attempt asks for; once an attempt is accepted, the ones it runs with."""
        return self._plugins

    def set_plugins(self, plugins: Sequence[PluginChoice]) -> None:
        """Chooses the plugins the next attempt asks CaptureServer to start. An attempt already accepted is
        not changed: ``restart`` is what makes a new choice take effect."""
        # Calibration changes replace the Manus request, but its selected datasets belong to this run.
        self._plugins = tuple(
            replace(plugin, datasets=self._config.manus_datasets)
            if isinstance(plugin, ManusPluginConfig)
            else ManusPluginConfig(datasets=self._config.manus_datasets)
            if plugin is p.PluginType.MANUS and self._config.manus_sensors
            else plugin
            for plugin in plugins
        )

    @property
    def released(self) -> str | None:
        """Why capture is released (see ``release``), or None while an attempt is wanted."""
        return self._released

    @property
    def doing(self) -> str | None:
        """What the backend itself is doing about capture that keeps it from running, in the words it was
        given: capture is released, or capture the backend asked for is not there yet (its start has not been
        accepted, or the session that was accepted ended and is being asked for again). Once a session a change
        asked for has come to run, that change is done: when the session ends by itself afterwards, this is
        ``LOST_NOTE`` and not the change's words. None once a session is accepted, and for the first attempt of
        a run, which ends as it ends."""
        return self._doing

    @property
    def retrying(self) -> str | None:
        """Why capture, which the backend itself asked for, is not there yet and is being asked for again:
        CaptureServer did not accept the start, or the session it accepted ended. None while a first try is
        under way and once a session is accepted. It tells a fault from a restart that is simply in progress."""
        return self._retrying

    def running_for(self) -> float | None:
        """How long the capture session in hand has been running, in seconds; None while no session runs."""
        attempt = self._attempt
        if attempt is None or attempt.running_since is None:
            return None
        return time.monotonic() - attempt.running_since

    def wind_down(self) -> None:
        """The backend is shutting down: capture is not asked for again from here on. A session that runs is
        left running until ``stop``; one that ends, or a start that fails, is not followed by another try, and
        ``restart`` and ``resume`` do nothing."""
        self._winding_down = True

    async def start(self) -> None:
        """Starts the first CaptureClient attempt in its own task, so
        the caller (FastAPI's lifespan) returns immediately and the
        application can serve the status page while connection/acceptance
        is still in progress."""
        # Not asked for again when it fails or ends, unlike what ``restart`` and ``resume`` launch. A first start
        # that does not come up is the deployment's to fix (no server, a refused configuration) and stays on the
        # page as its reason. A session the backend itself took down has nobody else to bring it back.
        self._launch(keep_trying=False, note=None)

    def _launch(self, *, keep_trying: bool, note: str | None) -> None:
        """Makes a new attempt the current one and runs its start in an owned task."""
        attempt = _Attempt(CaptureClient(self._config.capture_server_url), keep_trying, note)
        self._attempt = attempt
        attempt.task = asyncio.create_task(self._run_attempt(attempt))

    def _give_up(self, attempt: _Attempt, message: str) -> None:
        """Ends an attempt that was never accepted: no terminal callback will come for it. Its reason is
        published unless the monitor has already put another attempt, or a release, in its place."""
        attempt.ended.set()
        if attempt is self._attempt and not attempt.replaced:
            self._local = _LocalFacts(connecting=False, error_message=message)
            self.revision += 1

    async def _run_attempt(self, attempt: _Attempt) -> None:
        """Runs one attempt's start, unless stop() already ran. A pre-acceptance failure is reported as a
        local diagnostic (terminal stays false) instead of leaving the page connecting. Capture the backend
        itself asked for (``keep_trying``) is asked for again, with the reason shown meanwhile, for as long as
        it is wanted: while CaptureServer does not accept the start, and when a session it accepted ends by
        itself, as one does whose devices were not yet free. The wait before each try is twice the one before,
        up to ``_RETRY_MAX_S``, and starts from the first again only once a session has held. The first attempt
        of a run ends as it ends."""
        wait = _RETRY_FIRST_S
        # What the last try came to, once there was one; a backend that is shutting down asks no more.
        said: str | None = None
        while True:
            if self._winding_down and said is not None:
                self._give_up(attempt, said)
                return
            if self._stop_requested.is_set() or attempt.withdrawn.is_set():
                # stop() or a newer change already ran before this attempt got a turn (or between two tries)
                # -- never connect in the first place (there is nothing for CaptureClient.stop() to cancel
                # yet, and starting now would mean acquiring a capture attempt after it was asked not to).
                # No attempt was accepted, so no on_stopped will ever fire.
                self._give_up(attempt, "stopped before the capture attempt started")
                return
            try:
                await attempt.client.start(
                    sources=self._config.sources,
                    cameras=self._config.cameras,
                    plugins=self._plugins,
                    on_started=lambda started: self._on_started(attempt, started),
                    on_status=lambda status: self._on_status(attempt, status),
                    on_capture_frame=lambda frame: self._on_capture_frame(attempt, frame),
                    on_capture_image=lambda image: self._on_capture_image(attempt, image),
                    on_stopped=lambda stopped: self._on_stopped(attempt, stopped),
                )
            except (
                RequestRejectedError,
                StoppedBeforeAcceptedError,
                OSError,
                WebSocketException,
                p.ProtocolError,
            ) as exc:
                # A real pre-acceptance failure: rejected Begin, explicit stop
                # before acceptance, a transport-level failure (refused/DNS),
                # a handshake failure (refused HTTP upgrade, the server closing
                # the socket outright for a second owner connection -- code 1013
                # never produces a RequestRejected JSON reply, only a close), or
                # a malformed first message. Report it honestly as a local
                # diagnostic rather than leaving the page stuck on "Connecting"
                # forever. terminal stays False -- no SessionStopped was ever
                # actually received from the server. No attempt was ever
                # accepted, so on_stopped will never fire for this one either.
                reason = str(exc) or type(exc).__name__
                if self._begin_refusal_handled(exc):
                    # Whoever chose the plugins took the refused ones back; this is the same start, asked again.
                    continue
                if not attempt.keep_trying or isinstance(exc, StoppedBeforeAcceptedError):
                    self._give_up(attempt, reason)
                    return
                said = _start_failure(exc)
            else:
                if not attempt.keep_trying:
                    return
                # A session that held puts the trouble before it behind, and the waits start from the first
                # again. One that ends sooner is that trouble going on: it keeps the wait the tries had come to,
                # so a capture stack that comes up and fails moments later is not asked for at the first wait
                # for ever.
                if await self._held(attempt):
                    wait = _RETRY_FIRST_S
                if self._stop_requested.is_set() or attempt.withdrawn.is_set() or self._winding_down:
                    return
                # The session ended though nobody ended it. It is asked for again as a start that failed is,
                # with a client of its own.
                reason = said = attempt.end_reason
                attempt.ended.clear()
                attempt.ran_for = 0.0
                attempt.client = CaptureClient(self._config.capture_server_url)
                self.native = NativeFacts()
                self._doing = attempt.note
            if self._stop_requested.is_set() or attempt.withdrawn.is_set() or self._winding_down:
                # Not to be tried again: the top of the loop says how this attempt ends.
                continue
            # The backend gave the connection up itself and wants it back, so it keeps asking: the server may
            # still be letting go of the last session, or of a glove calibration.
            self._log_trouble(reason, said)
            # Still the current attempt: one that was replaced is withdrawn first, and left the loop above.
            self._retrying = said
            self._local = _LocalFacts(connecting=True, error_message=f"{attempt.note}; {said}; trying again")
            self.revision += 1
            try:
                await asyncio.wait_for(attempt.withdrawn.wait(), timeout=wait)
            except TimeoutError:
                pass  # the wait elapsed with nobody ending the attempt: try again
            wait = min(wait * 2, _RETRY_MAX_S)

    async def _held(self, attempt: _Attempt) -> bool:
        """Waits until the session CaptureServer accepted is over, and returns whether it held, which is to
        say ran for ``_STEADY_RUN_S``. The log is told that capture is back at the moment that much is reached,
        which can be long before the session ends."""
        while not attempt.ended.is_set():
            ran = 0.0 if attempt.running_since is None else time.monotonic() - attempt.running_since
            if ran >= _STEADY_RUN_S:
                # Only the session that is shown speaks for capture: one the monitor ended, and that
                # CaptureServer has not let go of yet, is waited out in silence.
                if attempt is self._attempt and not attempt.replaced:
                    self._log_back()
                await attempt.ended.wait()
                break
            try:
                await asyncio.wait_for(attempt.ended.wait(), timeout=_STEADY_RUN_S - ran)
            except TimeoutError:
                pass  # not over yet: look again at how long it has run, as it may not have run from the start
        return attempt.ran_for >= _STEADY_RUN_S

    def _log_trouble(self, reason: str, said: str) -> None:
        """Tells the log that capture the backend asked for does not hold: once when it stops holding, and once
        for each other reason that comes up before it holds again, up to ``_MAX_REASONS_LOGGED``. A try that
        fails for a reason the log was told adds nothing, however many such tries there are. ``said`` is the
        reason as it is shown, by which reasons are told apart; ``reason`` is what the log is given."""
        if said in self._troubles or len(self._troubles) >= _MAX_REASONS_LOGGED:
            return
        self._troubles.add(said)
        if len(self._troubles) == 1:
            _logger.warning(
                "capture the backend asked for does not hold (%s); it is asked for again until it does", reason
            )
        elif len(self._troubles) < _MAX_REASONS_LOGGED:
            _logger.warning("capture still does not hold, for another reason (%s)", reason)
        else:
            _logger.warning(
                "capture still does not hold, for another reason (%s); no further reason is logged until capture"
                " holds",
                reason,
            )

    def _log_back(self) -> None:
        """Tells the log, once, that capture the backend asked for holds again, when the log was told that it
        did not."""
        if self._troubles:
            self._troubles.clear()
            _logger.info("capture is back: its session has run for %.0f s", _STEADY_RUN_S)

    def _begin_refusal_handled(self, exc: BaseException) -> bool:
        """Whether a refused Begin was taken care of by whoever chose its plugins (``on_begin_refused``), so
        the start is asked again at once with what they chose instead."""
        refused = isinstance(exc, RequestRejectedError) and exc.reason is p.RejectionReason.INVALID_CONFIG
        if not refused or self.on_begin_refused is None:
            return False
        try:
            return bool(self.on_begin_refused(str(exc)))
        except Exception:  # noqa: BLE001 -- a fault in the chooser leaves the refusal reported as it is
            _logger.exception("on_begin_refused raised")
            return False

    def _on_started(self, attempt: _Attempt, started: CaptureStarted) -> None:
        """The attempt was accepted: publish its mode and session id (running stays false until BEGUN). An
        acceptance that arrives while the attempt is being withdrawn is dropped: what replaces it has already
        said what the backend is doing."""
        if attempt is not self._attempt or attempt.replaced:
            return
        # Accepted, but not yet BEGUN -- do not set running True here even
        # though CaptureStarted.running is always False already; this is
        # the one place "accepted" becomes visible to the browser.
        self.native = replace(self.native, started=started)
        self._local = _LocalFacts(connecting=False)
        self._doing = None
        self._retrying = None
        self.generation += 1
        self.revision += 1

    def _on_status(self, attempt: _Attempt, status: CaptureStatus) -> None:
        """A STARTING, BEGUN or STATUS_CHANGE callback: replace the native status fields with what it reported."""
        if attempt is not self._attempt or attempt.replaced:
            return
        if status.running and attempt.running_since is None:
            attempt.running_since = time.monotonic()
            # The change that asked for this session is done once the session runs: should it end by itself
            # afterwards, capture was lost, and is not still being changed.
            if attempt.keep_trying:
                attempt.note = LOST_NOTE
        self.native = replace(
            self.native,
            status=status,
            latest_status=status.status if status.status is not None else self.native.latest_status,
        )
        self.revision += 1

    def _on_capture_frame(self, attempt: _Attempt, frame: CaptureFrame) -> None:
        """Retains one accepted tracking frame in the latest-sample preview
        cache, and (if a recording consumer exists) also offers it to
        recording -- both consumers share this one validated callback,
        never a second capture connection."""
        # Verify current session association: a frame from a superseded
        # attempt must never land in the preview cache.
        if attempt is not self._attempt:
            return
        if self.native.started is None or frame.session_id != self.native.started.session_id:
            return
        self.preview.set_tracking(
            sequence=frame.sequence,
            capture_time_ns=frame.capture_time_ns,
            receive_time_ns=frame.receive_time_ns,
            payload=frame.payload,
        )
        if self._recording is not None:
            try:
                self._recording.on_capture_frame(frame)
            except Exception:  # noqa: BLE001 -- a recording-side bug must never disrupt capture/preview itself
                _logger.exception("recording on_capture_frame raised")

    def _on_capture_image(self, attempt: _Attempt, image: CameraImage) -> None:
        """Retains one accepted camera image in the latest-sample preview
        cache, and (if a recording consumer exists) also offers it to
        recording."""
        if attempt is not self._attempt:
            return
        if self.native.started is None or image.session_id != self.native.started.session_id:
            return
        if image.name not in {c.name for c in self.camera_descriptors}:
            return
        self.preview.set_camera(
            image.name,
            sequence=image.sequence,
            capture_time_ns=image.capture_time_ns,
            receive_time_ns=image.receive_time_ns,
            jpeg=image.jpeg,
        )
        if self._recording is not None:
            try:
                self._recording.on_capture_image(image)
            except Exception:  # noqa: BLE001 -- a recording-side bug must never disrupt capture/preview itself
                _logger.exception("recording on_capture_image raised")

    def _on_stopped(self, attempt: _Attempt, stopped: CaptureStopped) -> None:
        """The accepted attempt ended, confirmed by the server or not: mark
        native facts terminal, and (if a recording consumer exists)
        forward this as the one terminal capture-loss signal -- an active
        take must never silently admit a normal Stop once its real
        capture source is gone. An attempt the monitor ended to start
        another, or to pause, is not published as terminal: what the
        backend is doing instead is already said."""
        how = stopped.reason.name if stopped.reason is not None else "unconfirmed"
        attempt.end_reason = (
            _shown(stopped.error_message) if stopped.error_message else f"the capture session ended ({how})"
        )
        if attempt.running_since is not None:
            attempt.ran_for = time.monotonic() - attempt.running_since
            attempt.running_since = None
        attempt.ended.set()
        if attempt is not self._attempt:
            return
        if attempt.replaced:
            self.native = NativeFacts()
        else:
            self.native = replace(
                self.native,
                stopped=stopped,
                latest_status=stopped.status if stopped.status is not None else self.native.latest_status,
            )
        self.revision += 1
        self.preview.clear()
        self._capture_lost(
            stopped.error_message or (stopped.reason.name if stopped.reason is not None else "unconfirmed")
        )

    def _capture_lost(self, reason: str) -> None:
        """Tells the recording consumer, when there is one, that the capture source of its take is gone."""
        if self._recording is None:
            return
        try:
            self._recording.on_capture_lost(reason)
        except Exception:  # noqa: BLE001 -- a recording-side bug must never disrupt capture shutdown
            _logger.exception("recording on_capture_lost raised")

    async def _withdraw(self, note: str) -> None:
        """Ends the current attempt because the backend itself wants another, or none for now, and waits,
        bounded, for it to be over. Its end is not published as a terminal stop; ``note`` says what is
        happening instead. Whoever asks holds ``_changing``."""
        attempt = self._attempt
        if attempt is None:
            return
        attempt.replaced = True
        attempt.withdrawn.set()
        await attempt.client.stop()
        try:
            await asyncio.wait_for(attempt.ended.wait(), timeout=_STOP_CONFIRMATION_TIMEOUT_S)
        except TimeoutError:
            # CaptureServer may still hold the session. A start asked next is refused until it lets go, and is
            # tried again; the take, if one somehow records, must not go on believing its source is live.
            _logger.warning("capture did not confirm its stop within %.0f s", _STOP_CONFIRMATION_TIMEOUT_S)
            self._capture_lost(note)
        # From here the attempt's late callbacks are dropped, and nothing of it is shown.
        self._attempt = None
        self.native = NativeFacts()
        self.preview.clear()
        self.revision += 1

    async def restart(self, note: str) -> None:
        """Ends the attempt in progress and starts another with the plugins chosen now (``set_plugins``).

        ``note`` is what the page shows as the reason meanwhile. Returns once the old attempt is over and the
        new one has been asked for, not once it is accepted; a start that CaptureServer does not accept yet
        is tried again until it does. The caller makes sure no take is being recorded: an attempt that ends
        under a take interrupts it. Once begun it is seen through, whatever becomes of the task that asked:
        an attempt that was ended is followed by the next, unless the backend began to shut down meanwhile
        (``wind_down``), when the old attempt is ended and no other is asked for.
        """
        await asyncio.shield(self._restart(note))

    async def _restart(self, note: str) -> None:
        """The whole of ``restart``, under the lock that orders changes of attempt."""
        async with self._changing:
            if self._stop_requested.is_set() or self._winding_down:
                return
            self._released = None
            self._doing, self._retrying = note, None
            self._local = _LocalFacts(connecting=True, error_message=note)
            self.revision += 1
            await self._withdraw(note)
            if self._stop_requested.is_set():
                return
            if self._winding_down:
                # The backend began to shut down while the old session was being ended: no other is asked for,
                # and what is shown says so in place of a restart that will not come.
                self._doing = None
                self._local = _LocalFacts(connecting=False, error_message=ENDED_FOR_SHUTDOWN)
                self.revision += 1
                return
            self._launch(keep_trying=True, note=note)

    async def release(self, note: str) -> None:
        """Ends the attempt in progress and starts none until ``resume``: CaptureServer then has no capture
        session, as a glove calibration needs. ``note`` is the reason the page shows for as long as it lasts.
        The caller makes sure no take is being recorded."""
        async with self._changing:
            if self._stop_requested.is_set():
                return
            self._released = note
            self._doing, self._retrying = note, None
            self._local = _LocalFacts(connecting=False, error_message=note)
            self.revision += 1
            await self._withdraw(note)

    async def resume(self, note: str) -> None:
        """Starts capture again after ``release``, with the plugins chosen now, and keeps asking until
        CaptureServer accepts; ``note`` is shown meanwhile. Does nothing when capture was not released, nor once
        the backend is shutting down (``wind_down``)."""
        async with self._changing:
            if self._released is None or self._stop_requested.is_set() or self._winding_down:
                return
            self._released = None
            self._doing, self._retrying = note, None
            self._local = _LocalFacts(connecting=True, error_message=note)
            self.revision += 1
            self._launch(keep_trying=True, note=note)

    async def stop(self) -> None:
        """Requests cancellation and waits, bounded, for the actual
        terminal callback -- CaptureClient.stop() returning only means the
        request was sent, not that on_stopped fired. If the bound expires,
        report the attempt's completion as unconfirmed rather than
        pretending resources were released. Final: nothing is started
        again afterwards."""
        # Set before anything else, synchronously: _run_attempt checks this
        # before it calls CaptureClient.start(), so a stop() that runs
        # before the startup task has executed at all still prevents it
        # from connecting -- see _run_attempt.
        self._stop_requested.set()
        async with self._changing:
            attempt = self._attempt
            if attempt is None:
                return
            # Also ends a wait between two tries of a start that was being asked again.
            attempt.withdrawn.set()
            await attempt.client.stop()
            try:
                await asyncio.wait_for(attempt.ended.wait(), timeout=_STOP_CONFIRMATION_TIMEOUT_S)
            except TimeoutError:
                if self.native.stopped is None:
                    self._local = replace(
                        self._local,
                        stop_timed_out=True,
                        error_message=(
                            self._local.error_message
                            or "shutdown: stop() did not confirm termination within "
                            f"{_STOP_CONFIRMATION_TIMEOUT_S:.0f}s"
                        ),
                    )
            # The attempt's own task should already be finishing/finished
            # by the time on_stopped (or this timeout) is reached; surface
            # any exception it still raised rather than silently dropping it.
            try:
                await asyncio.wait_for(attempt.task, timeout=1.0)
            except (TimeoutError, asyncio.CancelledError):
                pass  # expected: the attempt either timed out or was already cancelled
