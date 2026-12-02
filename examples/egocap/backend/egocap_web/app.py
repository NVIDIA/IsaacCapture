# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""FastAPI lifetime, the one status endpoint, and static hosting of the
built React app.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import secrets
import sys
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from capture_server.client import CaptureClient, ServerStatusQueryError
from capture_server.livekit_receiver import RECEIVER_FRAMES_PER_STREAM
from capture_server.livekit_token import API_KEY_ENV, API_SECRET_ENV, subscriber_token
from capture_server.protocol import CaptureMode
from egocap.core.data_root import calibration_dir, glove_calibration_dir
from egocap.recording.capture_qc_policy import (
    CaptureQcPolicy,
    CaptureQcPolicyError,
    capture_config_for,
    load_policy,
)
from recording_service import (
    CalibrationAsset,
    ConfigurationError,
    QcConfig,
    RecordingPhase,
    ServiceConfig,
    StateError,
    VideoSourceSpec,
)

from . import alignment_state, readiness_text
from .auto_align import AutoAligner
from .calibration_check import LiveCheckService
from .calibration_check_pictures import VideoRoom
from .calibration_frames import NewestFrames, WatchedLiveKitSource
from .calibration_moves import MoveUnfinished
from .calibration_moves import recover as recover_moves
from .calibration_routes import router as calibration_router
from .calibration_service import (
    TAKE_BEING_WRITTEN,
    CalibrationService,
    interrupted_take_waits,
    stored_camera_roles,
    stored_camera_type,
)
from .capture_preview import MAX_CAMERA_JPEG_BYTES
from .capture_status import CaptureStatusMonitor, status_snapshot_to_json
from .config import VisualizationConfig, config_from_env, visualization_from_env
from .day_report_routes import router as day_report_router
from .glove_offset_routes import hold_for_a_take as hold_glove_work_for_a_take
from .glove_offset_routes import router as glove_offset_router
from .glove_routes import router as glove_router
from .glove_service import GloveService
from .host_addresses import headset_addresses
from .livekit_preview import router as livekit_preview_router
from .livekit_recording import (
    LiveKitRecordingSource,
    recordable_livekit_streams,
    sensor_capture_names,
    unrecordable_reason,
)
from .livekit_sightings import LiveKitSightings
from .network_gate import network_check_block, tested_tracks
from .operator_settings import CAMERA_ROLES, OperatorSettingsStore, operator_settings_path
from .operator_settings import router as operator_settings_router
from .preview_protocol import capture_session_facts
from .preview_routes import router as preview_router
from .recording_adapter import (
    MANUS_GLOVE_SENSORS_SPEC,
    MANUS_GLOVE_SPEC,
    MANUS_POSE_STREAMS,
    PICO_CONTROLLER_SPEC,
    PICO_POSE_STREAMS,
    RecordingAdapterError,
    validate_tracking_descriptor,
)
from .recording_command import RecordingContext, held_by_encoder, interrupted_take
from .recording_session import PRACTICE_MARKER, CoordinatorBusyError, RecordingSessionCoordinator, TaskContext
from .recordings import router as recordings_router
from .rectification_routes import router as rectification_router
from .rectification_service import RectificationService, release_planner
from .session_locks import SessionLocks
from .session_roles import SessionRoles
from .settings_routes import EffectiveSettings
from .settings_routes import router as settings_router
from .setup_routes import router as setup_router
from .setup_service import CHECKLIST_SECONDS, SetupService, capture_facts, reported_tracking_devices
from .station_config import (
    DEFAULT_VIDEO_ENCODER,
    ResolvedStation,
    StationConfigError,
    load_station_config,
    recording_output_root,
    station_config_path_from_env,
    tracking_without_latency,
)
from .station_routes import router as station_router
from .station_service import TAKE_IN_PROGRESS, StationService, journal_saver, session_adapter
from .station_uptime import DOWN, READY, RECORDING, UPTIME_DIR, UptimeLog, UptimeSampler
from .stations import TRACKING_DEVICES, StationError, StationStore, station_store_path
from .streams_state import (
    STREAMS_UNREAD_HOLDS_RECORDING,
    SessionFiles,
    StreamsState,
    streams_state_from_env,
    streams_unknown,
)
from .task_file_routes import router as task_file_router
from .upload_routes import router as upload_router
from .upload_unavailable import started as started_upload
from .viser_scene import VisualizationScene

logger = logging.getLogger(__name__)

# The built frontend's output directory (`npm run build` -> `frontend/dist/`).
# Not present in a source checkout until the frontend is built once; see
# frontend/README.md.
_FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
# The task catalogs shipped with the application (read-only; see task_files.py). EGOCAP_TASK_FILES_DIR points the
# API at another directory, for example the one the recorder reads its task library from.
_DEFAULT_TASK_FILE_ROOT = Path(__file__).resolve().parents[2] / "data" / "taskfiles"

# ONE total memory budget covering every queued/in-flight copy this
# pipeline holds AT ONCE, together: the per-take ingress's own raw queue,
# one raw+decoded pair held live during conversion, the real service's own
# decoded-sample queue, AND the service's own writer in-flight copy (the
# one sample it has dequeued and is actively encoding/writing). Sized
# independently, each of these would look individually reasonable while
# still summing to far more memory than intended -- see
# _recording_config_factory below for how the decoded-queue capacity is
# derived from what's left after the raw side's own reservation. The
# LiveKit streams' own ingress share and receiver queues are added on top
# per take (they scale with the stream geometry), not carved out of this.
_RECORDING_QUEUE_MEMORY_BUDGET_BYTES = 256 * 1024 * 1024

# RecordingIngress's own raw-item queue, per take -- items queued here are
# the UNconverted CaptureFrame/CameraImage values. It is bounded by bytes,
# not item count: _INGRESS_QUEUE_BYTES of actual compressed JPEG / tracking
# blob (a typical camera frame is a few hundred KB, so this holds seconds
# of 60 Hz tracking plus two or three 30 fps cameras, where an 8-slot count
# held ~50 ms). _INGRESS_QUEUE_CAPACITY is only a safety cap on item count.
# The reservation adds one raw item held live in the executor during
# conversion: MAX_CAMERA_JPEG_BYTES (capture_preview.py's own cap), or a
# LiveKit stream's decoded frame when that is larger.
_INGRESS_QUEUE_BYTES = 64 * 1024 * 1024
_INGRESS_QUEUE_CAPACITY = 4096
#: How long shutdown waits for queued time alignments before leaving them for the next start.
_ALIGNER_SHUTDOWN_SECONDS = 30.0
# LiveKit frames are decoded RGB (megabytes each, ~15 MB at 2560x1984), so
# the JPEG allowance above holds only a few and a short consumer stall would
# fail the take. Each recordable stream therefore adds this many of its own
# frames to the ingress queue, and the receiver's queues (see
# livekit_receiver.RECEIVER_FRAMES_PER_STREAM) are added to the total budget.
_LIVEKIT_INGRESS_FRAMES_PER_STREAM = 6
# A take begins at the press, and its ingress holds each stream's decoded frames while the take's files are
# opened and its encoders start. The ingress is given room for this long of every stream at its own rate; a start
# that outlasts it is refused, in words, with nothing left recording.
_LIVEKIT_START_HOLD_SECONDS = 0.5


def _livekit_frame_bytes(started: Any) -> list[int]:
    """Decoded RGB size of one frame of each LiveKit stream a take would record."""
    return [s.width * s.height * 3 for s in recordable_livekit_streams(started)]


def _livekit_ingress_bytes(started: Any) -> int:
    """Extra raw-ingress bytes the recordable LiveKit streams need: a few frames of each for a consumer that
    stalls a moment, or what each sends while a take's files are opened, whichever is more."""
    return sum(
        s.width
        * s.height
        * 3
        * max(_LIVEKIT_INGRESS_FRAMES_PER_STREAM, math.ceil(s.fps * _LIVEKIT_START_HOLD_SECONDS))
        for s in recordable_livekit_streams(started)
    )


def _livekit_receiver_bytes(started: Any) -> int:
    """Worst-case bytes the LiveKit receiver's own queues pin for the recordable streams."""
    return sum(_livekit_frame_bytes(started)) * RECEIVER_FRAMES_PER_STREAM


def _ingress_queue_bytes(started: Any) -> int:
    """The raw-ingress byte bound of a take: the JPEG/tracking allowance plus the LiveKit frames' share."""
    return _INGRESS_QUEUE_BYTES + _livekit_ingress_bytes(started)


def _recording_output_root(station_data_dir: Path | None = None) -> Path:
    """Server-owned recording output location -- an operator/deployment
    setting, never something the browser supplies (see config.py's own
    docstring for the same rule applied to capture configuration). Resolves
    from the station YAML's ``recording.data_dir`` when configured, else the
    fixed development default."""
    return recording_output_root(station_data_dir)


# Per-station calibration files copied into every new session (and, once there, into each
# routed group) when present at EGOCAP_CALIBRATION_DIR. Calibration files are optional unless
# the deployment requires them: the copy never fails for a missing one (required=False), and a
# station in use is held from recording only while the operator setting require_calibration is
# on (see setup_checks.py).
_STATION_CALIBRATION_FILES = (
    "head_camera_intrinsics.json",
    "head_camera_extrinsics.json",
    "wrist_calibration_offsets.json",
    "left_wrist_camera_intrinsics.json",
    "right_wrist_camera_intrinsics.json",
    "camera_latency.json",
)
# Those of them whose name is no part of the configuration a take is held to when it is finished later. The
# latency file changes nothing about how a session's data is read, and a station upgraded to a build that names
# it must still recover the takes it left waiting. A file added to the list above after takes were recorded
# without it belongs here too, or every such take is stranded.
_OUTSIDE_CONFIGURATION = frozenset({"camera_latency.json"})


def _station_calibration_assets() -> tuple[CalibrationAsset, ...]:
    """The station's calibration files, resolved fresh from EGOCAP_CALIBRATION_DIR each call."""
    source_dir = calibration_dir()
    return tuple(
        CalibrationAsset(
            name=name,
            path=source_dir / name,
            required=False,
            in_configuration=name not in _OUTSIDE_CONFIGURATION,
        )
        for name in _STATION_CALIBRATION_FILES
    )


def _session_calibration_assets(
    session_files: SessionFiles | None = None, *, opens_sessions: bool = True
) -> tuple[CalibrationAsset, ...]:
    """The calibration files a new session copies: the station's, and in a run that corrects a camera's video
    the run's own (``session_files``): its record of what was done to each camera's picture and, for each
    corrected camera's role, the corrected camera and the lens it was built from.

    A run's file takes the place of the station's file of the same name, in that file's place in the order: a
    corrected role's intrinsics file then describes the recorded video. The run's files are required, unlike
    the station's: a session of corrected video that did not say so would be taken for raw video by everything
    that reads it later.

    ``opens_sessions`` says which configuration asks (see ``_recording_config_factory``). Both are answered
    the same, from memory: the files are written by the coordinator before it opens a session, never here.
    """
    station = _station_calibration_assets()
    if session_files is None:
        return station
    # From memory: the coordinator has the copies written again, in a thread, before it asks for this
    # (``before_session_opens``). What cannot be had is the recorder's to refuse this session over, and holds
    # every take after it in the tools' own words (``_held_without_session_files``).
    run = {
        file.name: CalibrationAsset(name=file.name, path=file.source, required=True)
        for file in session_files.files
    }
    return tuple(run.pop(asset.name, asset) for asset in station) + tuple(run.values())


def _held_while_streams_unknown(
    streams: StreamsState, check: Callable[[], tuple[bool, str | None]]
) -> Callable[[], tuple[bool, str | None]]:
    """The recording readiness check for a run whose launcher named a report of the camera streams that could
    not be used: no take is ready, with the reason, since a take recorded then could not say whether its video
    is corrected. Any other run is checked as it was."""
    if not streams_unknown(streams):
        return check

    def held() -> tuple[bool, str | None]:
        """Never ready, for the whole run: what the bridge does cannot change under a running backend."""
        return False, STREAMS_UNREAD_HOLDS_RECORDING

    return held


def _held_without_session_files(
    session_files: SessionFiles, check: Callable[[], tuple[bool, str | None]]
) -> Callable[[], tuple[bool, str | None]]:
    """The recording readiness check for a run whose sessions carry files of its own: no take is ready while
    one of those files could not be had, with the sentence that says so. The recorder would refuse the session
    too, in words that name the file's directory. A run that corrects nothing is checked as it was."""
    if not session_files.files:
        return check

    def held() -> tuple[bool, str | None]:
        """Not ready while the last look for the run's files found one missing; from memory."""
        problem = session_files.problem
        return check() if problem is None else (False, problem)

    return held


#: Names another capture-QC defaults file for a site; unset reads the one shipped with the recording package.
QC_CONFIG_ENV = "EGOCAP_QC_CONFIG"
#: The public reason new recordings are blocked while the capture-QC thresholds cannot be read. The cause, which
#: can hold a file name and parser text, stays in the backend log.
QC_CONFIG_INVALID = "quality-check configuration is invalid; see backend logs"


def _qc_config_path_from_env() -> Path | None:
    """The capture-QC defaults file a site configured, or None for the shipped one."""
    raw = os.environ.get(QC_CONFIG_ENV)
    return Path(raw).expanduser() if raw else None


def _load_qc_policy(station: ResolvedStation | None) -> tuple[CaptureQcPolicy | None, str | None]:
    """The station's capture-QC policy and, when it cannot be read, the public reason recording is blocked.

    A bad file is never replaced by the built-in values: thresholds decide what happens to recorded media, so a
    take must not be judged by numbers nobody chose.
    """
    try:
        return load_policy(_qc_config_path_from_env(), station.data_check if station is not None else None), None
    except CaptureQcPolicyError as exc:
        logger.error("capture-QC configuration failed; new recording is blocked: %s", exc)
        return None, QC_CONFIG_INVALID


def _held_while_video_not_ready(
    video_problem: Callable[[], str | None], check: Callable[[], tuple[bool, str | None]]
) -> Callable[[], tuple[bool, str | None]]:
    """The recording readiness check with the recorder's place in the video room: a take is not ready while
    the recorder is joining the room, reconnecting to it, or a camera's video has stopped arriving. Capture's
    own reason comes first: the room is joined only for a session that runs."""

    def held() -> tuple[bool, str | None]:
        """Not ready while the video is not; from memory."""
        ready, reason = check()
        if not ready:
            return ready, reason
        problem = video_problem()
        return (True, None) if problem is None else (False, problem)

    return held


def _held_while_capture_changes(
    note: Callable[[], str | None], check: Callable[[], tuple[bool, str | None]]
) -> Callable[[], tuple[bool, str | None]]:
    """The recording readiness check while the backend itself keeps capture from running (it restarts with
    another operator's glove calibration, or the gloves are being calibrated): no take is ready, and the
    reason is what the backend is doing, not the missing tracking that follows from it."""

    def held() -> tuple[bool, str | None]:
        """Not ready while ``note`` says the backend is at it; from memory."""
        doing = note()
        return check() if doing is None else (False, doing)

    return held


def _capture_change_blocked(coordinator: RecordingSessionCoordinator) -> str | None:
    """Why capture may not be restarted or given up now, in the calibration tools' own words: a take is being
    recorded, a recording command is still running, or an interrupted take waits to be dealt with."""
    waits = interrupted_take_waits(coordinator)
    if waits is not None:
        return waits
    snapshot = coordinator.snapshot()
    writing = snapshot.service is not None and snapshot.service.episode is not None
    return TAKE_BEING_WRITTEN if writing or snapshot.active_operation is not None else None


def _recorder_livekit_token(room: str) -> str:
    """A viewer-capability token (subscribe and data messages, no media) for the recorder's LiveKit connection."""
    api_key, signing_key = os.environ.get(API_KEY_ENV, ""), os.environ.get(API_SECRET_ENV, "")
    if not api_key or not signing_key:
        raise RuntimeError(f"{API_KEY_ENV} and {API_SECRET_ENV} must be set to record LiveKit video")
    return subscriber_token(api_key=api_key, signing_key=signing_key, room=room, now=int(time.time()))


def _recording_config_factory(
    monitor: CaptureStatusMonitor,
    station_label: str | None | Callable[[], str | None],
    output_root: Path,
    on_video_sources: Callable[[frozenset[str], frozenset[str]], None] | None = None,
    video_encoder: str = DEFAULT_VIDEO_ENCODER,
    video_encoder_options: dict[str, Any] | None = None,
    session_files: SessionFiles | None = None,
    qc_policy: CaptureQcPolicy | None = CaptureQcPolicy(),
    opens_sessions: bool = True,
    glove_assets: Callable[[], tuple[CalibrationAsset, ...]] | None = None,
    roles_record: Callable[[], tuple[CalibrationAsset, ...]] | None = None,
    manus_sensors: bool = False,
):
    """Builds the real ``ServiceConfig`` lazily, read fresh each time the
    coordinator actually opens/reopens a session (not once at import time)
    -- so it reflects whichever cameras CaptureServer has ACTUALLY accepted
    by then, not a fixed guess made before the capture attempt connected.
    Declares ``intrinsics=False`` for every camera -- per-camera
    intrinsics exist on the accepted descriptor but are not yet threaded
    through the conversion path into each submitted ``VideoSample``
    (``recording_adapter.convert_camera_image``'s ``intrinsics`` param is
    always ``None`` today); declaring a schema that doesn't require them is
    the honest choice until that plumbing is added, rather than manufacturing
    calibration values the backend doesn't actually have.

    Every camera is written with ``video_encoder`` / ``video_encoder_options`` (the station's recording writer).

    ``station_label`` may be a callable, read at each session open, so a session opened after the operator
    changes the station in use carries the new station's name.

    ``session_files`` are the files a session carries because this run corrects a camera's video; see
    ``_session_calibration_assets``. ``glove_assets``, read at each session open, are the copy of the glove
    calibration files capture runs with, at a station with gloves; for the configuration that only looks, the
    same two names with nothing to copy. ``roles_record``, read at each session open too, is the session's
    record of which camera filled each role (session_roles.py).

    ``qc_policy`` is the station's capture-QC policy, resolved once at backend start. Every camera, however it
    arrives, and the tracking pose streams are judged by it, so no take is recorded as unjudged unless the
    policy switches the checks off. None means the policy could not be read: no configuration is built, since
    one built from other thresholds would judge takes by numbers nobody chose.

    ``opens_sessions`` False is for the configuration that looks at, and resolves, the takes earlier sessions
    left pending. It names the run's files, so a take of a corrected run is found recorded under this
    configuration. Neither configuration writes them: this one is built every few seconds, during a take too,
    and a file found missing then would hold recording in the middle of that take, so the copies are written
    only where the coordinator is about to open a session (``before_session_opens``). A session reopened to
    resolve a take reads its own copies, never the run's."""

    def factory() -> ServiceConfig:
        if qc_policy is None:
            raise ConfigurationError(QC_CONFIG_INVALID)
        livekit_streams = recordable_livekit_streams(monitor.native.started)
        video_sources = tuple(
            VideoSourceSpec(
                cam.name,
                cam.width,
                cam.height,
                cam.fps,
                encoder=video_encoder,
                intrinsics=False,
                encoder_options=video_encoder_options,
            )
            for cam in monitor.camera_descriptors
        ) + tuple(
            # LiveKit cameras with a capture-time stamp and a configured size are recorded like any camera.
            VideoSourceSpec(
                s.name,
                s.width,
                s.height,
                s.fps,
                encoder=video_encoder,
                intrinsics=False,
                encoder_options=video_encoder_options,
            )
            for s in livekit_streams
        )
        if on_video_sources is not None:
            # Tells the aligner, once per session open, which cameras this session records and which of them
            # have a sensor capture time (only LiveKit streams stamped that way do).
            on_video_sources(
                frozenset(v.name for v in video_sources),
                sensor_capture_names(livekit_streams),
            )
        # A supported profile must record actual tracking AND the
        # selected cameras -- pico_controller and every configured camera
        # are required for a KEPT result. manus_glove is required only
        # where the station expects gloves: elsewhere a hand legitimately
        # going untracked (the whole-row omission policy in
        # recording_adapter.py) must not by itself invalidate an
        # otherwise-good take, and a station without gloves records no
        # glove row at all. A take exempt from the capture checks (a
        # calibration recording) is let off the glove: its tool films a
        # board, and no hand need be tracked meanwhile.
        gloves = (MANUS_GLOVE_SPEC.name,) if qc_policy.gloves_expected else ()
        required = (PICO_CONTROLLER_SPEC.name, *gloves, *(v.name for v in video_sources))
        # Which streams the checks read follows from what this session records; the thresholds are the policy's.
        capture_qc = capture_config_for(
            qc_policy, [v.name for v in video_sources], PICO_POSE_STREAMS, MANUS_POSE_STREAMS
        )
        config = ServiceConfig(
            output_root=output_root,
            numeric_sources=(
                PICO_CONTROLLER_SPEC,
                MANUS_GLOVE_SENSORS_SPEC if manus_sensors else MANUS_GLOVE_SPEC,
            ),
            video_sources=video_sources,
            qc=QcConfig(required_sources=required, capture=capture_qc, not_required_when_exempt=gloves),
            # A take the checks mark bad is finalized apart from its session where the station says so.
            quarantine=qc_policy.quarantine,
            calibration_assets=_session_calibration_assets(session_files, opens_sessions=opens_sessions)
            + (glove_assets() if glove_assets is not None else ())
            + (roles_record() if roles_record is not None else ()),
            station_label=station_label() if callable(station_label) else station_label,
        )
        largest_decoded_frame_bytes = max((cam.width * cam.height * 3 for cam in video_sources), default=0)
        if largest_decoded_frame_bytes > 0:
            # What's left of the total budget after the raw ingress side's
            # own reservation (above), minus TWO more decoded-frame copies
            # held live at once: one in the executor during conversion,
            # one in the real service's own writer (the sample it has
            # already dequeued and is actively encoding). Genuinely bounds
            # the combined worst case at _RECORDING_QUEUE_MEMORY_BUDGET_BYTES.
            started = monitor.native.started
            # The live raw item is a JPEG, or a LiveKit stream's decoded frame when that is larger.
            live_item_bytes = max([MAX_CAMERA_JPEG_BYTES, *_livekit_frame_bytes(started)])
            # Owned storage, each counted once: the raw ingress queue, the LiveKit receivers' own frame queues, and
            # the one live item. The budget is the base plus the LiveKit ingress allowance plus the receiver
            # allowance, so the receiver queues are taken out of it here and what remains is the decoded queue.
            reserved = _ingress_queue_bytes(started) + _livekit_receiver_bytes(started) + live_item_bytes
            total = (
                _RECORDING_QUEUE_MEMORY_BUDGET_BYTES
                + _livekit_ingress_bytes(started)
                + _livekit_receiver_bytes(started)
            )
            decoded_queue_budget = total - reserved - 2 * largest_decoded_frame_bytes
            capacity = decoded_queue_budget // largest_decoded_frame_bytes
            if capacity < 1:
                # A silent floor here would claim a cap that doesn't
                # actually hold -- this profile's own geometry genuinely
                # cannot fit within the stated budget; refuse rather than
                # pretend.
                raise ConfigurationError(
                    f"camera resolution ({largest_decoded_frame_bytes} bytes/decoded frame) cannot fit even "
                    f"one queued frame within the {_RECORDING_QUEUE_MEMORY_BUDGET_BYTES}-byte recording queue "
                    "memory budget"
                )
            config = replace(config, queue_capacity=capacity)
        # No camera configured keeps the dataclass default -- numeric-only
        # samples are tiny, so that default is already a conservative bound.
        return config

    return factory


#: How old a backend-local-received tracking/camera sample may be and still
#: count as "ready" -- matches preview_routes.py's own staleness threshold
#: for the same preview slots (that constant isn't exported, so this is a
#: local equivalent, not a second, differently-tuned policy).
_READINESS_STALE_SECONDS = 2.0


def _recording_readiness_check(
    monitor: CaptureStatusMonitor,
    station_config_error: str | None = None,
    capture_server_url: str | None = None,
    qc_config_error: str | None = None,
):
    """Real backend-local capture facts, injected into the coordinator --
    it never imports CaptureStatusMonitor/CaptureClient itself (see
    recording_session.py's own module docstring). Checked at start_episode
    admission (BEFORE storage ever opens -- an incompatible descriptor
    must never reach the point of recording a whole take's worth of zero
    tracking data before anyone notices), the post-await activation
    recheck inside _start_episode_impl, AND continuously on every accepted
    capture callback while a take is active (see
    RecordingSessionCoordinator._check_still_ready_while_recording), so a
    source that goes stale or becomes incompatible at any of those points
    is caught. Requires a tracking descriptor this adapter can actually
    decode, capture running, and a tracking/camera sample actually
    received within the staleness window -- not merely "ever arrived
    once."

    ``capture_server_url`` lets LiveKit recording be refused when CaptureServer is not on this machine.

    ``station_config_error``, when set, unconditionally blocks new recording
    admission with that reason -- a configured-but-invalid station YAML
    must never silently fall back to a development default, but it must
    also never prevent capture preview from running. ``qc_config_error``
    blocks the same way when the capture-QC thresholds could not be read."""

    def check() -> tuple[bool, str | None]:
        if station_config_error is not None:
            return False, station_config_error
        if qc_config_error is not None:
            return False, qc_config_error
        if monitor.tracking_descriptor is None:
            return False, readiness_text.TRACKING_NOT_ACCEPTED
        try:
            validate_tracking_descriptor(monitor.tracking_descriptor)
        except RecordingAdapterError as exc:
            return False, f"{readiness_text.TRACKING_UNSUPPORTED}: {exc}"
        if monitor.native.status is None or not monitor.native.status.running:
            return False, readiness_text.CAPTURE_NOT_RUNNING
        now = time.monotonic()
        tracking = monitor.preview.tracking()
        if tracking is None or (now - tracking.received_monotonic) > _READINESS_STALE_SECONDS:
            return False, readiness_text.TRACKING_STALE
        # An offered LiveKit stream that cannot be recorded blocks recording by name, never silently dropped.
        blocked = unrecordable_reason(monitor.native.started, capture_server_url)
        if blocked is not None:
            return False, blocked
        cameras = monitor.camera_descriptors
        # A recordable LiveKit stream is a camera too; its liveness is checked when the take prepares and
        # while it records, not by a preview sample here.
        if not cameras and not recordable_livekit_streams(monitor.native.started):
            return False, readiness_text.NO_CAMERA_SELECTED
        for cam in cameras:
            slot = monitor.preview.camera(cam.name)
            if slot is None or (now - slot.received_monotonic) > _READINESS_STALE_SECONDS:
                return False, readiness_text.camera_stale(cam.name)
        return True, None

    return check


def _capture_is_synthetic(monitor: CaptureStatusMonitor) -> bool | None:
    """Whether CaptureServer says it serves a synthetic source: its mock, or a recording it replays.

    Its own word, sent once when the capture session began, and the fact the page's mock mark is drawn from.
    CaptureServer runs wholly as one or the other, so this is true of every stream it serves. None while no
    capture session has begun.
    """
    started = monitor.native.started
    return None if started is None else started.mode is CaptureMode.MOCK


#: The recording phases in which no take is being written, so the station in use may change.
_STATION_CHANGE_PHASES = (RecordingPhase.IDLE, RecordingPhase.RECOVERY_REQUIRED, RecordingPhase.CLOSED)


def _station_change_blocked(coordinator: RecordingSessionCoordinator) -> str | None:
    """Why the station in use cannot change now: a take is being recorded or a recording command is still
    running. An interrupted take waiting for recovery does not block; it stays with the session it was in."""
    snapshot = coordinator.snapshot()
    writing = snapshot.service is not None and snapshot.service.phase not in _STATION_CHANGE_PHASES
    return TAKE_IN_PROGRESS if writing or snapshot.active_operation is not None else None


#: The reason the station is logged down while an interrupted take waits to be recovered or discarded.
INTERRUPTED_TAKE = "an interrupted take needs recovery"
#: Why a change that would start a new batch is refused while an interrupted take waits: what the take asks for.
RESOLVE_INTERRUPTED_TAKE = "recover or discard the interrupted take first"
#: The same while this backend holds a video encoder of that take: one a discard of the take stops, or one that
#: outlived a kill, which another discard may end and a restart of the backend does.
DISCARD_INTERRUPTED_TAKE = (
    "discard the interrupted take first: a video encoder of it did not confirm that it stopped"
)
RESTART_FOR_INTERRUPTED_TAKE = (
    "discard the interrupted take again first, and if that fails restart the backend: a video encoder of it "
    "was still running when it was stopped"
)
#: Why a station change is refused while the recording session cannot end its batch, by what stopped it.
STATION_CHANGE_BUSY = "the recording session is busy; finish the current take before changing stations"
STATION_CHANGE_REFUSED = "the recording session cannot change stations in its current state"

#: How often the station's state is asked for the uptime log; a take's start and end are logged this late at most.
_UPTIME_SAMPLE_SECONDS = 2.0
#: How often a connected headset's host address is compared with the one remembered for the station.
_HEADSET_MEMORY_SECONDS = 30.0
#: How often the uploader is told whether a take is being recorded: it starts nothing new this long into a take
#: at most.
_UPLOAD_OBSERVE_SECONDS = 0.25
#: How long shutdown waits for the uploader's thread. It lets go of the storage within a moment, whatever the
#: storage is doing; this bounds the rest.
_UPLOAD_SHUTDOWN_SECONDS = 2.0
#: How often the takes earlier sessions left behind are read again: whether one can be recovered depends on the
#: cameras accepted by now. After the first read a settled session is not opened again; which sessions are
#: read again every time is the reader's rule (``OutputScan``).
_PENDING_TAKES_SECONDS = 5.0
#: How often the glove service carries out what was waiting: a change of calibration files a take held back,
#: and the end of a guided calibration whose page went away.
_GLOVE_SETTLE_SECONDS = 1.0


#: The checklist items that say no more than that capture is away, or has only just come back: the capture
#: session itself, which stands for every device and camera while there is none, and the tracking samples and
#: each camera's frames, which take a moment to arrive once there is one again.
_FOLLOWS_CAPTURE = frozenset({"capture", "tracking:samples", *(f"camera:{role}" for role in CAMERA_ROLES)})


def _station_state(
    coordinator: RecordingSessionCoordinator,
    context: RecordingContext,
    stations: StationService,
    gloves: GloveService | None = None,
    setup: SetupService | None = None,
) -> tuple[str, str, str | None]:
    """The station in use and whether it is recording, ready to record, or down and why. Down means a take
    would be refused for a station, device or capture reason; a missing task or operator name is not downtime,
    and neither is capture that is away while the gloves are calibrated or another operator's glove
    calibration is loaded: the station is in use for that, and counts as ready. What does not follow from
    capture being away is logged all the same: ``setup`` is asked for the station's problems and for every
    checklist item but the ones in ``_FOLLOWS_CAPTURE`` and the rows of the tracking devices, required or
    not. A camera or a tracker cannot be seen while capture is away, so nothing is logged of them until it
    is back."""
    station = stations.label()
    service = coordinator.snapshot().service
    # An interrupted take is still the service's episode, but nothing records until it is resolved.
    if interrupted_take(service):
        return station, DOWN, INTERRUPTED_TAKE
    if service is not None and service.episode is not None:
        return station, RECORDING, None
    if gloves is not None and gloves.pausing_capture():
        # Capture is not asked: it is away, which here is no fault. A full disk or a station problem is one.
        # A tracking device the station requires is like a camera here: it cannot deliver while capture is
        # away and takes a moment once it is back, so its row is not asked either.
        blocked = (
            setup.block_reason(ignore=_FOLLOWS_CAPTURE, unused_devices=frozenset(TRACKING_DEVICES))
            if setup is not None
            else None
        )
        return (station, READY, None) if blocked is None else (station, DOWN, blocked)
    blocked = context.setup_block()
    if blocked is not None:
        return station, DOWN, blocked
    ready, reason = coordinator.readiness()
    if not ready:
        return station, DOWN, reason or "capture is not ready"
    return station, READY, None


async def _remember_headset_address(
    stations: StationService, setup: SetupService, capture_server_url: str
) -> None:
    """Keep, for the station in use, the capture host address its headset is evidently using.

    A connected headset proves it was given an address that works. The remembered one is replaced only when it
    is no longer one of the host's, so an operator's choice among several valid addresses is never overwritten.
    """
    selected = stations.registry.selected
    if selected is None or not setup.headset_connected():
        return
    candidates = await asyncio.to_thread(headset_addresses, capture_server_url)
    addresses = [candidate.address for candidate in candidates]
    if addresses and selected.headset_address not in addresses:
        # Another station may have been put in use during the await; the service checks what was seen here.
        await stations.remember_headset_address(selected.station_id, selected.headset_address, addresses[0])


async def _every(seconds: float, duty: Callable[[], Any], what: str) -> None:
    """Run a background duty at an interval for as long as the application runs. One failed pass is logged
    and the next still runs: these duties keep records, and must never take the application down."""
    failure: str | None = None
    while True:
        try:
            await duty()
            # Said once, so the log shows when a fault that was reported ended.
            if failure is not None:
                logger.info("%s is working again", what)
            failure = None
        except Exception as exc:  # noqa: BLE001 -- see the docstring
            # Logged when the cause changes, not at every pass, or a disk that stays full would fill the log.
            if repr(exc) != failure:
                failure = repr(exc)
                logger.exception("%s failed", what)
        await asyncio.sleep(seconds)


async def _rotate_batch_for_station(coordinator: RecordingSessionCoordinator) -> None:
    """Ends the current batch so the next take opens a session under the new station label. A session's
    configuration is frozen when it opens, so the label can only change between sessions.

    Refused while an interrupted take waits: it belongs to the station that recorded it, and that station is
    logged as down until the take is recovered or discarded, which the page can do before the change. The
    refusal says what that take asks for: while this backend holds a video encoder of it, a discard, or a
    restart of the backend."""
    if interrupted_take(coordinator.snapshot().service):
        held = held_by_encoder(coordinator, DISCARD_INTERRUPTED_TAKE, RESTART_FOR_INTERRUPTED_TAKE)
        raise StationError(held or RESOLVE_INTERRUPTED_TAKE)
    try:
        await coordinator.new_batch()
    except CoordinatorBusyError as exc:
        # The cause stays in the log: its text is the coordinator's own and not written for the page.
        logger.info("A station change was refused while the recording session was busy: %s", exc)
        raise StationError(STATION_CHANGE_BUSY) from exc
    except StateError as exc:
        logger.info("A station change was refused by the recording session's state: %s", exc)
        raise StationError(STATION_CHANGE_REFUSED) from exc


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Creates and starts the one CaptureStatusMonitor for the station,
    independent of any browser connecting. Multiple viewers share this
    single attempt; closing a browser tab never stops it -- only
    application shutdown does, via an explicit, confirmed stop().

    Also constructs the one RecordingSessionCoordinator (owning the real
    RecordingService) and the RecordingContext wrapping it, the same
    ownership pattern -- every WS connection shares it rather than getting
    its own, so a disconnect/reconnect never loses the active episode/
    task/totals and two simultaneous viewers can never collide on episode
    identity. The coordinator is NOT opened here -- it opens lazily on the
    first real start_episode attempt (see recording_command.py), so its
    config factory reads real, by-then-accepted camera descriptors instead
    of a fixed guess made before capture has had a chance to connect.

    Construction order resolves the real circular dependency (the
    coordinator's config/readiness closures need the monitor; the monitor's
    recording consumer needs the coordinator): the monitor is built first
    with no recording consumer, then the coordinator is built against that
    real monitor, then attached via ``set_recording``.

    Also records the fixed task-catalog directory for the read-only task-file API,
    independently of capture: a missing directory is logged and reported by that API
    (503) while the capture preview still starts.

    A deployment station YAML (``EGOCAP_STATION_CONFIG``, see station_config.py), when
    configured, is loaded exactly once here and seeds the station's label, initial
    operator/instruction, recording output root and recording writer through the same existing
    config/context mechanisms below -- not a second configuration path. A
    configured-but-invalid file is a real configuration failure, but NOT a backend
    startup crash: capture preview has nothing to do with recording configuration and
    must keep working, so the failure is instead captured as a readiness-check reason
    that blocks new recording admission (see ``_recording_readiness_check``) -- never
    silently replaced by the unset/development default. Unset ``EGOCAP_STATION_CONFIG``
    preserves today's configuration-free development workflow."""
    task_file_root = Path(os.environ.get("EGOCAP_TASK_FILES_DIR") or _DEFAULT_TASK_FILE_ROOT)
    app.state.task_file_root = task_file_root
    if not task_file_root.is_dir():
        logger.error("task file directory %s is missing; /api/task-files is unavailable", task_file_root)
    resolved_station: ResolvedStation | None = None
    # The PUBLIC reason exposed via readiness rejection -- deliberately generic: the real
    # StationConfigError text can contain the configured file's path and raw YAML-parser
    # context, which stays backend-only (see the logged line below).
    station_config_error: str | None = None
    try:
        resolved_station = load_station_config(station_config_path_from_env())
    except StationConfigError as exc:
        station_config_error = "station configuration is invalid; see backend logs"
        logger.error("station configuration failed; new recording is blocked: %s", exc)
    # Read once, like the station file: the defaults file, then the station's own section over it. With no station
    # file the defaults alone apply, so the configuration-free workflow is judged by the same rules as a station.
    qc_policy, qc_config_error = _load_qc_policy(resolved_station)
    config = config_from_env()
    # The station YAML's label wins when configured, else the fixed development default.
    if resolved_station is not None and resolved_station.station_label:
        config = replace(config, station_label=resolved_station.station_label)
    # The station YAML's video_sources become the cameras requested from CaptureServer -- an
    # explicit empty video_sources list is respected as "no cameras", same as the unconfigured
    # default and the configured-but-invalid-file case above (resolved_station stays None, so
    # config.cameras keeps its empty default -- capture preview then shows no camera tiles,
    # it is not unaffected). Each requested name must already be known to the CaptureServer
    # instance actually running (its own --camera list, mock or real) -- an unknown name rejects
    # the WHOLE Begin, not just that one camera, which also takes tracking preview down with it.
    if resolved_station is not None:
        config = replace(config, cameras=resolved_station.cameras)
    # task_text seeds the committed next-task instruction. operator seeds ONLY a prefill
    # default for the frontend's entry field (via recording_command.py's snapshot
    # "default_operator") -- start_episode's own operator parameter always replaces
    # context.operator with the browser command's own (required) operator before a take can
    # ever start (see recording_session.py's start_episode), so this seeded value is never
    # itself used to admit or attribute a take.
    initial_context = (
        TaskContext(
            task_text=resolved_station.task_description or "",
            operator=resolved_station.operator_name or "",
        )
        if resolved_station is not None
        else None
    )
    # Resolved exactly ONCE here, then shared verbatim with both the recording factory and
    # recordings.py's browse/download routes (via app.state) -- the recorder and the recordings
    # UI must never end up pointed at two different roots mid-process.
    recording_output_root = _recording_output_root(resolved_station.data_dir if resolved_station else None)
    app.state.recording_output_root = recording_output_root
    # Station roles and task choices stay under a hidden directory excluded from recording downloads.
    operator_settings_file = operator_settings_path(recording_output_root)
    app.state.operator_settings_store = OperatorSettingsStore(operator_settings_file)
    # Catalogs the operator imports from the page sit beside that file, apart from the shipped ones.
    app.state.imported_task_file_root = operator_settings_file.parent / "taskfiles"
    app.state.capture_server_url = config.capture_server_url
    monitor = CaptureStatusMonitor(config, backend_instance_id=str(uuid.uuid4()))
    # The frames the recorder is fed over LiveKit are noted on their way into a take, for the calibration
    # tools' live guide: the backend holds no other picture of a camera that arrives that way.
    decoded_frames = NewestFrames()
    livekit_source = WatchedLiveKitSource(
        LiveKitRecordingSource(
            lambda: recordable_livekit_streams(monitor.native.started),
            _recorder_livekit_token,
            tested_tracks=lambda: tested_tracks(monitor.native),
        ),
        decoded_frames,
        # A take and the live check never run together: the check ends before a take's video begins. The
        # recorder stands in the room between takes, under an identity of its own, and a check may be in the
        # room beside it then.
        before_join=lambda: app.state.calibration_check.yield_to_take(),
    )
    # In the video room from the moment a session offers streams to record, so that no take waits for a join.
    livekit_source.stand()
    # Shared by the aligner and the end-of-day correction: whichever holds a session's lock has its labels.
    session_locks = SessionLocks()
    app.state.session_locks = session_locks
    # Kept episodes are time-aligned in the background when the station configures an index camera.
    aligner = (
        AutoAligner(
            recording_output_root,
            resolved_station.alignment_index,
            session_locks,
            # The station's switch, in the operator settings; the worker reads it at each look.
            app.state.operator_settings_store.auto_align_on,
        )
        if resolved_station is not None and resolved_station.alignment_index is not None
        else None
    )
    # The day's report asks it what became of each take's alignment; None on a station that aligns nothing.
    app.state.aligner = aligner
    # The station's time today, observed rather than entered: see the sampler started below.
    station_uptime = UptimeLog(recording_output_root / UPTIME_DIR)
    app.state.station_uptime = station_uptime
    # A change of the camera roles that an earlier run left half-way through moving the lens files is ended
    # here, before anything reads a calibration file or a role: finished, since the journal is its commit, or
    # dropped when it can no longer be finished and changed no file. A journal that stays holds every take,
    # with the sentence that says what to do.
    stations_store = StationStore(station_store_path(operator_settings_file))
    moves_finished: tuple[str, ...] = ()
    try:
        moves_finished = recover_moves(
            calibration_dir(), journal_saver(stations_store, app.state.operator_settings_store)
        )
    except MoveUnfinished as unfinished:
        logger.error("A move of lens files is not ended (the lines above say why): %s", unfinished)
    # What the launcher did to each camera's stream, read once: the bridge takes its arguments only at start.
    streams = streams_state_from_env()
    # The files every session of a run that corrects a camera carries, written here once.
    session_files = SessionFiles(streams, calibration_dir)
    session_files.ensure()
    # Which camera fills each role, as every session states it; the station service below knows the roles.
    session_roles = SessionRoles(lambda: station_service.roles_in_effect(), streams)

    def recording_config(
        on_video_sources: Callable[[frozenset[str], frozenset[str]], None] | None, opens_sessions: bool = True
    ):
        """The recording configuration factory; ``on_video_sources`` is told the cameras at each build, and
        ``opens_sessions`` is False for the one that only looks at what earlier sessions left."""
        return _recording_config_factory(
            monitor,
            # Read at each session open: the station service below owns the label once it exists.
            lambda: station_service.label(),
            recording_output_root,
            on_video_sources,
            video_encoder=resolved_station.video_encoder
            if resolved_station is not None
            else DEFAULT_VIDEO_ENCODER,
            video_encoder_options=resolved_station.video_encoder_options if resolved_station is not None else None,
            manus_sensors=config.manus_sensors,
            session_files=session_files,
            qc_policy=qc_policy,
            opens_sessions=opens_sessions,
            # Read at each session open: the glove service below owns which files capture runs with. The
            # configuration that only looks names the two files and takes no copy: asking for the copy is how
            # the glove service knows which pair the open session holds.
            glove_assets=(lambda: gloves.session_assets()) if opens_sessions else (lambda: gloves.archive_names()),
            # Written when a session opens; the configuration that only looks names the file.
            roles_record=session_roles.session_asset if opens_sessions else session_roles.named,
        )

    coordinator = RecordingSessionCoordinator(
        recording_config(aligner.note_video_sources if aligner is not None else None),
        # The same configuration for looking at and resolving takes earlier sessions left pending. It is built
        # more often than a session opens, so it does not tell the aligner which cameras "the session" records
        # and does not write the run's session files again.
        scan_config_factory=recording_config(None, opens_sessions=False),
        # Every name the station in use has had, so a take left under an earlier name is still listed. Read
        # when the output is read: the station service below owns the name once it exists.
        station_names=lambda: station_uptime.all_names(station_service.label()),
        queue_capacity=_INGRESS_QUEUE_CAPACITY,
        queue_bytes=lambda: _ingress_queue_bytes(monitor.native.started),
        readiness_check=_held_while_streams_unknown(
            streams,
            _held_without_session_files(
                session_files,
                _held_while_capture_changes(
                    lambda: gloves.capture_note(),
                    _held_while_video_not_ready(
                        livekit_source.problem,
                        _recording_readiness_check(
                            monitor, station_config_error, config.capture_server_url, qc_config_error
                        ),
                    ),
                ),
            ),
        ),
        initial_context=initial_context,
        livekit_source=livekit_source,
        tracking_latency=resolved_station.latency if resolved_station is not None else None,
        # Written into each take's record when it starts: a take recorded from the mock is never uploaded.
        capture_is_synthetic=lambda: _capture_is_synthetic(monitor),
        manus_sensors=config.manus_sensors,
        capture_facts=lambda: capture_session_facts(monitor.native),
        # A practice batch stays one across a restart of the backend: nothing recorded after it becomes data
        # until the operator starts a real batch.
        practice_marker=recording_output_root / PRACTICE_MARKER,
        network_gate=lambda: network_check_block(monitor.native),
    )
    # A copy that went away since the backend started is written again before each session opens. That is file
    # work, so the coordinator does it in a thread, not in the configuration it reads on the event loop.
    coordinator.before_session_opens = session_files.ensure
    monitor.set_recording(coordinator)
    # Whose glove calibration files capture runs with, and the guided calibration; it restarts capture or gives
    # it up, so it is told when a take forbids that.
    gloves = GloveService(
        monitor=monitor,
        plugins=config.plugins,
        capture_server_url=config.capture_server_url,
        folder=glove_calibration_dir(),
        required=app.state.operator_settings_store.calibration_required,
        change_blocked=lambda: _capture_change_blocked(coordinator),
        session_open=lambda: coordinator.snapshot().service is not None,
        # The calibration service below ends a batch the way an installed calibration file does.
        rotate_batch=lambda: calibration.after_install(),
        # A copy of an operator's files that the page asks for is never written among the recordings.
        recordings=recording_output_root,
    )
    app.state.gloves = gloves
    # A take that is asked for makes its operator the one in use; the gate then says what holds the take.
    coordinator.before_take = gloves.before_take
    coordinator.operator_gate = gloves.take_gate
    # The station registry sits beside the operator settings. Its selected station names what is recorded and
    # shown; with no station selected the deployment's own label stays in effect.
    station_service = StationService(
        stations_store,
        session_adapter(
            offered_cameras=monitor.offered_camera_names,
            change_blocked=lambda: _station_change_blocked(coordinator),
            # The Station tab says when a station requires a device the capture session here does not report.
            reported_devices=lambda: reported_tracking_devices(monitor),
            show_label=monitor.set_station_label,
            rotate_batch=lambda: _rotate_batch_for_station(coordinator),
            renamed=station_uptime.rename,
        ),
        default_label=config.station_label,
        # What the launcher started each bridged camera as, and what the lens files say of the cameras now
        # in the roles: the Station tab lists both beside the assignment. The lens files follow their camera
        # when the roles in effect change, the camera setup's included.
        streams=streams,
        calibration_dir=calibration_dir,
        camera_setup=app.state.operator_settings_store.current,
        finished=moves_finished,
    )
    app.state.station_service = station_service
    monitor.set_station_label(station_service.label())
    # What operator pages see of the LiveKit cameras, each from its own reception; the recorder's own place in
    # the room is in the recording readiness.
    livekit_sightings = LiveKitSightings()
    app.state.livekit_sightings = livekit_sightings
    # The start-of-day flow: the live station checklist, which gates a take for a station in use.
    setup_service = SetupService(
        facts=lambda: capture_facts(monitor, config, livekit_sightings.seen()),
        stations=station_service,
        calibration_dir=calibration_dir,
        output_root=recording_output_root,
        require_calibration=app.state.operator_settings_store.calibration_required,
        gloves=gloves.fact,
        # Only while the station aligns its takes: with the switch off nothing is aligned whatever is set.
        unaligned_tracking=lambda with_gloves: (
            tracking_without_latency(resolved_station, gloves=with_gloves)
            if aligner is not None and app.state.operator_settings_store.auto_align_on()
            else ()
        ),
    )
    app.state.setup_service = setup_service
    # The day's report says it once when takes of the day were left without timing evidence.
    app.state.tracking_latency_unset = lambda: tracking_without_latency(
        resolved_station, gloves=gloves.fact() is not None
    )
    unset_latency = app.state.tracking_latency_unset()
    if unset_latency:
        # Said at every start, whatever the switch says: the file is what has to change.
        logger.warning(
            "Time alignment: the station file names an index camera and sets no %s for %s. Takes will be "
            'recorded and none will be time-aligned (each reads "Not needed") until it is set; setting it '
            "helps only takes recorded afterwards.",
            alignment_state.LATENCY_SETTING,
            " and ".join(unset_latency),
        )
    # The first capture attempt, with the glove calibration of the operator the station file names, if any.
    await gloves.start_capture(initial_context.operator if initial_context is not None else None)
    app.state.monitor = monitor
    # Generated once per backend process start (a restart is the only way
    # to issue a new one) and printed here -- this console line is the
    # distribution mechanism, which the operator reads off the machine
    # they started the backend on. A plain print, not logger.info: the
    # documented `uv run uvicorn` launch configures no logging, so a log
    # call here would be silently dropped.
    control_token = secrets.token_urlsafe(32)
    print(f"Recording control token for this run: {control_token}", file=sys.stderr, flush=True)
    auto_fill_operator_name = resolved_station.auto_fill_operator_name if resolved_station is not None else False
    app.state.recording_context = RecordingContext(
        coordinator=coordinator,
        control_token=control_token,
        auto_fill_operator_name=auto_fill_operator_name,
        setup_gate=setup_service.block_reason,
        # Under the last take's outcome the page says whether its time-aligned copy was made.
        alignment=aligner.last_take_state if aligner is not None else None,
        network_gate=lambda: network_check_block(monitor.native),
        run_network_check=monitor.run_network_check,
    )
    # The calibration tools record their takes through the same coordinator and gate as any other take.
    calibration = CalibrationService(
        context=app.state.recording_context,
        monitor=monitor,
        stations=station_service,
        setup_gate=setup_service.block_reason,
        calibration_dir=calibration_dir,
        output_root=recording_output_root,
        stored_roles=lambda: stored_camera_roles(app.state.operator_settings_store),
        stored_camera_type=lambda: stored_camera_type(app.state.operator_settings_store),
        streams=streams,
        session_files=session_files,
        decoded_frames=decoded_frames,
    )
    app.state.calibration = calibration
    # The live check of the installed head-camera calibration: it looks at live pictures and writes nothing.
    app.state.calibration_check = LiveCheckService(
        monitor=monitor,
        calibration_dir=calibration_dir,
        streams=streams,
        camera_for=calibration.camera_for,
        # For a head camera that arrives over LiveKit the check joins the room as the recorder does, while it runs.
        video_room=VideoRoom(
            lambda camera: monitor.livekit_stream(camera), _recorder_livekit_token, config.capture_server_url
        ),
        take_running=lambda: _station_change_blocked(coordinator) is not None,
        # A check does not run while the backend keeps capture from running: there is no tracking to judge by.
        capture_away=lambda: gloves.capture_note(),
    )

    def take_holds_background_work() -> bool:
        """Whether a take is coming or being written, so that work in the background stands aside. A take
        that was asked for can wait on the gloves before the recorder calls it under way, and holds that work
        from then; one that is refused or held lets it go on. The corrected-copy job asks the recorder for the
        second half itself, so it is passed only the first."""
        return coordinator.take_asked_for or calibration.take_in_progress() is not None

    # The glove tool's routes ask it before they prepare a session or fit one.
    app.state.take_holds_background_work = take_holds_background_work

    # The rectification tool saves what the launcher applies at the next start, and shows what this run applies.
    app.state.rectification = RectificationService(
        host=calibration,
        streams=streams,
        output_root=recording_output_root,
        take_asked=lambda: coordinator.take_asked_for,
    )

    def stand_aside_for_a_take() -> None:
        """Tell the work that competes with a take for the processor that one is about to start: a corrected
        copy being written, and a glove labelling session being prepared or fitted."""
        try:
            app.state.rectification.copies.hold_for_a_take()
        finally:
            # Told whatever the copy's hold raised: one job's fault must not leave the other running.
            hold_glove_work_for_a_take()

    # Before the first thing a take's start waits for: the gloves' look-up and their restart of capture, and
    # then the recorder's own opening.
    coordinator.on_episode_starting = stand_aside_for_a_take
    # A calibration take records under a task text of its own; the recording page has the operator's put back
    # before it publishes the task or starts a take.
    app.state.recording_context.settle_tools = calibration.settle
    # Read once here so a role is answered from the first request on; the calibration routes read them again.
    await calibration.refresh_roles()
    # The 3D view settings are read once, for the view itself and for the settings report.
    visualization_config: VisualizationConfig | None = None
    visualization_error: str | None = None
    try:
        visualization_config = visualization_from_env()
    except Exception as exc:
        visualization_error = str(exc)
    app.state.settings = EffectiveSettings(
        capture=config,
        station_path=station_config_path_from_env(),
        station=resolved_station,
        station_error=station_config_error,
        recording_output_root=recording_output_root,
        visualization=visualization_config,
        visualization_error=visualization_error,
        task_file_root=task_file_root,
        qc_policy=qc_policy,
        qc_error=qc_config_error,
    )

    # Finished batches are uploaded on a thread of the uploader's own, for as long as the backend runs. Its
    # settings live in this login's configuration directory, never among the recordings or the calibration.
    def tell(uploader: Any) -> None:
        """Tell an uploader whether a take is coming or being recorded, which is when the corrected-copy job
        stands aside too, and which session the recorder has open."""
        uploader.observe(
            recording=take_holds_background_work(),
            open_session=coordinator.open_session_id(),
            mock_capture=_capture_is_synthetic(monitor),
            practice=coordinator.practice,
        )

    def make_uploader() -> Any:
        """The uploader for this station. Its modules are imported here, inside the guarded step: they need
        the storage client's library, and a computer without it must still start and record."""
        from .upload_service import UploadService  # noqa: PLC0415
        from .upload_settings import SettingsStore  # noqa: PLC0415

        return UploadService(
            recording_output_root,
            SettingsStore(keep_out=(recording_output_root, calibration_dir())),
            # So that upload can say why kept takes go without an aligned copy; a station that aligns
            # nothing has no switch to speak of.
            auto_align=app.state.operator_settings_store.auto_align_on if aligner is not None else None,
            # So that a batch waits only for the copies the aligner will make: it passes by a take recorded
            # without the timing it goes by.
            timing_evidence=(
                (lambda final: alignment_state.timing_evidence(final, resolved_station.alignment_index))
                if aligner is not None
                else None
            ),
        )

    # Built, told and started in one guarded step: whatever fails in upload's own start (the client library,
    # its settings' place, its saved state, a thread) leaves a stand-in that says so on the page, and the
    # application starts and records all the same.
    upload = started_upload(make_uploader, tell)
    app.state.upload = upload

    async def tell_upload() -> None:
        """The uploader's periodic word from the event loop about takes."""
        tell(upload)

    # The station's state is sampled every few seconds for the uptime log.
    sampler = UptimeSampler()

    async def sample_uptime() -> None:
        """Ask what the station is doing and log it; the file write stays off the event loop."""
        observed = sampler.settle(
            *_station_state(coordinator, app.state.recording_context, station_service, gloves, setup_service)
        )
        await asyncio.to_thread(station_uptime.observe, *observed)

    # Owned by the lifespan: all stop with the application.
    duties = [
        # The gate answers from this duty's last result; a station in use is held until the first one.
        asyncio.create_task(_every(CHECKLIST_SECONDS, setup_service.refresh, "the station checklist")),
        asyncio.create_task(_every(_UPTIME_SAMPLE_SECONDS, sample_uptime, "the uptime sample")),
        asyncio.create_task(
            _every(
                _HEADSET_MEMORY_SECONDS,
                lambda: _remember_headset_address(station_service, setup_service, config.capture_server_url),
                "remembering the headset address",
            )
        ),
        # Its first pass finds what a previous run left behind; it reads manifests, so it stays off the startup
        # path and off the event loop. Later passes leave a settled session closed and read the others again,
        # by the reader's rule (``OutputScan``): not only the sessions that still hold a take.
        asyncio.create_task(
            _every(_PENDING_TAKES_SECONDS, coordinator.refresh_pending, "the list of pending takes")
        ),
        asyncio.create_task(_every(_GLOVE_SETTLE_SECONDS, gloves.settle, "the glove calibration in use")),
        # The uploader pauses while a take is being recorded; it learns that here, from the event loop.
        asyncio.create_task(_every(_UPLOAD_OBSERVE_SECONDS, tell_upload, "telling the uploader about takes")),
    ]
    aligner_task: asyncio.Task[None] | None = None
    if aligner is not None:
        coordinator.on_episode_kept = aligner.submit
        aligner_task = asyncio.create_task(aligner.run())
    visualization: VisualizationScene | None = None
    try:
        visualization = _optional_visualization(monitor, visualization_config, visualization_error)
        app.state.visualization = visualization
        await visualization.start()  # never raises: a failed start only reports the view unavailable
        yield
    finally:
        for duty in duties:
            duty.cancel()
        await asyncio.gather(*duties, return_exceptions=True)
        # A live check may be in the video room; it leaves before the application goes. Whatever its leave
        # does, the steps of the shutdown after it still run.
        try:
            await app.state.calibration_check.aclose()
        except Exception:  # noqa: BLE001 -- the check's leave must not cut the shutdown short
            logger.exception("The live calibration check could not be closed")
        # A camera solve runs in a worker thread: it is told to stop, and waited for no longer than a moment.
        await calibration.aclose()
        # So would a corrected copy of a take, which also removes what it had made so far. Whatever its stop
        # does, the gloves and the recorder are still closed after it: a take being written must be finished.
        try:
            await app.state.rectification.aclose()
        except Exception:  # noqa: BLE001 -- the take tools' stop must not cut the shutdown short
            logger.exception("The take tools could not be closed")
        # A guided glove calibration is cancelled on CaptureServer; capture is not asked for again.
        await gloves.aclose()
        # Previews and listings still waiting for the planning worker are of no use to a page that is gone.
        release_planner()
        try:
            if visualization is not None:
                await visualization.stop()
        finally:
            # The recording coordinator settles/closes before the capture
            # owner stops -- it still needs the live capture connection to
            # retire any in-flight take cleanly. An unreleased close is
            # surfaced, not silently discarded.
            close_result = await coordinator.close(final=True)
            # The recorder stood in the video room between takes; it leaves now that no take can start.
            try:
                await livekit_source.close()
            except Exception:  # noqa: BLE001 -- a leave that fails must not keep the capture owner running
                logger.exception("the recorder could not leave the video room")
            # After the recorder closed: nothing new is recorded, and what the uploader has in flight is
            # abandoned cleanly. Joining its thread stays off the event loop.
            try:
                await asyncio.to_thread(upload.close, _UPLOAD_SHUTDOWN_SECONDS)
            except Exception as exc:  # noqa: BLE001 -- the uploader's stop must not keep the capture owner running
                logger.error("the uploader did not stop cleanly: %s", type(exc).__name__)
            if aligner is not None and aligner_task is not None:
                # After the recorder closed, so its last kept episode is queued; bounded so shutdown is too.
                await aligner.close(aligner_task, _ALIGNER_SHUTDOWN_SECONDS)
            if not close_result.released:
                logger.error("recording coordinator did not fully release on shutdown: %s", close_result.issues)
            await monitor.stop()


def _optional_visualization(
    monitor: CaptureStatusMonitor, config: VisualizationConfig | None, error: str | None
) -> VisualizationScene:
    """The optional 3D view; settings that could not be read leave it unavailable instead of stopping the app."""
    if config is not None:
        return VisualizationScene(monitor, config)
    logger.error("3D view settings are invalid: %s", error)
    scene = VisualizationScene(monitor, VisualizationConfig(enabled=True))
    scene.mark_unavailable(f"3D view settings are invalid: {error}")
    return scene


app = FastAPI(lifespan=lifespan)
app.include_router(preview_router)
app.include_router(livekit_preview_router)
app.include_router(task_file_router)
app.include_router(settings_router)
app.include_router(operator_settings_router)
app.include_router(station_router)
app.include_router(setup_router)
app.include_router(day_report_router)
app.include_router(calibration_router)
app.include_router(glove_offset_router)
app.include_router(glove_router)
app.include_router(rectification_router)
app.include_router(upload_router)
# PoC demo integration: browse/download recorded files, off unless
# EGOCAP_RECORDINGS_ENABLED=1. Not part of the final system design -- see
# recordings.py's own module docstring.
app.include_router(recordings_router)


@app.get("/api/capture-status")
async def get_capture_status(request: Request) -> JSONResponse:
    """Returns the one current status value. Capture failure is still a
    normal HTTP 200 with an actual failed/stopped status in the body -- a
    healthy HTTP server is distinct from healthy capture."""
    monitor: CaptureStatusMonitor = request.app.state.monitor
    return JSONResponse(monitor.snapshot().to_json(), headers={"Cache-Control": "no-store"})


@app.get("/api/server-status")
async def get_server_status(request: Request) -> JSONResponse:
    """CaptureServer's own general status, read from CaptureServer and not from the recording monitor.

    A read-only relay of its query route: it starts no capture, joins no media and runs no check. When the server
    cannot be reached this is a 503, never an empty successful answer.
    """
    headers = {"Cache-Control": "no-store"}
    try:
        reply = await CaptureClient(request.app.state.capture_server_url).query_status()
    except ServerStatusQueryError as exc:
        # The cause can carry socket or protocol detail; it goes to the log and the browser gets a fixed message.
        logger.warning("CaptureServer status query failed: %s", exc)
        return JSONResponse(
            {"detail": "CaptureServer did not answer the status query"}, status_code=503, headers=headers
        )
    body = reply.to_json()
    if reply.status is not None:
        # The browser reads JSON numbers as float64, which loses the nanosecond clock; the recording page's status
        # endpoint converts it the same way at this boundary.
        body["status"] = status_snapshot_to_json(reply.status)
    return JSONResponse(body, headers=headers)


@app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def api_not_found(path: str) -> JSONResponse:
    """Any /api path this module didn't explicitly register above is a
    real 404, not the SPA shell -- registered before the static mount so
    it takes precedence over that mount's own HTML fallback."""
    return JSONResponse({"detail": "Not Found"}, status_code=404)


# Static hosting of the built frontend, mounted last so it never shadows
# /api routes above. Only mounted if the frontend has actually been built
# (a source checkout before `npm run build` can still run the backend
# standalone, e.g. for API-only development/tests).
if _FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=_FRONTEND_DIST, html=True), name="frontend")
