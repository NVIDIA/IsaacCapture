# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The calibration service without HTTP: the calibration take and its guide, the camera solve and its install,
which take a tool means and the overview, against in-memory stand-ins for the recorder, the capture monitor,
the station service and the setup gate. What depends on how the recorder really keeps its sessions and task
text runs against the real recording coordinator and context."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import errno
import json
import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import zarr

from egocap.calibration import files, station_store
from egocap.calibration.board import BoardSpec, CalibrationError
from egocap.calibration.camera_pipeline import CameraCalibrationResult
from egocap.calibration.files import OPENXR_POSES, POSE_SOURCE_KEY, pose_source_problem
from egocap.calibration.frames import R_OPENXR_FROM_FLU
from egocap.calibration.grading import field_of_view_line, grade_calibration
from egocap.calibration.guidance import CaptureGuide
from egocap.calibration.hand_view import HandViewError, HandViewGuide
from egocap.calibration.rectification_files import RECORD_UNREADABLE, TAKE_RECORDED_CORRECTED, write_plan
from egocap.recording import episode_store
from egocap_web import app as app_module
from egocap_web import calibration_common, calibration_moves, calibration_service, take_outcome
from egocap_web.calibration_common import (
    INSTALLED_UNLOGGED,
    NO_OPERATOR,
    UNKEPT_OPERATOR,
    CalibrationRefusal,
    file_holds,
    other_camera_problem,
    reply,
    sendable,
    with_sentences,
)
from egocap_web.calibration_frames import NewestFrames
from egocap_web.calibration_service import (
    ANOTHER_SOLVE,
    BATCH_ENDED,
    BOARD_FILE,
    CALIBRATION_ITEMS,
    CANCELLED,
    GUIDE_FAILED,
    HANDS_NOT_COUNTED,
    INTERRUPTED_TAKE_WAITS,
    NEW_BATCH_NEEDED,
    NO_LIVE_PICTURE,
    NO_TRACKING_RECORDED,
    OUTCOME_UNKNOWN,
    POSITION_UNDER_OTHER_LENS,
    SOLVE_FAILED,
    TAKE_DAMAGED,
    TAKE_INTERRUPTED,
    TAKE_NEEDS_RESTART,
    TAKE_NOT_STARTED,
    VIEWS_NOT_COUNTED,
    CalibrationService,
    LiveTracking,
    head_track,
    interrupted_take_waits,
    live_tracking,
    parse_recording_request,
    stored_camera_roles,
    untracked_hint,
)
from egocap_web.capture_preview import TRACKING_HISTORY_SECONDS, LatestPreviewCache, TrackingSlot
from egocap_web.operator_settings import OperatorSettingsStore
from egocap_web.recording_adapter import build_manus_glove_fields
from egocap_web.recording_command import (
    DISCARD_BEFORE_NEW_BATCH,
    DISCARD_BEFORE_RECORDING,
    RESTART_BEFORE_RECORDING,
    RecordingContext,
    handle_recording_command,
    normalize_operator,
    parse_recording_command,
)
from egocap_web.recording_session import CoordinatorBusyError, RecordingSessionCoordinator, TakeHeld
from egocap_web.rectification_service import (
    RECTIFIED_NOW,
    RECTIFIED_UNKNOWN,
    STREAMS_UNREAD_NOTE,
    declared_divisor,
)
from egocap_web.station_service import StationService, session_adapter
from egocap_web.stations import GLOVE_DEVICES, TRACKING_DEVICES, StationError, StationStore
from egocap_web.streams_state import (
    LENS_CHANGED,
    SESSION_FILE_MISSING,
    CameraStream,
    SessionFiles,
    StreamsState,
    UnreadStreams,
)
from egocap_web.take_outcome import STORAGE_SENTENCES, describe_result
from recording_service import (
    CalibrationAsset,
    CheckResult,
    ConfigurationError,
    Disposition,
    EpisodeInfo,
    EpisodeResult,
    FieldSpec,
    NumericSourceSpec,
    Outcome,
    PixelFormat,
    QcDecision,
    QualityReport,
    RecordingPhase,
    ServiceConfig,
    SourceCounts,
    StateError,
    VideoSample,
    VideoSourceSpec,
    storage_problem,
)
from tests.backend import test_setup_checks as day_checks
from tests.backend.test_recording_adapter import default_tracking_values
from tests.backend.test_rectification_service import SMALL_CHOICE, launcher_applied
from tests.recording.unit import calibration_synthetic as synthetic
from tests.recording.unit.calibration_rectify_helpers import good_record

TOKEN = "t" * 43
SESSION = "session_20260304-081500_abc123"
#: The camera each role is filled by: two the capture server delivers, and one that arrives over LiveKit.
HEAD, LEFT, REMOTE = synthetic.CAMERA, "left_cam", "remote_cam"
BOARD = synthetic.SPEC.to_record()
CAMERA_TAKE = {"tool": "camera", "role": "ego", "mode": "both", "operator": "alex", "board": BOARD}
GLOVE_TAKE = {"tool": "glove", "operator": "alex"}
SOLVE = {"role": "ego", "mode": "both", "take": None, "camera_latency_ms": 0, "board": BOARD}
CALIBRATION_TASK = "Calibration: head camera"
#: How every hint about missing tracking ends, and the guide's tracking keys with everything or nothing tracked.
ROWS_RULE = (
    "the recorder stores tracking only while the headset and both controllers are tracked, and a take without "
    "any is not kept."
)
NOTHING_TRACKED = f"The headset and both controllers are not tracked: {ROWS_RULE}"
TRACKED = {
    "tracking_recorded": True,
    "headset_tracked": True,
    "controllers_tracked": {"left": True, "right": True},
}
UNTRACKED = {
    "tracking_recorded": False,
    "headset_tracked": False,
    "controllers_tracked": {"left": False, "right": False},
}
#: A hand's joint validity with the wrist lost: the recorder has no root to write that hand from.
WRIST_LOST = [1, 0, *[1] * 24]
#: A head camera's position on the headset as this project's tools write it: solved against the OpenXR poses.
#: The stamp is the library's own, which is the only statement of it.
POSITION = {POSE_SOURCE_KEY: OPENXR_POSES, "T_headset_camera": synthetic.T_HEADSET_CAMERA.tolist()}
#: The sentence for a head-camera position or wrist offsets that name another source, and for one that names none.
ANOTHER_TRACKING = "{name} was made with another tracking source or another tool: calibrate again"
NO_POSE_SOURCE = "{name} does not state its pose source: calibrate again to stamp it"
#: One numeric source is all a real recording service needs to keep a take in these tests.
NUMERIC = NumericSourceSpec("s", (FieldSpec("v", "float64"),))


def jpeg_of(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image)[1].tobytes()


def image_of(text: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(text), dtype=np.uint8), cv2.IMREAD_COLOR)


def board_picture(place: float = 0.1) -> np.ndarray:
    return synthetic.render(synthetic.sweep_pose(place))


def tracking_payload(**overrides) -> bytes:
    return calibration_service.capture_protocol.encode_tracking_frame({**default_tracking_values(), **overrides})


def seen_by_the_head_camera(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Where, in OpenXR world axes, a point given in the head camera's frame is, for a head at the origin."""
    in_headset = synthetic.T_HEADSET_CAMERA @ np.array([x, y, z, 1.0])
    return tuple(float(n) for n in R_OPENXR_FROM_FLU @ in_headset[:3])


async def until(predicate, seconds: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + seconds
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "the condition never came true"
        await asyncio.sleep(0.005)


async def refused(work, status: int, detail: str | None = None) -> str:
    with pytest.raises(CalibrationRefusal) as caught:
        await work
    assert caught.value.status == status, caught.value.detail
    if detail is not None:
        assert caught.value.detail == detail
    return caught.value.detail


def replaced_after_its_first_read(monkeypatch, path: Path, replacement: dict) -> None:
    """Have another install replace a calibration file the moment it was first read: whoever reads it twice
    gets two files."""
    real, done = files._file_bytes, []

    def reading(read: Path) -> bytes:
        data = real(read)
        if Path(read) == path and not done:
            done.append(True)
            path.write_text(json.dumps(replacement))
        return data

    monkeypatch.setattr(files, "_file_bytes", reading)


class Recorder:
    """The recording coordinator as the service uses it: one take at a time, every call noted."""

    def __init__(self, root: Path):
        self.root = root
        self.context = SimpleNamespace(task_text="Pour water.", task_details="left hand")
        self.calls: list[tuple] = []
        self.episode: EpisodeInfo | None = None
        self.phase = RecordingPhase.IDLE
        self.operation: str | None = None
        self.last_result: EpisodeResult | None = None
        #: False once the session was closed by a new batch.
        self.open = True
        self.start_error: Exception | None = None
        self.end_error: Exception | None = None
        self.batch_error: Exception | None = None
        self.disposition = Disposition.KEPT
        #: What a discard ends as; the recorder keeps a take it could not remove, as an interrupted one.
        self.discarded_as = Disposition.DISCARDED
        self.issues: tuple[str, ...] = ()
        #: Tracking rows the take holds, what the checks found in it and what the capture checks decided.
        self.tracking_rows = 120
        self.quality: QualityReport | None = None
        self.capture_quality: QualityReport | None = None
        self.qc_decision: QcDecision | None = None
        #: Why no take would be admitted now, as the readiness check words it; None while one would.
        self.not_ready: str | None = None
        #: What is done before a take, as the coordinator does it ahead of asking readiness.
        self.before_take = lambda: None
        #: Whether each take was started exempt from the capture checks, in the order they were started.
        self.exempt: list[bool] = []
        #: The tracking devices each take was said to record with, in the same order.
        self.devices: list[frozenset[str] | None] = []
        #: Set to make a stop or discard wait, as a take being finalized would.
        self.hold: asyncio.Event | None = None
        self.started = 0

    def pending_takes(self) -> tuple:
        """The takes that wait, as the coordinator lists them: none here, so no take is one a restart must free."""
        return ()

    def snapshot(self):
        service = None
        if self.open:
            service = SimpleNamespace(episode=self.episode, phase=self.phase, last_result=self.last_result)
        return SimpleNamespace(service=service, active_operation=self.operation, context=self.context)

    def set_task(self, task_text: str, task_details: str = "") -> None:
        if self.operation is not None:
            raise CoordinatorBusyError(f"{self.operation} already in progress")
        if self.phase is RecordingPhase.RECORDING:
            raise CoordinatorBusyError("cannot edit task while recording")
        self.calls.append(("set_task", task_text, task_details))
        self.context = SimpleNamespace(task_text=task_text, task_details=task_details)

    def readiness(self) -> tuple[bool, str | None]:
        return self.not_ready is None, self.not_ready

    def recordings_disk_problem(self, exc: BaseException) -> str | None:
        # The recording service's own rule for what a failure says about the recordings disk.
        return storage_problem(exc, self.root)

    async def start_episode(
        self, operator: str, *, exempt_from_capture_checks: bool = False, devices: frozenset[str] | None = None
    ) -> EpisodeInfo:
        self.calls.append(("start", operator, self.context.task_text))
        self.exempt.append(exempt_from_capture_checks)
        self.devices.append(devices)
        # In the coordinator's order: what is done before a take may change the readiness asked after it.
        self.before_take()
        ready, reason = self.readiness()
        if not ready:
            raise TakeHeld(reason or "required sources are not ready")
        if self.start_error is not None:
            raise self.start_error
        self.started += 1
        pending = self.root / SESSION / f"episode_{self.started}.pending"
        self.episode = EpisodeInfo(SESSION, f"{SESSION}/episode_{self.started}", self.started, pending)
        self.phase = RecordingPhase.RECORDING
        return self.episode

    async def _end(self, name: str, episode_id: str, disposition: Disposition) -> EpisodeResult:
        self.calls.append((name, episode_id))
        if self.episode is None or self.episode.episode_id != episode_id:
            raise CoordinatorBusyError("no matching active episode")
        if self.end_error is not None:
            raise self.end_error
        self.operation = name
        if self.hold is not None:
            await self.hold.wait()
        self.operation = None
        return self.finish(disposition)

    async def stop_episode(self, episode_id: str, *, wait_for_verdict: bool = True) -> EpisodeResult:
        return await self._end("stopping", episode_id, self.disposition)

    async def discard_episode(self, episode_id: str) -> EpisodeResult:
        return await self._end("discarding", episode_id, self.discarded_as)

    async def new_batch(self) -> None:
        self.calls.append(("new_batch",))
        if self.batch_error is not None:
            raise self.batch_error
        self.open = False

    def finish(self, disposition: Disposition) -> EpisodeResult:
        """What becomes of the take when it ends, whoever ended it."""
        index = self.episode.episode_index
        final = self.root / SESSION / f"episode_{index}" if disposition is Disposition.KEPT else None
        counts = (
            SourceCounts("pico_controller", self.tracking_rows, self.tracking_rows),
            SourceCounts(HEAD, 360, 360),
        )
        result = EpisodeResult(
            session_id=SESSION,
            episode_id=self.episode.episode_id,
            episode_index=index,
            disposition=disposition,
            final_path=final,
            pending_path=None,
            counts=counts,
            duration_seconds=12.0,
            quality=self.quality,
            issues=self.issues,
            qc_decision=self.qc_decision,
            capture_quality=self.capture_quality,
        )
        if disposition is Disposition.RECOVERY_REQUIRED:
            # An interrupted take stays the recorder's episode until the operator resolves it.
            self.phase = RecordingPhase.RECOVERY_REQUIRED
        else:
            self.episode, self.phase = None, RecordingPhase.IDLE
        self.last_result = result
        return result


class Gate:
    """The setup gate: named checklist items fail with a reason unless the caller ignores them."""

    def __init__(self):
        self.failing: dict[str, str] = {}
        self.asked: list[frozenset[str]] = []
        #: The tracking devices each asking take said it does not record with.
        self.unused: list[frozenset[str]] = []

    def __call__(
        self, ignore: frozenset[str] = frozenset(), unused_devices: frozenset[str] = frozenset()
    ) -> str | None:
        self.asked.append(ignore)
        self.unused.append(unused_devices)
        # An item named for a tracking device holds only a take that records with that device.
        left_out = ignore | {f"device:{device}" for device in unused_devices}
        return next((reason for item, reason in self.failing.items() if item not in left_out), None)


class World:
    """One station as the service sees it, with everything a test may change."""

    def __init__(
        self, tmp_path: Path, watch_seconds: float = 3600.0, context=None, streams=None, session_files=None
    ):
        self.root = tmp_path / "recordings"
        self.root.mkdir()
        self.calibration = tmp_path / "calibration"
        self.now = 1_000.0
        self.sequence = 0
        self.recorder = Recorder(self.root)
        # The stand-in recorder, unless a test brings the real recording context.
        self.context = context or SimpleNamespace(
            coordinator=self.recorder, revision=0, last_result=None, control_token=TOKEN
        )
        #: The capture monitor's own cache of what arrived last, on this world's clock.
        self.preview = LatestPreviewCache(lambda: self.now)
        self.tracked = 0
        self.offered: frozenset[str] | None = frozenset({HEAD, LEFT, REMOTE})
        self.monitor = SimpleNamespace(
            preview=self.preview,
            camera_descriptors=(
                SimpleNamespace(name=HEAD, width=640, height=480),
                SimpleNamespace(name=LEFT, width=640, height=480),
            ),
            offered_camera_names=lambda: self.offered,
            camera_size=lambda name: self.sizes.get(name),
            livekit_stream=lambda name: SimpleNamespace(name=name) if name in self.over_livekit else None,
        )
        #: The cameras that reach the backend through the LiveKit room.
        self.over_livekit: set[str] = set()
        #: The size of the picture the capture session says each camera sends.
        self.sizes: dict[str, tuple[int, int]] = {HEAD: (640, 480), LEFT: (640, 480)}
        self.roles: dict[str, str | None] = {"ego": HEAD, "wrist_left": LEFT, "wrist_right": None}
        self.station: SimpleNamespace | None = SimpleNamespace(camera_roles=self.roles, camera_type=None)
        #: What the station service answers an install that asks it to hold the roles: why nothing may be
        #: installed now, and whether the roles are held at this moment.
        self.half_done: str | None = None
        self.roles_are_held = False

        @contextlib.asynccontextmanager
        async def roles_held():
            self.roles_are_held = True
            try:
                yield self.half_done
            finally:
                self.roles_are_held = False

        self.stations = SimpleNamespace(registry=SimpleNamespace(selected=self.station), roles_held=roles_held)
        self.stored_roles: dict[str, str | None] = {}
        self.stored_camera_type: str | None = None
        self.gate = Gate()
        #: The frames the recorder is fed over LiveKit, as the application's LiveKit source notes them.
        self.frames = NewestFrames(lambda: self.now)
        self.service = CalibrationService(
            context=self.context,
            monitor=self.monitor,
            stations=self.stations,
            setup_gate=self.gate,
            calibration_dir=lambda: self.calibration,
            output_root=self.root,
            stored_roles=lambda: self.stored_roles,
            stored_camera_type=lambda: self.stored_camera_type,
            streams=streams,
            session_files=session_files,
            decoded_frames=self.frames,
            monotonic=lambda: self.now,
            wall_clock=lambda: datetime(2026, 3, 4, 10, 20, 30),
            watch_seconds=watch_seconds,
        )

    def show(self, camera: str, image: np.ndarray | None = None, raw: bytes | None = None) -> None:
        """Deliver a new live picture of a camera."""
        self.sequence += 1
        self.preview.set_camera(
            camera,
            sequence=self.sequence,
            capture_time_ns=self.sequence,
            receive_time_ns=self.sequence,
            jpeg=jpeg_of(image) if raw is None else raw,
        )

    def feed(self, camera: str, image: np.ndarray) -> None:
        """Hand the take a decoded frame of a camera that arrives over LiveKit, as the recorder's feed does:
        in RGB, on its way into the take."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.frames.note(VideoSample(camera, rgb, PixelFormat.RGB8, capture_time=self.now, receive_time=self.now))

    def track(self, payload: bytes | None = None, captured: float | None = None, **overrides) -> None:
        """Deliver a new tracking sample, stamped by the capture server at ``captured`` seconds: when it
        arrives, unless a test says otherwise."""
        self.tracked += 1
        self.preview.set_tracking(
            sequence=self.tracked,
            capture_time_ns=round((self.now if captured is None else captured) * 1e9),
            receive_time_ns=round(self.now * 1e9),
            payload=tracking_payload(**overrides) if payload is None else payload,
        )

    def install(self, name: str, record: dict) -> None:
        self.calibration.mkdir(exist_ok=True)
        (self.calibration / name).write_text(json.dumps(record))

    def calibrate_headset(self) -> None:
        self.install("head_camera_intrinsics.json", good_record())
        self.install("head_camera_extrinsics.json", POSITION)

    def episode(self, name: str) -> Path:
        """A finalized take on disk that holds the head camera's video."""
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return synthetic.write_bare_episode(path, camera=HEAD)

    def task(self) -> tuple[str, str]:
        return self.recorder.context.task_text, self.recorder.context.task_details


@pytest.fixture
async def world(tmp_path):
    made = World(tmp_path)
    yield made
    await made.service.aclose()


@contextlib.asynccontextmanager
async def real_station(tmp_path, video_sources: tuple[VideoSourceSpec, ...] = ()):
    """A station over the real recording coordinator and recording context, wired as the application wires
    them: every session copies whichever calibration files exist, and the page settles the tool first."""

    def config() -> ServiceConfig:
        files = station_store.CALIBRATION_FILES
        return ServiceConfig(
            output_root=tmp_path / "recordings",
            numeric_sources=(NUMERIC,),
            video_sources=video_sources,
            # Short, for the station whose recorder is left holding an encoder: its close waits this long.
            close_deadline_seconds=1.0,
            calibration_assets=tuple(
                CalibrationAsset(name, tmp_path / "calibration" / name, required=False) for name in files
            ),
        )

    coordinator = RecordingSessionCoordinator(config, queue_capacity=8, readiness_check=lambda: (True, None))
    coordinator.set_task("Pour water.", task_details="left hand")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    made = World(tmp_path, context=context)
    context.settle_tools = made.service.settle
    try:
        yield made
    finally:
        await made.service.aclose()
        await coordinator.close(final=True)


@pytest.fixture
async def real(tmp_path):
    """The real station with no camera recorded."""
    async with real_station(tmp_path) as made:
        yield made


#: Two cameras the recorder encodes, for what an encoder that does not stop leaves behind.
RECORDED_CAMERAS = tuple(VideoSourceSpec(name, 64, 48, 30.0, "opencv_mp4v", False) for name in ("cam_a", "cam_b"))


class EncoderExitsAbnormally:
    """A real video writer whose release finishes the file and then reports that the encoder failed, as an
    encoder that exits abnormally does. Asked to stop for a take that is not kept, it is simply over."""

    def __init__(self, writer):
        self._writer = writer

    def write(self, frame) -> None:
        """Pass a frame on to the real writer."""
        self._writer.write(frame)

    def release(self) -> None:
        """Finish the file, then fail."""
        self._writer.release()
        raise RuntimeError("encoder exited abnormally")

    def abandon(self) -> bool:
        """Stop the real writer and say what it found: nothing is left."""
        return self._writer.abandon()


class EncoderSurvivesTheKill(EncoderExitsAbnormally):
    """The same writer, reported as still running after it was killed. The real one is stopped, so no process
    is left behind by the test."""

    def abandon(self) -> bool:
        """Stop the real writer, and report the encoder as still there."""
        self._writer.abandon()
        return False


@pytest.fixture
async def real_with_cameras(tmp_path):
    """The real station recording two cameras."""
    async with real_station(tmp_path, RECORDED_CAMERAS) as made:
        yield made


def page_command(world: World, action: str, **payload):
    """A command as the recording page sends it, for the batch the page is on."""
    return parse_recording_command(
        {
            "request_id": "r1",
            "action": action,
            "payload": {"batch_id": world.context.batch_id, **payload},
            "operator_token": "sam",
            "control_token": TOKEN,
        }
    )


def page_record(result: EpisodeResult) -> dict:
    """The recording page's record of a take: what the recording context keeps of the last result."""
    return describe_result(result)


def kept_take(world: World) -> Path:
    """Where the real recorder put the take it last kept."""
    return world.context.coordinator.snapshot().service.last_result.final_path


def recorded_task(episode: Path) -> tuple[str, str]:
    """The task text and details a take was recorded under, from the recorder's own manifest."""
    manifest = json.loads((episode.parent / ".recording" / f"{episode.name}.json").read_text())
    return manifest["task"], manifest["task_details"]


# --- the calibration take -------------------------------------------------------------------------------------


async def test_a_camera_take_records_under_a_calibration_task_and_the_operators_task_returns_when_it_is_kept(
    world,
):
    started = await world.service.start_recording(CAMERA_TAKE)
    assert world.recorder.calls == [("set_task", CALIBRATION_TASK, ""), ("start", "alex", CALIBRATION_TASK)]
    # Viewers are told of the task change the coordinator itself does not announce.
    assert world.context.revision == 1
    assert (started["tool"], started["role"], started["camera"], started["mode"]) == (
        "camera",
        "ego",
        HEAD,
        "both",
    )
    assert (started["phase"], started["take"], started["problem"]) == ("recording", None, None)
    world.now += 12.44
    assert (await world.service.poll_recording())["elapsed_s"] == 12.4

    saved = await world.service.stop_recording()
    assert (saved["phase"], saved["take"], saved["problem"]) == ("saved", f"{SESSION}/episode_1", None)
    assert world.recorder.calls[-2:] == [
        ("stopping", f"{SESSION}/episode_1"),
        ("set_task", "Pour water.", "left hand"),
    ]
    assert world.task() == ("Pour water.", "left hand") and world.context.revision == 2
    # The clock stops with the take, and the take is the one the camera tool means from now on.
    world.now += 100
    assert (await world.service.poll_recording())["elapsed_s"] == 12.4
    kept = world.episode(f"{SESSION}/episode_1")
    assert world.service.resolve_take(None, "camera") == kept.resolve()


@pytest.mark.parametrize(
    ("request_body", "task"),
    [
        ({**CAMERA_TAKE, "role": "wrist_left", "mode": "intrinsic"}, "Calibration: left wrist camera"),
        (GLOVE_TAKE, "Calibration: controller–glove offset"),
    ],
)
async def test_each_tool_names_what_it_calibrates_in_the_task_text(world, request_body, task):
    world.calibrate_headset()
    status = await world.service.start_recording(request_body)
    assert world.recorder.calls[0] == ("set_task", task, "")
    assert status["tool"] == request_body["tool"] and status["role"] == request_body.get("role")
    # The glove tool looks through the head camera.
    assert status["camera"] == (LEFT if request_body["tool"] == "camera" else HEAD)


async def test_cancelling_discards_the_take_and_puts_the_task_back(world):
    await world.service.start_recording(CAMERA_TAKE)
    cancelled = await world.service.cancel_recording()
    assert (cancelled["phase"], cancelled["take"], cancelled["problem"]) == ("failed", None, CANCELLED)
    assert world.recorder.calls[-2:] == [
        ("discarding", f"{SESSION}/episode_1"),
        ("set_task", "Pour water.", "left hand"),
    ]
    # A discarded take is not one the tool can solve.
    with pytest.raises(CalibrationRefusal) as caught:
        world.service.resolve_take(None, "camera")
    assert (caught.value.status, caught.value.detail) == (404, "record a calibration take first")


async def test_a_cancel_the_recorder_could_not_carry_out_says_the_take_is_still_there(world, caplog):
    await world.service.start_recording(CAMERA_TAKE)
    # The recorder keeps a take whose data it could not remove, as an interrupted one, and says why.
    world.recorder.discarded_as = Disposition.RECOVERY_REQUIRED
    world.recorder.issues = ("discard failed: [Errno 5] Input/output error: '/data/session/episode_1.pending'",)
    # The recorder's note is logged where a take is described for the page, once for the page and the tool.
    with caplog.at_level(logging.INFO, logger="isaaccapture.egocap.take_outcome"):
        status = await world.service.cancel_recording()
    assert (status["phase"], status["take"], status["problem"]) == ("failed", None, TAKE_INTERRUPTED)
    # What the recorder says is true of the tool too: the next take is held, and the reason stays in the log.
    assert "Input/output error" in caplog.text and "/data" not in status["problem"]
    await refused(world.service.start_recording(CAMERA_TAKE), 409, INTERRUPTED_TAKE_WAITS)
    assert (await world.service.poll_recording())["problem"] == TAKE_INTERRUPTED


async def test_a_take_the_recorder_is_not_ready_for_is_refused_in_the_readiness_checks_own_sentence(world):
    # The reason Record on the recording page is refused with, as the backend's readiness check words it.
    world.recorder.not_ready = "camera 'head_camera' is stale or has no sample yet"
    await refused(world.service.start_recording(CAMERA_TAKE), 409, world.recorder.not_ready)
    # The recorder held the take itself, and the operator's task text is back in its place.
    assert world.recorder.started == 0 and world.task() == ("Pour water.", "left hand")
    await refused(world.service.poll_recording(), 404, "no calibration recording has been started")
    world.recorder.not_ready = None
    assert (await world.service.start_recording(CAMERA_TAKE))["phase"] == "recording"


async def test_a_recorder_that_gives_no_reason_for_not_being_ready_still_refuses_the_take_in_a_sentence(world):
    world.recorder.readiness = lambda: (False, None)
    await refused(world.service.start_recording(CAMERA_TAKE), 409, "required sources are not ready")
    assert world.recorder.started == 0 and world.task() == ("Pour water.", "left hand")


@pytest.mark.parametrize("request_body", [CAMERA_TAKE, GLOVE_TAKE])
async def test_a_take_is_not_refused_on_a_readiness_that_what_is_done_before_a_take_puts_right(
    world, request_body
):
    world.calibrate_headset()
    # Not ready as the tool asks for the take, and ready once the recorder has done what it does before one
    # (the gloves' restart of capture for the take's operator, for one).
    world.recorder.not_ready = "tracking source is stale or has no sample yet"
    world.recorder.before_take = lambda: setattr(world.recorder, "not_ready", None)
    assert (await world.service.start_recording(request_body))["phase"] == "recording"
    assert world.task()[0].startswith("Calibration: ")


async def test_the_glove_takes_camera_position_and_its_stamps_are_read_from_one_file(world, monkeypatch):
    world.calibrate_headset()
    position = world.calibration / "head_camera_extrinsics.json"
    # The position of the camera that had the role before, replaced by the role's own as it is being read.
    world.install(position.name, {**POSITION, "camera": "cam_a"})
    replaced_after_its_first_read(monkeypatch, position, {**POSITION, "camera": HEAD})
    said = await refused(world.service.start_recording(GLOVE_TAKE), 409)
    # The pose that was read is held to its own stamp, never to the stamp of the file that replaced it.
    assert said.startswith(
        "calibrate the headset first: head_camera_extrinsics.json was solved for camera 'cam_a'"
    )
    assert world.recorder.calls == []


@pytest.mark.parametrize(
    ("error", "detail", "level"),
    [
        # What the coordinator and the recording service raise is worded for the log, with recorder states, ids
        # and directories: the tool answers with the sentence the recording page gives for the same refusal.
        (
            CoordinatorBusyError("stopping already in progress"),
            "Another recording command is still running; try again in a moment.",
            logging.WARNING,
        ),
        (
            StateError("unresolved pending episodes: ['session_20260304-081500_abc123/episode_4']"),
            "A take is waiting to be recovered or discarded. Resolve it, or start a new batch, before recording.",
            logging.WARNING,
        ),
        (
            ConfigurationError("required calibration asset missing: /data/run/session_rectification.json"),
            "A calibration file this station requires is missing or changed; see the backend log.",
            logging.WARNING,
        ),
        (
            CoordinatorBusyError(
                "LiveKit video is not ready: [Errno 111] connect call failed ('192.0.2.7', 7880)"
            ),
            "LiveKit video is not ready; see the backend log.",
            logging.WARNING,
        ),
        # Anything else is a failure: named when the recordings disk caused it, a pointer to the log when not.
        (
            RuntimeError("[Errno 28] No space left on device: '/data/session'"),
            "the take could not be started; see the backend log",
            logging.ERROR,
        ),
        ("a full recordings disk", STORAGE_SENTENCES["full"], logging.ERROR),
    ],
)
async def test_a_refused_start_puts_the_task_back_and_leaves_no_recording(world, caplog, error, detail, level):
    if error == "a full recordings disk":
        # A failure on a file under the recording output, as the system reports a disk with no room left.
        error = OSError(errno.ENOSPC, "No space left on device", str(world.root / SESSION / "episode_1.pending"))
    world.recorder.start_error = error
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.calibration_service"):
        said = await refused(world.service.start_recording(CAMERA_TAKE), 409, detail)
    # Nothing the recorder raised reaches the page: no directory, no address, no id and no error number.
    for raw in ("/data", str(world.root), "192.0.2.7", "Errno", "episode_4", "already in progress"):
        assert raw not in said
    # It is in the log instead, with a traceback only for what was not a refusal on purpose.
    (logged,) = caplog.records
    assert logged.levelno == level and str(error) in logged.getMessage()
    assert bool(logged.exc_info) is (level == logging.ERROR)
    assert world.task() == ("Pour water.", "left hand")
    await refused(world.service.poll_recording(), 404, "no calibration recording has been started")
    # Nothing is left claimed: the next start goes through.
    world.recorder.start_error = None
    assert (await world.service.start_recording(CAMERA_TAKE))["phase"] == "recording"


@pytest.mark.parametrize("request_body", [CAMERA_TAKE, GLOVE_TAKE])
async def test_every_take_either_tool_starts_is_started_exempt_from_the_capture_checks(world, request_body):
    world.calibrate_headset()
    # Whatever the request claims: the flag is the service's own and no field of a request is read for it.
    claims = {"exempt_from_capture_checks": False, "capture_qc_exempt": False, "calibration": False}
    await world.service.start_recording({**request_body, **claims})
    await world.service.stop_recording()
    await world.service.start_recording(request_body)
    assert world.recorder.exempt == [True, True]


async def test_each_tools_take_says_which_tracking_devices_it_records_with(world):
    world.calibrate_headset()
    for request_body in (CAMERA_TAKE, GLOVE_TAKE):
        await world.service.start_recording(request_body)
        await world.service.stop_recording()
    headset_and_controllers = frozenset({"headset", "controller_left", "controller_right"})
    # The headset calibration records with no glove, and what gates a take for the gloves is told so.
    assert world.recorder.devices == [headset_and_controllers, headset_and_controllers | GLOVE_DEVICES]
    assert set(world.recorder.devices[1]) == set(TRACKING_DEVICES)


async def test_a_take_kept_from_another_page_is_noticed_by_the_next_poll(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.finish(Disposition.KEPT)
    status = await world.service.poll_recording()
    assert (status["phase"], status["take"]) == ("saved", f"{SESSION}/episode_1")
    assert world.task() == ("Pour water.", "left hand")


#: What the integrity check finds in a take with an empty camera, and the page's sentence for it.
NO_CAMERA_ROWS = QualityReport(Outcome.FAILED, ("head_camera: required source has no rows",), (), ())
NO_CAMERA_ROWS_SAID = "The recorded data failed an integrity check: head_camera: required source has no rows."
DATA_KEPT = "its data stays on disk and can be discarded on the recording page"


@pytest.mark.parametrize(
    ("disposition", "quality", "issues", "problem"),
    [
        # Rejected by the integrity check, the only check a calibration take is judged by: its data is kept.
        (
            Disposition.REJECTED,
            NO_CAMERA_ROWS,
            (),
            f"the integrity check rejected it; {DATA_KEPT}. {NO_CAMERA_ROWS_SAID}",
        ),
        (Disposition.REJECTED, None, (), f"the integrity check rejected it; {DATA_KEPT}"),
        # A note the recorder wrote for its log is never a reason: it can name a directory.
        (
            Disposition.REJECTED,
            NO_CAMERA_ROWS,
            ("group totals were not refreshed: [Errno 13] Permission denied: '/data/x'",),
            f"the integrity check rejected it; {DATA_KEPT}. {NO_CAMERA_ROWS_SAID}",
        ),
        (Disposition.DISCARDED, None, (), "the take was discarded"),
        (Disposition.RECOVERY_REQUIRED, None, ("recording pipeline failed: /data/x",), TAKE_INTERRUPTED),
    ],
)
async def test_a_take_that_ended_badly_without_the_tool_fails_with_what_the_recording_page_says(
    world, disposition, quality, issues, problem
):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.quality, world.recorder.issues = quality, issues
    world.recorder.finish(disposition)
    status = await world.service.poll_recording()
    assert (status["phase"], status["take"], status["problem"]) == ("failed", None, problem)
    # Word for word what the recording page shows of the same take, after the tool's own lead.
    reasons = page_record(world.recorder.last_result)["reasons"]
    assert disposition is not Disposition.REJECTED or status["problem"].endswith(" ".join(reasons))
    assert "/data" not in status["problem"] and "Errno" not in status["problem"]


#: A camera below its minimum rate, as the capture checks measure and report it.
SLOW_CAMERA = CheckResult(
    "camera_min_fps:head_camera",
    Outcome.FAILED,
    ("head_camera: 11.20 fps average is below 0.86 x 30.0 = 25.80",),
    measurements={"fps": 11.2, "minimum_fps": 25.8, "expected_fps": 30.0},
)
SLOW_CAMERA_SAID = (
    "Camera head_camera averaged 11.2 fps, below the minimum of 25.8 fps (0.86 of 30 fps). "
    "Check the camera's cable and the load on this PC, then record the take again."
)
#: A headset that did not move, as the capture checks measure and report it.
FROZEN_HEAD = CheckResult(
    "sustained_freeze:pico_controller/head_pose",
    Outcome.FAILED,
    ("pico_controller/head_pose: no motion for 2.00s (limit 1.0s, eps 1e-06)",),
    measurements={"longest_still_s": 2.0, "limit_s": 1.0},
)
FROZEN_HEAD_SAID = (
    "The headset did not move for 2.0 s (limit 1 s). "
    "Check that the headset and both controllers are on, charged and in view."
)


@pytest.mark.parametrize(
    ("disposition", "decision", "check", "problem"),
    [
        (
            Disposition.REJECTED,
            QcDecision.REJECTED_CAMERA,
            SLOW_CAMERA,
            f"the capture checks rejected it and removed its media. {SLOW_CAMERA_SAID}",
        ),
        (
            Disposition.KEPT,
            QcDecision.FLAGGED_BAD,
            FROZEN_HEAD,
            f"the capture checks marked it bad. {FROZEN_HEAD_SAID}",
        ),
        (
            Disposition.QUARANTINED,
            QcDecision.FLAGGED_BAD,
            FROZEN_HEAD,
            f"the capture checks marked it bad and set it aside. {FROZEN_HEAD_SAID}",
        ),
    ],
)
async def test_a_take_the_capture_checks_judged_all_the_same_is_never_taken_for_a_kept_one(
    world, disposition, decision, check, problem
):
    """A calibration take is started exempt, so the recorder never reports one of these of it. A take that was
    judged all the same is told as the recording page tells it, and never offered to a solve."""
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.disposition, world.recorder.qc_decision = disposition, decision
    world.recorder.capture_quality = QualityReport(Outcome.FAILED, check.issues, (), (check,))
    status = await world.service.stop_recording()
    assert (status["phase"], status["take"], status["problem"]) == ("failed", None, problem)
    await refused(world.service.start_solve(SOLVE), 404, "record a calibration take first")


def test_a_refusal_is_followed_by_whole_sentences_only_as_many_as_a_dialog_shows():
    assert with_sentences("the take was not kept", []) == "the take was not kept"
    assert with_sentences("the take was not kept", ["It was short.", "It was dark."]) == (
        "the take was not kept. It was short. It was dark."
    )
    # A sentence that does not fit is left out whole, and so is every one after it, however short.
    long, fits = "x" * 200 + ".", "y" * 77 + "."
    assert with_sentences("the take was not kept", [fits, long, "No."]) == f"the take was not kept. {fits}"
    assert len(with_sentences("the take was not kept", ["z" * 276 + "."])) == 300
    assert with_sentences("the take was not kept", ["z" * 277 + "."]) == "the take was not kept"
    # The lead is cut like any refusal text, and nothing follows a lead that fills the dialog.
    assert with_sentences("w" * 400, ["No."]) == "w" * 300


async def test_an_outcome_the_tool_does_not_know_is_never_taken_for_a_kept_take(world):
    await world.service.start_recording(CAMERA_TAKE)
    kept = world.recorder.finish(Disposition.KEPT)
    world.recorder.open = False
    # The page's record of the take, with a word for its outcome that a later backend might add.
    world.context.last_result = {**page_record(kept), "outcome": "archived", "reasons": [7, "It was archived."]}
    status = await world.service.poll_recording()
    assert (status["phase"], status["take"]) == ("failed", None)
    assert status["problem"] == "the take was not kept. It was archived."


async def test_a_take_rejected_for_holding_no_tracking_says_so_in_words_for_the_operator(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.disposition = Disposition.REJECTED
    # What the recording service reports for a take with an empty tracking source: no issue of its own, and
    # the finding in its quality report.
    world.recorder.tracking_rows = 0
    world.recorder.quality = QualityReport(
        Outcome.FAILED, ("pico_controller: required source has no rows",), (), ()
    )
    status = await world.service.stop_recording()
    # The tool's own sentence says why, in place of "the integrity check rejected it"; the page's follows whole.
    assert status["phase"] == "failed" and status["problem"] == (
        f"{NO_TRACKING_RECORDED}; {DATA_KEPT}. "
        "The recorded data failed an integrity check: pico_controller: required source has no rows."
    )
    assert len(status["problem"]) <= 300


async def test_a_reason_that_would_not_fit_whole_is_left_to_the_recording_page(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.disposition = Disposition.REJECTED
    world.recorder.tracking_rows = 0
    found = ("pico_controller: required source has no rows", "manus_glove: required source has no rows")
    world.recorder.quality = QualityReport(Outcome.FAILED, found, (), ())
    status = await world.service.stop_recording()
    # The second sentence has no room in the dialog, and half of it would read as another finding.
    assert status["problem"] == (
        f"{NO_TRACKING_RECORDED}; {DATA_KEPT}. "
        "The recorded data failed an integrity check: pico_controller: required source has no rows."
    )
    assert len(page_record(world.recorder.last_result)["reasons"]) == 2


async def test_a_take_rejected_for_its_camera_carries_the_checks_findings_and_no_word_about_tracking(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.disposition, world.recorder.qc_decision = Disposition.REJECTED, QcDecision.REJECTED_CAMERA
    world.recorder.capture_quality = QualityReport(Outcome.FAILED, SLOW_CAMERA.issues, (), (SLOW_CAMERA,))
    # No poll saw a tracking row, and the recorder's own count says the take holds them.
    status = await world.service.stop_recording()
    assert status["problem"] == f"the capture checks rejected it and removed its media. {SLOW_CAMERA_SAID}"


@pytest.mark.parametrize("tracked", [False, True])
async def test_with_only_the_pages_record_left_the_polls_say_whether_a_rejected_take_had_tracking(world, tracked):
    if tracked:
        world.track()
    await world.service.start_recording(CAMERA_TAKE)
    world.context.last_result = page_record(world.recorder.finish(Disposition.REJECTED))
    world.recorder.open = False
    status = await world.service.poll_recording()
    lead = "the integrity check rejected it" if tracked else NO_TRACKING_RECORDED
    assert status["problem"] == f"{lead}; {DATA_KEPT}"


async def test_an_interrupted_take_fails_the_recording_and_holds_the_next_one(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.finish(Disposition.RECOVERY_REQUIRED)
    # The take is still the recorder's episode; nothing is writing it, and it waits for the operator.
    assert (await world.service.poll_recording())["problem"] == TAKE_INTERRUPTED
    await refused(world.service.start_recording(CAMERA_TAKE), 409, INTERRUPTED_TAKE_WAITS)
    # Both sentences send the operator to what the recording page offers for an interrupted take: its Recover
    # and Discard. A new batch would only leave the take waiting as an earlier session's.
    for sentence in (TAKE_INTERRUPTED, INTERRUPTED_TAKE_WAITS):
        assert "recover or discard it on the recording page" in sentence
        assert "new batch" not in sentence
    # The operator's task text is back, so the take that waits lends its text to nothing.
    assert world.task() == ("Pour water.", "left hand")


async def test_a_take_whose_session_was_closed_is_settled_from_the_pages_record_of_it(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.context.last_result = page_record(world.recorder.finish(Disposition.KEPT))
    world.recorder.open = False
    status = await world.service.poll_recording()
    # That record says where the take is, relative to the recording output, as the page names it.
    assert (status["phase"], status["take"]) == ("saved", f"{SESSION}/episode_1")
    kept = world.episode(f"{SESSION}/episode_1")
    assert world.service.resolve_take(None, "camera") == kept.resolve()


async def test_a_take_nothing_remembers_fails_as_unknown(world):
    await world.service.start_recording(CAMERA_TAKE)
    kept = world.recorder.finish(Disposition.KEPT)
    world.recorder.open = False
    world.context.last_result = {**page_record(kept), "episode_id": "another"}
    status = await world.service.poll_recording()
    assert (status["phase"], status["problem"]) == ("failed", OUTCOME_UNKNOWN)
    assert world.task() == ("Pour water.", "left hand")


async def test_with_no_page_polling_a_take_ended_elsewhere_still_gets_the_task_put_back(tmp_path):
    world = World(tmp_path, watch_seconds=0.005)
    try:
        await world.service.start_recording(CAMERA_TAKE)
        world.recorder.finish(Disposition.KEPT)
        await until(lambda: world.task() == ("Pour water.", "left hand"))
        overview = await world.service.overview(None)
        assert overview["recording"]["phase"] == "saved"
    finally:
        await world.service.aclose()


async def test_the_task_goes_back_only_once_the_recorder_allows_it(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.finish(Disposition.KEPT)
    # Another page's stop is still finalizing: the task cannot be edited yet, and no new take may start.
    world.recorder.operation = "stopping"
    assert (await world.service.poll_recording())["phase"] == "saved"
    assert world.task() == (CALIBRATION_TASK, "")
    world.recorder.operation = None
    world.context.revision = 0
    await refused(world.service.stop_recording(), 409, "no calibration recording is in progress")
    await world.service.poll_recording()
    assert world.task() == ("Pour water.", "left hand") and world.context.revision == 1


async def test_a_task_the_operator_set_after_the_take_ended_is_left_alone(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.finish(Disposition.KEPT)
    world.recorder.set_task("Fold the towel.", "both hands")
    await world.service.poll_recording()
    assert world.task() == ("Fold the towel.", "both hands")
    # And it is that task a later calibration take gives back.
    await world.service.start_recording(CAMERA_TAKE)
    await world.service.cancel_recording()
    assert world.task() == ("Fold the towel.", "both hands")


async def test_a_take_is_refused_while_the_recorder_is_busy_or_setup_holds_it(world):
    start = world.service.start_recording
    world.recorder.episode = EpisodeInfo(SESSION, "someone-elses", 9, world.root / SESSION / "episode_9.pending")
    world.recorder.phase = RecordingPhase.RECORDING
    await refused(start(CAMERA_TAKE), 409, "finish the take being recorded first")
    world.recorder.phase = RecordingPhase.RECOVERY_REQUIRED
    await refused(start(CAMERA_TAKE), 409, INTERRUPTED_TAKE_WAITS)
    world.recorder.episode, world.recorder.phase = None, RecordingPhase.IDLE
    world.recorder.operation = "new_batch"
    await refused(start(CAMERA_TAKE), 409, "finish the take being recorded first")
    world.recorder.operation = None
    world.gate.failing = {"disk": "Free disk space: 1.0 GB free; 10 GB needed"}
    await refused(start(CAMERA_TAKE), 409, "Free disk space: 1.0 GB free; 10 GB needed")
    assert world.recorder.calls == [] and world.task() == ("Pour water.", "left hand")


async def test_missing_calibration_files_never_hold_the_take_that_produces_them(world):
    world.gate.failing = {"calibration": "Camera calibration: missing: head_camera_intrinsics.json"}
    assert (await world.service.start_recording(CAMERA_TAKE))["phase"] == "recording"
    assert world.gate.asked == [CALIBRATION_ITEMS] and CALIBRATION_ITEMS == frozenset({"calibration"})


async def test_a_tools_take_is_not_held_for_a_required_device_that_tool_does_not_record_with(world):
    held = "Left glove: not reported by the capture session; this station requires it"
    world.gate.failing = {"device:glove_left": held}
    # The headset calibration records the headset and both controllers, and no glove.
    assert (await world.service.start_recording({**CAMERA_TAKE, "mode": "intrinsic"}))["phase"] == "recording"
    assert world.gate.unused == [frozenset({"glove_left", "glove_right"})]
    await world.service.cancel_recording()
    # The controller-glove offset is fitted on the gloves: its take waits for them.
    await refused(world.service.start_recording(GLOVE_TAKE), 409, held)
    assert world.gate.unused[-1] == frozenset()
    # A device the camera take does record with holds it as it holds any take.
    world.gate.failing = {"device:controller_left": "Left controller: unavailable; this station requires it"}
    await refused(
        world.service.start_recording(CAMERA_TAKE), 409, "Left controller: unavailable; this station requires it"
    )


async def test_a_take_needs_a_camera_the_station_assigns_and_the_session_offers(world):
    start = world.service.start_recording
    wrist = {**CAMERA_TAKE, "role": "wrist_right", "mode": "intrinsic"}
    await refused(start(wrist), 409, "no camera is assigned to the right wrist camera role")
    world.offered = frozenset({LEFT})
    await refused(start(CAMERA_TAKE), 409, f"camera '{HEAD}' is not offered by the capture session")
    world.offered = None
    await refused(start(CAMERA_TAKE), 409, f"camera '{HEAD}' is not offered by the capture session")
    world.offered = frozenset({HEAD})
    world.roles["ego"] = None
    await refused(start(GLOVE_TAKE), 409, "no camera is assigned to the head camera role")
    assert world.recorder.calls == []


async def test_the_glove_take_and_a_position_only_take_need_the_headset_calibration_they_build_on(world):
    start = world.service.start_recording
    said = await refused(start(GLOVE_TAKE), 409)
    assert said == "calibrate the headset first: head_camera_intrinsics.json could not be read"
    world.install("head_camera_intrinsics.json", good_record())
    said = await refused(start(GLOVE_TAKE), 409)
    assert said == "calibrate the headset first: head_camera_extrinsics.json could not be read"
    world.calibration.joinpath("head_camera_intrinsics.json").unlink()
    said = await refused(start({**CAMERA_TAKE, "mode": "extrinsic"}), 409)
    assert said.startswith("the head camera's intrinsics must be installed before its position is solved alone")
    assert world.recorder.calls == []
    # Solving the intrinsics too needs nothing installed.
    assert (await start(CAMERA_TAKE))["phase"] == "recording"


@pytest.mark.parametrize(
    ("change", "detail"),
    [
        ({"tool": "lidar"}, "tool must be camera or glove"),
        ({"operator": "   "}, "enter an operator name before recording"),
        ({"operator": 7}, "enter an operator name before recording"),
        ({"role": "chest"}, "role must be one of ego, wrist_left, wrist_right"),
        ({"role": ["ego"]}, "role must be one of ego, wrist_left, wrist_right"),
        ({"mode": "all"}, "mode must be one of both, intrinsic, extrinsic"),
        ({"role": "wrist_left"}, "a wrist camera's calibration solves its intrinsics only"),
        ({"board": None}, None),
        (
            {"board": {**BOARD, "charuco_squares": [2, 9]}},
            "the board needs between 3 and 64 squares along each side",
        ),
        ({"board": {**BOARD, "aruco_dict": "x" * 5000}}, None),
        ({"model": "wide"}, "model must be one of pinhole, fisheye, or null"),
        ({"model": ["fisheye"]}, "model must be one of pinhole, fisheye, or null"),
        ({"model": 4}, "model must be one of pinhole, fisheye, or null"),
    ],
)
async def test_a_malformed_recording_request_is_a_400_before_anything_is_touched(world, change, detail):
    said = await refused(world.service.start_recording({**CAMERA_TAKE, **change}), 400, detail)
    # A reason that quotes what was sent is cut to what a dialog shows.
    assert len(said) <= 300
    assert world.recorder.calls == [] and world.gate.asked == []


async def test_the_operator_name_is_normalised_as_recording_commands_normalise_it(world):
    await world.service.start_recording({**CAMERA_TAKE, "operator": "  Alex   Kim "})
    assert world.recorder.calls[1][1] == "Alex_Kim"


async def test_a_second_take_cannot_start_beside_one_that_is_recording_or_starting(world):
    first = asyncio.ensure_future(world.service.start_recording(CAMERA_TAKE))
    await asyncio.sleep(0)
    # The first request has been admitted and is still on its way to the recorder when the second arrives.
    await refused(
        world.service.start_recording(CAMERA_TAKE), 409, "a calibration recording is already in progress"
    )
    await first
    await refused(world.service.start_recording(GLOVE_TAKE), 409, "a calibration recording is already in progress")
    assert [call for call in world.recorder.calls if call[0] == "start"] == [("start", "alex", CALIBRATION_TASK)]
    # Once it has ended another may start.
    await world.service.stop_recording()
    assert (await world.service.start_recording(CAMERA_TAKE))["phase"] == "recording"


async def test_a_task_change_the_recorder_refuses_refuses_the_take(world):
    def closing(task_text, task_details=""):
        raise CoordinatorBusyError("recording session is closing")

    world.recorder.set_task = closing
    # The coordinator's own words are for the log; the tool says what the recording page says of the same.
    shutting_down = "The recorder is shutting down; no recording command is accepted."
    await refused(world.service.start_recording(CAMERA_TAKE), 409, shutting_down)
    assert world.task() == ("Pour water.", "left hand") and world.context.revision == 0


async def test_no_take_starts_while_the_last_calibration_task_text_is_still_in_place(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.finish(Disposition.KEPT)
    set_task = world.recorder.set_task

    def closing(task_text, task_details=""):
        raise CoordinatorBusyError("recording session is closing")

    world.recorder.set_task = closing
    assert (await world.service.poll_recording())["phase"] == "saved"
    # Started now, the take would remember the calibration text as the operator's own.
    await refused(world.service.start_recording(CAMERA_TAKE), 409, "finish the take being recorded first")
    world.recorder.set_task = set_task
    assert (await world.service.start_recording(CAMERA_TAKE))["phase"] == "recording"
    await world.service.cancel_recording()
    assert world.task() == ("Pour water.", "left hand")


async def test_stopping_needs_a_take_that_is_recording(world):
    await refused(world.service.stop_recording(), 409, "no calibration recording is in progress")
    await refused(world.service.cancel_recording(), 409, "no calibration recording is in progress")
    await world.service.start_recording(CAMERA_TAKE)
    await world.service.stop_recording()
    await refused(world.service.stop_recording(), 409, "no calibration recording is in progress")


async def test_stopping_a_take_that_already_ended_elsewhere_answers_with_what_became_of_it(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.finish(Disposition.KEPT)
    status = await world.service.stop_recording()
    assert (status["phase"], status["take"]) == ("saved", f"{SESSION}/episode_1")
    assert ("stopping", f"{SESSION}/episode_1") not in world.recorder.calls


async def test_a_stop_the_integrity_check_rejects_fails_the_recording_with_its_findings(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.disposition, world.recorder.quality = Disposition.REJECTED, NO_CAMERA_ROWS
    status = await world.service.stop_recording()
    assert status["phase"] == "failed" and status["take"] is None
    assert status["problem"] == f"the integrity check rejected it; {DATA_KEPT}. {NO_CAMERA_ROWS_SAID}"
    assert world.task() == ("Pour water.", "left hand")


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        # The recording page's sentences for the same refusals; what was raised stays in the log.
        (
            CoordinatorBusyError("ingress did not settle (conversion work still unresolved)"),
            "The take is still being written; try again in a moment.",
        ),
        (
            StateError("episode 'session_20260304-081500_abc123/episode_1' already has a discard in progress"),
            "Another recording command is still running; try again in a moment.",
        ),
        (RuntimeError("/data/session went away"), "the take could not be ended; see the backend log"),
        (
            ConfigurationError("required calibration asset missing: /data/run/session_rectification.json"),
            "A calibration file this station requires is missing or changed; see the backend log.",
        ),
        (
            ConfigurationError("quarantine location is a link: it must be a plain directory"),
            "The quarantine folder in the recording output is a link, so a take marked bad could not be set "
            "aside. Make it a plain folder on the recordings disk.",
        ),
        ("a full recordings disk", STORAGE_SENTENCES["full"]),
    ],
)
async def test_a_stop_the_recorder_refuses_leaves_the_take_recording(world, error, detail):
    await world.service.start_recording(CAMERA_TAKE)
    if error == "a full recordings disk":
        error = OSError(errno.ENOSPC, "No space left on device", str(world.root / SESSION / "episode_1.pending"))
    world.recorder.end_error = error
    said = await refused(world.service.stop_recording(), 409, detail)
    assert "/data" not in said and str(world.root) not in said and "episode_1" not in said
    status = await world.service.poll_recording()
    # Still recording, under the calibration task, and a later stop goes through.
    assert status["phase"] == "recording" and world.task() == (CALIBRATION_TASK, "")
    world.recorder.end_error = None
    assert (await world.service.stop_recording())["phase"] == "saved"


async def test_a_stop_refused_because_the_take_just_ended_elsewhere_settles_from_the_recorder(world):
    await world.service.start_recording(CAMERA_TAKE)

    async def ended_meanwhile(episode_id):
        world.recorder.finish(Disposition.KEPT)
        raise CoordinatorBusyError("no matching active episode")

    world.recorder.stop_episode = ended_meanwhile
    status = await world.service.stop_recording()
    assert (status["phase"], status["take"]) == ("saved", f"{SESSION}/episode_1")
    assert world.task() == ("Pour water.", "left hand")


async def test_a_take_being_stopped_says_so_and_cannot_be_stopped_twice(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.hold = asyncio.Event()
    stopping = asyncio.ensure_future(world.service.stop_recording())
    await until(lambda: world.recorder.operation == "stopping")
    assert (await world.service.poll_recording())["phase"] == "stopping"
    await refused(world.service.cancel_recording(), 409, "the calibration take is already being stopped")
    world.recorder.hold.set()
    assert (await stopping)["phase"] == "saved"


async def test_a_stop_finishes_and_restores_the_task_even_when_the_request_that_asked_goes_away(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.hold = asyncio.Event()
    stopping = asyncio.ensure_future(world.service.stop_recording())
    await until(lambda: world.recorder.operation == "stopping")
    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    world.recorder.hold.set()
    await until(lambda: world.task() == ("Pour water.", "left hand"))
    assert (await world.service.poll_recording())["phase"] == "saved"


async def test_a_start_is_followed_and_tracked_even_when_the_request_that_asked_goes_away(world):
    release, start = asyncio.Event(), world.recorder.start_episode

    async def owned_start(operator, **flags):
        # As the real coordinator starts a take: in a task of its own, which a cancelled caller does not stop.
        async def work():
            await release.wait()
            return await start(operator, **flags)

        return await asyncio.shield(asyncio.ensure_future(work()))

    world.recorder.start_episode = owned_start
    starting = asyncio.ensure_future(world.service.start_recording(CAMERA_TAKE))
    await until(lambda: world.task() == (CALIBRATION_TASK, ""))
    starting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await starting
    release.set()
    await until(lambda: world.recorder.started == 1)
    # The take the recorder started is the tool's: it is followed, and stopping it gives the task back.
    await until(lambda: world.service._recording is not None)
    assert (await world.service.poll_recording())["phase"] == "recording"
    assert (await world.service.stop_recording())["phase"] == "saved"
    assert world.task() == ("Pour water.", "left hand")


async def test_a_discard_finishes_and_restores_the_task_even_when_the_request_that_asked_goes_away(world):
    await world.service.start_recording(CAMERA_TAKE)
    world.recorder.hold = asyncio.Event()
    discarding = asyncio.ensure_future(world.service.cancel_recording())
    await until(lambda: world.recorder.operation == "discarding")
    discarding.cancel()
    with pytest.raises(asyncio.CancelledError):
        await discarding
    world.recorder.hold.set()
    # With no poll in between: the request's own work puts the task back, not a later look at the take.
    await until(lambda: world.task() == ("Pour water.", "left hand"))
    status = await world.service.poll_recording()
    assert (status["phase"], status["problem"]) == ("failed", CANCELLED)


async def test_a_recorder_that_became_busy_while_the_installed_files_were_read_refuses_the_take(world):
    world.install("head_camera_intrinsics.json", good_record())
    read = world.service._installed_prerequisites

    def take_starts_meanwhile(*arguments):
        world.recorder.operation = "starting"
        return read(*arguments)

    world.service._installed_prerequisites = take_starts_meanwhile
    await refused(
        world.service.start_recording({**CAMERA_TAKE, "mode": "extrinsic"}),
        409,
        "finish the take being recorded first",
    )
    # Refused by the tool's own second look, before the task text was touched.
    assert world.recorder.calls == [] and world.task() == ("Pour water.", "left hand")


async def test_polling_before_any_calibration_recording_is_a_404(world):
    await refused(world.service.poll_recording(), 404, "no calibration recording has been started")


# --- the live guide -------------------------------------------------------------------------------------------


async def test_the_camera_guide_follows_the_live_picture_and_draws_what_it_found(world):
    picture = board_picture()
    world.show(HEAD, picture)
    world.track()
    status = await world.service.start_recording(CAMERA_TAKE)
    guide = status["guide"]
    # The library's record, passed through, with the two keys that say guidance is there at all.
    assert (guide["available"], guide["unavailable_reason"], guide["ready"]) == (True, None, False)
    assert guide["board_visible"] is True and guide["corners"] > 6 and guide["views"] == 1
    assert guide["image_size_wh"] == [640, 480] and len(guide["corner_points"]) == guide["corners"]
    assert guide["views_needed"] == 30 and guide["hints"] and 0 < guide["coverage"]["fraction"] < 1
    # Both parts are solved, so the head must move, and the tracking that came with the picture counts.
    assert guide["head"]["tracking"] is True and guide["head"]["enough"] is False
    preview = status["preview"]
    shown = image_of(preview["jpeg"])
    assert (preview["width"], preview["height"]) == (640, 480) == (shown.shape[1], shown.shape[0])
    # The preview is the picture with the overlay on it, not the picture alone.
    assert np.abs(shown.astype(int) - picture.astype(int)).max() > 60
    json.dumps(status)

    # A second look at the same picture adds nothing; a new one a moment later is a new view.
    assert (await world.service.poll_recording())["guide"]["views"] == 1
    world.now += 1.5
    world.show(HEAD, board_picture(0.3))
    assert (await world.service.poll_recording())["guide"]["views"] == 2
    # The guidance stays to be read once the take ended; the picture is not sent again.
    ended = await world.service.stop_recording()
    assert ended["guide"]["views"] == 2 and ended["preview"] is None


#: A picture as large as a station's camera sends: the tests' board, enlarged.
STATION_SIZE = (1920, 1080)


def station_picture(place: float = 0.1) -> np.ndarray:
    return cv2.resize(board_picture(place), STATION_SIZE, interpolation=cv2.INTER_CUBIC)


@pytest.mark.parametrize("fed", [False, True], ids=["delivered as a JPEG", "fed decoded over LiveKit"])
async def test_a_large_live_picture_is_sent_shrunk_while_the_guide_looks_at_all_of_it(world, fed):
    picture = station_picture()
    if fed:
        world.roles["ego"] = REMOTE
        world.feed(REMOTE, picture)
    else:
        world.show(HEAD, picture)
    world.track()
    status = await world.service.start_recording(CAMERA_TAKE)
    guide, preview = status["guide"], status["preview"]
    # The guide found the board in the camera's own picture, and reports its corners in that picture's pixels.
    assert guide["image_size_wh"] == list(STATION_SIZE) and guide["corners"] > 6
    assert max(x for x, _ in guide["corner_points"]) > calibration_common.LIVE_PREVIEW_SIDE
    # What the page is sent is that picture at the size a page draws it, in its own shape, with the overlay on.
    shown = image_of(preview["jpeg"])
    assert (preview["width"], preview["height"]) == (960, 540) == (shown.shape[1], shown.shape[0])
    plain = cv2.resize(picture, (960, 540), interpolation=cv2.INTER_AREA)
    overlaid = np.abs(shown.astype(int) - plain.astype(int))
    assert overlaid.max() > 60 and np.median(overlaid) < 12
    # A corner is marked where the board's corner is in the shrunk picture, not where it is in the camera's.
    x, y = (round(n / 2) for n in guide["corner_points"][0])
    assert overlaid[y - 4 : y + 5, x - 4 : x + 5].max() > 60
    # A picture several times the size costs a reply no more than a few tens of kilobytes.
    assert len(json.dumps(status)) < 120_000
    await world.service.cancel_recording()


@pytest.mark.parametrize("fed", [False, True], ids=["delivered as a JPEG", "fed decoded over LiveKit"])
async def test_the_guide_is_handed_the_cameras_whole_picture_and_only_the_page_the_shrunk_one(
    world, monkeypatch, fed
):
    # The library's guide reports what it finds in the full picture's pixels whatever size it is fed, so what
    # the service reports cannot tell which picture the guide looked at. What it is handed can.
    real, built, looked_at = CaptureGuide, [], []

    class Guide:
        def __init__(self, board, size_wh, **options):
            built.append(tuple(size_wh))
            self._guide = real(board, size_wh, **options)

        def observe(self, frame, *arguments, **options):
            looked_at.append(frame.shape[:2])
            return self._guide.observe(frame, *arguments, **options)

    monkeypatch.setattr(calibration_service, "CaptureGuide", Guide)
    if fed:
        world.roles["ego"] = REMOTE
        world.feed(REMOTE, station_picture())
    else:
        world.show(HEAD, station_picture())
    world.track()
    status = await world.service.start_recording(CAMERA_TAKE)
    world.now += 1.5
    (world.feed(REMOTE, station_picture(0.3)) if fed else world.show(HEAD, station_picture(0.3)))
    await world.service.poll_recording()
    # Built for the camera's size, and shown every one of its pixels at every look: the solve will pick its
    # views from the same pictures, so a board too small to find in a shrunk one must still be found here.
    assert built == [STATION_SIZE]
    assert looked_at == [(1080, 1920), (1080, 1920)]
    # The page, meanwhile, was sent the shrunk picture.
    assert (status["preview"]["width"], status["preview"]["height"]) == (960, 540)
    await world.service.cancel_recording()


def test_a_live_picture_is_shrunk_to_the_size_it_is_sent_at_and_never_enlarged():
    large = np.zeros((1080, 1920, 3), np.uint8)
    shrunk, scale = calibration_common.live_preview(large)
    assert (shrunk.shape, scale) == ((540, 960, 3), 0.5)
    # A portrait picture is held to the same length along its longer side.
    tall, scale = calibration_common.live_preview(np.zeros((1920, 1080, 3), np.uint8))
    assert (tall.shape, scale) == ((960, 540, 3), 0.5)
    # A picture no larger than that is sent as it is: the very array, not a copy and not an enlargement.
    for size in [(480, 640, 3), (540, 960, 3)]:
        small = np.zeros(size, np.uint8)
        same, scale = calibration_common.live_preview(small)
        assert same is small and scale == 1.0


async def test_the_live_picture_is_drawn_and_encoded_in_a_worker_thread_never_on_the_event_loop(
    world, monkeypatch
):
    loop_thread = threading.current_thread()
    threads: dict[str, threading.Thread] = {}

    def noting(name, work):
        def noted(*args, **kwargs):
            threads[name] = threading.current_thread()
            return work(*args, **kwargs)

        return noted

    for name in ("jpeg_text", "annotate", "live_preview", "decoded_jpeg"):
        monkeypatch.setattr(calibration_service, name, noting(name, getattr(calibration_service, name)))
    world.show(HEAD, station_picture())
    world.track()
    await world.service.start_recording(CAMERA_TAKE)
    world.now += 0.2
    world.show(HEAD, station_picture(0.3))
    await world.service.poll_recording()
    assert sorted(threads) == ["annotate", "decoded_jpeg", "jpeg_text", "live_preview"]
    assert all(thread is not loop_thread for thread in threads.values())
    await world.service.cancel_recording()


async def test_a_picture_the_page_already_holds_is_named_and_not_sent_again(world):
    world.show(HEAD, board_picture())
    world.track()
    started = await world.service.start_recording(CAMERA_TAKE)
    first = started["preview"]
    # Each picture is named by the take's own id and its number in the take.
    episode = world.service._recording.episode_id
    assert first["seq"] == f"{episode}:1" and isinstance(first["jpeg"], str)
    # Asked by a page that holds it, with no newer picture: its name and size, and no JPEG.
    held = await world.service.poll_recording(first["seq"])
    assert held["preview"] == {"width": 640, "height": 480, "seq": first["seq"]}
    # The guide's record and the take's clock are sent all the same.
    assert held["guide"]["views"] == 1 and held["phase"] == "recording"
    # A page that holds none, or another, is sent the picture; what the service keeps was not cut for the first.
    assert (await world.service.poll_recording())["preview"] == first
    assert (await world.service.poll_recording("another-take:1"))["preview"] == first
    # A new picture has a new name, and is sent to the page that held the one before.
    world.now += 1.5
    world.show(HEAD, board_picture(0.3))
    newer = (await world.service.poll_recording(first["seq"]))["preview"]
    assert newer["seq"] == f"{episode}:2" and isinstance(newer["jpeg"], str) and newer["jpeg"] != first["jpeg"]
    await world.service.cancel_recording()
    # Another take's pictures are named after that take, so one take's picture is never taken for another's.
    world.now += 1.0
    world.show(HEAD, board_picture())
    again = await world.service.start_recording(CAMERA_TAKE)
    assert again["preview"]["seq"] == f"{world.service._recording.episode_id}:1" != first["seq"]
    await world.service.cancel_recording()


async def test_the_guide_asks_only_for_what_the_mode_solves(world):
    world.show(HEAD, board_picture())
    intrinsic = await world.service.start_recording({**CAMERA_TAKE, "mode": "intrinsic"})
    assert intrinsic["guide"]["head"] is None
    assert any("corner" in hint for hint in intrinsic["guide"]["hints"])
    await world.service.cancel_recording()
    world.install("head_camera_intrinsics.json", good_record())
    world.now += 5
    world.show(HEAD, board_picture())
    world.track()
    extrinsic = await world.service.start_recording({**CAMERA_TAKE, "mode": "extrinsic"})
    # Coverage of the picture's corners matters to the intrinsics alone; the head has only begun to move.
    assert extrinsic["guide"]["head"]["tracking"] is True and extrinsic["guide"]["head"]["enough"] is False
    assert any("views collected" in hint for hint in extrinsic["guide"]["hints"])
    assert not any("corner" in hint for hint in extrinsic["guide"]["hints"])


async def test_the_guide_is_told_the_lens_model_the_take_is_for_since_a_fisheye_solve_wants_more_views(
    world, monkeypatch
):
    told = []
    real = CaptureGuide

    def noted(*arguments, **options):
        told.append(options)
        return real(*arguments, **options)

    monkeypatch.setattr(calibration_service, "CaptureGuide", noted)
    world.install("head_camera_intrinsics.json", good_record())
    guides = []
    for mode, named in (("intrinsic", "fisheye"), ("both", "pinhole"), ("extrinsic", "fisheye")):
        world.now += 5
        world.show(HEAD, board_picture())
        guides.append(
            (await world.service.start_recording({**CAMERA_TAKE, "mode": mode, "model": named}))["guide"]
        )
        await world.service.cancel_recording()
    # A take that solves no lens leaves the guide its own count of views.
    assert [options.get("model") for options in told] == ["fisheye", "pinhole", None]
    assert "model" not in told[2]
    fisheye, pinhole, _position = guides
    assert fisheye["views_needed"] >= pinhole["views_needed"]
    # Under a fisheye lens the live guide measures no tilt variety: the page is sent no figure for it, and
    # nothing here asks for one. Under the other model it is a number.
    assert fisheye["evidence"]["tilt_spread"] is None and isinstance(pinhole["evidence"]["tilt_spread"], float)


async def test_without_a_live_picture_the_take_records_and_the_guide_says_why_it_is_silent(world):
    # A camera that arrives over LiveKit has a picture in the backend only once the take is fed its frames.
    world.roles["wrist_left"] = REMOTE
    status = await world.service.start_recording({**CAMERA_TAKE, "role": "wrist_left", "mode": "intrinsic"})
    assert status["phase"] == "recording" and status["preview"] is None
    # Whether the take is getting tracking rows is known without a picture, and said.
    assert status["guide"] == {
        "available": False,
        "unavailable_reason": NO_LIVE_PICTURE,
        "ready": False,
        "hints": [NOTHING_TRACKED],
        **UNTRACKED,
    }
    world.track()
    tracked = (await world.service.poll_recording())["guide"]
    assert tracked == {
        "available": False,
        "unavailable_reason": NO_LIVE_PICTURE,
        "ready": False,
        "hints": [],
        **TRACKED,
    }
    await world.service.cancel_recording()
    # A camera the capture server delivers, before its first picture and once its pictures stopped.
    assert (await world.service.start_recording(CAMERA_TAKE))["guide"]["unavailable_reason"] == NO_LIVE_PICTURE
    world.show(HEAD, board_picture())
    assert (await world.service.poll_recording())["guide"]["available"] is True
    world.now += 2.5
    stale = await world.service.poll_recording()
    assert stale["guide"]["unavailable_reason"] == NO_LIVE_PICTURE and stale["preview"] is None
    assert stale["phase"] == "recording"


async def test_a_camera_that_arrives_over_livekit_is_guided_by_the_frames_the_take_is_fed(world):
    world.roles["wrist_left"] = REMOTE
    world.track()
    take = {**CAMERA_TAKE, "role": "wrist_left", "mode": "intrinsic"}
    status = await world.service.start_recording(take)
    # Until the recorder is fed the camera's first frame there is nothing to look at.
    assert status["guide"]["unavailable_reason"] == NO_LIVE_PICTURE and status["preview"] is None
    picture = board_picture()
    world.feed(REMOTE, picture)
    status = await world.service.poll_recording()
    guide = status["guide"]
    # The same guide, on the same pictures the take records: the board is found and the view counted.
    assert (guide["available"], guide["unavailable_reason"]) == (True, None)
    assert guide["board_visible"] is True and guide["corners"] > 6 and guide["views"] == 1
    assert guide["image_size_wh"] == [640, 480]
    shown = image_of(status["preview"]["jpeg"])
    assert (
        (status["preview"]["width"], status["preview"]["height"]) == (640, 480) == (shown.shape[1], shown.shape[0])
    )
    # The frame arrives in the recorder's channel order and is shown in the page's: the picture with the
    # overlay on it, in its own colours.
    overlaid = np.abs(shown.astype(int) - picture.astype(int))
    assert overlaid.max() > 60 and np.median(overlaid) < 12
    # The frame noted is the take's own array: looking at it writes nothing into it.
    assert np.array_equal(world.frames.newest(REMOTE).image, cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
    # A second look at the same frame adds nothing; a new one a moment later is a new view.
    assert (await world.service.poll_recording())["guide"]["views"] == 1
    world.now += 1.5
    world.feed(REMOTE, board_picture(0.3))
    assert (await world.service.poll_recording())["guide"]["views"] == 2
    # Frames that stopped arriving are no live picture, as with a camera the capture server delivers.
    world.now += 2.5
    stale = await world.service.poll_recording()
    assert stale["guide"]["unavailable_reason"] == NO_LIVE_PICTURE and stale["preview"] is None
    assert stale["phase"] == "recording"
    # Another camera's frames are not this take's picture.
    world.feed(LEFT, board_picture())
    assert (await world.service.poll_recording())["guide"]["unavailable_reason"] == NO_LIVE_PICTURE
    await world.service.cancel_recording()


async def test_a_delivered_picture_is_looked_at_before_a_frame_the_take_is_fed(world):
    world.track()
    # A camera the capture server delivers and the recorder is also fed: the delivered picture is the live one.
    world.show(HEAD, board_picture())
    world.feed(HEAD, np.zeros((480, 640, 3), np.uint8))
    status = await world.service.start_recording(CAMERA_TAKE)
    assert status["guide"]["board_visible"] is True
    # Once the delivered pictures stopped, the frames the take is fed are what there is to look at.
    world.now += 2.5
    world.track()
    world.feed(HEAD, board_picture(0.3))
    assert (await world.service.poll_recording())["guide"]["views"] == 2


async def test_whatever_the_librarys_guide_says_of_a_picture_reaches_the_page_as_it_said_it(world, monkeypatch):
    real = CaptureGuide
    records = []

    class Wider:
        """A status that says more than this backend knows of, as a newer library's does."""

        def __init__(self, status):
            self._status = status

        def to_record(self) -> dict:
            said = {
                **self._status.to_record(),
                "corners_total": 40,
                "head_tracking": {"state": "lost", "lost_s_ago": 1.5, "healthy_s": 3.0, "healthy_s_wanted": 10.0},
            }
            records.append(said)
            return said

        def __getattr__(self, name):
            return getattr(self._status, name)

    class Guide:
        def __init__(self, *arguments, **options):
            self._guide = real(*arguments, **options)

        def observe(self, *arguments, **options):
            return Wider(self._guide.observe(*arguments, **options))

    monkeypatch.setattr(calibration_service, "CaptureGuide", Guide)
    world.show(HEAD, board_picture())
    world.track()
    guide = (await world.service.start_recording(CAMERA_TAKE))["guide"]
    (said,) = records
    # Every key the library's status holds, the ones this backend never heard of among them, with its value;
    # the backend adds whether there is guidance at all and what the tracking shows, and words the hints.
    added = {"available", "unavailable_reason", "tracking_recorded", "headset_tracked", "controllers_tracked"}
    assert set(guide) == set(said) | added
    assert {key: guide[key] for key in said if key not in ("hints", "ready")} == json.loads(
        json.dumps({key: value for key, value in said.items() if key not in ("hints", "ready")})
    )
    assert guide["corners_total"] == 40 and guide["head_tracking"]["lost_s_ago"] == 1.5


# --- the head track: every head pose that arrives, not one per picture ----------------------------------------


def arrived(captured_s: float, payload: bytes | None = None, **overrides) -> TrackingSlot:
    """A tracking sample as the preview cache keeps it, stamped by the capture server at ``captured_s``."""
    carried = tracking_payload(**overrides) if payload is None else payload
    return TrackingSlot(0, round(captured_s * 1e9), 0, carried, received_monotonic=0.0)


def head_at(x: float) -> dict:
    """A tracking sample's values with the head at ``x`` along its first axis, to tell one pose from the next."""
    return {"head.position": (x, 0.0, 0.0)}


def places(track) -> list[float]:
    """Where the head is, along that axis, in each pose of a head track."""
    return [round(float(pose[0, 3]), 6) for _, pose in track]


def times(track) -> list[float]:
    return [seconds for seconds, _ in track]


POSITION_TAKE = {**CAMERA_TAKE, "mode": "extrinsic"}


def test_the_head_track_places_its_poses_by_their_capture_times_on_the_guides_clock():
    request = parse_recording_request(POSITION_TAKE)
    # Where one capture time lies on the guide's clock, the same for a whole take.
    anchor = (500.0, round(10.05e9))
    samples = [arrived(10.00, **head_at(0.1)), arrived(10.02, **head_at(0.2)), arrived(10.05, **head_at(0.3))]
    track = head_track(request, samples, anchor, -np.inf)
    # Each by how long before or after the anchored one the capture server stamped it, whenever it arrived.
    assert times(track) == pytest.approx([499.95, 499.97, 500.0]) and places(track) == [0.1, 0.2, 0.3]
    # Each is the pose the recorder's own conversion gives, as the pose that goes with the picture is.
    assert all(pose.shape == (4, 4) for _, pose in track)
    assert np.array_equal(track[-1][1], live_tracking(samples[-1].payload).head)
    # The samples of a later look lie as far from these as they were captured, since the anchor is the same.
    later = [arrived(10.07, **head_at(0.4)), arrived(10.09, **head_at(0.5))]
    more = head_track(request, later, anchor, times(track)[-1])
    assert times(more) == pytest.approx([500.02, 500.04]) and places(more) == [0.4, 0.5]
    # Times rise strictly from the last pose handed over before.
    assert times(head_track(request, samples, anchor, 499.96)) == pytest.approx([499.97, 500.0])
    assert head_track(request, samples, anchor, 500.0) == []
    assert head_track(request, [], anchor, -np.inf) == []


def test_the_head_track_keeps_the_capture_spacing_of_times_as_large_as_a_wall_clocks():
    request = parse_recording_request(POSITION_TAKE)
    # Nanoseconds since 1970 are more digits than a float holds: the spacing is taken before any rounding.
    epoch_ns, step_ns = 1_700_000_000_000_000_000, 11_111_111
    samples = [TrackingSlot(0, epoch_ns + step * step_ns, 0, tracking_payload(), 0.0) for step in range(4)]
    track = head_track(request, samples, (500.0, epoch_ns), -np.inf)
    assert np.allclose(np.diff(times(track)), step_ns / 1e9, rtol=0, atol=1e-12) and times(track)[0] == 500.0


def test_the_head_track_holds_only_moments_the_take_stores_a_head_pose_for():
    request = parse_recording_request(POSITION_TAKE)
    samples = [
        arrived(10.00, **head_at(0.1)),
        # A controller lost: the recorder writes no tracking row, so the take has no head pose of this moment.
        arrived(10.01, **{"controller_left.aim_is_valid": 0}, **head_at(0.2)),
        arrived(10.02, **{"head.is_valid": 0}),
        arrived(10.03, payload=b"not a tracking sample"),
        arrived(10.04, **head_at(0.5)),
    ]
    track = head_track(request, samples, (500.0, round(10.04e9)), -np.inf)
    # The others keep the times their own capture puts them at.
    assert places(track) == [0.1, 0.5] and times(track) == pytest.approx([499.96, 500.0])


def test_only_a_sample_stamped_no_later_than_the_one_before_it_is_left_out_of_the_head_track():
    request = parse_recording_request(POSITION_TAKE)
    samples = [
        arrived(10.0, **head_at(0.1)),
        # Stamped the same as the one before: a duplicate.
        arrived(10.0, **head_at(0.2)),
        arrived(10.2, **head_at(0.3)),
        # Stamped earlier than the one before: out of order.
        arrived(10.1, **head_at(0.4)),
        arrived(10.3, **head_at(0.5)),
    ]
    track = head_track(request, samples, (500.0, round(10.0e9)), -np.inf)
    assert places(track) == [0.1, 0.3, 0.5] and times(track) == pytest.approx([500.0, 500.2, 500.3])
    assert all(later > earlier for earlier, later in zip(times(track), times(track)[1:], strict=False))


def noting_guide(monkeypatch) -> list[dict]:
    """Have the service build the library's own camera guide, and keep what each look hands it."""
    real, handed = CaptureGuide, []

    class Guide:
        def __init__(self, *arguments, **options):
            self._guide = real(*arguments, **options)

        def observe(self, frame, head_pose, now_seconds, **options):
            handed.append({"head_pose": head_pose, "now": now_seconds, **options})
            return self._guide.observe(frame, head_pose, now_seconds, **options)

    monkeypatch.setattr(calibration_service, "CaptureGuide", Guide)
    return handed


async def test_a_take_that_solves_the_position_hands_its_guide_every_head_pose_since_the_last_look(
    world, monkeypatch
):
    handed = noting_guide(monkeypatch)
    # The position alone is solved against the installed lens.
    world.install("head_camera_intrinsics.json", good_record())
    # What arrived before the take began is not the take's.
    world.track(**head_at(9.0))
    world.now += 0.1
    world.track(**head_at(9.1))
    world.show(HEAD, board_picture())
    await world.service.start_recording(POSITION_TAKE)
    first = handed[0]
    # Handed over at every look, empty when nothing arrived since: the guide's head track comes from here.
    assert first["head_track"] == [] and first["counts"] is True
    # The pose that goes with the picture is the newest one, as it was.
    assert first["head_pose"][0, 3] == pytest.approx(9.1)
    for step in range(1, 6):
        world.now += 0.02
        world.track(**head_at(0.01 * step))
    world.show(HEAD, board_picture(0.3))
    await world.service.poll_recording()
    look = handed[1]
    track = look["head_track"]
    # Every pose that arrived between the two pictures, oldest first, a fiftieth of a second apart as the
    # capture server stamped them. The newest arrived at this very moment, and lies there.
    assert places(track) == [0.01, 0.02, 0.03, 0.04, 0.05]
    assert times(track)[-1] == look["now"] == world.now and np.allclose(np.diff(times(track)), 0.02)
    assert np.array_equal(track[-1][1], look["head_pose"])
    # A poll without a new picture does not reach the guide, and takes no pose away from the next that does.
    world.now += 0.02
    world.track(**head_at(0.06))
    await world.service.poll_recording()
    assert len(handed) == 2
    world.now += 0.02
    world.track(**head_at(0.07))
    world.show(HEAD, board_picture(0.5))
    await world.service.poll_recording()
    again = handed[2]["head_track"]
    assert places(again) == [0.06, 0.07] and times(again)[-1] == pytest.approx(world.now)
    # One track across the looks: a fiftieth of a second from one look's last pose to the next look's first.
    assert np.allclose(np.diff([*times(track), *times(again)]), 0.02)
    # A new picture with no new pose: nothing to hand over, and the pose that goes with it is the newest still.
    world.now += 0.02
    world.show(HEAD, board_picture(0.7))
    await world.service.poll_recording()
    assert handed[3]["head_track"] == [] and handed[3]["head_pose"][0, 3] == pytest.approx(0.07)
    # What the page receives is what the guide makes of it, and nothing else.
    status = await world.service.poll_recording()
    assert "head_track" not in status["guide"] and "head_track" not in status


async def test_the_spacing_of_two_poses_is_their_capture_spacing_across_two_looks_however_they_arrived(
    world, monkeypatch
):
    handed = noting_guide(monkeypatch)
    world.install("head_camera_intrinsics.json", good_record())
    world.show(HEAD, board_picture())
    # The capture server stamps on a clock of its own.
    world.track(captured=7000.0)
    await world.service.start_recording(POSITION_TAKE)
    # Three poses captured a fiftieth of a second apart arrive in one bunch.
    world.now += 0.10
    for step in (1, 2, 3):
        world.track(captured=7000.0 + 0.02 * step, **head_at(0.01 * step))
    world.show(HEAD, board_picture(0.3))
    await world.service.poll_recording()
    first = handed[1]["head_track"]
    # The take's capture times are placed once, here: the newest lies where it arrived.
    assert times(first) == pytest.approx([world.now - 0.04, world.now - 0.02, world.now])
    # The next look comes sooner than the capture time its poses span.
    world.now += 0.03
    for step in (4, 5, 6):
        world.track(captured=7000.0 + 0.02 * step, **head_at(0.01 * step))
    world.show(HEAD, board_picture(0.5))
    status = await world.service.poll_recording()
    look = handed[2]
    second = look["head_track"]
    # None is dropped at the look's edge, and the spacing is the capture spacing everywhere, across the two
    # looks as within each.
    assert places(second) == [0.04, 0.05, 0.06]
    assert np.allclose(np.diff([*times(first), *times(second)]), 0.02)
    # So the newest lies a little after the time the guide is given for this picture, which the guide takes.
    assert times(second)[-1] == pytest.approx(look["now"] + 0.03) and times(second)[-1] > look["now"]
    assert status["guide"]["available"] is True and status["guide"]["head"]["health"]["dense"] is True


async def test_poses_that_stopped_arriving_keep_their_own_times_and_a_gap_is_handed_over_as_far_as_it_is_kept(
    world, monkeypatch
):
    handed = noting_guide(monkeypatch)
    world.show(HEAD, board_picture())
    world.track()
    await world.service.start_recording(CAMERA_TAKE)
    # Two poses arrive, then tracking stops for longer than a sample counts as live.
    world.now += 0.1
    world.track(**head_at(0.1))
    world.now += 0.1
    world.track(**head_at(0.2))
    world.now += 2.5
    world.show(HEAD, board_picture(0.3))
    await world.service.poll_recording()
    # No pose goes with this picture. The two are handed over as what they are: poses of two and a half
    # seconds ago, placed by when the newest of them arrived and not by when the look came.
    stale = handed[1]
    assert stale["head_pose"] is None and places(stale["head_track"]) == [0.1, 0.2]
    assert times(stale["head_track"]) == pytest.approx([world.now - 2.6, world.now - 2.5])
    # Tracking is back: the new pose lies where its capture time puts it against those.
    world.now += 0.5
    world.track(**head_at(0.3))
    world.show(HEAD, board_picture(0.5))
    await world.service.poll_recording()
    track = handed[2]["head_track"]
    assert places(track) == [0.3] and times(track) == pytest.approx([world.now])
    # Tracking goes on while no picture arrives for longer than samples are kept: a gap. What is still kept
    # is handed over all the same.
    world.now += 1.0
    world.track(**head_at(0.4))
    world.now += TRACKING_HISTORY_SECONDS + 1.0
    world.track(**head_at(0.5))
    world.now += 0.05
    world.track(**head_at(0.6))
    world.show(HEAD, board_picture(0.7))
    await world.service.poll_recording()
    after_the_gap = handed[3]["head_track"]
    assert places(after_the_gap) == [0.5, 0.6]
    # Placed as every pose of the take is: the gap moves nothing.
    assert times(after_the_gap) == pytest.approx([world.now - 0.05, world.now])
    assert times(after_the_gap)[0] - times(track)[-1] == pytest.approx(TRACKING_HISTORY_SECONDS + 2.0)


async def test_a_moment_the_take_does_not_store_is_not_in_the_head_track_whichever_pose_goes_with_the_picture(
    world, monkeypatch
):
    handed = noting_guide(monkeypatch)
    world.install("head_camera_intrinsics.json", good_record())
    world.show(HEAD, board_picture())
    world.track()
    await world.service.start_recording(POSITION_TAKE)
    world.now += 0.02
    world.track(**head_at(0.1))
    world.now += 0.02
    world.track(**{"controller_left.aim_is_valid": 0}, **head_at(0.2))
    world.now += 0.02
    world.track(**{"head.is_valid": 0})
    world.now += 0.02
    world.track(**head_at(0.4))
    world.show(HEAD, board_picture(0.3))
    await world.service.poll_recording()
    track = handed[1]["head_track"]
    assert places(track) == [0.1, 0.4] and times(track) == pytest.approx([world.now - 0.06, world.now])
    # The newest sample is of a moment the take does not store: no pose goes with the picture, which is
    # credited nothing, and the pose before it is handed over at its own time.
    world.now += 0.02
    world.track(**head_at(0.5))
    world.now += 0.02
    world.track(**{"controller_right.aim_is_valid": 0}, **head_at(0.6))
    world.show(HEAD, board_picture(0.5))
    await world.service.poll_recording()
    look = handed[2]
    assert look["head_pose"] is None and look["counts"] is False
    assert places(look["head_track"]) == [0.5] and times(look["head_track"]) == pytest.approx([world.now - 0.02])


async def test_a_take_that_solves_no_position_and_the_glove_tools_take_are_guided_as_they_were(world, monkeypatch):
    handed = noting_guide(monkeypatch)
    world.show(HEAD, board_picture())
    world.track()
    await world.service.start_recording({**CAMERA_TAKE, "mode": "intrinsic"})
    world.now += 0.02
    world.track(**head_at(0.1))
    world.show(HEAD, board_picture(0.3))
    await world.service.poll_recording()
    # The lens alone is solved from every frame: its guide is told of no head track, and none is taken for it.
    assert len(handed) == 2 and all("head_track" not in look for look in handed)
    assert [sample.sequence for sample in world.preview.tracking_after(None)] == [1, 2]
    await world.service.cancel_recording()
    # The glove tool's guide takes the newest tracking sample, as it did.
    world.calibrate_headset()
    real, glove_looks = HandViewGuide, []

    class Hands:
        def __init__(self, *arguments, **options):
            self._guide = real(*arguments, **options)

        def observe(self, *arguments, **options):
            glove_looks.append((len(arguments), options))
            return self._guide.observe(*arguments, **options)

    monkeypatch.setattr(calibration_service, "HandViewGuide", Hands)
    world.now += 1.0
    world.show(HEAD, board_picture())
    world.track(**IN_VIEW)
    await world.service.start_recording(GLOVE_TAKE)
    world.now += 0.02
    world.track(**IN_VIEW)
    world.show(HEAD, board_picture(0.3))
    await world.service.poll_recording()
    assert glove_looks == [(4, {}), (4, {})] and len(handed) == 2


async def test_a_picture_that_does_not_decode_or_breaks_the_guide_never_fails_the_poll(world, monkeypatch, caplog):
    world.show(HEAD, raw=b"not a jpeg")
    world.track()
    status = await world.service.start_recording(CAMERA_TAKE)
    assert status["guide"]["unavailable_reason"] == "the live picture could not be decoded"
    world.show(HEAD, raw=b"")
    assert (await world.service.poll_recording())["guide"]["available"] is False

    def broken(self, frame, head_pose, now_seconds, **options):
        raise RuntimeError("detector fell over at /opt/models")

    monkeypatch.setattr(CaptureGuide, "observe", broken)
    world.show(HEAD, board_picture())
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.calibration_service"):
        status = await world.service.poll_recording()
    silent = {"available": False, "unavailable_reason": GUIDE_FAILED, "ready": False, "hints": []}
    assert status["guide"] == {**silent, **TRACKED}
    assert status["phase"] == "recording" and "detector fell over" in caplog.text


async def test_the_guide_says_first_when_the_take_is_getting_no_tracking_rows(world):
    world.show(HEAD, board_picture())
    world.track()
    guide = (await world.service.start_recording(CAMERA_TAKE))["guide"]
    assert {key: guide[key] for key in TRACKED} == TRACKED and guide["head"]["tracking"] is True
    assert not any("not tracked" in hint for hint in guide["hints"])

    counted = {key: guide[key] for key in ("views", "coverage")}
    moved = {key: guide["head"][key] for key in ("position_spread_m", "rotation_deg")}
    assert counted["views"] == 1 and 0 < counted["coverage"]["fraction"] < 1

    # The headset alone is not enough: the recorder writes a row only with both controllers tracked as well.
    # The position is solved from the frames that have a row, so this picture, which shows the board elsewhere
    # under a head that moved, adds no view, no coverage and no head motion.
    world.now += 1.5
    picture = board_picture(0.5)
    world.show(HEAD, picture)
    world.track(**{"controller_left.aim_is_valid": 0, "head.position": (0.4, 0.2, 0.1)})
    status = await world.service.poll_recording()
    guide = status["guide"]
    assert (guide["tracking_recorded"], guide["headset_tracked"]) == (False, True)
    assert guide["controllers_tracked"] == {"left": False, "right": True}
    # Said before what is left to do: while nothing is counted, tracking is what to get back. The library's
    # own "no head pose" hint would point at the headset, which is tracked; it is left out.
    assert guide["hints"][:2] == [f"The left controller is not tracked: {ROWS_RULE}", VIEWS_NOT_COUNTED]
    assert any("views collected" in hint for hint in guide["hints"][2:])
    assert not any("Head tracking is not arriving" in hint for hint in guide["hints"])
    assert guide["ready"] is False and {key: guide[key] for key in counted} == counted
    assert guide["head"]["tracking"] is False and {key: guide["head"][key] for key in moved} == moved
    # The picture is still looked at: the board is found, and its corners are drawn over what is shown.
    assert guide["board_visible"] is True and guide["corners"] > 6
    assert len(guide["corner_points"]) == guide["corners"]
    assert np.abs(image_of(status["preview"]["jpeg"]).astype(int) - picture.astype(int)).max() > 60

    # Without a new picture the tracking is still read, and every line about it is said from the newest
    # sample: once rows are recorded again, only what the last picture showed is left to say.
    shown = guide["hints"][2:]
    world.track(**{"head.position": (0.4, 0.2, 0.1)})
    guide = (await world.service.poll_recording())["guide"]
    assert guide["tracking_recorded"] is True and guide["hints"] == shown
    assert {key: guide[key] for key in counted} == counted
    # And lost again between two pictures, both lines are back before the same picture's own.
    world.track(**{"head.is_valid": 0})
    guide = (await world.service.poll_recording())["guide"]
    assert guide["hints"] == [f"The headset is not tracked: {ROWS_RULE}", VIEWS_NOT_COUNTED, *shown]
    world.track(**{"head.position": (0.4, 0.2, 0.1)})
    assert (await world.service.poll_recording())["guide"]["hints"] == shown
    # And the next picture counts again, with the head pose that came with it.
    world.now += 1.5
    world.show(HEAD, board_picture(0.5))
    guide = (await world.service.poll_recording())["guide"]
    assert guide["views"] == 2 and guide["coverage"]["fraction"] > counted["coverage"]["fraction"]
    assert guide["head"]["tracking"] is True
    assert guide["head"]["position_spread_m"] > moved["position_spread_m"]
    assert VIEWS_NOT_COUNTED not in guide["hints"] and len(guide["hints"]) > 1


async def test_a_take_that_solves_only_the_intrinsics_counts_every_picture_since_its_solve_uses_every_frame(world):
    world.show(HEAD, board_picture())
    guide = (await world.service.start_recording({**CAMERA_TAKE, "mode": "intrinsic"}))["guide"]
    # No tracking arrives at all: the take would not be kept, which is said, but its views are what they are.
    assert guide["tracking_recorded"] is False and guide["views"] == 1 and guide["hints"][0] == NOTHING_TRACKED
    assert VIEWS_NOT_COUNTED not in guide["hints"] and any("views collected" in hint for hint in guide["hints"])
    world.now += 1.5
    world.show(HEAD, board_picture(0.5))
    guide = (await world.service.poll_recording())["guide"]
    assert guide["views"] == 2 and 0 < guide["coverage"]["fraction"] < 1


async def test_a_position_only_take_counts_nothing_before_its_first_tracking_row(world):
    world.install("head_camera_intrinsics.json", good_record())
    world.show(HEAD, board_picture())
    guide = (await world.service.start_recording({**CAMERA_TAKE, "mode": "extrinsic"}))["guide"]
    # Never credited yet: the counts are the guide's own beginning, and the board in view is still reported.
    assert (guide["views"], guide["coverage"]["fraction"], guide["board_visible"]) == (0, 0.0, True)
    assert guide["hints"][:2] == [NOTHING_TRACKED, VIEWS_NOT_COUNTED] and guide["head"]["tracking"] is False
    # However many pictures go by untracked, with the board in them or not.
    world.now += 1.5
    world.show(HEAD, synthetic.blank_frame())
    guide = (await world.service.poll_recording())["guide"]
    assert (guide["views"], guide["coverage"]["fraction"], guide["board_visible"]) == (0, 0.0, False)
    world.now += 1.5
    world.show(HEAD, board_picture(0.5))
    world.track()
    assert (await world.service.poll_recording())["guide"]["views"] == 1


async def test_a_guide_that_had_enough_is_not_ready_while_no_tracking_row_is_recorded(world, monkeypatch):
    observe = CaptureGuide.observe
    done = "Enough has been captured: you can stop the take."

    def enough(self, frame, head_pose, now_seconds, **options):
        status = observe(self, frame, head_pose, now_seconds, **options)
        return dataclasses.replace(status, ready=True, hints=[done])

    monkeypatch.setattr(CaptureGuide, "observe", enough)
    world.show(HEAD, board_picture())
    world.track()
    guide = (await world.service.start_recording(CAMERA_TAKE))["guide"]
    assert (guide["ready"], guide["hints"]) == (True, [done])
    world.track(**{"head.is_valid": 0})
    guide = (await world.service.poll_recording())["guide"]
    # Stopping now is not what to say to someone whose take is recording no tracking.
    assert (guide["ready"], guide["hints"]) == (False, [f"The headset is not tracked: {ROWS_RULE}"])
    # A picture that arrives meanwhile is not counted, and takes nothing from what was reached.
    world.now += 1.5
    world.show(HEAD, board_picture(0.5))
    guide = (await world.service.poll_recording())["guide"]
    assert (guide["ready"], guide["hints"]) == (False, [f"The headset is not tracked: {ROWS_RULE}"])
    world.track()
    guide = (await world.service.poll_recording())["guide"]
    assert (guide["ready"], guide["hints"]) == (True, [done])


def test_the_hint_names_every_device_whose_tracking_the_recorder_is_missing():
    pose = np.eye(4)

    def hint(head, left, right, recorded=False):
        gloves = {"left": True, "right": True}
        return untracked_hint(LiveTracking(head, {"left": left, "right": right}, gloves, recorded))

    assert hint(pose, pose, pose, recorded=True) is None
    assert hint(None, pose, pose) == f"The headset is not tracked: {ROWS_RULE}"
    assert hint(pose, pose, None) == f"The right controller is not tracked: {ROWS_RULE}"
    assert hint(pose, None, None) == f"Both controllers are not tracked: {ROWS_RULE}"
    assert hint(None, None, pose) == f"The headset and the left controller are not tracked: {ROWS_RULE}"
    assert hint(None, None, None) == NOTHING_TRACKED
    # The recorder decides what a row needs; a sample it would not store is still said to be missing.
    assert hint(pose, pose, pose) == f"A tracking device is not tracked: {ROWS_RULE}"
    assert live_tracking(tracking_payload()).recorded is True
    assert live_tracking(tracking_payload(**{"controller_right.aim_is_valid": 0})).recorded is False


async def test_the_glove_guide_counts_hands_the_head_camera_sees_and_marks_the_controllers(world):
    world.calibrate_headset()
    picture = synthetic.blank_frame()
    world.show(HEAD, picture)
    world.track(
        **{
            "controller_left.aim_position": seen_by_the_head_camera(-0.1, 0.0, 0.5),
            "controller_right.aim_position": seen_by_the_head_camera(0.1, 0.0, 0.5),
        }
    )
    status = await world.service.start_recording(GLOVE_TAKE)
    guide = status["guide"]
    assert (guide["available"], guide["head_tracked"], guide["ready"], guide["needed"]) == (True, True, False, 40)
    shown = image_of(status["preview"]["jpeg"])
    for side, channel in (("left", 0), ("right", 2)):
        hand = guide["hands"][side]
        assert hand == {
            **hand,
            "controller_tracked": True,
            "glove_present": True,
            "in_view": True,
            "observations": 1,
        }
        u, v = (round(n) for n in hand["pixel"])
        # A dot in the hand's colour where its controller appears; the picture under it was plain gray.
        assert shown[v, u, channel] > 200 and shown[v, u, 2 - channel] < 80
    json.dumps(status)

    # A hand out of view, a glove that sends no wrist and a lost headset are each said, and nothing is drawn.
    world.now += 1.0
    world.show(HEAD, picture)
    world.track(
        **{
            "controller_left.aim_position": seen_by_the_head_camera(5.0, 0.0, 0.5),
            "controller_right.aim_is_valid": 0,
            "hand_right.joint_valid": WRIST_LOST,
        }
    )
    guide = (await world.service.poll_recording())["guide"]
    assert guide["hands"]["left"]["in_view"] is False and guide["hands"]["left"]["observations"] == 1
    assert guide["hands"]["right"] == {
        "controller_tracked": False,
        "glove_present": False,
        "in_view": False,
        "pixel": None,
        "observations": 1,
    }
    world.now += 1.0
    world.show(HEAD, picture)
    world.track(**{"head.is_valid": 0})
    status = await world.service.poll_recording()
    assert status["guide"]["head_tracked"] is False and status["guide"]["hints"]
    assert np.abs(image_of(status["preview"]["jpeg"]).astype(int) - picture.astype(int)).max() < 20


IN_VIEW = {
    "controller_left.aim_position": seen_by_the_head_camera(-0.1, 0.0, 0.5),
    "controller_right.aim_position": seen_by_the_head_camera(0.1, 0.0, 0.5),
}


def hands_of(guide: dict, key: str) -> list:
    return [guide["hands"][side][key] for side in ("left", "right")]


async def test_the_glove_guide_marks_the_controllers_where_they_are_in_a_picture_sent_shrunk(world, monkeypatch):
    # The same station with its picture sent at half its size: each dot is drawn at half the pixel the guide
    # reports, which stays in the camera's own pixels.
    monkeypatch.setattr(calibration_common, "LIVE_PREVIEW_SIDE", 320)
    world.calibrate_headset()
    world.show(HEAD, synthetic.blank_frame())
    world.track(
        **{
            "controller_left.aim_position": seen_by_the_head_camera(-0.1, 0.0, 0.5),
            "controller_right.aim_position": seen_by_the_head_camera(0.1, 0.0, 0.5),
        }
    )
    status = await world.service.start_recording(GLOVE_TAKE)
    shown = image_of(status["preview"]["jpeg"])
    assert (
        (status["preview"]["width"], status["preview"]["height"]) == (320, 240) == (shown.shape[1], shown.shape[0])
    )
    for side, channel in (("left", 0), ("right", 2)):
        u, v = status["guide"]["hands"][side]["pixel"]
        assert (
            shown[round(v / 2), round(u / 2), channel] > 200
            and shown[round(v / 2), round(u / 2), 2 - channel] < 80
        )
    await world.service.cancel_recording()


async def test_the_glove_guide_counts_a_hand_only_in_moments_the_take_stores_tracking_and_both_gloves_for(world):
    world.calibrate_headset()
    picture = synthetic.blank_frame()
    left_glove_silent = HandViewGuide.GLOVE_HINT.format(side="left")

    # The right controller is asleep: the recorder writes no tracking row, so the hands in view are not counted.
    world.show(HEAD, picture)
    world.track(**IN_VIEW, **{"controller_right.aim_is_valid": 0})
    status = await world.service.start_recording(GLOVE_TAKE)
    guide = status["guide"]
    assert (guide["tracking_recorded"], guide["ready"]) == (False, False)
    assert hands_of(guide, "observations") == [0, 0]
    # Nothing else about the hands is changed for it: each glove is said to send, and the tracked hand is seen
    # and marked where it is.
    assert hands_of(guide, "glove_present") == [True, True] and hands_of(guide, "in_view") == [True, False]
    assert hands_of(guide, "controller_tracked") == [True, False]
    u, v = (round(n) for n in guide["hands"]["left"]["pixel"])
    assert image_of(status["preview"]["jpeg"])[v, u, 0] > 200
    assert guide["hints"] == [f"The right controller is not tracked: {ROWS_RULE}", HANDS_NOT_COUNTED]

    # The left glove sends no wrist: tracking is recorded, but the glove row holds both hands or is left out,
    # so the right hand is not counted either. Only the glove that is silent is blamed.
    world.now += 1.0
    world.show(HEAD, picture)
    world.track(**IN_VIEW, **{"hand_left.joint_valid": WRIST_LOST})
    guide = (await world.service.poll_recording())["guide"]
    assert guide["tracking_recorded"] is True and hands_of(guide, "observations") == [0, 0]
    assert hands_of(guide, "glove_present") == [False, True] and hands_of(guide, "in_view") == [True, True]
    assert guide["hints"] == [left_glove_silent, HANDS_NOT_COUNTED]

    # With the headset, both controllers and both gloves tracked, the same hands count.
    world.now += 1.0
    world.show(HEAD, picture)
    world.track(**IN_VIEW)
    guide = (await world.service.poll_recording())["guide"]
    assert hands_of(guide, "observations") == [1, 1] and guide["hints"] == [HandViewGuide.MOVE_HINT]


async def test_a_hand_guide_that_had_enough_still_says_so_while_nothing_is_counted(world, monkeypatch):
    class Quick(HandViewGuide):
        def __init__(self, intrinsics, headset_camera, frame_size_wh):
            super().__init__(intrinsics, headset_camera, frame_size_wh, needed=1)

    monkeypatch.setattr(calibration_service, "HandViewGuide", Quick)
    world.calibrate_headset()
    world.show(HEAD, synthetic.blank_frame())
    world.track(**IN_VIEW)
    guide = (await world.service.start_recording(GLOVE_TAKE))["guide"]
    assert (guide["ready"], guide["hints"]) == (True, [HandViewGuide.DONE_HINT])
    world.now += 1.0
    world.show(HEAD, synthetic.blank_frame())
    world.track(**IN_VIEW, **{"hand_left.joint_valid": WRIST_LOST})
    guide = (await world.service.poll_recording())["guide"]
    # What was collected stands; the glove is named, and "nothing is counted" is not said beside "enough".
    assert hands_of(guide, "observations") == [1, 1] and guide["ready"] is True
    assert guide["hints"] == [HandViewGuide.GLOVE_HINT.format(side="left"), HandViewGuide.DONE_HINT]


async def test_the_glove_guide_names_each_untracked_device_once(world):
    world.calibrate_headset()
    world.show(HEAD, synthetic.blank_frame())
    world.track(**{"head.is_valid": 0, "controller_left.aim_is_valid": 0, "hand_left.joint_valid": WRIST_LOST})
    guide = (await world.service.start_recording(GLOVE_TAKE))["guide"]
    # The service's hint names the headset and the controller; the library's own lines for them would repeat
    # it and push the glove's off the few hints the page shows.
    assert guide["hints"] == [
        f"The headset and the left controller are not tracked: {ROWS_RULE}",
        HandViewGuide.GLOVE_HINT.format(side="left"),
        HANDS_NOT_COUNTED,
    ]
    assert HandViewGuide.HEADSET_HINT not in guide["hints"]


async def test_between_two_pictures_the_glove_guide_says_what_the_newest_tracking_shows(world):
    world.calibrate_headset()
    left_untracked = f"The left controller is not tracked: {ROWS_RULE}"
    left_glove_silent = HandViewGuide.GLOVE_HINT.format(side="left")
    out_of_view = {**IN_VIEW, "controller_right.aim_position": seen_by_the_head_camera(5.0, 0.0, 0.5)}

    # The picture came with a sample in which the left controller was asleep.
    world.show(HEAD, synthetic.blank_frame())
    world.track(**IN_VIEW, **{"controller_left.aim_is_valid": 0})
    guide = (await world.service.start_recording(GLOVE_TAKE))["guide"]
    assert guide["hints"] == [left_untracked, HANDS_NOT_COUNTED]
    # It wakes before the next picture: neither its line nor "nothing is counted" is said of a tracked take.
    world.track(**IN_VIEW)
    guide = (await world.service.poll_recording())["guide"]
    assert (guide["tracking_recorded"], guide["controllers_tracked"]["left"], guide["hints"]) == (True, True, [])

    # A picture of a moment the take stores, with one hand out of view; then, with no new picture, a glove
    # falls silent, comes back, and a controller is lost. Each is said as it happens, before the picture's line.
    world.now += 1.0
    world.show(HEAD, synthetic.blank_frame())
    world.track(**out_of_view)
    guide = (await world.service.poll_recording())["guide"]
    assert guide["hints"] == [HandViewGuide.VIEW_HINT] and hands_of(guide, "observations") == [1, 0]
    world.track(**out_of_view, **{"hand_left.joint_valid": WRIST_LOST})
    guide = (await world.service.poll_recording())["guide"]
    assert guide["hints"] == [left_glove_silent, HANDS_NOT_COUNTED, HandViewGuide.VIEW_HINT]
    world.track(**out_of_view)
    assert (await world.service.poll_recording())["guide"]["hints"] == [HandViewGuide.VIEW_HINT]
    world.track(**out_of_view, **{"controller_left.aim_is_valid": 0})
    guide = (await world.service.poll_recording())["guide"]
    assert guide["hints"] == [left_untracked, HANDS_NOT_COUNTED, HandViewGuide.VIEW_HINT]
    # None of it was a picture, so nothing was counted or taken away meanwhile.
    assert hands_of(guide, "observations") == [1, 0] and guide["ready"] is False


async def test_a_take_without_live_guidance_is_told_of_its_tracking_and_of_nothing_it_does_not_count(world):
    world.calibrate_headset()
    # No picture yet, a glove silent and a controller asleep: what decides whether the take is kept is said.
    # With no guide nothing is counted at any time, so nothing is said of counting or of the glove.
    world.track(**{"controller_right.aim_is_valid": 0, "hand_left.joint_valid": WRIST_LOST})
    guide = (await world.service.start_recording(GLOVE_TAKE))["guide"]
    assert (guide["available"], guide["unavailable_reason"]) == (False, NO_LIVE_PICTURE)
    assert guide["hints"] == [f"The right controller is not tracked: {ROWS_RULE}"]


async def test_a_picture_the_hand_guide_cannot_work_from_is_said_in_the_librarys_words(world, monkeypatch, caplog):
    sentence = "The head camera's installed intrinsics are for a 640x480 image but its picture is 640x360."

    def refuses(self, intrinsics, headset_camera, frame_size_wh):
        raise HandViewError(sentence)

    monkeypatch.setattr(HandViewGuide, "__init__", refuses)
    world.calibrate_headset()
    world.show(HEAD, synthetic.blank_frame())
    world.track()
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.calibration_service"):
        status = await world.service.start_recording(GLOVE_TAKE)
    silent = {"available": False, "unavailable_reason": sentence, "ready": False, "hints": []}
    # The operator's to act on, and no fault of the guide's: it is said on the page and not logged per poll.
    assert status["guide"] == {**silent, **TRACKED} and status["preview"] is None
    assert status["phase"] == "recording" and caplog.text == ""


async def test_tracking_that_is_stale_or_malformed_counts_as_no_tracking(world):
    world.calibrate_headset()
    world.show(HEAD, synthetic.blank_frame())
    world.track(payload=b"short")
    status = await world.service.start_recording(GLOVE_TAKE)
    assert status["guide"]["head_tracked"] is False
    world.track()
    world.now += 1.9
    world.show(HEAD, synthetic.blank_frame())
    assert (await world.service.poll_recording())["guide"]["head_tracked"] is True
    # The picture is new but the last tracking sample is older than a live one may be.
    world.now += 1.9
    world.show(HEAD, synthetic.blank_frame())
    assert (await world.service.poll_recording())["guide"]["head_tracked"] is False


def test_live_tracking_reads_a_payload_as_the_recorder_does():
    nothing = live_tracking(None)
    assert nothing.head is None and nothing.controllers == {"left": None, "right": None}
    assert nothing.gloves == {"left": False, "right": False}
    assert (nothing.recorded, nothing.glove_row) == (False, False)
    one_wrist_lost = tracking_payload(**{"head.position": (1.0, 2.0, 3.0), "hand_left.joint_valid": WRIST_LOST})
    tracked = live_tracking(one_wrist_lost)
    assert np.allclose(tracked.head[:3, 3], [1.0, 2.0, 3.0]) and tracked.controllers["left"].shape == (4, 4)
    # Each glove's own wrist joint is kept, for the hint that names a glove. The recorder writes one glove row
    # holding both hands or none at all, so one lost wrist leaves the take without a glove row.
    assert tracked.gloves == {"left": False, "right": True}
    assert (tracked.recorded, tracked.glove_row) == (True, False)
    # The recorder never looks at a hand's presence flag, so neither does this.
    flagged_absent = tracking_payload(**{"hand_left.present": 0})
    for payload, row in ((tracking_payload(), True), (flagged_absent, True), (one_wrist_lost, False)):
        values = calibration_service.capture_protocol.decode_tracking_frame(payload)
        assert (build_manus_glove_fields(values) is not None) is row
        assert live_tracking(payload).glove_row is row
    assert live_tracking(flagged_absent).gloves == {"left": True, "right": True}


async def test_polls_never_pile_up_behind_a_picture_that_is_still_being_looked_at(world):
    world.show(HEAD, board_picture())
    world.track()
    await world.service.start_recording(CAMERA_TAKE)
    entered, release, looks = threading.Event(), threading.Event(), []
    observe = world.service._observe

    def slow(recording, jpeg, payload, now, arrived=()):
        looks.append(now)
        entered.set()
        assert release.wait(10)
        return observe(recording, jpeg, payload, now, arrived)

    world.service._observe = slow
    world.now += 1.5
    world.show(HEAD, board_picture(0.3))
    first = asyncio.ensure_future(world.service.poll_recording())
    await until(entered.is_set)
    # A newer picture arrives while the first is still in the detector: the poll answers with what is known.
    world.show(HEAD, board_picture(0.5))
    waiting = await asyncio.wait_for(world.service.poll_recording(), 1)
    assert waiting["guide"]["views"] == 1 and len(looks) == 1
    release.set()
    assert (await first)["guide"]["views"] == 2
    assert len(looks) == 1


async def test_a_poll_that_goes_away_does_not_let_a_second_look_into_the_guide_beside_the_first(world):
    world.show(HEAD, board_picture())
    world.track()
    await world.service.start_recording(CAMERA_TAKE)
    entered, release, inside, most = threading.Event(), threading.Event(), [], []
    observe = world.service._observe

    def slow(recording, jpeg, payload, now, arrived=()):
        inside.append(now)
        most.append(len(inside))
        entered.set()
        assert release.wait(10)
        inside.pop()
        return observe(recording, jpeg, payload, now, arrived)

    world.service._observe = slow
    world.now += 1.5
    world.show(HEAD, board_picture(0.3))
    first = asyncio.ensure_future(world.service.poll_recording())
    await until(entered.is_set)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    # The worker thread is still in the guide, which is not safe for two: a later poll must not join it.
    world.show(HEAD, board_picture(0.5))
    waiting = await asyncio.wait_for(world.service.poll_recording(), 1)
    assert waiting["guide"]["views"] == 1 and most == [1]
    release.set()
    await until(lambda: not world.service._recording.looking)
    assert most == [1] and (await world.service.poll_recording())["guide"]["views"] == 2


async def test_a_take_that_ends_while_a_picture_is_being_looked_at_keeps_the_status_it_ended_with(world):
    world.show(HEAD, board_picture())
    world.track()
    await world.service.start_recording(CAMERA_TAKE)
    entered, release = threading.Event(), threading.Event()
    observe = world.service._observe

    def slow(recording, jpeg, payload, now, arrived=()):
        entered.set()
        assert release.wait(10)
        return observe(recording, jpeg, payload, now, arrived)

    world.service._observe = slow
    world.now += 1.5
    world.show(HEAD, board_picture(0.3))
    looking = asyncio.ensure_future(world.service.poll_recording())
    await until(entered.is_set)
    cancelled = await world.service.cancel_recording()
    release.set()
    await looking
    # The look that finished after the take was discarded changes nothing, and brings no picture back.
    after = await world.service.poll_recording()
    assert after == cancelled and after["guide"]["views"] == 1 and after["preview"] is None


async def test_the_board_of_a_camera_take_is_remembered_for_the_station(world):
    assert (await world.service.overview(None))["board"] == BoardSpec().to_record()
    await world.service.start_recording(CAMERA_TAKE)
    assert (await world.service.overview(None))["board"] == BOARD
    assert json.loads((world.calibration / BOARD_FILE).read_text()) == BOARD
    # A note that cannot be read is the default again, never an error.
    (world.calibration / BOARD_FILE).write_text("{not json")
    assert (await world.service.overview(None))["board"] == BoardSpec().to_record()
    for length in (-1, 10**400):
        (world.calibration / BOARD_FILE).write_text(json.dumps({**BOARD, "square_length_m": length}))
        assert (await world.service.overview(None))["board"] == BoardSpec().to_record()


async def test_a_board_that_cannot_be_remembered_does_not_stop_the_take(world, caplog):
    # The calibration directory's place is taken by a file, so nothing can be written under it.
    world.calibration.write_text("in the way")
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.calibration_service"):
        status = await world.service.start_recording({**CAMERA_TAKE, "mode": "intrinsic"})
    assert status["phase"] == "recording" and "could not be remembered" in caplog.text


# --- which take a tool means ----------------------------------------------------------------------------------


def refusal_of(service: CalibrationService, take, tool: str = "camera") -> tuple[int, str]:
    with pytest.raises(CalibrationRefusal) as caught:
        service.resolve_take(take, tool)
    return caught.value.status, caught.value.detail


async def test_a_take_is_named_relative_to_the_recording_output_and_must_be_a_finalized_episode(world, tmp_path):
    episode = world.episode(f"{SESSION}/episode_3")
    assert world.service.resolve_take(f"{SESSION}/episode_3", "camera") == episode.resolve()
    assert world.service.take_name(episode.resolve()) == f"{SESSION}/episode_3"
    assert world.service.take_name(episode) == f"{SESSION}/episode_3"
    # A directory outside the output is named by its last part only, never by its path.
    assert world.service.take_name(tmp_path / "elsewhere" / "episode_1") == "episode_1"

    assert refusal_of(world.service, None) == (404, "record a calibration take first")
    malformed = (400, "take must be a path under the recording output")
    for raw in (7, "", "   ", f"{SESSION}/episode_3\x00", "a" * 513):
        assert refusal_of(world.service, raw) == malformed
    outside = (400, "the take is outside the recording output")
    assert refusal_of(world.service, f"../recordings/../{SESSION}/episode_3") == outside
    assert refusal_of(world.service, str(tmp_path)) == outside
    assert refusal_of(world.service, ".") == outside
    not_a_take = (404, "that is not a recorded take")
    assert refusal_of(world.service, SESSION) == not_a_take
    assert refusal_of(world.service, f"{SESSION}/episode_4") == not_a_take
    (world.root / SESSION / "episode_5").mkdir()
    assert refusal_of(world.service, f"{SESSION}/episode_5") == not_a_take
    world.episode(".hidden/episode_1")
    assert refusal_of(world.service, ".hidden/episode_1") == not_a_take
    # A name too long for the filesystem to look up is no take either, nor is half of a surrogate pair, which
    # JSON can carry and no path can be encoded with.
    assert refusal_of(world.service, f"{'b' * 300}/episode_1") == not_a_take
    for half in ("\ud800", "\udc80"):
        assert refusal_of(world.service, f"{half}/episode_3") == not_a_take
        assert refusal_of(world.service, f"{SESSION}/episode_3/{half}") == not_a_take


async def test_a_link_out_of_the_output_a_derived_copy_and_a_pending_take_are_refused(world, tmp_path):
    (tmp_path / "elsewhere").mkdir()
    elsewhere = synthetic.write_bare_episode(tmp_path / "elsewhere" / "episode_1", camera=HEAD)
    (world.root / "linked").symlink_to(elsewhere.parent, target_is_directory=True)
    assert refusal_of(world.service, "linked/episode_1") == (400, "the take is outside the recording output")
    # A link that stays inside the output is only another name for a take.
    world.episode(f"{SESSION}/episode_1")
    (world.root / "alias").symlink_to(world.root / SESSION, target_is_directory=True)
    assert (
        world.service.resolve_take("alias/episode_1", "camera") == (world.root / SESSION / "episode_1").resolve()
    )

    # A link that leads back to itself cannot be resolved at all, which is no take and no server error.
    (world.root / SESSION / "loop").symlink_to("loop")
    (world.root / "there").symlink_to("back")
    (world.root / "back").symlink_to("there")
    for looping in (f"{SESSION}/loop", f"{SESSION}/loop/episode_1", "there/episode_1"):
        assert refusal_of(world.service, looping) == (404, "that is not a recorded take")

    derived = (400, "choose the take as recorded, not an aligned or rectified copy of it")
    for copy in (f"{SESSION}_aligned/episode_1", f"{SESSION}_rectified/episode_1"):
        world.episode(copy)
        assert refusal_of(world.service, copy) == derived
    # However the folder's name is cased: on a disk that ignores case, another spelling names the same folder.
    for copy in ("OTHER_ALIGNED/episode_1", "Other_Rectified/episode_1"):
        world.episode(copy)
        assert refusal_of(world.service, copy) == derived
    world.episode(f"{SESSION}/episode_2.pending")
    assert refusal_of(world.service, f"{SESSION}/episode_2.pending") == (
        409,
        "that take was never finished; choose a take that was kept",
    )


async def test_each_tool_means_the_take_its_own_last_recording_saved(world):
    world.calibrate_headset()
    await world.service.start_recording(GLOVE_TAKE)
    kept = world.episode(f"{SESSION}/episode_1")
    assert (await world.service.stop_recording())["take"] == f"{SESSION}/episode_1"
    assert world.service.resolve_take(None, "glove") == kept.resolve()
    # A take the glove tool saved is not one the camera tool would solve.
    assert refusal_of(world.service, None, "camera") == (404, "record a calibration take first")
    await world.service.start_recording(CAMERA_TAKE)
    solved_from = world.episode(f"{SESSION}/episode_2")
    await world.service.stop_recording()
    assert world.service.resolve_take(None, "camera") == solved_from.resolve()
    assert world.service.resolve_take(None, "glove") == kept.resolve()


def test_the_recorder_is_writing_a_take_unless_it_is_idle_or_holds_an_interrupted_one(tmp_path):
    world = World(tmp_path)
    assert world.service.take_in_progress() is None
    world.recorder.operation = "starting"
    assert world.service.take_in_progress() == "finish the take being recorded first"
    world.recorder.operation = None
    world.recorder.episode = EpisodeInfo(SESSION, "x", 1, world.root / "x.pending")
    world.recorder.phase = RecordingPhase.RECORDING
    assert world.service.take_in_progress() == "finish the take being recorded first"
    world.recorder.phase = RecordingPhase.RECOVERY_REQUIRED
    assert world.service.take_in_progress() is None
    world.recorder.open = False
    assert world.service.take_in_progress() is None


# --- the camera solve -----------------------------------------------------------------------------------------


def solved(
    work_dir: Path,
    *,
    rms: float = 0.21,
    spread_m: float = 0.003,
    extrinsics: bool = True,
    problem: str | None = None,
    lag_s: float = 0.0,
    search: dict | None = None,
) -> CameraCalibrationResult:
    """A solve's result as the library returns it, with two picked frames written to the work directory."""
    intrinsics = {
        **good_record(rms_calibrate_camera=rms),
        "num_views_used": 28,
        "num_views_outlier_removed": 2,
        "max_field_angle_deg": 37.5,
        "picture_corner_angle_deg": 38.7,
        "camera": HEAD,
    }
    position = None
    if extrinsics:
        position = {
            "best_method": "PARK",
            "methods": {
                "PARK": {"board_position_std_norm_m": spread_m},
                "TSAI": {"board_position_std_norm_m": 0.5},
            },
            "mean_pnp_reproj_rms_px": 0.4,
            "n_views": 26,
            # As the library's solve writes it: the head poses solved against are the OpenXR ones.
            "pose_source": "openxr",
            "T_headset_camera": synthetic.T_HEADSET_CAMERA.tolist(),
            "headset_inter_frame_rotation_deg": {"mean": 14.0, "min": 2.1, "max": 41.0},
            "camera_latency_s": lag_s,
            "camera_latency_search": search,
        }
    work_dir.mkdir(parents=True, exist_ok=True)
    for name in ("pick_00003.jpg", "pick_00011.jpg"):
        (work_dir / name).write_bytes(jpeg_of(board_picture()))
    # Files that are there and are not this solve's picked frames: its summary, and a picture one folder up.
    (work_dir / "summary.json").write_text("{}")
    (work_dir.parent / "pick_00099.jpg").write_bytes(jpeg_of(board_picture()))
    picks = {
        "targets": 30,
        "found": 28,
        "picks": [
            {"frame": 3, "image": "pick_00003.jpg"},
            {"frame": None, "image": None},
            # A picked frame that was never written, and two files that exist under names no picked frame of
            # this solve has: none of them is offered.
            {"frame": 7, "image": "pick_00007.jpg"},
            {"frame": 9, "image": "summary.json"},
            {"frame": 10, "image": "../pick_00099.jpg"},
            {"frame": 11, "image": "pick_00011.jpg"},
        ],
    }
    log = ["head_camera: 60 frames of 640x480.", "Overall: excellent."]
    return CameraCalibrationResult(
        HEAD, "both", intrinsics, position, grade_calibration(intrinsics, position), picks, log, problem
    )


class Pipeline:
    """Stands in for the library's solve: reports progress, waits to be released, then answers as told."""

    def __init__(self, monkeypatch):
        self.calls: list[dict] = []
        self.release = threading.Event()
        self.release.set()
        self.outcome = solved
        self.left = threading.Event()
        monkeypatch.setattr(calibration_service, "run_camera_calibration", self)

    def __call__(self, episode_dir, camera, **options):
        self.calls.append({"episode": episode_dir, "camera": camera, **options})
        try:
            options["progress"](0.4, "Looking for the board: frame 4 of 10")
            # A real solve reports as it goes, which is where it hears that it should stop.
            while not self.release.wait(0.005):
                options["progress"](0.4, "Looking for the board: frame 4 of 10")
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome(options["work_dir"])
        finally:
            self.left.set()


async def finished(world: World) -> dict:
    await until(lambda: world.service.job_status()["state"] != "running")
    return world.service.job_status()


async def test_a_solve_runs_in_the_background_reports_progress_and_ends_with_a_graded_result(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    pipeline.release.clear()
    world.episode(f"{SESSION}/episode_1")
    assert world.service.job_status() == {"state": "idle"}
    started = await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1", "camera_latency_ms": 40})
    assert started["state"] == "running" and started["take"] == f"{SESSION}/episode_1"
    await until(lambda: world.service.job_status()["progress"] == 0.4)
    running = world.service.job_status()
    assert running == {
        "state": "running",
        "progress": 0.4,
        "message": "Looking for the board: frame 4 of 10",
        "role": "ego",
        "mode": "both",
        # No model was named and the station names no camera type: the radial-tangential one is solved.
        "model": "pinhole",
        "take": f"{SESSION}/episode_1",
        "id": started["id"],
    }
    # One solve at a time, and no picked frame or install before it is done.
    await refused(world.service.start_solve(SOLVE), 409, "a solve is already running")
    await refused(world.service.pick_image("0"), 404, "no such picked frame")
    await refused(world.service.install({"operator": "alex", "what": ["intrinsics"]}), 409)
    pipeline.release.set()
    done = await finished(world)

    call = pipeline.calls[0]
    assert call["episode"] == (world.root / SESSION / "episode_1").resolve() and call["camera"] == HEAD
    assert (call["mode"], call["spec"], call["camera_latency_s"]) == ("both", synthetic.SPEC, 0.04)
    # A lag that was given is the lag solved at; none is looked for.
    assert call["latency_search_s"] is None
    assert call["installed_intrinsics"] is None and call["model"] == "pinhole"
    # A take this short is searched frame by frame.
    assert call["scan_step"] == 1
    # Work files go under the calibration directory, never into the recording.
    # Named for the camera solve as the command line's run folders are, so the two sort as one series.
    run = f"20260304-102030_{station_store.CAMERA_RUN_TOOL}_ego"
    assert call["work_dir"] == world.calibration / station_store.RUNS_DIR / run
    assert (done["state"], done["progress"], done["message"], done["installed"]) == ("done", 1.0, "Solved", [])
    result = done["result"]
    assert result["intrinsics"] == {
        "rms_px": 0.21,
        "fx": 500.0,
        "fy": 500.0,
        "cx": 320.0,
        "cy": 240.0,
        "model": "pinhole",
        "dist_coeffs": [-0.3, 0.1, 0.0, 0.0, -0.02],
        "views_used": 28,
        "views_removed": 2,
        "image_size_wh": [640, 480],
        "field_angle_deg": {"seen": 37.5, "picture_corner": 38.7},
    }
    position = result["extrinsics"]
    assert position["best_method"] == "PARK" and position["views"] == 26 and position["pnp_rms_px"] == 0.4
    assert position["position_spread_mm"] == pytest.approx(3.0)
    # The headset frame is forward, left, up; the page shows the camera's place in those words, in millimetres.
    assert position["camera_position_mm"] == pytest.approx({"forward": 80.0, "left": 20.0, "up": -30.0})
    assert position["head_rotation_deg"] == {"mean": 14.0, "min": 2.1, "max": 41.0}
    assert (position["camera_lag_ms"], position["camera_lag_found"]) == (0.0, False)
    assert result["grade"] == {
        "overall": "excellent",
        "intrinsics": "excellent",
        "extrinsics": "excellent",
        # The library's own line of how far out the lens was seen.
        "field_of_view": field_of_view_line(37.5, 38.7),
        "feedback": [],
    }
    assert result["grade"]["field_of_view"].startswith("Corners seen out to 38 degrees from the axis")
    allowed = {"allowed": True, "reason": None}
    assert result["install"] == {"intrinsics": allowed, "extrinsics": {**allowed, "with_intrinsics": True}}
    assert result["picks"] == {"wanted": 30, "found": 28, "images": 2}
    assert result["log"] == ["head_camera: 60 frames of 640x480.", "Overall: excellent."]
    assert result["extrinsics_problem"] is None
    json.dumps(done)


@pytest.mark.parametrize(
    "request_body",
    [{**SOLVE, "camera_latency_ms": None}, {k: v for k, v in SOLVE.items() if k != "camera_latency_ms"}],
)
@pytest.mark.parametrize("adopted", [True, False])
async def test_a_solve_given_no_lag_looks_for_it_and_says_whether_it_found_one(
    world, monkeypatch, request_body, adopted
):
    pipeline = Pipeline(monkeypatch)
    search = {
        "half_range_s": 0.2,
        "step_s": 0.01,
        "given_s": 0.0,
        "best_s": 0.05,
        "spread_at_given_m": 0.004,
        "spread_at_best_m": 0.0038 if not adopted else 0.0003,
        "adopted": adopted,
    }
    pipeline.outcome = lambda work_dir: solved(work_dir, lag_s=0.05 if adopted else 0.0, search=search)
    world.episode(f"{SESSION}/episode_1")
    await world.service.start_solve({**request_body, "take": f"{SESSION}/episode_1"})
    position = (await finished(world))["result"]["extrinsics"]
    # Around no lag, a fifth of a second either way; a lag is "found" only when the search adopted one.
    assert (pipeline.calls[0]["camera_latency_s"], pipeline.calls[0]["latency_search_s"]) == (0.0, 0.2)
    assert position["camera_lag_ms"] == pytest.approx(50.0 if adopted else 0.0)
    assert position["camera_lag_found"] is adopted


async def test_the_picked_frames_are_served_in_the_order_the_search_lists_them(world, monkeypatch):
    Pipeline(monkeypatch)
    world.episode(f"{SESSION}/episode_1")
    await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"})
    work = world.calibration / "runs" / "20260304-102030_camera_ego"
    await finished(world)
    assert await world.service.pick_image("0") == (work / "pick_00003.jpg").read_bytes()
    assert await world.service.pick_image("1") == (work / "pick_00011.jpg").read_bytes()
    for index in ("2", "-1", "1.0", "one", "", "0000001", "١"):
        await refused(world.service.pick_image(index), 404, "no such picked frame")
    # The work directory is the operator's to tidy; a frame that is gone is a 404, not an error.
    (work / "pick_00003.jpg").unlink()
    await refused(world.service.pick_image("0"), 404, "no such picked frame")


async def test_a_finished_solve_is_replaced_by_the_next_one(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    world.episode(f"{SESSION}/episode_1")
    await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"})
    await finished(world)
    await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    wrist = {**SOLVE, "role": "wrist_left", "mode": "intrinsic", "take": f"{SESSION}/episode_1"}
    world.roles["wrist_left"] = HEAD
    again = await world.service.start_solve(wrist)
    assert (again["state"], again["role"], again["mode"]) == ("running", "wrist_left", "intrinsic")
    done = await finished(world)
    assert done["installed"] == [] and done["role"] == "wrist_left"
    # Two solves of one role within a second still get a work directory each.
    await world.service.start_solve(wrist)
    await finished(world)
    names = [call["work_dir"].name for call in pipeline.calls]
    assert names == [
        "20260304-102030_camera_ego",
        "20260304-102030_camera_wrist_left",
        "20260304-102030_camera_wrist_left_2",
    ]


async def test_a_result_the_service_cannot_read_fails_the_job_instead_of_leaving_it_running(
    world, monkeypatch, caplog
):
    pipeline = Pipeline(monkeypatch)

    def without_a_grade(work_dir):
        whole = solved(work_dir)
        return CameraCalibrationResult(
            HEAD, "both", whole.intrinsics, whole.extrinsics, {}, whole.picks, whole.log
        )

    pipeline.outcome = without_a_grade
    world.episode(f"{SESSION}/episode_1")
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.calibration_service"):
        await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"})
        failed = await finished(world)
    assert (failed["state"], failed["error"]) == ("failed", SOLVE_FAILED) and "KeyError" in caplog.text


@pytest.mark.parametrize(
    ("outcome", "error", "logged"),
    [
        (CalibrationError("The board was not found in any frame of head_camera."), None, False),
        (RuntimeError("zarr store vanished at /data/session"), SOLVE_FAILED, True),
    ],
)
async def test_a_solve_that_fails_says_why_in_words_for_the_operator(
    world, monkeypatch, caplog, outcome, error, logged
):
    pipeline = Pipeline(monkeypatch)
    pipeline.outcome = outcome
    world.episode(f"{SESSION}/episode_1")
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.calibration_service"):
        await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"})
        failed = await finished(world)
    # The library's own refusals are passed through; anything else is a fixed sentence and a traceback in the log.
    assert failed["state"] == "failed" and failed["error"] == (error or str(outcome))
    assert "result" not in failed and ("zarr store vanished" in caplog.text) is logged
    await refused(world.service.install({"operator": "alex", "what": ["intrinsics"]}), 409)
    # A failed solve is finished too: the next one replaces it.
    pipeline.outcome = solved
    await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"})
    assert (await finished(world))["state"] == "done"


async def test_shutdown_stops_a_running_solve_promptly_and_reports_nothing_for_it(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    pipeline.release.clear()
    world.episode(f"{SESSION}/episode_1")
    await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"})
    await until(lambda: world.service.job_status()["progress"] == 0.4)
    await asyncio.wait_for(world.service.aclose(), 2)
    # Told to stop through its own progress report: the worker thread has left the solve, not been abandoned in it.
    assert pipeline.left.is_set() and world.service.job_status() == {"state": "idle"}


async def test_a_solve_uses_the_last_camera_take_and_is_refused_without_one_or_while_a_take_is_written(
    world, monkeypatch
):
    pipeline = Pipeline(monkeypatch)
    await refused(world.service.start_solve(SOLVE), 404, "record a calibration take first")
    await world.service.start_recording(CAMERA_TAKE)
    await refused(world.service.start_solve(SOLVE), 409, "finish the take being recorded first")
    world.episode(f"{SESSION}/episode_1")
    await world.service.stop_recording()
    started = await world.service.start_solve(SOLVE)
    assert started["take"] == f"{SESSION}/episode_1"
    assert (await finished(world))["state"] == "done" and len(pipeline.calls) == 1
    # A take saved by the glove tool is not the camera tool's last take.
    assert refusal_of(world.service, None, "glove") == (404, "record a calibration take first")


async def test_a_solve_is_refused_for_a_camera_the_station_lacks_or_the_take_does_not_hold(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    world.episode(f"{SESSION}/episode_1")
    take = {**SOLVE, "take": f"{SESSION}/episode_1"}
    wrist = {**take, "role": "wrist_right", "mode": "intrinsic"}
    await refused(world.service.start_solve(wrist), 409, "no camera is assigned to the right wrist camera role")
    await refused(
        world.service.start_solve({**wrist, "role": "wrist_left"}), 409, f"camera '{LEFT}' is not in this take"
    )
    await refused(world.service.start_solve({**take, "take": SESSION}), 404, "that is not a recorded take")
    # A directory named like an episode that holds no recording is refused in the library's own words.
    (world.root / SESSION / "episode_2").mkdir()
    (world.root / SESSION / "episode_2" / "zarr.json").write_text("not a zarr group")
    said = await refused(world.service.start_solve({**take, "take": f"{SESSION}/episode_2"}), 409)
    assert said == "the take could not be opened: it is not a recorded episode"
    said = await refused(world.service.start_solve({**take, "mode": "extrinsic"}), 409)
    assert said.startswith("the head camera's intrinsics must be installed before its position is solved alone")
    assert pipeline.calls == [] and world.service.job_status() == {"state": "idle"}
    # With them installed, a position-only solve is made against them.
    world.install("head_camera_intrinsics.json", good_record())
    await world.service.start_solve({**take, "mode": "extrinsic"})
    await finished(world)
    assert pipeline.calls[0]["installed_intrinsics"].image_size_wh == (640, 480)


@pytest.mark.parametrize(
    ("damaged", "content"),
    [("zarr.json", "[]"), ("zarr.json", "null"), (f"{HEAD}/zarr.json", "{"), (f"{HEAD}/zarr.json", "[]")],
)
async def test_a_take_with_damaged_metadata_is_refused_in_words_and_never_fails_the_request(
    world, monkeypatch, damaged, content
):
    pipeline = Pipeline(monkeypatch)
    episode = world.episode(f"{SESSION}/episode_1")
    (episode / damaged).write_text(content)
    said = await refused(world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"}), 409)
    assert said.startswith("the take could not be opened: ") and str(world.root) not in said
    assert pipeline.calls == [] and world.service.job_status() == {"state": "idle"}
    # Nothing is left claimed: the next solve is prepared.
    world.episode(f"{SESSION}/episode_2")
    assert (await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_2"}))["state"] == "running"


async def test_whatever_reading_a_take_raises_is_logged_and_answered_with_a_sentence(world, monkeypatch, caplog):
    pipeline = Pipeline(monkeypatch)
    world.episode(f"{SESSION}/episode_1")

    def broken(episode_dir):
        raise TypeError(f"'list' object is not a mapping, in {episode_dir}")

    monkeypatch.setattr(calibration_service, "CalibrationTake", broken)
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.calibration_service"):
        await refused(world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"}), 409, TAKE_DAMAGED)
    assert "not a mapping" in caplog.text and pipeline.calls == []


async def test_a_long_take_is_searched_at_a_bounded_number_of_its_usable_frames(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    monkeypatch.setattr(calibration_service, "_MAX_SCANNED_FRAMES", 2)
    # Twelve frames, of which the tracking covers the first six.
    times = synthetic.START_TIME + np.arange(6) / synthetic.FPS
    tracking = {"pico_controller": {"capture_time": times, "head_pose": np.tile(np.eye(4), (6, 1, 1))}}
    (world.root / SESSION).mkdir()
    synthetic.write_bare_episode(
        world.root / SESSION / "episode_1", camera=HEAD, video_frames=12, sources=tracking
    )
    world.episode(f"{SESSION}/episode_2")

    async def step(take: str, mode: str) -> int:
        await world.service.start_solve({**SOLVE, "take": f"{SESSION}/{take}", "mode": mode})
        assert (await finished(world))["state"] == "done"
        return pipeline.calls[-1]["scan_step"]

    def searched(frames: int, step: int) -> int:
        # The solve looks at every step-th of the frames it may pick from, starting with the first.
        return len(range(0, frames, step))

    # The intrinsics are picked from every frame, alone or in a run of both parts; a position-only solve
    # picks from the frames that have a head pose, so its bound is on those.
    world.install("head_camera_intrinsics.json", good_record())
    assert await step("episode_1", "intrinsic") == 6
    assert await step("episode_1", "both") == 6
    assert await step("episode_1", "extrinsic") == 3
    # A take with no tracking at all is bounded over every frame. Its five frames are not a multiple of the
    # bound, and the bound holds all the same: every third is searched, since every second would be three.
    assert await step("episode_2", "extrinsic") == 3 and searched(5, 3) == 2
    # Nor is the bound passed by a take just short of twice its length, the longest that a step rounded
    # down would have left searched frame by frame.
    for bound in (5, 7, 11):
        monkeypatch.setattr(calibration_service, "_MAX_SCANNED_FRAMES", bound)
        assert searched(12, await step("episode_1", "both")) <= bound
        assert searched(6, await step("episode_1", "extrinsic")) <= bound
    # A take no longer than the bound is searched frame by frame, tracked or not.
    monkeypatch.setattr(calibration_service, "_MAX_SCANNED_FRAMES", 5)
    assert await step("episode_2", "both") == 1
    monkeypatch.setattr(calibration_service, "_MAX_SCANNED_FRAMES", 12)
    assert await step("episode_1", "intrinsic") == 1


async def test_a_running_solve_can_be_cancelled_and_leaves_no_job_behind(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    pipeline.release.clear()
    world.episode(f"{SESSION}/episode_1")

    def nothing_to_cancel() -> tuple[int, str]:
        with pytest.raises(CalibrationRefusal) as caught:
            world.service.cancel_solve()
        return caught.value.status, caught.value.detail

    assert nothing_to_cancel() == (409, "no solve is running")
    await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"})
    await until(lambda: world.service.job_status()["progress"] == 0.4)
    told = world.service.cancel_solve()
    assert (told["state"], told["progress"], told["message"]) == ("running", 0.4, "Stopping")
    # The solve hears it at its next progress report; its worker thread has then left, and nothing is kept.
    await until(lambda: world.service.job_status() == {"state": "idle"})
    assert pipeline.left.is_set() and nothing_to_cancel() == (409, "no solve is running")
    # Another solve starts at once, and one that has finished is not there to cancel.
    pipeline.release.set()
    await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"})
    assert (await finished(world))["state"] == "done"
    assert nothing_to_cancel() == (409, "no solve is running") and world.service.job_status()["state"] == "done"


async def test_a_take_that_starts_while_the_solve_is_prepared_refuses_it(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    world.episode(f"{SESSION}/episode_1")
    prepare = world.service._prepare_solve

    def take_starts_meanwhile(*arguments):
        world.recorder.operation = "starting"
        return prepare(*arguments)

    world.service._prepare_solve = take_starts_meanwhile
    await refused(
        world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"}),
        409,
        "finish the take being recorded first",
    )
    assert pipeline.calls == []


def solved_for(camera: str, name: str = "head_camera_intrinsics.json") -> str:
    """The sentence for a calibration file stamped with another camera than the head role's."""
    return (
        f"{name} was solved for camera {camera!r}, and {HEAD!r} fills the role now; calibrate this camera to "
        "replace it"
    )


def test_a_calibration_is_for_another_camera_only_when_its_stamp_names_one():
    name = "head_camera_intrinsics.json"
    assert other_camera_problem({"camera": "cam_a"}, HEAD, name) == solved_for("cam_a")
    # The same camera, a file placed by hand without a stamp, a stamp that is not a name, and a role no
    # camera fills are all nothing to refuse.
    for record, camera in (({"camera": HEAD}, HEAD), ({}, HEAD), ({"camera": 7}, HEAD), ({"camera": "x"}, None)):
        assert other_camera_problem(record, camera, name) is None
    assert other_camera_problem({"camera": "\ud800"}, HEAD, name) is None


async def test_a_calibration_solved_for_another_camera_is_not_built_on(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    world.episode(f"{SESSION}/episode_1")
    position = dict(POSITION)
    # The head role changed hands since the headset was calibrated: the files are another camera's.
    world.install("head_camera_intrinsics.json", {**good_record(), "camera": "cam_a"})
    world.install("head_camera_extrinsics.json", {**position, "camera": "cam_a"})
    alone = "the head camera's intrinsics must be installed before its position is solved alone"
    position_only = {**SOLVE, "take": f"{SESSION}/episode_1", "mode": "extrinsic"}
    await refused(world.service.start_solve(position_only), 409, f"{alone}: {solved_for('cam_a')}")
    start = world.service.start_recording
    await refused(start({**CAMERA_TAKE, "mode": "extrinsic"}), 409, f"{alone}: {solved_for('cam_a')}")
    await refused(start(GLOVE_TAKE), 409, f"calibrate the headset first: {solved_for('cam_a')}")
    # The glove tool looks through both files, so either one being another camera's holds it.
    world.install("head_camera_intrinsics.json", {**good_record(), "camera": HEAD})
    position_file = "head_camera_extrinsics.json"
    await refused(start(GLOVE_TAKE), 409, f"calibrate the headset first: {solved_for('cam_a', position_file)}")
    assert pipeline.calls == [] and world.recorder.calls == []
    # Files stamped for the camera now in the role are built on, as files without a stamp are.
    world.install("head_camera_extrinsics.json", {**position, "camera": HEAD})
    assert (await world.service.start_solve(position_only))["state"] == "running"
    await finished(world)
    assert (await start(GLOVE_TAKE))["phase"] == "recording"


async def test_the_overview_says_of_each_file_of_a_newer_layout_that_this_software_cannot_read_it(world):
    def said(name: str) -> str:
        return (
            f"{name} is written in layout 2, and this software reads up to layout 1: update the software, or "
            "calibrate again with this one"
        )

    # Every installed file states a newer layout, as on a station rolled back to this build.
    world.install("head_camera_intrinsics.json", {"schema_version": 2, "K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})
    world.install("head_camera_extrinsics.json", {**POSITION, "schema_version": "2"})
    world.install(
        "wrist_calibration_offsets.json", {"n_samples": 40, "pose_source": "openxr", "schema_version": 2.0}
    )
    files = {row["name"]: row for row in (await world.service.overview(None))["files"]}
    for name in ("head_camera_intrinsics.json", "head_camera_extrinsics.json", "wrist_calibration_offsets.json"):
        assert files[name]["problem"] == said(name)
    # The layout this build writes is listed without a problem.
    world.install("head_camera_extrinsics.json", {**POSITION, "schema_version": 1})
    files = {row["name"]: row for row in (await world.service.overview(None))["files"]}
    assert "problem" not in files["head_camera_extrinsics.json"]


async def test_a_layout_number_of_any_length_is_a_sentence_in_the_overview_and_at_the_start_of_the_day(
    world, tmp_path
):
    def said(name: str) -> str:
        return (
            f"{name} is written in a layout far newer than any this software knows, and this software reads up "
            "to layout 1: update the software, or calibrate again with this one"
        )

    endless = "9" * 5000
    lens = {"schema_version": endless, "K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    world.install("head_camera_intrinsics.json", lens)
    world.install("head_camera_extrinsics.json", {**POSITION, "schema_version": endless})
    world.install(
        "wrist_calibration_offsets.json", {"n_samples": 40, "pose_source": "openxr", "schema_version": "2.0"}
    )
    files = {row["name"]: row for row in (await world.service.overview(None))["files"]}
    assert files["head_camera_intrinsics.json"]["problem"] == said("head_camera_intrinsics.json")
    assert files["head_camera_extrinsics.json"]["problem"] == said("head_camera_extrinsics.json")
    # A number written as text with a fraction part of zero is that number.
    assert files["wrist_calibration_offsets.json"]["problem"] == (
        "wrist_calibration_offsets.json is written in layout 2, and this software reads up to layout 1: update "
        "the software, or calibrate again with this one"
    )
    # The start-of-day item reads the same files: it says the sentence, where it could not be evaluated at all.
    checks = tmp_path / "day"
    checks.mkdir()
    day_checks._calibrate(checks, *day_checks.CALIBRATED)
    newer = json.dumps({**POSITION, "schema_version": endless})
    day_checks._calibrate(checks, "head_camera_extrinsics.json", content=newer)
    item = day_checks._by_id(day_checks._items(checks))["calibration"]
    assert item == (day_checks.WARN, said("head_camera_extrinsics.json"))


def test_a_position_or_offsets_that_do_not_say_which_tracking_made_them_are_not_trusted():
    name = "head_camera_extrinsics.json"
    assert POSITION["pose_source"] == "openxr" and pose_source_problem(POSITION, name) is None
    # The backend keeps no statement of the stamp or its reader beside the library's.
    assert not hasattr(calibration_common, "pose_source_problem")
    assert calibration_service.pose_source_problem is pose_source_problem
    said = "head_camera_extrinsics.json was made with another tracking source or another tool: calibrate again"
    assert said == ANOTHER_TRACKING.format(name=name)
    # Another source's, or something that is no name at all.
    for another in ({"pose_source": "lighthouse"}, {"pose_source": ["openxr"]}):
        assert pose_source_problem({**POSITION, **another}, name) == said
    # No stamp, or a null one: the sentence says only that the stamp is missing.
    for unstamped in ({}, {**POSITION, "pose_source": None}):
        assert pose_source_problem(unstamped, name) == NO_POSE_SOURCE.format(name=name)
    offsets = "wrist_calibration_offsets.json"
    assert pose_source_problem({"n_samples": 40}, offsets) == NO_POSE_SOURCE.format(name=offsets)


async def test_a_position_made_with_another_tracking_source_holds_the_glove_take_and_no_other(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    world.episode(f"{SESSION}/episode_1")
    world.install("head_camera_intrinsics.json", good_record())
    # Written by another tool: the same keys, and a pose that is right for other head poses than these.
    world.install("head_camera_extrinsics.json", {"T_headset_camera": synthetic.T_HEADSET_CAMERA.tolist()})
    name = "head_camera_extrinsics.json"
    await refused(
        world.service.start_recording(GLOVE_TAKE),
        409,
        f"calibrate the headset first: {NO_POSE_SOURCE.format(name=name)}",
    )
    assert world.recorder.calls == []
    # The take and the solve that replace it build on the lens alone, which is the same lens whatever tracks
    # the headset.
    position_only = {**SOLVE, "take": f"{SESSION}/episode_1", "mode": "extrinsic"}
    assert (await world.service.start_solve(position_only))["state"] == "running"
    done = await finished(world)
    assert done["state"] == "done" and len(pipeline.calls) == 1
    assert (await world.service.start_recording({**CAMERA_TAKE, "mode": "extrinsic"}))["phase"] == "recording"
    await world.service.cancel_recording()
    # Once the position is this project's own, the glove take starts.
    world.install(name, POSITION)
    assert (await world.service.start_recording(GLOVE_TAKE))["phase"] == "recording"


@pytest.mark.parametrize(
    ("change", "detail"),
    [
        ({"role": "chest"}, "role must be one of ego, wrist_left, wrist_right"),
        ({"mode": None}, "mode must be one of both, intrinsic, extrinsic"),
        ({"role": "wrist_right", "mode": "extrinsic"}, "a wrist camera's calibration solves its intrinsics only"),
        ({"take": 3}, "take must be a path under the recording output, or null"),
        ({"camera_latency_ms": "40"}, "camera_latency_ms must be a number between -1000 and 1000, or null"),
        ({"camera_latency_ms": True}, "camera_latency_ms must be a number between -1000 and 1000, or null"),
        ({"camera_latency_ms": 1e9}, "camera_latency_ms must be a number between -1000 and 1000, or null"),
        (
            {"camera_latency_ms": float("nan")},
            "camera_latency_ms must be a number between -1000 and 1000, or null",
        ),
        (
            {"camera_latency_ms": float("-inf")},
            "camera_latency_ms must be a number between -1000 and 1000, or null",
        ),
        ({"camera_latency_ms": 10**400}, "camera_latency_ms must be a number between -1000 and 1000, or null"),
        ({"camera_latency_ms": [40]}, "camera_latency_ms must be a number between -1000 and 1000, or null"),
        # JSON carries whole numbers too large for a float, which the board's own check cannot take.
        (
            {"board": {**BOARD, "square_length_m": 10**400}},
            "the board's lengths must be ordinary numbers of meters",
        ),
        (
            {"board": {"charuco_squares": [14, 9]}},
            "the board description is missing square_length_m, marker_length_m, aruco_dict",
        ),
        ({"model": "equidistant"}, "model must be one of pinhole, fisheye, or null"),
        ({"model": {"name": "fisheye"}}, "model must be one of pinhole, fisheye, or null"),
    ],
)
async def test_a_malformed_solve_request_is_a_400(world, change, detail):
    await refused(world.service.start_solve({**SOLVE, **change}), 400, detail)
    assert world.service.job_status() == {"state": "idle"}


# --- installing a solve ---------------------------------------------------------------------------------------


async def solve_with(world: World, monkeypatch, body: dict | None = None, **result) -> dict:
    pipeline = Pipeline(monkeypatch)
    pipeline.outcome = lambda work_dir: solved(work_dir, **result)
    world.episode(f"{SESSION}/episode_1")
    await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1", **(body or {})})
    return await finished(world)


async def test_installing_writes_the_stations_files_archives_them_and_stamps_the_ledger(world, monkeypatch):
    await solve_with(world, monkeypatch)
    job = await world.service.install({"operator": " Alex  Kim ", "what": ["extrinsics", "intrinsics"]})
    assert job["installed"] == ["head_camera_intrinsics.json", "head_camera_extrinsics.json"]
    intrinsics = json.loads((world.calibration / "head_camera_intrinsics.json").read_text())
    assert intrinsics["rms_calibrate_camera"] == 0.21 and intrinsics["camera"] == HEAD
    position = json.loads((world.calibration / "head_camera_extrinsics.json").read_text())
    assert position["T_headset_camera"] == synthetic.T_HEADSET_CAMERA.tolist()
    entry = station_store.ledger(world.calibration)["headset"]
    assert entry["operator"] == "Alex_Kim" and entry["files"] == job["installed"]
    assert len(list((world.calibration / "history").rglob("*.json"))) == 2
    # Each file says from when it is the station's calibration, and that it replaced none; who installed it is
    # in the ledger alone.
    assert intrinsics["provenance"]["validity"] == {"valid_from": entry["at"], "supersedes": None}
    assert position["provenance"]["validity"] == {"valid_from": entry["at"], "supersedes": None}
    assert "Alex" not in json.dumps(intrinsics) + json.dumps(position)
    first = files.file_sha256(world.calibration / "head_camera_intrinsics.json")
    # Installing one part again does not list it twice.
    again = await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert again["installed"] == job["installed"]
    # The same solve installed again is the calibration the station already has: the file is left as it is,
    # since sessions hold its hash, and the ledger alone says who installed it again.
    assert files.file_sha256(world.calibration / "head_camera_intrinsics.json") == first
    assert len(list((world.calibration / "history").rglob("*.json"))) == 2
    overview = await world.service.overview(None)
    assert overview["camera_job"]["installed"] == job["installed"]
    assert overview["ledger"]["headset"]["operator"] == "alex"
    # The note of that second press says it changed nothing, for the page to say so.
    assert overview["ledger"]["headset"]["unchanged"] == ["head_camera_intrinsics.json"]


async def test_one_install_of_two_files_stands_from_one_moment_which_is_the_ledgers(world, monkeypatch):
    class TickingClock(datetime):
        """A clock that is a second later at every reading, as two installs either side of a second see it."""

        ticks = 0

        @classmethod
        def now(cls, tz=None):
            cls.ticks += 1
            return datetime(2026, 3, 4, 9, 0, 0, tzinfo=timezone(timedelta(hours=-8))) + timedelta(
                seconds=cls.ticks
            )

    await solve_with(world, monkeypatch)
    monkeypatch.setattr(station_store, "datetime", TickingClock)
    await world.service.install({"operator": "alex", "what": ["intrinsics", "extrinsics"]})
    at = station_store.ledger(world.calibration)["headset"]["at"]
    for name in ("head_camera_intrinsics.json", "head_camera_extrinsics.json"):
        stated = json.loads((world.calibration / name).read_text())["provenance"]["validity"]
        assert stated["valid_from"] == at, name
    # One install, one moment: its two archived copies carry one time in their names.
    stamps = {path.name.split("_")[0] for path in (world.calibration / "history").rglob("*.json")}
    assert len(stamps) == 1


async def test_installing_ends_the_batch_so_the_next_take_opens_a_session_with_the_installed_files(
    world, monkeypatch
):
    await solve_with(world, monkeypatch)
    job = await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert job["installed"] == ["head_camera_intrinsics.json"]
    assert job["recording_batch"] == {"ended": True, "new_batch_needed": False, "note": BATCH_ENDED}
    assert world.recorder.calls == [("new_batch",)]
    # With no session open nothing predates the files, and the page's batch is left alone.
    again = await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert again["recording_batch"] == {"ended": False, "new_batch_needed": False, "note": None}
    assert world.recorder.calls == [("new_batch",)]
    # It is the install's answer: reading the job later does not say it again.
    assert "recording_batch" not in world.service.job_status()


@pytest.mark.parametrize("state", ["recording", "finalizing", "interrupted", "refused"])
async def test_an_install_never_interrupts_a_take_and_says_when_a_new_batch_is_still_needed(
    world, monkeypatch, caplog, state
):
    await solve_with(world, monkeypatch)
    someone_elses = EpisodeInfo(SESSION, "someone-elses", 9, world.root / SESSION / "episode_9.pending")
    if state == "recording":
        world.recorder.episode, world.recorder.phase = someone_elses, RecordingPhase.RECORDING
    elif state == "finalizing":
        world.recorder.operation = "stopping"
    elif state == "interrupted":
        world.recorder.episode, world.recorder.phase = someone_elses, RecordingPhase.RECOVERY_REQUIRED
    else:
        world.recorder.batch_error = CoordinatorBusyError("previous session did not fully release: /data/x")
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.calibration_service"):
        job = await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    # The install stands whatever the recorder is doing, and the reply says what is left to the operator.
    assert job["installed"] == ["head_camera_intrinsics.json"]
    assert (world.calibration / "head_camera_intrinsics.json").is_file()
    assert job["recording_batch"] == {"ended": False, "new_batch_needed": True, "note": NEW_BATCH_NEEDED}
    assert "new batch on the recording page" in NEW_BATCH_NEEDED and "/data" not in NEW_BATCH_NEEDED
    # Only a recorder that is idle is asked to end its batch; one that then refuses is logged.
    asked = ("new_batch",) in world.recorder.calls
    assert asked is (state == "refused") and ("could not be ended" in caplog.text) is asked
    assert world.recorder.open is True


async def test_a_calibration_take_that_ended_unnoticed_is_settled_before_the_batch_is_ended(world):
    await world.service.start_recording(CAMERA_TAKE)
    # Kept from the recording page, with no poll since: only the recorder's open session remembers it.
    world.recorder.finish(Disposition.KEPT)
    assert (await world.service.after_install())["ended"] is True
    status = await world.service.poll_recording()
    assert (status["phase"], status["take"]) == ("saved", f"{SESSION}/episode_1")
    assert world.task() == ("Pour water.", "left hand")


async def test_an_install_is_written_and_the_batch_ended_even_when_the_request_that_asked_goes_away(
    world, monkeypatch
):
    await solve_with(world, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    install = station_store.install

    def slow(*arguments, **options):
        entered.set()
        assert release.wait(10)
        return install(*arguments, **options)

    monkeypatch.setattr(station_store, "install", slow)
    asking = asyncio.ensure_future(world.service.install({"operator": "alex", "what": ["intrinsics"]}))
    await until(entered.is_set)
    asking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asking
    release.set()
    await until(lambda: ("new_batch",) in world.recorder.calls)
    assert world.service.job_status()["installed"] == ["head_camera_intrinsics.json"]
    # And the solve can be installed again: nothing was left claimed.
    assert (await world.service.install({"operator": "alex", "what": ["intrinsics"]}))["installed"]


async def test_takes_recorded_after_an_install_are_in_a_new_session_that_holds_the_installed_files(
    real, monkeypatch
):
    world, name = real, "head_camera_intrinsics.json"
    # The calibration take is the first take of the batch, so it opens the session, which holds no calibration.
    await world.service.start_recording(CAMERA_TAKE)
    kept = await world.service.stop_recording()
    assert kept["phase"] == "saved", kept
    before = (world.root / kept["take"]).parent
    assert not (before / name).exists()
    batch = world.context.batch_id

    await solve_with(world, monkeypatch)
    job = await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert job["recording_batch"] == {"ended": True, "new_batch_needed": False, "note": BATCH_ENDED}
    # The page is on a new batch, as after its own New batch.
    assert world.context.batch_id != batch and world.context.snapshot()["saved_count"] == 0

    # An ordinary take from the recording page, with nothing pressed in between.
    started = await handle_recording_command(page_command(world, "start_episode"), world.context)
    assert started["outcome"] == "ok", started["reason"]
    episode_id = started["snapshot"]["current_episode_id"]
    await handle_recording_command(page_command(world, "stop_episode", episode_id=episode_id), world.context)
    await world.context.coordinator.verdicts_published()
    take = kept_take(world)
    assert take.parent != before and not (before / name).exists()
    installed = (world.calibration / name).read_bytes()
    assert (take.parent / name).read_bytes() == installed
    assert dict(zarr.open_group(str(take), mode="r").attrs)["calibration_assets"][name] is not None


async def test_an_install_while_the_real_recorder_writes_a_take_leaves_that_take_alone(real, monkeypatch):
    world = real
    await solve_with(world, monkeypatch)
    started = await handle_recording_command(page_command(world, "start_episode"), world.context)
    episode_id, batch = started["snapshot"]["current_episode_id"], world.context.batch_id
    job = await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert job["recording_batch"] == {"ended": False, "new_batch_needed": True, "note": NEW_BATCH_NEEDED}
    snapshot = world.context.snapshot()
    assert (snapshot["episode_phase"], snapshot["current_episode_id"]) == ("RECORDING", episode_id)
    assert world.context.batch_id == batch
    stopped = await handle_recording_command(
        page_command(world, "stop_episode", episode_id=episode_id), world.context
    )
    assert stopped["snapshot"]["last_result"]["disposition"] == "CHECKING"
    await world.context.coordinator.verdicts_published()
    assert world.context.snapshot()["last_result"]["disposition"] == "KEPT"


async def test_a_calibration_take_stopped_on_the_recording_page_gives_the_task_back_in_that_reply(real):
    world = real
    await world.service.start_recording(CAMERA_TAKE)
    snapshot = world.context.snapshot()
    assert snapshot["task_text"] == CALIBRATION_TASK
    stop = page_command(world, "stop_episode", episode_id=snapshot["current_episode_id"])
    stopped = await handle_recording_command(stop, world.context)
    # No calibration request and no tick of the watcher in between: the page reads the operator's own task
    # in the very reply that says the take was kept, and never offers Record under the calibration text.
    assert (stopped["outcome"], stopped["snapshot"]["last_result"]["disposition"]) == ("ok", "KEPT")
    assert (stopped["snapshot"]["task_text"], stopped["snapshot"]["task_details"]) == ("Pour water.", "left hand")
    assert stopped["snapshot"]["ready_to_record"] is True
    assert (await world.service.poll_recording())["phase"] == "saved"


async def test_a_tools_take_interrupted_at_its_stop_waits_and_the_pages_discard_frees_the_tool(real, monkeypatch):
    """The whole path of a calibration take that is interrupted, on the real recorder: how it comes to wait,
    where it is listed, which of the page's two commands it takes, and that the tool starts again after."""
    world = real
    stale = "tracking source is stale or has no sample yet"
    coordinator = world.context.coordinator
    started = await world.service.start_recording(CAMERA_TAKE)
    assert started["phase"] == "recording"
    episode_id = world.context.snapshot()["current_episode_id"]
    # A source the take needs goes stale, and the operator stops the take: the recorder keeps no take whose
    # source it lost, and does not remove it either.
    monkeypatch.setattr(coordinator, "_readiness_check", lambda: (False, stale))
    stopped = await world.service.stop_recording()
    assert (stopped["phase"], stopped["problem"]) == ("failed", TAKE_INTERRUPTED)
    # The page lists it as the open session's take that holds Record, under the calibration task it was
    # recorded for, with the recorder's reason; its own task text is back.
    snapshot = world.context.snapshot()
    assert (snapshot["episode_phase"], snapshot["current_episode_id"]) == ("RECOVERY_REQUIRED", episode_id)
    assert (
        snapshot["last_result"]["outcome"] == "interrupted" and snapshot["last_result"]["episode_id"] == episode_id
    )
    [waiting] = snapshot["pending_takes"]
    assert (waiting["episode_id"], waiting["current"], waiting["task"]) == (episode_id, True, CALIBRATION_TASK)
    # Cut off while it was being written, it can only be discarded, which the row says.
    assert (waiting["phase"], waiting["recoverable"], waiting["discardable"]) == ("WRITING", False, True)
    assert waiting["recover_note"].endswith("It can only be discarded.")
    assert snapshot["task_text"] == "Pour water."
    # With the source back, the tool is still refused: the take waits, whatever the devices do.
    monkeypatch.setattr(coordinator, "_readiness_check", lambda: (True, None))
    await refused(world.service.start_recording(CAMERA_TAKE), 409, INTERRUPTED_TAKE_WAITS)
    # The page's Recover is refused for it in the page's own sentence, and changes nothing.
    recover = await handle_recording_command(
        page_command(world, "recover_pending", episode_id=episode_id), world.context
    )
    assert recover["outcome"] == "rejected" and "discard it" in recover["reason"]
    await refused(world.service.start_recording(CAMERA_TAKE), 409, INTERRUPTED_TAKE_WAITS)
    # The page's Discard removes it: the recorder is idle, nothing waits, and no restart was needed.
    discard = await handle_recording_command(
        page_command(world, "discard_pending", episode_id=episode_id), world.context
    )
    assert (discard["outcome"], discard["snapshot"]["episode_phase"]) == ("ok", "IDLE")
    assert (
        discard["snapshot"]["pending_takes"] == [] and discard["snapshot"]["last_result"]["outcome"] == "discarded"
    )
    again = await world.service.start_recording(CAMERA_TAKE)
    assert again["phase"] == "recording"
    await world.service.cancel_recording()


def encoders(monkeypatch, encoder, *, second_camera_opens: bool = True) -> None:
    """Record each camera through ``encoder`` around the real writer; with ``second_camera_opens`` False only
    the first camera's encoder opens, so the take fails to start with that one already running."""
    create, opened = episode_store.create_video_writer, []

    def open_one(*args, **kwargs):
        """Open one camera's encoder, or fail for every camera after the first."""
        if opened and not second_camera_opens:
            raise RuntimeError("camera encoder could not open")
        opened.append(encoder(create(*args, **kwargs)))
        return opened[-1]

    monkeypatch.setattr(episode_store, "create_video_writer", open_one)


def waiting_row(world: World) -> dict:
    """The page's row of the one take that waits, which holds Record."""
    [row] = world.context.snapshot()["pending_takes"]
    assert row["current"] is True and world.context.snapshot()["episode_phase"] == "RECOVERY_REQUIRED"
    return row


async def page(world: World, action: str, **payload) -> tuple[str, str | None]:
    """Send one of the recording page's commands; what it answered."""
    reply = await handle_recording_command(page_command(world, action, **payload), world.context)
    return reply["outcome"], reply["reason"]


async def station_change(world: World) -> str:
    """What a station change that would start a new batch is refused with."""
    with pytest.raises(StationError) as said:
        await app_module._rotate_batch_for_station(world.context.coordinator)
    return said.value.public_message


async def records_again(world: World) -> None:
    """Nothing waits, and a tool's take and the page's Record both start at once."""
    snapshot = world.context.snapshot()
    assert (snapshot["episode_phase"], snapshot["pending_takes"]) == ("IDLE", [])
    assert (await world.service.start_recording(CAMERA_TAKE))["phase"] == "recording"
    await world.service.cancel_recording()
    assert await page(world, "start_episode") == ("ok", None)
    episode_id = world.context.snapshot()["current_episode_id"]
    assert await page(world, "discard_episode", episode_id=episode_id) == ("ok", None)


async def held_until_restart(world: World, episode_id: str, monkeypatch) -> None:
    """The row offers Discard alone and says what is left if it fails. While the encoder outlives every kill, a
    Discard is tried by the recorder and answered with the sentence that says to restart, Recover is refused
    without being tried, and a start, a new batch, the tools and a station change all say the same; the take
    still waits with its data. Once the encoder is gone, the next Discard removes the take."""
    session, _, take = episode_id.partition("/")
    for _ in range(2):
        row = waiting_row(world)
        assert row["episode_id"] == episode_id
        assert (row["needs_restart"], row["recoverable"], row["discardable"]) == (True, False, True)
        assert row["blocks_new_batch"] is True and row["recover_note"] == take_outcome.NEEDS_RESTART
        assert row["reason"].endswith("Discard the take again; if that fails, restart the backend.")
        assert await page(world, "discard_pending", episode_id=episode_id) == (
            "rejected",
            take_outcome.STILL_RUNNING_AFTER_RETRY,
        )
        assert await page(world, "recover_pending", episode_id=episode_id) == (
            "rejected",
            take_outcome.NOT_RECOVERABLE_ENCODER_RUNNING,
        )
        # A new batch is not tried: it could not close the take's session, and would leave the session failed.
        for action in ("start_episode", "new_batch"):
            assert await page(world, action) == ("rejected", RESTART_BEFORE_RECORDING)
        for tool_take in (CAMERA_TAKE, {**CAMERA_TAKE, "role": "wrist_left", "mode": "intrinsic"}, GLOVE_TAKE):
            await refused(world.service.start_recording(tool_take), 409, TAKE_NEEDS_RESTART)
        assert interrupted_take_waits(world.context.coordinator) == TAKE_NEEDS_RESTART
        assert await station_change(world) == app_module.RESTART_FOR_INTERRUPTED_TAKE
        assert (world.root / session / f"{take}.pending").is_dir()
    assert "Restart the backend" in take_outcome.STILL_RUNNING_AFTER_RETRY
    # The encoder was only slow to die: the Discard the row still offers removes the take, with no restart.
    monkeypatch.setattr(EncoderSurvivesTheKill, "abandon", EncoderExitsAbnormally.abandon)
    assert await page(world, "discard_pending", episode_id=episode_id) == ("ok", None)
    assert not (world.root / session / f"{take}.pending").exists()
    await records_again(world)


async def test_a_tools_take_discarded_while_its_encoder_exits_abnormally_is_simply_discarded(
    real_with_cameras, monkeypatch
):
    """The operator's discard does not wait on how the encoder ended: nothing waits afterwards, nothing says
    to restart, and the next take starts at once."""
    world = real_with_cameras
    encoders(monkeypatch, EncoderExitsAbnormally)
    assert (await world.service.start_recording(CAMERA_TAKE))["phase"] == "recording"
    cancelled = await world.service.cancel_recording()
    assert (cancelled["phase"], cancelled["problem"]) == ("failed", CANCELLED)
    assert world.context.snapshot()["last_result"]["outcome"] == "discarded"
    await records_again(world)


async def test_a_tools_take_kept_while_its_encoder_exits_abnormally_waits_and_a_discard_removes_it(
    real_with_cameras, monkeypatch
):
    """Stop and keep with an encoder that did not finish the video: the take is not saved and waits, as before.
    What is new is that Discard removes it. Until then nothing sends the operator to a restart or a new batch."""
    world = real_with_cameras
    encoders(monkeypatch, EncoderExitsAbnormally)
    assert (await world.service.start_recording(CAMERA_TAKE))["phase"] == "recording"
    episode_id = world.context.snapshot()["current_episode_id"]
    stopped = await world.service.stop_recording()
    assert (stopped["phase"], stopped["problem"]) == ("failed", TAKE_INTERRUPTED)
    row = waiting_row(world)
    assert (row["needs_restart"], row["recoverable"], row["discardable"]) == (False, False, True)
    assert row["blocks_new_batch"] is True
    assert row["recover_note"].endswith("Discard removes the take and stops the encoder.")
    unfinished = "Discard the take; that also stops the encoder."
    assert world.context.snapshot()["last_result"]["reasons"][-1].endswith(unfinished)
    # Recover is not offered and is refused; a new batch and a Record say to discard the take, and the session
    # is not failed by a new batch that could not close it.
    assert (await page(world, "recover_pending", episode_id=episode_id))[0] == "rejected"
    for _ in range(2):
        assert await page(world, "new_batch") == ("rejected", DISCARD_BEFORE_NEW_BATCH)
        assert await page(world, "start_episode") == ("rejected", DISCARD_BEFORE_RECORDING)
    assert await station_change(world) == app_module.DISCARD_INTERRUPTED_TAKE
    # A tool sends the operator to the recording page's buttons, which now work.
    await refused(world.service.start_recording(CAMERA_TAKE), 409, INTERRUPTED_TAKE_WAITS)
    assert await page(world, "discard_pending", episode_id=episode_id) == ("ok", None)
    assert world.context.snapshot()["last_result"]["outcome"] == "discarded"
    # The discarded take's result does not go on telling the operator to discard it.
    assert not any(unfinished in note for note in world.context.snapshot()["last_result"]["issues"])
    await records_again(world)


async def test_the_first_discard_that_finds_the_encoder_outliving_its_kill_says_to_discard_again(
    real_with_cameras, monkeypatch
):
    """A waiting take whose encoder was never killed is discarded, and the encoder outlives that kill. It was
    killed once, so the answer says to discard again, as the take's row does, and not that it was killed again
    and only a restart is left; the second discard that fails says that."""
    world = real_with_cameras
    encoders(monkeypatch, EncoderExitsAbnormally)
    assert (await world.service.start_recording(CAMERA_TAKE))["phase"] == "recording"
    episode_id = world.context.snapshot()["current_episode_id"]
    await world.service.stop_recording()
    assert waiting_row(world)["needs_restart"] is False
    monkeypatch.setattr(EncoderExitsAbnormally, "abandon", EncoderSurvivesTheKill.abandon)
    first = await page(world, "discard_pending", episode_id=episode_id)
    assert first == ("rejected", take_outcome.STILL_RUNNING_AFTER_KILL)
    assert first[1].endswith("Discard the take again; if that fails, restart the backend.")
    assert "again, so" not in first[1] and waiting_row(world)["needs_restart"] is True
    second = await page(world, "discard_pending", episode_id=episode_id)
    assert second == ("rejected", take_outcome.STILL_RUNNING_AFTER_RETRY)


async def test_a_take_that_fails_to_start_is_shown_as_the_last_take_and_a_discard_removes_it(
    real_with_cameras, monkeypatch
):
    """One camera's encoder opens, the next does not. The first is stopped at once, however it ends, and the
    take that never started is the last result the page shows, with its Discard."""
    world = real_with_cameras
    assert await page(world, "start_episode") == ("ok", None)
    earlier = world.context.snapshot()["current_episode_id"]
    assert await page(world, "discard_episode", episode_id=earlier) == ("ok", None)
    with monkeypatch.context() as one_camera_opens:
        encoders(one_camera_opens, EncoderExitsAbnormally, second_camera_opens=False)
        assert (await page(world, "start_episode"))[0] == "rejected"
    row = waiting_row(world)
    assert (row["needs_restart"], row["recoverable"], row["discardable"]) == (False, False, True)
    assert (row["blocks_new_batch"], row["reason"]) == (False, "The take failed to start; see the backend log.")
    # Not the take discarded before it: the one that failed to start, as an interrupted take with its reason.
    last = world.context.snapshot()["last_result"]
    assert (last["episode_id"], last["outcome"]) == (row["episode_id"], "interrupted") != (earlier, "discarded")
    assert last["reasons"] == ["The take failed to start; see the backend log."]
    assert await page(world, "discard_pending", episode_id=row["episode_id"]) == ("ok", None)
    await records_again(world)


async def test_a_tools_take_whose_encoder_survives_a_kill_at_its_discard_says_everywhere_to_restart_the_backend(
    real_with_cameras, monkeypatch
):
    """The one case a discard cannot end: the encoder is still running after it was killed. No button of this
    backend ends the take, and the page's row, both commands, a start, a new batch and the tools all say so."""
    world = real_with_cameras
    encoders(monkeypatch, EncoderSurvivesTheKill)
    assert (await world.service.start_recording(CAMERA_TAKE))["phase"] == "recording"
    episode_id = world.context.snapshot()["current_episode_id"]
    # The operator discards the take from the tool: the tool says what ends it, not to go to a row with no button.
    cancelled = await world.service.cancel_recording()
    assert (cancelled["phase"], cancelled["problem"]) == ("failed", TAKE_NEEDS_RESTART)
    assert world.context.snapshot()["last_result"]["reasons"] == [waiting_row(world)["reason"]]
    await held_until_restart(world, episode_id, monkeypatch)


async def test_a_take_that_fails_to_start_with_an_encoder_that_survives_a_kill_says_everywhere_to_restart(
    real_with_cameras, monkeypatch
):
    """The same case reached from a start that failed: the take's result says both that it failed to start and
    that the backend has to be restarted."""
    world = real_with_cameras
    with monkeypatch.context() as one_camera_opens:
        encoders(one_camera_opens, EncoderSurvivesTheKill, second_camera_opens=False)
        await refused(world.service.start_recording(CAMERA_TAKE), 409, TAKE_NOT_STARTED)
    row = waiting_row(world)
    last = world.context.snapshot()["last_result"]
    assert (last["episode_id"], last["outcome"]) == (row["episode_id"], "interrupted")
    assert last["reasons"] == ["The take failed to start; see the backend log.", row["reason"]]
    await held_until_restart(world, row["episode_id"], monkeypatch)


async def test_a_start_that_is_superseded_and_whose_discard_leaves_the_take_waiting_is_shown_as_that_take(
    real_with_cameras, monkeypatch
):
    """A source goes stale as the take starts, so the start is taken back by discarding the take. When that
    discard removes it, nothing is said of a take the operator never saw start. When it cannot, the take that
    waits is published, so the page does not show the take before it beside a take that holds Record."""
    world = real_with_cameras
    coordinator = world.context.coordinator

    def ready_until_the_take_records():
        """Ready, until the recorder has started the take: then a source is stale."""
        service = coordinator.snapshot().service
        recording = service is not None and service.phase is RecordingPhase.RECORDING
        return (not recording, "tracking source is stale or has no sample yet" if recording else None)

    monkeypatch.setattr(coordinator, "_readiness_check", ready_until_the_take_records)
    assert (await page(world, "start_episode"))[0] == "rejected"
    snapshot = world.context.snapshot()
    assert (snapshot["episode_phase"], snapshot["pending_takes"], snapshot["last_result"]) == ("IDLE", [], None)
    encoders(monkeypatch, EncoderSurvivesTheKill)
    assert (await page(world, "start_episode"))[0] == "rejected"
    row = waiting_row(world)
    last = world.context.snapshot()["last_result"]
    assert (last["episode_id"], last["outcome"], last["reasons"]) == (
        row["episode_id"],
        "interrupted",
        [row["reason"]],
    )
    assert row["needs_restart"] is True


async def test_a_take_started_right_after_a_calibration_take_is_recorded_under_the_operators_task(real):
    world = real
    await world.service.start_recording(CAMERA_TAKE)
    calibration_take = world.context.snapshot()["current_episode_id"]
    # Ended by the recorder itself, with no snapshot read since: the calibration text is still in place.
    await world.context.coordinator.stop_episode(calibration_take)
    assert world.context.coordinator.snapshot().context.task_text == CALIBRATION_TASK
    assert recorded_task(kept_take(world)) == (CALIBRATION_TASK, "")
    # The start command itself puts the operator's task back before the take freezes its text.
    outcome, reason = await world.context.apply(page_command(world, "start_episode"))
    assert (outcome, reason) == ("ok", None)
    episode_id = world.context.coordinator.snapshot().service.episode.episode_id
    await world.context.coordinator.stop_episode(episode_id)
    assert recorded_task(kept_take(world)) == ("Pour water.", "left hand")


async def test_a_wrist_cameras_intrinsics_are_installed_under_its_own_name_and_kind(world, monkeypatch):
    world.roles["wrist_left"] = HEAD
    done = await solve_with(world, monkeypatch, {"role": "wrist_left", "mode": "intrinsic"}, extrinsics=False)
    assert done["result"]["extrinsics"] is None and done["result"]["grade"]["extrinsics"] is None
    assert done["result"]["install"]["extrinsics"] == {
        "allowed": False,
        "reason": "the camera's position on the headset was not solved in this run",
        "with_intrinsics": False,
    }
    job = await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert job["installed"] == ["left_wrist_camera_intrinsics.json"]
    assert list(station_store.ledger(world.calibration)) == ["wrist_left_camera"]
    assert not (world.calibration / "head_camera_intrinsics.json").exists()


async def test_the_install_policy_is_held_by_the_server_and_a_refused_part_installs_nothing(world, monkeypatch):
    # Acceptable intrinsics are not installed, and a position solved under them is not installed without them.
    done = await solve_with(world, monkeypatch, rms=0.8)
    decision = done["result"]["install"]
    assert decision["intrinsics"]["allowed"] is False and "only when excellent" in decision["intrinsics"]["reason"]
    assert (decision["extrinsics"]["allowed"], decision["extrinsics"]["with_intrinsics"]) == (False, True)
    assert "solved with this run's intrinsics" in decision["extrinsics"]["reason"]
    assert done["result"]["grade"]["intrinsics"] == "acceptable" and done["result"]["grade"]["feedback"]
    # The refusal gives the reason for a part that was asked for, and nothing at all is written.
    for what, part in ((["intrinsics", "extrinsics"], "intrinsics"), (["extrinsics"], "extrinsics")):
        said = await refused(world.service.install({"operator": "alex", "what": what}), 409)
        assert said == decision[part]["reason"]
    assert not list(world.calibration.glob("*.json")) and world.service.job_status()["installed"] == []


async def test_a_position_solved_with_intrinsics_is_installed_together_with_them(world, monkeypatch):
    done = await solve_with(world, monkeypatch)
    assert done["result"]["install"]["extrinsics"] == {"allowed": True, "reason": None, "with_intrinsics": True}
    written, install = [], station_store.install

    def noted(directory, name, record, **options):
        written.append((name, options["kind"]))
        return install(directory, name, record, **options)

    monkeypatch.setattr(station_store, "install", noted)
    # Asked for the position alone: it is only right under the intrinsics of its own run, which go in first.
    job = await world.service.install({"operator": "alex", "what": ["extrinsics"]})
    assert job["installed"] == ["head_camera_intrinsics.json", "head_camera_extrinsics.json"]
    assert written == [("head_camera_intrinsics.json", "headset"), ("head_camera_extrinsics.json", "headset")]
    assert station_store.ledger(world.calibration)["headset"]["files"] == job["installed"]
    # Once this job's intrinsics are the station's, the position is written alone.
    again = await world.service.install({"operator": "alex", "what": ["extrinsics"]})
    assert again["installed"] == job["installed"] and written[2:] == [("head_camera_extrinsics.json", "headset")]


async def test_a_position_is_installed_with_its_intrinsics_again_once_they_are_no_longer_the_stations(
    world, monkeypatch
):
    await solve_with(world, monkeypatch)
    name = "head_camera_intrinsics.json"
    first = await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert first["installed"] == [name]
    # Another program installs other intrinsics after this job's went in.
    (world.calibration / name).write_text(json.dumps(good_record(rms_calibrate_camera=0.4)))
    await world.service.install({"operator": "alex", "what": ["extrinsics"]})
    # The position is right only under the intrinsics of its own run, so they are the station's again.
    assert json.loads((world.calibration / name).read_text())["rms_calibrate_camera"] == 0.21


def position_row(overview: dict) -> dict:
    (row,) = [row for row in overview["files"] if row["name"] == "head_camera_extrinsics.json"]
    return row


async def test_intrinsics_installed_alone_over_another_solves_position_warn_and_mark_the_position(
    world, monkeypatch
):
    said = (
        "head_camera_extrinsics.json was solved under another lens calibration than the one now installed: "
        "run the headset calibration again for the position"
    )
    assert said == POSITION_UNDER_OTHER_LENS
    world.calibration.mkdir(exist_ok=True)
    position = world.calibration / "head_camera_extrinsics.json"
    position.write_text(json.dumps(POSITION))
    await solve_with(world, monkeypatch)
    assert "problem" not in position_row(await world.service.overview(None))
    # The intrinsics go in alone: the position on the station was fitted through the ones they replace.
    alone = await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert alone["warning"] == said and alone["installed"] == ["head_camera_intrinsics.json"]
    assert position_row(await world.service.overview(None))["problem"] == said
    # A warning and no hold: the position is still installed, and the same install says the same again.
    assert json.loads(position.read_text()) == POSITION
    assert (await world.service.install({"operator": "alex", "what": ["intrinsics"]}))["warning"] == said
    # Another position than the one the warning was about is not marked by it.
    position.write_text(json.dumps({**POSITION, "n_views": 99}))
    assert "problem" not in position_row(await world.service.overview(None))
    position.write_text(json.dumps(POSITION))
    assert position_row(await world.service.overview(None))["problem"] == said
    # The position of the same solve was fitted through these intrinsics: installed, nothing is left to say.
    both = await world.service.install({"operator": "alex", "what": ["extrinsics"]})
    assert "warning" not in both and "problem" not in position_row(await world.service.overview(None))
    assert "warning" not in await world.service.install({"operator": "alex", "what": ["intrinsics"]})


async def test_a_position_for_other_poses_is_said_first_and_no_lens_warning_without_a_readable_position(
    world, monkeypatch
):
    world.calibration.mkdir(exist_ok=True)
    position = world.calibration / "head_camera_extrinsics.json"
    # A station with no position, and one whose position cannot be read, have none to say this of.
    await solve_with(world, monkeypatch)
    assert "warning" not in await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    position.write_text("{not json")
    assert "warning" not in await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    # A position that does not say which tracking made it is wrong under any lens: its row says that.
    unstamped = {key: value for key, value in POSITION.items() if key != POSE_SOURCE_KEY}
    position.write_text(json.dumps(unstamped))
    assert "warning" in await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert position_row(await world.service.overview(None))["problem"] == pose_source_problem(
        unstamped, position.name
    )


async def test_a_wrist_cameras_intrinsics_and_a_position_only_solve_say_nothing_of_the_head_position(
    world, monkeypatch
):
    world.calibration.mkdir(exist_ok=True)
    (world.calibration / "head_camera_extrinsics.json").write_text(json.dumps(POSITION))
    world.roles["wrist_left"] = HEAD
    await solve_with(world, monkeypatch, {"role": "wrist_left", "mode": "intrinsic"}, extrinsics=False)
    assert "warning" not in await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert "problem" not in position_row(await world.service.overview(None))
    # A solve of the position alone replaces no intrinsics.
    world.install("head_camera_intrinsics.json", good_record())
    pipeline = Pipeline(monkeypatch)

    def position_only(work_dir):
        whole = solved(work_dir)
        grade = grade_calibration(None, whole.extrinsics)
        return CameraCalibrationResult(HEAD, "extrinsic", None, whole.extrinsics, grade, whole.picks, whole.log)

    pipeline.outcome = position_only
    await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1", "mode": "extrinsic"})
    await finished(world)
    assert "warning" not in await world.service.install({"operator": "alex", "what": ["extrinsics"]})


async def test_an_install_that_failed_after_the_intrinsics_went_in_carries_the_warning_in_its_refusal(
    world, monkeypatch
):
    world.calibration.mkdir(exist_ok=True)
    (world.calibration / "head_camera_extrinsics.json").write_text(json.dumps(POSITION))
    await solve_with(world, monkeypatch)
    log_that_cannot_be_written(monkeypatch)
    with pytest.raises(CalibrationRefusal) as raised:
        await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert raised.value.extra["installed"] == ["head_camera_intrinsics.json"]
    assert raised.value.extra["warning"] == POSITION_UNDER_OTHER_LENS


def test_intrinsics_that_did_not_become_the_stations_say_nothing_of_the_position(world):
    # An install whose intrinsics never reached the station's file replaced no lens calibration under the
    # position, whatever position is there.
    world.calibration.mkdir(exist_ok=True)
    (world.calibration / "head_camera_extrinsics.json").write_text(json.dumps(POSITION))
    (world.calibration / "head_camera_intrinsics.json").write_text(
        json.dumps({**good_record(), "rms_calibrate_camera": 0.9})
    )
    job = SimpleNamespace(role="ego", records={"intrinsics": good_record()})
    assert CalibrationService._position_outlived(job, world.calibration) is None


async def test_a_position_that_could_not_be_solved_is_reported_beside_the_intrinsics_and_never_installed(
    world, monkeypatch
):
    problem = "The board seemed to move: only 3 of 20 views agree on where it stands."
    done = await solve_with(world, monkeypatch, extrinsics=False, problem=problem)
    result = done["result"]
    assert result["extrinsics"] is None and result["extrinsics_problem"] == problem
    assert result["install"]["extrinsics"] == {"allowed": False, "reason": problem, "with_intrinsics": False}
    await refused(world.service.install({"operator": "alex", "what": ["extrinsics"]}), 409, problem)
    assert (await world.service.install({"operator": "alex", "what": ["intrinsics"]}))["installed"]


async def test_a_run_that_solved_no_intrinsics_says_the_field_of_view_was_not_assessed(world, monkeypatch):
    world.install("head_camera_intrinsics.json", good_record())
    pipeline = Pipeline(monkeypatch)

    def position_only(work_dir):
        whole = solved(work_dir)
        grade = grade_calibration(None, whole.extrinsics)
        return CameraCalibrationResult(HEAD, "extrinsic", None, whole.extrinsics, grade, whole.picks, whole.log)

    pipeline.outcome = position_only
    world.episode(f"{SESSION}/episode_1")
    await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1", "mode": "extrinsic"})
    result = (await finished(world))["result"]
    assert result["intrinsics"] is None and result["grade"]["intrinsics"] is None
    assert result["grade"]["field_of_view"] == "Field of view: not assessed."
    assert result["install"]["intrinsics"] == {
        "allowed": False,
        "reason": "the intrinsics were not solved in this run",
    }
    # Solved against the station's installed intrinsics, the position is installed on its own.
    assert result["install"]["extrinsics"] == {"allowed": True, "reason": None, "with_intrinsics": False}
    job = await world.service.install({"operator": "alex", "what": ["extrinsics"]})
    assert job["installed"] == ["head_camera_extrinsics.json"]


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        ({"operator": "", "what": ["intrinsics"]}, "enter an operator name before installing a calibration"),
        ({"operator": "alex"}, "what must list one or both of intrinsics, extrinsics"),
        ({"operator": "alex", "what": []}, "what must list one or both of intrinsics, extrinsics"),
        ({"operator": "alex", "what": "intrinsics"}, "what must list one or both of intrinsics, extrinsics"),
        (
            {"operator": "alex", "what": ["intrinsics", "offsets"]},
            "what must list one or both of intrinsics, extrinsics",
        ),
        ({"operator": "alex", "what": [["intrinsics"]]}, "what must list one or both of intrinsics, extrinsics"),
    ],
)
async def test_a_malformed_install_request_is_a_400_and_no_solve_is_a_409(world, monkeypatch, body, detail):
    await refused(world.service.install(body), 400, detail)
    await refused(
        world.service.install({"operator": "alex", "what": ["intrinsics"]}),
        409,
        "there is no finished solve to install",
    )


async def test_an_install_that_cannot_be_written_is_a_503_that_names_no_path(world, monkeypatch, caplog):
    await solve_with(world, monkeypatch)

    def full_disk(directory, name, record, **options):
        raise OSError(28, "No space left on device", str(directory / name))

    monkeypatch.setattr(station_store, "install", full_disk)
    install = world.service.install({"operator": "alex", "what": ["intrinsics", "extrinsics"]})
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.calibration_service"):
        await refused(install, 503, "the calibration could not be written")
    assert "No space left on device" in caplog.text
    # Nothing was installed, so the batch that is open is left alone.
    assert world.service.job_status()["installed"] == [] and world.recorder.calls == []

    def refused_by_the_store(directory, name, record, **options):
        raise station_store.StationStoreError(f"{name} must hold a JSON object")

    monkeypatch.setattr(station_store, "install", refused_by_the_store)
    await refused(
        world.service.install({"operator": "alex", "what": ["intrinsics"]}),
        409,
        "head_camera_intrinsics.json must hold a JSON object",
    )
    assert world.recorder.calls == []
    # Nothing is left claimed: the solve can be installed once the store takes it.
    monkeypatch.undo()
    assert (await world.service.install({"operator": "alex", "what": ["intrinsics"]}))["installed"]


def test_a_file_holds_a_record_when_its_content_is_that_record_as_the_store_writes_it(tmp_path):
    path = tmp_path / "head_camera_intrinsics.json"
    record = {"K": [[1.0, 0.0], (0.5, 2)], "rms": float("nan"), "camera": HEAD}
    assert not file_holds(path, record)
    station_store.install(tmp_path, path.name, record, kind="headset", operator="alex")
    # A tuple is a list once it has been a file, and a number JSON writes as NaN is the same number read back.
    assert file_holds(path, record) and file_holds(path, {"camera": HEAD, "rms": float("nan"), "K": record["K"]})
    assert not file_holds(path, {**record, "camera": "cam_a"})
    # A record no file could hold is in none.
    assert not file_holds(path, {"camera": object()})
    path.write_text("{not json")
    assert not file_holds(path, record)


def log_that_cannot_be_written(monkeypatch, sound_writes: int = 0) -> None:
    """Have the station store fail to write its calibration log, after ``sound_writes`` that go through. The
    store puts a file in place before it writes the log, so the file of a failed install is live by then."""
    real, written = station_store._note, []

    def note(*arguments, **options):
        written.append(arguments)
        if len(written) > sound_writes:
            raise OSError(28, "No space left on device", "/data/calibration/calibration_ledger.json")
        return real(*arguments, **options)

    monkeypatch.setattr(station_store, "_note", note)


async def test_a_file_that_went_in_before_the_calibration_log_failed_is_installed_and_ends_the_batch(
    world, monkeypatch, caplog
):
    await solve_with(world, monkeypatch)
    name = "head_camera_intrinsics.json"
    world.install(name, {"old": True})
    log_that_cannot_be_written(monkeypatch)
    with caplog.at_level(logging.ERROR, logger="isaaccapture.egocap.calibration_service"):
        with pytest.raises(CalibrationRefusal) as caught:
            await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    refusal = caught.value
    # The file is the station's now, whatever the request came to: said as that, and never as "not written".
    assert json.loads((world.calibration / name).read_text())["rms_calibrate_camera"] == 0.21
    assert refusal.status == 503
    assert refusal.detail == f"{name} is installed, but the calibration log was not updated. {BATCH_ENDED}"
    assert INSTALLED_UNLOGGED == "{name} is installed, but the calibration log was not updated"
    assert "/data" not in refusal.detail and "No space left on device" in caplog.text
    # Counted as installed, and the session that predates it ended, as after any install.
    batch = {"ended": True, "new_batch_needed": False, "note": BATCH_ENDED}
    assert refusal.extra == {"installed": [name], "recording_batch": batch}
    assert world.service.job_status()["installed"] == [name]
    assert world.recorder.calls == [("new_batch",)]
    # Nothing is left claimed, and installing it again once the log can be written lists it once.
    monkeypatch.undo()
    again = await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert again["installed"] == [name]
    assert station_store.ledger(world.calibration)["headset"]["files"] == [name]
    # Installed once more with the log failing again, it is listed once all the same.
    log_that_cannot_be_written(monkeypatch)
    with pytest.raises(CalibrationRefusal) as caught:
        await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert caught.value.extra["installed"] == [name] == world.service.job_status()["installed"]


async def test_an_install_of_both_parts_says_which_went_in_which_is_unlogged_and_which_was_not_installed(
    world, monkeypatch
):
    lens, position = "head_camera_intrinsics.json", "head_camera_extrinsics.json"
    unlogged = "is installed, but the calibration log was not updated"
    both = {"operator": "alex", "what": ["intrinsics", "extrinsics"]}
    # The first file's log fails: it is installed, and the second was never written.
    await solve_with(world, monkeypatch)
    log_that_cannot_be_written(monkeypatch)
    with pytest.raises(CalibrationRefusal) as caught:
        await world.service.install(both)
    assert caught.value.detail == f"{lens} {unlogged}; {position} was not installed. {BATCH_ENDED}"
    assert caught.value.extra["installed"] == [lens] and not (world.calibration / position).exists()
    monkeypatch.undo()
    # The second file's log fails: both are installed.
    await solve_with(world, monkeypatch)
    log_that_cannot_be_written(monkeypatch, sound_writes=1)
    with pytest.raises(CalibrationRefusal) as caught:
        await world.service.install(both)
    assert caught.value.status == 503
    assert caught.value.detail.startswith(f"{position} {unlogged}; {lens} was installed before that.")
    assert caught.value.extra["installed"] == [lens, position]
    assert world.service.job_status()["installed"] == [lens, position]
    assert json.loads((world.calibration / position).read_text())["pose_source"] == "openxr"


async def test_a_file_another_program_put_in_place_is_not_counted_as_this_installs(world, monkeypatch):
    await solve_with(world, monkeypatch)
    name = "head_camera_intrinsics.json"

    def beaten_to_it(directory, name, record, **options):
        # Another install's file is there when this one fails: not this solve's record.
        (Path(directory) / name).write_text(json.dumps({**record, "rms_calibrate_camera": 0.4}))
        raise OSError(28, "No space left on device", str(directory / name))

    world.calibration.mkdir(exist_ok=True)
    monkeypatch.setattr(station_store, "install", beaten_to_it)
    await refused(
        world.service.install({"operator": "alex", "what": ["intrinsics"]}),
        503,
        "the calibration could not be written",
    )
    assert world.service.job_status()["installed"] == [] and world.recorder.calls == []
    assert (world.calibration / name).is_file()


async def test_an_install_answers_with_the_solve_that_was_installed_whatever_solve_is_held_by_then(
    world, monkeypatch
):
    first = await solve_with(world, monkeypatch)
    real, entered, release = station_store.install, threading.Event(), threading.Event()

    def slow(*arguments, **options):
        entered.set()
        assert release.wait(10)
        return real(*arguments, **options)

    monkeypatch.setattr(station_store, "install", slow)
    installing = asyncio.ensure_future(
        world.service.install({"operator": "alex", "what": ["intrinsics"], "solve": first["id"]})
    )
    await until(entered.is_set)
    # Another page starts a solve before the install's write returns.
    pipeline = Pipeline(monkeypatch)
    pipeline.release.clear()
    second = await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"})
    assert second["state"] == "running" and second["id"] != first["id"]
    release.set()
    answer = await installing
    # The reply is of the solve the page installed: finished, with its result and what is installed of it.
    assert (answer["id"], answer["state"]) == (first["id"], "done")
    assert answer["installed"] == ["head_camera_intrinsics.json"] and answer["result"] == first["result"]
    assert answer["recording_batch"]["ended"] is True
    # What the service holds is the solve that is running.
    assert world.service.job_status()["id"] == second["id"]
    pipeline.release.set()
    await finished(world)


def failing_on_the_position(error: Exception):
    """An install that writes the intrinsics as the store does and fails on the position file."""
    real = station_store.install

    def install(directory, name, record, **options):
        if name == "head_camera_extrinsics.json":
            raise error
        return real(directory, name, record, **options)

    return install


@pytest.mark.parametrize(
    ("error", "status", "why"),
    [
        (
            OSError(28, "No space left on device", "/data/calibration/x"),
            503,
            "the calibration could not be written",
        ),
        (
            station_store.StationStoreError("head_camera_extrinsics.json must hold a JSON object"),
            409,
            "head_camera_extrinsics.json must hold a JSON object",
        ),
    ],
)
async def test_a_part_installed_before_the_other_failed_ends_the_batch_and_the_refusal_says_so(
    world, monkeypatch, error, status, why
):
    await solve_with(world, monkeypatch)
    monkeypatch.setattr(station_store, "install", failing_on_the_position(error))
    install = world.service.install({"operator": "alex", "what": ["intrinsics", "extrinsics"]})
    with pytest.raises(CalibrationRefusal) as caught:
        await install
    refusal = caught.value
    assert refusal.status == status and "/data" not in refusal.detail
    assert refusal.detail == f"{why}; head_camera_intrinsics.json was installed before that. {BATCH_ENDED}"
    # The intrinsics are the station's now, so the session that predates them was ended like after any install.
    assert (world.calibration / "head_camera_intrinsics.json").is_file()
    assert not (world.calibration / "head_camera_extrinsics.json").exists()
    assert world.recorder.calls == [("new_batch",)]
    batch = {"ended": True, "new_batch_needed": False, "note": BATCH_ENDED}
    assert refusal.extra == {"installed": ["head_camera_intrinsics.json"], "recording_batch": batch}
    assert world.service.job_status()["installed"] == ["head_camera_intrinsics.json"]
    # A retry that goes through writes the position alone: this job's intrinsics are installed already.
    monkeypatch.undo()
    again = await world.service.install({"operator": "alex", "what": ["extrinsics"]})
    assert again["installed"] == ["head_camera_intrinsics.json", "head_camera_extrinsics.json"]


@pytest.mark.parametrize(("state", "note"), [("recording", NEW_BATCH_NEEDED), ("no session", None)])
async def test_a_partly_failed_install_says_what_became_of_the_batch_whatever_the_recorder_is_doing(
    world, monkeypatch, state, note
):
    await solve_with(world, monkeypatch)
    if state == "recording":
        someone_elses = EpisodeInfo(SESSION, "someone-elses", 9, world.root / SESSION / "episode_9.pending")
        world.recorder.episode, world.recorder.phase = someone_elses, RecordingPhase.RECORDING
    else:
        world.recorder.open = False
    monkeypatch.setattr(station_store, "install", failing_on_the_position(OSError("disk")))
    with pytest.raises(CalibrationRefusal) as caught:
        await world.service.install({"operator": "alex", "what": ["extrinsics"]})
    said = "the calibration could not be written; head_camera_intrinsics.json was installed before that."
    assert caught.value.detail == (said if note is None else f"{said} {note}")
    assert caught.value.extra["recording_batch"]["new_batch_needed"] is (note is not None)
    assert ("new_batch",) not in world.recorder.calls


async def test_a_take_recorded_after_a_partly_failed_install_carries_the_part_that_was_installed(
    real, monkeypatch
):
    world, name = real, "head_camera_intrinsics.json"
    # A take opens the session, which holds no calibration.
    await world.service.start_recording(CAMERA_TAKE)
    kept = await world.service.stop_recording()
    before = (world.root / kept["take"]).parent
    await solve_with(world, monkeypatch)
    monkeypatch.setattr(station_store, "install", failing_on_the_position(OSError("disk")))
    with pytest.raises(CalibrationRefusal) as caught:
        await world.service.install({"operator": "alex", "what": ["intrinsics", "extrinsics"]})
    assert caught.value.extra["recording_batch"] == {"ended": True, "new_batch_needed": False, "note": BATCH_ENDED}
    # An ordinary take from the recording page, with nothing pressed in between.
    started = await handle_recording_command(page_command(world, "start_episode"), world.context)
    assert started["outcome"] == "ok", started["reason"]
    episode_id = started["snapshot"]["current_episode_id"]
    await handle_recording_command(page_command(world, "stop_episode", episode_id=episode_id), world.context)
    await world.context.coordinator.verdicts_published()
    take = kept_take(world)
    assert take.parent != before
    assert (take.parent / name).read_bytes() == (world.calibration / name).read_bytes()


async def test_one_install_at_a_time(world, monkeypatch):
    await solve_with(world, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    install = station_store.install

    def slow(*arguments, **options):
        entered.set()
        assert release.wait(10)
        return install(*arguments, **options)

    monkeypatch.setattr(station_store, "install", slow)
    first = asyncio.ensure_future(world.service.install({"operator": "alex", "what": ["intrinsics"]}))
    await until(entered.is_set)
    await refused(
        world.service.install({"operator": "alex", "what": ["extrinsics"]}),
        409,
        "this solve is already being installed",
    )
    release.set()
    assert (await first)["installed"] == ["head_camera_intrinsics.json"]


# --- a solve is installed for the camera it was made for -------------------------------------------------------


def _calibration_files(world: World) -> dict[str, bytes]:
    return {str(path): path.read_bytes() for path in sorted(world.calibration.rglob("*")) if path.is_file()}


async def test_a_solve_is_not_installed_once_another_camera_fills_its_role(world, monkeypatch):
    await solve_with(world, monkeypatch)
    before = _calibration_files(world)
    # The head role changed hands between the solve and the press of Install.
    world.roles["ego"] = REMOTE
    await refused(
        world.service.install({"operator": "alex", "what": ["intrinsics"]}),
        409,
        f"this solve is of camera '{HEAD}', and the head role is filled by '{REMOTE}' now; nothing was installed. "
        f"Solve a take of the camera now in the role, or give the role back to '{HEAD}'",
    )
    assert _calibration_files(world) == before and world.service.job_status()["installed"] == []
    # A role left with no camera is said in its own words.
    world.roles["ego"] = None
    await refused(
        world.service.install({"operator": "alex", "what": ["intrinsics"]}),
        409,
        f"this solve is of camera '{HEAD}', and the head role has no camera now; nothing was installed. Solve a "
        f"take of the camera now in the role, or give the role back to '{HEAD}'",
    )
    assert _calibration_files(world) == before
    # Given back to its camera, the same solve installs: the refusal left it free to be installed.
    world.roles["ego"] = HEAD
    job = await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    assert job["installed"] == ["head_camera_intrinsics.json"]


async def test_with_no_station_in_use_a_solve_is_held_to_the_camera_setups_roles_as_they_are_saved_now(
    world, monkeypatch
):
    world.station = None
    world.stations.registry.selected = None
    world.stored_roles = {"ego": HEAD}
    await solve_with(world, monkeypatch)
    # Saved by another page meanwhile: read again at the install, not remembered from the solve.
    world.stored_roles = {"ego": REMOTE}
    detail = await refused(world.service.install({"operator": "alex", "what": ["intrinsics"]}), 409)
    assert detail.startswith(f"this solve is of camera '{HEAD}', and the head role is filled by '{REMOTE}' now")
    assert not (world.calibration / "head_camera_intrinsics.json").exists()


async def test_nothing_is_installed_while_a_move_of_lens_files_is_not_ended(world, monkeypatch):
    await solve_with(world, monkeypatch)
    before = _calibration_files(world)
    world.half_done = "the lens files were being moved; no take is recorded until the backend has finished it"
    await refused(world.service.install({"operator": "alex", "what": ["intrinsics"]}), 409, world.half_done)
    assert _calibration_files(world) == before and world.service.job_status()["installed"] == []
    world.half_done = None
    assert (await world.service.install({"operator": "alex", "what": ["intrinsics"]}))["installed"]


async def test_the_roles_are_held_for_as_long_as_an_install_writes_its_files(world, monkeypatch):
    await solve_with(world, monkeypatch)
    install, seen = station_store.install, []

    def watched(*arguments, **options):
        seen.append(world.roles_are_held)
        return install(*arguments, **options)

    monkeypatch.setattr(station_store, "install", watched)
    await world.service.install({"operator": "alex", "what": ["intrinsics", "extrinsics"]})
    # Held while each file went in, and let go once they were written.
    assert seen == [True, True] and world.roles_are_held is False


async def test_an_install_asked_for_during_a_change_of_roles_waits_for_it_and_is_then_refused(
    world, monkeypatch, tmp_path
):
    async def rotate() -> None:
        return None

    # The real station service in place of the stand-in: its lock is what the install and the change share.
    stations = StationService(
        StationStore(tmp_path / "state" / "stations.json"),
        session_adapter(
            offered_cameras=lambda: None,
            change_blocked=lambda: None,
            show_label=lambda label: None,
            rotate_batch=rotate,
            renamed=lambda previous, name: None,
        ),
        "Deployment",
        calibration_dir=lambda: world.calibration,
    )
    station = await stations.add({"name": "Bench A", "camera_roles": {"ego": HEAD, "wrist_left": LEFT}})
    await stations.select(station.station_id)
    world.service._stations = stations
    await solve_with(world, monkeypatch)
    # Each camera's lens under its role, so that exchanging the two moves both files.
    world.calibration.mkdir(exist_ok=True)
    for name, camera in (("head_camera_intrinsics.json", HEAD), ("left_wrist_camera_intrinsics.json", LEFT)):
        (world.calibration / name).write_text(json.dumps({"camera": camera, "lens_of": camera}))
    entered, release = threading.Event(), threading.Event()
    finish = calibration_moves._finish

    def slow(*arguments, **options):
        entered.set()
        assert release.wait(10)
        return finish(*arguments, **options)

    monkeypatch.setattr(calibration_moves, "_finish", slow)
    exchanged = {"camera_roles": {"ego": LEFT, "wrist_left": HEAD}}
    change = asyncio.ensure_future(stations.update(station.station_id, exchanged))
    await until(entered.is_set)
    # The move is between its journal and its renames: an install asked for now waits for the whole change.
    install = asyncio.ensure_future(world.service.install({"operator": "alex", "what": ["intrinsics"]}))
    await asyncio.sleep(0.1)
    assert not install.done()
    release.set()
    await change
    await refused(
        install,
        409,
        f"this solve is of camera '{HEAD}', and the head role is filled by '{LEFT}' now; nothing was installed. "
        f"Solve a take of the camera now in the role, or give the role back to '{HEAD}'",
    )
    # Each role holds the lens of the camera now in it, as the move left it: the solve replaced neither.
    lenses = {
        name: json.loads((world.calibration / name).read_text())
        for name in ("head_camera_intrinsics.json", "left_wrist_camera_intrinsics.json")
    }
    assert lenses == {
        "head_camera_intrinsics.json": {"camera": LEFT, "lens_of": LEFT},
        "left_wrist_camera_intrinsics.json": {"camera": HEAD, "lens_of": HEAD},
    }
    assert stations.half_done is None


# --- the overview ---------------------------------------------------------------------------------------------


async def test_the_overview_shows_what_is_installed_which_cameras_are_live_and_what_is_in_progress(world):
    world.install("head_camera_intrinsics.json", {**good_record(), "camera": "cam_a"})
    world.install(
        "head_camera_extrinsics.json",
        {"best_method": "PARK", "methods": {"PARK": {"board_position_std_norm_m": 0.0029}}},
    )
    world.install(
        "wrist_calibration_offsets.json", {"n_samples": 40, "calibrated_at": "2026-03-04T11:00:00+00:00"}
    )
    world.install("left_wrist_camera_intrinsics.json", ["not", "an", "object"])
    world.show(HEAD, board_picture())
    overview = await world.service.overview({"take": "session/episode_4", "installed": False})
    files = {row["name"]: row for row in overview["files"]}
    assert list(files) == list(station_store.CALIBRATION_FILES)
    assert files["head_camera_intrinsics.json"] == {
        "name": "head_camera_intrinsics.json",
        "present": True,
        "readable": True,
        "calibrated_at": "2026-03-04T10:20:30+00:00",
        # The camera its solve stamped it with, to be seen beside the camera that fills the role now.
        "camera": "cam_a",
        "quality": {"rms_px": 0.21},
    }
    assert "camera" not in files["head_camera_extrinsics.json"]
    # A position and offsets that do not say which tracking made them are listed with why they are not built
    # on; a lens is a lens whoever solved it, and is never asked.
    assert files["head_camera_extrinsics.json"]["problem"] == NO_POSE_SOURCE.format(
        name="head_camera_extrinsics.json"
    )
    assert files["wrist_calibration_offsets.json"]["problem"] == NO_POSE_SOURCE.format(
        name="wrist_calibration_offsets.json"
    )
    assert "problem" not in files["head_camera_intrinsics.json"]
    assert "problem" not in files["left_wrist_camera_intrinsics.json"]
    # Each file's headline figure, in the names and units the solve's own result uses.
    assert files["head_camera_extrinsics.json"]["quality"] == {"position_spread_mm": pytest.approx(2.9)}
    assert files["wrist_calibration_offsets.json"]["quality"] == {"n_samples": 40}
    assert files["left_wrist_camera_intrinsics.json"] == {
        "name": "left_wrist_camera_intrinsics.json",
        "present": True,
        "readable": False,
    }
    assert files["right_wrist_camera_intrinsics.json"] == {
        "name": "right_wrist_camera_intrinsics.json",
        "present": False,
    }
    said_of_every_camera = {
        "default_model": "pinhole",
        "rectified": False,
        "rectification_waits": False,
        # The head camera's file was solved for another camera, which is said of the file; no size is held
        # against it. No other role has a readable lens file.
        "picture_notes": {"lens": None, "position": None},
    }
    assert overview["cameras"] == [
        {
            "role": "ego",
            "camera": HEAD,
            "live": True,
            # The capture server delivers it: nothing joins a video room to see it.
            "video_room": False,
            "intrinsics_file": "head_camera_intrinsics.json",
            **said_of_every_camera,
        },
        {
            "role": "wrist_left",
            "camera": LEFT,
            "live": False,
            "video_room": False,
            "intrinsics_file": "left_wrist_camera_intrinsics.json",
            **said_of_every_camera,
        },
        {
            "role": "wrist_right",
            "camera": None,
            "live": False,
            "video_room": False,
            "intrinsics_file": "right_wrist_camera_intrinsics.json",
            **said_of_every_camera,
        },
    ]
    # A camera that reaches the backend through the LiveKit room is said to: the live check joins the room for it.
    world.over_livekit = {LEFT}
    assert [camera["video_room"] for camera in (await world.service.overview(None))["cameras"]] == [
        False,
        True,
        False,
    ]
    world.over_livekit = set()
    assert (
        overview["ledger"] == {} and overview["recording"] is None and overview["camera_job"] == {"state": "idle"}
    )
    assert overview["glove_session"] == {"take": "session/episode_4", "installed": False}
    # A backend that was given no report of the camera streams has nothing to note of the run.
    assert overview["rectification"] == {"restart_needed": False, "streams_reported": False, "notes": []}
    assert overview["last_camera_take"] is None
    # Files this project's tools wrote say so, and are listed without a problem.
    world.install("head_camera_extrinsics.json", POSITION)
    world.install("wrist_calibration_offsets.json", {"n_samples": 40, "pose_source": "openxr"})
    files = {row["name"]: row for row in (await world.service.overview(None))["files"]}
    assert "problem" not in files["head_camera_extrinsics.json"]
    assert "problem" not in files["wrist_calibration_offsets.json"]
    # Once a take is recording the overview carries it, so a reopened dialog resumes.
    await world.service.start_recording(CAMERA_TAKE)
    overview = await world.service.overview(None)
    assert overview["recording"]["phase"] == "recording" and overview["glove_session"] is None
    json.dumps(overview)


async def test_a_ledger_edited_by_hand_is_shown_as_far_as_it_has_the_expected_shape(world):
    world.calibration.mkdir()
    (world.calibration / station_store.LEDGER_NAME).write_text(
        '{"headset": {"date": "2026-03-04", "at": NaN, "operator": 7, "note": "by hand",'
        ' "files": ["head_camera_intrinsics.json", NaN, {"x": Infinity}]},'
        ' "wrist": {"date": "2026-03-03", "files": "all"}, "stray": [1, NaN]}'
    )
    overview = await world.service.overview(None)
    assert overview["ledger"] == {
        "headset": {"date": "2026-03-04", "files": ["head_camera_intrinsics.json"]},
        "wrist": {"date": "2026-03-03", "files": []},
    }
    # Nothing in it can make the reply impossible to send.
    json.dumps(overview, allow_nan=False)


def _picture_notes(overview: dict, role: str = "ego") -> dict:
    return next(camera for camera in overview["cameras"] if camera["role"] == role)["picture_notes"]


async def test_the_overview_says_before_a_take_when_a_camera_sends_another_size_than_its_lens_file_was_solved_at(
    world,
):
    nothing = {"lens": None, "position": None}
    world.install("head_camera_intrinsics.json", {**good_record(), "camera": HEAD})
    world.install("left_wrist_camera_intrinsics.json", {**good_record(), "camera": LEFT})
    # The size the files were solved at: nothing to say.
    assert _picture_notes(await world.service.overview(None)) == nothing
    # The camera was started in another picture mode.
    world.sizes[HEAD], world.sizes[LEFT] = (1280, 960), (320, 240)
    overview = await world.service.overview(None)
    assert _picture_notes(overview) == {
        "lens": (
            "head_camera_intrinsics.json was solved on a 640x480 picture, and this camera now sends 1280x960. "
            "A solve from this take replaces it with one for the new size: if the size changed by mistake, set "
            "the camera's picture mode back before recording"
        ),
        "position": (
            "head_camera_intrinsics.json is for a 640x480 picture, and this camera now sends 1280x960, so the "
            "camera's position cannot be solved against it. Solve the lens as well, or set the camera's picture "
            "mode back before recording"
        ),
    }
    # A wrist camera has a lens to solve and no position.
    wrist = _picture_notes(overview, "wrist_left")
    assert wrist["position"] is None
    assert wrist["lens"].startswith("left_wrist_camera_intrinsics.json was solved on a 640x480 picture, and this")
    # A role with no camera, and one with no lens file, have nothing to hold a size against.
    assert _picture_notes(overview, "wrist_right") == nothing
    # The note only tells: the take still starts.
    world.show(HEAD, board_picture())
    assert (await world.service.start_recording({**CAMERA_TAKE, "mode": "intrinsic"}))["phase"] == "recording"


@pytest.mark.parametrize("case", ["size unknown", "another camera's file", "unreadable file", "no file"])
async def test_a_size_is_held_against_a_lens_file_only_when_both_are_known_and_the_file_is_this_cameras(
    world, case
):
    world.sizes[HEAD] = (1280, 960)
    if case == "size unknown":
        world.install("head_camera_intrinsics.json", {**good_record(), "camera": HEAD})
        del world.sizes[HEAD]
    elif case == "another camera's file":
        # Replaced whatever its size: that is said of the file, not of the picture.
        world.install("head_camera_intrinsics.json", {**good_record(), "camera": "cam_a"})
    elif case == "unreadable file":
        world.install("head_camera_intrinsics.json", {"K": "not a matrix"})
    assert _picture_notes(await world.service.overview(None)) == {"lens": None, "position": None}


async def test_a_corrected_cameras_picture_is_not_held_against_its_lens_files_size(tmp_path):
    # The published picture has the size its rectification gave it; that case has its own words on the page.
    for streams in (StreamsState(cameras={HEAD: corrected_stream()}), UnreadStreams(problem="unreadable")):
        (tmp_path / type(streams).__name__).mkdir()
        made = World(tmp_path / type(streams).__name__, streams=streams)
        made.install("head_camera_intrinsics.json", {**good_record(), "camera": HEAD})
        made.sizes[HEAD] = (1280, 960)
        assert _picture_notes(await made.service.overview(None)) == {"lens": None, "position": None}


async def test_values_a_hand_left_in_the_calibration_files_never_make_the_overview_impossible_to_send(world):
    half = "\ud800"
    # A whole number too large for a float, a length that overflows once it is millimetres, and text holding
    # half of a surrogate pair, which JSON carries and UTF-8 does not.
    world.install("head_camera_intrinsics.json", {**good_record(), "rms_calibrate_camera": 10**400})
    spread = {"best_method": "PARK", "methods": {"PARK": {"board_position_std_norm_m": 1e306}}}
    world.install("head_camera_extrinsics.json", {**spread, "calibrated_at": half, "camera": half})
    by_hand = {
        half: {"date": "2026-03-04"},
        "headset": {
            "date": "2026-03-04",
            "at": half,
            "operator": half,
            "files": ["head_camera_intrinsics.json", half, "notes.txt"],
        },
    }
    (world.calibration / station_store.LEDGER_NAME).write_text(json.dumps(by_hand))
    overview = await world.service.overview(None)
    # Built as the route builds it: encoded as UTF-8, with no number JSON cannot carry.
    assert reply(overview).status_code == 200
    files = {row["name"]: row for row in overview["files"]}
    assert files["head_camera_intrinsics.json"]["readable"] is True
    assert "quality" not in files["head_camera_intrinsics.json"]
    position = files["head_camera_extrinsics.json"]
    assert position["readable"] is True and "quality" not in position and "camera" not in position
    assert position.get("calibrated_at") != half
    assert list(overview["ledger"]) == ["headset"]
    assert overview["ledger"]["headset"]["files"] == ["head_camera_intrinsics.json"]
    assert half not in overview["ledger"]["headset"].values()
    # Nor do they make it impossible to say whether a saved rectification waits for a restart.
    assert overview["rectification"] == {"restart_needed": False, "streams_reported": False, "notes": []}


def test_what_a_file_says_reaches_the_page_only_as_far_as_a_reply_can_carry_it():
    half = "\ud800"
    assert sendable("alex") and sendable("") and not sendable(half) and not sendable(f"alex{half}")
    assert not sendable(7) and not sendable(None) and not sendable(["alex"])
    described = {
        "name": "head_camera_extrinsics.json",
        "present": True,
        "readable": True,
        "calibrated_at": half,
        "board_position_std_norm_m": 1e306,
    }
    # Whatever the store passes on, the row holds no date that cannot be sent and no infinite figure.
    assert calibration_service._file_row(described, camera=half) == {
        "name": "head_camera_extrinsics.json",
        "present": True,
        "readable": True,
    }
    by_hand = {
        half: {"date": "2026-03-04"},
        "stray": ["2026-03-04"],
        "headset": {
            "date": "2026-03-04",
            "at": half,
            "operator": 7,
            "files": ["head_camera_intrinsics.json", half],
        },
        "wrist": {"date": "2026-03-03", "operator": "alex", "files": "all"},
    }
    assert calibration_service._ledger_rows(by_hand) == {
        "headset": {"date": "2026-03-04", "files": ["head_camera_intrinsics.json"]},
        "wrist": {"date": "2026-03-03", "operator": "alex", "files": []},
    }
    # The files an install left unchanged are passed on by name, and only names of the entry's own files.
    lens = "head_camera_intrinsics.json"
    noted = {"headset": {"files": [lens], "unchanged": [lens, half]}}
    assert calibration_service._ledger_rows(noted)["headset"]["unchanged"] == [lens]
    for nothing in ("all", [], ["head_camera_extrinsics.json"], [half]):
        noted["headset"]["unchanged"] = nothing
        assert "unchanged" not in calibration_service._ledger_rows(noted)["headset"]


async def test_a_calibration_file_replaced_while_the_overview_reads_it_is_listed_without_its_camera(
    world, monkeypatch
):
    world.install("head_camera_intrinsics.json", {**good_record(), "camera": HEAD})
    listed = station_store.installed

    def then_damaged(directory):
        rows = listed(directory)
        # Between the store's read and the service's own read of the stamp.
        (world.calibration / "head_camera_intrinsics.json").write_text("{not json")
        return rows

    monkeypatch.setattr(station_store, "installed", then_damaged)
    files = {row["name"]: row for row in (await world.service.overview(None))["files"]}
    assert files["head_camera_intrinsics.json"]["readable"] is True
    assert "camera" not in files["head_camera_intrinsics.json"]


async def test_a_number_json_cannot_carry_in_a_solve_does_not_break_the_replies_that_carry_it(world, monkeypatch):
    done = await solve_with(world, monkeypatch, spread_m=float("nan"))
    position = done["result"]["extrinsics"]
    assert position["position_spread_mm"] is None and position["pnp_rms_px"] == 0.4
    json.dumps(done, allow_nan=False)
    json.dumps(await world.service.overview(None), allow_nan=False)


async def test_with_no_station_in_use_the_stored_operator_settings_say_which_camera_fills_a_role(world, tmp_path):
    world.stations.registry.selected = None
    assert world.service.camera_for("ego") is None
    world.stored_roles = {"ego": LEFT, "wrist_left": None, "wrist_right": None}
    overview = await world.service.overview(None)
    assert [camera["camera"] for camera in overview["cameras"]] == [LEFT, None, None]
    assert world.service.camera_for("ego") == LEFT and world.service.calibration_dir() == world.calibration
    # The settings file is read through the store; one that cannot be read assigns nothing.
    store = OperatorSettingsStore(tmp_path / "operator_settings.json")
    assert stored_camera_roles(store) == {"ego": None, "wrist_left": None, "wrist_right": None}
    store.path.write_text(json.dumps({"camera_roles": {"ego": "cam_a"}}))
    assert stored_camera_roles(store)["ego"] == "cam_a"
    store.path.write_text("{broken")
    assert stored_camera_roles(store) == {}


# --- the lens model ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("camera_type", "default"), [("sensing_gmsl", "fisheye"), ("oak_d", "pinhole"), (None, "pinhole")]
)
async def test_a_request_that_names_no_lens_model_gets_the_one_the_stations_camera_type_needs(
    world, monkeypatch, camera_type, default
):
    pipeline = Pipeline(monkeypatch)
    world.station.camera_type = camera_type
    overview = await world.service.overview(None)
    assert [camera["default_model"] for camera in overview["cameras"]] == [default] * 3
    # The take says which model it was started for, so a reopened tool carries on with it.
    for unnamed in ({}, {"model": None}):
        started = await world.service.start_recording({**CAMERA_TAKE, **unnamed})
        assert started["model"] == default
        world.episode(f"{SESSION}/episode_{world.recorder.started}")
        assert (await world.service.stop_recording())["model"] == default
    job = await world.service.start_solve(SOLVE)
    assert job["model"] == default
    assert (await finished(world))["model"] == default and pipeline.calls[-1]["model"] == default


@pytest.mark.parametrize("named", ["pinhole", "fisheye"])
async def test_a_lens_model_that_is_named_is_the_one_recorded_for_and_solved(world, monkeypatch, named):
    pipeline = Pipeline(monkeypatch)
    # Whatever the camera type would have chosen.
    world.station.camera_type = "sensing_gmsl" if named == "pinhole" else "oak_d"
    started = await world.service.start_recording({**CAMERA_TAKE, "model": named})
    assert started["model"] == named
    world.episode(f"{SESSION}/episode_1")
    await world.service.stop_recording()
    assert (await world.service.overview(None))["last_camera_take"]["model"] == named
    assert (await world.service.start_solve({**SOLVE, "model": named}))["model"] == named
    await finished(world)
    assert pipeline.calls[-1]["model"] == named


async def test_a_take_or_a_solve_of_the_position_alone_has_no_lens_model(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    world.install("head_camera_intrinsics.json", good_record())
    world.station.camera_type = "sensing_gmsl"
    # Named or not: no lens is solved, so none is said and the solve is told none.
    started = await world.service.start_recording({**CAMERA_TAKE, "mode": "extrinsic", "model": "fisheye"})
    assert started["model"] is None
    world.episode(f"{SESSION}/episode_1")
    await world.service.stop_recording()
    job = await world.service.start_solve({**SOLVE, "mode": "extrinsic", "model": "fisheye"})
    assert job["model"] is None
    await finished(world)
    assert "model" not in pipeline.calls[-1]
    # Nor has the glove tool's take.
    world.calibrate_headset()
    assert (await world.service.start_recording(GLOVE_TAKE))["model"] is None


async def test_with_no_station_in_use_the_stored_operator_settings_name_the_camera_type(world, tmp_path):
    world.stations.registry.selected = None
    assert world.service.default_model() == "pinhole"
    world.stored_camera_type = "sensing_gmsl"
    overview = await world.service.overview(None)
    assert overview["cameras"][0]["default_model"] == "fisheye" and world.service.default_model() == "fisheye"
    # The settings file is read through the store; one that names no type, or cannot be read, names none.
    store = OperatorSettingsStore(tmp_path / "operator_settings.json")
    assert calibration_service.stored_camera_type(store) is None
    store.path.write_text(json.dumps({"camera_type": "oak_d"}))
    assert calibration_service.stored_camera_type(store) == "oak_d"
    store.path.write_text("{broken")
    assert calibration_service.stored_camera_type(store) is None


# --- video the bridge corrects ----------------------------------------------------------------------------------


def corrected_stream(record: dict | None = None) -> CameraStream:
    """The head camera's stream as the launcher reports it when it corrects it: published at the corrected size."""
    applied = launcher_applied(record or good_record(), (640, 480), SMALL_CHOICE)
    return CameraStream(HEAD, "head", "ego", (640, 480), 1, (640, 480), applied)


def applied_at(size_wh: tuple[int, int]) -> dict:
    """What a take's session records of a head camera corrected to a picture of ``size_wh``."""
    return launcher_applied(good_record(), (640, 480), {**SMALL_CHOICE, "output_size_wh": list(size_wh)})


def published_stream(source=(1280, 960), divisor: int = 2) -> CameraStream:
    """The head camera's stream as the launcher reports it when it publishes it as received, divided."""
    published = (source[0] // divisor, source[1] // divisor)
    return CameraStream(HEAD, "head", "ego", source, divisor, published, None)


def recorded_corrected(world: World, take: str, applied: dict | str) -> None:
    """Have a take's session say its head camera video was recorded corrected."""
    record = applied if isinstance(applied, str) else json.dumps({"version": 1, "cameras": {HEAD: applied}})
    (world.root / take).parent.joinpath("rectification.json").write_text(record)


@pytest.fixture
async def correcting(tmp_path):
    """A station whose head camera's video the bridge corrects in this run."""
    made = World(tmp_path, streams=StreamsState(cameras={HEAD: corrected_stream()}))
    yield made
    await made.service.aclose()


async def test_the_lens_of_a_camera_whose_video_is_being_corrected_is_not_calibrated(correcting, monkeypatch):
    world, pipeline = correcting, Pipeline(monkeypatch)
    world.install("head_camera_intrinsics.json", good_record())
    overview = await world.service.overview(None)
    assert [camera["rectified"] for camera in overview["cameras"]] == [True, False, False]
    # Neither recorded for nor solved, whichever take is named: one recorded before the run is refused too.
    world.episode(f"{SESSION}/episode_1")
    for mode in ("both", "intrinsic"):
        await refused(world.service.start_recording({**CAMERA_TAKE, "mode": mode}), 409, RECTIFIED_NOW)
        solve = {**SOLVE, "mode": mode, "take": f"{SESSION}/episode_1"}
        await refused(world.service.start_solve(solve), 409, RECTIFIED_NOW)
    assert world.recorder.calls == [] and pipeline.calls == []
    assert world.service.job_status() == {"state": "idle"}
    assert "start the capture stack without rectification to calibrate its lens" in RECTIFIED_NOW
    # A camera the bridge leaves alone is calibrated as ever, and so is the position of the corrected one.
    wrist = {**CAMERA_TAKE, "role": "wrist_left", "mode": "intrinsic"}
    assert (await world.service.start_recording(wrist))["phase"] == "recording"
    await world.service.cancel_recording()
    assert (await world.service.start_recording({**CAMERA_TAKE, "mode": "extrinsic"}))["phase"] == "recording"


@pytest.fixture
async def unknown(tmp_path):
    """A station whose launcher named a report of the camera streams that could not be read."""
    unread = UnreadStreams(path=tmp_path / "streams_state.json", problem="streams_state.json is not valid JSON")
    made = World(tmp_path, streams=unread)
    yield made
    await made.service.aclose()


async def test_a_run_whose_report_could_not_be_read_calibrates_no_lens_and_never_says_it_corrects_nothing(
    unknown, monkeypatch
):
    world, pipeline = unknown, Pipeline(monkeypatch)
    world.install("head_camera_intrinsics.json", good_record())
    write_plan(world.calibration, {"ego": {"enabled": True, **SMALL_CHOICE}})
    overview = await world.service.overview(None)
    # Not false, as if it were known: null, with the note that says why and what to do.
    assert [camera["rectified"] for camera in overview["cameras"]] == [None, None, None]
    assert [camera["rectification_waits"] for camera in overview["cameras"]] == [False, False, False]
    assert overview["rectification"] == {
        "restart_needed": False,
        "streams_reported": False,
        "notes": [STREAMS_UNREAD_NOTE],
    }
    # Taken for uncorrected, a camera the bridge does correct would have a lens solved from corrected video:
    # neither recorded for nor solved, whichever take is named.
    world.episode(f"{SESSION}/episode_1")
    for mode in ("both", "intrinsic"):
        await refused(world.service.start_recording({**CAMERA_TAKE, "mode": mode}), 409, RECTIFIED_UNKNOWN)
        solve = {**SOLVE, "mode": mode, "take": f"{SESSION}/episode_1"}
        await refused(world.service.start_solve(solve), 409, RECTIFIED_UNKNOWN)
    assert world.recorder.calls == [] and pipeline.calls == []
    assert RECTIFIED_UNKNOWN == (
        "whether this camera's video is being corrected is not known, because the launcher's report of the camera "
        "streams could not be read; start the capture stack again to calibrate its lens"
    )
    # The position of a take that exists is solved through the camera that take's own record describes.
    position_only = {**SOLVE, "mode": "extrinsic", "take": f"{SESSION}/episode_1"}
    assert (await world.service.start_solve(position_only))["state"] == "running"
    await finished(world)
    assert pipeline.calls[-1]["installed_intrinsics"].dist.any()
    recorded_corrected(world, f"{SESSION}/episode_1", applied_at((64, 48)))
    assert (await world.service.start_solve(position_only))["state"] == "running"
    await finished(world)
    assert not pipeline.calls[-1]["installed_intrinsics"].dist.any()


def run_files(tmp_path: Path, world_dir: Path, lens: dict | None = None) -> tuple[StreamsState, SessionFiles]:
    """A run that corrects the head camera from the lens file ``lens`` (the station's usual one when none is
    given), and the files its sessions carry, written beside the launcher's file."""
    run = tmp_path / "run"
    run.mkdir()
    state = StreamsState(cameras={HEAD: corrected_stream(lens)}, path=run / "streams_state.json")
    return state, SessionFiles(state, lambda: world_dir)


async def test_a_take_in_a_corrected_run_is_held_in_the_tools_words_while_a_session_file_cannot_be_had(
    tmp_path, monkeypatch
):
    state, files = run_files(tmp_path, tmp_path / "calibration")
    world = World(tmp_path, streams=state, session_files=files)
    position_take = {**CAMERA_TAKE, "mode": "extrinsic"}
    # The lens the run's correction was built from is not installed: the session could not carry it.
    world.install("head_camera_intrinsics.json", {**good_record(), "calibrated_at": "2026-03-05T09:00:00+00:00"})
    await refused(
        world.service.start_recording(position_take),
        409,
        LENS_CHANGED.format(name="head_camera_intrinsics.json"),
    )
    # Asked before the recorder is: its own refusal of the session names the directory of the missing file.
    assert world.recorder.calls == [] and world.task() == ("Pour water.", "left hand")
    # With the lens the launcher read, the copies are written and the take starts.
    world.install("head_camera_intrinsics.json", good_record())
    assert (await world.service.start_recording(position_take))["phase"] == "recording"
    await world.service.cancel_recording()
    assert sorted(path.name for path in state.path.parent.iterdir()) == [
        "session_head_camera_intrinsics.json",
        "session_head_camera_lens_intrinsics.json",
        "session_rectification.json",
    ]
    # A copy that went away and cannot be written again holds the next take, in words that name no directory.
    (state.path.parent / "session_rectification.json").unlink()

    def full_disk(path, data):
        raise OSError(28, "No space left on device", str(path))

    monkeypatch.setattr("egocap_web.streams_state.write_json", full_disk)
    calls = len(world.recorder.calls)
    said = await refused(world.service.start_recording(position_take), 409, SESSION_FILE_MISSING)
    assert str(tmp_path) not in said and len(world.recorder.calls) == calls
    monkeypatch.undo()
    assert (await world.service.start_recording(position_take))["phase"] == "recording"
    await world.service.aclose()


async def test_a_take_recorded_corrected_is_refused_a_lens_solve(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    take = f"{SESSION}/episode_1"
    world.episode(take)
    recorded_corrected(world, take, corrected_stream().rectification)
    # This run corrects nothing; the take's own session says what was done to its pictures.
    for mode in ("both", "intrinsic"):
        await refused(
            world.service.start_solve({**SOLVE, "mode": mode, "take": take}), 409, TAKE_RECORDED_CORRECTED
        )
    # A record that cannot be read is never taken for video recorded as received.
    recorded_corrected(world, take, "{not json")
    for mode in ("both", "extrinsic"):
        await refused(world.service.start_solve({**SOLVE, "mode": mode, "take": take}), 409, RECORD_UNREADABLE)
    assert pipeline.calls == [] and world.service.job_status() == {"state": "idle"}
    # A session that lists only other cameras leaves this one's lens to be solved.
    recorded_corrected(world, take, json.dumps({"version": 1, "cameras": {LEFT: {"rectified": True}}}))
    assert (await world.service.start_solve({**SOLVE, "take": take}))["state"] == "running"
    await finished(world)


async def test_the_position_of_a_camera_is_solved_through_the_camera_as_the_take_saw_it(world, monkeypatch):
    pipeline = Pipeline(monkeypatch)
    take = f"{SESSION}/episode_1"
    world.episode(take)
    position_only = {**SOLVE, "mode": "extrinsic", "take": take}
    # Recorded as received: against the installed lens.
    world.install("head_camera_intrinsics.json", good_record())
    await world.service.start_solve(position_only)
    await finished(world)
    lens = pipeline.calls[-1]["installed_intrinsics"]
    assert lens.model == "pinhole" and lens.dist.tolist() == [-0.3, 0.1, 0.0, 0.0, -0.02]
    # Recorded corrected: against the ideal pinhole camera the take's session describes, whatever is installed.
    applied = applied_at((64, 48))
    recorded_corrected(world, take, applied)
    world.install("head_camera_intrinsics.json", {**good_record(), "camera": "cam_a"})
    await world.service.start_solve(position_only)
    done = await finished(world)
    seen = pipeline.calls[-1]["installed_intrinsics"]
    assert seen.model == "pinhole" and not seen.dist.any() and seen.K.tolist() == applied["K"]
    assert seen.image_size_wh == (64, 48) and done["model"] is None
    # A record of another picture than the take's video is said as that: nothing installed is at fault, and
    # calibrating the intrinsics again would not cure it.
    recorded_corrected(world, take, applied_at((640, 480)))
    said = await refused(world.service.start_solve(position_only), 409)
    assert said == (
        "this take's rectification.json says its corrected picture is 640x480, and its video is 64x48: the "
        "record is not of this video"
    )
    recorded_corrected(world, take, applied)
    # The lens file takes no part then, and need not be there.
    world.calibration.joinpath("head_camera_intrinsics.json").unlink()
    assert (await world.service.start_solve(position_only))["state"] == "running"
    await finished(world)
    # A record that lists the camera and describes none cannot be looked through.
    recorded_corrected(world, take, {"rectified": True})
    said = await refused(world.service.start_solve(position_only), 409)
    assert (
        said == "this take's video was recorded corrected, and rectification.json: K must be a finite 3x3 matrix"
    )


async def test_the_glove_guide_looks_through_the_corrected_camera_while_the_video_is_corrected(
    correcting, monkeypatch
):
    world = correcting
    world.calibrate_headset()
    world.show(HEAD, board_picture())
    world.track()
    built = []
    real = HandViewGuide

    def noted(intrinsics, *arguments, **options):
        built.append(intrinsics)
        return real(intrinsics, *arguments, **options)

    monkeypatch.setattr(calibration_service, "HandViewGuide", noted)
    assert (await world.service.start_recording(GLOVE_TAKE))["phase"] == "recording"
    applied = world.service._streams.camera(HEAD).rectification
    # The live picture is the corrected one, which the lens's own numbers do not fit.
    assert len(built) == 1 and built[0].K.tolist() == applied["K"] and not built[0].dist.any()


async def test_a_run_whose_record_of_its_rectification_describes_no_camera_holds_the_glove_take(tmp_path):
    broken = CameraStream(HEAD, "head", "ego", (640, 480), 1, (640, 480), {"rectified": True})
    world = World(tmp_path, streams=StreamsState(cameras={HEAD: broken}))
    world.calibrate_headset()
    said = await refused(world.service.start_recording(GLOVE_TAKE), 409)
    assert said == (
        "this camera's video is being corrected, and rectification.json: K must be a finite 3x3 matrix"
    )
    assert world.recorder.calls == []
    await world.service.aclose()


@pytest.mark.parametrize(
    ("stream", "stamped", "said"),
    [
        (
            published_stream(),
            {"divisor": 2, "source_size_wh": [1280, 960]},
            "Stream: solved on the 1280x960 picture the camera bridge receives, divided by 2; the calibration "
            "records that for rectification.",
        ),
        (
            published_stream((640, 480), 1),
            {"divisor": 1, "source_size_wh": [640, 480]},
            "Stream: solved on the 640x480 picture the camera bridge receives, divided by 1; the calibration "
            "records that for rectification.",
        ),
        # A take recorded while the stream was published another way is not declared against this run's.
        (
            published_stream((1920, 1080), 2),
            None,
            "Stream: the take's 640x480 picture is not the 1920x1080 picture the camera bridge receives divided "
            "by 2, so the calibration records no stream; rectification will take it only for a picture of its "
            "own size.",
        ),
        # The launcher did not report this camera, or reported neither number: nothing is known to declare.
        (None, None, None),
        (CameraStream(HEAD, "head", "ego", None, None, None, None), None, None),
    ],
)
async def test_a_solved_lens_is_stamped_with_its_stream_so_rectification_scales_it_by_a_declared_number(
    tmp_path, monkeypatch, stream, stamped, said
):
    world = World(tmp_path, streams=StreamsState(cameras={} if stream is None else {HEAD: stream}))
    done = await solve_with(world, monkeypatch)
    log = done["result"]["log"]
    assert [line for line in log if line.startswith("Stream:")] == ([] if said is None else [said])
    await world.service.install({"operator": "alex", "what": ["intrinsics"]})
    installed = json.loads((world.calibration / "head_camera_intrinsics.json").read_text())
    assert installed.get("stream") == stamped
    # The stamp is what the launcher reads the divisor from when it plans the correction.
    intrinsics = calibration_service.load_intrinsics(world.calibration / "head_camera_intrinsics.json")
    assert declared_divisor(intrinsics) == (stamped["divisor"] if stamped else 1)
    await world.service.aclose()


async def test_a_solve_of_the_position_alone_stamps_nothing(tmp_path, monkeypatch):
    world = World(tmp_path, streams=StreamsState(cameras={HEAD: published_stream()}))
    world.install("head_camera_intrinsics.json", good_record())
    pipeline = Pipeline(monkeypatch)

    def position_only(work_dir):
        whole = solved(work_dir)
        grade = grade_calibration(None, whole.extrinsics)
        return CameraCalibrationResult(HEAD, "extrinsic", None, whole.extrinsics, grade, whole.picks, whole.log)

    pipeline.outcome = position_only
    world.episode(f"{SESSION}/episode_1")
    await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1", "mode": "extrinsic"})
    done = await finished(world)
    assert done["state"] == "done" and not [line for line in done["result"]["log"] if line.startswith("Stream:")]
    await world.service.aclose()


async def waiting(world: World) -> tuple[bool, list[bool]]:
    """Whether the overview says a saved rectification waits for a restart: for the station, then by camera."""
    overview = await world.service.overview(None)
    return overview["rectification"]["restart_needed"], [row["rectification_waits"] for row in overview["cameras"]]


async def test_the_overview_says_which_cameras_saved_rectification_waits_for_the_capture_stack_to_start_again(
    tmp_path,
):
    # The launcher bridges the head camera and publishes it as received; the left wrist camera is read directly.
    world = World(tmp_path, streams=StreamsState(cameras={HEAD: published_stream((640, 480), 1)}))
    assert await waiting(world) == (False, [False, False, False])
    world.install("head_camera_intrinsics.json", good_record())
    world.install("left_wrist_camera_intrinsics.json", good_record())
    write_plan(world.calibration, {"ego": {"enabled": True, **SMALL_CHOICE}})
    # Saved for the bridged camera, and this run corrects nothing: the next start applies it.
    assert await waiting(world) == (True, [True, False, False])
    write_plan(world.calibration, {"ego": {"enabled": False, **SMALL_CHOICE}})
    assert await waiting(world) == (False, [False, False, False])
    # A correction saved for a camera the launcher does not bridge is applied by no start.
    write_plan(world.calibration, {"wrist_left": {"enabled": True, **SMALL_CHOICE}})
    assert await waiting(world) == (False, [False, False, False])
    await world.service.aclose()


async def test_without_the_launchers_report_the_overview_says_no_rectification_waits(world):
    world.install("head_camera_intrinsics.json", good_record())
    write_plan(world.calibration, {"ego": {"enabled": True, **SMALL_CHOICE}})
    # What this run applies is not known, so nothing is said to wait for its next start.
    assert await waiting(world) == (False, [False, False, False])


async def test_a_run_that_applies_what_is_saved_waits_for_nothing(correcting):
    world = correcting
    world.install("head_camera_intrinsics.json", good_record())
    world.install("left_wrist_camera_intrinsics.json", good_record())
    write_plan(world.calibration, {"ego": {"enabled": True, **SMALL_CHOICE}})
    assert await waiting(world) == (False, [False, False, False])
    # A change saved for another camera says nothing of the corrected one: its correction is applied as saved.
    write_plan(
        world.calibration,
        {"ego": {"enabled": True, **SMALL_CHOICE}, "wrist_left": {"enabled": True, **SMALL_CHOICE}},
    )
    assert await waiting(world) == (False, [False, False, False])
    # A calibration installed since is not the one the run's table was built from.
    world.install("head_camera_intrinsics.json", good_record(dist_coeffs=[-0.31, 0.1, 0.0, 0.0, -0.02]))
    assert await waiting(world) == (True, [True, False, False])


# --- which solve and which take the page means ------------------------------------------------------------------


async def test_the_overview_names_the_camera_take_kept_last_whatever_was_recorded_after_it(world):
    assert (await world.service.overview(None))["last_camera_take"] is None
    wrist = {**CAMERA_TAKE, "role": "wrist_left", "mode": "intrinsic", "model": "fisheye"}
    await world.service.start_recording(wrist)
    await world.service.stop_recording()
    kept = {"take": f"{SESSION}/episode_1", "role": "wrist_left", "mode": "intrinsic", "model": "fisheye"}
    assert (await world.service.overview(None))["last_camera_take"] == kept
    # A glove take kept afterwards is the recording the overview shows, and the camera take stays named.
    world.calibrate_headset()
    await world.service.start_recording(GLOVE_TAKE)
    await world.service.stop_recording()
    overview = await world.service.overview(None)
    assert overview["recording"]["tool"] == "glove" and overview["recording"]["take"] == f"{SESSION}/episode_2"
    assert overview["last_camera_take"] == kept
    # A camera take that was not kept names nothing new; the next one kept does.
    await world.service.start_recording(CAMERA_TAKE)
    await world.service.cancel_recording()
    assert (await world.service.overview(None))["last_camera_take"] == kept
    await world.service.start_recording({**CAMERA_TAKE, "mode": "extrinsic"})
    await world.service.stop_recording()
    assert (await world.service.overview(None))["last_camera_take"] == {
        "take": f"{SESSION}/episode_4",
        "role": "ego",
        "mode": "extrinsic",
        "model": None,
    }
    json.dumps(overview)


async def test_an_install_and_a_picked_frame_are_asked_of_the_solve_the_page_names(world, monkeypatch):
    first = await solve_with(world, monkeypatch)
    assert len(first["id"]) == 16 and world.service.job_status()["id"] == first["id"]
    frame = await world.service.pick_image("0", first["id"])
    # A page that names no solve means whichever the backend holds.
    assert await world.service.pick_image("0") == frame
    second = await solve_with(world, monkeypatch)
    assert second["id"] != first["id"]
    # The page still shows the first solve's figures: neither its frames nor its install are the second's.
    await refused(world.service.pick_image("0", first["id"]), 409, ANOTHER_SOLVE)
    stale = {"operator": "alex", "what": ["intrinsics"], "solve": first["id"]}
    await refused(world.service.install(stale), 409, ANOTHER_SOLVE)
    assert not list(world.calibration.glob("*.json")) and world.service.job_status()["installed"] == []
    # Named rightly, or not at all, the solve that is held is installed.
    job = await world.service.install({**stale, "solve": second["id"]})
    assert job["installed"] == ["head_camera_intrinsics.json"] and job["id"] == second["id"]
    assert (await world.service.install({"operator": "alex", "what": ["intrinsics"]}))["installed"]
    assert await world.service.pick_image("1", second["id"])


async def test_a_solve_named_while_another_is_running_is_another_solve_and_with_none_held_there_is_none(
    world, monkeypatch
):
    # With no solve at all there is none to be another: the answers are the ones a page without ids gets.
    await refused(world.service.pick_image("0", "0" * 16), 404, "no such picked frame")
    named = {"operator": "alex", "what": ["intrinsics"], "solve": "0" * 16}
    await refused(world.service.install(named), 409, "there is no finished solve to install")
    first = await solve_with(world, monkeypatch)
    pipeline = Pipeline(monkeypatch)
    pipeline.release.clear()
    running = await world.service.start_solve({**SOLVE, "take": f"{SESSION}/episode_1"})
    assert running["state"] == "running" and running["id"] != first["id"]
    await refused(world.service.install({**named, "solve": first["id"]}), 409, ANOTHER_SOLVE)
    await refused(world.service.pick_image("0", first["id"]), 409, ANOTHER_SOLVE)
    pipeline.release.set()
    await finished(world)


# --- one operator rule ------------------------------------------------------------------------------------------


def test_the_ledger_and_the_takes_spell_every_name_the_stores_rule_accepts_the_same_way():
    """The recording controls' rule is the recorder's own and is not changed here; the store's rule accepts
    only names both spell alike."""
    accepted = 0
    # Every character on its own and between letters, and a few names of more than one kind.
    names = [form.format(chr(point)) for point in range(0x110000) for form in ("{}", "a{}b")]
    names += [" \x1fa ", "a\x85", "Alex Kim", "  Alex \t Kim\n", "alex\u00a0kim", "alex\u2028kim", "a" * 128]
    for name in names:
        stored = station_store.operator_name(name)
        if stored is not None:
            accepted += 1
            assert normalize_operator(name) == stored, repr(name)
    assert accepted > 1_000_000
    # What the store refuses is refused for the install, never recorded under another spelling.
    for refused_name in ("", "   ", "\x01", "al\x00ex", "alex\ud800", "a" * 129, None, 7, ["alex"]):
        assert station_store.operator_name(refused_name) is None


@pytest.mark.parametrize(
    ("typed", "detail"),
    [
        ("", NO_OPERATOR),
        ("   ", NO_OPERATOR),
        (None, NO_OPERATOR),
        (7, NO_OPERATOR),
        # Given, and not a name the ledger would keep as the takes carry it.
        ("al\x00ex", UNKEPT_OPERATOR),
        ("\x01", UNKEPT_OPERATOR),
        ("alex\ud800", UNKEPT_OPERATOR),
        ("a" * 129, UNKEPT_OPERATOR),
    ],
)
async def test_a_headset_install_names_its_operator_by_the_stores_rule_or_installs_nothing(
    world, monkeypatch, typed, detail
):
    await solve_with(world, monkeypatch)
    await refused(world.service.install({"operator": typed, "what": ["intrinsics"]}), 400, detail)
    assert not list(world.calibration.glob("*.json"))
    assert (
        "128 characters" in UNKEPT_OPERATOR
        and NO_OPERATOR == "enter an operator name before installing a calibration"
    )


async def test_a_name_of_the_longest_length_the_takes_carry_is_kept_whole_in_the_ledger(world, monkeypatch):
    await solve_with(world, monkeypatch)
    name = "a" * 100 + " " + "b" * 27
    await world.service.install({"operator": name, "what": ["intrinsics"]})
    assert station_store.ledger(world.calibration)["headset"]["operator"] == normalize_operator(name)
    assert len(normalize_operator(name)) == station_store.MAX_OPERATOR_LENGTH


def test_a_controllers_dot_on_a_shrunk_picture_sits_where_the_shrinking_put_its_pixel():
    # A resample keeps the picture's corner in place, so pixel 47 of the full picture lies at 23.25 of one
    # half as large; scaling the pixel alone would put the dot at 23.5 and draw it a pixel off.
    hands = {
        "left": {"in_view": True, "pixel": [47.0, 47.0]},
        "right": {"in_view": False, "pixel": [9000.0, 9000.0]},
    }
    shown = calibration_service._with_controller_dots(np.zeros((80, 80, 3), np.uint8), {"hands": hands}, 0.5)
    rows, columns = np.nonzero(shown.any(axis=2))
    assert (rows.min() + rows.max()) / 2 == 23
    assert (columns.min() + columns.max()) / 2 == 23
