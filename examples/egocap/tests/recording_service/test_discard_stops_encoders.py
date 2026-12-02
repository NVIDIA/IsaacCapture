# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A take whose data is being removed never waits on its video encoder, and a take that is kept still does.

The camera here is written through the real FFmpeg pipe writer, with a real child process standing in for
FFmpeg: a small script, placed on PATH under that name, that ends when its input ends, exits abnormally, or
traps SIGTERM and never ends by itself. What is asserted about an encoder is asserted of the process table.
Only an encoder that survives a kill is stood in by a wrapper, since no real process does that on demand.
"""

import contextlib
import os
import queue
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import egocap.recording.episode_store as store_module
import egocap.recording.video_writer_backends as writer_module
from egocap.recording.episode_store import EpisodeStore
from recording_service import (
    Disposition,
    FieldSpec,
    NumericSample,
    NumericSourceSpec,
    PixelFormat,
    QcConfig,
    RecordingPhase,
    RecordingService,
    ServiceConfig,
    StateError,
    VideoSample,
    VideoSourceSpec,
)
from recording_service.recording_service import ENCODER_STILL_RUNNING

TRACKER = NumericSourceSpec("tracker", (FieldSpec("pose", "float64", (4, 4)),))
#: Encoded by an FFmpeg process, which the stand-in below replaces.
CAMERA = VideoSourceSpec("cam", 64, 48, 30.0, "ffmpeg_h264", False)
SECOND_CAMERA = VideoSourceSpec("cam_b", 64, 48, 30.0, "ffmpeg_h264", False)

#: The stand-in for FFmpeg. ``STANDIN_ENCODER`` chooses how it ends: "polite" reads its input to the end and
#: exits 0; "abnormal" does the same and exits 3; "trap" ignores SIGTERM, reads its input to the end and then
#: waits for ever, so only a kill ends it. It names its own process id in a file once it is set up.
_STANDIN = """#!{python}
import os, signal, sys

mode = os.environ.get("STANDIN_ENCODER", "polite")
if mode == "trap":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
ready = os.path.join(os.environ["STANDIN_ENCODER_READY"], str(os.getpid()))
open(ready, "w").close()
while sys.stdin.buffer.read(1 << 20):
    pass
if mode == "trap":
    while True:
        signal.pause()
sys.exit(3 if mode == "abnormal" else 0)
"""


class Encoders:
    """The stand-in encoder processes a test started, by the files they leave once they are set up."""

    def __init__(self, ready: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self._ready = ready
        self._monkeypatch = monkeypatch

    def end_as(self, mode: str) -> None:
        """Choose how encoders started from now on end."""
        self._monkeypatch.setenv("STANDIN_ENCODER", mode)

    def started(self, count: int = 1) -> list[int]:
        """The process ids of the encoders started so far, once ``count`` of them are set up."""
        deadline = time.monotonic() + 10.0
        while len(found := sorted(int(entry.name) for entry in self._ready.iterdir())) < count:
            assert time.monotonic() < deadline, f"{count} stand-in encoders did not start"
            time.sleep(0.01)
        return found


def gone(pid: int) -> bool:
    """Whether no process has this id: it ended and was reaped, so the process table holds nothing of it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


@pytest.fixture(autouse=True)
def no_writer_outlives_its_test(monkeypatch):
    """End every FFmpeg pipe writer a test left running, so a failed test cannot keep pytest from exiting.

    The writer's thread is not a daemon and waits for frames for ever, and its stand-in encoder can be one that
    never ends. A test that fails before it released its writer would leave both behind. Each writer made
    during the test is noted, and whatever is still running afterwards is killed and joined here.
    """
    made = []
    start = writer_module.FFmpegPipeBackend._start

    def noted(self):
        """Start the writer as it is, and remember it."""
        made.append(self)
        start(self)

    monkeypatch.setattr(writer_module.FFmpegPipeBackend, "_start", noted)
    yield
    for writer in made:
        proc, thread, waiting = writer._proc, writer._thread, writer._queue
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10.0)
        if waiting is not None:
            with contextlib.suppress(queue.Full):
                waiting.put_nowait(None)
        if thread is not None:
            thread.join(timeout=10.0)


@pytest.fixture
def encoders(tmp_path, monkeypatch) -> Encoders:
    """Put the stand-in on PATH as ``ffmpeg`` and shorten the waits of stopping an encoder."""
    bin_dir, ready = tmp_path / "bin", tmp_path / "ready"
    bin_dir.mkdir()
    ready.mkdir()
    script = bin_dir / "ffmpeg"
    script.write_text(_STANDIN.format(python=sys.executable))
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("STANDIN_ENCODER_READY", str(ready))
    monkeypatch.setenv("STANDIN_ENCODER", "polite")
    for wait in ("_ABANDON_STEP_TIMEOUT_S", "_PROC_WAIT_TIMEOUT_S", "_FORCE_STOP_TERMINATE_TIMEOUT_S"):
        monkeypatch.setattr(writer_module, wait, 0.5)
    return Encoders(ready, monkeypatch)


def config(root: Path, *cameras: VideoSourceSpec) -> ServiceConfig:
    """A service over the tracker and the given cameras (one by default), with no capture checks."""
    cameras = cameras or (CAMERA,)
    qc = QcConfig(required_sources=("tracker", *(camera.name for camera in cameras)), capture=None)
    return ServiceConfig(root, (TRACKER,), cameras, qc=qc, close_deadline_seconds=3.0)


async def recording(service: RecordingService, encoders: Encoders):
    """Start a take and give it a few rows and frames; returns the take and its encoder's process id."""
    before = set(encoders.started(0))
    episode = await service.start_episode("t", "op")
    for i in range(5):
        at = 100.0 + i / 30.0
        service.submit_sample(episode.episode_id, NumericSample("tracker", at, at, {"pose": np.eye(4)}))
        frame = np.full((48, 64, 3), i, dtype=np.uint8)
        service.submit_sample(episode.episode_id, VideoSample("cam", frame, PixelFormat.BGR8, at, at))
    (pid,) = set(encoders.started(len(before) + 1)) - before
    return episode, pid


def files(root: Path) -> list[str]:
    """Every file and directory under ``root`` by relative path, the session's lock left out."""
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.name != "session.lock")


async def next_take_starts_at_once(service: RecordingService, encoders: Encoders) -> None:
    """The recorder is idle with nothing waiting, and a take starts and is discarded like any other."""
    assert service.snapshot().phase is RecordingPhase.IDLE and service.pending_episodes() == ()
    encoders.end_as("polite")
    episode, pid = await recording(service, encoders)
    assert service.snapshot().phase is RecordingPhase.RECORDING
    assert (await service.discard_episode(episode.episode_id)).disposition is Disposition.DISCARDED
    assert gone(pid)


@pytest.mark.parametrize("ends", ["polite", "abnormal", "trap"])
async def test_a_take_discarded_while_recording_is_removed_however_its_encoder_ends(tmp_path, own, encoders, ends):
    """The operator's discard removes the take: an encoder that exits badly is over, and one that will not end
    is killed. What is left under the session is what a discard with a well-behaved encoder leaves."""
    left = {}
    for mode in ("polite", ends):
        service = own(RecordingService(config(tmp_path / mode)))
        session = await service.open_session()
        encoders.end_as(mode)
        episode, pid = await recording(service, encoders)
        result = await service.discard_episode(episode.episode_id)
        assert result.disposition is Disposition.DISCARDED and result.issues == ()
        assert gone(pid), f"the {mode} encoder is still in the process table"
        assert not episode.pending_path.exists()
        left[mode] = files(session.session_path)
        await next_take_starts_at_once(service, encoders)
        assert (await service.close()).released
    assert left[ends] == left["polite"] and not any("episode_0.pending" in name for name in left[ends])


@pytest.mark.parametrize("ends", ["abnormal", "trap"])
async def test_a_take_that_was_to_be_kept_stays_with_its_data_and_a_discard_then_removes_it(
    tmp_path, own, encoders, ends
):
    """Stop means keep. An encoder that did not finish the file leaves it in doubt, so the take is retained
    with its data and cannot be recovered, exactly as before. Only the operator's discard of it stops caring
    how the encoder ended."""
    service = own(RecordingService(config(tmp_path / "out")))
    session = await service.open_session()
    encoders.end_as(ends)
    episode, pid = await recording(service, encoders)
    kept = await service.stop_episode(episode.episode_id)
    assert kept.disposition is Disposition.RECOVERY_REQUIRED
    assert any("encoder release unconfirmed" in issue for issue in kept.issues)
    assert not any(ENCODER_STILL_RUNNING in issue for issue in kept.issues)
    assert episode.pending_path.is_dir() and not (session.session_path / "episode_0").exists()
    # Not made easier to recover: its completeness is unknown.
    with pytest.raises(StateError, match="WRITING"):
        await service.recover_episode(episode.episode_id)
    with pytest.raises(StateError, match="RECOVERY_REQUIRED"):
        await service.start_episode("next", "op")
    discarded = await service.discard_pending(episode.episode_id)
    assert discarded.disposition is Disposition.DISCARDED
    assert gone(pid) and not episode.pending_path.exists()
    await next_take_starts_at_once(service, encoders)


async def test_a_take_that_was_to_be_kept_holds_the_session_at_close_until_it_is_discarded(
    tmp_path, own, encoders
):
    """Closing does not force the encoder of a take whose data is kept: the lock stays with the recorder."""
    cfg = config(tmp_path / "out")
    service = own(RecordingService(cfg), may_stay_open=True)
    session = await service.open_session()
    encoders.end_as("abnormal")
    episode, _pid = await recording(service, encoders)
    assert (await service.stop_episode(episode.episode_id)).disposition is Disposition.RECOVERY_REQUIRED
    closed = await service.close()
    assert not closed.released and closed.unfinished_episode_ids == (episode.episode_id,)
    with pytest.raises(StateError, match="another recorder"):
        await RecordingService(cfg).open_session(session.session_id)


async def test_a_take_that_fails_to_start_stops_the_encoders_it_started_and_has_a_result(
    tmp_path, own, encoders, monkeypatch
):
    """One camera's encoder runs and will not end by itself; the next camera's does not open. Nothing of the
    take is kept, so the first encoder is killed at once, the take waits to be discarded with a result that
    says it failed to start, and the discard is an ordinary one."""
    real_create, pids = store_module.create_video_writer, []

    def second_camera_fails(*args, **kwargs):
        if pids:
            raise OSError("second camera failed")
        writer = real_create(*args, **kwargs)
        pids.append(writer.encoder_pid)
        return writer

    monkeypatch.setattr(store_module, "create_video_writer", second_camera_fails)
    service = own(RecordingService(config(tmp_path / "out", CAMERA, SECOND_CAMERA)))
    await service.open_session()
    encoders.end_as("trap")
    before = service.snapshot().last_result
    with pytest.raises(RuntimeError, match="second camera failed$"):
        await service.start_episode("t", "op")
    # Whether it was killed or ended at the terminate before it had set up to ignore it: it is gone.
    (pid,) = pids
    assert gone(pid), "the encoder of the take that failed to start is still in the process table"
    snapshot = service.snapshot()
    (pending,) = service.pending_episodes()
    assert snapshot.phase is RecordingPhase.RECOVERY_REQUIRED
    assert [issue.partition(":")[0] for issue in pending.issues][0] == "start failed"
    # Stopped, and confirmed: the note says nothing of a release in doubt or of an encoder left running.
    assert not any("encoder release" in issue or ENCODER_STILL_RUNNING in issue for issue in pending.issues)
    # The failed start is the last result: whoever shows one no longer shows the take before it.
    result = snapshot.last_result
    assert before is None and result is not None
    assert (result.episode_id, result.disposition) == (pending.episode_id, Disposition.RECOVERY_REQUIRED)
    assert (await service.discard_pending(pending.episode_id)).disposition is Disposition.DISCARDED
    assert not pending.pending_path.exists()
    monkeypatch.setattr(store_module, "create_video_writer", real_create)
    encoders.end_as("polite")
    assert service.snapshot().phase is RecordingPhase.IDLE and service.pending_episodes() == ()
    episode = await service.start_episode("next", "op")
    assert (await service.discard_episode(episode.episode_id)).disposition is Disposition.DISCARDED
    assert all(gone(started) for started in encoders.started(0))


class SurvivesTheKill:
    """A real writer whose encoder is still there after a kill, until the test says it is gone."""

    still_running = True

    def __init__(self, writer) -> None:
        self._writer = writer

    def write(self, frame) -> None:
        """Pass a frame on to the real writer."""
        self._writer.write(frame)

    def release(self) -> None:
        """Finish the file with the real writer."""
        self._writer.release()

    def abandon(self) -> bool:
        """Report the encoder as still running while the test says so; otherwise stop the real one."""
        return False if SurvivesTheKill.still_running else self._writer.abandon()


async def test_only_an_encoder_that_survives_a_kill_keeps_the_take_and_its_note_says_so(
    tmp_path, own, encoders, monkeypatch
):
    """The one case nothing can be done about: the data stays, the note names it, the session stays locked,
    and a discard that finds the encoder gone at last removes the take."""
    real_create = store_module.create_video_writer
    monkeypatch.setattr(store_module, "create_video_writer", lambda *a, **k: SurvivesTheKill(real_create(*a, **k)))
    monkeypatch.setattr(SurvivesTheKill, "still_running", True)
    cfg = config(tmp_path / "out")
    service = own(RecordingService(cfg))
    await service.open_session()
    episode, pid = await recording(service, encoders)
    # The discard of the take being recorded, and then a discard of the take that waits: both find it running.
    for discard in (service.discard_episode, service.discard_pending):
        result = await discard(episode.episode_id)
        assert result.disposition is Disposition.RECOVERY_REQUIRED and result.issues == (ENCODER_STILL_RUNNING,)
        assert episode.pending_path.is_dir() and not gone(pid)
    (pending,) = service.pending_episodes()
    assert pending.issues[0] == ENCODER_STILL_RUNNING
    assert service._unreleased() == [episode.episode_id]
    monkeypatch.setattr(SurvivesTheKill, "still_running", False)
    assert (await service.discard_pending(episode.episode_id)).disposition is Disposition.DISCARDED
    assert gone(pid) and not episode.pending_path.exists()
    await next_take_starts_at_once(service, encoders)


async def test_a_failed_start_with_an_encoder_that_survives_a_kill_says_so_in_its_note(
    tmp_path, own, encoders, monkeypatch
):
    """The same case reached from a start that failed: the take's note carries both facts."""
    real_create, opened = store_module.create_video_writer, []

    def second_camera_fails(*args, **kwargs):
        if opened:
            raise OSError("second camera failed")
        opened.append(SurvivesTheKill(real_create(*args, **kwargs)))
        return opened[-1]

    monkeypatch.setattr(store_module, "create_video_writer", second_camera_fails)
    monkeypatch.setattr(SurvivesTheKill, "still_running", True)
    service = own(RecordingService(config(tmp_path / "out", CAMERA, SECOND_CAMERA)))
    await service.open_session()
    with pytest.raises(RuntimeError, match="could not be stopped"):
        await service.start_episode("t", "op")
    (pending,) = service.pending_episodes()
    assert pending.issues[0].startswith("start failed") and pending.issues[0].endswith(ENCODER_STILL_RUNNING)
    assert pending.issues[0].count(ENCODER_STILL_RUNNING) == 1
    monkeypatch.setattr(SurvivesTheKill, "still_running", False)
    assert (await service.discard_pending(pending.episode_id)).disposition is Disposition.DISCARDED


async def test_a_call_that_cannot_stop_the_encoders_confirms_nothing(tmp_path, own, encoders, monkeypatch):
    """When the call that stops the encoders itself fails, nothing was confirmed and the data is kept."""
    service = own(RecordingService(config(tmp_path / "out")))
    await service.open_session()
    episode, pid = await recording(service, encoders)
    real_abandon = EpisodeStore.abandon

    def fails(self):
        raise OSError("storage thread failed")

    monkeypatch.setattr(EpisodeStore, "abandon", fails)
    result = await service.discard_episode(episode.episode_id)
    assert result.disposition is Disposition.RECOVERY_REQUIRED and result.issues == (ENCODER_STILL_RUNNING,)
    assert episode.pending_path.is_dir() and not gone(pid)
    monkeypatch.setattr(EpisodeStore, "abandon", real_abandon)
    assert (await service.discard_pending(episode.episode_id)).disposition is Disposition.DISCARDED
    assert gone(pid)
