# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""No reply to a recording command carries what a lower layer raised, a directory, or a recorder state name.

The coordinator and the recording service word their refusals for the log. Each kind is given here as they
write it, with ids and directories in it, and the sentence the operator reads must hold none of that.
"""

from __future__ import annotations

import errno
import logging

import pytest

from egocap_web.livekit_recording import own_start_refusal
from egocap_web.recording_command import (
    _REFUSED,
    RECORDER_REFUSALS,
    RecordingContext,
    _public_refusal,
    handle_recording_command,
    parse_recording_command,
    refusal_sentence,
)
from egocap_web.recording_session import CoordinatorBusyError, TakeHeld
from recording_service import ConfigurationError, StateError
from tests.backend.qc_takes import make_coordinator

TOKEN = "<test-token>"
WAITING = "A take is waiting to be recovered or discarded. Resolve it, or start a new batch, before recording."
BUSY = "Another recording command is still running; try again in a moment."
SHUTTING_DOWN = "The recorder is shutting down; no recording command is accepted."
NOT_RECORDED = "That take is not the one being recorded."
STILL_WRITING = "The take is still being written; try again in a moment."
EPISODE = "session_20261126-101500_ab12cd/episode_3"

REFUSALS = [
    (CoordinatorBusyError("recording session is closing"), SHUTTING_DOWN),
    (StateError("service is closing or closed; no new lifecycle commands are accepted"), SHUTTING_DOWN),
    (CoordinatorBusyError("discarding_pending already in progress"), BUSY),
    (CoordinatorBusyError("new_batch already in progress"), BUSY),
    (StateError(f"episode {EPISODE!r} already has a stop in progress"), BUSY),
    (
        CoordinatorBusyError("recording session failed; use New batch before recording again"),
        "The recording session failed; use New batch before recording again.",
    ),
    (
        CoordinatorBusyError("a recording session (failed) already exists; close it before opening a new one"),
        "The recording session did not close; use New batch before recording again.",
    ),
    (
        CoordinatorBusyError(f"previous session did not fully release: {EPISODE}: work did not settle"),
        "The previous session did not close; restart the backend before recording again.",
    ),
    (CoordinatorBusyError("a previous take's ingress has not yet settled"), STILL_WRITING),
    (CoordinatorBusyError("ingress did not settle (conversion work still unresolved)"), STILL_WRITING),
    (CoordinatorBusyError("ingress did not settle yet"), STILL_WRITING),
    # What the room connection raised is not the backend's own sentence: it stays in the log.
    (
        CoordinatorBusyError("LiveKit video is not ready: [Errno 111] Connect call failed ('192.0.2.9', 7880)"),
        "LiveKit video is not ready; see the backend log.",
    ),
    (CoordinatorBusyError("LiveKit video is not ready"), "LiveKit video is not ready; see the backend log."),
    (
        CoordinatorBusyError("start was superseded while storage was opening"),
        "Capture stopped being ready while the take was starting; try again.",
    ),
    (
        CoordinatorBusyError("start was superseded before activation"),
        "Capture stopped being ready while the take was starting; try again.",
    ),
    (CoordinatorBusyError("no matching active episode"), NOT_RECORDED),
    (StateError(f"no active episode {EPISODE!r}"), NOT_RECORDED),
    (
        CoordinatorBusyError("finish or discard the take being recorded first"),
        "Finish or discard the take being recorded first.",
    ),
    (CoordinatorBusyError("an episode is active"), "Stop or discard the take being recorded first."),
    (StateError("cannot start an episode while RECOVERY_REQUIRED"), WAITING),
    (StateError(f"episode {EPISODE!r} needs recovery; use recover_episode or discard_pending"), WAITING),
    (StateError(f"unresolved pending episodes: [{EPISODE!r}]"), WAITING),
    (
        StateError("unreadable episode manifests must be resolved first: ['episode_2.json: Expecting value']"),
        "This session holds a take record that cannot be read; start a new batch to record.",
    ),
    (
        StateError("cannot start an episode while FINALIZING"),
        "A take is still being started, recorded or finished.",
    ),
    (StateError("cannot stop while STOPPING"), "That take is not being recorded any more."),
    (StateError("cannot discard while FINALIZING"), "That take is not being recorded any more."),
    (CoordinatorBusyError("no open recording session"), "No recording session is open."),
    (StateError("no open session"), "No recording session is open."),
    (
        StateError("session has no frozen source declarations; start a new session to record"),
        "This session cannot record; start a new batch.",
    ),
    (
        StateError("session 'session_20261126-101500_ab12cd' is owned by another recorder"),
        "That session is open in another recorder.",
    ),
    (
        ConfigurationError(
            "required calibration asset 'head.json' not found at /srv/station/calibration/head.json"
        ),
        "A calibration file this station requires is missing or changed; see the backend log.",
    ),
    (
        ConfigurationError("quality-check configuration is invalid; see backend logs"),
        "The quality-check configuration is invalid; see the backend log.",
    ),
    (
        ConfigurationError(
            "quarantine location is a link: it must be a plain directory on the same file system as the recordings"
        ),
        "The quarantine folder in the recording output is a link, so a take marked bad could not be set aside. "
        "Make it a plain folder on the recordings disk.",
    ),
    (
        ConfigurationError(
            "quarantine location is not a directory: it must be a plain directory on the same file system as the "
            "recordings"
        ),
        "The quarantine folder in the recording output is a file, not a folder, so a take marked bad could not be "
        "set aside. Make it a plain folder on the recordings disk.",
    ),
    (
        ConfigurationError(
            "quarantine location is on another file system: it must be a plain directory on the same file system "
            "as the recordings"
        ),
        "The quarantine folder in the recording output is on another disk than the recordings, so a take marked "
        "bad could not be set aside. Make it a plain folder on the recordings disk.",
    ),
    # Anything nobody wrote a sentence for gets the fixed one for its kind.
    (
        StateError("something new about /srv/recordings/session_x while SEALED"),
        "The recorder refused the command; see the backend log.",
    ),
    (
        CoordinatorBusyError("something else entirely: [Errno 5] /srv/x"),
        "The recorder refused the command; see the backend log.",
    ),
    (
        ConfigurationError("camera resolution (3072000 bytes/decoded frame) cannot fit even one queued frame"),
        "The recording configuration is not valid; see the backend log.",
    ),
    (
        ConfigurationError("capture QC: pose stream source 'manus_glove' must be a required source"),
        "The recording configuration is not valid; see the backend log.",
    ),
]

#: Recorder state names and other marks of text that was not written for an operator.
_NOT_FOR_AN_OPERATOR = (
    "RECOVERY_REQUIRED",
    "FINALIZING",
    "STOPPING",
    "SEALED",
    "WRITING",
    "Errno",
    "/srv",
    "session_2026",
    "episode_",
    "discarding_pending",
    "new_batch",
    "ingress",
    "lifecycle",
)


@pytest.mark.parametrize(("raised", "sentence"), REFUSALS, ids=[str(raised)[:48] for raised, _ in REFUSALS])
def test_each_refusal_is_said_in_a_sentence_written_for_the_operator(raised, sentence):
    said = _public_refusal(raised)
    assert said == sentence
    assert not any(mark in said for mark in _NOT_FOR_AN_OPERATOR)


async def test_backend_code_that_records_takes_of_its_own_is_refused_in_the_same_sentences(tmp_path):
    """The calibration tools start, stop and discard takes through the coordinator, not through a command."""
    root = tmp_path / "out"
    coordinator = make_coordinator(root)
    otherwise = "the take could not be started; see the backend log"
    # A refusal on purpose is the sentence a command is answered with, whichever of the three raised it.
    assert {type(raised) for raised, _ in REFUSALS} == set(RECORDER_REFUSALS)
    for raised, sentence in REFUSALS:
        assert refusal_sentence(coordinator, raised, otherwise) == sentence
    # Anything else is a failure: the recordings disk is named when it is the cause, and only then.
    full = OSError(errno.ENOSPC, "No space left on device", str(root / "session" / "episode_0.pending"))
    assert refusal_sentence(coordinator, full, otherwise) == STORAGE[0][1]
    elsewhere = OSError(errno.ENOSPC, "No space left on device", "/srv/elsewhere/file")
    assert refusal_sentence(coordinator, elsewhere, otherwise) == otherwise
    assert refusal_sentence(coordinator, RuntimeError("/srv/session went away"), otherwise) == otherwise
    await coordinator.close()


def _command(context: RecordingContext, action: str, **payload):
    return parse_recording_command(
        {
            "request_id": "r",
            "action": action,
            "payload": {"batch_id": context.batch_id, **payload},
            "operator_token": "alex",
            "control_token": TOKEN,
        }
    )


@pytest.mark.parametrize(
    ("action", "payload"),
    [
        ("start_episode", {}),
        ("stop_episode", {"episode_id": EPISODE}),
        ("discard_episode", {"episode_id": EPISODE}),
        ("new_batch", {}),
    ],
)
@pytest.mark.parametrize(("raised", "sentence"), REFUSALS[:6] + REFUSALS[18:21] + REFUSALS[-4:])
async def test_a_command_the_coordinator_or_the_service_refuses_is_answered_with_that_sentence_and_logged(
    tmp_path, monkeypatch, caplog, action, payload, raised, sentence
):
    coordinator = make_coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)

    async def refuse(*_args, **_kwargs):
        raise raised

    monkeypatch.setattr(coordinator, action, refuse)
    with caplog.at_level(logging.WARNING, logger="egocap_web.recording_command"):
        reply = await handle_recording_command(_command(context, action, **payload), context)
    assert (reply["outcome"], reply["reason"]) == ("rejected", sentence)
    # What was raised is in the log for whoever has to find the cause.
    assert str(raised) in caplog.text
    await coordinator.close()


async def test_a_start_while_capture_is_not_ready_is_answered_with_the_readiness_reason_the_page_already_shows(
    tmp_path,
):
    coordinator = make_coordinator(tmp_path / "out", readiness_check=lambda: (False, "capture is not running"))
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    reply = await handle_recording_command(_command(context, "start_episode"), context)
    assert (reply["outcome"], reply["reason"]) == ("rejected", "capture is not running")
    assert reply["snapshot"]["not_ready_reason"] == "capture is not running"
    assert not (tmp_path / "out").exists()  # refused before any storage was opened
    await coordinator.close()


async def test_a_take_held_before_anything_was_opened_is_refused_in_the_sentence_it_was_held_with(tmp_path):
    coordinator = make_coordinator(tmp_path / "out")
    try:
        looked_up = "the glove calibration for Alex is being looked up; record again in a moment"
        # Held by readiness or by the operator's gate, a take is refused in a sentence written for the operator.
        assert _public_refusal(TakeHeld(looked_up)) == looked_up
        assert refusal_sentence(coordinator, TakeHeld(looked_up), "the take could not be started") == looked_up
        # The same words raised as any other refusal are the recorder's own text, and stay in the log.
        assert _public_refusal(CoordinatorBusyError(looked_up)) == _REFUSED
    finally:
        await coordinator.close(final=True)


async def test_a_start_refused_without_a_reason_still_gets_a_sentence(tmp_path):
    coordinator = make_coordinator(tmp_path / "out", readiness_check=lambda: (False, None))
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    reply = await handle_recording_command(_command(context, "start_episode"), context)
    assert (reply["outcome"], reply["reason"]) == ("rejected", "required sources are not ready")
    await coordinator.close()


# --- a LiveKit start that is refused says why, when the backend's own LiveKit code wrote the reason ---

LIVEKIT_REASONS = [
    "wrist_left: the LiveKit track was lost before recording started",
    "wrist_left: the first frame carries no capture time, so it cannot be recorded (the bridge publishes none "
    "while time sync is not up)",
    "head-cam.2: frames are 1280x720, expected 1920x1080",
    "a LiveKit stream sent no frame before the recording could start",
    "joining the LiveKit room took longer than 10 s",
    "the publisher did not answer clock-sync requests, so its frame times cannot be placed",
    "the publisher's clock mapping jumped before the take started",
    "the clock mapping is uncertain by 3.21 ms, over the 2.00 ms budget (EGOCAP_LIVEKIT_SYNC_BUDGET_MS)",
    "joining the video room",
    "reconnecting to the video room",
    "the video room could not be joined; see the backend log",
    "wrist_left: its sender is not publishing it",
    "head-cam.2: no frame for 3 s",
    "head-cam.2: the camera was republished since the network check; run it again",
]


@pytest.mark.parametrize("reason", LIVEKIT_REASONS)
def test_a_livekit_reason_the_backend_wrote_is_passed_on(reason):
    assert own_start_refusal(reason) == reason
    said = _public_refusal(CoordinatorBusyError(f"LiveKit video is not ready: {reason}"))
    assert said == f"LiveKit video is not ready: {reason}."
    # Only as far as the backend wrote it: whatever follows is dropped.
    longer = _public_refusal(CoordinatorBusyError(f"LiveKit video is not ready: {reason}; and [Errno 5] /srv/x"))
    assert longer == said


@pytest.mark.parametrize(
    "reason",
    [
        "[Errno 111] Connect call failed",
        "ConnectError: engine: signal failure: ws connect",
        "wrist left: the LiveKit track was lost before recording started",
        "the LiveKit track was lost before recording started",
        "../x: the LiveKit track was lost before recording started",
        "Joining the LiveKit room took longer than 10 s",
        "",
    ],
)
def test_any_other_livekit_reason_stays_in_the_log(reason):
    assert own_start_refusal(reason) is None
    said = _public_refusal(CoordinatorBusyError(f"LiveKit video is not ready: {reason}"))
    assert said == "LiveKit video is not ready; see the backend log."


async def test_the_sentences_the_livekit_source_refuses_a_start_with_are_the_ones_passed_on():
    """The start refusals are read off the source itself, so a sentence added there and not here fails."""
    import inspect

    from egocap_web import livekit_recording

    source = inspect.getsource(livekit_recording.LiveKitRecordingSource)
    raised = [line for line in source.splitlines() if "raise RuntimeError(" in line and "problem" not in line]
    # Three per stream, the first-frame timeout, the join timeout, the standing source's own sentence, and the
    # two of the check that a camera's track is the one the network check measured (lost, republished).
    assert len(raised) == 8
    # The standing source says one of five more: joining, reconnecting, cannot join, not published, silent.
    assert len(livekit_recording._START_REFUSALS) == len(LIVEKIT_REASONS) == 14


# --- a recordings disk that refuses a write is named, from the error number ---------------------------

STORAGE = [
    (errno.ENOSPC, "The recordings disk is full. Free space, then record again."),
    (
        errno.EDQUOT,
        "The disk quota for the recordings is used up. Free space or raise the quota, then record again.",
    ),
    (errno.EROFS, "The recordings folder is read-only. Make it writable, then record again."),
    (errno.EACCES, "The backend may not write to the recordings folder. Fix its permissions, then record again."),
    (errno.EPERM, "The backend may not write to the recordings folder. Fix its permissions, then record again."),
]


@pytest.mark.parametrize(("number", "sentence"), STORAGE)
@pytest.mark.parametrize("action", ["start_episode", "stop_episode", "discard_episode", "new_batch"])
async def test_a_command_that_fails_on_the_recordings_disk_says_which_way_it_failed(
    tmp_path, monkeypatch, caplog, action, number, sentence
):
    coordinator = make_coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)

    async def fail(*_args, **_kwargs):
        try:
            raise OSError(number, "whatever the system says", str(tmp_path / "out" / "session_x"))
        except OSError as cause:
            raise RuntimeError("the step could not finish") from cause

    monkeypatch.setattr(coordinator, action, fail)
    payload = {"episode_id": EPISODE} if action in ("stop_episode", "discard_episode") else {}
    with caplog.at_level(logging.ERROR, logger="egocap_web.recording_command"):
        reply = await handle_recording_command(_command(context, action, **payload), context)
    assert (reply["outcome"], reply["reason"]) == ("rejected", sentence)
    assert str(tmp_path) not in str(reply) and "whatever the system says" in caplog.text
    await coordinator.close()


def _handled_while_another_was_raised(tmp_path):
    """An unrelated failure raised while a permission error under the output was being handled."""
    try:
        try:
            raise PermissionError(errno.EACCES, "Permission denied", str(tmp_path / "out" / "session_x"))
        except PermissionError:
            raise RuntimeError("the capture source went away")  # noqa: B904 - the point: no cause is given
    except RuntimeError as unrelated:
        return unrelated


@pytest.mark.parametrize(
    "failure",
    [
        lambda tmp_path: PermissionError(errno.EACCES, "Permission denied", str(tmp_path / "calibration" / "a")),
        lambda tmp_path: PermissionError(errno.EACCES, "Permission denied", str(tmp_path / "bin" / "ffmpeg")),
        lambda tmp_path: OSError(errno.ENOSPC, "No space left on device", str(tmp_path / "scratch" / "x")),
        lambda tmp_path: PermissionError(errno.EPERM, "Operation not permitted"),
        _handled_while_another_was_raised,
    ],
    ids=[
        "a calibration file",
        "an encoder program",
        "a full temporary directory",
        "a failure that names no file",
        "only the context of another failure",
    ],
)
async def test_a_failure_that_is_not_on_a_file_of_the_recording_output_keeps_the_general_sentence(
    tmp_path, monkeypatch, failure
):
    coordinator = make_coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)
    raised = failure(tmp_path)

    async def fail(*_args, **_kwargs):
        raise raised

    monkeypatch.setattr(coordinator, "start_episode", fail)
    reply = await handle_recording_command(_command(context, "start_episode"), context)
    assert reply["outcome"] == "rejected"
    assert reply["reason"] == "The recording command failed; see the backend log."
    await coordinator.close()


async def test_with_no_configuration_to_tell_the_output_from_a_failure_keeps_the_general_sentence(
    tmp_path, monkeypatch
):
    coordinator = make_coordinator(tmp_path / "out")
    inside = OSError(errno.ENOSPC, "No space left on device", str(tmp_path / "out" / "session_x"))
    assert coordinator.recordings_disk_problem(inside) == "full"

    def cannot_build():
        raise RuntimeError("the capture checks' thresholds cannot be read")

    monkeypatch.setattr(coordinator, "_scan_config_factory", cannot_build)
    assert coordinator.recordings_disk_problem(inside) is None
    await coordinator.close()


async def test_a_failure_that_is_not_the_disk_keeps_the_fixed_sentence(tmp_path, monkeypatch):
    coordinator = make_coordinator(tmp_path / "out")
    coordinator.set_task("pour water")
    context = RecordingContext(coordinator=coordinator, control_token=TOKEN)

    async def fail(*_args, **_kwargs):
        raise OSError(errno.EIO, "No space left on device")  # the text says full; the number does not

    monkeypatch.setattr(coordinator, "start_episode", fail)
    reply = await handle_recording_command(_command(context, "start_episode"), context)
    assert reply["reason"] == "The recording command failed; see the backend log."
    await coordinator.close()
