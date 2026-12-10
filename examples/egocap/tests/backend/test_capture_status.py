# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Deterministic tests for CaptureStatusMonitor against the real mock
CaptureServer transport -- not a hand-rolled test double, the actual
production CaptureServer running with its mock acquisition composition.
Covers: reaching BEGUN, explicit stop, BUSY rejection, connection refused,
stop-before-start, prompt stop on pre-acceptance failure, and the
decimal-string timestamp encoding.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace

import pytest

from capture_server import protocol as p
from capture_server.client import ManusPluginConfig
from capture_server.launch import build_mock_source_factory
from egocap_web.capture_status import CaptureStatusMonitor
from egocap_web.config import CaptureStatusConfig
from tests.support.capture_server import poll_until as _poll_until
from tests.support.capture_server import start_capture_server as _start_server
from tests.support.capture_server import stop_capture_server as _stop_server

pytestmark = pytest.mark.asyncio


def _config(port: int, **overrides) -> CaptureStatusConfig:
    return CaptureStatusConfig(capture_server_url=f"ws://127.0.0.1:{port}", **overrides)


async def test_monitor_reaches_begun_against_real_mock_server(unused_tcp_port):
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)

        snap = monitor.snapshot()
        assert snap.connecting is False
        assert snap.mode == p.CaptureMode.MOCK
        assert snap.session_id is not None
        assert snap.terminal is False
        assert snap.status is not None  # a real StatusSnapshot was observed

        await monitor.stop()
    finally:
        await _stop_server(server)


@pytest.mark.parametrize(
    "datasets",
    [(p.ManusDataset.HUMAN,), (p.ManusDataset.HUMAN, p.ManusDataset.SENSORS)],
    ids=["default", "sensors"],
)
async def test_monitor_requests_the_configured_manus_datasets(unused_tcp_port, datasets):
    server = await _start_server(unused_tcp_port)
    try:
        config = _config(unused_tcp_port, plugins=(p.PluginType.MANUS,), manus_datasets=datasets)
        monitor = CaptureStatusMonitor(config, backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)

        assert monitor.native.started.effective_config.plugins[0].datasets == datasets

        previous_session = monitor.native.started.session_id
        monitor.set_plugins([ManusPluginConfig()])
        await monitor.restart("refresh glove configuration")
        await _poll_until(lambda: monitor.snapshot().running and monitor.snapshot().session_id != previous_session)
        assert monitor.native.started.effective_config.plugins[0].datasets == datasets

        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_sensor_selection_preserves_calibration_files_when_plugins_are_replaced(unused_tcp_port):
    datasets = (p.ManusDataset.HUMAN, p.ManusDataset.SENSORS)
    monitor = CaptureStatusMonitor(_config(unused_tcp_port, manus_datasets=datasets), backend_instance_id="b1")
    monitor.set_plugins([ManusPluginConfig(left_calibration="left.mcal", right_calibration="right.mcal")])

    assert monitor.plugins == (
        ManusPluginConfig(datasets=datasets, left_calibration="left.mcal", right_calibration="right.mcal"),
    )


async def test_monitor_reports_terminal_on_explicit_stop(unused_tcp_port):
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)

        await monitor.stop()

        snap = monitor.snapshot()
        assert snap.terminal is True
        assert snap.running is False
        assert snap.stop_reason == p.StopReason.REQUESTED
    finally:
        await _stop_server(server)


async def test_on_stopped_forwards_capture_lost_to_the_recording_consumer(unused_tcp_port):
    """The one terminal signal a recording consumer needs: CaptureStatusMonitor's
    own real on_stopped must reach RecordingCallbacks.on_capture_lost, so
    an active take loses its capture source for real, not silently."""

    class _RecordingStub:
        def __init__(self) -> None:
            self.lost_reasons: list[str] = []

        def on_capture_frame(self, frame) -> None:
            pass

        def on_capture_image(self, image) -> None:
            pass

        def on_capture_lost(self, reason: str) -> None:
            self.lost_reasons.append(reason)

    server = await _start_server(unused_tcp_port)
    try:
        recording = _RecordingStub()
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        monitor.set_recording(recording)
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)

        await monitor.stop()

        assert len(recording.lost_reasons) == 1
        assert recording.lost_reasons[0]
    finally:
        await _stop_server(server)


async def test_monitor_reports_busy_rejection_honestly(unused_tcp_port):
    """A second attempt against an already-owned connection is a real
    BUSY/second-connection rejection, not something the monitor papers
    over or retries into ownership it was never granted."""
    server = await _start_server(unused_tcp_port)
    try:
        first = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await first.start()
        await _poll_until(lambda: first.snapshot().running)

        second = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b2")
        await second.start()
        await _poll_until(lambda: second.snapshot().connecting is False)

        snap = second.snapshot()
        assert snap.error_message is not None
        assert snap.terminal is False
        assert snap.session_id is None

        await first.stop()
    finally:
        await _stop_server(server)


async def test_monitor_reports_connection_refused_honestly(unused_tcp_port):
    """No server is listening on this port at all -- the monitor must
    surface that as a local diagnostic, not hang connecting() forever."""
    monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
    await monitor.start()
    await _poll_until(lambda: monitor.snapshot().connecting is False)

    snap = monitor.snapshot()
    assert snap.error_message is not None
    assert snap.running is False
    assert snap.session_id is None


async def test_stop_immediately_after_start_never_connects(unused_tcp_port):
    """stop() called with no intervening await after start() must still
    prevent connection -- CaptureClient.stop() alone would no-op here
    because the startup task has not run at all yet (see capture_status.py's
    _stop_requested)."""
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await monitor.stop()  # no await in between -- the race this guards against

        snap = monitor.snapshot()
        assert snap.connecting is False
        assert snap.running is False
        assert snap.session_id is None
        assert snap.error_message is not None

        # No capture attempt was ever made, so the server must have accepted
        # nobody -- a second monitor should be free to connect immediately.
        second = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b2")
        await second.start()
        await _poll_until(lambda: second.snapshot().running)
        await second.stop()
    finally:
        await _stop_server(server)


async def test_stop_returns_promptly_after_pre_acceptance_failure(unused_tcp_port):
    """A pre-acceptance failure (connection refused here) never produces
    on_stopped -- stop() must not wait out the full confirmation timeout
    for a callback that is never coming."""
    monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
    await monitor.start()
    await _poll_until(lambda: monitor.snapshot().connecting is False)

    loop = asyncio.get_running_loop()
    started = loop.time()
    await monitor.stop()
    assert loop.time() - started < 1.0


async def test_response_json_uses_decimal_string_timestamp(unused_tcp_port):
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().status is not None)

        body = monitor.snapshot().to_json()
        assert isinstance(body["status"]["updated_at_ns"], str)
        assert body["status"]["updated_at_ns"].isdigit()
        assert body["mode"] == int(p.CaptureMode.MOCK)
        assert body["schema_version"] == 1

        await monitor.stop()
    finally:
        await _stop_server(server)


# --- successive attempts: a restart, and capture given up and taken back -----------------------------------------


class _Recorder:
    """A recording consumer that notes each loss of capture it is told of."""

    def __init__(self) -> None:
        self.lost: list[str] = []

    def on_capture_frame(self, frame) -> None:
        pass

    def on_capture_image(self, image) -> None:
        pass

    def on_capture_lost(self, reason: str) -> None:
        self.lost.append(reason)


async def test_a_restart_ends_the_session_starts_another_and_is_never_shown_as_a_stopped_capture(unused_tcp_port):
    server = await _start_server(unused_tcp_port)
    try:
        recorder = _Recorder()
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1", recording=recorder)
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        first, revision = monitor.snapshot().session_id, monitor.revision
        assert (monitor.generation, monitor.doing, monitor.released) == (1, None, None)

        await monitor.restart("capture is restarting for a test")
        # The old session is over, its facts are gone, and what the backend is doing stands in their place.
        between = monitor.snapshot()
        assert (between.terminal, between.connecting, between.stop_reason) == (False, True, None)
        assert between.error_message == "capture is restarting for a test" == monitor.doing
        assert monitor.revision > revision and monitor.preview.tracking() is None
        # A take, had one been recording, was told its source went away.
        assert recorder.lost == ["REQUESTED"]

        await _poll_until(lambda: monitor.snapshot().running)
        after = monitor.snapshot()
        assert after.session_id not in (None, first) and after.error_message is None
        assert (monitor.generation, monitor.doing) == (2, None)
        await monitor.stop()
        assert monitor.snapshot().terminal is True
    finally:
        await _stop_server(server)


async def test_a_restart_starts_the_next_session_with_the_plugins_chosen_meanwhile(unused_tcp_port):
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        assert monitor.plugins == () and monitor.native.started.effective_config.plugins == ()
        monitor.set_plugins([p.PluginType.MANUS])
        # Choosing is not restarting: the running session keeps what it began with.
        assert monitor.plugins == (p.PluginType.MANUS,)
        assert monitor.native.started.effective_config.plugins == ()
        await monitor.restart("capture is restarting with the glove plugin")
        await _poll_until(lambda: monitor.snapshot().running)
        assert [plugin.plugin for plugin in monitor.native.started.effective_config.plugins] == [
            p.PluginType.MANUS
        ]
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_capture_given_up_frees_the_capture_server_and_comes_back_when_it_is_taken_back(unused_tcp_port):
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        # Taking back what was never given up does nothing.
        await monitor.resume("not released")
        assert monitor.snapshot().running and monitor.generation == 1

        await monitor.release("capture is paused for a test")
        paused = monitor.snapshot()
        assert (paused.running, paused.connecting, paused.terminal, paused.session_id) == (
            False,
            False,
            False,
            None,
        )
        assert paused.error_message == "capture is paused for a test" == monitor.released == monitor.doing
        # The capture server is free for whoever capture was given up for.
        other = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b2")
        await other.start()
        await _poll_until(lambda: other.snapshot().running)
        await other.stop()

        await monitor.resume("capture is coming back")
        assert monitor.released is None and monitor.doing == "capture is coming back"
        await _poll_until(lambda: monitor.snapshot().running)
        assert (monitor.generation, monitor.doing, monitor.snapshot().error_message) == (2, None, None)
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_capture_that_is_taken_back_is_asked_for_until_the_capture_server_gives_it(unused_tcp_port):
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        await monitor.release("paused")
        # Someone else holds the capture server when capture is wanted back.
        holder = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b2")
        await holder.start()
        await _poll_until(lambda: holder.snapshot().running)

        await monitor.resume("capture is coming back")
        await _poll_until(lambda: "trying again" in (monitor.snapshot().error_message or ""))
        waiting = monitor.snapshot()
        # Still asking, and saying both what it is doing and what the capture server answered.
        assert waiting.connecting and waiting.error_message.startswith("capture is coming back; ")
        assert monitor.doing == "capture is coming back"

        await holder.stop()
        await _poll_until(lambda: monitor.snapshot().running, timeout_s=15.0)
        assert monitor.snapshot().error_message is None
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_stopping_while_a_start_is_being_asked_again_returns_at_once_and_nothing_connects_afterwards(
    unused_tcp_port,
):
    # No capture server at all: every try fails, and the monitor keeps asking because it was told to.
    monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
    await monitor.start()
    await _poll_until(lambda: monitor.snapshot().connecting is False)
    await monitor.restart("capture is restarting")
    await _poll_until(lambda: "trying again" in (monitor.snapshot().error_message or ""))
    loop = asyncio.get_running_loop()
    began = loop.time()
    await monitor.stop()
    assert loop.time() - began < 1.0
    server = await _start_server(unused_tcp_port)
    try:
        # Nothing of the stopped monitor reaches a capture server that appears later, whatever it is asked.
        await monitor.restart("too late")
        await monitor.release("too late")
        await monitor.resume("too late")
        await asyncio.sleep(0.6)
        assert server.server._active_session is None and monitor.snapshot().running is False
    finally:
        await _stop_server(server)


async def test_a_restart_before_the_first_attempt_was_accepted_replaces_it(unused_tcp_port):
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        # No await in between: the first attempt has not run at all.
        await monitor.restart("capture is restarting")
        await _poll_until(lambda: monitor.snapshot().running)
        assert monitor.generation == 1 and monitor.snapshot().error_message is None
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_a_session_the_capture_server_does_not_confirm_as_stopped_is_left_behind_and_its_frames_are_dropped(
    unused_tcp_port, monkeypatch
):
    from capture_server.client import CaptureClient
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_STOP_CONFIRMATION_TIMEOUT_S", 0.3)
    server = await _start_server(unused_tcp_port)
    try:
        recorder = _Recorder()
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1", recording=recorder)
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        first = monitor.snapshot().session_id
        stuck = monitor._attempt.client
        real_stop = CaptureClient.stop

        async def deaf(self) -> None:
            """The first session never hears that it is to stop."""
            if self is not stuck:
                await real_stop(self)

        monkeypatch.setattr(CaptureClient, "stop", deaf)
        await monitor.restart("capture is restarting")
        # Not confirmed in time: the recorder is told all the same, and nothing of the old session is shown.
        assert recorder.lost == ["capture is restarting"]
        assert monitor.native.started is None and monitor.snapshot().session_id is None
        # The old session still runs on the capture server and still delivers; none of it is published.
        await _poll_until(lambda: "trying again" in (monitor.snapshot().error_message or ""))
        await asyncio.sleep(0.2)
        assert monitor.preview.tracking() is None and monitor.native.status is None

        # Once the old session does end, the next start is accepted.
        await real_stop(stuck)
        await _poll_until(lambda: monitor.snapshot().running, timeout_s=15.0)
        assert monitor.snapshot().session_id != first and recorder.lost == ["capture is restarting"]
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_a_refused_begin_is_asked_again_only_when_whoever_chose_the_plugins_took_them_back(unused_tcp_port):
    server = await _start_server(unused_tcp_port)
    try:
        # Files that are not in any folder: the capture server refuses the Begin for its configuration.
        files = ManusPluginConfig(left_calibration="a_left.mcal", right_calibration="a_right.mcal")
        refusals: list[str] = []

        def take_back(reason: str) -> bool:
            refusals.append(reason)
            monitor.set_plugins([p.PluginType.MANUS])
            return True

        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        monitor.set_plugins([files])
        monitor.on_begin_refused = take_back
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        assert len(refusals) == 1 and "calibration" in refusals[0]
        assert monitor.native.started.effective_config.plugins[0].left_calibration is None
        await monitor.stop()

        # A chooser that changes nothing, and one that fails, leave the refusal reported as it is.
        for chooser in (lambda reason: False, lambda reason: 1 / 0):
            refused = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b2")
            refused.set_plugins([files])
            refused.on_begin_refused = chooser
            await refused.start()
            await _poll_until(lambda: refused.snapshot().connecting is False)  # noqa: B023
            assert "calibration" in refused.snapshot().error_message and refused.snapshot().session_id is None
            await refused.stop()
    finally:
        await _stop_server(server)


async def test_stopping_capture_that_was_given_up_has_nothing_to_wait_for(unused_tcp_port):
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        await monitor.release("paused")
        loop = asyncio.get_running_loop()
        began = loop.time()
        await monitor.stop()
        assert loop.time() - began < 0.5 and monitor.snapshot().error_message == "paused"
    finally:
        await _stop_server(server)


async def test_callbacks_of_a_session_that_was_replaced_change_nothing_that_is_shown(unused_tcp_port, monkeypatch):
    from capture_server.client import CaptureClient
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_STOP_CONFIRMATION_TIMEOUT_S", 0.2)
    handed: list[dict] = []
    real_start = CaptureClient.start

    async def noted_start(self, **kwargs) -> None:
        handed.append(kwargs)
        await real_start(self, **kwargs)

    monkeypatch.setattr(CaptureClient, "start", noted_start)
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        old, old_started, old_status = handed[0], monitor.native.started, monitor.native.status
        await monitor.restart("capture is restarting")
        await _poll_until(lambda: monitor.snapshot().running)
        shown, revision, generation = monitor.native, monitor.revision, monitor.generation
        # The old session's callbacks arrive late, as they can when its stop was not confirmed in time.
        old["on_started"](old_started)
        old["on_status"](old_status)
        assert (monitor.native, monitor.revision, monitor.generation) == (shown, revision, generation)
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_a_late_picture_of_a_session_that_was_replaced_is_not_shown(unused_tcp_port, monkeypatch):
    from capture_server.client import CameraImage, CaptureClient
    from capture_server.server import ServerConfig

    handed: list[dict] = []
    real_start = CaptureClient.start

    async def noted_start(self, **kwargs) -> None:
        handed.append(kwargs)
        await real_start(self, **kwargs)

    monkeypatch.setattr(CaptureClient, "start", noted_start)
    server = await _start_server(unused_tcp_port, config=ServerConfig(known_cameras=("ego",)))
    try:
        cameras = (p.CameraSelection(name="ego", type=p.CameraType.OAK_D_COLOR),)
        monitor = CaptureStatusMonitor(_config(unused_tcp_port, cameras=cameras), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        await monitor.restart("capture is restarting")
        await _poll_until(lambda: monitor.snapshot().running)
        camera = monitor.camera_descriptors[0]
        # The picture names the session now running and a camera it has, so only where it came from tells it apart.
        late = CameraImage(
            session_id=monitor.native.started.session_id,
            stream_id=camera.stream_id,
            sequence=10**9,
            capture_time_ns=1,
            receive_time_ns=1,
            name=camera.name,
            jpeg=b"a late picture",
        )
        handed[0]["on_capture_image"](late)
        shown = monitor.preview.camera(camera.name)
        assert shown is None or shown.jpeg != b"a late picture"
        # The same picture from the session that is running is shown, so it was dropped for where it came from.
        handed[-1]["on_capture_image"](late)
        assert monitor.preview.camera(camera.name).jpeg == b"a late picture"
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_a_try_that_fails_as_the_monitor_is_stopped_is_not_followed_by_another(unused_tcp_port, monkeypatch):
    from capture_server.client import CaptureClient

    failing = asyncio.Event()
    tries: list[int] = []

    async def fails_when_told(self, **kwargs) -> None:
        tries.append(len(tries))
        await failing.wait()
        raise OSError("connection refused")

    monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
    await monitor.restart("capture is restarting")
    monkeypatch.setattr(CaptureClient, "start", fails_when_told)
    await _poll_until(lambda: len(tries) >= 1)
    stopping = asyncio.ensure_future(monitor.stop())
    await asyncio.sleep(0.05)
    failing.set()
    await stopping
    await asyncio.sleep(0.4)
    assert len(tries) == 1 and monitor.snapshot().connecting is False


async def test_a_restart_and_a_release_with_no_session_to_end_go_straight_on(unused_tcp_port):
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        # Before anything was started: given up, then given up again, then restarted out of the release.
        await monitor.release("paused")
        await monitor.release("paused again")
        assert monitor.released == "paused again" and monitor.snapshot().error_message == "paused again"
        await monitor.restart("capture is restarting")
        assert monitor.released is None
        await _poll_until(lambda: monitor.snapshot().running)
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_a_restart_overtaken_by_the_final_stop_starts_nothing(unused_tcp_port, monkeypatch):
    from capture_server.client import CaptureClient
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_STOP_CONFIRMATION_TIMEOUT_S", 0.3)
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        stuck = monitor._attempt.client
        real_stop = CaptureClient.stop

        async def deaf(self) -> None:
            if self is not stuck:
                await real_stop(self)

        monkeypatch.setattr(CaptureClient, "stop", deaf)
        restarting = asyncio.ensure_future(monitor.restart("capture is restarting"))
        await asyncio.sleep(0.05)
        # The application shuts down while the restart is still waiting for the old session to end.
        stopping = asyncio.ensure_future(monitor.stop())
        await restarting
        await stopping
        assert monitor.snapshot().running is False and monitor.native.started is None
        await real_stop(stuck)
        await _poll_until(lambda: server.server._active_session is None)
        await asyncio.sleep(0.3)
        assert server.server._active_session is None
    finally:
        await _stop_server(server)


async def test_a_final_stop_that_is_not_confirmed_in_time_says_so_and_no_longer_claims_capture_runs(
    unused_tcp_port, monkeypatch
):
    from capture_server.client import CaptureClient
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_STOP_CONFIRMATION_TIMEOUT_S", 0.2)
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        real_stop = CaptureClient.stop
        client = monitor._attempt.client

        async def deaf(self) -> None:
            """The session never hears that it is to stop."""

        monkeypatch.setattr(CaptureClient, "stop", deaf)
        await monitor.stop()
        unconfirmed = monitor.snapshot()
        assert unconfirmed.running is False and unconfirmed.terminal is False
        assert "did not confirm termination" in unconfirmed.error_message
        await real_stop(client)
    finally:
        await _stop_server(server)


async def test_a_recording_consumer_that_fails_on_a_loss_of_capture_does_not_stop_the_restart(unused_tcp_port):
    class _Broken(_Recorder):
        def on_capture_lost(self, reason: str) -> None:
            raise RuntimeError("the recorder failed")

    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1", recording=_Broken())
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        await monitor.restart("capture is restarting")
        await _poll_until(lambda: monitor.snapshot().running)
        assert monitor.generation == 2
        await monitor.stop()
    finally:
        await _stop_server(server)


class _ComesUpOrNot:
    """Mock acquisition whose sessions fail at native start-up while ``failing`` is set: a capture stack that
    accepts a start and then does not come up, as one whose devices were not yet let go."""

    def __init__(self) -> None:
        self.failing = False
        self.started = 0
        self._good = build_mock_source_factory(scenario="demo", seed=1)
        self._bad = build_mock_source_factory(scenario="demo", seed=1, ic_faults={"startup_error"})

    def __call__(self, begin, cameras):
        self.started += 1
        return (self._bad if self.failing else self._good)(begin, cameras)


@pytest.mark.parametrize("asked_by", ["restart", "resume"])
async def test_capture_the_backend_asked_for_is_asked_for_again_when_the_session_it_was_given_ends_by_itself(
    unused_tcp_port, monkeypatch, asked_by
):
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.2)
    source = _ComesUpOrNot()
    server = await _start_server(unused_tcp_port, source_factory=source)
    try:
        lost: list[str] = []
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        ignore = lambda sample: None  # noqa: E731 -- a stand-in recorder that takes no samples
        monitor.set_recording(
            SimpleNamespace(on_capture_frame=ignore, on_capture_image=ignore, on_capture_lost=lost.append)
        )
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        source.failing = True
        if asked_by == "restart":
            await monitor.restart("capture is coming back")
        else:
            await monitor.release("paused")
            await monitor.resume("capture is coming back")
        # Each start is accepted and then fails as it comes up; it is asked for again, with the reason shown.
        failed = "mock startup_error fault: native entry failed"
        said = f"capture is coming back; {failed}; trying again"
        await _poll_until(lambda: source.started >= 5 and monitor.snapshot().error_message == said, timeout_s=15.0)
        asking = monitor.snapshot()
        assert (asking.connecting, asking.terminal, asking.running) == (True, False, False)
        assert (monitor.doing, monitor.retrying) == ("capture is coming back", failed)
        # A take, were one recording, was told each time that its source was gone.
        assert failed in lost
        source.failing = False
        await _poll_until(lambda: monitor.snapshot().running, timeout_s=15.0)
        back = monitor.snapshot()
        assert (back.error_message, monitor.doing, monitor.retrying) == (None, None, None)
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_the_first_capture_attempt_of_a_run_that_ends_by_itself_is_not_asked_for_again(unused_tcp_port):
    source = _ComesUpOrNot()
    source.failing = True
    server = await _start_server(unused_tcp_port, source_factory=source)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().terminal)
        await asyncio.sleep(0.6)
        ended = monitor.snapshot()
        assert ended.terminal and not ended.connecting and source.started == 1
        assert (monitor.doing, monitor.retrying) == (None, None)
        await monitor.stop()
    finally:
        await _stop_server(server)


@pytest.mark.parametrize("asked_by", ["restart", "resume"])
async def test_a_session_that_had_come_to_run_and_ends_by_itself_is_asked_for_again_in_the_monitors_own_words(
    unused_tcp_port, monkeypatch, asked_by
):
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.2)
    server = await _start_server(unused_tcp_port)
    monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
    try:
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        if asked_by == "restart":
            await monitor.restart("capture is restarting to load a calibration")
        else:
            await monitor.release("paused")
            await monitor.resume("capture is coming back after a calibration")
        await _poll_until(lambda: monitor.snapshot().running)
        # The session ran, so the change that asked for it is done; the capture server then went away under it.
        await _stop_server(server)
        said = "capture ended and is being asked for again; the capture server cannot be reached; trying again"
        await _poll_until(lambda: monitor.snapshot().error_message == said, timeout_s=15.0)
        assert monitor.retrying == "the capture server cannot be reached" and not monitor.snapshot().terminal
        # It still means that the backend itself is getting capture back, in words that name no change.
        assert monitor.doing == capture_status.LOST_NOTE == "capture ended and is being asked for again"
        server = await _start_server(unused_tcp_port)
        await _poll_until(lambda: monitor.snapshot().running, timeout_s=15.0)
        assert (monitor.retrying, monitor.doing) == (None, None)
    finally:
        await monitor.stop()
        await _stop_server(server)


async def test_capture_that_ended_by_itself_and_is_being_asked_for_again_can_still_be_given_up(
    unused_tcp_port, monkeypatch
):
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.2)
    source = _ComesUpOrNot()
    server = await _start_server(unused_tcp_port, source_factory=source)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        source.failing = True
        await monitor.restart("capture is restarting")
        await _poll_until(lambda: monitor.retrying is not None, timeout_s=15.0)
        # Given up for something else while it is being asked for again: nothing more is started.
        await monitor.release("paused")
        count = source.started
        await asyncio.sleep(0.6)
        assert source.started == count and monitor.snapshot().error_message == "paused"
        assert (monitor.doing, monitor.retrying) == ("paused", None)
        source.failing = False
        await monitor.resume("capture is coming back")
        await _poll_until(lambda: monitor.snapshot().running, timeout_s=15.0)
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_an_acceptance_that_arrives_while_its_attempt_is_withdrawn_does_not_clear_what_replaces_it(
    unused_tcp_port, monkeypatch
):
    from capture_server.client import CaptureClient

    handed: list[dict] = []
    real_start, real_stop = CaptureClient.start, CaptureClient.stop

    async def noted_start(self, **kwargs) -> None:
        handed.append(kwargs)
        await real_start(self, **kwargs)

    monkeypatch.setattr(CaptureClient, "start", noted_start)
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        started, status, generation = monitor.native.started, monitor.native.status, monitor.generation

        async def stop_as_an_acceptance_arrives(self) -> None:
            # The capture server's acceptance and first status reach the backend as it ends the attempt.
            handed[0]["on_started"](started)
            handed[0]["on_status"](status)
            await real_stop(self)

        monkeypatch.setattr(CaptureClient, "stop", stop_as_an_acceptance_arrives)
        await monitor.release("the gloves are being calibrated")
        paused = monitor.snapshot()
        assert (monitor.doing, paused.error_message) == ("the gloves are being calibrated",) * 2
        assert (paused.connecting, paused.running, monitor.generation) == (False, False, generation)
        monkeypatch.setattr(CaptureClient, "stop", real_stop)
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_a_restart_is_seen_through_when_the_task_that_asked_for_it_is_cancelled(
    unused_tcp_port, monkeypatch
):
    from capture_server.client import CaptureClient

    real_stop = CaptureClient.stop
    stopping = asyncio.Event()

    async def slow_stop(self) -> None:
        stopping.set()
        await asyncio.sleep(0.3)
        await real_stop(self)

    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        first = monitor.snapshot().session_id
        monkeypatch.setattr(CaptureClient, "stop", slow_stop)
        asking = asyncio.ensure_future(monitor.restart("capture is restarting"))
        await stopping.wait()
        # Whoever asked goes away while the old attempt is being ended.
        asking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asking
        monkeypatch.setattr(CaptureClient, "stop", real_stop)
        await _poll_until(
            lambda: monitor.snapshot().running and monitor.snapshot().session_id != first, timeout_s=15.0
        )
        await monitor.stop()
    finally:
        await _stop_server(server)


@pytest.mark.parametrize(
    ("failure", "said"),
    [
        (
            ConnectionRefusedError(61, "Connect call failed ('127.0.0.1', 5)"),
            "the capture server cannot be reached",
        ),
        (p.ProtocolError("unexpected first message"), "the capture server did not answer as expected"),
        ("another session is already active", "another session is already active"),
        ("no such file: /srv/gloves/Alex_left.mcal", "see the capture server's log"),
    ],
)
async def test_the_reason_shown_while_a_start_is_asked_again_is_never_raw_exception_text_or_a_path(
    unused_tcp_port, monkeypatch, failure, said
):
    from capture_server.client import CaptureClient, RequestRejectedError

    if isinstance(failure, str):
        failure = RequestRejectedError("s", p.RejectionReason.BUSY, failure)

    async def fails(self, **kwargs) -> None:
        raise failure

    monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
    monkeypatch.setattr(CaptureClient, "start", fails)
    await monitor.restart("capture is restarting")
    await _poll_until(lambda: monitor.retrying is not None)
    assert monitor.retrying == said
    assert monitor.snapshot().error_message == f"capture is restarting; {said}; trying again"
    await monitor.stop()


# --- capture that keeps failing: how often it is asked for, what it is called, and what the log is told ---------

FATAL = "mock fatal_acquisition_error fault: acquisition worker exited"
STARTUP = "mock startup_error fault: native entry failed"


class _Ailing:
    """Mock acquisition whose sessions have one of the mock's own faults while ``fault`` names it:
    ``startup_error`` (accepted, never comes up) or ``fatal_acquisition_error`` (comes to run, and fails half a
    second later). Notes when each session was asked for."""

    def __init__(self) -> None:
        self.fault: str | None = None
        self.asked: list[float] = []
        self._healthy = build_mock_source_factory(scenario="demo", seed=1)
        self._ailing = {
            fault: build_mock_source_factory(scenario="demo", seed=1, ic_faults={fault})
            for fault in ("startup_error", "fatal_acquisition_error")
        }

    def __call__(self, begin, cameras):
        self.asked.append(time.monotonic())
        return self._ailing.get(self.fault, self._healthy)(begin, cameras)


def _noting_losses(monitor: CaptureStatusMonitor) -> list[float]:
    """Attach a stand-in recorder that notes when it was told that capture was gone."""
    lost: list[float] = []
    ignore = lambda sample: None  # noqa: E731 -- a stand-in recorder that takes no samples
    monitor.set_recording(
        SimpleNamespace(
            on_capture_frame=ignore,
            on_capture_image=ignore,
            on_capture_lost=lambda reason: lost.append(time.monotonic()),
        )
    )
    return lost


def _logged(caplog) -> list[tuple[str, str]]:
    """What the monitor told the log, each line with its level."""
    from egocap_web import capture_status

    return [(line.levelname, line.getMessage()) for line in caplog.records if line.name == capture_status.__name__]


async def test_sessions_that_come_to_run_and_fail_moments_later_are_asked_for_at_waits_that_grow_to_the_longest(
    unused_tcp_port, monkeypatch
):
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.2)
    source = _Ailing()
    server = await _start_server(unused_tcp_port, source_factory=source)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        lost = _noting_losses(monitor)
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        source.fault = "fatal_acquisition_error"
        await monitor.restart("capture is restarting")
        ran: set[str] = set()

        def six_were_asked_for() -> bool:
            shown = monitor.snapshot()
            if shown.running:
                ran.add(shown.session_id)
            return len(source.asked) >= 7

        await _poll_until(six_were_asked_for, timeout_s=30.0)
        # Each of them came to run before it failed.
        assert len(ran) >= 5
        # From one session's failure to the next being asked for: twice as long each time up to the longest
        # wait, and never the first wait again because a session had run.
        waits = [asked - gone for gone, asked in zip(lost[1:6], source.asked[2:7], strict=True)]
        shortest = (0.045, 0.09, 0.18, 0.18, 0.18)
        assert all(wait >= least for wait, least in zip(waits, shortest, strict=True)), waits
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_after_a_session_that_ran_for_a_while_the_wait_before_the_next_try_is_the_first_one_again(
    unused_tcp_port, monkeypatch
):
    from capture_server.client import CaptureClient
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_STEADY_RUN_S", 1.0)
    tries: list[float] = []
    real_start = CaptureClient.start

    async def noted_start(self, **kwargs) -> None:
        tries.append(time.monotonic())
        await real_start(self, **kwargs)

    monkeypatch.setattr(CaptureClient, "start", noted_start)
    source = _Ailing()
    server = await _start_server(unused_tcp_port, source_factory=source)
    monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
    try:
        lost = _noting_losses(monitor)
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        source.fault = "fatal_acquisition_error"
        await monitor.restart("capture is restarting")
        # Four sessions fail moments after they came to run, so the wait has doubled four times.
        await _poll_until(lambda: len(lost) >= 5, timeout_s=30.0)
        source.fault = None
        await _poll_until(lambda: (monitor.running_for() or 0.0) > 1.2, timeout_s=30.0)
        # The session that held goes with the capture server; the next try comes after the first wait, not
        # after the sixteenfold one the failures before it had come to.
        await _stop_server(server)
        server = None
        await _poll_until(lambda: len(lost) >= 6 and tries[-1] > lost[5], timeout_s=15.0)
        waited = next(tried for tried in tries if tried > lost[5]) - lost[5]
        assert 0.045 <= waited < 0.4
    finally:
        await monitor.stop()
        if server is not None:
            await _stop_server(server)


async def test_capture_that_keeps_failing_is_logged_when_it_stops_holding_and_when_it_is_back_and_not_at_each_try(
    unused_tcp_port, monkeypatch, caplog
):
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.1)
    monkeypatch.setattr(capture_status, "_STEADY_RUN_S", 1.0)
    source = _Ailing()
    server = await _start_server(unused_tcp_port, source_factory=source)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        caplog.set_level(logging.INFO, logger=capture_status.__name__)
        # A restart whose session comes up and holds is nothing to tell the log.
        await monitor.restart("capture is restarting")
        await _poll_until(lambda: (monitor.running_for() or 0.0) > 1.2, timeout_s=15.0)
        assert _logged(caplog) == []
        source.fault = "fatal_acquisition_error"
        await monitor.restart("capture is restarting")
        # Six sessions come to run and fail for the same reason: one line, with the reason.
        await _poll_until(lambda: len(source.asked) >= 9, timeout_s=30.0)
        stopped_holding = (
            "WARNING",
            f"capture the backend asked for does not hold ({FATAL}); it is asked for again until it does",
        )
        assert _logged(caplog) == [stopped_holding]
        # Another reason is one more line, however many tries fail for it.
        source.fault = "startup_error"
        asked = len(source.asked)
        await _poll_until(lambda: len(source.asked) >= asked + 6, timeout_s=30.0)
        another = ("WARNING", f"capture still does not hold, for another reason ({STARTUP})")
        assert _logged(caplog) == [stopped_holding, another]
        # The first reason coming up again is nothing the log has not been told.
        source.fault = "fatal_acquisition_error"
        asked = len(source.asked)
        await _poll_until(lambda: len(source.asked) >= asked + 3, timeout_s=30.0)
        assert _logged(caplog) == [stopped_holding, another]
        # A session that holds is said once, when it has held, and at the level of news.
        source.fault = None
        await _poll_until(lambda: len(_logged(caplog)) >= 3, timeout_s=30.0)
        await asyncio.sleep(0.3)
        back = ("INFO", "capture is back: its session has run for 1 s")
        assert _logged(caplog) == [stopped_holding, another, back]
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_reasons_that_differ_at_every_try_are_logged_up_to_a_bound_and_no_further(
    unused_tcp_port, monkeypatch, caplog
):
    from capture_server.client import CaptureClient, RequestRejectedError
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.01)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.01)
    tries: list[int] = []

    async def refused_in_other_words_each_time(self, **kwargs) -> None:
        tries.append(len(tries))
        raise RequestRejectedError("s", p.RejectionReason.BUSY, f"busy with client {len(tries)}")

    monkeypatch.setattr(CaptureClient, "start", refused_in_other_words_each_time)
    caplog.set_level(logging.INFO, logger=capture_status.__name__)
    monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
    await monitor.restart("capture is restarting")
    await _poll_until(lambda: len(tries) >= 20)
    await monitor.stop()
    lines = _logged(caplog)
    assert len(lines) == capture_status._MAX_REASONS_LOGGED < 20
    assert lines[0][1].startswith("capture the backend asked for does not hold (busy with client 1)")
    assert lines[-1][1].endswith("no further reason is logged until capture holds")


async def test_the_note_of_a_change_is_shown_until_its_session_has_run_and_the_monitors_own_note_from_then_on(
    unused_tcp_port, monkeypatch
):
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.2)
    source = _Ailing()
    server = await _start_server(unused_tcp_port, source_factory=source)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        # No session the restart asks for comes to run: the restart is still what is going on.
        source.fault = "startup_error"
        restarting = "capture is restarting to load a calibration"
        await monitor.restart(restarting)
        said = f"{restarting}; {STARTUP}; trying again"
        await _poll_until(
            lambda: len(source.asked) >= 4 and monitor.snapshot().error_message == said, timeout_s=15.0
        )
        assert monitor.doing == restarting
        # One comes to run, which is the restart done, and then fails by itself: capture lost, not a restart.
        source.fault = "fatal_acquisition_error"
        said = f"capture ended and is being asked for again; {FATAL}; trying again"
        await _poll_until(lambda: monitor.snapshot().error_message == said, timeout_s=15.0)
        assert monitor.doing == capture_status.LOST_NOTE
        # A session after it that does not come to run does not bring the restart's words back.
        source.fault = "startup_error"
        said = f"capture ended and is being asked for again; {STARTUP}; trying again"
        await _poll_until(lambda: monitor.snapshot().error_message == said, timeout_s=15.0)
        assert monitor.doing == capture_status.LOST_NOTE
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_a_session_that_a_restart_left_behind_does_not_make_the_log_say_that_capture_is_back(
    unused_tcp_port, monkeypatch, caplog
):
    from capture_server.client import CaptureClient
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_STOP_CONFIRMATION_TIMEOUT_S", 0.2)
    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.1)
    monkeypatch.setattr(capture_status, "_STEADY_RUN_S", 1.0)
    server = await _start_server(unused_tcp_port)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        await monitor.restart("capture is restarting")
        await _poll_until(lambda: monitor.snapshot().running)
        stuck = monitor._attempt.client
        real_stop = CaptureClient.stop

        async def deaf(self) -> None:
            if self is not stuck:
                await real_stop(self)

        monkeypatch.setattr(CaptureClient, "stop", deaf)
        caplog.set_level(logging.INFO, logger=capture_status.__name__)
        # The session the first restart asked for never hears that it is to stop, and keeps the capture server.
        await monitor.restart("capture is restarting again")
        await _poll_until(lambda: monitor.retrying is not None)
        await asyncio.sleep(1.5)
        # It has run for a while by then; the session that is asked for is still refused, and nothing is back.
        assert [level for level, line in _logged(caplog)] == ["WARNING", "WARNING"]
        assert monitor.retrying is not None and not monitor.snapshot().running
        await real_stop(stuck)
        back = ("INFO", "capture is back: its session has run for 1 s")
        await _poll_until(lambda: _logged(caplog)[-1] == back, timeout_s=15.0)
        assert monitor.snapshot().running and len(_logged(caplog)) == 3
        await monitor.stop()
    finally:
        await _stop_server(server)


# --- the backend shutting down ----------------------------------------------------------------------------------


async def test_once_the_backend_winds_down_a_session_that_ends_by_itself_is_not_asked_for_again(
    unused_tcp_port, monkeypatch
):
    from capture_server.client import CaptureClient
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.1)
    tries: list[float] = []
    real_start = CaptureClient.start

    async def noted_start(self, **kwargs) -> None:
        tries.append(time.monotonic())
        await real_start(self, **kwargs)

    monkeypatch.setattr(CaptureClient, "start", noted_start)
    server = await _start_server(unused_tcp_port)
    monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
    try:
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        await monitor.restart("capture is restarting")
        await _poll_until(lambda: monitor.snapshot().running)
        monitor.wind_down()
        # A session that runs is left running.
        await asyncio.sleep(0.3)
        assert monitor.snapshot().running and len(tries) == 2
        # The capture server goes away under it: the session ends as it ends, and no other is asked for.
        await _stop_server(server)
        server = None
        await _poll_until(lambda: monitor.snapshot().terminal, timeout_s=15.0)
        await asyncio.sleep(0.5)
        ended = monitor.snapshot()
        assert len(tries) == 2 and (ended.connecting, ended.running, ended.terminal) == (False, False, True)
        assert (monitor.doing, monitor.retrying) == (None, None)
    finally:
        await monitor.stop()
        if server is not None:
            await _stop_server(server)


async def test_once_the_backend_winds_down_a_start_that_was_being_tried_again_is_tried_no_more(
    unused_tcp_port, monkeypatch
):
    from capture_server.client import CaptureClient
    from egocap_web import capture_status

    monkeypatch.setattr(capture_status, "_RETRY_FIRST_S", 0.05)
    monkeypatch.setattr(capture_status, "_RETRY_MAX_S", 0.1)
    tries: list[float] = []
    real_start = CaptureClient.start

    async def noted_start(self, **kwargs) -> None:
        tries.append(time.monotonic())
        await real_start(self, **kwargs)

    monkeypatch.setattr(CaptureClient, "start", noted_start)
    # No capture server at all: every try fails, and is followed by another.
    monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
    await monitor.restart("capture is restarting")
    await _poll_until(lambda: len(tries) >= 3)
    monitor.wind_down()
    count = len(tries)
    await asyncio.sleep(0.5)
    gave_up = monitor.snapshot()
    assert len(tries) == count
    assert (gave_up.connecting, gave_up.error_message) == (False, "the capture server cannot be reached")
    await monitor.stop()


async def test_a_try_that_fails_once_the_backend_winds_down_is_given_up_at_once_and_not_shown_as_tried_again(
    unused_tcp_port, monkeypatch
):
    from capture_server.client import CaptureClient

    failing = asyncio.Event()
    tries: list[int] = []

    async def fails_when_told(self, **kwargs) -> None:
        tries.append(len(tries))
        await failing.wait()
        raise OSError("connection refused")

    monkeypatch.setattr(CaptureClient, "start", fails_when_told)
    monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
    await monitor.restart("capture is restarting")
    await _poll_until(lambda: len(tries) == 1)
    # The try is under way when the backend begins to shut down, and then fails.
    monitor.wind_down()
    failing.set()
    await asyncio.sleep(0.05)
    gave_up = monitor.snapshot()
    assert (gave_up.connecting, gave_up.error_message) == (False, "the capture server cannot be reached")
    await asyncio.sleep(0.5)
    assert len(tries) == 1
    await monitor.stop()


async def test_once_the_backend_winds_down_restart_and_resume_do_nothing_and_the_session_runs_until_the_stop(
    unused_tcp_port,
):
    source = _ComesUpOrNot()
    server = await _start_server(unused_tcp_port, source_factory=source)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        session, generation = monitor.snapshot().session_id, monitor.generation
        monitor.wind_down()
        await monitor.restart("too late")
        await monitor.resume("too late")
        await asyncio.sleep(0.3)
        still = monitor.snapshot()
        assert (still.running, still.session_id, still.error_message) == (True, session, None)
        assert (monitor.generation, monitor.doing, source.started) == (generation, None, 1)
        await monitor.stop()
        assert monitor.snapshot().terminal and source.started == 1
    finally:
        await _stop_server(server)


async def test_once_the_backend_winds_down_capture_that_was_given_up_is_not_taken_back(unused_tcp_port):
    source = _ComesUpOrNot()
    server = await _start_server(unused_tcp_port, source_factory=source)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        await monitor.release("paused")
        monitor.wind_down()
        await monitor.resume("too late")
        await monitor.restart("too late")
        await asyncio.sleep(0.3)
        assert source.started == 1 and server.server._active_session is None
        assert (monitor.snapshot().error_message, monitor.released) == ("paused", "paused")
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_a_restart_that_the_wind_down_overtakes_ends_the_session_and_asks_for_no_other(
    unused_tcp_port, monkeypatch
):
    from capture_server.client import CaptureClient

    real_stop = CaptureClient.stop
    stopping = asyncio.Event()

    async def slow_stop(self) -> None:
        stopping.set()
        await asyncio.sleep(0.2)
        await real_stop(self)

    source = _ComesUpOrNot()
    server = await _start_server(unused_tcp_port, source_factory=source)
    try:
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().running)
        monkeypatch.setattr(CaptureClient, "stop", slow_stop)
        restarting = asyncio.ensure_future(monitor.restart("capture is restarting"))
        await stopping.wait()
        # The backend begins to shut down while the restart is still ending the old session.
        monitor.wind_down()
        await restarting
        monkeypatch.setattr(CaptureClient, "stop", real_stop)
        await asyncio.sleep(0.4)
        left = monitor.snapshot()
        assert source.started == 1 and server.server._active_session is None
        assert (left.running, left.connecting) == (False, False)
        assert left.error_message == "the backend is shutting down, so capture is not started again"
        await monitor.stop()
    finally:
        await _stop_server(server)


# --- what is said without the control token names no glove calibration file -------------------------------------


async def test_a_refusal_that_names_a_glove_calibration_file_is_shown_and_served_without_the_name(
    unused_tcp_port, tmp_path
):
    from capture_server.server import ServerConfig

    # A folder without the files: the capture server refuses the start in words that name the first of them.
    server = await _start_server(unused_tcp_port, config=ServerConfig(manus_calibration_dir=tmp_path))
    try:
        files = ManusPluginConfig(left_calibration="Alex_left.mcal", right_calibration="Alex_right.mcal")
        monitor = CaptureStatusMonitor(_config(unused_tcp_port), backend_instance_id="b1")
        monitor.set_plugins([files])
        refused = (
            "calibration file '(a glove calibration file)' is not an available file in the calibration directory"
        )
        # The first attempt of a run, whose reason is shown as the capture server gives it.
        await monitor.start()
        await _poll_until(lambda: monitor.snapshot().connecting is False)
        assert monitor.snapshot().error_message == refused
        assert "Alex" not in json.dumps(monitor.snapshot().to_json())
        # A start the backend asked for, which is tried again with the reason beside what the backend is doing.
        await monitor.restart("capture is restarting")
        await _poll_until(lambda: monitor.retrying is not None)
        assert monitor.retrying == refused
        assert monitor.snapshot().error_message == f"capture is restarting; {refused}; trying again"
        assert "Alex" not in json.dumps(monitor.snapshot().to_json())
        await monitor.stop()
    finally:
        await _stop_server(server)


async def test_the_capture_status_passes_on_the_capture_servers_words_without_the_name_of_a_calibration_file():
    from capture_server.client import CaptureStatus, CaptureStatusType, CaptureStopped
    from egocap_web.capture_status import _derive_response, _LocalFacts
    from egocap_web.preview_protocol import NativeFacts

    device = p.DeviceStatus(
        id="device-hand-left",
        path="/hand/left",
        type="hand",
        description="",
        provider_id="provider-manus",
        status=p.DeviceState.DEGRADED,
        reason=p.StatusReason.CALIBRATION_FAILED,
        error="could not apply Alex_left.mcal",
    )
    status = p.StatusSnapshot(updated_at_ns=1, devices=(device,))
    running = CaptureStatus("s1", CaptureStatusType.STATUS_CHANGE, True, None, "loading Alex_right.mcal", status)
    stopped = CaptureStopped("s1", False, p.StopReason.IC_ERROR, "the glove refused Alex_left.mcal", status, None)

    def served(native: NativeFacts) -> dict:
        response = _derive_response(
            schema_version=1,
            backend_instance_id="b1",
            station_label="",
            profile_label="",
            native=native,
            local=_LocalFacts(connecting=False),
        )
        return response.to_json()

    while_running = served(NativeFacts(status=running, latest_status=status))
    assert while_running["message"] == "loading (a glove calibration file)"
    assert while_running["status"]["devices"][0]["error"] == "could not apply (a glove calibration file)"
    once_ended = served(NativeFacts(status=running, stopped=stopped, latest_status=status))
    assert once_ended["error_message"] == "the glove refused (a glove calibration file)"
    for body in (while_running, once_ended):
        assert "Alex" not in json.dumps(body) and ".mcal" not in json.dumps(body)
