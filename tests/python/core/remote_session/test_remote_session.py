# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A RemoteSessionHost and a RemoteSession over loopback, in one process.

The server runs on a thread. Its KeyboardTracker never touches the OpenXR session handles, so
placeholder handles stand in for a runtime.
"""

import json
import os
import signal
import socket
import struct
import sys
import threading
import time
from contextlib import contextmanager

import pytest

from isaaccapture import oxr
from isaaccapture.deviceio_session import (
    RemoteConnection,
    RemotePeerClosedError,
    RemoteSession,
    RemoteSessionHost,
    RemoteSessionListener,
    VendorConfig,
)
from isaaccapture.deviceio_trackers import EvdevKeyCode, KeyboardTracker

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="remote sessions are built on Linux only"
)

WAIT_MS = 5000
KEY_W = int(EvdevKeyCode.KeyW)
HELLO_ACK = {"session_id": "test", "server_version": "0"}
READY = {"stage": "ready", "message": ""}
TRANSPORTS = pytest.mark.parametrize("websocket", [False, True], ids=["tcp", "ws"])


def _endpoint(listener, websocket):
    return f"{'ws' if websocket else 'tcp'}://127.0.0.1:{listener.port}"


def _wait_for(predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.002)
    return True


class _Server:
    """Accepts one robot and streams a keyboard that holds W, on its own thread.

    Sends READY at once unless `ready` is False; on stop() sends `final_error` (if any) and closes.
    """

    def __init__(self, websocket=False, ready=True, final_error=None):
        self.listener = RemoteSessionListener("127.0.0.1", 0)
        self.websocket = websocket
        self.endpoint = _endpoint(self.listener, websocket)
        self.hello = None
        self.error = None
        self._ready = ready
        self._final_error = final_error
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            accepted = self.listener.accept(WAIT_MS)
            assert accepted is not None, "no robot connected"
            with RemoteSessionHost.adopt(accepted, self.websocket) as host:
                self.hello = json.loads(host.wait_hello(WAIT_MS))
                host.send_hello_ack(json.dumps(HELLO_ACK))
                keyboard = KeyboardTracker()
                host.start_session(
                    [(keyboard, "0")],
                    oxr.OpenXRSessionHandles(1, 1, 1, 1),
                    VendorConfig(),
                    self.hello["topics"],
                )
                provider = keyboard.create_provider()
                provider.key_down(KEY_W)
                if self._ready:
                    host.send_ready(json.dumps(READY))
                while not self._stop.is_set() and host.alive:
                    host.tick()
                    time.sleep(0.005)
                if self._final_error is not None:
                    host.send_error(self._final_error)
        except Exception as e:  # reported by stop()
            self.error = e

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=10)
        assert not self._thread.is_alive()
        if self.error is not None:
            raise self.error


def _robot():
    keyboard = KeyboardTracker()
    return keyboard, RemoteSession.create([(keyboard, "0")])


def _hello(session):
    return json.dumps({"protocol": 1, "topics": session.subscribed_topics()})


def _holds_w(keyboard, session):
    session.update()
    data = keyboard.get_keyboard_data(session)
    return data is not None and list(data.held_keys) == [KEY_W]


@TRANSPORTS
def test_robot_reads_the_server_keyboard(websocket):
    keyboard, session = _robot()
    server = _Server(websocket)
    with session:
        session.connect(server.endpoint, _hello(session), WAIT_MS)
        assert json.loads(session.hello_ack()) == HELLO_ACK
        assert session.wait_ready(WAIT_MS)
        assert json.loads(session.latest_status()) == READY

        assert _wait_for(lambda: _holds_w(keyboard, session))
        assert session.is_fresh
        assert session.tick_age_ns is not None
        assert abs(session.tick_age_ns) < 250_000_000
    server.stop()
    assert server.hello["topics"] == ["0/keyboard"]
    with pytest.raises(RuntimeError, match="closed"):
        session.update()


def test_wait_ready_is_false_until_ready():
    keyboard, session = _robot()
    server = _Server(ready=False)
    with session:
        session.connect(server.endpoint, _hello(session), WAIT_MS)
        start = time.monotonic()
        assert session.wait_ready(100) is False
        assert time.monotonic() - start >= 0.1
        assert session.latest_status() is None
        # SAMPLES flow before READY.
        assert _wait_for(lambda: _holds_w(keyboard, session))
    server.stop()


def _update_error(session):
    try:
        session.update()
    except RuntimeError as e:
        return str(e)
    return None


def test_update_raises_once_the_server_closes():
    keyboard, session = _robot()
    server = _Server()
    with session:
        session.connect(server.endpoint, _hello(session), WAIT_MS)
        assert session.wait_ready(WAIT_MS)
        assert _wait_for(lambda: _holds_w(keyboard, session))
        server.stop()
        assert _wait_for(lambda: _update_error(session) is not None)
        assert _update_error(session).startswith("Remote session lost: ")
        with pytest.raises(RuntimeError, match="Remote session lost"):
            session.wait_ready(0)


@TRANSPORTS
def test_update_raises_the_server_error_text(websocket):
    keyboard, session = _robot()
    server = _Server(websocket, final_error="headset lost")
    with session:
        session.connect(server.endpoint, _hello(session), WAIT_MS)
        assert _wait_for(lambda: _holds_w(keyboard, session))
        server.stop()
        assert _wait_for(lambda: _update_error(session) is not None)
        assert _update_error(session) == "headset lost"


@TRANSPORTS
def test_connect_raises_the_text_of_a_refusal(websocket):
    listener = RemoteSessionListener("127.0.0.1", 0)
    busy = "busy: another robot app is connected to this Teleop Session Server"

    def refuse():
        accepted = listener.accept(WAIT_MS)
        if accepted is not None:
            RemoteSessionListener.reject(accepted, websocket, busy)

    refuser = threading.Thread(target=refuse)
    refuser.start()
    _, session = _robot()
    with session:
        with pytest.raises(RuntimeError) as raised:
            session.connect(_endpoint(listener, websocket), _hello(session), WAIT_MS)
    refuser.join()
    assert str(raised.value) == busy


def test_connect_times_out_without_hello_ack():
    listener = RemoteSessionListener("127.0.0.1", 0)
    accepted = []
    acceptor = threading.Thread(
        target=lambda: accepted.append(listener.accept(WAIT_MS))
    )
    acceptor.start()
    _, session = _robot()
    try:
        with session:
            with pytest.raises(TimeoutError, match="HELLO_ACK"):
                session.connect(_endpoint(listener, False), _hello(session), 300)
    finally:
        acceptor.join()
        if accepted and accepted[0] is not None:
            accepted[0].close()


def test_close_ends_a_wait_ready_on_another_thread():
    _, session = _robot()
    server = _Server(websocket=True, ready=False)
    session.start(server.endpoint, _hello(session), WAIT_MS)
    outcome = []

    def wait():
        try:
            outcome.append(session.wait_ready(WAIT_MS))
        except RuntimeError as e:
            outcome.append(e)

    waiter = threading.Thread(target=wait)
    waiter.start()
    try:
        # Only wait_ready() can complete this WebSocket upgrade and send HELLO.
        assert _wait_for(session.hello_ack)
        assert waiter.is_alive()
        start = time.monotonic()
        session.close()
        waiter.join(timeout=2)
        assert not waiter.is_alive()
        assert time.monotonic() - start < 2.0
        assert isinstance(outcome[0], RuntimeError)
        assert str(outcome[0]) == "Remote session lost: closed"
    finally:
        session.close()
        waiter.join(timeout=WAIT_MS / 1000)
        server.stop()


def test_host_refuses_work_after_close():
    listener = RemoteSessionListener("127.0.0.1", 0)
    with socket.create_connection(("127.0.0.1", listener.port)) as robot:
        connection = listener.accept(WAIT_MS)
        assert connection.peer == f"127.0.0.1:{robot.getsockname()[1]}"
        host = RemoteSessionHost.adopt(connection, False)
        with pytest.raises(RuntimeError, match="start_session"):
            host.tick()
        assert host.alive
        assert host.close_reason == ""
        robot.close()  # lets close() skip its linger
        host.close()
        assert not host.alive
        assert host.close_reason
        with pytest.raises(RuntimeError, match="closed"):
            host.tick()
        with pytest.raises(RuntimeError, match="closed"):
            host.start_session(
                [(KeyboardTracker(), "0")],
                oxr.OpenXRSessionHandles(1, 1, 1, 1),
                VendorConfig(),
                [],
            )
        host.close()  # idempotent


TAKEN = "already taken or closed"


def _accepted(listener):
    """A robot's socket and the server's RemoteConnection for it."""
    robot = socket.create_connection(("127.0.0.1", listener.port))
    connection = listener.accept(WAIT_MS)
    assert connection is not None
    return robot, connection


def _at_end_of_stream(robot, timeout_s=2.0):
    robot.settimeout(timeout_s)
    try:
        return robot.recv(1) == b""
    except TimeoutError:
        return False


def test_accept_returns_none_without_a_connection():
    listener = RemoteSessionListener("127.0.0.1", 0)
    assert listener.accept(0) is None
    assert listener.accept(20) is None


def test_a_connection_reports_its_peer_and_whether_it_is_open():
    listener = RemoteSessionListener("127.0.0.1", 0)
    robot, connection = _accepted(listener)
    with robot:
        assert isinstance(connection, RemoteConnection)
        assert connection.peer == f"127.0.0.1:{robot.getsockname()[1]}"
        assert connection.open
        with pytest.raises(AttributeError):
            connection.peer = "elsewhere"
        connection.close()
        assert not connection.open
        # The name stays for the log line that follows a close.
        assert connection.peer == f"127.0.0.1:{robot.getsockname()[1]}"
        connection.close()  # idempotent
        assert _at_end_of_stream(robot)


def test_an_ipv6_peer_name_is_in_brackets():
    try:
        listener = RemoteSessionListener("::1", 0)
    except RuntimeError:
        pytest.skip("no IPv6 loopback")
    with socket.create_connection(("::1", listener.port)) as robot:
        connection = listener.accept(WAIT_MS)
        assert connection.peer == f"[::1]:{robot.getsockname()[1]}"


def test_dropping_a_connection_closes_it():
    listener = RemoteSessionListener("127.0.0.1", 0)
    robot, connection = _accepted(listener)
    with robot:
        assert not _at_end_of_stream(robot, 0.2)
        del connection
        assert _at_end_of_stream(robot)


def test_adopt_takes_the_connection():
    listener = RemoteSessionListener("127.0.0.1", 0)
    robot, connection = _accepted(listener)
    with robot:
        host = RemoteSessionHost.adopt(connection, False)
        assert not connection.open
        # The host owns the link now: closing or dropping the connection object does not end it.
        connection.close()
        del connection
        assert host.alive
        assert not _at_end_of_stream(robot, 0.2)
        host.close()


def test_a_connection_is_taken_once():
    listener = RemoteSessionListener("127.0.0.1", 0)
    robot, connection = _accepted(listener)
    with robot:
        with RemoteSessionHost.adopt(connection, False) as host:
            with pytest.raises(RuntimeError, match=TAKEN):
                RemoteSessionHost.adopt(connection, False)
            with pytest.raises(RuntimeError, match=TAKEN):
                RemoteSessionListener.reject(connection, False, "busy")
            # The refused calls left the adopted link alone.
            assert host.alive
            assert not _at_end_of_stream(robot, 0.2)


def test_a_closed_connection_cannot_be_adopted_or_rejected():
    listener = RemoteSessionListener("127.0.0.1", 0)
    robot, connection = _accepted(listener)
    with robot:
        connection.close()
        with pytest.raises(RuntimeError) as raised:
            RemoteSessionHost.adopt(connection, False)
        assert str(raised.value) == (
            f"the connection from {connection.peer} was already taken or closed"
        )
        with pytest.raises(RuntimeError, match=TAKEN):
            RemoteSessionListener.reject(connection, False, "busy")


def test_reject_takes_the_connection_and_closes_it():
    listener = RemoteSessionListener("127.0.0.1", 0)
    robot, connection = _accepted(listener)
    with robot:
        # A robot that sent its HELLO (link message type 1, payload "{}") and reads the answer.
        robot.sendall(struct.pack("<IBBHIIq", 0x30535452, 1, 0, 0, 0, 2, 0) + b"{}")
        robot.shutdown(socket.SHUT_WR)
        RemoteSessionListener.reject(connection, False, "busy")
        assert not connection.open
        robot.settimeout(WAIT_MS / 1000)
        answer = b""
        while chunk := robot.recv(4096):
            answer += chunk
        # ERROR (type 12) carrying the text, then end of stream.
        assert answer[:4] == b"RTS0" and answer[4] == 12
        assert answer[24:] == b"busy"
        with pytest.raises(RuntimeError, match=TAKEN):
            RemoteSessionListener.reject(connection, False, "busy")
        with pytest.raises(RuntimeError, match=TAKEN):
            RemoteSessionHost.adopt(connection, False)


def test_a_closed_listener_raises():
    listener = RemoteSessionListener("127.0.0.1", 0)
    port = listener.port
    listener.close()
    listener.close()  # idempotent
    with pytest.raises(RuntimeError, match=r"^RemoteSessionListener is closed$"):
        listener.accept(0)
    with pytest.raises(RuntimeError, match=r"^RemoteSessionListener is closed$"):
        _ = listener.port
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=5.0)


def test_closing_a_listener_leaves_an_accepted_connection_open():
    listener = RemoteSessionListener("127.0.0.1", 0)
    robot, connection = _accepted(listener)
    with robot:
        listener.close()
        assert connection.open
        with RemoteSessionHost.adopt(connection, False) as host:
            assert host.alive


def test_a_listener_names_the_address_it_cannot_take():
    taken = RemoteSessionListener("127.0.0.1", 0)
    with pytest.raises(RuntimeError) as raised:
        RemoteSessionListener("127.0.0.1", taken.port)
    assert str(raised.value) == (
        f"cannot listen on 127.0.0.1:{taken.port}: bind: Address already in use"
    )
    # A name with a colon that is no IPv6 literal fails without a DNS query.
    with pytest.raises(RuntimeError, match=r"^cannot listen on \[::zz\]:0: "):
        RemoteSessionListener("::zz", 0)


def test_a_listener_refuses_an_empty_host():
    # An empty host would listen on every address of the machine.
    with pytest.raises(ValueError, match=r"^missing host in endpoint ':0'$"):
        RemoteSessionListener("", 0)


def test_stop_session_keeps_the_connection_and_start_session_streams_again():
    listener = RemoteSessionListener("127.0.0.1", 0)
    keyboard, session = _robot()
    server_keyboard = KeyboardTracker()
    provider = server_keyboard.create_provider()
    provider.key_down(KEY_W)
    with session:
        session.start(_endpoint(listener, False), _hello(session), WAIT_MS)
        with RemoteSessionHost.adopt(listener.accept(WAIT_MS), False) as host:
            topics = json.loads(host.wait_hello(WAIT_MS))["topics"]
            host.send_hello_ack(json.dumps(HELLO_ACK))
            assert session.wait_hello_ack(WAIT_MS)

            def start():
                host.start_session(
                    [(server_keyboard, "0")],
                    oxr.OpenXRSessionHandles(1, 1, 1, 1),
                    VendorConfig(),
                    topics,
                )

            def robot_reads_w_after_a_tick():
                host.tick()
                return _holds_w(keyboard, session) and session.is_fresh

            def robot_is_stale():
                session.update()
                return not session.is_fresh

            host.stop_session()  # no session yet
            start()
            assert _wait_for(robot_reads_w_after_a_tick)

            host.stop_session()
            host.stop_session()
            with pytest.raises(RuntimeError, match="start_session"):
                host.tick()
            # The final no-data tick eventually goes stale. The connection stays open.
            assert _wait_for(robot_is_stale)
            assert session.tick_age_ns is None
            assert keyboard.get_keyboard_data(session) is None
            assert host.alive
            assert host.close_reason == ""

            start()
            assert _wait_for(robot_reads_w_after_a_tick)
            assert host.alive


def test_stop_session_after_close_does_nothing():
    listener = RemoteSessionListener("127.0.0.1", 0)
    with socket.create_connection(("127.0.0.1", listener.port)) as robot:
        host = RemoteSessionHost.adopt(listener.accept(WAIT_MS), False)
        host.start_session(
            [(KeyboardTracker(), "0")],
            oxr.OpenXRSessionHandles(1, 1, 1, 1),
            VendorConfig(),
            [],
        )
        robot.close()  # lets close() skip its linger
        host.close()
        host.stop_session()
        host.stop_session()
        with pytest.raises(RuntimeError, match="closed"):
            host.tick()


@contextmanager
def _check_gil_release(min_duration_s=1.4):
    """Require a blocking call and Python progress on another thread throughout it."""
    stop = threading.Event()
    samples = []

    def sample():
        while not stop.wait(0.01):
            samples.append(time.monotonic())

    thread = threading.Thread(target=sample)
    thread.start()
    start = time.monotonic()
    try:
        yield
    finally:
        end = time.monotonic()
        stop.set()
        thread.join()
    assert end - start >= min_duration_s
    during = [t for t in samples if start < t < end]
    assert during
    times = [start, *during, end]
    assert max(b - a for a, b in zip(times, times[1:])) < 0.75


def test_blocking_calls_release_the_gil():
    listener = RemoteSessionListener("127.0.0.1", 0)
    with _check_gil_release():
        assert listener.accept(1500) is None

    # A robot that never sends HELLO.
    with socket.create_connection(("127.0.0.1", listener.port)):
        with RemoteSessionHost.adopt(listener.accept(WAIT_MS), False) as host:
            with _check_gil_release():
                assert host.wait_hello(1500) is None

    # A server that never answers HELLO.
    accepted = []
    acceptor = threading.Thread(
        target=lambda: accepted.append(listener.accept(WAIT_MS))
    )
    acceptor.start()
    _, session = _robot()
    with session:
        with _check_gil_release(), pytest.raises(TimeoutError, match="HELLO_ACK"):
            session.connect(_endpoint(listener, False), "{}", 1500)
    acceptor.join()
    accepted[0].close()

    _, session = _robot()
    server = _Server(ready=False)
    with session:
        session.connect(server.endpoint, _hello(session), WAIT_MS)
        with _check_gil_release():
            assert session.wait_ready(1500) is False
    server.stop()


def test_dropping_an_open_host_releases_the_gil():
    listener = RemoteSessionListener("127.0.0.1", 0)
    # The robot stays connected, so the host's teardown lingers for it to close.
    with socket.create_connection(("127.0.0.1", listener.port)):
        hosts = [RemoteSessionHost.adopt(listener.accept(WAIT_MS), False)]
        with _check_gil_release(min_duration_s=0.5):
            hosts.clear()


def test_start_session_waits_for_a_closing_host_without_the_gil():
    listener = RemoteSessionListener("127.0.0.1", 0)
    with socket.create_connection(("127.0.0.1", listener.port)) as robot:
        host = RemoteSessionHost.adopt(listener.accept(WAIT_MS), False)
        closer = threading.Thread(target=host.close)
        closer.start()
        # End of stream: close() has half-closed and lingers for the robot, holding the host.
        robot.settimeout(WAIT_MS / 1000)
        while robot.recv(4096):
            pass
        with (
            _check_gil_release(min_duration_s=0.5),
            pytest.raises(RuntimeError, match="closed"),
        ):
            host.start_session(
                [(KeyboardTracker(), "0")],
                oxr.OpenXRSessionHandles(1, 1, 1, 1),
                VendorConfig(),
                [],
            )
        closer.join()


def test_dropping_an_open_robot_session_disconnects_it():
    _, session = _robot()
    server = _Server()
    session.connect(server.endpoint, _hello(session), WAIT_MS)
    assert session.wait_ready(WAIT_MS)
    del session
    # The server's loop ends once its link is down.
    assert _wait_for(lambda: not server._thread.is_alive())
    server.stop()


@TRANSPORTS
def test_start_then_wait_hello_ack_joins_a_server(websocket):
    _, session = _robot()
    server = _Server(websocket=websocket)
    with session:
        session.start(server.endpoint, _hello(session), WAIT_MS)
        assert session.wait_hello_ack(WAIT_MS)
        assert json.loads(session.hello_ack()) == HELLO_ACK
        assert session.wait_ready(WAIT_MS)
    server.stop()


@TRANSPORTS
def test_start_then_wait_ready_joins_a_server(websocket):
    _, session = _robot()
    server = _Server(websocket=websocket)
    with session:
        session.start(server.endpoint, _hello(session), WAIT_MS)
        if websocket:
            # Nothing completes the WebSocket upgrade, so update() cannot report progress.
            with pytest.raises(
                RuntimeError, match=r"call wait_hello_ack\(\) or wait_ready\(\)"
            ):
                session.update()
        assert session.wait_ready(WAIT_MS)
        assert json.loads(session.hello_ack()) == HELLO_ACK
        session.update()
    server.stop()


def test_start_racing_close_on_another_thread_leaves_no_connection():
    """A start() that runs while close() releases the GIL must not connect the closed session."""
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(8)
        _, session = _robot()
        # Nothing reads this HELLO, so close() spends a while draining it without the GIL.
        session.start(
            f"tcp://127.0.0.1:{busy.getsockname()[1]}", "x" * 15_000_000, WAIT_MS
        )
        other = RemoteSessionListener("127.0.0.1", 0)

        def start_during_close():
            with pytest.raises(RuntimeError) as raised:
                session.start(_endpoint(other, False), "{}", 1000)
            if "already connected" in str(raised.value):
                return False  # close() has not detached the client yet.
            assert "closed" in str(raised.value)
            return True

        closer = threading.Thread(target=session.close)
        closer.start()
        try:
            assert _wait_for(start_during_close)
            assert closer.is_alive(), "start() ran only after close() returned"
        finally:
            closer.join(timeout=WAIT_MS / 1000)
        assert not closer.is_alive()
        assert other.accept(0) is None


@contextmanager
def _unanswered_endpoint():
    """A loopback endpoint that never answers a TCP connect, like an unreachable host.

    Its listener's accept queue is full, so the kernel drops further connection attempts.
    """
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(0)
        port = listener.getsockname()[1]
        fillers = []
        try:
            while True:
                if len(fillers) == 16:
                    pytest.skip("the kernel answers connects to a full accept queue")
                filler = socket.socket()
                fillers.append(filler)
                filler.settimeout(0.2)
                try:
                    filler.connect(("127.0.0.1", port))
                except TimeoutError:
                    break
            yield f"tcp://127.0.0.1:{port}"
        finally:
            for filler in fillers:
                filler.close()


def test_a_tcp_connect_nothing_answers_times_out_after_connect_timeout_ms():
    with _unanswered_endpoint() as endpoint:
        _, session = _robot()
        with session:
            start = time.monotonic()
            with pytest.raises(RuntimeError, match=r"^cannot connect to .*timed out"):
                session.start(endpoint, _hello(session), 2500)
            assert 2.4 < time.monotonic() - start < 3.5


def test_ctrl_c_during_a_tcp_connect_raises_keyboard_interrupt_alone():
    with _unanswered_endpoint() as endpoint:
        _, session = _robot()
        with session:
            with (
                _sigint_after(0.5) as sent,
                pytest.raises(KeyboardInterrupt) as raised,
            ):
                session.start(endpoint, _hello(session), 1000)
            # It replaces the connect error instead of interrupting its handling.
            assert raised.value.__context__ is None
            # The signal does not restart the attempt's wait.
            assert time.monotonic() - sent[0] < 0.85
            with pytest.raises(RuntimeError, match="not connected"):
                session.update()


def test_ctrl_c_interrupts_an_unbounded_tcp_connect():
    with _unanswered_endpoint() as endpoint:
        _, session = _robot()
        with session:
            with _sigint_after(0.3) as sent, pytest.raises(KeyboardInterrupt):
                session.connect(endpoint, _hello(session), -1)
            # Within one connect attempt (2 s).
            assert time.monotonic() - sent[0] < 2.5


def test_start_may_be_called_again_after_nothing_accepted():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    _, session = _robot()
    server = None
    with session:
        with pytest.raises(RuntimeError, match=rf"^cannot connect to 127.0.0.1:{port}"):
            session.start(f"tcp://127.0.0.1:{port}", _hello(session), 1000)
        server = _Server()
        session.start(server.endpoint, _hello(session), WAIT_MS)
        assert session.wait_hello_ack(WAIT_MS)
    server.stop()


@contextmanager
def _closing_listener():
    """A listener that closes every connection unanswered once the robot sent something; yields its port."""
    stop = threading.Event()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)
    listener.settimeout(0.05)

    def serve():
        while not stop.is_set():
            try:
                connection, _ = listener.accept()
            except TimeoutError:
                continue
            with connection:
                connection.settimeout(WAIT_MS / 1000)
                try:
                    connection.recv(4096)
                except OSError:
                    pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield listener.getsockname()[1]
    finally:
        stop.set()
        thread.join(timeout=5)
        listener.close()


@TRANSPORTS
@pytest.mark.parametrize("call", ["wait_hello_ack", "wait_ready", "connect"])
def test_a_server_that_closes_unanswered_raises_remote_peer_closed_error(
    call, websocket
):
    scheme = "ws" if websocket else "tcp"
    with _closing_listener() as port:
        endpoint = f"{scheme}://127.0.0.1:{port}"
        _, session = _robot()
        with session:
            with pytest.raises(RemotePeerClosedError) as raised:
                if call == "connect":
                    session.connect(endpoint, _hello(session), WAIT_MS)
                else:
                    session.start(endpoint, _hello(session), WAIT_MS)
                    getattr(session, call)(WAIT_MS)
            assert isinstance(raised.value, RuntimeError)
            if websocket:
                assert str(raised.value) == (
                    f"WebSocket upgrade to 127.0.0.1:{port}/: connection closed before "
                    "the answer"
                )
            else:
                lost = (
                    "Remote session lost"
                    if call == "wait_ready"
                    else ("Remote session ended before HELLO_ACK")
                )
                assert str(raised.value) == f"{lost}: receive failed: connection closed"
            # The session is unconnected: start() may connect again.
            with pytest.raises(RuntimeError, match="not connected"):
                session.update()
            server = _Server(websocket=websocket)
            try:
                session.start(server.endpoint, _hello(session), WAIT_MS)
                assert session.wait_hello_ack(WAIT_MS)
            finally:
                session.close()
                server.stop()


def test_update_allows_restart_after_an_unanswered_tcp_close():
    keyboard, session = _robot()
    with session, _closing_listener() as port:
        session.start(f"tcp://127.0.0.1:{port}", _hello(session), WAIT_MS)
        with pytest.raises(RemotePeerClosedError, match="Remote session lost"):
            _wait_for(session.update)
        with pytest.raises(RuntimeError, match="not connected"):
            session.update()
        server = _Server()
        try:
            session.start(server.endpoint, _hello(session), WAIT_MS)
            assert session.wait_ready(WAIT_MS)
            assert _wait_for(lambda: _holds_w(keyboard, session))
        finally:
            session.close()
            server.stop()


def test_failed_connect_leaves_a_replacement_connection_open():
    """Replace the client while connect() is still waiting for its first HELLO_ACK."""
    _, session = _robot()
    listener = RemoteSessionListener("127.0.0.1", 0)
    server = _Server()

    def waiting_for_ack():
        try:
            return not session.wait_hello_ack(0)
        except RuntimeError:  # start() has not installed the client yet
            return False

    def interrupt_wait():
        if _wait_for(waiting_for_ack):
            os.kill(os.getpid(), signal.SIGINT)

    # Python runs this handler between wait slices. A second waiter can now drop
    # the original client and reconnect before the outer connect() unwinds.
    def reconnect(signum, frame):
        listener.accept(WAIT_MS).close()
        with pytest.raises(RemotePeerClosedError):
            session.wait_hello_ack(WAIT_MS)
        session.connect(server.endpoint, _hello(session), WAIT_MS)
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGINT, reconnect)
    thread = threading.Thread(target=interrupt_wait)
    thread.start()
    try:
        with session:
            with pytest.raises(KeyboardInterrupt):
                session.connect(_endpoint(listener, False), _hello(session), WAIT_MS)
            assert session.wait_ready(WAIT_MS)
    finally:
        thread.join()
        signal.signal(signal.SIGINT, previous)
        server.stop()


def test_a_refusal_is_no_remote_peer_closed_error():
    listener = RemoteSessionListener("127.0.0.1", 0)
    refusal = "busy: another robot app is connected to this Teleop Session Server"

    def refuse():
        accepted = listener.accept(WAIT_MS)
        if accepted is not None:
            RemoteSessionListener.reject(accepted, False, refusal)

    thread = threading.Thread(target=refuse)
    thread.start()
    _, session = _robot()
    with session:
        session.start(_endpoint(listener, False), _hello(session), WAIT_MS)
        with pytest.raises(RuntimeError) as raised:
            session.wait_hello_ack(WAIT_MS)
    thread.join(timeout=10)
    assert type(raised.value) is RuntimeError
    assert str(raised.value) == refusal


@contextmanager
def _sigint_after(delay_s):
    """Sends this process SIGINT after `delay_s`; yields a list that gets the send time."""
    sent = []

    def interrupt():
        sent.append(time.monotonic())
        os.kill(os.getpid(), signal.SIGINT)

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    timer = threading.Timer(delay_s, interrupt)
    timer.start()
    try:
        yield sent
    finally:
        timer.cancel()
        timer.join()
        signal.signal(signal.SIGINT, previous)


@pytest.mark.parametrize("websocket", [False, True], ids=["tcp", "ws"])
@pytest.mark.parametrize("call", ["connect", "wait_hello_ack"])
def test_ctrl_c_interrupts_an_unbounded_wait_for_hello_ack(call, websocket):
    """The listener never accepts: the connection waits in its backlog, unanswered."""
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen(1)
        endpoint = (
            f"{'ws' if websocket else 'tcp'}://127.0.0.1:{silent.getsockname()[1]}"
        )
        _, session = _robot()
        with session:
            with _sigint_after(0.3) as sent, pytest.raises(KeyboardInterrupt):
                if call == "connect":
                    session.connect(endpoint, _hello(session), -1)
                else:
                    session.start(endpoint, _hello(session), WAIT_MS)
                    session.wait_hello_ack(-1)
            assert time.monotonic() - sent[0] < 0.5
            if call == "connect":
                # A failed connect leaves the session unconnected.
                with pytest.raises(RuntimeError, match="not connected"):
                    session.update()


def test_ctrl_c_interrupts_an_unbounded_wait_for_ready():
    _, session = _robot()
    server = _Server(ready=False)
    with session:
        session.connect(server.endpoint, _hello(session), WAIT_MS)
        with _sigint_after(0.3) as sent, pytest.raises(KeyboardInterrupt):
            session.wait_ready(-1)
        assert time.monotonic() - sent[0] < 0.5
    server.stop()
