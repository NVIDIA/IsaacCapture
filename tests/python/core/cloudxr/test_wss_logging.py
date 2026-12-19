# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the WSS proxy's handshake behavior with real connections."""

import asyncio
import contextlib
import logging
from types import SimpleNamespace

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosedError, InvalidMessage

from cloudxr_py_test_ns import wss

_CLOSE_AFTER_REQUEST = b"GET /?token=probe-secret HTTP/1.1\r\nHost: localhost\r\n\r\n"


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"GET /",
        b"GET / HTTP/1.1\r\n",
        b"invalid\r\n\r\n",
        _CLOSE_AFTER_REQUEST,
        b"OPTIONS / HTTP/1.1\r\nHost: localhost\r\n"
        b"Access-Control-Request-Method: GET\r\n\r\n",
    ],
)
async def test_proxy_handshakes_are_quiet_and_credentials_stay_private(
    payload, monkeypatch, caplog
):
    """Accept clients after probes and preflights without tracing credentials."""
    caplog.set_level(logging.DEBUG)
    listening = asyncio.Event()
    stop = asyncio.get_running_loop().create_future()
    port = None
    attempts = []
    errors = []
    handshake = ServerConnection.handshake

    async def observe_handshake(connection, *args, **kwargs):
        attempts.append(connection)
        # Deliver the complete request and EOF before the handshake task runs.
        if payload == _CLOSE_AFTER_REQUEST and len(attempts) == 1:
            await connection.wait_closed()
        try:
            await handshake(connection, *args, **kwargs)
        except (ConnectionClosedError, InvalidMessage) as exc:
            errors.append(type(exc))
            raise

    monkeypatch.setattr(ServerConnection, "handshake", observe_handshake)

    @contextlib.asynccontextmanager
    async def serve_proxy(handler, **kwargs):
        """Bind the production server to an ephemeral loopback port."""
        nonlocal port
        kwargs.update(host="127.0.0.1", port=0)
        async with serve(handler, **kwargs) as server:
            port = server.sockets[0].getsockname()[1]
            yield

    async def echo(ws, *_):
        """Stand in for the CloudXR backend without starting its runtime."""
        await ws.send(await ws.recv())

    monkeypatch.setattr(wss, "default_cert_paths", lambda: None)
    monkeypatch.setattr(wss, "ensure_certificate", lambda *_: None)
    monkeypatch.setattr(wss, "build_ssl_context", lambda *_: None)
    monkeypatch.setattr(wss, "ws_serve", serve_proxy)
    monkeypatch.setattr(wss, "proxy_handler", echo)
    # run() configures this shared logger; restore it after each test.
    monkeypatch.setattr(logging.getLogger("websockets"), "level", logging.DEBUG)
    task = asyncio.create_task(
        wss.run(None, stop, proxy_port=0, on_listening=listening.set)
    )
    try:
        await asyncio.wait_for(listening.wait(), timeout=5)
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(payload)
            await writer.drain()
            if payload == _CLOSE_AFTER_REQUEST:
                writer.close()
            elif not payload.startswith(b"OPTIONS"):
                writer.write_eof()
            response = await asyncio.wait_for(reader.read(), timeout=5)
        finally:
            writer.close()
            await writer.wait_closed()

        if payload.startswith(b"OPTIONS"):
            assert response.startswith(b"HTTP/1.1 200 OK\r\n")
            assert b"Access-Control-Allow-Origin: *\r\n" in response
        else:
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(b"GET /?token=probe-secret")
                await writer.drain()
                writer.write_eof()
                await asyncio.wait_for(reader.read(), timeout=5)
            finally:
                writer.close()
                await writer.wait_closed()

        async with connect(
            f"ws://127.0.0.1:{port}/?token=query-secret-1353",
            additional_headers={"X-Control-Token": "header-secret-1353"},
        ) as client:
            await client.send("offer")
            assert await asyncio.wait_for(client.recv(), timeout=5) == "offer"
    finally:
        if not stop.done():
            stop.set_result(None)
        await asyncio.wait_for(task, timeout=5)

    assert not any(r.levelno >= logging.WARNING for r in caplog.records)
    # websockets 17 handles early disconnects without logging an error.
    if payload == _CLOSE_AFTER_REQUEST:
        assert attempts[0].request is not None
        if errors:
            assert errors == [ConnectionClosedError, InvalidMessage]
    notices = [r for r in caplog.records if "[WSS]" in r.getMessage()]
    assert len(notices) == int(bool(errors))
    assert "probe-secret" not in caplog.text
    assert "query-secret-1353" not in caplog.text
    assert "header-secret-1353" not in caplog.text
    assert not any(r.exc_info for r in caplog.records)

    if not errors and payload in (b"", _CLOSE_AFTER_REQUEST):
        # Newer versions close quietly. Replay the legacy diagnostic through
        # the connection's real logger so missing listener wiring fails here.
        try:
            if payload == b"":
                raise InvalidMessage("probe-secret")
            raise ConnectionClosedError(None, None)
        except (InvalidMessage, ConnectionClosedError):
            attempts[0].logger.error("opening handshake failed", exc_info=True)
        notices = [r for r in caplog.records if "[WSS]" in r.getMessage()]
        assert len(notices) == 1
        assert not any(r.exc_info for r in caplog.records)
        assert "probe-secret" not in caplog.text


def test_handshake_notices_are_per_listener_and_preserve_other_errors(
    monkeypatch, caplog
):
    """Exercise websockets 16's error reporting even on newer versions."""
    caplog.set_level(logging.INFO)
    now = 0
    monkeypatch.setattr(wss, "time", SimpleNamespace(monotonic=lambda: now))
    listener = wss._WssServerLogger()
    peer = SimpleNamespace(
        request=object(), protocol=SimpleNamespace(handshake_exc=None)
    )

    def emit(logger, error, message="opening handshake failed"):
        try:
            raise error
        except Exception:
            logger.exception(message, extra={"websocket": peer})

    emit(listener, ConnectionClosedError(None, None))
    emit(listener, ConnectionClosedError(None, None))
    emit(wss._WssServerLogger(), ConnectionClosedError(None, None))
    now = 10
    emit(listener, ConnectionClosedError(None, None))
    assert len(caplog.records) == 3
    assert all("[WSS]" in r.getMessage() and not r.exc_info for r in caplog.records)

    caplog.clear()
    emit(listener, ConnectionClosedError(None, None), "connection handler failed")
    for error in (
        InvalidMessage("callback"),
        ConnectionClosedError(None, None),
        RuntimeError(),
    ):
        peer.protocol.handshake_exc = error
        emit(listener, error)
    assert [r.exc_info[0] for r in caplog.records] == [
        ConnectionClosedError,
        InvalidMessage,
        ConnectionClosedError,
        RuntimeError,
    ]
