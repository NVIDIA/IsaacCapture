# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A failed secure connection is told by what the client library wrapped: a bad certificate stays one, a
dropped connection is tried again, and any other failure is its own kind, at setup and in the middle of a send."""

from __future__ import annotations

import logging
import ssl
import subprocess
import sys
from pathlib import Path

import botocore.exceptions
import pytest
import urllib3.exceptions
from urllib3.util.ssl_match_hostname import CertificateError as HostnameMismatch

from egocap_web import upload_check as check
from egocap_web import upload_client as client
from egocap_web import upload_text as text
from egocap_web.upload_keychain import AccessKey, Secret
from tests.backend.conftest import STAND_IN_KEY_ID, STAND_IN_SECRET
from tests.backend.test_upload_check import _failed, _settings, _states
from tests.backend.test_upload_comes_back import WAIT, Clock
from tests.backend.upload_fakes import Station, add_take, make_session
from tests.support.s3_stand_in import StandIn

HOST = "storage.example.com"
URL = f"https://{HOST}"

VERIFY = ssl.SSLCertVerificationError(1, f"[SSL: CERTIFICATE_VERIFY_FAILED] hostname {HOST} mismatch")
EOF_ = ssl.SSLEOFError(8, f"EOF occurred in violation of protocol ({HOST})")
CLOSED = ssl.SSLZeroReturnError(6, "TLS/SSL connection has been closed")
RESET = ConnectionResetError(104, f"Connection reset by peer {HOST}")
PROTOCOL = ssl.SSLError(1, "[SSL: UNSUPPORTED_PROTOCOL] unsupported protocol")


def wrapped(inner: BaseException) -> botocore.exceptions.SSLError:
    """The error the client library raises for ``inner``: urllib3's SSLError around it, then its own around that,
    each raised from inside the handler of the one beneath, as the library does. ``inner`` is copied so a
    chain raised through it earlier does not leak into this one."""
    inner = type(inner)(*inner.args)
    try:
        try:
            try:
                raise inner
            except OSError as caught:
                raise urllib3.exceptions.SSLError(caught) from caught
        except urllib3.exceptions.SSLError as caught:
            raise botocore.exceptions.SSLError(endpoint_url=URL, error=caught)
    except botocore.exceptions.SSLError as raised:
        return raised


WRAPPED = [
    (VERIFY, client.CERTIFICATE, False),
    (EOF_, client.UNREACHABLE, True),
    (CLOSED, client.UNREACHABLE, True),
    (RESET, client.UNREACHABLE, True),
    (PROTOCOL, client.TLS_FAILED, False),
]
IDS = ["verification", "eof", "zero-return", "reset", "protocol"]


@pytest.mark.parametrize(("inner", "kind", "passes"), WRAPPED, ids=IDS)
def test_the_wrapped_error_decides_the_kind(inner, kind, passes):
    failure = client.classify(wrapped(inner))
    assert (failure.kind, failure.passes_by_itself) == (kind, passes)
    assert failure.code == type(inner).__name__ and failure.retryable is (kind == client.UNREACHABLE)
    assert HOST not in str(failure) and "mismatch" not in str(failure)


def test_urllibs_own_hostname_mismatch_is_a_certificate_failure_even_beside_a_reset():
    mismatch = HostnameMismatch(f"hostname {HOST!r} doesn't match")
    wrapper = urllib3.exceptions.SSLError(mismatch)
    wrapper.__cause__ = mismatch
    reset = ConnectionResetError(104, "reset")
    reset.__context__ = wrapper
    for held in (mismatch, reset):
        failure = client.classify(botocore.exceptions.SSLError(endpoint_url=URL, error=held))
        assert (failure.kind, failure.code, failure.retryable) == (client.CERTIFICATE, "CertificateError", False)
        assert HOST not in str(failure)


def test_a_failed_verification_wins_over_a_drop_in_the_same_chain():
    try:
        try:
            raise ssl.SSLCertVerificationError(1, "verify failed")
        except ssl.SSLError:
            raise ConnectionResetError(104, "reset")
    except ConnectionResetError as both:
        assert client.classify(wrapped(both)).kind == client.CERTIFICATE


def test_a_chain_that_loops_or_is_deep_is_read_once_and_ends():
    first, second = ValueError("a"), ValueError("b")
    first.__cause__, second.__context__ = second, first
    loop = botocore.exceptions.SSLError(endpoint_url=URL, error=first)
    assert client.classify(loop).kind == client.TLS_FAILED
    inner: BaseException = ssl.SSLEOFError(8, "EOF")
    for _depth in range(client._CHAIN_LIMIT * 2):
        outer = ValueError("wrapper")
        outer.__cause__ = inner
        inner = outer
    # A drop deeper than the limit is not found: its own kind, not a hang.
    assert client.classify(botocore.exceptions.SSLError(endpoint_url=URL, error=inner)).kind == client.TLS_FAILED


class _Failing:
    """A client that raises ``error`` for the first ``times`` calls of one operation, then answers for real."""

    def __init__(self, real, operation: str, error: BaseException, times: int) -> None:
        self._real, self._operation, self._error, self.left, self.calls = real, operation, error, times, 0

    def __getattr__(self, name: str):
        target = getattr(self._real, name)
        if name != self._operation:
            return target

        def call(*args, **kwargs):
            self.calls += 1
            if self.left > 0:
                self.left -= 1
                raise self._error
            return target(*args, **kwargs)

        return call


@pytest.fixture
def fail_with(monkeypatch):
    """Make every new storage client fail one operation; the clients made are returned to count their calls."""
    made: list[_Failing] = []
    original = client.Storage.__init__

    def install(operation: str, error: BaseException, times: int = 10**6) -> list[_Failing]:
        def init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            self._client = _Failing(self._client, operation, error, times)
            made.append(self._client)

        monkeypatch.setattr(client.Storage, "__init__", init)
        return made

    return install


@pytest.mark.parametrize(
    ("inner", "kind", "check_id", "address"),
    [
        (VERIFY, client.CERTIFICATE, "secure", "passed"),
        (PROTOCOL, client.TLS_FAILED, "secure", "passed"),
        (EOF_, client.UNREACHABLE, "address", "failed"),
        (RESET, client.UNREACHABLE, "address", "failed"),
    ],
    ids=["verification", "protocol", "eof", "reset"],
)
def test_the_setup_check_fails_the_step_the_wrapped_error_names_and_sends_no_key(
    stand_in: StandIn, fail_with, inner, kind, check_id, address
):
    fail_with("head_bucket", wrapped(inner))
    access = AccessKey(Secret(STAND_IN_KEY_ID), Secret(STAND_IN_SECRET))
    outcome = check.ConnectionTest(
        _settings(stand_in), access, None, gate=lambda: None, changed=lambda rows: None, part_bytes=2048
    ).run()
    assert not outcome.passed and outcome.kind == kind and _failed(outcome)["id"] == check_id
    assert _states(outcome)["address"] == address
    assert stand_in.requests == []
    shown = " ".join(str(value) for row in outcome.checks for value in row.values())
    assert HOST not in shown and "mismatch" not in shown


def test_a_protocol_failure_is_not_worded_as_a_certificate_to_replace():
    said = text.failure(client.TLS_FAILED)
    assert "certificate authority" not in " ".join(said["steps"]) and "certificate" not in said["headline"]
    assert text.failure(client.CERTIFICATE)["headline"] != said["headline"]


@pytest.mark.parametrize("inner", [VERIFY, EOF_, PROTOCOL], ids=["verification", "eof", "protocol"])
def test_the_unsigned_probe_does_not_take_a_failed_handshake_for_an_answer(stand_in: StandIn, fail_with, inner):
    fail_with("head_bucket", wrapped(inner))
    with pytest.raises(client.StorageError):
        client.Storage(_settings(stand_in), None).reach()


def test_an_unsigned_refusal_is_still_an_answer(stand_in: StandIn):
    stand_in.fail(1, status=403, code="AccessDenied")
    took, _ahead = client.Storage(_settings(stand_in), None).reach()
    assert took >= 0


@pytest.fixture
def station(tmp_path: Path, stand_in: StandIn) -> Station:
    return Station(tmp_path, stand_in, clock=Clock(), come_back=lambda stops: WAIT)


def _one_take(station: Station) -> None:
    add_take(make_session(station.out), 0, "kept")
    station.set_up()
    station.service.set_auto(True)


@pytest.mark.parametrize("inner", [EOF_, CLOSED, RESET], ids=["eof", "zero-return", "reset"])
def test_a_dropped_connection_in_a_send_is_tried_again_and_stops_only_to_come_back(
    station: Station, fail_with, inner, caplog
):
    caplog.set_level(logging.DEBUG)
    _one_take(station)
    made = fail_with("put_object", wrapped(inner))
    station.service.round()
    described = station.service.describe(True)
    assert described["state"] == "stopped" and "could not be reached" in described["headline"]
    assert sum(one.calls for one in made) == station.service._settings.attempts
    assert described["again_at"] is not None
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert HOST not in logged and "reset by peer" not in logged and "violation" not in logged


def test_a_drop_that_ends_is_sent_again_and_the_take_is_uploaded(station: Station, fail_with):
    _one_take(station)
    fail_with("put_object", wrapped(EOF_), times=2)
    station.service.round()
    assert station.state() == "up_to_date"


@pytest.mark.parametrize(
    ("inner", "headline"),
    [
        (VERIFY, "The storage's certificate could not be verified."),
        (PROTOCOL, "The secure connection failed."),
    ],
    ids=["verification", "protocol"],
)
def test_a_certificate_or_protocol_failure_in_a_send_is_tried_once_and_held(
    station: Station, fail_with, inner, headline, caplog
):
    caplog.set_level(logging.DEBUG)
    _one_take(station)
    made = fail_with("put_object", wrapped(inner))
    station.service.round()
    described = station.service.describe(True)
    assert described["headline"] == headline and described["again_at"] is None
    assert sum(one.calls for one in made) == 1
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert HOST not in logged and "mismatch" not in logged and "UNSUPPORTED" not in logged


def test_without_urllibs_hostname_module_the_uploader_still_imports_and_python_verification_errors_hold():
    code = (
        "import ssl, sys, botocore.exceptions as b, botocore.httpsession, botocore.session\n"
        "sys.modules['urllib3.util.ssl_match_hostname'] = None\n"
        "from egocap_web import upload_client as c\n"
        "u = 'https://storage.example.com'\n"
        "v = c.classify(b.SSLError(endpoint_url=u, error=ssl.SSLCertVerificationError(1, 'x')))\n"
        "o = c.classify(b.SSLError(endpoint_url=u, error=ValueError('x')))\n"
        "print(v.kind, o.kind)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.split() == [client.CERTIFICATE, client.TLS_FAILED]
