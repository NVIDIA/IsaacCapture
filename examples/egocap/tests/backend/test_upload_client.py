# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The storage client against the in-process stand-in: what it sends, and how each refusal is told apart."""

from __future__ import annotations

import logging
import socket
import urllib.request
from dataclasses import replace
from pathlib import Path

import botocore.exceptions
import pytest

from egocap_web import upload_client as uc
from egocap_web import upload_settings as us
from egocap_web.upload_keychain import AccessKey, Secret
from tests.backend.conftest import STAND_IN_BUCKET, STAND_IN_KEY_ID, STAND_IN_SECRET
from tests.support.s3_stand_in import UPLOAD_ONLY, Key, StandIn


def _settings(store: StandIn, **changes) -> us.UploadSettings:
    given = {
        "endpoint": store.url,
        "bucket": STAND_IN_BUCKET,
        "kept_folder": "incoming",
        "flagged_folder": "set-aside",
        "region": store.region,
        "connect_timeout_s": 2,
        "read_timeout_s": 2,
    }
    return us.parse_settings({**given, **changes})


def _key(key_id: str = STAND_IN_KEY_ID, secret: str = STAND_IN_SECRET, token: str | None = None) -> AccessKey:
    return AccessKey(Secret(key_id), Secret(secret), Secret(token) if token is not None else None)


def _storage(store: StandIn, **options) -> uc.Storage:
    return uc.Storage(_settings(store), _key(), **options)


def _kind(call) -> uc.StorageError:
    with pytest.raises(uc.StorageError) as failed:
        call()
    # Nothing of the library's own error travels with the failure.
    assert failed.value.__cause__ is None and failed.value.__context__ is None
    return failed.value


def _client_error(code: str, status: int, date: str | None = None) -> botocore.exceptions.ClientError:
    headers = {"date": date} if date is not None else {}
    answer = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status, "HTTPHeaders": headers}}
    return botocore.exceptions.ClientError(answer, "PutObject")


@pytest.mark.parametrize(
    ("code", "status", "kind"),
    [
        ("InvalidAccessKeyId", 403, uc.KEY_UNKNOWN),
        ("InvalidToken", 400, uc.KEY_UNKNOWN),
        ("ExpiredToken", 400, uc.KEY_EXPIRED),
        ("SignatureDoesNotMatch", 403, uc.REQUEST_REFUSED),
        ("RequestTimeTooSkewed", 403, uc.CLOCK),
        ("AccessDenied", 403, uc.FORBIDDEN),
        ("NoSuchBucket", 404, uc.NO_BUCKET),
        ("SlowDown", 503, uc.BUSY),
        ("BadDigest", 400, uc.DAMAGED),
        ("NoSuchUpload", 404, uc.BROKEN_PARTS),
        # An answer with no body states only its status.
        ("403", 403, uc.FORBIDDEN),
        ("404", 404, uc.NO_BUCKET),
        ("NoSuchKey", 404, uc.UNEXPECTED),
        ("SomethingNew", 429, uc.BUSY),
        ("SomethingNew", 502, uc.BUSY),
        ("SomethingNew", 400, uc.UNEXPECTED),
    ],
)
def test_each_answer_of_the_storage_has_its_kind(code, status, kind):
    failure = uc.classify(_client_error(code, status))
    assert (failure.kind, failure.code) == (kind, code)
    assert str(failure) == f"{kind} ({code})"
    assert failure.retryable is (kind in (uc.BUSY, uc.DAMAGED, uc.BROKEN_PARTS))


def test_a_code_that_is_not_a_plain_word_is_not_passed_on():
    failure = uc.classify(_client_error("see https://storage.example.com/bucket", 400))
    assert (failure.kind, failure.code) == (uc.UNEXPECTED, "400")
    assert uc.classify(botocore.exceptions.ClientError({}, "PutObject")).code == "0"


def test_the_clients_own_failures_have_their_kinds():
    address = "https://storage.example.com"
    cases = [
        (botocore.exceptions.SSLError(endpoint_url=address, error="x"), uc.CERTIFICATE),
        (botocore.exceptions.EndpointConnectionError(endpoint_url=address), uc.UNREACHABLE),
        (botocore.exceptions.ConnectTimeoutError(endpoint_url=address), uc.UNREACHABLE),
        (botocore.exceptions.ReadTimeoutError(endpoint_url=address), uc.UNREACHABLE),
        (botocore.exceptions.ConnectionClosedError(endpoint_url=address), uc.UNREACHABLE),
        (botocore.exceptions.ProxyConnectionError(proxy_url=address), uc.UNREACHABLE),
        (botocore.exceptions.ParamValidationError(report=address), uc.UNEXPECTED),
        (RuntimeError(address), uc.UNEXPECTED),
    ]
    for error, kind in cases:
        failure = uc.classify(error)
        assert failure.kind == kind and failure.code == type(error).__name__
        assert "example.com" not in str(failure)


def test_the_clock_is_read_from_the_answers_date():
    stated = "Fri, 27 Nov 2026 12:00:00 GMT"
    at = 1795780800.0
    assert uc._clock_ahead({"date": stated}, now=lambda: at + 90) == pytest.approx(90)
    assert uc._clock_ahead({"date": "Fri, 27 Nov 2026 12:00:00"}, now=lambda: at - 30) == pytest.approx(-30)
    assert uc._clock_ahead({}) is None
    assert uc._clock_ahead({"date": "not a date"}) is None
    assert uc._clock_ahead({"date": None}) is None
    assert uc.classify(_client_error("RequestTimeTooSkewed", 403, stated)).clock_ahead_s is not None


def test_objects_are_sent_with_their_checksum_and_confirmed_by_their_tag(stand_in: StandIn):
    storage = _storage(stand_in, check_tags=True)
    tag = storage.put("incoming/Studio/a b/ü.bin", b"hello")
    assert tag == uc.md5_of(b"hello").hex()
    assert stand_in.objects[(STAND_IN_BUCKET, "incoming/Studio/a b/ü.bin")] == b"hello"
    sent = stand_in.requests[-1][2]
    assert "content-md5" in sent and "authorization" in sent
    # Nothing but the classic checksum: the library's newer checksum headers are not sent.
    assert not any(name.startswith("x-amz-checksum") or name == "x-amz-sdk-checksum-algorithm" for name in sent)


def test_a_damaged_arrival_is_refused_and_can_be_tried_again(stand_in: StandIn):
    storage = _storage(stand_in, check_tags=True)
    stand_in.damage_next = 1
    failure = _kind(lambda: storage.put("incoming/a", b"hello"))
    assert (failure.kind, failure.code, failure.retryable) == (uc.DAMAGED, "BadDigest", True)
    assert stand_in.names(STAND_IN_BUCKET) == []
    storage.put("incoming/a", b"hello")
    # A checksum stated on purpose that does not match is refused the same way.
    assert _kind(lambda: storage.put("incoming/b", b"hello", checksum=uc.md5_of(b"other"))).kind == uc.DAMAGED


def test_a_storage_that_does_not_check_is_caught_by_the_tag(stand_in: StandIn):
    stand_in.checks_content = False
    stand_in.damage_next = 1
    failure = _kind(lambda: _storage(stand_in, check_tags=True).put("incoming/a", b"hello"))
    assert (failure.kind, failure.code) == (uc.DAMAGED, "TagMismatch")
    # Where tags are not checksums they are not compared.
    stand_in.tags_are_checksums = False
    assert _storage(stand_in).put("incoming/a", b"hello") == "opaque-5"


def test_a_file_is_sent_in_parts_joined_and_confirmed(stand_in: StandIn):
    storage = _storage(stand_in, check_tags=True)
    parts = [b"a" * 700, b"b" * 700, b"c" * 10]
    attempt = storage.start_parts("incoming/big.mp4")
    tags = [storage.put_part("incoming/big.mp4", attempt, number, part) for number, part in enumerate(parts, 1)]
    assert tags == [uc.md5_of(part).hex() for part in parts]
    joined = storage.finish_parts("incoming/big.mp4", attempt, tags, [uc.md5_of(part) for part in parts])
    assert joined == uc.parts_tag([uc.md5_of(part) for part in parts]) and joined.endswith("-3")
    assert stand_in.objects[(STAND_IN_BUCKET, "incoming/big.mp4")] == b"".join(parts)
    assert stand_in.parts == {}


def test_an_abandoned_file_leaves_nothing_behind(stand_in: StandIn):
    storage = _storage(stand_in)
    attempt = storage.start_parts("incoming/big.mp4")
    storage.put_part("incoming/big.mp4", attempt, 1, b"a" * 100)
    storage.abandon_parts("incoming/big.mp4", attempt)
    assert stand_in.parts == {} and stand_in.names(STAND_IN_BUCKET) == []
    failure = _kind(lambda: storage.put_part("incoming/big.mp4", attempt, 2, b"b"))
    assert (failure.kind, failure.retryable) == (uc.BROKEN_PARTS, True)


def test_objects_are_listed_page_by_page_and_removed(stand_in: StandIn):
    storage = _storage(stand_in)
    for index in range(5):
        storage.put(f"incoming/take/{index}", b"x" * (index + 1))
    storage.put("set-aside/other", b"x")
    stand_in.page_size = 2
    assert storage.sizes("incoming/take/") == {f"incoming/take/{index}": index + 1 for index in range(5)}
    assert storage.sizes("nothing/") == {}
    storage.delete("incoming/take/0")
    assert "incoming/take/0" not in stand_in.names(STAND_IN_BUCKET)


def test_reaching_the_storage_needs_no_key_and_tells_the_clock(stand_in: StandIn):
    stand_in.clock_ahead_s = 3600
    took, ahead = uc.Storage(_settings(stand_in), None).reach()
    assert 0 <= took < 2 and ahead == pytest.approx(-3600, abs=5)
    # No key was sent to an address nobody has vouched for yet.
    assert stand_in.signed_requests() == []
    stand_in.clock_ahead_s = 0
    took, ahead = _storage(stand_in).reach()
    assert ahead == pytest.approx(0, abs=5)


def test_no_answer_and_an_unverified_storage_are_told_apart(
    stand_in: StandIn, tls_stand_in: StandIn, tmp_path: Path, test_authority
):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{taken.getsockname()[1]}"
    nowhere = uc.Storage(_settings(stand_in, endpoint=closed), None)
    assert _kind(nowhere.reach).kind == uc.UNREACHABLE
    stand_in.fail(1, hang=3.0)
    assert _kind(uc.Storage(_settings(stand_in), None).reach).kind == uc.UNREACHABLE
    stand_in.fail(1, cut=True)
    assert _kind(lambda: _storage(stand_in).put("incoming/a", b"x")).kind == uc.UNREACHABLE
    # A certificate signed by an authority this computer does not know: no key is sent, nothing is skipped.
    untrusted = uc.Storage(_settings(tls_stand_in), None)
    assert _kind(untrusted.reach).kind == uc.CERTIFICATE
    assert (
        _kind(lambda: uc.Storage(_settings(tls_stand_in), _key()).put("incoming/a", b"x")).kind == uc.CERTIFICATE
    )
    assert tls_stand_in.requests == []
    # With the authority's file the same storage is reached and written to.
    authority = tmp_path / "authority.pem"
    test_authority.cert_pem.write_to_path(str(authority))
    uc.Storage(_settings(tls_stand_in), None, authority).reach()
    uc.Storage(_settings(tls_stand_in), _key(), authority, check_tags=True).put("incoming/a", b"hello")
    assert tls_stand_in.objects[(STAND_IN_BUCKET, "incoming/a")] == b"hello"


def test_each_refusal_of_a_key_is_told_apart(stand_in: StandIn):
    settings = _settings(stand_in)
    assert uc.Storage(settings, _key()).check_key("incoming/") is True
    stand_in.keys["upload-only"] = Key("upload-only-secret", may=UPLOAD_ONLY)
    assert uc.Storage(settings, _key("upload-only", "upload-only-secret")).check_key("incoming/") is False
    assert _kind(lambda: uc.Storage(settings, _key("nobody")).check_key("incoming/")).kind == uc.KEY_UNKNOWN
    assert (
        _kind(lambda: uc.Storage(settings, _key(secret="wrong")).check_key("incoming/")).kind == uc.REQUEST_REFUSED
    )
    wrong_region = uc.Storage(replace(settings, region="region-9"), _key())
    assert _kind(lambda: wrong_region.check_key("incoming/")).kind == uc.REQUEST_REFUSED
    stand_in.keys["dated"] = Key("dated-secret", token="dated-token", expired=True)
    dated = uc.Storage(settings, _key("dated", "dated-secret", "dated-token"))
    assert _kind(lambda: dated.check_key("incoming/")).kind == uc.KEY_EXPIRED
    assert (
        _kind(lambda: uc.Storage(settings, _key("dated", "dated-secret", "other")).check_key("x")).kind
        == uc.KEY_UNKNOWN
    )
    stand_in.keys["dated"].expired = False
    assert dated.check_key("incoming/") is True
    stand_in.clock_ahead_s = -2000
    skewed = _kind(lambda: uc.Storage(settings, _key()).check_key("incoming/"))
    assert skewed.kind == uc.CLOCK and skewed.clock_ahead_s == pytest.approx(2000, abs=5)
    stand_in.clock_ahead_s = 0
    missing = uc.Storage(replace(settings, bucket="example-missing"), _key())
    assert _kind(lambda: missing.check_key("incoming/")).kind == uc.NO_BUCKET
    stand_in.keys[STAND_IN_KEY_ID].no_writing_under = ("set-aside/",)
    assert _kind(lambda: uc.Storage(settings, _key()).put("set-aside/a", b"x")).kind == uc.FORBIDDEN
    stand_in.fail(1, status=503, code="SlowDown")
    busy = _kind(lambda: uc.Storage(settings, _key()).put("incoming/a", b"x"))
    assert (busy.kind, busy.retryable) == (uc.BUSY, True)


def test_nothing_of_the_environment_reaches_the_client(stand_in: StandIn, monkeypatch, tmp_path: Path):
    poisoned = tmp_path / "config"
    poisoned.write_text(
        "[default]\nregion = region-9\ns3 =\n  addressing_style = virtual\nendpoint_url = http://127.0.0.1:9\n"
        "[profile other]\nregion = region-8\n"
    )
    credentials = tmp_path / "credentials"
    # The names a client library reads its key from, put together here: this file holds no line that sets one.
    names = ("ACCESS_KEY_ID", "SECRET_ACCESS_KEY", "SESSION_TOKEN")
    lines = [f"aws_{name.lower()} = from-file" for name in names[:2]]
    credentials.write_text("[default]\n" + "\n".join(lines) + "\n")
    for name, value in {
        **{f"AWS_{name}": "from-environment" for name in names},
        "AWS_DEFAULT_REGION": "region-9",
        "AWS_REGION": "region-9",
        "AWS_ENDPOINT_URL": "http://127.0.0.1:9",
        "AWS_ENDPOINT_URL_S3": "http://127.0.0.1:9",
        "AWS_CA_BUNDLE": str(tmp_path / "no-such-bundle.pem"),
        "REQUESTS_CA_BUNDLE": str(tmp_path / "no-such-bundle.pem"),
        "AWS_PROFILE": "other",
        "AWS_CONFIG_FILE": str(poisoned),
        "AWS_SHARED_CREDENTIALS_FILE": str(credentials),
        "AWS_RETRY_MODE": "adaptive",
        "AWS_MAX_ATTEMPTS": "9",
        "AWS_REQUEST_CHECKSUM_CALCULATION": "when_supported",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "ALL_PROXY": "http://127.0.0.1:9",
        "http_proxy": "http://127.0.0.1:9",
        "NO_PROXY": "",
    }.items():
        monkeypatch.setenv(name, value)
    storage = _storage(stand_in, check_tags=True)
    storage.put("incoming/a", b"hello")
    assert storage.check_key("incoming/") is True
    # The stand-in checks the signature: it was made with the station's key and region, and sent directly.
    assert all(STAND_IN_KEY_ID in request[2]["authorization"] for request in stand_in.signed_requests())
    assert not any("x-amz-security-token" in request[2] for request in stand_in.requests)
    assert not any(name.startswith("x-amz-checksum") for request in stand_in.requests for name in request[2])
    # One try per call, whatever the environment asks for.
    stand_in.fail(5, status=503, code="SlowDown")
    before = len(stand_in.requests)
    assert _kind(lambda: storage.put("incoming/b", b"x")).kind == uc.BUSY
    assert len(stand_in.requests) == before + 1


def test_the_proxy_is_the_stations_choice_and_never_used_for_a_plain_address(
    stand_in: StandIn, tls_stand_in: StandIn, monkeypatch
):
    monkeypatch.setattr(
        urllib.request,
        "getproxies",
        lambda: {"https": "http://proxy.example.com:3128", "ftp": "http://other.example.com"},
    )
    # What this computer says of hosts reached without its proxy is given too, so the test is the same anywhere.
    without_proxy: list[str] = []
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda host: host in without_proxy)
    secure = replace(_settings(stand_in), endpoint="https://storage.example.com")
    assert uc._proxies(secure) == {}
    assert uc._proxies(replace(secure, proxy="system")) == {"https": "http://proxy.example.com:3128"}
    # A storage this computer reaches without its proxy is reached directly; a proxy the station names is not
    # this computer's setting, and is used whatever that list says.
    without_proxy.append("storage.example.com")
    assert uc._proxies(replace(secure, proxy="system")) == {}
    assert uc._proxies(replace(secure, proxy="http://proxy.example.com:8080")) != {}
    without_proxy.clear()
    chosen = "http://proxy.example.com:8080"
    assert uc._proxies(replace(secure, proxy=chosen)) == {"http": chosen, "https": chosen}
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{taken.getsockname()[1]}"
    # A proxy that is set is used: one that does not answer makes a secure storage unreachable.
    through_dead_proxy = uc.Storage(replace(_settings(tls_stand_in), proxy=dead), _key())
    assert _kind(lambda: through_dead_proxy.put("incoming/a", b"x")).kind == uc.UNREACHABLE
    assert tls_stand_in.requests == []
    # An unencrypted address is never sent through a proxy, which would read the key's ID and its token.
    plain = _settings(stand_in)
    for proxy in (dead, "system"):
        assert uc._proxies(replace(plain, proxy=proxy)) == {}
    uc.Storage(replace(plain, proxy=dead), _key()).put("incoming/a", b"x")
    assert stand_in.objects[(STAND_IN_BUCKET, "incoming/a")] == b"x"


@pytest.mark.parametrize("scheme", ["HTTP", "Http", "hTTp"])
def test_a_plain_address_written_with_capitals_is_as_plain_and_reaches_no_proxy(stand_in: StandIn, scheme):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    listener.settimeout(0.2)
    try:
        proxy = f"http://127.0.0.1:{listener.getsockname()[1]}"
        typed = stand_in.url.replace("http", scheme, 1)
        # As a station saves it: the settings are parsed, and so written in lower case.
        saved = _settings(stand_in, endpoint=typed, proxy=proxy)
        assert saved.endpoint == stand_in.url and uc._proxies(saved) == {}
        uc.Storage(saved, _key()).put("incoming/plain", b"x")
        assert stand_in.objects[(STAND_IN_BUCKET, "incoming/plain")] == b"x"
        # And whatever spelling reaches the client, it asks the parsed scheme: the proxy hears nothing.
        as_typed = replace(saved, endpoint=typed)
        assert uc._proxies(as_typed) == {}
        uc.Storage(as_typed, _key()).put("incoming/as-typed", b"y")
        assert stand_in.objects[(STAND_IN_BUCKET, "incoming/as-typed")] == b"y"
        with pytest.raises(TimeoutError):
            listener.accept()
    finally:
        listener.close()


def test_the_client_is_built_from_the_settings(stand_in: StandIn):
    settings = _settings(
        stand_in, addressing_style="virtual", parts_at_once=7, connect_timeout_s=3, read_timeout_s=9
    )
    config = uc.Storage(settings, _key())._client.meta.config
    assert config.s3["addressing_style"] == "virtual" and config.max_pool_connections == 9
    assert (config.connect_timeout, config.read_timeout) == (3, 9)
    assert config.signature_version == "s3v4" and config.region_name == stand_in.region
    assert config.retries["total_max_attempts"] == 1


def test_the_pace_schedules_each_taker_after_the_one_before():
    now, slept = [100.0], []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    pace = uc.Pace(1000, clock=lambda: now[0], sleep=sleep)
    assert pace.limited
    pace.take(500)
    pace.take(500)
    pace.take(0)
    pace.take(250)
    assert slept == [pytest.approx(0.5), pytest.approx(0.5)]
    unlimited = uc.Pace(0, clock=lambda: now[0], sleep=sleep)
    unlimited.take(10**9)
    assert not unlimited.limited and len(slept) == 2


def test_a_paced_body_is_read_in_blocks_and_can_be_rewound():
    taken: list[int] = []
    pace = uc.Pace(1)
    pace.take = taken.append
    body = uc._PacedBody(b"0123456789", pace)
    assert (len(body), body.read(4), body.tell()) == (10, b"0123", 4)
    assert body.read() == b"456789" and body.read(4) == b""
    assert body.seek(0) == 0 and body.read(None) == b"0123456789"
    assert body.seek(-3, 2) == 7 and body.seek(1, 1) == 8 and body.seek(-99) == 0
    assert taken == [4, 6, 0, 10]


def test_a_speed_limit_holds_what_is_sent(stand_in: StandIn):
    slept: list[float] = []
    pace = uc.Pace(4096, sleep=slept.append)
    storage = uc.Storage(_settings(stand_in), _key(), check_tags=True, pace=pace)
    storage.put("incoming/a", b"x" * 20_000)
    assert stand_in.objects[(STAND_IN_BUCKET, "incoming/a")] == b"x" * 20_000
    assert sum(slept) > 1.0
    # The limit of the settings is in megabytes a second.
    limited = uc.Storage(_settings(stand_in, speed_limit_mb_s=2), _key())
    assert limited._pace._rate == 2 * 1024 * 1024 and not _storage(stand_in)._pace.limited


def test_the_certificates_remaining_days_are_told_only_for_a_direct_secure_address(
    stand_in: StandIn, tls_stand_in: StandIn, tmp_path: Path, test_authority
):
    authority = tmp_path / "authority.pem"
    test_authority.cert_pem.write_to_path(str(authority))
    secure = _settings(tls_stand_in)
    assert uc.certificate_days_left(secure, authority) > 30
    assert uc.certificate_days_left(_settings(stand_in), authority) is None
    assert uc.certificate_days_left(replace(secure, proxy="system"), authority) is None
    # Not verified, or not there: the date is simply not told.
    assert uc.certificate_days_left(secure, None) is None
    tls_stand_in.close()
    assert uc.certificate_days_left(secure, authority, timeout=0.5) is None


def test_the_librarys_own_logging_is_off_and_ours_names_nothing(stand_in: StandIn, caplog):
    assert logging.getLogger("botocore").getEffectiveLevel() > logging.CRITICAL
    assert logging.getLogger("urllib3.connectionpool").getEffectiveLevel() > logging.CRITICAL
    with caplog.at_level(logging.DEBUG):
        storage = _storage(stand_in)
        storage.put("incoming/marked-object-name", b"x")
        stand_in.fail(1, status=503, code="SlowDown")
        _kind(lambda: storage.put("incoming/marked-object-name", b"x"))
        _kind(lambda: uc.Storage(_settings(stand_in), _key("nobody")).check_key("incoming/"))
    assert "the storage request put_object failed: busy (SlowDown)" in caplog.text
    for value in (
        # The storage's address as host and port together: its port alone is a number like any other.
        f"127.0.0.1:{stand_in.port}",
        STAND_IN_BUCKET,
        "marked-object-name",
        STAND_IN_KEY_ID,
        STAND_IN_SECRET,
        "nobody",
    ):
        assert value not in caplog.text


def test_a_level_set_on_the_librarys_loggers_or_on_the_root_still_reaches_no_handler(stand_in: StandIn):
    stand_in.keys["dated"] = Key("dated-secret", token="marked-session-token")
    for name in ("botocore", "urllib3"):
        library = logging.getLogger(name)
        assert library.propagate is False and any(isinstance(h, logging.NullHandler) for h in library.handlers)

    class Collect(logging.Handler):
        """What a log file or a console attached to the root logger would be handed."""

        def __init__(self) -> None:
            super().__init__(logging.DEBUG)
            self.lines: list[str] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.lines.append(f"{record.name}: {record.getMessage()}")

    # The test runner's own capture hooks into every logger, so the root is given a handler of this test's own.
    collected, root = Collect(), logging.getLogger()
    hostile = [
        "botocore.endpoint",
        "botocore.auth",
        "botocore.parsers",
        "urllib3.connectionpool",
        "botocore",
        "urllib3",
    ]
    before = {name: logging.getLogger(name).level for name in ("", *hostile)}
    root.addHandler(collected)
    try:
        # What a logging configuration, a verbose switch or one debugging line does.
        for name in ("", *hostile):
            logging.getLogger(name).setLevel(logging.DEBUG)
        storage = uc.Storage(_settings(stand_in), _key("dated", "dated-secret", "marked-session-token"))
        storage.put("incoming/marked-object-name", b"x")
        storage.check_key("incoming/")
        stand_in.fail(1, status=503, code="SlowDown")
        _kind(lambda: storage.put("incoming/marked-object-name", b"x"))
    finally:
        root.removeHandler(collected)
        for name, level in before.items():
            logging.getLogger(name).setLevel(level)
    said = "\n".join(collected.lines)
    # This module's own line arrived, so the handler was listening; nothing of the library's did.
    assert "the storage request put_object failed: busy (SlowDown)" in said
    assert not [line for line in collected.lines if line.startswith(("botocore", "urllib3"))]
    address = f"127.0.0.1:{stand_in.port}"
    for value in ("marked-session-token", "dated", address, STAND_IN_BUCKET, "marked-object-name"):
        assert value not in said


def _pages(storage: uc.Storage, monkeypatch, pages: list[dict]) -> list[dict]:
    """Make the storage answer each listing request with the next of ``pages``; returns the requests made."""
    asked: list[dict] = []
    answers = iter(pages)

    def call(operation, **arguments):
        asked.append(arguments)
        return next(answers)

    monkeypatch.setattr(storage, "_call", call)
    return asked


def test_a_listing_reports_how_many_pages_it_took(stand_in: StandIn):
    storage = _storage(stand_in)
    stand_in.buckets.add(STAND_IN_BUCKET)
    for index in range(5):
        stand_in.objects[(STAND_IN_BUCKET, f"take/{index}")] = b"x" * (index + 1)
    stand_in.page_size = 2
    found, pages = storage.listing("take/")
    assert pages == 3 and found == {f"take/{index}": index + 1 for index in range(5)}


@pytest.mark.parametrize("token", [None, ""])
def test_a_truncated_listing_with_no_continuation_is_a_listing_error(stand_in: StandIn, monkeypatch, token):
    storage = _storage(stand_in)
    page = {"IsTruncated": True, "Contents": [{"Key": "take/a", "Size": 1}]}
    if token is not None:
        page["NextContinuationToken"] = token
    _pages(storage, monkeypatch, [page])
    failure = _kind(lambda: storage.sizes("take/"))
    assert (failure.kind, failure.code) == (uc.UNEXPECTED, "ListingIncomplete") and not failure.retryable


def test_a_listing_that_repeats_a_continuation_is_a_listing_error_and_not_a_loop(stand_in: StandIn, monkeypatch):
    storage = _storage(stand_in)
    page = {"IsTruncated": True, "NextContinuationToken": "same", "Contents": [{"Key": "take/a", "Size": 1}]}
    asked = _pages(storage, monkeypatch, [page, page, page])
    failure = _kind(lambda: storage.sizes("take/"))
    assert failure.code == "ListingIncomplete" and len(asked) == 2


@pytest.mark.parametrize("sizes", [(1, 2), (2, 1)])
def test_one_name_with_two_sizes_across_pages_is_a_listing_error_in_either_order(
    stand_in: StandIn, monkeypatch, sizes
):
    storage = _storage(stand_in)
    first = {"IsTruncated": True, "NextContinuationToken": "t", "Contents": [{"Key": "take/a", "Size": sizes[0]}]}
    last = {"IsTruncated": False, "Contents": [{"Key": "take/a", "Size": sizes[1]}]}
    _pages(storage, monkeypatch, [first, last])
    assert _kind(lambda: storage.sizes("take/")).code == "ListingIncomplete"


def test_one_name_listed_twice_with_the_same_size_is_harmless(stand_in: StandIn, monkeypatch):
    storage = _storage(stand_in)
    first = {"IsTruncated": True, "NextContinuationToken": "t", "Contents": [{"Key": "take/a", "Size": 4}]}
    last = {"IsTruncated": False, "Contents": [{"Key": "take/a", "Size": 4}]}
    _pages(storage, monkeypatch, [first, last])
    assert storage.sizes("take/") == {"take/a": 4}
