# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The client of the remote storage: an S3-compatible store reached with the station's settings and key.

Everything the client is told comes from the station's settings and the key it is handed. The process's
environment, a client configuration file and a credentials file in the home directory are not read, so an upload
can only go where the station was pointed, with the key the station was given. The storage's certificate is
always verified.

Each operation of the storage is called by itself (one object, one part, completing or abandoning a file sent in
parts), so the caller can wait between parts and can abandon a file cleanly. Whatever is sent carries a checksum
of its content, which the storage compares on arrival.

No text from the client library or the storage leaves this module: an error message of the library holds the
address, and the storage's holds the bucket and the object's name. A failure is raised as a
:class:`StorageError` that carries only its kind, the storage's own short code and, when the storage stated its
time, how far this computer's clock is from it.

Importing this module switches the ``botocore`` and ``urllib3`` loggers off for the whole process, for every
other user of those libraries too: see the comment where it is done.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import logging
import socket
import ssl
import threading
import time
import urllib.request
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import botocore.config
import botocore.exceptions
import botocore.httpsession
import botocore.session
from botocore import UNSIGNED

try:
    from urllib3.util.ssl_match_hostname import CertificateError as HostnameMismatch
except ImportError:  # a urllib3 without it: only Python's own verification error is then recognised
    HostnameMismatch = ssl.SSLCertVerificationError

from .upload_keychain import AccessKey
from .upload_kinds import (
    BROKEN_PARTS,
    BUSY,
    CERTIFICATE,
    CLOCK,
    DAMAGED,
    FORBIDDEN,
    KEY_EXPIRED,
    KEY_UNKNOWN,
    NO_BUCKET,
    REQUEST_REFUSED,
    RETRYABLE,
    TLS_FAILED,
    UNEXPECTED,
    UNREACHABLE,
)
from .upload_settings import UploadSettings

logger = logging.getLogger("isaaccapture.egocap.upload_client")

_KIND_OF_CODE = {
    "InvalidAccessKeyId": KEY_UNKNOWN,
    "InvalidClientTokenId": KEY_UNKNOWN,
    "InvalidToken": KEY_UNKNOWN,
    "ExpiredToken": KEY_EXPIRED,
    "ExpiredTokenException": KEY_EXPIRED,
    "TokenRefreshRequired": KEY_EXPIRED,
    "SignatureDoesNotMatch": REQUEST_REFUSED,
    "AuthorizationHeaderMalformed": REQUEST_REFUSED,
    "RequestTimeTooSkewed": CLOCK,
    "RequestExpired": CLOCK,
    "AccessDenied": FORBIDDEN,
    "AllAccessDisabled": FORBIDDEN,
    "AccountProblem": FORBIDDEN,
    "NoSuchBucket": NO_BUCKET,
    "SlowDown": BUSY,
    "ServiceUnavailable": BUSY,
    "Throttling": BUSY,
    "ThrottlingException": BUSY,
    "TooManyRequests": BUSY,
    "RequestLimitExceeded": BUSY,
    "InternalError": BUSY,
    "RequestTimeout": BUSY,
    "OperationAborted": BUSY,
    "BadDigest": DAMAGED,
    "InvalidDigest": DAMAGED,
    "XAmzContentSHA256Mismatch": DAMAGED,
    "IncompleteBody": DAMAGED,
    "NoSuchUpload": BROKEN_PARTS,
    "InvalidPart": BROKEN_PARTS,
    "InvalidPartOrder": BROKEN_PARTS,
    "EntityTooSmall": BROKEN_PARTS,
}

#: The answers a storage gives while it cannot serve a request for now, by their status. Any other status of 500
#: or above (not implemented, out of room) is one that waiting does not cure.
_PASSING_STATUSES = frozenset({429, 500, 502, 503, 504})
#: The storage's own codes for "later": the ones the table above takes for busy.
_LATER_CODES = frozenset(code for code, kind in _KIND_OF_CODE.items() if kind == BUSY)
#: The statuses such a code can come with. With any other (a 403, a 404) the answer says two things at once, and
#: it is not taken for "later".
_LATER_STATUSES = _PASSING_STATUSES | {400, 408, 409}
#: Codes that only say the status again in words, as a gateway in front of a storage writes them. Beside these,
#: an answer with no code, or with the status itself as its code (what the client gives for an empty or a
#: non-XML body), names nothing but its status either.
_RESTATES_STATUS = {
    429: frozenset({"TooManyRequests"}),
    500: frozenset({"InternalError", "InternalServerError"}),
    502: frozenset({"BadGateway"}),
    503: frozenset({"ServiceUnavailable"}),
    504: frozenset({"GatewayTimeout"}),
}
#: What the client raises when the network or the storage gave no answer: the name was not found or nothing
#: listens, no connection or no answer in time, a connection closed part-way. A proxy that refused is not
#: among them: whether that passes cannot be told from here.
_PASSING_ERRORS = (
    botocore.exceptions.EndpointConnectionError,
    botocore.exceptions.ConnectTimeoutError,
    botocore.exceptions.ReadTimeoutError,
    botocore.exceptions.ConnectionClosedError,
)

#: The most parts the storage protocol allows one file.
MAX_PARTS = 10_000

# The client library's own loggers quote addresses, request headers and the session token at their lower levels.
# They are cut off here for the whole process: switched off by level, and kept from passing anything on, so that
# a level set on one of their children or on the root (a logging configuration, a verbose switch) still reaches
# no handler. This module logs kinds and codes itself.
for _name in ("botocore", "urllib3"):
    _library = logging.getLogger(_name)
    _library.setLevel(logging.CRITICAL + 1)
    _library.propagate = False
    _library.addHandler(logging.NullHandler())


class StorageError(Exception):
    """One failed request, without any of its text.

    ``kind`` is one of this module's kinds, ``code`` the storage's own short code or the name of the client's
    error, and ``clock_ahead_s`` how many seconds this computer's clock is ahead of the storage's (negative when
    behind) when the answer stated the storage's time. ``passes_by_itself`` is whether the cause is one that
    only waiting cures (no network, a storage that is busy or down for now): false unless what was raised is
    known to be of that sort.
    """

    def __init__(
        self, kind: str, code: str, clock_ahead_s: float | None = None, *, passes_by_itself: bool = False
    ) -> None:
        """Keep the facts; the message is kind and code, which name nothing of the destination."""
        super().__init__(f"{kind} ({code})")
        self.kind = kind
        self.code = code
        self.clock_ahead_s = clock_ahead_s
        self.passes_by_itself = passes_by_itself

    @property
    def retryable(self) -> bool:
        """Whether trying the same request again can succeed without anyone changing anything."""
        return self.kind in RETRYABLE


def _clock_ahead(headers: Any, now: Callable[[], float] = time.time) -> float | None:
    """How far this computer's clock is ahead of the time an answer's ``Date`` header states, in seconds."""
    try:
        stated = parsedate_to_datetime(headers["date"])
    except (KeyError, TypeError, ValueError):
        return None
    if stated.tzinfo is None:
        stated = stated.replace(tzinfo=datetime.timezone.utc)
    return now() - stated.timestamp()


def _short(code: str) -> str:
    """The storage's code when it is a plain word, as its codes are; anything else is not passed on."""
    return code if code.isascii() and code.isalnum() and len(code) <= 64 else ""


def _passes_by_itself(code: str, status: int) -> bool:
    """Whether a busy answer is one that waiting cures, by its code and status together.

    A code for "later" with a status that can mean later; or a status for "later" whose code names nothing
    else: none, the status itself, or the status in words. A code this table does not know is not taken for
    "later" whatever its status: a storage can report a key, a quota or an account that way.
    """
    if code in _LATER_CODES:
        return status in _LATER_STATUSES
    says_nothing_else = code in ("", str(status)) or code in _RESTATES_STATUS.get(status, ())
    return status in _PASSING_STATUSES and says_nothing_else


#: What a secure connection raises when the peer is gone rather than untrusted: a close without the protocol's
#: goodbye, a clean close mid-request, a reset or an aborted socket, a pipe that broke.
_DROPPED = (
    ssl.SSLEOFError,
    ssl.SSLZeroReturnError,
    ConnectionResetError,
    ConnectionAbortedError,
    BrokenPipeError,
    EOFError,
)
#: The most errors looked at in one chain, so a pathological one cannot make a failure slow to classify.
_CHAIN_LIMIT = 16


def _chain(error: BaseException) -> list[BaseException]:
    """The error and every error it holds, outermost first: what it was raised from or while handling, what the
    client library kept as its ``error``, and any error among its arguments. Each is visited once."""
    seen: dict[int, BaseException] = {}
    waiting = [error]
    while waiting and len(seen) < _CHAIN_LIMIT:
        found = waiting.pop(0)
        if id(found) in seen:
            continue
        seen[id(found)] = found
        held = [found.__cause__, found.__context__, getattr(found, "kwargs", {}).get("error"), *found.args]
        waiting.extend(item for item in held if isinstance(item, BaseException))
    return list(seen.values())


def _classify_tls(error: botocore.exceptions.SSLError) -> StorageError:
    """The failure of a secure connection, told apart by the error underneath the client library's wrapper,
    which says "SSL" for a bad certificate and for a connection that was cut alike.

    A failed verification stays a certificate problem. A connection the peer dropped is no answer, like any
    other: it is tried again. Anything else is a failure of the secure connection that is not one of those.
    Verification is never relaxed, and only the name of the deciding class is kept.
    """
    nested = _chain(error)
    for found in nested:
        # Checked first: a verification failure that is also wrapped in a reset is still a verification failure.
        # urllib3 raises its own hostname mismatch, a ValueError, and wraps it in its SSLError.
        if isinstance(found, (ssl.SSLCertVerificationError, HostnameMismatch)):
            return StorageError(CERTIFICATE, type(found).__name__)
    for found in nested:
        if isinstance(found, _DROPPED):
            return StorageError(UNREACHABLE, type(found).__name__, passes_by_itself=True)
    return StorageError(TLS_FAILED, type(error).__name__)


def classify(error: BaseException) -> StorageError:
    """The :class:`StorageError` for whatever a request raised. The original is not chained by the caller,
    so its text stays out of every log and traceback."""
    if isinstance(error, botocore.exceptions.ClientError):
        answer = error.response
        code = str(answer.get("Error", {}).get("Code", ""))
        meta = answer.get("ResponseMetadata", {})
        status = meta.get("HTTPStatusCode", 0)
        kind = _KIND_OF_CODE.get(code)
        if kind is None:
            # An answer without a body (to a question that has none) carries its status in place of a code.
            by_status = {403: FORBIDDEN, 404: NO_BUCKET if code in ("404", "NotFound") else UNEXPECTED, 429: BUSY}
            kind = by_status.get(status, BUSY if status >= 500 else UNEXPECTED)
        passes = kind == BUSY and _passes_by_itself(code, status)
        ahead = _clock_ahead(meta.get("HTTPHeaders", {}))
        return StorageError(kind, _short(code) or str(status), ahead, passes_by_itself=passes)
    name = type(error).__name__
    if isinstance(error, botocore.exceptions.SSLError):
        return _classify_tls(error)
    if isinstance(error, (botocore.exceptions.HTTPClientError, botocore.exceptions.ConnectionError)):
        # No answer, an answer cut short, a proxy that refused: all of them are "could not be reached".
        return StorageError(UNREACHABLE, name, passes_by_itself=isinstance(error, _PASSING_ERRORS))
    return StorageError(UNEXPECTED, name)


class _NoAmbientConfiguration(botocore.session.Session):
    """A client session that reads no configuration or credentials file, whatever the environment names."""

    def get_scoped_config(self) -> dict[str, Any]:
        """No profile's values: every setting of the client is given by the station."""
        return {}

    @property
    def full_config(self) -> dict[str, Any]:
        """No file's content."""
        return {"profiles": {}}


def _proxies(settings: UploadSettings) -> dict[str, str]:
    """The proxies the client uses. An empty mapping is "none": it also stops the client from reading the
    environment's proxy variables itself."""
    # Never for an unencrypted address: a proxy would be handed the key's ID and its token in the clear. Such
    # an address is accepted only for this computer itself, which needs no proxy.
    if settings.proxy == "none" or urlsplit(settings.endpoint).scheme != "https":
        return {}
    if settings.proxy == "system":
        # This computer's settings also say which hosts are reached without its proxy; the storage may be one.
        if urllib.request.proxy_bypass(urlsplit(settings.endpoint).hostname or ""):
            return {}
        found = urllib.request.getproxies()
        return {scheme: found[scheme] for scheme in ("http", "https") if scheme in found}
    return {"http": settings.proxy, "https": settings.proxy}


def _make_client(settings: UploadSettings, key: AccessKey | None, ca_file: Path | None) -> Any:
    """The client library's client for the station's storage; unsigned when no key is given."""
    config = botocore.config.Config(
        region_name=settings.region,
        signature_version="s3v4" if key is not None else UNSIGNED,
        s3={"addressing_style": settings.addressing_style, "use_arn_region": False},
        connect_timeout=settings.connect_timeout_s,
        read_timeout=settings.read_timeout_s,
        # One try per call: retrying, and saying so to the operator, is the uploader's own.
        retries={"total_max_attempts": 1},
        proxies=_proxies(settings),
        max_pool_connections=settings.parts_at_once + 2,
        # The classic content checksum is sent with every object and part; the library adds none of its own.
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
        ignore_configured_endpoint_urls=True,
        use_dualstack_endpoint=False,
        use_fips_endpoint=False,
        defaults_mode="legacy",
    )
    session = _NoAmbientConfiguration()
    if key is not None:
        # Handed to the session itself, which then looks nowhere else for a key. An unsigned client asks for none.
        session.set_credentials(
            key.key_id.reveal(), key.secret.reveal(), key.token.reveal() if key.token is not None else None
        )
    return session.create_client(
        "s3",
        endpoint_url=settings.endpoint,
        # Always a file of authorities, named here: verification cannot be switched off or redirected.
        verify=str(ca_file) if ca_file is not None else botocore.httpsession.where(),
        config=config,
    )


class Pace:
    """Holds what is sent to a number of bytes a second, across every thread that sends."""

    def __init__(
        self,
        bytes_per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """``bytes_per_second`` of zero or less is no limit."""
        self._rate = bytes_per_second
        self._clock = clock
        self._sleep = sleep
        self._guard = threading.Lock()
        self._free_at = 0.0

    def take(self, count: int) -> None:
        """Wait until ``count`` more bytes may be sent."""
        if self._rate <= 0 or count <= 0:
            return
        with self._guard:
            now = self._clock()
            # Each taker is scheduled after the one before it, so the total never exceeds the rate.
            start = max(self._free_at, now)
            self._free_at = start + count / self._rate
        if start > now:
            self._sleep(start - now)

    @property
    def limited(self) -> bool:
        """Whether there is a limit at all."""
        return self._rate > 0


class _PacedBody:
    """Bytes handed to the client a block at a time, each block waited for at the pace."""

    def __init__(self, data: bytes, pace: Pace) -> None:
        """``data`` is one object or one part, already in memory."""
        self._data = data
        self._pace = pace
        self._at = 0

    def read(self, amount: int | None = -1) -> bytes:
        """The next block, once the pace allows it."""
        end = len(self._data) if amount is None or amount < 0 else min(len(self._data), self._at + amount)
        block = self._data[self._at : end]
        self._at = end
        self._pace.take(len(block))
        return block

    def seek(self, position: int, whence: int = 0) -> int:
        """Move to ``position``; the client rewinds a body it has to read twice."""
        self._at = max(0, {0: 0, 1: self._at, 2: len(self._data)}[whence] + position)
        return self._at

    def tell(self) -> int:
        """Where the next block starts."""
        return self._at

    def __len__(self) -> int:
        """The body's size, which the client states to the storage."""
        return len(self._data)


def md5_of(data: bytes) -> bytes:
    """The classic content checksum of a block, as raw bytes."""
    return hashlib.md5(data, usedforsecurity=False).digest()


def parts_tag(part_checksums: list[bytes]) -> str:
    """The tag a storage returns for a file sent in parts: the checksum of the parts' checksums, a dash and
    how many parts there were."""
    return f"{hashlib.md5(b''.join(part_checksums), usedforsecurity=False).hexdigest()}-{len(part_checksums)}"


class Storage:
    """One station's storage, as the operations upload needs.

    ``check_tags`` says whether the tag the storage returns for an object is the checksum of its content, which
    the connection test finds out; when it is, every tag is compared.
    """

    def __init__(
        self,
        settings: UploadSettings,
        key: AccessKey | None,
        ca_file: Path | None = None,
        *,
        check_tags: bool = False,
        pace: Pace | None = None,
    ) -> None:
        """Build the client. ``key`` None makes requests without a key, which is how the address is tried
        before any key is sent to it."""
        self._bucket = settings.bucket
        self._check_tags = check_tags
        self._pace = pace if pace is not None else Pace(settings.speed_limit_mb_s * 1024 * 1024)
        self._client = _make_client(settings, key, ca_file)

    def _call(self, operation: str, **arguments: Any) -> dict[str, Any]:
        """Call one operation on the bucket; any failure is raised as a :class:`StorageError`."""
        try:
            return getattr(self._client, operation)(Bucket=self._bucket, **arguments)
        except Exception as error:  # noqa: BLE001 - every failure of a request is classified, none passed on
            failure = classify(error)
        # Raised outside the handler: the library's error, whose text names the destination, is not chained.
        logger.info("the storage request %s failed: %s", operation, failure)
        raise failure

    def _body(self, data: bytes) -> Any:
        """What is handed to the client as a body: the bytes themselves, or a paced reader of them."""
        return _PacedBody(data, self._pace) if self._pace.limited else data

    def _confirm(self, answer: dict[str, Any], expected_tag: str) -> str:
        """The tag the storage returned, compared with the expected one where tags are checksums."""
        tag = str(answer.get("ETag", "")).strip('"')
        if self._check_tags and tag != expected_tag:
            raise StorageError(DAMAGED, "TagMismatch")
        return tag

    def reach(self) -> tuple[float, float | None]:
        """Ask the storage about the bucket and return (seconds it took to answer, seconds this computer's
        clock is ahead of the storage's, when it said its time).

        Any answer at all means the address was reached and its certificate verified; with no key, a refusal
        is the expected answer. Raises only when there was no answer or the secure connection failed.
        """
        started = time.monotonic()
        try:
            answer = self._call("head_bucket")
            ahead = _clock_ahead(answer.get("ResponseMetadata", {}).get("HTTPHeaders", {}))
        except StorageError as failure:
            if failure.kind in (UNREACHABLE, CERTIFICATE, TLS_FAILED):
                raise
            ahead = failure.clock_ahead_s
        return time.monotonic() - started, ahead

    def check_key(self, prefix: str) -> bool:
        """Ask the storage one harmless question with the key: what is under ``prefix``. Returns whether the
        key may list, and raises when the key or the request is refused in a way that says so.

        "This key may not ask that" is an answer like any other, since a key that can only upload gets it. The
        question is one whose refusal comes with the storage's reason: an answer to a question without a body
        says only "refused", which would not tell an unknown key from one that may not list.
        """
        try:
            self._call("list_objects_v2", Prefix=prefix, MaxKeys=1)
        except StorageError as failure:
            if failure.kind != FORBIDDEN:
                raise
            return False
        return True

    def put(self, name: str, data: bytes, checksum: bytes | None = None) -> str:
        """Send one whole object and return its tag. ``checksum`` is stated to the storage in place of the
        content's own, which is how a damaged arrival is acted out."""
        checksum = md5_of(data) if checksum is None else checksum
        answer = self._call(
            "put_object", Key=name, Body=self._body(data), ContentMD5=base64.b64encode(checksum).decode()
        )
        return self._confirm(answer, checksum.hex())

    def start_parts(self, name: str) -> str:
        """Begin a file sent in parts and return the storage's name for the attempt."""
        return str(self._call("create_multipart_upload", Key=name)["UploadId"])

    def put_part(self, name: str, attempt: str, number: int, data: bytes) -> str:
        """Send one part (numbered from 1) and return its tag."""
        checksum = md5_of(data)
        answer = self._call(
            "upload_part",
            Key=name,
            UploadId=attempt,
            PartNumber=number,
            Body=self._body(data),
            ContentMD5=base64.b64encode(checksum).decode(),
        )
        return self._confirm(answer, checksum.hex())

    def finish_parts(self, name: str, attempt: str, tags: list[str], checksums: list[bytes]) -> str:
        """Join the parts into the object and return its tag."""
        listed = [{"ETag": tag, "PartNumber": number} for number, tag in enumerate(tags, start=1)]
        answer = self._call(
            "complete_multipart_upload", Key=name, UploadId=attempt, MultipartUpload={"Parts": listed}
        )
        return self._confirm(answer, parts_tag(checksums))

    def abandon_parts(self, name: str, attempt: str) -> None:
        """Tell the storage to drop a file sent in parts, so nothing of it is left behind."""
        self._call("abort_multipart_upload", Key=name, UploadId=attempt)

    def delete(self, name: str) -> None:
        """Remove one object."""
        self._call("delete_object", Key=name)

    def sizes(self, prefix: str) -> dict[str, int]:
        """Every object under ``prefix`` with its size, by name."""
        return self.listing(prefix)[0]

    def listing(self, prefix: str) -> tuple[dict[str, int], int]:
        """Every object under ``prefix`` with its size, by name, and how many pages it took to read.

        A page that says more follows but names no way to it, or names one already used, is a listing that
        cannot be trusted to be whole, and neither can one that gives a name two sizes: each is raised as such,
        never returned part-read or followed in a loop.
        """
        found: dict[str, int] = {}
        used: set[str] = set()
        token: str | None = None
        pages = 0
        while True:
            more = {"ContinuationToken": token} if token else {}
            answer = self._call("list_objects_v2", Prefix=prefix, **more)
            pages += 1
            for entry in answer.get("Contents", []):
                key, size = str(entry["Key"]), int(entry["Size"])
                if found.setdefault(key, size) != size:
                    # Two sizes for one name: which is current cannot be told, so neither is believed.
                    logger.warning("the storage's listing is not whole: one name has two sizes (page %d)", pages)
                    raise StorageError(UNEXPECTED, "ListingIncomplete")
            if not answer.get("IsTruncated"):
                return found, pages
            token = answer.get("NextContinuationToken")
            if not token or token in used:
                logger.warning("the storage's listing is not whole: no usable continuation after page %d", pages)
                raise StorageError(UNEXPECTED, "ListingIncomplete")
            used.add(token)


def certificate_days_left(settings: UploadSettings, ca_file: Path | None, timeout: float = 5.0) -> int | None:
    """How many days the storage's certificate is still valid, or None when that cannot be told.

    Asked over a connection of its own, verified against the same authorities, and only when the storage is
    reached directly: through a proxy the certificate seen here would not be the storage's.
    """
    address = urlsplit(settings.endpoint)
    if address.scheme != "https" or settings.proxy != "none" or not address.hostname:
        return None
    try:
        context = ssl.create_default_context(cafile=str(ca_file) if ca_file else botocore.httpsession.where())
        with socket.create_connection((address.hostname, address.port or 443), timeout=timeout) as plain:
            with context.wrap_socket(plain, server_hostname=address.hostname) as secured:
                expires = ssl.cert_time_to_seconds(secured.getpeercert()["notAfter"])
    except (OSError, ValueError, KeyError):
        # The client's own request already said whether the storage can be verified; this is only the date.
        return None
    return int((expires - time.time()) // 86400)
