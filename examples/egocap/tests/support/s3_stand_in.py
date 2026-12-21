# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A small S3-compatible storage on a loopback port, started by a test and holding its objects in memory.

It checks what a real storage checks: the request's signature against the keys it was told, the request's time
against its own clock, the content checksum of what arrives, and what each key may do. A test can make it
answer "busy", cut a connection, leave a request unanswered, or act as a storage that damages what it receives.
It knows no real storage, key or address.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import hmac
import ssl
import threading
import time
from dataclasses import dataclass, field
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qsl, quote, unquote, urlsplit
from xml.etree import ElementTree
from xml.sax.saxutils import escape

EVERYTHING = frozenset({"ask", "put", "list", "delete", "drop"})
#: What a key that can only upload may do: write objects and drop its own unfinished files.
UPLOAD_ONLY = frozenset({"put", "drop"})


@dataclass
class Key:
    """One access key the stand-in knows."""

    secret: str
    token: str | None = None
    may: frozenset[str] = EVERYTHING
    expired: bool = False
    #: Prefixes inside the bucket this key may not write under.
    no_writing_under: tuple[str, ...] = ()


@dataclass
class Fault:
    """An answer given in place of the real one to the next ``times`` requests that ``matches``."""

    times: int
    status: int = 503
    code: str = "SlowDown"
    #: ``cut`` closes the connection with no answer; ``hang`` waits this many seconds before answering.
    cut: bool = False
    hang: float = 0.0
    matches: Callable[[str, str], bool] = field(default=lambda method, path: True)


class StandIn:
    """The storage. ``url`` is its address; ``objects`` maps (bucket, name) to the bytes received."""

    def __init__(self, region: str = "region-1", certificate=None) -> None:
        self.region = region
        self.buckets: set[str] = set()
        self.keys: dict[str, Key] = {}
        self.objects: dict[tuple[str, str], bytes] = {}
        self.parts: dict[str, tuple[str, str, dict[int, bytes]]] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.faults: list[Fault] = []
        #: Seconds this storage's clock is ahead of the computer's.
        self.clock_ahead_s = 0.0
        #: A storage that does not compare the content checksum, and one whose tags are not checksums.
        self.checks_content = True
        self.tags_are_checksums = True
        #: Flip a bit of the next objects or parts received, as a damaged transfer would.
        self.damage_next = 0
        self.smallest_part = 0
        self.page_size = 1000
        #: The next ``times`` listings leave out the names containing ``part``, as a listing that lags does.
        self.omit_from_listings: tuple[int, str] = (0, "")
        #: Called with (method, path) for every request before it is answered, on the request's own thread.
        self.on_request: Callable[[str, str], None] | None = None
        #: A first part of the path that the storage's address ends with, as a storage behind a gateway has:
        #: every request must begin with it, and bucket and name are what follows. Empty for none.
        self.base = ""
        self._guard = threading.Lock()
        self._attempt = 0
        handler = _handler(self)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._server.daemon_threads = True
        scheme = "http"
        if certificate is not None:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            certificate.configure_cert(context)
            self._server.socket = context.wrap_socket(self._server.socket, server_side=True)
            scheme = "https"
        self.port = self._server.server_address[1]
        self._scheme = scheme
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()

    @property
    def url(self) -> str:
        """The storage's address: the scheme, this computer, the port, and the base path when one is set."""
        return f"{self._scheme}://127.0.0.1:{self.port}" + (f"/{self.base}" if self.base else "")

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def now(self) -> float:
        return time.time() + self.clock_ahead_s

    def fail(self, times: int = 1, **fault) -> None:
        self.faults.append(Fault(times, **fault))

    def names(self, bucket: str, prefix: str = "") -> list[str]:
        return sorted(name for (held, name) in self.objects if held == bucket and name.startswith(prefix))

    def signed_requests(self) -> list[tuple[str, str, dict[str, str]]]:
        return [request for request in self.requests if "authorization" in request[2]]

    def next_attempt(self) -> str:
        with self._guard:
            self._attempt += 1
            return f"attempt-{self._attempt}"

    def take_fault(self, method: str, path: str) -> Fault | None:
        with self._guard:
            for fault in self.faults:
                if fault.times > 0 and fault.matches(method, path):
                    fault.times -= 1
                    return fault
        return None


def _signing_key(secret: str, date: str, region: str) -> bytes:
    key = ("AWS4" + secret).encode()
    for part in (date, region, "s3", "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    return key


class _Refusal(Exception):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status, self.code = status, code


def _handler(store: StandIn):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args) -> None:
            """Nothing is printed: a test reads ``store.requests``."""

        # --- answering ---------------------------------------------------------------------------------------

        def _answer(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
            self.send_response_only(status)
            stated = datetime.datetime.fromtimestamp(store.now(), datetime.timezone.utc)
            self.send_header("Date", format_datetime(stated, usegmt=True))
            self.send_header("Content-Length", str(len(body)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _refuse(self, status: int, code: str) -> None:
            body = f"<?xml version='1.0'?><Error><Code>{code}</Code><Message>{code}</Message></Error>".encode()
            self._answer(status, body, {"Content-Type": "application/xml"})

        # --- who is asking -----------------------------------------------------------------------------------

        def _key(self, body: bytes) -> Key:
            """The key that signed this request; raises the refusal a storage gives otherwise."""
            headers = {name.lower(): value for name, value in self.headers.items()}
            given = headers.get("authorization")
            if given is None:
                raise _Refusal(403, "AccessDenied")
            fields = dict(
                part.strip().split("=", 1) for part in given.removeprefix("AWS4-HMAC-SHA256 ").split(",")
            )
            key_id, date, region, _service, _end = fields["Credential"].split("/")
            key = store.keys.get(key_id)
            if key is None:
                raise _Refusal(403, "InvalidAccessKeyId")
            sent_at = datetime.datetime.strptime(headers["x-amz-date"], "%Y%m%dT%H%M%SZ")
            if abs(sent_at.replace(tzinfo=datetime.timezone.utc).timestamp() - store.now()) > 900:
                raise _Refusal(403, "RequestTimeTooSkewed")
            address = urlsplit(self.path)
            query = sorted(
                (quote(k, safe="-_.~"), quote(v, safe="-_.~")) for k, v in parse_qsl(address.query, True)
            )
            signed = fields["SignedHeaders"].split(";")
            canonical = "\n".join(
                [
                    self.command,
                    address.path,
                    "&".join(f"{k}={v}" for k, v in query),
                    "".join(f"{name}:{' '.join(headers[name].split())}\n" for name in signed),
                    ";".join(signed),
                    headers["x-amz-content-sha256"],
                ]
            )
            scope = f"{date}/{region}/s3/aws4_request"
            to_sign = "\n".join(
                ["AWS4-HMAC-SHA256", headers["x-amz-date"], scope, hashlib.sha256(canonical.encode()).hexdigest()]
            )
            expected = hmac.new(
                _signing_key(key.secret, date, region), to_sign.encode(), hashlib.sha256
            ).hexdigest()
            if region != store.region or not hmac.compare_digest(expected, fields["Signature"]):
                raise _Refusal(403, "SignatureDoesNotMatch")
            if headers.get("x-amz-security-token") != key.token:
                raise _Refusal(400, "InvalidToken")
            if key.expired:
                raise _Refusal(400, "ExpiredToken")
            stated = headers["x-amz-content-sha256"]
            if stated != "UNSIGNED-PAYLOAD" and stated != hashlib.sha256(body).hexdigest():
                raise _Refusal(400, "XAmzContentSHA256Mismatch")
            return key

        # --- the operations ----------------------------------------------------------------------------------

        def _received(self, body: bytes) -> bytes:
            """What "arrived": the body, or a damaged copy of it when the test asked for damage."""
            with store._guard:
                damage = store.damage_next > 0
                store.damage_next -= damage
            data = bytes([body[0] ^ 1]) + body[1:] if damage and body else body
            stated = self.headers.get("Content-MD5")
            if store.checks_content and stated is not None:
                if base64.b64decode(stated) != hashlib.md5(data).digest():
                    raise _Refusal(400, "BadDigest")
            return data

        def _tag(self, data: bytes) -> str:
            return hashlib.md5(data).hexdigest() if store.tags_are_checksums else "opaque-" + str(len(data))

        def _serve(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            address = urlsplit(self.path)
            store.requests.append(
                (self.command, self.path, {name.lower(): value for name, value in self.headers.items()})
            )
            if store.on_request is not None:
                store.on_request(self.command, self.path)
            fault = store.take_fault(self.command, self.path)
            if fault is not None:
                if fault.cut:
                    self.close_connection = True
                    self.connection.close()
                    return
                time.sleep(fault.hang)
                if fault.hang:
                    self.close_connection = True
                    return
                return self._refuse(fault.status, fault.code)
            try:
                key = self._key(body)
                path = unquote(address.path).lstrip("/")
                if store.base:
                    # Reached under its base path only, as a storage behind a gateway is.
                    under, _, path = path.partition("/")
                    if under != store.base:
                        raise _Refusal(404, "NoSuchBucket")
                bucket, _, name = path.partition("/")
                if bucket not in store.buckets:
                    raise _Refusal(404, "NoSuchBucket")
                self._operate(key, bucket, name, dict(parse_qsl(address.query, True)), body)
            except _Refusal as refusal:
                self._refuse(refusal.status, refusal.code)

        def _allow(self, key: Key, action: str, name: str = "") -> None:
            blocked = action == "put" and any(name.startswith(prefix) for prefix in key.no_writing_under)
            if action not in key.may or blocked:
                raise _Refusal(403, "AccessDenied")

        def _operate(self, key: Key, bucket: str, name: str, query: dict[str, str], body: bytes) -> None:
            method = self.command
            if not name:
                if method == "HEAD":
                    self._allow(key, "ask")
                    return self._answer(200)
                self._allow(key, "list")
                return self._list(bucket, query)
            if method == "PUT" and "partNumber" in query:
                self._allow(key, "put", name)
                held = store.parts.get(query["uploadId"])
                if held is None or held[:2] != (bucket, name):
                    raise _Refusal(404, "NoSuchUpload")
                data = self._received(body)
                held[2][int(query["partNumber"])] = data
                return self._answer(200, headers={"ETag": f'"{self._tag(data)}"'})
            if method == "PUT":
                self._allow(key, "put", name)
                data = self._received(body)
                store.objects[(bucket, name)] = data
                return self._answer(200, headers={"ETag": f'"{self._tag(data)}"'})
            if method == "POST" and "uploads" in query:
                self._allow(key, "put", name)
                attempt = store.next_attempt()
                store.parts[attempt] = (bucket, name, {})
                answer = (
                    f"<InitiateMultipartUploadResult><Bucket>{escape(bucket)}</Bucket><Key>{escape(name)}</Key>"
                )
                answer += f"<UploadId>{attempt}</UploadId></InitiateMultipartUploadResult>"
                return self._answer(200, answer.encode(), {"Content-Type": "application/xml"})
            if method == "POST" and "uploadId" in query:
                self._allow(key, "put", name)
                return self._join(bucket, name, query["uploadId"], body)
            if method == "DELETE" and "uploadId" in query:
                self._allow(key, "drop")
                if store.parts.pop(query["uploadId"], None) is None:
                    raise _Refusal(404, "NoSuchUpload")
                return self._answer(204)
            if method == "DELETE":
                self._allow(key, "delete")
                store.objects.pop((bucket, name), None)
                return self._answer(204)
            raise _Refusal(405, "MethodNotAllowed")

        def _join(self, bucket: str, name: str, attempt: str, body: bytes) -> None:
            held = store.parts.get(attempt)
            if held is None or held[:2] != (bucket, name):
                raise _Refusal(404, "NoSuchUpload")
            listed = [
                (int(part.findtext("{*}PartNumber")), part.findtext("{*}ETag").strip('"'))
                for part in ElementTree.fromstring(body).findall("{*}Part")
            ]
            parts = held[2]
            if [number for number, _tag in listed] != sorted(parts) or any(
                self._tag(parts[number]) != tag for number, tag in listed
            ):
                raise _Refusal(400, "InvalidPart")
            if any(len(parts[number]) < store.smallest_part for number, _tag in listed[:-1]):
                raise _Refusal(400, "EntityTooSmall")
            data = b"".join(parts[number] for number, _tag in listed)
            store.objects[(bucket, name)] = data
            del store.parts[attempt]
            digests = b"".join(hashlib.md5(parts[number]).digest() for number, _tag in listed)
            tag = (
                f"{hashlib.md5(digests).hexdigest()}-{len(listed)}" if store.tags_are_checksums else "opaque-parts"
            )
            answer = (
                f"<CompleteMultipartUploadResult><ETag>&quot;{tag}&quot;</ETag></CompleteMultipartUploadResult>"
            )
            self._answer(200, answer.encode(), {"Content-Type": "application/xml"})

        def _list(self, bucket: str, query: dict[str, str]) -> None:
            names = store.names(bucket, query.get("prefix", ""))
            with store._guard:
                times, part = store.omit_from_listings
                if times > 0:
                    store.omit_from_listings = (times - 1, part)
                    names = [name for name in names if part not in name]
            start = int(query.get("continuation-token") or 0)
            page = names[start : start + store.page_size]
            more = start + len(page) < len(names)
            rows = "".join(
                f"<Contents><Key>{escape(name)}</Key><Size>{len(store.objects[(bucket, name)])}</Size></Contents>"
                for name in page
            )
            token = f"<NextContinuationToken>{start + len(page)}</NextContinuationToken>" if more else ""
            answer = (
                f"<ListBucketResult><IsTruncated>{str(more).lower()}</IsTruncated>{rows}{token}</ListBucketResult>"
            )
            self._answer(200, answer.encode(), {"Content-Type": "application/xml"})

        do_GET = do_PUT = do_POST = do_DELETE = do_HEAD = _serve

    return Handler
