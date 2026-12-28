# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""HTTP surface of upload: what the Upload tab reads and the commands it sends.

Every route needs the run's control token in the ``X-Control-Token`` header and answers ``no-store``. An answer
is the service's own description (upload_status.py) or a fixed sentence; none holds an address, a bucket, a
folder or any part of a key, and a refused value is never repeated back.

The two routes that carry a key or a storage setting, and switching Upload automatically on, answer only to the
station computer's own page, because the page is served unencrypted and anything typed elsewhere would cross
the network in the clear. A request is taken for that page's when its connection comes from a loopback address,
it carries no header a proxy adds, the host it names is a loopback name, and the page that sent it says it is
open at a loopback address (its ``Origin``, else its ``Referer``); the three entry requests must carry an
``Origin``, which a browser always sends with them. From any other device the page can watch, pause, start,
hold a batch back and release it, test, switch the switch off and forget the key.

What this cannot tell apart is a forwarder on the station that hides the other device completely: a tunnel
through which a far browser opens its own ``localhost``, or a proxy that adds no forwarding header and
rewrites the page's address. None may stand in front of the page; the station checklist says so.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from recording_service import ConfigurationError, StateError

from . import upload_status as status
from . import upload_text as text
from .recording_command import control_token_valid, normalize_operator
from .recording_session import CoordinatorBusyError
from .request_body import read_authorized_json
from .upload_keychain import KeyRefused, key_from_request
from .upload_settings import SettingsInvalid, SettingsRefused
from .upload_unavailable import HOLD_NOT_CLEARED, HOLD_NOT_NOTED, UNAVAILABLE, UploadRefused

logger = logging.getLogger("isaaccapture.egocap.upload_routes")

router = APIRouter()

_NO_STORE = {"Cache-Control": "no-store"}
#: Room for the settings with a certificate authority's file in them.
_MAX_SETTINGS_BYTES = 512 * 1024
#: Room for a key whose third part is long.
_MAX_KEY_BYTES = 32 * 1024
_MAX_COMMAND_BYTES = 4 * 1024
#: Headers a proxy adds to what it passes on, beside every header whose name begins with ``x-forwarded-``.
_PROXY_HEADERS = (
    "forwarded",
    "via",
    "x-real-ip",
    "x-client-ip",
    "true-client-ip",
    "x-cluster-client-ip",
    "x-original-forwarded-for",
    "cf-connecting-ip",
)
#: The unspecified address: the station's own browser reaches the backend through it, and so might a page
#: of another site. It names no computer, so nothing typed is taken from a page open there.
_UNSPECIFIED = ("0.0.0.0", "::")
#: The third reason a request is refused where the station's own page is required, beside the two the status
#: knows: it does not say which page sent it.
_NO_PAGE = "origin"
_STATION_SENTENCES = {
    status.REMOTE: text.NOT_AT_STATION,
    status.ODD_ADDRESS: text.NOT_A_LOOPBACK_ADDRESS,
    _NO_PAGE: text.NOT_FROM_THE_PAGE,
}
_UNNAMED = "someone at the station"
#: The refusals that are this computer's trouble, not a conflict with the station's state.
_OWN_TROUBLE = frozenset({UNAVAILABLE, HOLD_NOT_NOTED, HOLD_NOT_CLEARED})


def _reply(body: dict[str, Any], status: int = 200) -> JSONResponse:
    """A JSON answer that is never cached: it says whether a key exists."""
    return JSONResponse(body, status_code=status, headers=_NO_STORE)


def _refusal(sentence: str, status: int, **more: Any) -> JSONResponse:
    """A refusal as one fixed sentence."""
    return _reply({"detail": sentence, **more}, status)


def _loopback(host: str) -> bool:
    """Whether a host is this computer itself: a loopback address or the name for one."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _host_of(address: str | None) -> str:
    """The host an address names, without brackets; empty when it names none."""
    try:
        return urlsplit(address or "").hostname or ""
    except ValueError:
        return ""


def _place_of(address: str) -> tuple[str, int | None]:
    """The host and the port an address names, the port being its scheme's own when it names none; an address
    that cannot be read names nothing."""
    try:
        parts = urlsplit(address)
        return parts.hostname or "", parts.port or {"http": 80, "https": 443}.get(parts.scheme)
    except ValueError:
        return "", None


def station_problem(request: Request, entry: bool = False) -> str | None:
    """Why a request is not taken for the station computer's own page, or None when it is (see the module
    docstring). ``entry`` is for a request that carries a key or a setting or switches the switch on: it must
    name its page in an ``Origin``."""
    peer, headers = request.client, request.headers
    forwarded = any(name in headers for name in _PROXY_HEADERS) or any(
        name.lower().startswith("x-forwarded-") for name in headers
    )
    if peer is None or not _loopback(peer.host) or forwarded:
        return status.REMOTE
    # A name that only resolves to this computer is not enough: the request must say loopback itself.
    named = _host_of(f"//{headers.get('host', '')}")
    if not _loopback(named):
        return status.ODD_ADDRESS if named in _UNSPECIFIED else status.REMOTE
    if headers.get("sec-fetch-site", "same-origin") != "same-origin":
        return status.REMOTE
    # Where the page that sent this is open, by its own word: a page reached through a forwarder says the
    # forwarder's name here, even when the forwarder hides everything else.
    origin = headers.get("origin")
    page = origin if origin is not None else headers.get("referer")
    if page is None or (entry and origin is None):
        return _NO_PAGE
    if not _loopback(_host_of(page)):
        return status.ODD_ADDRESS if _host_of(page) in _UNSPECIFIED else status.REMOTE
    # The page is this backend's own, to the port: the page of another service on this computer is at a
    # loopback address too, and is not the station's page.
    if _place_of(page) != _place_of(f"{urlsplit(page).scheme}://{headers.get('host', '')}"):
        return status.REMOTE
    return None


def at_station(request: Request) -> bool:
    """Whether a request comes from the station computer's own page."""
    return station_problem(request) is None


def _described(service: Any, request: Request) -> dict[str, Any]:
    """The page's answer for this request. Whatever goes wrong in putting it together is logged by its kind
    and answered as upload needing attention: reading the status must never fail the page."""
    problem = station_problem(request)
    # A request that names no page is told what a far device is told.
    shown = status.REMOTE if problem == _NO_PAGE else problem
    try:
        return service.describe(problem is None, shown)
    except Exception as error:  # noqa: BLE001 - see the docstring
        logger.error("upload's status could not be put together (%s)", type(error).__name__)
        return status.unavailable(problem is None, shown)


def _found(request: Request) -> tuple[Any, str] | None:
    """The upload service and the run's control token, or None before the backend has started them."""
    service = getattr(request.app.state, "upload", None)
    context = getattr(request.app.state, "recording_context", None)
    return None if service is None or context is None else (service, context.control_token)


def _admitted(request: Request) -> tuple[Any, JSONResponse | None]:
    """The service for a request that carries the control token in its header, else the refusal."""
    found = _found(request)
    if found is None:
        return None, _refusal(text.NOT_AVAILABLE, 503)
    if not control_token_valid(request.headers.get("x-control-token"), found[1]):
        return None, _refusal("control token rejected", 403)
    return found[0], None


async def _command(
    request: Request, limit: int, station_only: bool = False
) -> tuple[Any, Any, JSONResponse | None]:
    """Admit a command: the token in the header, the station computer where required, then a bounded body.

    Returns (service, body, None) or (None, None, refusal). The token is asked for in the header alone: a body
    is not read, and a key in it not parsed, for a caller without it or from another device.
    """
    service, refused = _admitted(request)
    if service is None:
        return None, None, refused
    problem = station_problem(request, entry=True) if station_only else None
    if problem is not None:
        return None, None, _refusal(_STATION_SENTENCES[problem], 403)
    body, refused = await read_authorized_json(request, _found(request)[1], limit)
    return (service, body, None) if body is not None else (None, None, refused)


def _who(body: dict[str, Any]) -> str:
    """Who is acting, as the page's operator box says; shown beside "saved by"."""
    return normalize_operator(body.get("operator")) or _UNNAMED


def _carried_out(service: Any, request: Request, call: Any) -> JSONResponse:
    """Run a command of the service and answer with the new state, or with the sentence for its refusal."""
    try:
        call()
    except UploadRefused as refused:
        # An uploader that could not start, or a disk that would not take a hold, is the server's trouble.
        code = 503 if refused.reason in _OWN_TROUBLE else 409
        return _refusal(text.REFUSALS[refused.reason], code, reason=refused.reason)
    except SettingsRefused as refused:
        worded = text.failure(refused.code)
        return _refusal(f"{worded['headline']} {worded['detail']}", 409, reason=refused.code)
    except OSError:
        # What the system said names a directory; it stays in the log.
        logger.exception("An upload command could not be saved")
        return _refusal("This could not be saved on this computer; this station's log says why.", 503)
    return _reply(_described(service, request))


@router.get("/api/upload")
async def read_upload(request: Request) -> JSONResponse:
    """Everything the Upload tab shows: the state and its sentences, the set-up, the test and the batches."""
    service, refused = _admitted(request)
    if service is None:
        return refused  # type: ignore[return-value]
    return _reply(_described(service, request))


@router.put("/api/upload/settings")
async def save_settings(request: Request) -> JSONResponse:
    """Save where recordings go, typed or imported, at the station computer only.

    ``settings`` holds the values; ``merge`` true keeps every saved value it does not name.
    """
    service, body, refused = await _command(request, _MAX_SETTINGS_BYTES, station_only=True)
    if service is None:
        return refused  # type: ignore[return-value]
    try:
        merge = body.get("merge") is True
        return await asyncio.to_thread(
            _carried_out,
            service,
            request,
            lambda: service.save_settings(body.get("settings"), _who(body), merge=merge),
        )
    except SettingsInvalid as invalid:
        return _refusal(text.invalid_setting(invalid.field, invalid.problem), 400, field=invalid.field)


@router.put("/api/upload/key")
async def save_key(request: Request) -> JSONResponse:
    """Hand the access key to the keychain, at the station computer only. Nothing of it is ever returned."""
    service, body, refused = await _command(request, _MAX_KEY_BYTES, station_only=True)
    if service is None:
        return refused  # type: ignore[return-value]
    try:
        # Taken out of the body at once, so the body that stays in scope holds no part of it.
        key = key_from_request(body)
    except KeyRefused as invalid:
        return _refusal(text.key_refused(invalid.part), 400, field=invalid.part)
    return await asyncio.to_thread(_carried_out, service, request, lambda: service.save_key(key, _who(body)))


@router.post("/api/upload/{action}")
async def command(request: Request, action: str) -> JSONResponse:
    """The commands any device may send: forget the key, test, switch off, start, pause, carry on, hold a
    batch back, release it, end of day.

    Switching Upload automatically on is the exception: it decides that recordings leave the station by
    themselves, so like a setting it is taken from the station computer's own page only.
    """
    service, body, refused = await _command(request, _MAX_COMMAND_BYTES)
    if service is None:
        return refused  # type: ignore[return-value]
    problem = station_problem(request, entry=True) if action == "auto" and body.get("on") is True else None
    if problem is not None:
        sentence = text.AUTO_AT_STATION if problem == status.REMOTE else _STATION_SENTENCES[problem]
        return _refusal(sentence, 403)
    calls = {
        "forget-key": lambda: service.forget_key(_who(body)),
        "test": service.start_test,
        "stop-test": service.stop_test,
        "auto": lambda: service.set_auto(body.get("on") is True),
        "now": service.upload_now,
        "pause": service.pause,
        "resume": service.resume,
        # ``batch`` is a batch's ``id`` from the status; the service refuses one it does not list.
        "hold": lambda: service.hold_batch(body.get("batch")),
        "release": lambda: service.release_batch(body.get("batch")),
    }
    if action == "end-of-day":
        return await _end_of_day(request, service)
    if action not in calls:
        return _refusal("Not Found", 404)
    return await asyncio.to_thread(_carried_out, service, request, calls[action])


async def _end_of_day(request: Request, service: Any) -> JSONResponse:
    """End the open batch so that it is uploaded, when Upload automatically is on and the station can upload.

    With the switch off nothing is ended: the batch stays as the operator left it. A practice batch is not
    ended either: nothing of it is uploaded, and leaving practice is the operator's own step. Neither is
    this recorder's open batch while it is held back: ending it would send nothing. Refused while a take is
    being recorded or finished.
    """
    described = _described(service, request)
    coordinator = request.app.state.recording_context.coordinator
    ended = False
    # Only the batch this recorder has open: a held batch that another recorder has open is not what End of
    # day would end, and must not keep this one open.
    own = coordinator.open_session_id()
    held_back = any(batch["id"] == own and batch["held"] for batch in described["batches"])
    could = described["auto"]["on"] and described["ready"] and own is not None and not coordinator.practice
    if could and not held_back:
        try:
            await coordinator.new_batch()
        except (CoordinatorBusyError, StateError, ConfigurationError) as error:
            logger.info("End of day could not end the open batch: %s", type(error).__name__)
            return _refusal(text.END_OF_DAY_BUSY, 409)
        ended = True
        # The recorder has let go of the session: the worker is told now, not at its next look.
        service.observe(recording=False, open_session=coordinator.open_session_id())
    # The sentence is sent with the fact, so the page words nothing about upload itself.
    # A batch left open for its hold is said too, when the status said so before the report was saved: the
    # takes recorded into it later join the hold.
    promised = described["end_of_day"] == text.END_OF_DAY_LEAVES_HELD
    left = text.END_OF_DAY_LEAVES_HELD if promised and not ended else None
    said = {"ended_open_batch": ended, "ended_sentence": text.END_OF_DAY_ENDED if ended else left}
    return _reply({**_described(service, request), **said})
