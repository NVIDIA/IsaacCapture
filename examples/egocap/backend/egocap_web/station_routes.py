# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""HTTP surface for stations: the registry, the station in use, and its time today.

Reading the registry and the station's time is open to any page that can reach the backend, as the operator
settings are. A station's headset address is a LAN detail and the day's notes are the operator's free text, so
both are returned only with the run's control token. Every change needs that token, the same credential that
admits recording commands, and so does asking what a change of the camera roles would do to the lens files.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .operator_settings import OperatorSettingsError
from .recording_command import control_token_valid
from .request_body import read_authorized_json
from .station_service import MoveHalfDone
from .station_uptime import notes_problem
from .stations import StationError, StationNotFoundError

logger = logging.getLogger("isaaccapture.egocap.station_routes")

router = APIRouter()

_NO_STORE = {"Cache-Control": "no-store"}
#: A station record is a few short fields; the day's notes are the largest body accepted here.
_MAX_BODY_BYTES = 32 * 1024


def _reply(body: dict[str, Any], status: int = 200) -> JSONResponse:
    """A non-cacheable JSON reply: station state changes under the page and must never be served stale."""
    return JSONResponse(body, status_code=status, headers=_NO_STORE)


def _unavailable() -> JSONResponse:
    """The reply while the application has not finished starting."""
    return _reply({"detail": "stations are not available yet"}, 503)


def _state(request: Request) -> tuple[Any, Any, Any] | None:
    """The station service, uptime log and recording context, or None until the lifespan has set them."""
    state = request.app.state
    names = ("station_service", "station_uptime", "recording_context")
    found = tuple(getattr(state, name, None) for name in names)
    return None if any(item is None for item in found) else found  # type: ignore[return-value]


def _holds_token(request: Request, context: Any) -> bool:
    """Whether a read carries the run's control token, which unlocks the LAN details."""
    return control_token_valid(request.headers.get("x-control-token"), context.control_token)


def _refusal(exc: StationError) -> JSONResponse:
    """A refused station change as its HTTP status: an unknown id is not found, a move of lens files that
    stopped half-way is the backend's failure, anything else a bad request. ``half_done`` marks the one 503
    after which the change may still be carried out: every other one changed nothing."""
    if isinstance(exc, MoveHalfDone):
        return _reply({"detail": exc.public_message, "half_done": True}, 503)
    return _reply({"detail": exc.public_message}, 404 if isinstance(exc, StationNotFoundError) else 400)


@router.get("/api/stations")
async def list_stations(request: Request) -> JSONResponse:
    """Every station, the one in use, and why each cannot record yet."""
    state = _state(request)
    if state is None:
        return _unavailable()
    service, _uptime, context = state
    return _reply(await service.described(private=_holds_token(request, context)))


async def _change(request: Request, change: Any) -> JSONResponse:
    """Run one authorized registry change and answer with the new listing, whose ``assignment.moved`` says
    what the change did to the lens files."""
    state = _state(request)
    if state is None:
        return _unavailable()
    service, _uptime, context = state
    body, refused = await read_authorized_json(request, context.control_token, _MAX_BODY_BYTES)
    if body is None:
        return refused  # type: ignore[return-value]
    try:
        moved = await change(service, body)
    except StationError as exc:
        return _refusal(exc)
    except OSError:
        logger.exception("Could not save the station registry")
        return _reply({"detail": "could not save the station registry"}, 503)
    return _reply(await service.described(private=True, moved=moved))


@router.post("/api/stations")
async def add_station(request: Request) -> JSONResponse:
    """Add a station from its name and, optionally, its hardware."""

    async def add(service: Any, body: dict[str, Any]) -> tuple[str, ...]:
        """A new station is not in use, so no lens file moves for it."""
        await service.add(body)
        return ()

    return await _change(request, add)


@router.post("/api/stations/select")
async def select_station(request: Request) -> JSONResponse:
    """Put one station in use, or none for ``{"id": null}``; refused while a take is being recorded.
    ``unnamed`` answers for the files that name no camera, as on a change of the station in use."""

    async def select(service: Any, body: dict[str, Any]) -> tuple[str, ...]:
        """Validate the id's shape here; whether it names a station is the registry's rule."""
        station_id = body.get("id")
        if station_id is not None and not isinstance(station_id, str):
            raise StationError("id must be a station id or null")
        return await service.select(station_id, body.get("unnamed"))

    return await _change(request, select)


@router.put("/api/stations/{station_id}")
async def update_station(request: Request, station_id: str) -> JSONResponse:
    """Change the named fields of one station. A change of the roles in effect may carry ``unnamed``, file
    name to "stay" or "follow": what becomes of each file that names no camera under a role that changes
    hands. A file with no answer refuses the change until it is given one, and so does an answer for a file
    the change does not ask about."""
    return await _change(request, lambda service, body: service.update(station_id, body))


@router.delete("/api/stations/{station_id}")
async def delete_station(request: Request, station_id: str) -> JSONResponse:
    """Delete one station. The credential travels in the header: a DELETE carries no body to bound or parse."""
    state = _state(request)
    if state is None:
        return _unavailable()
    service, _uptime, context = state
    if not _holds_token(request, context):
        return _reply({"detail": "control token rejected"}, 403)
    try:
        moved = await service.remove(station_id)
    except StationError as exc:
        return _refusal(exc)
    except OSError:
        logger.exception("Could not save the station registry")
        return _reply({"detail": "could not save the station registry"}, 503)
    return _reply(await service.described(private=True, moved=moved))


@router.post("/api/camera-roles/preview")
async def preview_camera_roles(request: Request) -> JSONResponse:
    """What saving the given camera roles would do to the lens files, and why it would be refused; nothing
    is changed. ``station`` names the station the roles are for, null for the camera setup; with
    ``selecting`` true the question is what putting that station, or none, in use would do. ``asks`` lists
    each file that names no camera the change asks about, and ``will`` is said for the answers the request
    gives in ``unnamed``."""
    state = _state(request)
    if state is None:
        return _unavailable()
    service, _uptime, context = state
    body, refused = await read_authorized_json(request, context.control_token, _MAX_BODY_BYTES)
    if body is None:
        return refused  # type: ignore[return-value]
    station, selecting = body.get("station"), body.get("selecting", False)
    if station is not None and not isinstance(station, str):
        return _reply({"detail": "station must be a station id or null"}, 400)
    if not isinstance(selecting, bool):
        return _reply({"detail": "selecting must be true or false"}, 400)
    try:
        forecast = await service.preview(
            station, body.get("camera_roles"), selecting=selecting, unnamed=body.get("unnamed")
        )
        return _reply(forecast)
    except StationError as exc:
        return _refusal(exc)
    except OperatorSettingsError as exc:
        # The camera setup's own refusal of roles that are no roles.
        return _reply({"detail": exc.public_message}, 400)


@router.post("/api/camera-roles/confirm-lens")
async def confirm_lens_files(request: Request) -> JSONResponse:
    """Say that each named calibration file, which names no camera, was made with the camera named with it,
    and answer with the listing, whose ``assignment.moved`` says what was confirmed. The body is
    ``{"files": [{"file", "camera"}]}``: the camera is the one the page showed, and a file whose role another
    camera fills by now is refused."""
    return await _change(request, lambda service, body: service.confirm_lenses(body.get("files")))


@router.get("/api/station-uptime")
async def read_station_uptime(request: Request) -> JSONResponse:
    """What the station in use is doing now, and its active and down time between today's takes. The day's
    notes are left empty unless the request carries the control token."""
    state = _state(request)
    if state is None:
        return _unavailable()
    service, uptime, context = state
    report = await asyncio.to_thread(uptime.report, service.label())
    return _reply(report if _holds_token(request, context) else {**report, "notes": ""})


@router.post("/api/station-uptime")
async def save_station_notes(request: Request) -> JSONResponse:
    """Save the operator's notes for the station's day. The state itself is observed, never set.

    The body names the station the notes were written for. A draft begun before the station in use changed
    is refused, so it never replaces the notes of the station now in use.
    """
    state = _state(request)
    if state is None:
        return _unavailable()
    service, uptime, context = state
    body, refused = await read_authorized_json(request, context.control_token, _MAX_BODY_BYTES)
    if body is None:
        return refused  # type: ignore[return-value]
    station, notes = body.get("station"), body.get("notes")
    if not isinstance(station, str):
        return _reply({"detail": "station must name the station the notes are for"}, 400)
    if station != service.label():
        return _reply({"detail": "the station in use changed; reload the report"}, 409)
    problem = notes_problem(notes)
    if problem is not None:
        return _reply({"detail": problem}, 400)
    try:
        # Saved under the name just checked, so a change of station during the write cannot redirect it.
        return _reply(await asyncio.to_thread(uptime.set_notes, station, notes))
    except OSError:
        logger.exception("Could not save the station's notes")
        return _reply({"detail": "could not save the notes"}, 503)
