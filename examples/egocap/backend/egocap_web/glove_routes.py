# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""HTTP surface of the gloves: whose calibration files capture runs with, and the guided calibration.

Every route needs the run's control token: the answers name operators and their files or hand the files
themselves out, and the changes restart capture, give it up for a calibration, store an operator's files or
write copies of them into a folder of this computer. The service (glove_service.py, on
``app.state.gloves``) decides everything and refuses with a sentence for the operator; these routes check the
credential, bound the body and pass the answer on. Each reply is the service's whole state, so a page never puts
two answers together.

A page that shows a calibration asks after it by its id about twice a second. That question is also what keeps
the calibration going: one that no page asks after is cancelled, so a closed page cannot leave the station
without capture.
"""

from __future__ import annotations

import base64
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .glove_pairs import MAX_GIVEN_BYTES
from .glove_service import GloveRefusal, GloveService
from .recording_command import control_token_valid
from .request_body import read_authorized_json

router = APIRouter()

_NO_STORE = {"Cache-Control": "no-store"}
#: An operator's name or a step's token is small; nothing these routes accept comes near this.
_MAX_BODY_BYTES = 8 * 1024
#: Two calibration files in base64, which writes three bytes as four characters, with room for the rest of the
#: body. A file past its own limit is refused in words by the service; this only bounds what is read at all.
_MAX_FILES_BODY_BYTES = 2 * ((MAX_GIVEN_BYTES + 2) // 3 * 4) + _MAX_BODY_BYTES
_NOT_READY = "the gloves are not available yet"


def _reply(body: dict[str, Any], status: int = 200) -> JSONResponse:
    """A non-cacheable JSON reply: the state changes under the page."""
    return JSONResponse(body, status_code=status, headers=_NO_STORE)


def _service(request: Request) -> tuple[GloveService, str] | None:
    """The glove service and the run's control token, or None until the application has started."""
    state = request.app.state
    gloves, context = getattr(state, "gloves", None), getattr(state, "recording_context", None)
    return None if gloves is None or context is None else (gloves, context.control_token)


async def _change(
    request: Request, max_bytes: int = _MAX_BODY_BYTES
) -> tuple[GloveService | None, dict[str, Any] | None, JSONResponse | None]:
    """The service and the body of a change, or the refusal: not started, a wrong token, or a body that is
    not a JSON object of ``max_bytes`` at most."""
    found = _service(request)
    if found is None:
        return None, None, _reply({"detail": _NOT_READY}, 503)
    gloves, token = found
    body, refusal = await read_authorized_json(request, token, max_bytes)
    return gloves, body, refusal


def _refused(gloves: GloveService, refusal: GloveRefusal, shown: Any) -> JSONResponse:
    """The reply for a refusal: its sentence, and the state as it stands for the operator the page names,
    which a page shows beside it; and, where a copy found files in its folder already, whose hands' they are."""
    body = {"detail": refusal.detail, "gloves": gloves.state(shown)}
    if refusal.exists:
        body["exists"] = list(refusal.exists)
    return _reply(body, refusal.status)


@router.get("/api/gloves")
async def read_gloves(request: Request) -> JSONResponse:
    """The calibration files of the operator the page names (``operator``; the operator in use when it names
    none) as they were last looked for, the operator in use and the files loaded, what stands in the way, and
    the guided calibration. ``watch`` names a calibration this page is showing, which keeps it going."""
    found = _service(request)
    if found is None:
        return _reply({"detail": _NOT_READY}, 503)
    gloves, token = found
    if not control_token_valid(request.headers.get("x-control-token"), token):
        return _reply({"detail": "control token rejected"}, 403)
    gloves.watched(request.query_params.get("watch"))
    return _reply(gloves.state(request.query_params.get("operator")))


@router.post("/api/gloves/operator")
async def look_up_operator(request: Request) -> JSONResponse:
    """Look for an operator's pair again, for the page to show. It does not make that operator the one in
    use, and restarts capture for nobody else's pair: only a take that is asked for does."""
    gloves, body, refusal = await _change(request)
    if gloves is None or body is None:
        return refusal
    try:
        operator = await gloves.look_up(body.get("operator"))
    except GloveRefusal as refused:
        return _refused(gloves, refused, body.get("operator"))
    return _reply(gloves.state(operator))


@router.post("/api/gloves/calibration")
async def start_calibration(request: Request) -> JSONResponse:
    """Start the guided calibration for an operator; capture is given up for as long as it lasts."""
    gloves, body, refusal = await _change(request)
    if gloves is None or body is None:
        return refusal
    try:
        operator = await gloves.start_calibration(body.get("operator"))
    except GloveRefusal as refused:
        return _refused(gloves, refused, body.get("operator"))
    return _reply(gloves.state(operator))


@router.post("/api/gloves/files")
async def use_files(request: Request) -> JSONResponse:
    """Store two calibration files made with the glove maker's own software as an operator's pair: ``left`` and
    ``right``, each ``{"name", "content"}`` with the bytes in base64. The stored names come from the operator
    and the hand; a file's own name is read for its extension only."""
    gloves, body, refusal = await _change(request, _MAX_FILES_BODY_BYTES)
    if gloves is None or body is None:
        return refusal
    try:
        operator = await gloves.use_files(body.get("operator"), body.get("left"), body.get("right"))
    except GloveRefusal as refused:
        return _refused(gloves, refused, body.get("operator"))
    return _reply(gloves.state(operator))


@router.get("/api/gloves/files/{side}")
async def download_file(request: Request, side: str) -> JSONResponse:
    """One hand's calibration file of the operator the page names (``operator``), for the page to save:
    ``{"side", "name", "content"}`` with the bytes in base64, as ``POST /api/gloves/files`` takes them. The
    request names an operator and a hand and nothing else: no path and no file name is read from it. Changes
    nothing."""
    found = _service(request)
    if found is None:
        return _reply({"detail": _NOT_READY}, 503)
    gloves, token = found
    if not control_token_valid(request.headers.get("x-control-token"), token):
        return _reply({"detail": "control token rejected"}, 403)
    operator = request.query_params.get("operator")
    try:
        name, data = await gloves.stored_file(operator, side)
    except GloveRefusal as refused:
        return _refused(gloves, refused, operator)
    return _reply({"side": side, "name": name, "content": base64.b64encode(data).decode("ascii")})


@router.post("/api/gloves/files/copy")
async def copy_files(request: Request) -> JSONResponse:
    """Write copies of an operator's two calibration files into ``folder``, a folder of the computer the backend
    runs on, both or neither; ``replace`` true lets them take the place of files already there. Answers
    ``{"folder", "left", "right"}``: where the copies are and what they are called. A refusal for files already
    there carries ``exists``, the hands whose files they are, for the page to ask before it sends ``replace``."""
    gloves, body, refusal = await _change(request)
    if gloves is None or body is None:
        return refusal
    try:
        written = await gloves.copy_out(body.get("operator"), body.get("folder"), body.get("replace"))
    except GloveRefusal as refused:
        return _refused(gloves, refused, body.get("operator"))
    return _reply(written)


@router.post("/api/gloves/calibration/confirm")
async def confirm_step(request: Request) -> JSONResponse:
    """Start the step the operator confirmed, by the token CaptureServer gave it; a step that is no longer the
    one waiting is refused and changes nothing."""
    gloves, body, refusal = await _change(request)
    if gloves is None or body is None:
        return refusal
    try:
        await gloves.confirm(body.get("calibration"), body.get("token"))
    except GloveRefusal as refused:
        return _refused(gloves, refused, body.get("operator"))
    return _reply(gloves.state(body.get("operator")))


@router.post("/api/gloves/calibration/cancel")
async def cancel_calibration(request: Request) -> JSONResponse:
    """Cancel the calibration the page shows; nothing is saved, and capture comes back."""
    gloves, body, refusal = await _change(request)
    if gloves is None or body is None:
        return refusal
    try:
        await gloves.cancel_calibration(body.get("calibration"))
    except GloveRefusal as refused:
        return _refused(gloves, refused, body.get("operator"))
    return _reply(gloves.state(body.get("operator")))
