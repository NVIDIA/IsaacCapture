# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""HTTP surface of the rectification tool: the listing of each camera role's correction, a preview of a choice
on a picture of the camera, and saving the choices the launcher applies when the capture stack next starts;
choosing a kept take and looking through it frame by frame; and the corrected copy of a kept take, started,
watched and cancelled.

Every route needs the run's control token, the reads too: a preview is a camera picture, and a saved choice
changes what the station records. The routes that list the recording output or show a recorded frame are
admitted as the recordings browser admits its own (``recordings.header_refusal``): the same credential, and
the same refusal of a request a browser marks as coming from another site. They, and the start of a copy, are
also held to that browser's switch: on a station that left it off the service refuses them in one sentence
(``recordings.browsing_refusal``), after the credential has been checked. The handlers only admit the request
and hand it to the one ``RectificationService`` (rectification_service.py) on ``app.state.rectification``,
which decides everything and refuses with a sentence for the operator.
"""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from . import recordings
from .calibration_common import NOT_READY, CalibrationRefusal, admitted, admitted_body, refused, reply

router = APIRouter(prefix="/api/calibration/rectification")


def _tool(request: Request) -> Any | None:
    """The rectification service, or None in an application that was built without it."""
    return getattr(request.app.state, "rectification", None)


def _not_ready() -> JSONResponse:
    """The reply while the application holds no rectification service."""
    return reply({"detail": NOT_READY}, 503)


async def _answer(work: Awaitable[dict[str, Any]]) -> JSONResponse:
    """The reply to a service call: what it returned, or the refusal it raised."""
    try:
        return reply(await work)
    except CalibrationRefusal as refusal:
        return refused(refusal)


@router.get("")
async def read_rectification(request: Request) -> JSONResponse:
    """For each camera role: its calibration, the correction saved for it, what this run applies, and whether
    anything saved waits for the capture stack's next start."""
    _host, refusal = admitted(request)
    if refusal is not None:
        return refusal
    tool = _tool(request)
    return _not_ready() if tool is None else await _answer(tool.listing())


@router.post("/preview")
async def preview_rectification(request: Request) -> JSONResponse:
    """Plan one role's correction for the geometry sent and show a picture of its camera before and after."""
    _host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    tool = _tool(request)
    return _not_ready() if tool is None else await _answer(tool.preview(body))


@router.put("/plan")
async def save_rectification(request: Request) -> JSONResponse:
    """Save each role's correction, planned first; the reply is the listing, which says that what was saved
    waits for the capture stack's next start."""
    _host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    tool = _tool(request)
    return _not_ready() if tool is None else await _answer(tool.save_plan(body))


def _take_reader(request: Request) -> tuple[Any | None, JSONResponse | None]:
    """The tool for a request that lists or shows recordings, or the refusal: admitted as the recordings
    browser admits a request that carries the control token in its header."""
    refusal = recordings.header_refusal(request)
    if refusal is not None:
        return None, refusal
    tool = _tool(request)
    return (None, _not_ready()) if tool is None else (tool, None)


@router.get("/takes")
async def list_takes(request: Request) -> JSONResponse:
    """The folders under ``path`` of the recording output, each marked as a kept take or not, to choose a take
    from."""
    tool, refusal = _take_reader(request)
    if tool is None:
        return refusal  # type: ignore[return-value]
    return await _answer(tool.takes.takes(request.query_params.get("path", "")))


@router.get("/take")
async def describe_take(request: Request) -> JSONResponse:
    """What the kept take ``take`` holds: its cameras, how each was recorded, and the calibration its session
    froze."""
    tool, refusal = _take_reader(request)
    if tool is None:
        return refusal  # type: ignore[return-value]
    return await _answer(tool.takes.describe(request.query_params.get("take")))


@router.post("/take/frame")
async def read_take_frame(request: Request) -> JSONResponse:
    """One frame of a kept take: as recorded, corrected to the lens's whole view, and in the stored framing,
    each as far as the take's own files allow."""
    tool, refusal = _take_reader(request)
    if tool is None:
        return refusal  # type: ignore[return-value]
    _host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    return await _answer(tool.takes.frame(body))


@router.get("/copy")
async def read_copy(request: Request) -> JSONResponse:
    """Where the corrected copy of a take stands, its outcome once it has one, and what a copy can be asked
    for."""
    _host, refusal = admitted(request)
    if refusal is not None:
        return refusal
    tool = _tool(request)
    return _not_ready() if tool is None else await _answer(tool.copies.overview())


@router.post("/copy")
async def start_copy(request: Request) -> JSONResponse:
    """Start writing a corrected copy of a kept take, in the background."""
    _host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    tool = _tool(request)
    return _not_ready() if tool is None else await _answer(tool.copies.start(body))


@router.post("/copy/cancel")
async def cancel_copy(request: Request) -> JSONResponse:
    """Tell the copy being written to stop; it removes what it made and the job says nothing was written."""
    _host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    tool = _tool(request)
    return _not_ready() if tool is None else await _answer(tool.copies.cancel())
