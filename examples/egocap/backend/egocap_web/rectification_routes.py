# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""HTTP surface of the rectification tool: the listing of each camera role's correction, a preview of a choice
on a picture of the camera, and saving the choices the launcher applies when the capture stack next starts.

Every route needs the run's control token, the reads too: a preview is a camera picture, and a saved choice
changes what the station records. The handlers only admit the request and hand it to the one
``RectificationService`` (rectification_service.py) on ``app.state.rectification``, which decides everything
and refuses with a sentence for the operator.
"""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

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
