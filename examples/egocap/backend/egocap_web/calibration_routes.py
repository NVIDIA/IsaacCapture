# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""HTTP surface of the calibration tools: the overview, the calibration recording shared by the headset and
glove tools, the camera solve with its cancel, picked frames and install, and the live check of the installed
head-camera calibration, which records and writes nothing.

Every route needs the run's control token, reads too: they return camera pictures and who calibrated what. The
handlers only admit the request and hand it to the one ``CalibrationService`` (calibration_service.py), which
decides everything and refuses with a sentence for the operator. The glove tool's labelling session and the
rectification tool have route modules of their own; the overview only carries that session's summary and
whether a saved rectification waits for a restart.
"""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from .calibration_common import NOT_READY, CalibrationRefusal, admitted, admitted_body, jpeg, refused, reply

router = APIRouter(prefix="/api/calibration")


async def _answer(work: Awaitable[dict[str, Any]]) -> JSONResponse:
    """The reply to a service call: what it returned, or the refusal it raised."""
    try:
        return reply(await work)
    except CalibrationRefusal as refusal:
        return refused(refusal)


@router.get("")
async def read_overview(request: Request) -> JSONResponse:
    """What is installed, which camera fills each role, the board last used, and anything in progress."""
    host, refusal = admitted(request)
    if host is None:
        return refusal  # type: ignore[return-value]
    # Owned by the glove tool's routes; absent in an application built without them, and before a session.
    session = getattr(request.app.state, "glove_session", None)
    return await _answer(host.overview(None if session is None else session.summary()))


@router.post("/recording")
async def start_recording(request: Request) -> JSONResponse:
    """Start a calibration take for the camera tool or the glove tool."""
    host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    return await _answer(host.start_recording(body))


@router.get("/recording")
async def poll_recording(request: Request) -> JSONResponse:
    """Where the calibration recording stands, with the guide advanced by the newest live picture."""
    host, refusal = admitted(request)
    if host is None:
        return refusal  # type: ignore[return-value]
    # The picture the page already holds, by the name the last reply gave it: sent again only once it changed.
    return await _answer(host.poll_recording(request.query_params.get("have")))


@router.post("/recording/stop")
async def stop_recording(request: Request) -> JSONResponse:
    """Stop the calibration take and keep it."""
    host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    return await _answer(host.stop_recording())


@router.post("/recording/cancel")
async def cancel_recording(request: Request) -> JSONResponse:
    """Discard the calibration take."""
    host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    return await _answer(host.cancel_recording())


@router.post("/camera/solve")
async def start_solve(request: Request) -> JSONResponse:
    """Start solving a camera's calibration from a take, in the background."""
    host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    return await _answer(host.start_solve(body))


@router.get("/camera/job")
async def read_job(request: Request) -> JSONResponse:
    """Where the camera solve stands, and its graded result once it is done."""
    host, refusal = admitted(request)
    if host is None:
        return refusal  # type: ignore[return-value]
    return reply(host.job_status())


@router.post("/camera/job/cancel")
async def cancel_solve(request: Request) -> JSONResponse:
    """Tell the running solve to stop; the job is gone once its worker has left the solve."""
    host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    try:
        return reply(host.cancel_solve())
    except CalibrationRefusal as nothing_running:
        return refused(nothing_running)


@router.get("/camera/job/picks/{index}")
async def read_picked_frame(request: Request, index: str) -> Response:
    """One frame the finished solve picked, with its detected corners drawn, as a JPEG."""
    host, refusal = admitted(request)
    if host is None:
        return refusal  # type: ignore[return-value]
    try:
        # Taken as text, so anything that is not a frame's number is a 404 like a number out of range. A page
        # that names its solve is refused once the backend holds another: the number is then another frame's.
        return jpeg(await host.pick_image(index, request.query_params.get("solve")))
    except CalibrationRefusal as missing:
        return refused(missing)


@router.post("/camera/install")
async def install_calibration(request: Request) -> JSONResponse:
    """Install parts of the finished solve into the calibration directory, and end the batch that predates
    them so the next take is recorded with them."""
    host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    return await _answer(host.install(body))


def _live_check(request: Request) -> Any | None:
    """The live check's service (calibration_check.py), or None before the application has set it."""
    return getattr(request.app.state, "calibration_check", None)


@router.post("/check")
async def start_check(request: Request) -> JSONResponse:
    """Start a live check of the installed head-camera calibration. It reads the installed files and writes
    nothing: no take is recorded."""
    host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    check = _live_check(request)
    if check is None:
        return reply({"detail": NOT_READY}, 503)
    return await _answer(check.start(body))


@router.get("/check")
async def poll_check(request: Request) -> JSONResponse:
    """Where the live check stands, after a look at the newest live picture."""
    host, refusal = admitted(request)
    if host is None:
        return refusal  # type: ignore[return-value]
    check = _live_check(request)
    if check is None:
        return reply({"detail": NOT_READY}, 503)
    return await _answer(check.poll())


@router.post("/check/stop")
async def stop_check(request: Request) -> JSONResponse:
    """End the live check. There is nothing to keep or to undo: it wrote nothing."""
    host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    check = _live_check(request)
    if check is None:
        return reply({"detail": NOT_READY}, 503)
    return reply(await check.stop())
