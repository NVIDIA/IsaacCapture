# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""HTTP surface of the controller-glove offset tool: build a labelling session from a recorded take, show its
sampled frames, fit the offsets to the fingertips the operator clicked, and install them.

The session itself is ``glove_offset_session.GloveOffsetSession``, kept on ``app.state.glove_session`` so the
calibration overview can show it. Every route needs the run's control token: the frames are camera pictures
and an install replaces a station calibration. What the calibration service knows of the recorder is asked
on the event loop; finding a take on disk, reading it, fitting and writing the file run in worker threads.

One session exists at a time, whichever browser built it, so every session has an id. A request that names
the session it means is refused once another has taken its place; one that names none means the current one.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from .calibration_common import (
    CalibrationHost,
    CalibrationRefusal,
    admitted,
    admitted_body,
    jpeg,
    refused,
    reply,
)
from .glove_offset_session import GloveOffsetSession, InstalledUnlogged, build_session, sample_count

logger = logging.getLogger("isaaccapture.egocap.glove_offset_routes")

router = APIRouter()

#: The station role whose camera the hands are labelled in, and the tool whose last take is the default.
_HEAD_CAMERA_ROLE = "ego"
_TOOL = "glove"
#: More digits than any sample index has; a longer path segment is refused before it is converted.
_MAX_INDEX_DIGITS = 4
#: Where a request names the session it means: a key of a change's body, a query parameter of a sample read.
_SESSION_KEY = "session"
#: Where an install's reply says what became of the recording batch, as the headset install's reply does.
_BATCH_KEY = "recording_batch"

_NO_SESSION = "there is no labelling session; prepare one from a take first"
_REPLACED = "This labelling session was replaced by a newer one. Reopen the tool to go on."
_BUILD_FAILED = "the labelling session could not be prepared"
_READ_FAILED = "the labelling session could not be read"
_FIT_FAILED = "the fit could not be carried out"
_INSTALL_FAILED = "the offsets could not be installed"
_BATCH_NOT_ENDED = (
    "The offsets were installed, but the recording batch could not be ended. Start a new batch before recording."
)

#: Installs under way, held here because the event loop keeps only weak references to tasks.
_INSTALLS: set[asyncio.Future[Any]] = set()


def _current(request: Request) -> GloveOffsetSession | None:
    """The labelling session the application holds, if any."""
    return getattr(request.app.state, "glove_session", None)


def _no_session() -> JSONResponse:
    """The reply to a request about a session when there is none."""
    return reply({"detail": _NO_SESSION}, 404)


def _meant(session: GloveOffsetSession | None, named: Any) -> JSONResponse | None:
    """Why a request does not get the session the application holds, or None when it does: there is none,
    or the request names another, which a newer one has replaced."""
    if session is None:
        return _no_session()
    # A request that names no session means whichever is current.
    if named is not None and named != session.id:
        return reply({"detail": _REPLACED}, 409)
    return None


def _session_for_read(
    request: Request, *, named: bool = False
) -> tuple[CalibrationHost | None, GloveOffsetSession | None, JSONResponse | None]:
    """The service and the session a read is about, or the refusal: not started, a wrong token, no session,
    or, with ``named``, a session other than the one the request's query names."""
    host, refusal = admitted(request)
    if refusal is not None:
        return None, None, refusal
    session = _current(request)
    refusal = _meant(session, request.query_params.get(_SESSION_KEY) if named else None)
    return (host, session, None) if refusal is None else (None, None, refusal)


async def _session_for_change(
    request: Request,
) -> tuple[CalibrationHost | None, GloveOffsetSession | None, dict[str, Any] | None, JSONResponse | None]:
    """The service, the session and the body of a change, or the refusal; the credential is checked first."""
    host, body, refusal = await admitted_body(request)
    if body is None:
        return None, None, None, refusal
    # Looked for only after the token was accepted, so a caller without it learns nothing of the session.
    session = _current(request)
    # Before any work: clicks placed on one session's frames must never be fitted to another's.
    refusal = _meant(session, body.get(_SESSION_KEY))
    if refusal is not None:
        return None, None, None, refusal
    return host, session, body, None


async def _in_worker(work: Callable[[], Any], failure: str) -> tuple[Any, JSONResponse | None]:
    """Run blocking work in a worker thread: its result, or the reply saying why there is none."""
    try:
        return await asyncio.to_thread(work), None
    except CalibrationRefusal as refusal:
        return None, refused(refusal)
    except Exception:
        # Whatever broke may name a path or a library's internals: the log gets it, the page a sentence.
        logger.exception("Glove offset tool: %s", failure)
        return None, reply({"detail": failure}, 500)


async def _owned(work: Coroutine[Any, Any, JSONResponse]) -> JSONResponse:
    """Run a request's work as a task of its own: a page that closes its request must not leave the offsets
    installed and the batch not ended."""
    task = asyncio.ensure_future(work)
    _INSTALLS.add(task)
    task.add_done_callback(_INSTALLS.discard)
    return await asyncio.shield(task)


def _sample_index(text: str) -> int:
    """A sample's index from its path segment; anything but a short run of digits names no sample."""
    # Bounded before conversion, and ASCII only: other scripts' digits convert too and would alias a sample.
    plain = text.isascii() and text.isdigit() and len(text) <= _MAX_INDEX_DIGITS
    return int(text) if plain else -1


async def _build_arguments(host: CalibrationHost, body: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """The take a request names and what building a session of it takes besides, checked on the event loop,
    where the recorder's state is. The take is not looked for here: that reads the filesystem."""
    # What is malformed is refused before the service is asked anything.
    n_samples = sample_count(body.get("samples"))
    take = body.get("take")
    if take is not None and not isinstance(take, str):
        raise CalibrationRefusal(400, "take must be a take's path under the recording output, or null")
    # A take still being written has no finalized episode to read, and its video is not complete.
    writing = host.take_in_progress()
    if writing is not None:
        raise CalibrationRefusal(409, writing)
    # With no station in use the head camera comes from the stored settings, which another page can have
    # changed since the service last read them.
    await host.refresh_roles()
    camera = host.camera_for(_HEAD_CAMERA_ROLE)
    if camera is None:
        raise CalibrationRefusal(409, "The station in use has no head camera assigned.")
    return take, {"camera": camera, "calibration_dir": host.calibration_dir(), "n_samples": n_samples}


@router.post("/api/calibration/glove/session")
async def create_session(request: Request) -> JSONResponse:
    """Build the labelling session from a take; it replaces the earlier session once it is ready."""
    host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    try:
        take, arguments = await _build_arguments(host, body)
    except CalibrationRefusal as refused_build:
        return refused(refused_build)
    # The service confines the take to the recording output and refuses one it does not hold. It follows
    # links and looks at files to do so, which a slow disk must not make the event loop wait for.
    episode_dir, failed = await _in_worker(lambda: host.resolve_take(take, _TOOL), _BUILD_FAILED)
    if failed is not None:
        return failed
    # Back on the loop: the take's name is answered from the service's memory.
    name = host.take_name(episode_dir)
    session, failed = await _in_worker(lambda: build_session(episode_dir, take=name, **arguments), _BUILD_FAILED)
    if failed is not None:
        return failed
    # Only now: a build that fails leaves the operator the session they were labelling.
    request.app.state.glove_session = session
    return reply(session.summary())


@router.get("/api/calibration/glove/session")
async def read_session(request: Request) -> JSONResponse:
    """The labelling session: its id and take, its offsets as they stand, each hand's fit, whether to install,
    which camera description it projects with, and whether what it was built from has changed since."""
    host, session, refusal = _session_for_read(request)
    if session is None:
        return refusal  # type: ignore[return-value]
    # Asked here, not in the worker: the service answers it on this loop.
    directory = host.calibration_dir()
    # Looked at again here, and off the loop: a tool that is reopened must learn that the calibration was
    # replaced under its session, or the calibration directory changed, before it offers to go on labelling.
    _reason, failed = await _in_worker(lambda: session.stale_reason(directory), _READ_FAILED)
    return failed if failed is not None else reply(session.summary())


@router.get("/api/calibration/glove/session/samples/{index}")
async def read_sample(request: Request, index: str) -> JSONResponse:
    """One sampled frame's overlay, drawn under the session's offsets as they stand now."""
    _host, session, refusal = _session_for_read(request, named=True)
    if session is None:
        return refusal  # type: ignore[return-value]
    try:
        return reply(session.sample(_sample_index(index)))
    except CalibrationRefusal as no_sample:
        return refused(no_sample)


@router.get("/api/calibration/glove/session/samples/{index}/frame")
async def read_sample_frame(request: Request, index: str) -> Response:
    """One sampled frame as recorded, as a JPEG."""
    _host, session, refusal = _session_for_read(request, named=True)
    if session is None:
        return refusal  # type: ignore[return-value]
    try:
        return jpeg(session.frame(_sample_index(index)))
    except CalibrationRefusal as no_sample:
        return refused(no_sample)


@router.post("/api/calibration/glove/session/fit")
async def fit_session(request: Request) -> JSONResponse:
    """Fit each hand with at least three clicks to the click list sent; the reply is the session."""
    host, session, body, refusal = await _session_for_change(request)
    if session is None:
        return refusal  # type: ignore[return-value]
    # Asked here, not in the worker: the service answers it on this loop.
    directory = host.calibration_dir()
    # A hand that is searched for from many starts takes a noticeable part of a second.
    summary, failed = await _in_worker(lambda: session.fit(body.get("clicks"), directory), _FIT_FAILED)
    return failed if failed is not None else reply(summary)


@router.post("/api/calibration/glove/session/turn")
async def turn_hand(request: Request) -> JSONResponse:
    """Turn one hand a quarter turn in place before it is fitted, for an operator who sees it drawn the wrong
    way round; the body names the hand (``side``) and the turn (``about``), and the reply is the session."""
    _host, session, body, refusal = await _session_for_change(request)
    if session is None:
        return refusal  # type: ignore[return-value]
    try:
        return reply(session.turn(body.get("side"), body.get("about")))
    except CalibrationRefusal as not_turned:
        return refused(not_turned)


@router.post("/api/calibration/glove/session/reset")
async def reset_session(request: Request) -> JSONResponse:
    """Go back to the offsets the session started from, forgetting its fits; the reply is the session."""
    _host, session, _body, refusal = await _session_for_change(request)
    if session is None:
        return refusal  # type: ignore[return-value]
    try:
        return reply(session.reset())
    except CalibrationRefusal as busy:
        return refused(busy)


async def _install_and_carry(
    host: CalibrationHost, session: GloveOffsetSession, operator: Any, directory: Path
) -> JSONResponse:
    """Write the session's offsets, then have the takes recorded next carry the file; the install's reply.
    Offsets that went in before the install failed are the station's all the same: the batch is ended for
    them too, and the refusal says they are installed."""

    def install() -> tuple[dict[str, Any] | None, InstalledUnlogged | None]:
        """The session's summary after its install, or the refusal of an install whose file went in."""
        try:
            return session.install(operator, directory), None
        except InstalledUnlogged as went_in:
            return None, went_in

    outcome, failed = await _in_worker(install, _INSTALL_FAILED)
    if failed is not None:
        return failed
    summary, unlogged = outcome
    # The recorder copied the calibration files into the open session before this install; the service ends
    # that batch when it can, and says what became of it.
    try:
        batch = await host.after_install()
    except Exception:
        # The file is written whatever became of the batch, so the reply must not read as a failed install.
        logger.exception("Glove offset tool: the batch could not be ended after the install")
        return reply({"detail": _BATCH_NOT_ENDED}, 500)
    if unlogged is not None:
        # In the headset tool's words for the same thing: the file, then what became of the batch.
        said = f"{unlogged.detail}. {batch['note'] or ''}".rstrip()
        return refused(CalibrationRefusal(unlogged.status, said, {"installed": True, _BATCH_KEY: batch}))
    return reply({**summary, _BATCH_KEY: batch})


@router.post("/api/calibration/glove/session/install")
async def install_session(request: Request) -> JSONResponse:
    """Install the session's offsets as the station's wrist-offset file; the reply is the session, with what
    became of the recording batch."""
    host, session, body, refusal = await _session_for_change(request)
    if session is None:
        return refusal  # type: ignore[return-value]
    # Asked here, not in the worker: the service answers it on this loop.
    directory = host.calibration_dir()
    return await _owned(_install_and_carry(host, session, body.get("operator"), directory))
