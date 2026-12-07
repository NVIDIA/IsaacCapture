# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""HTTP surface of the controller-glove offset tool: build a labelling session from a recorded take, show its
sampled frames, fit the offsets to the fingertips the operator clicked, and install them.

The session itself is ``glove_offset_session.GloveOffsetSession``, kept on ``app.state.glove_session`` so the
calibration overview can show it. Every route needs the run's control token: the frames are camera pictures
and an install replaces a station calibration. What the calibration service knows of the recorder is asked
on the event loop; finding a take on disk, reading it, fitting and writing the file run in worker threads.

Preparing a session and fitting compete with a take for the processor, so both stand aside for one: neither
starts while the application says a take holds background work, and one under way gives up at its next step
when the recorder announces a take (``hold_for_a_take``). The operator asks again once the take has ended.

One session exists at a time, whichever browser built it, so every session has an id. A request that names
the session it means is refused once another has taken its place; one that names none means the current one.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import Callable, Coroutine, Iterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from .calibration_common import (
    CalibrationHost,
    CalibrationRefusal,
    admitted,
    admitted_body,
    bounded,
    jpeg,
    refused,
    reply,
)
from .calibration_moves import ROLE_WORDS, quoted
from .glove_offset_session import (
    BUILD_STOOD_ASIDE,
    FIT_STOOD_ASIDE,
    GloveOffsetSession,
    InstalledUnlogged,
    build_session,
    sample_count,
)
from .session_roles import recorded_roles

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

_NO_HEAD_CAMERA = "The station in use has no head camera assigned."

#: Installs under way, held here because the event loop keeps only weak references to tasks.
_INSTALLS: set[asyncio.Future[Any]] = set()
#: Preparations and fits under way: each one's signal, which tells its worker thread that a take is coming.
_WORKING: set["_TakeSignal"] = set()
#: Their worker threads, held here because the event loop keeps only weak references to tasks.
_THREADS: set[asyncio.Future[Any]] = set()


class _TakeSignal:
    """Tells one preparation or fit that a take is coming. Listed in ``_WORKING`` from the event loop until
    its request has ended and every worker thread it started has returned: a thread cannot be stopped, so
    it outlives a request that was cancelled and must still hear of a take."""

    def __init__(self) -> None:
        self._coming = threading.Event()
        #: The request, and each worker thread that has not returned.
        self._holders = 1
        _WORKING.add(self)

    def announce(self) -> None:
        """Say that a take is coming."""
        self._coming.set()

    def coming(self) -> bool:
        """Whether a take was announced; asked from the worker thread."""
        return self._coming.is_set()

    def release(self) -> None:
        """One holder has ended; the last one takes the signal off the list."""
        self._holders -= 1
        if not self._holders:
            _WORKING.discard(self)

    async def in_thread(self, work: Callable[[], Any]) -> Any:
        """Run ``work`` in a worker thread and hold the signal until the thread returns, whatever becomes
        of the request that waits for it."""
        self._holders += 1
        thread = asyncio.ensure_future(asyncio.to_thread(work))
        _THREADS.add(thread)
        thread.add_done_callback(self._returned)
        # Shielded: cancelling the request must not end the wait for the thread, which runs on regardless.
        return await asyncio.shield(thread)

    def _returned(self, thread: asyncio.Future[Any]) -> None:
        """A worker thread has returned, on the event loop."""
        _THREADS.discard(thread)
        # Read so that a failure nobody waits for any more is not reported as never retrieved.
        if not thread.cancelled():
            thread.exception()
        self.release()


def hold_for_a_take() -> None:
    """Have every preparation and fit under way give up at its next step: a take is about to start.

    Called by the recorder on the event loop, before the first thing a start waits for. Nothing is resumed:
    a preparation given up leaves the session there was, a fit the offsets there were, and the reply says to
    ask again once the take has ended.
    """
    for signal in _WORKING:
        signal.announce()


@contextlib.contextmanager
def _aside_for_a_take(request: Request, host: CalibrationHost, held: str) -> Iterator[_TakeSignal]:
    """Admit work that competes with a take for the processor, on the event loop: refused (409) while a take
    is being written or was asked for, by the application's one answer, in ``held`` where the recorder has no
    sentence of its own. Gives the signal the work's thread is run under (``_in_worker``) and asks to learn
    that a take was announced meanwhile."""
    # Listed before the recorder is asked, so no take announced from here on is missed.
    signal = _TakeSignal()
    try:
        writing = host.take_in_progress()
        if writing is not None:
            raise CalibrationRefusal(409, writing)
        # A take that was asked for is not being written yet, and may be a moment away from it.
        if request.app.state.take_holds_background_work():
            raise CalibrationRefusal(409, held)
        yield signal
    finally:
        signal.release()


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


async def _in_worker(
    work: Callable[[], Any], failure: str, signal: _TakeSignal | None = None
) -> tuple[Any, JSONResponse | None]:
    """Run blocking work in a worker thread: its result, or the reply saying why there is none. Work that
    stands aside for a take is run under its ``signal``."""
    try:
        return await (asyncio.to_thread(work) if signal is None else signal.in_thread(work)), None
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


def _head_camera(episode_dir: Path, assigned: str | None) -> str:
    """The camera a take's hands are labelled in: the one its session recorded as the head camera, else the
    one the station assigns now, for a session that states no roles. Reads files, for a worker thread."""
    # The roles can have changed since the take: its video and its record are of the camera it was made with.
    camera = recorded_roles(episode_dir).get(_HEAD_CAMERA_ROLE) or assigned
    if camera is None:
        raise CalibrationRefusal(409, _NO_HEAD_CAMERA)
    return camera


async def _prepared(
    request: Request, host: CalibrationHost, take: str | None, n_samples: int, signal: _TakeSignal
) -> JSONResponse:
    """Build the session of the take a request names and put it in the earlier one's place; the reply."""
    # With no station in use the head camera comes from the stored settings, which another page can have
    # changed since the service last read them.
    await host.refresh_roles()
    assigned, directory = host.camera_for(_HEAD_CAMERA_ROLE), host.calibration_dir()
    # The service confines the take to the recording output and refuses one it does not hold. It follows
    # links and looks at files to do so, which a slow disk must not make the event loop wait for.
    episode_dir, failed = await _in_worker(lambda: host.resolve_take(take, _TOOL), _BUILD_FAILED)
    if failed is not None:
        return failed
    # Back on the loop: the take's name is answered from the service's memory.
    name = host.take_name(episode_dir)

    def build() -> GloveOffsetSession:
        """The session of the take, through the camera the take says was its head camera."""
        return build_session(
            episode_dir,
            take=name,
            camera=_head_camera(episode_dir, assigned),
            calibration_dir=directory,
            n_samples=n_samples,
            take_coming=signal.coming,
        )

    session, failed = await _in_worker(build, _BUILD_FAILED, signal)
    if failed is not None:
        return failed
    # Only now: a build that fails leaves the operator the session they were labelling.
    request.app.state.glove_session = session
    return reply(session.summary())


@router.post("/api/calibration/glove/session")
async def create_session(request: Request) -> JSONResponse:
    """Build the labelling session from a take; it replaces the earlier session once it is ready."""
    host, body, refusal = await admitted_body(request)
    if body is None:
        return refusal  # type: ignore[return-value]
    try:
        # What is malformed is refused before the service is asked anything.
        n_samples = sample_count(body.get("samples"))
        take = body.get("take")
        if take is not None and not isinstance(take, str):
            raise CalibrationRefusal(400, "take must be a take's path under the recording output, or null")
        # A take still being written has no finalized episode to read, and decoding one competes with it.
        with _aside_for_a_take(request, host, BUILD_STOOD_ASIDE) as signal:
            return await _prepared(request, host, take, n_samples, signal)
    except CalibrationRefusal as refused_build:
        return refused(refused_build)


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
    try:
        # A hand that is searched for from many starts takes a noticeable part of a second of the processor.
        with _aside_for_a_take(request, host, FIT_STOOD_ASIDE) as signal:
            summary, failed = await _in_worker(
                lambda: session.fit(body.get("clicks"), directory, signal.coming), _FIT_FAILED, signal
            )
    except CalibrationRefusal as held:
        return refused(held)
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


async def _role_changed_hands(host: CalibrationHost, session: GloveOffsetSession) -> str | None:
    """Why a session's offsets are not installed: another camera than the one the hands were labelled in is
    the head camera now, or none is. None while it is that camera. The caller holds the roles
    (``roles_held``), so the answer stands until the file is written."""
    await host.refresh_roles()
    now, fitted = host.camera_for(_HEAD_CAMERA_ROLE), quoted(session.camera)
    if now == session.camera:
        return None
    holder = "has no camera now" if now is None else f"is filled by {quoted(now)} now"
    return (
        f"These offsets were fitted through camera {fitted}, and the {ROLE_WORDS[_HEAD_CAMERA_ROLE]} role "
        f"{holder}; nothing was installed. Prepare the frames of a take of the camera now in the role, or give "
        f"the role back to {fitted}."
    )


async def _install_and_carry(host: CalibrationHost, session: GloveOffsetSession, operator: Any) -> JSONResponse:
    """Write the session's offsets, then have the takes recorded next carry the file; the install's reply.
    Offsets that went in before the install failed are the station's all the same: the batch is ended for
    them too, and the refusal says they are installed.

    Nothing is written while a move of lens files is not ended, or once the head camera is another camera
    than the one the hands were labelled in: the offsets were fitted through that camera's place on the
    headset."""

    def install(directory: Path) -> tuple[dict[str, Any] | None, InstalledUnlogged | None]:
        """The session's summary after its install, or the refusal of an install whose file went in."""
        try:
            return session.install(operator, directory), None
        except InstalledUnlogged as went_in:
            return None, went_in

    # Held against a change of the camera roles for as long as the file is written: files that name no
    # camera stay where they are at a change of hands, so the session's own look at them would not tell.
    async with host.roles_held() as half_done:
        refusal = half_done or await _role_changed_hands(host, session)
        if refusal is not None:
            return refused(CalibrationRefusal(409, bounded(refusal)))
        # Asked here, not in the worker: the service answers it on this loop.
        directory = host.calibration_dir()
        outcome, failed = await _in_worker(lambda: install(directory), _INSTALL_FAILED)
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
    return await _owned(_install_and_carry(host, session, body.get("operator")))
