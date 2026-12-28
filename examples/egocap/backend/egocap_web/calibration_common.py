# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What every calibration route shares: the refusal a tool raises, the replies, the credential check, the
checks on what a calibration file or a request says, pictures as a reply carries them, and what a route may
ask of the calibration service.

The calibration tools are split over several route modules (the recording and the camera solve, the glove
labelling session, the rectification plans). They agree on these few things here, so none of them imports
another.
"""

from __future__ import annotations

import base64
import json
import math
import re
from collections.abc import Awaitable, Iterable, Mapping
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from fastapi import Request
from fastapi.responses import JSONResponse, Response

from egocap.calibration import files, provenance, station_store

from .recording_command import control_token_valid
from .request_body import read_authorized_json

NO_STORE = {"Cache-Control": "no-store"}
#: A click list or a board is small; nothing a calibration route accepts comes near this.
MAX_BODY_BYTES = 256 * 1024
NOT_READY = "calibration is not available yet"

#: The role whose camera sits on the headset; only it has extrinsics, and the glove tool looks through it.
HEAD_ROLE = "ego"
#: How a role's camera is named to the operator, in a task text and in a refusal.
ROLE_PHRASES = {"ego": "head camera", "wrist_left": "left wrist camera", "wrist_right": "right wrist camera"}

NO_OPERATOR = "enter an operator name before installing a calibration"
UNKEPT_OPERATOR = (
    f"the operator name is longer than {station_store.MAX_OPERATOR_LENGTH} characters or holds a character the "
    "calibration log cannot keep; enter the name again"
)
NUMBER_TOO_LARGE = "it holds a number too large to be a calibration value"
#: Said of a file the station store put in place before its write of the calibration log failed: the file is
#: the station's, whatever the failed request says. Both tools' installs say it.
INSTALLED_UNLOGGED = "{name} is installed, but the calibration log was not updated"

#: How a finalized take's directory is named under its session, wherever a tool looks for one.
EPISODE_DIR = re.compile(r"episode_\d+")
#: Suffixes of the session directories that hold copies made from a recording, which no tool calibrates or
#: previews from: their times or their pixels are not the cameras'.
DERIVED_SUFFIXES = ("_aligned", "_rectified")

#: Why a name that leads to no finished take is refused, and why one that leads to a take still waiting is:
#: said in these words by whatever resolves a take, by its name or by its session's record.
NOT_A_TAKE = "that is not a recorded take"
TAKE_NOT_FINISHED = "that take was never finished; choose a take that was kept"

#: Room for a few of the recorder's reasons; a longer text is cut, since it is shown in a dialog.
_MAX_DETAIL_CHARS = 300
_JPEG_QUALITY = 80
#: The longer side, in pixels, of a live picture as a take's guide sends it, and its JPEG quality. The page asks
#: for it several times a second and draws it a few hundred pixels wide, so the camera's own size only costs:
#: drawing on and encoding a station camera's whole picture is most of a look's time and most of the reply.
LIVE_PREVIEW_SIDE = 960
LIVE_PREVIEW_QUALITY = 70


class CalibrationRefusal(Exception):
    """Why a calibration request is not carried out: an HTTP status and a short sentence for the operator.

    The sentence is shown in the browser as it is, so it names no directory and carries no exception text.
    ``extra`` is what the refusal's reply carries beside the sentence, for a page that reads more than words.
    """

    def __init__(self, status: int, detail: str, extra: Mapping[str, Any] | None = None) -> None:
        """Keep the status, the operator's sentence and what goes beside it."""
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.extra = dict(extra or {})


def bounded(value: Any) -> str:
    """A text for a refusal, cut to what a dialog shows."""
    return str(value)[:_MAX_DETAIL_CHARS]


def with_sentences(lead: str, sentences: Iterable[str]) -> str:
    """A refusal's ``lead`` followed by the whole ``sentences`` that explain it, as many as a dialog shows.

    A sentence is added whole or not at all: cut short, it would read as another finding than the one made.
    The lead is cut like any refusal text.
    """
    said, joint = bounded(lead), ". "
    for sentence in sentences:
        # The first that does not fit ends the list: a later one would be read as following the one before it.
        if len(said) + len(joint) + len(sentence) > _MAX_DETAIL_CHARS:
            break
        # The sentences end in their own full stop, so only the lead needs one put after it.
        said, joint = f"{said}{joint}{sentence}", " "
    return said


def finite(value: Any) -> Any:
    """A JSON value with every number JSON cannot carry (a NaN, an infinity) replaced by None, so one such
    number in a solve, a guide or a plan cannot make every later reply fail."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    return value


def decoded_jpeg(data: bytes) -> np.ndarray | None:
    """A live JPEG as a BGR image, or None when it does not decode."""
    # OpenCV raises on an empty buffer where it returns None for a damaged one.
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None


def jpeg_text(image: np.ndarray, quality: int = _JPEG_QUALITY) -> str:
    """A BGR image as the base64 JPEG text a page shows. Encoding work: for a worker thread."""
    _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def live_preview(image: np.ndarray) -> tuple[np.ndarray, float]:
    """A live picture at the size a take's guide sends it, and that size over the picture's own: shrunk to
    ``LIVE_PREVIEW_SIDE`` along its longer side, or the picture itself when it is no larger. Never enlarged,
    and never drawn on here: whoever marks it works on a copy. Resizing work: for a worker thread."""
    scale = LIVE_PREVIEW_SIDE / max(image.shape[:2])
    if scale >= 1:
        return image, 1.0
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


def size_wh(image: np.ndarray) -> tuple[int, int]:
    """An image's size as (width, height)."""
    return int(image.shape[1]), int(image.shape[0])


def install_operator(raw: Any, missing: str = NO_OPERATOR, unkept: str = UNKEPT_OPERATOR) -> str:
    """The operator an install is recorded under, spelled as the takes carry the name; refused (400) otherwise.

    Every install asks the station store's one rule, so the ledger and the takes never name one person two
    ways. ``missing`` and ``unkept`` are the tool's own sentences for a name that was not given, and for one
    that was and that the rule refuses.
    """
    name = station_store.operator_name(raw)
    if name is not None:
        return name
    # Told apart only by whether anything was typed: what the rule refuses of a typed name is the store's to say.
    typed = isinstance(raw, str) and raw.strip() != ""
    raise CalibrationRefusal(400, unkept if typed else missing)


def file_holds(path: Path, record: Mapping[str, Any]) -> bool:
    """Whether a calibration file's content is ``record``, as the station store would have written it.

    The store puts a file in place before it writes its log, so an install that failed can have gone in all the
    same; whoever asked for it looks here to tell. A file that cannot be read holds nothing.
    """
    try:
        # Without what the store itself states in the file it writes (when it was installed, what it
        # replaced), which no caller's record holds.
        installed = provenance.without_validity(files.read_json_object(Path(path)))
        # Compared as JSON text: a tuple in the record is a list once it has been a file, and a number JSON
        # writes as NaN equals itself there.
        return json.dumps(installed, sort_keys=True) == json.dumps(
            provenance.without_validity(record), sort_keys=True
        )
    except (files.CalibrationFileError, TypeError, ValueError):
        return False


def sendable(value: Any) -> bool:
    """Whether a value read from a file is text a reply can carry. A file written by hand can hold half of a
    surrogate pair, and a reply holding one cannot be encoded at all."""
    if not isinstance(value, str):
        return False
    # Asked by encoding it, as the reply would.
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def other_camera_problem(record: Mapping[str, Any], camera: str | None, name: str) -> str | None:
    """Why the calibration file ``name``, whose content is ``record``, must not be used for ``camera``, by the
    library's rule, which the launcher asks too: a solve stamps the camera it was made for, and a role can
    change hands afterwards. None when the file may be used. The sentence is written for the operator."""
    return files.other_camera_problem(record, camera, name)


class CalibrationHost(Protocol):
    """What a calibration route module may ask of the service on ``app.state.calibration``.

    Everything here but ``resolve_take`` answers from memory and belongs on the event loop, where the
    recorder's state lives. ``resolve_take`` looks at the filesystem, so it is for a worker thread.
    """

    def calibration_dir(self) -> Path:
        """The calibration directory, resolved now. It belongs to the backend, not to a station of the
        registry: putting another station in use leaves it where it is."""
        ...

    async def refresh_roles(self) -> None:
        """Read again which camera fills each role where that is kept in a file, off the event loop;
        ``camera_for`` then answers from memory. A tool asks before it resolves a role's camera, so it never
        works from what another tool happened to read last."""
        ...

    def camera_for(self, role: str) -> str | None:
        """The camera the station in use assigns to a role (``ego``, ``wrist_left``, ``wrist_right``)."""
        ...

    def roles_held(self) -> AbstractAsyncContextManager[str | None]:
        """Hold the camera roles as they are while a calibration is installed: no change of them begins
        until this is left. Entered, it answers why nothing may be installed now (a move of lens files that
        is not ended), or None."""
        ...

    def take_in_progress(self) -> str | None:
        """Why no solve may start now because the recorder is writing a take, else None."""
        ...

    def resolve_take(self, take: str | None, tool: str) -> Path:
        """The finalized episode directory a take names, relative to the recording output.

        ``None`` means the take the last recording of ``tool`` saved. Raises ``CalibrationRefusal`` when there
        is none, or when the name does not lead to a recorded episode inside the recording output.
        """
        ...

    def take_name(self, episode_dir: Path) -> str:
        """An episode directory as the page names it: its path relative to the recording output."""
        ...

    async def after_install(self) -> dict[str, Any]:
        """Make calibration files that were just installed reach the takes recorded next; call it once an
        install has been written, on the event loop.

        The recorder copies the calibration files into a session when the session opens, so the batch is
        ended when a session is open and no take is being written. A take in progress is never interrupted.
        The answer goes into the install's reply: ``ended`` (this call ended the batch), ``new_batch_needed``
        (a session stays open that does not hold the files) and ``note``, the sentence for the operator.
        """
        ...


def reply(body: dict[str, Any], status: int = 200) -> JSONResponse:
    """A non-cacheable JSON reply: every calibration answer changes under the page."""
    return JSONResponse(body, status_code=status, headers=NO_STORE)


def refused(refusal: CalibrationRefusal) -> JSONResponse:
    """The reply for a refusal: its sentence as ``detail``, and whatever it carries beside it."""
    return reply({**refusal.extra, "detail": refusal.detail}, refusal.status)


async def answer(work: Awaitable[dict[str, Any]]) -> JSONResponse:
    """The reply to a service call of either tool: what it returned, or the refusal it raised."""
    try:
        return reply(await work)
    except CalibrationRefusal as refusal:
        return refused(refusal)


def jpeg(data: bytes) -> Response:
    """A non-cacheable JPEG reply."""
    return Response(content=data, media_type="image/jpeg", headers=NO_STORE)


def service(request: Request) -> tuple[Any, str] | None:
    """The calibration service and the run's control token, or None before the application has started."""
    state = request.app.state
    host, context = getattr(state, "calibration", None), getattr(state, "recording_context", None)
    return None if host is None or context is None else (host, context.control_token)


def admitted(request: Request) -> tuple[Any, JSONResponse | None]:
    """The calibration service for a read, or the refusal: not started yet, or a wrong control token.

    Reads need the token as well as changes: they return camera pictures and who calibrated what.
    """
    found = service(request)
    if found is None:
        return None, reply({"detail": NOT_READY}, 503)
    host, token = found
    if not control_token_valid(request.headers.get("x-control-token"), token):
        return None, reply({"detail": "control token rejected"}, 403)
    return host, None


async def admitted_body(request: Request) -> tuple[Any, dict[str, Any] | None, JSONResponse | None]:
    """The calibration service and the JSON body of a change, or the refusal; the body is size-bounded."""
    found = service(request)
    if found is None:
        return None, None, reply({"detail": NOT_READY}, 503)
    host, token = found
    body, refusal = await read_authorized_json(request, token, MAX_BODY_BYTES)
    return host, body, refusal
