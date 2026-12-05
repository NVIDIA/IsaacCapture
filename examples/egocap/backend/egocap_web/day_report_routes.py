# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""HTTP surface for the end-of-day report: today's takes for the station in use, saving the report, and
correcting a task or a studio, and asking for a take to be time-aligned again.

The report is read from the recording service's manifests (``egocap.analytics.day_report``), so it shows what
became of every take, with the station's time from the uptime log. Everything here needs the run's control
token: the report names operators and tasks, and a correction rewrites recorded metadata.

A correction is confined to a recorded session inside the recording output, refused for the session open for
recording here or in any other recorder, while a take is being written, while that session's take is being
time-aligned and while the session holds a take that is still to be filed by, or into, what is being
corrected, and replaces each metadata file whole. It holds two locks from before its first check to its last
write: this backend's own (session_locks.py), which the aligner and a second correction take, and the
recorder's lock on the session, so that no recorder opens the session meanwhile. Whether a recorder has the
session open, and which of its takes still wait, are the recorder's own rules (``OutputScan.held_closed``,
``takes_left_behind``): the ones that list a take on the page and resolve it there. It changes labels only;
recorded video and tracking stay as captured, a take's manifest keeps what the take was recorded under, and
nothing is ever moved: a studio correction relabels the session where it lies, whatever its folder is called.
Either correction is all or nothing: it answers with a failure only with the session's labels as they were,
or says which are not.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import logging
import re
import time
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from egocap.analytics.day_report import build_day_report, recorded_seconds
from egocap.data_processing.update_episode_task_description import (
    EpisodeRangeError,
    RelabelError,
    SessionConfigError,
    plan_session_studio,
    remove_interrupted_writes,
    stored_studio_name,
    update_episode_task_description,
)
from egocap.recording.episode_layout import (
    FINALIZATION_QUARANTINE,
    MANIFEST_DIR,
    ROUTE_ATTR,
    EpisodeManifest,
    LockFileNotPlain,
    quarantine_group,
    scan_session,
    write_json_atomic,
)
from egocap.recording.route import ROUTES_FILE, forget_group
from recording_service import SessionOpen, takes_left_behind

from . import alignment_state
from .auto_align import AlignAgainRefused
from .recording_command import MAX_TASK_DETAILS_CHARS, control_token_valid, interrupted_take
from .request_body import read_authorized_json
from .session_locks import ALIGNER, CORRECTION, SessionLocks
from .take_outcome import describe_manifest
from .upload_text import UPLOAD_WORDS

logger = logging.getLogger("isaaccapture.egocap.day_report_routes")

router = APIRouter()

_NO_STORE = {"Cache-Control": "no-store"}
_MAX_BODY_BYTES = 16 * 1024
#: Longer than any session path under the output; a longer one is refused before the filesystem is asked.
_MAX_SESSION_CHARS = 512
#: Room for a range of two long numbers; a longer value is not a take or a range.
_MAX_EPISODES_CHARS = 32
_NOT_A_SESSION = "that directory is not a recorded session"
# Matched whatever the letter case: on a disk that folds case another spelling names the same directory.
_EPISODE_DIR = re.compile(r"episode_\d+", re.IGNORECASE)
_ALIGNED_SUFFIX = "_aligned"
#: A take's id as the report lists it: its recording session's name, then its index there.
_TAKE_ID = re.compile(r"([^/\\]{1,512})/episode_(\d{1,9})")
#: Why "Align again" is refused on a station whose backend aligns nothing.
NO_ALIGNER = "this station does not time-align its takes"
#: The longest studio name taken; a station's studios are short names.
MAX_STUDIO_CHARS = 64
#: The studio names that are a folder's bookkeeping and never a studio a take was recorded in, as they compare
#: once letter case and underscores are set aside.
_RESERVED_STUDIOS = ("unmatched", "unknown")
#: Where the page offers Recover and Discard for a take that waits: the card of that title, which leads the
#: end-of-day dialog the corrections are made in.
_RESOLVE_IT = "must be recovered or discarded first, under Takes waiting for a decision"
#: Why a correction is refused while one of the session's takes waits to be recovered or discarded. The
#: recording service files such a take by the studio and task its manifest froze, and refuses to file it into a
#: group whose labels no longer say the same, so a correction made first would leave the take unrecoverable.
UNSETTLED_TAKE = (
    f"an interrupted take of this session {_RESOLVE_IT}: "
    "where it is filed depends on the labels it was recorded under"
)
#: Why a correction of a routed group, or of a session's quarantine folder, is refused while a take that is
#: to be filed there has not been moved there. Recovered later, the take is filed saying the labels it was
#: recorded under, and the corrected folder would hold two.
STILL_TO_BE_FILED = f"an interrupted take of this session {_RESOLVE_IT}: it is still to be filed in this group"
#: The same while a take's record cannot be read: nothing shows that no take is still waiting.
UNREADABLE_TAKE = "a take record of this session cannot be read, so its labels are left as they are"
#: Why a correction is refused for a session directory that holds a record written for another session: the
#: directory is a copy or was renamed, and nothing acts on what it cannot vouch for. No command resolves it.
COPIED_SESSION = (
    "a take record in this session's folder was written for another session: the folder was copied or renamed "
    "by hand, so its labels are left as they are"
)
#: Why a correction is refused for a session whose lock file is a link, a folder or a file with a second name:
#: a recorder writes into that file, and nothing is taken through one that leads elsewhere.
LOCK_NOT_A_FILE = "this session's lock is not an ordinary file, so its labels are left as they are"
#: Why a correction is refused while a recorder holds the session: this backend's, or any other on the output.
OPEN_IN_A_RECORDER = "this session is open in a recorder; end its batch there before correcting it"
#: Why a correction of a routed group is refused when the owning session's routes cannot be rewritten: a take
#: recorded later would still be sent to the group, which would no longer say what the take was recorded under.
ROUTES_UNREADABLE = (
    "the session's record of where its takes are filed cannot be rewritten, so its labels are left as they are"
)


class DayReportError(ValueError):
    """A refused correction, with a public, path-free reason. ``left_changed`` names the files that still
    carry the new label after a correction that failed and could not put them back; empty otherwise."""

    def __init__(self, reason: str, left_changed: tuple[str, ...] = ()) -> None:
        """``reason`` is the sentence the operator is shown."""
        super().__init__(reason)
        self.left_changed = left_changed


@dataclass(frozen=True)
class _Kind:
    """One kind of correction: what it is called in the log, and how a request's own fields become the write
    that rewrites a confined session's labels and says what it changed."""

    label: str
    #: From a request's fields to the write. The write is given the confined session and the route its
    #: session sends later takes by, which it drops before it changes the group's own studio or task, and
    #: answers with what it changed.
    prepare: Callable[[dict[str, Any]], Callable[[Path, _GroupRoute], dict[str, Any]]]


def _reply(body: dict[str, Any], status: int = 200) -> JSONResponse:
    """A non-cacheable JSON reply: the day changes with every take."""
    return JSONResponse(body, status_code=status, headers=_NO_STORE)


def _state(request: Request) -> tuple[Any, Any, Any, Path] | None:
    """The recording context, station service, uptime log and recording output, or None before startup."""
    state = request.app.state
    names = ("recording_context", "station_service", "station_uptime", "recording_output_root")
    found = tuple(getattr(state, name, None) for name in names)
    return None if any(item is None for item in found) else found  # type: ignore[return-value]


def _active_episode_id(snapshot: Any) -> str | None:
    """The take being recorded now, so the report does not call it interrupted. A take that was interrupted
    is not one: it is still the service's episode, and the report shows it as pending."""
    service = snapshot.service
    if service is None or service.episode is None or interrupted_take(service):
        return None
    return service.episode.episode_id


def _described(aligner: Any) -> Callable[[EpisodeManifest], dict[str, Any]]:
    """How each take of the report is worded: its reasons as on the page after the take, and, on a station
    that time-aligns its takes, the take's alignment state as the aligner's own files say it."""
    if aligner is None:
        return describe_manifest

    def with_alignment(manifest: EpisodeManifest) -> dict[str, Any]:
        """One take's wording with its alignment state; the report does not fail over the aligner's files."""
        try:
            alignment = aligner.describe(manifest)
        except Exception as exc:  # noqa: BLE001 -- whatever the folder of copies holds
            logger.error("The aligner could not say what became of a take: %s", type(exc).__name__)
            alignment = None
        return {**describe_manifest(manifest), "alignment": alignment}

    return with_alignment


def _gather(
    state: tuple[Any, Any, Any, Path], snapshot: Any, aligner: Any = None, latency_unset: Collection[str] = ()
) -> dict[str, Any]:
    """Today's report for the station in use, with its time; runs in a worker thread, since it walks the disk.
    ``snapshot`` is the recording coordinator's, taken on the event loop that owns its state, ``aligner``
    the background aligner of a station that has one, and ``latency_unset`` the tracking sources the station
    file sets no latency for."""
    _context, stations, uptime, root = state
    today = datetime.date.fromtimestamp(time.time()).isoformat()
    station = stations.label()
    # A station renamed today recorded its earlier takes under the old name; they are still its day. Each take's
    # reasons are worded as on the page after the take, so the summary and the take never disagree.
    report = build_day_report(
        root,
        today,
        stations=uptime.names(station),
        active_episode_id=_active_episode_id(snapshot),
        describe=_described(aligner),
    )
    if aligner is not None:
        # Counted here so the page, and the saved report, say it once: takes left without their copy.
        states = [
            (episode.get("alignment") or {}).get("state")
            for session in report["sessions"]
            for episode in session["episodes"]
        ]
        left = sum(state in (alignment_state.FAILED, alignment_state.REFUSED) for state in states)
        report["alignment"] = {"not_aligned": left, "note": alignment_state.not_aligned_note(left)}
        # Said while the station has alignment switched off, apart from the faults: a choice, not a failure.
        off = sum(state == alignment_state.SWITCHED_OFF for state in states)
        on = bool(getattr(aligner, "on", True))
        report["alignment"].update(
            on=on, switched_off=off, off_note=None if on else alignment_state.switched_off_note(off)
        )
        # Said once for the day: why takes read "Not needed", and that the setting does nothing for them.
        without_evidence = sum(
            (episode.get("alignment") or {}).get("reason") == alignment_state.NO_TIMING_EVIDENCE
            for session in report["sessions"]
            for episode in session["episodes"]
        )
        report["alignment"]["latency_note"] = alignment_state.latency_unset_note(without_evidence, latency_unset)
    return {
        "report": {**report, "station": station},
        "uptime": uptime.report(station),
        "today": today,
        "station_in_use": station,
    }


def _with_upload(gathered: dict[str, Any], upload: Any) -> dict[str, Any]:
    """Add to each take of a report whether it was uploaded: ``uploaded`` with when, ``waiting`` or ``never``.

    Whether, and never where to: the report can be saved and passed on. Without an uploader, or for a batch
    the uploader can say nothing about, the report is as it was: the day's report never fails over upload.
    Reads the upload records; in the worker thread with the rest.
    """
    if upload is None:
        return gathered
    for session in gathered["report"]["sessions"]:
        try:
            states = upload.take_states(session["session_id"])
        except Exception as exc:  # noqa: BLE001 -- whatever the uploader's own files do
            logger.error("The uploader could not say what was uploaded: %s", type(exc).__name__)
            states = None
        for episode in session["episodes"] if states is not None else ():
            # A take the uploader has no word about is one whose record it could not read: never uploaded.
            episode["upload"] = states.get(
                episode["episode_id"], {"state": "never", "at": None, "word": UPLOAD_WORDS["never"]}
            )
    return gathered


@router.get("/api/day-report")
async def read_day_report(request: Request) -> JSONResponse:
    """Today's takes for the station in use, by session, with totals per disposition and the station's time."""
    state = _state(request)
    if state is None:
        return _reply({"detail": "the report is not available yet"}, 503)
    if not control_token_valid(request.headers.get("x-control-token"), state[0].control_token):
        return _reply({"detail": "control token rejected"}, 403)
    upload, snapshot = getattr(request.app.state, "upload", None), state[0].coordinator.snapshot()
    aligner = getattr(request.app.state, "aligner", None)
    unset = _latency_unset(request)
    return _reply(await asyncio.to_thread(lambda: _with_upload(_gather(state, snapshot, aligner, unset), upload)))


def _latency_unset(request: Request) -> tuple[str, ...]:
    """The tracking sources the station file sets no latency for, as the application says it now; read on the
    event loop. None on an application that does not say."""
    unset = getattr(request.app.state, "tracking_latency_unset", None)
    return tuple(unset()) if unset is not None else ()


def _save(
    state: tuple[Any, Any, Any, Path],
    snapshot: Any,
    upload: Any = None,
    aligner: Any = None,
    latency_unset: Collection[str] = (),
) -> dict[str, Any]:
    """Write the report beside the daily log and refresh that log's recorded time; in a worker thread."""
    _context, _stations, uptime, _root = state
    gathered = _with_upload(_gather(state, snapshot, aligner, latency_unset), upload)
    station = gathered["station_in_use"]
    saved = {**gathered, "generated_at": datetime.datetime.now().isoformat(timespec="seconds")}
    name = uptime.save_report(station, saved)
    # The uptime log cannot measure what was recorded; the report gives the daily log that figure.
    total, kept = recorded_seconds(gathered["report"])
    activity_log = uptime.write_log(station, data_seconds=total, valid_seconds=kept)
    return {**gathered, "saved": {"report": name, "activity_log": activity_log}}


@router.post("/api/day-report/save")
async def save_day_report(request: Request) -> JSONResponse:
    """Save today's report as JSON on this machine and bring the daily log up to date."""
    state = _state(request)
    if state is None:
        return _reply({"detail": "the report is not available yet"}, 503)
    body, refused = await read_authorized_json(request, state[0].control_token, _MAX_BODY_BYTES)
    if body is None:
        return refused  # type: ignore[return-value]
    try:
        upload = getattr(request.app.state, "upload", None)
        aligner = getattr(request.app.state, "aligner", None)
        unset = _latency_unset(request)
        return _reply(
            await asyncio.to_thread(_save, state, state[0].coordinator.snapshot(), upload, aligner, unset)
        )
    except OSError:
        logger.exception("Could not save the day report")
        return _reply({"detail": "could not save the report"}, 503)


def _route_stamp(directory: Path) -> str | None:
    """The stamp the recording service leaves on a routed group, naming the session that fills it, or None
    when the directory carries none it can read."""
    try:
        stamp = json.loads((directory / "zarr.json").read_text()).get("attributes", {}).get(ROUTE_ATTR)
    except (OSError, ValueError, AttributeError):
        return None
    return stamp if isinstance(stamp, str) else None


def _confined_session(root: Path, raw: Any) -> Path:
    """A recorded session named relative to the recording output, refused unless it really is one inside it.

    Only two shapes hold recorded episodes: a recording-service session directly under the output, and a
    studio's group one level below. Anything else would have metadata written into a place that has none.
    """
    if not isinstance(raw, str) or raw.strip() == "":
        raise DayReportError("session must be a path under the recording output")
    # A NUL or an over-long name makes the path calls raise instead of answering.
    if "\x00" in raw or len(raw) > _MAX_SESSION_CHARS:
        raise DayReportError(_NOT_A_SESSION)
    try:
        return _recorded_session(root.resolve(), raw)
    except (OSError, UnicodeError):
        # A name the filesystem will not even look up, or that cannot be encoded for it, is not a session; the
        # cause is not the caller's to read.
        raise DayReportError(_NOT_A_SESSION) from None


def _recorded_session(base: Path, raw: str) -> Path:
    """The recorded session ``raw`` names under the resolved output ``base``; refused otherwise."""
    target = (base / raw).resolve()
    # Resolved first, so a traversal, an absolute path or a link out of the output are all caught here.
    if base not in target.parents:
        raise DayReportError("the session is outside the recording output")
    parts = target.relative_to(base).parts
    if any(part.startswith(".") for part in parts) or not target.is_dir():
        raise DayReportError(_NOT_A_SESSION)
    # A time-aligned copy and a single episode are corrected with the session they belong to, never alone.
    if any(part.lower().endswith(_ALIGNED_SUFFIX) for part in parts) or _EPISODE_DIR.fullmatch(target.name):
        raise DayReportError(_NOT_A_SESSION)
    session = len(parts) == 1 and (target / MANIFEST_DIR).is_dir()
    # A routed group is known by the recording service's stamp, not by what the directory happens to lack. A
    # stamp that names no session is no stamp: its owner would resolve to the output itself, where the checks
    # made of the owning session find nothing to refuse.
    stamp = _route_stamp(target) if len(parts) == 2 else None
    group = stamp is not None and Path(stamp.split("|", 1)[0]).name not in ("", "..")
    if not (session or group):
        raise DayReportError(_NOT_A_SESSION)
    # The time-aligned copy beside a session is rewritten with it, so it must be inside the output too.
    aligned = target.with_name(f"{target.name}_aligned")
    if aligned.is_symlink() or (aligned.exists() and base not in aligned.resolve().parents):
        raise DayReportError("the session's aligned copy is outside the recording output")
    # An episode is written through its own directory, so one that is a link would lead the write elsewhere.
    if any(episode.is_symlink() for tree in (target, aligned) for episode in tree.glob("episode_*")):
        raise DayReportError("the session holds a linked episode and cannot be corrected here")
    return target


def _owned_by(session: Any, directory: Path) -> bool:
    """Whether a directory is the open session itself or a routed group stamped as that session's."""
    try:
        if directory.samefile(session.session_path):
            return True
    except OSError:
        # A session path that cannot be compared is not this directory; the route stamp below still decides.
        pass
    stamp = _route_stamp(directory)
    return stamp is not None and stamp.startswith(f"{session.session_id}|")


def _refuse_while_recording(snapshot: Any, target: Path) -> None:
    """Refuse a correction while a take is being written, or to the session still open for recording.

    ``snapshot`` is from the moment the request was admitted. A take that starts after it cannot reach the
    target: a take is written to the session open then, which is refused here, or to a session opened later,
    which is always a new directory with route stamps of its own.
    """
    service = snapshot.service
    # An interrupted take is not being written; its session is still open, which the check below refuses.
    writing = service is not None and service.episode is not None and not interrupted_take(service)
    if snapshot.active_operation is not None or writing:
        raise DayReportError("finish or discard the current take before correcting a session")
    if service is not None and service.session is not None and _owned_by(service.session, target):
        raise DayReportError("this session is still open for recording; start a new batch first")


def _owning_session(root: Path, target: Path) -> Path:
    """The recording-service session whose manifests speak for ``target``: the session itself, or for a
    routed group the session its stamp names, which need not exist any more."""
    if (target / MANIFEST_DIR).is_dir():
        return target
    stamp = _route_stamp(target) or ""
    # The stamp is "<session id>|<group>"; only its first part names a directory, directly under the output.
    return root.resolve() / Path(stamp.split("|", 1)[0]).name


def _group_of(target: Path) -> str | None:
    """The name a routed group was recorded under, as its session's takes and routes name it: the second part
    of its stamp. None for a directory that is no routed group."""
    stamp = _route_stamp(target)
    return None if stamp is None or "|" not in stamp else stamp.split("|", 1)[1]


def _refuse_with_unsettled_take(owner: Path, target: Path) -> None:
    """Refuse a correction of either label of ``target`` while the session ``owner`` holds a take that is not
    settled and is still to be filed by, or into, what is being corrected.

    Which takes wait is the recorder's rule (``takes_left_behind``), the one that lists them on the page with
    Recover and Discard. A take the integrity check rejected is settled, also while its data is still on disk:
    it is never filed, and holds no correction.

    One that was recorded to be routed by its studio and has not been given its destination yet: reproduced
    against :func:`egocap.recording.route.assign_output`, once a routed group's studio or task differs from
    what such a take's manifest froze, filing the take into the group is refused, so it can no longer be
    recovered. The frozen values are the invariant; the labels wait for the take.

    And one whose destination is the folder being corrected, a routed group or the session's quarantine
    folder: recovered later it is moved there saying the labels it was recorded under, and the corrected
    folder would hold two studios. A take recorded with routing off is filed where it was recorded, by no
    label, and holds no correction of its session.
    """
    scan = scan_session(owner)
    waiting = [left.manifest for left in takes_left_behind(owner, scan) if not left.misplaced]
    if any(manifest.studio is not None and manifest.assignment is None for manifest in waiting):
        raise DayReportError(UNSETTLED_TAKE)
    group = _group_of(target)
    placed = [manifest.assignment.get("group") for manifest in waiting if isinstance(manifest.assignment, dict)]
    # A take the checks have not judged yet may still be set aside, and one they marked for it will be.
    if any(manifest.finalization in (None, FINALIZATION_QUARANTINE) for manifest in waiting):
        placed.append(quarantine_group(owner.name))
    if group is not None and group in placed:
        raise DayReportError(STILL_TO_BE_FILED)
    # A record written for another session is none of this session's takes, and no command acts on it.
    if scan.misplaced:
        raise DayReportError(COPIED_SESSION)
    # A record that cannot be read, or a sidecar that cannot be listed, may be a take that waits.
    if scan.problems:
        raise DayReportError(UNREADABLE_TAKE)


@contextlib.contextmanager
def _closed_to_recorders(coordinator: Any, owner: Path) -> Iterator[None]:
    """Hold the session ``owner`` closed to every recorder for the guard and the write, and refuse when one has
    it open now.

    Asked of the recording coordinator, so that "open" is one rule: the session's beat unchanged between two
    looks, and its lock, which is held without a beat of its own (``hold_closed_session``). The first
    correction of a session the coordinator has not watched waits for its second look. A session that is
    gone, of a routed group that outlived it, has no recorder to exclude, and nothing is created for a session
    no recorder ever locked. A lock file that is a link, a folder, or a file that has another name somewhere
    refuses the correction."""
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(coordinator.hold_closed_session(owner))
        except SessionOpen:
            raise DayReportError(OPEN_IN_A_RECORDER) from None
        except LockFileNotPlain:
            raise DayReportError(LOCK_NOT_A_FILE) from None
        except OSError:
            # A sidecar that cannot be looked into cannot say which takes wait in it either.
            raise DayReportError(UNREADABLE_TAKE) from None
        yield


class _GroupRoute:
    """The route by which the session ``owner`` sends its later takes to the routed group ``target``, for a
    correction that changes the group's studio or the task of every take in it.

    The recorder files a take into the group its session recorded for the take's studio, task and day, and
    refuses a group that no longer says the same. A corrected group therefore stops being a destination, and
    a later take claims a fresh one. Used under the recorder's lock on ``owner``; a take's own frozen
    assignment is not touched.
    """

    def __init__(self, owner: Path, target: Path) -> None:
        """Nothing is read or changed until a correction asks."""
        self._owner = owner
        self._target = target
        # The session's routes as they were before the group was dropped from them; None while it was not.
        self._dropped: dict[str, Any] | None = None

    def forget_unless(self, label: str, value: str) -> None:
        """Drop the group's route before the correction writes ``value`` as the group's own ``label``, or
        refuse the correction when that cannot be done. A group that already says ``value`` keeps its
        route: nothing about it will differ from what its session records under."""
        group = _group_of(self._target)
        if self._owner == self._target or group is None or not (self._owner / MANIFEST_DIR).is_dir():
            return
        try:
            said = json.loads((self._target / "zarr.json").read_text()).get("attributes", {}).get(label)
            if said == value:
                return
            routes_file = self._owner / MANIFEST_DIR / ROUTES_FILE
            before = json.loads(routes_file.read_text()) if routes_file.is_file() else None
            if forget_group(self._owner, group):
                self._dropped = before
                logger.info("A corrected group is no longer a destination for later takes of its session")
        except (OSError, ValueError, AttributeError):
            logger.exception("The routes of a corrected group's session could not be rewritten")
            raise DayReportError(ROUTES_UNREADABLE) from None

    def put_back(self) -> None:
        """Give the group its route back after a correction that failed and left every label as it was: the
        group says what it said, so it is still where its session's takes of that studio and task belong."""
        if self._dropped is None:
            return
        try:
            write_json_atomic(self._owner / MANIFEST_DIR / ROUTES_FILE, self._dropped)
        except OSError:
            # Left dropped: a later take then claims a group of its own, and none is refused.
            logger.exception("The route of a group whose correction failed could not be put back")


#: Why a correction is refused while the session's labels are held, by who holds them.
_HELD = {
    # The aligner copies a take's labels before it publishes the copy; a correction made in between would
    # reach the recording and miss the copy. An alignment can take minutes, so the correction does not wait.
    ALIGNER: "time alignment of this take is still running; try again in a moment",
    # Two corrections interleaved would leave the episodes, config.yaml and the aligned copy disagreeing.
    CORRECTION: "another correction of this session is still being written; try again in a moment",
}


def _corrected(
    state: tuple[Any, Any, Any, Path],
    snapshot: Any,
    body: dict[str, Any],
    locks: SessionLocks,
    kind: _Kind,
    upload: Any = None,
) -> dict[str, Any]:
    """Apply one correction to the session ``body`` names, under every rule a correction is held to; runs in
    a worker thread. ``kind`` checks the body's own fields and gives the write, which rewrites the labels of
    the confined session and says what it changed. ``snapshot`` is the recording coordinator's, taken on the
    event loop that owns its state, and ``locks`` is shared with the background aligner."""
    context, _stations, _uptime, root = state
    target = _confined_session(root, body.get("session"))
    _refuse_while_recording(snapshot, target)
    write = kind.prepare(body)
    # Held across every file the correction writes; the aligner takes the same lock before it copies labels.
    holder = locks.acquire(target, CORRECTION)
    if holder is not None:
        raise DayReportError(_HELD[holder])
    try:
        owner = _owning_session(root, target)
        route = _GroupRoute(owner, target)
        with _closed_to_recorders(context.coordinator, owner):
            # Asked under both locks, immediately before the first write.
            _refuse_with_unsettled_take(owner, target)
            # What a correction that was killed part-way left behind goes before this one writes.
            removed = remove_interrupted_writes(target)
            if removed:
                logger.info("Removed %d file(s) an interrupted correction left in the session", len(removed))
            try:
                changed = write(target, route)
            except RelabelError as exc:
                # Every label is as it was: the group still says what its session records under.
                if not exc.left_changed:
                    route.put_back()
                raise
    except EpisodeRangeError as exc:
        raise DayReportError(f"episodes: {exc}") from None
    except DayReportError:
        raise
    except RelabelError as exc:
        # The sentence names the session's own files and says what became of its labels.
        logger.exception("A %s correction could not be written", kind.label)
        if exc.left_changed:
            # Some labels could not be put back, and which takes hold them is not known take by take: every
            # take of the group is taken for changed, so none stays uploaded as it no longer is.
            _tell_upload(upload, target, _take_names(target))
        raise DayReportError(str(exc), exc.left_changed) from None
    except SessionConfigError as exc:
        # Found before anything was written.
        raise DayReportError(f"{exc}, so nothing was changed") from None
    except (OSError, ValueError):
        # The library's messages carry paths; the cause goes to the log and the operator gets the outcome.
        logger.exception("A %s correction could not be written", kind.label)
        raise DayReportError("the session's metadata could not be updated") from None
    finally:
        locks.release(target)
    # The corrected takes' files are no longer what was uploaded: they are sent again.
    _tell_upload(upload, target, changed["updated"])
    return {"session": target.relative_to(root.resolve()).as_posix(), **changed}


def _take_names(group: Path) -> list[str]:
    """The directory names of the takes a session or a routed group holds, as a correction names them."""
    try:
        return sorted(entry.name for entry in group.iterdir() if _EPISODE_DIR.fullmatch(entry.name))
    except OSError:
        return []


def _tell_upload(upload: Any, group: Path, names: Collection[str]) -> None:
    """Tell the uploader, where the application has one, that takes of a group had their files rewritten, so
    they and their time-aligned copies are sent again. The correction is on disk by now, so whatever keeps the
    uploader from noting it is logged and never turns the correction's answer into a failure."""
    if upload is None or not names:
        return
    try:
        upload.takes_changed(group, names)
    except Exception as exc:  # noqa: BLE001 -- whatever the uploader's own files do
        logger.error("The uploader could not be told of a correction: %s", type(exc).__name__)


def _task_correction(body: dict[str, Any]) -> Callable[[Path, _GroupRoute], dict[str, Any]]:
    """The write of a task correction, once its fields are known to be well formed."""
    task, episodes = body.get("task"), body.get("episodes")
    if not isinstance(task, str) or task.strip() == "" or len(task) > MAX_TASK_DETAILS_CHARS:
        raise DayReportError(f"task must be text of 1 to {MAX_TASK_DETAILS_CHARS} characters")
    if not isinstance(episodes, str) or len(episodes) > _MAX_EPISODES_CHARS:
        raise DayReportError("episodes must be a take or a range, such as 3 or 2-7")

    def write(target: Path, route: _GroupRoute) -> dict[str, Any]:
        """Relabel the named takes and say which were changed: checked whole first, and put back whole if a
        write fails. A correction of every take changes the session's own task as well, and a routed
        group that will say another task is dropped from its session's routes first."""
        corrected = task.strip()
        result = update_episode_task_description(
            target,
            episodes,
            task_description=corrected,
            on_session_task_change=lambda: route.forget_unless("task_description", corrected),
        )
        return {
            "updated": result.updated_episodes,
            "missing": result.missing_episodes,
            "config_updated": result.config_yaml_updated,
        }

    return write


def _studio_correction(body: dict[str, Any]) -> Callable[[Path, _GroupRoute], dict[str, Any]]:
    """The write of a studio correction, once the studio is known to be a name."""
    studio = body.get("studio")
    usable = isinstance(studio, str) and len(studio) <= MAX_STUDIO_CHARS and studio.isprintable()
    stored = stored_studio_name(studio) if usable else ""
    # A name that holds nothing, a hidden or relative one, and a folder's bookkeeping name are not studios,
    # however the bookkeeping name is cased or underscored.
    reserved = stored.replace("_", "").casefold() in _RESERVED_STUDIOS
    if stored == "" or stored.startswith(".") or reserved:
        raise DayReportError(f"studio must be a name of 1 to {MAX_STUDIO_CHARS} characters, such as Kitchen")

    def write(target: Path, route: _GroupRoute) -> dict[str, Any]:
        """Relabel the whole session where it lies and say what was written: checked whole first, and put
        back whole if a write fails. A routed group that will say another studio is dropped from its
        session's routes first."""
        plan = plan_session_studio(target, stored)
        if plan.episodes:
            route.forget_unless("studio", stored)
        result = plan.apply()
        return {
            "studio": result.studio_stored,
            "updated": result.updated_episodes,
            "config_updated": result.config_yaml_updated,
        }

    return write


#: The corrections the page can make.
_TASK = _Kind("task", _task_correction)
_STUDIO = _Kind("studio", _studio_correction)


async def _correction(request: Request, kind: _Kind) -> JSONResponse:
    """Authorize one correction request, apply it off the event loop, and answer with what changed or the
    reason it was refused."""
    state = _state(request)
    locks = getattr(request.app.state, "session_locks", None)
    if state is None or locks is None:
        return _reply({"detail": "the report is not available yet"}, 503)
    body, refused = await read_authorized_json(request, state[0].control_token, _MAX_BODY_BYTES)
    if body is None:
        return refused  # type: ignore[return-value]
    try:
        # Read here, not in the worker: the coordinator's state changes on this loop, so a thread could see
        # its fields part-way through a change.
        snapshot = state[0].coordinator.snapshot()
        upload = getattr(request.app.state, "upload", None)
        return _reply(await asyncio.to_thread(_corrected, state, snapshot, body, locks, kind, upload))
    except DayReportError as exc:
        refusal: dict[str, Any] = {"detail": str(exc)}
        # Said only by a correction that failed part-way and could not put every label back.
        if exc.left_changed:
            refusal["left_changed"] = list(exc.left_changed)
        return _reply(refusal, 400)


@router.post("/api/day-report/correct")
async def correct_session(request: Request) -> JSONResponse:
    """Correct the task of one take or a range of a session's takes."""
    return await _correction(request, _TASK)


@router.post("/api/day-report/studio")
async def correct_studio(request: Request) -> JSONResponse:
    """Correct the studio a whole session is labelled with, where the session lies: its files are not moved."""
    return await _correction(request, _STUDIO)


@router.post("/api/day-report/align")
async def align_again(request: Request) -> JSONResponse:
    """Queue a take that failed to align, or was refused, to be aligned again, and answer with its state.

    The body names the take by the id the report lists it under. The aligner removes what held the take back
    (its refusal marker, or its count of failed attempts) and queues it; the recorded take is not touched.
    Asked at any time, during a take too: an alignment runs in a low-priority child whenever its turn comes.
    Any other take is refused with the aligner's sentence.
    """
    state = _state(request)
    if state is None:
        return _reply({"detail": "the report is not available yet"}, 503)
    body, refused = await read_authorized_json(request, state[0].control_token, _MAX_BODY_BYTES)
    if body is None:
        return refused  # type: ignore[return-value]
    aligner = getattr(request.app.state, "aligner", None)
    if aligner is None:
        return _reply({"detail": NO_ALIGNER}, 409)
    raw = body.get("episode_id")
    named = _TAKE_ID.fullmatch(raw) if isinstance(raw, str) else None
    # A session is a folder directly in the recording output, by a name that is no hidden entry and no way up.
    if named is None or named.group(1).startswith("."):
        return _reply({"detail": "that is not a take of a recorded session"}, 400)
    try:
        alignment = await aligner.align_again(named.group(1), int(named.group(2)))
    except AlignAgainRefused as exc:
        return _reply({"detail": str(exc)}, 409)
    logger.info("Alignment asked again for take %s of a session", named.group(2))
    return _reply({"episode_id": raw, "alignment": alignment})
