# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Whether a take has its time-aligned copy, and if not why, read from what is on the disk.

A take's state is one of seven words. ``aligned``: its copy lies in the folder of copies beside its group.
``refused``: the aligner decided the take cannot be aligned and left a marker there with its reason; that is
a decision about the take, the same every time, and nothing tries it again by itself. ``failed``: an attempt
did not finish for a cause that is not the take's (it took too long, its record could not be read, the
software is older than a file of the session), and a record there counts the attempts; it is tried again
after a wait that doubles with each failure, up to a cap and a number of attempts, unless the cause is one
that waiting does not mend (an unreadable record, newer software). ``aligning`` and
``waiting``: the worker has it in hand or queued. ``not_needed``: a take that is never aligned, one the
capture checks marked bad, one recorded without the timing evidence the aligner goes by, or one recorded in a
practice batch or by a calibration tool, whatever an earlier version left beside it. ``switched_off``:
a take that could be aligned and was left alone because the station's switch for time alignment is off; it is
a choice and counts as no failure.

Nothing here is kept in memory: the copy, the marker and the failure record are the aligner's own files in
the folder of copies, so the answer is the same after a restart. Only "the worker has it now" comes from the
running worker, and after a restart no take is in hand. The folder of copies holds the marker and the record
as hidden files beside the copies; the recorded take is never written to.

Every sentence here is fixed text. What a child process printed is shown only when it is the aligner's own
one-line reason with no path in it; anything else stays in the backend log.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import time
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from egocap.analytics.day_report import is_practice
from egocap.recording.aligned_writer import episode_qualification
from egocap.recording.capture_qc import QcDecision
from egocap.recording.episode_layout import (
    FINALIZATION_KEEP,
    EpisodeManifest,
    destination_path,
    write_json_atomic,
)

__all__ = [
    "ALIGNED",
    "ALIGNING",
    "FAILED",
    "NOT_NEEDED",
    "REFUSED",
    "STATES",
    "WAITING",
    "Failure",
    "aligned_copy",
    "clear_failure",
    "failure_record",
    "kept_for_alignment",
    "left_unaligned",
    "manifest_alignment",
    "manifest_final",
    "next_try",
    "not_aligned_note",
    "note_failure",
    "read_failure",
    "refused_marker",
    "stated",
    "switched_off_note",
    "take_alignment",
    "why_not_again",
]

#: The states, in the order a take passes through them.
WAITING, ALIGNING, ALIGNED, FAILED, REFUSED, NOT_NEEDED, SWITCHED_OFF = STATES = (
    "waiting",
    "aligning",
    "aligned",
    "failed",
    "refused",
    "not_needed",
    "switched_off",
)
#: Each state as the page's column words it.
WORDS = {
    WAITING: "Waiting",
    ALIGNING: "Aligning",
    ALIGNED: "Aligned",
    FAILED: "Failed",
    REFUSED: "Refused",
    NOT_NEEDED: "Not needed",
    SWITCHED_OFF: "Switched off",
}

#: Why an attempt did not finish, as the worker files it in the failure record.
TOOK_TOO_LONG, RECORD_UNREADABLE, NEWER_SOFTWARE, STOPPED, NOT_STARTED = (
    "took_too_long",
    "record_unreadable",
    "newer_software",
    "stopped",
    "not_started",
)
#: The sentence for each kind of failure. A kind this build does not know reads as a stopped aligner.
FAILURE_SENTENCES = {
    TOOK_TOO_LONG: "Alignment took too long and was stopped.",
    RECORD_UNREADABLE: "The take's record could not be read.",
    NEWER_SOFTWARE: (
        "A file of this take's session was written by newer software; the take is aligned once this "
        "software is updated."
    ),
    STOPPED: "The aligner stopped before it had finished.",
    NOT_STARTED: "The aligner could not be started.",
}

#: The failures a later attempt in the same run cannot mend: the record does not become readable by waiting,
#: and newer software arrives with a restart. Such a take is not tried again by itself; a start tries it once,
#: as it tries every take without a copy, and an operator can ask for it.
NOT_RETRIED = frozenset({RECORD_UNREADABLE, NEWER_SOFTWARE})

#: How long after its first failed attempt a take is tried again; each later wait is twice the one before.
RETRY_FIRST_WAIT_SECONDS = 60.0
#: The longest wait between two attempts, however many have failed.
RETRY_WAIT_CAP_SECONDS = 900.0
#: How many attempts may fail before a take stays failed until someone asks for it again or the backend is
#: next started. With the waits above that is about half an hour of trying.
MAX_ATTEMPTS = 6

#: Said of a refusal whose marker holds no sentence fit to show: a path, several lines, or nothing.
REFUSED_UNSAID = "The aligner refused this take; the backend log says why."
#: Why a take the capture checks marked bad has no aligned copy.
MARKED_BAD = "The capture checks marked this take bad, so it is not aligned."
#: Why a kept take without the aligner's timing evidence has none: an older recording, or a camera without
#: a sensor capture time.
NO_TIMING_EVIDENCE = "This take was recorded without the timing evidence alignment needs."
#: The station file's setting without which a tracking source has no qualified time, and so no take of the
#: station that holds it has the timing evidence.
LATENCY_SETTING = "alignment.tracking_latency_s"
#: Why a take of a practice batch has none: it is recorded and checked like any other and stays on the station,
#: so nothing is made of it for those who use the recordings. Not a fault, and never tried.
PRACTICE = "This take was recorded in a practice batch, and practice takes are not time-aligned."
#: Why a take a calibration tool recorded has none: the tools read the take as it was recorded, and it is
#: never uploaded. Not a fault, and never tried.
CALIBRATION = "This take was recorded by a calibration tool, and calibration takes are not time-aligned."
#: Why "Align again" is refused for a take that is not one it applies to. A take that is not needed is refused
#: with its own reason.
NO_SUCH_TAKE = "No such take is recorded here."
ALREADY_ALIGNED = "This take already has its time-aligned copy."
ALREADY_QUEUED = "This take is already waiting to be aligned."
#: Why it is refused when the refusal's marker cannot be removed: the take would only be refused again unseen.
MARKER_STAYS = "The record of this take's refusal could not be removed, so the take is left as it is."
#: Why a kept take that could be aligned has no copy while the station's switch is off: a choice, not a fault.
ALIGNMENT_OFF = (
    "Time alignment is switched off in Settings, so no aligned copy is made. Align now makes this take's."
)
#: What a failed take is told while the switch is off, in place of when it is tried next.
_NO_RETRY_WHILE_OFF = "It is not tried again while time alignment is switched off."
#: What a failed take is told while the worker holds it for another try.
_QUEUED_AGAIN = "It is waiting to be tried again."
#: What it is told once its wait is over and the worker has not looked yet.
_DUE_NOW = "It is tried again in a moment."
#: What the aligner's tool puts in front of its reason on the error stream.
_TOOL_PREFIX = "not aligned: "
#: The longest reason shown; the tool's own are a line of a few dozen words.
_MAX_REASON_CHARS = 400


def aligned_copy(final: Path) -> Path:
    """Where the aligned copy of the take at ``final`` goes: under the same name, in the folder of copies
    beside its group."""
    return final.parent.with_name(f"{final.parent.name}_aligned") / final.name


def refused_marker(final: Path) -> Path:
    """The hidden file in the folder of copies that says the take at ``final`` was refused, with the reason."""
    return aligned_copy(final).parent / f".{final.name}.refused"


def failure_record(final: Path) -> Path:
    """The hidden file in the folder of copies that counts the failed attempts for the take at ``final``."""
    return aligned_copy(final).parent / f".{final.name}.failed"


@dataclass(frozen=True)
class Failure:
    """What the failure record of one take says: the kind of the last failure, how many attempts have failed
    since the take was last asked for, and when the last one ended (seconds since the epoch)."""

    kind: str
    attempts: int
    at: float


def read_failure(final: Path) -> Failure | None:
    """The failure record of the take at ``final``; None when it has none. A record that cannot be read as
    one still says the take failed, once and at the time the file was written: it must not read as a take
    nobody has tried."""
    path = failure_record(final)
    try:
        written = path.stat().st_mtime
    except OSError:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Failure(str(data["kind"]), max(1, int(data["attempts"])), float(data["at"]))
    except (OSError, ValueError, KeyError, TypeError):
        return Failure(STOPPED, 1, written)


def next_try(failure: Failure) -> float | None:
    """When the take is tried again by itself, in seconds since the epoch: the first wait after the first
    failure, doubled for each failure since, never longer than the cap. None once ``MAX_ATTEMPTS`` have
    failed, and for a failure of a kind that waiting does not mend (``NOT_RETRIED``): the take then stays
    failed until someone asks for it again or the backend is next started."""
    if failure.attempts >= MAX_ATTEMPTS or failure.kind in NOT_RETRIED:
        return None
    return failure.at + min(RETRY_FIRST_WAIT_SECONDS * 2 ** (failure.attempts - 1), RETRY_WAIT_CAP_SECONDS)


def note_failure(final: Path, kind: str, now: float | None = None) -> Failure:
    """Count one more failed attempt for the take at ``final`` and return the record as written. The file is
    replaced whole, so a reader never sees half of one."""
    earlier = read_failure(final)
    attempts = (earlier.attempts if earlier is not None else 0) + 1
    failure = Failure(kind, attempts, time.time() if now is None else now)
    path = failure_record(final)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, {"kind": failure.kind, "attempts": failure.attempts, "at": failure.at})
    return failure


def clear_failure(final: Path) -> None:
    """Forget the failed attempts of the take at ``final``: it was aligned, refused, or asked for again."""
    with contextlib.suppress(OSError):
        failure_record(final).unlink()


def _refusal_reason(final: Path) -> str:
    """The aligner's reason for refusing the take at ``final``, as its marker holds it, when that is one
    line with no path in it; else the sentence that points at the log. The marker holds whatever the child
    wrote on its error stream, which for a child that broke is the interpreter's own text."""
    try:
        said = refused_marker(final).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return REFUSED_UNSAID
    reason = said.removeprefix(_TOOL_PREFIX).strip()
    unfit = not reason or "\n" in reason or "/" in reason or "\\" in reason or len(reason) > _MAX_REASON_CHARS
    return REFUSED_UNSAID if unfit else f"{reason[0].upper()}{reason[1:].rstrip('.')}."


def timing_evidence(final: Path, index_source: str) -> bool | None:
    """Whether the take at ``final`` carries qualified timing for the index camera and every source that took
    part, by its own evidence; None when that cannot be read. Reads the session's file and the take's own
    attributes, no recorded data."""
    try:
        index = int(final.name.removeprefix("episode_"))
        return all(episode_qualification(final.parent, index, index_source).values())
    except Exception:  # noqa: BLE001 - a session file of any shape, or none
        return None


def _has_timing_evidence(final: Path, index_source: str) -> bool:
    """Whether the take at ``final`` carries that evidence: the rule the worker's start-up scan goes by.
    Evidence that cannot be read is no evidence."""
    return timing_evidence(final, index_source) is True


def _clock(at: float) -> str:
    """A time of day as the page writes it, in this computer's time."""
    return datetime.datetime.fromtimestamp(at).strftime("%H:%M")


def _stamp(at: float) -> str:
    """A moment as the replies carry it: this computer's time with its offset, to the second."""
    return datetime.datetime.fromtimestamp(at).astimezone().isoformat(timespec="seconds")


def stated(state: str, reason: str | None = None, **more: Any) -> dict[str, Any]:
    """One take's state as the page is sent it. ``again`` is whether an operator may ask for the take: one
    that failed, was refused, or was left alone because alignment is switched off; no other."""
    told = {
        "state": state,
        "word": WORDS[state],
        "reason": reason,
        "attempts": 0,
        "next_try_at": None,
        "note": None,
        "again": state in (FAILED, REFUSED, SWITCHED_OFF),
    }
    told.update(more)
    return told


def _failed(failure: Failure, on: bool = True, queued: bool = False) -> dict[str, Any]:
    """The answer for a take whose last attempt failed: why, how many times it was tried, and what comes
    next. ``queued`` is whether the worker holds it for another try now, which goes before all else: a start
    queues a take that used up its tries, and an operator may ask for one while alignment is switched off.
    Else it says when it is tried next, or that it is not until someone asks, or while alignment is switched
    off (``on`` False). A time that has come is not given as one to wait for."""
    times = "once" if failure.attempts == 1 else f"{failure.attempts} times"
    again = None if queued or not on else next_try(failure)
    if queued:
        then = _QUEUED_AGAIN
    elif not on:
        then = _NO_RETRY_WHILE_OFF
    elif again is None:
        then = "It is not tried again until Align again is pressed or the backend is next started."
    elif again <= time.time():
        # Due, and the worker's next look takes it: within seconds, so no time of day is worth naming.
        again, then = None, _DUE_NOW
    else:
        then = f"Next try at {_clock(again)}."
    return stated(
        FAILED,
        FAILURE_SENTENCES.get(failure.kind, FAILURE_SENTENCES[STOPPED]),
        attempts=failure.attempts,
        next_try_at=None if again is None else _stamp(again),
        note=f"Tried {times}, last at {_clock(failure.at)}. {then}",
    )


def take_alignment(
    final: Path, *, kept: bool, index_source: str, busy: str | None = None, on: bool = True
) -> dict[str, Any]:
    """The state of the take whose finished data lies at ``final``, from the folder of copies beside it.

    ``kept`` is whether the take is one the aligner takes at all: finalized, kept and not marked bad.
    ``busy`` is what the running worker says of it: ``ALIGNING`` while it is in hand, ``WAITING`` while it is
    queued, None otherwise. ``on`` is the station's switch: off, a take nothing has tried and nobody asked
    for reads ``SWITCHED_OFF`` and not as waiting, and what an earlier attempt left (a copy, a refusal, a
    failure) reads as it is. Reads files.
    """
    # A copy is published by one rename, so one that is there is whole, whatever else lies beside it.
    if aligned_copy(final).is_dir():
        return stated(ALIGNED)
    if not kept:
        return stated(NOT_NEEDED, MARKED_BAD)
    if refused_marker(final).exists():
        return stated(REFUSED, _refusal_reason(final))
    if busy == ALIGNING:
        return stated(ALIGNING)
    # Before the queue is asked: a take that waits for another try still says why the last one failed.
    failure = read_failure(final)
    if failure is not None:
        return _failed(failure, on, queued=busy == WAITING)
    if busy == WAITING:
        return stated(WAITING)
    if not _has_timing_evidence(final, index_source):
        return stated(NOT_NEEDED, NO_TIMING_EVIDENCE)
    if not on:
        return stated(SWITCHED_OFF, ALIGNMENT_OFF)
    # Nothing has it in hand and nothing tried it: the worker's scan takes it at the next start.
    return stated(WAITING)


def left_unaligned(final: Path) -> bool:
    """Whether the take at ``final`` is left without a time-aligned copy by the aligner's own word: it has
    none, and a refusal or a failed attempt is recorded for it. A take that only waits is not one. Reads
    files."""
    return not aligned_copy(final).is_dir() and (refused_marker(final).exists() or failure_record(final).exists())


def not_aligned_note(number: int) -> str | None:
    """The day's sentence for the takes left without a time-aligned copy; None when there is none."""
    if number == 0:
        return None
    if number == 1:
        return "1 take not aligned: its time-aligned copy is missing."
    return f"{number} takes not aligned: their time-aligned copies are missing."


def _listed(sources: Collection[str]) -> str:
    """Source names as a sentence lists them."""
    return " and ".join(sources)


def latency_unset_detail(sources: Collection[str]) -> str:
    """What the station checklist says while the station aligns its takes and its file sets no latency for
    ``sources``: which setting is missing and what that does to the takes."""
    return (
        f"the station file sets no {LATENCY_SETTING} for {_listed(sources)}: takes are recorded, and none is "
        f'time-aligned (each reads "{WORDS[NOT_NEEDED]}") until it is set'
    )


def latency_unset_note(number: int, sources: Collection[str]) -> str | None:
    """The day's sentence for takes left without timing evidence at a station whose file sets no latency for
    ``sources``; None when no take of the day reads so or the file sets every latency."""
    if number == 0 or not sources:
        return None
    takes = "1 take of today reads" if number == 1 else f"{number} takes of today read"
    return (
        f'{takes} "{WORDS[NOT_NEEDED]}" for want of timing evidence, and the station file sets no '
        f"{LATENCY_SETTING} for {_listed(sources)}. Setting it helps only takes recorded after it is set."
    )


def switched_off_note(number: int) -> str:
    """What the day's report says while the station's switch is off: that nothing is aligned by itself, how
    many of the day's takes that left without a copy, and why the copies matter."""
    takes = "1 take of today has" if number == 1 else f"{number} takes of today have"
    return (
        f"Time alignment is switched off in Settings: {takes} no aligned copy for that reason. "
        "Aligned copies are what those who use the recordings usually want; switching it on again aligns "
        "the takes kept meanwhile."
    )


def why_not_again(state: dict[str, Any] | None) -> str | None:
    """Why "Align again" does not apply to a take in ``state``, as a sentence for the operator; None when it
    does: the take failed, was refused, or was left alone while alignment is switched off."""
    if state is None:
        return NO_SUCH_TAKE
    if state["state"] in (FAILED, REFUSED, SWITCHED_OFF):
        return None
    if state["state"] == ALIGNED:
        return ALREADY_ALIGNED
    # A take that is not needed says why itself; one in hand or queued is on its way already.
    return state["reason"] if state["state"] == NOT_NEEDED and state["reason"] else ALREADY_QUEUED


def manifest_final(output_root: Path, manifest: EpisodeManifest) -> Path:
    """Where a finalized take's data lies: under its routed slot, else in the session that recorded it."""
    if manifest.assignment:
        return output_root / destination_path(manifest.assignment)
    return output_root / manifest.session_id / manifest.final_path


def never_aligned(manifest: EpisodeManifest) -> str | None:
    """Why a take is never time-aligned by what it was recorded as, in a sentence; None for a take that is
    data. A take of a practice batch (by the reading upload and the day's report share: ``is_practice``) and
    a take a calibration tool recorded (``capture_checks_exempt``, which is what upload goes by too) are not
    data: neither is ever uploaded, so no copy is made of either."""
    if is_practice(manifest):
        return PRACTICE
    if manifest.capture_checks_exempt:
        return CALIBRATION
    return None


def kept_for_alignment(manifest: EpisodeManifest) -> bool:
    """Whether a take's record says it is one the aligner takes: finalized, kept, not marked bad, and
    neither a practice take nor a calibration take (``never_aligned``)."""
    return (
        manifest.storage_phase == "FINALIZED"
        and manifest.finalization == FINALIZATION_KEEP
        and manifest.qc_decision != QcDecision.FLAGGED_BAD.value
        and never_aligned(manifest) is None
    )


def manifest_alignment(
    output_root: Path, manifest: EpisodeManifest, index_source: str, busy: str | None = None, on: bool = True
) -> dict[str, Any] | None:
    """The state of the take a record describes; None for a take with no finished data to align (one that
    was rejected or discarded, or still waits). A quarantined take is not needed: it was marked bad and set
    apart. Neither is a take of a practice batch or of a calibration tool, and that is all that is said of
    one: a copy, a refusal or a failed attempt an earlier version left beside it stays where it is and
    changes nothing. Reads files."""
    # What the take was recorded as is said before what the checks made of it, here and where a take's
    # verdict is heard (``AutoAligner.submit``): a practice or calibration take that was also marked bad
    # reads the same in both places.
    never = never_aligned(manifest)
    if manifest.storage_phase == "QUARANTINED":
        return stated(NOT_NEEDED, never or MARKED_BAD)
    if manifest.storage_phase != "FINALIZED":
        return None
    if never is not None:
        return stated(NOT_NEEDED, never)
    final = manifest_final(output_root, manifest)
    return take_alignment(final, kept=kept_for_alignment(manifest), index_source=index_source, busy=busy, on=on)
