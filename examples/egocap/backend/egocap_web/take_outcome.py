# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What became of a take, in the words the operator reads.

The recording service reports a take's disposition, its reports and the recorder's own notes. This module turns
them into the outcome the page shows and into sentences that say which stream, what was measured against which
limit, and what to check. One wording serves the page after a take, the list of pending takes and the day's
summary, so the three never disagree.

Every sentence here is fixed text around measured numbers and configured names. A recorder note can hold raw
error text with a directory path in it, so none is ever passed on: each is replaced by the sentence for its
kind, and the note itself stays in the backend log. The one part of a note that is passed on is the reason a
capture source stopped, and only when it is one of the sentences the backend's own readiness check writes.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping
from typing import Any

from egocap.recording.capture_qc import QcDecision, advisory_results, deciding_results
from egocap.recording.dataset_check import (
    CheckResult,
    Outcome,
    QualityReport,
    no_posed_row_issue,
    report_from_dict,
)
from egocap.recording.episode_layout import (
    FINALIZATION_KEEP,
    FINALIZATION_QUARANTINE,
    FINALIZATION_REMOVE,
    FINALIZATION_RETAIN,
    UNRESOLVED_PHASES,
    EpisodeManifest,
)
from recording_service import Disposition, EpisodeResult, PendingEpisode
from recording_service.recording_service import ENCODER_STILL_RUNNING

from .readiness_text import readiness_sentence
from .recording_adapter import MANUS_GLOVE_SOURCE, MANUS_HAND_FIELDS, PICO_CONTROLLER_SOURCE

__all__ = [
    "NEEDS_RESTART",
    "NOT_RECOVERABLE_ENCODER_RUNNING",
    "STILL_RUNNING_AFTER_KILL",
    "STILL_RUNNING_AFTER_RETRY",
    "OUTCOMES",
    "STORAGE_SENTENCES",
    "describe_manifest",
    "describe_pending",
    "describe_result",
    "encoder_held",
    "needs_restart",
    "public_notes",
]

_logger = logging.getLogger("isaaccapture.egocap.take_outcome")

#: The outcomes the page shows, in the order of their headlines.
KEPT, FLAGGED, QUARANTINED, REJECTED, REJECTED_DATA_KEPT, DISCARDED, INTERRUPTED, CHECKING = OUTCOMES = (
    "kept",
    "flagged",
    "quarantined",
    "rejected",
    "rejected_data_kept",
    "discarded",
    "interrupted",
    # Not an end: the take is safe on disk and its checks have not ended. Its outcome follows.
    "checking",
)

#: How the page names each pose stream, in the vocabulary of its tracking view.
_STREAM_LABELS = {
    (PICO_CONTROLLER_SOURCE, "head_pose"): "headset",
    (PICO_CONTROLLER_SOURCE, "left_pose"): "left controller",
    (PICO_CONTROLLER_SOURCE, "right_pose"): "right controller",
    (MANUS_GLOVE_SOURCE, "left_hand_pose"): "left glove",
    (MANUS_GLOVE_SOURCE, "right_hand_pose"): "right glove",
}
_SOURCE_LABELS = {PICO_CONTROLLER_SOURCE: "headset and controllers", MANUS_GLOVE_SOURCE: "gloves"}
#: What to check when a stream of this source stops changing or stops arriving.
_SOURCE_HINTS = {
    PICO_CONTROLLER_SOURCE: "Check that the headset and both controllers are on, charged and in view.",
    MANUS_GLOVE_SOURCE: "Check the glove's battery and connection.",
}


#: What a row of a source holds when it counts as tracked, where that is more than one pose.
_WHOLE_POSE = {MANUS_GLOVE_SOURCE: "a pose for both hands"}


def _stream(item: str) -> tuple[str, str]:
    """The label and the hint for a ``<source>/<field>`` check item; an unknown stream is named as recorded."""
    source, _, field = item.partition("/")
    label = _STREAM_LABELS.get((source, field), item)
    return label, _SOURCE_HINTS.get(source, "")


def _source(item: str) -> tuple[str, str]:
    """The label and the hint for a check item that is a whole tracking source."""
    return _SOURCE_LABELS.get(item, item), _SOURCE_HINTS.get(item, "")


def _with_hint(sentence: str, hint: str) -> str:
    """A finding followed by what to check, when there is something to check."""
    return f"{sentence} {hint}" if hint else sentence


def _gap_sentence(item: str, m: Mapping[str, Any]) -> str:
    """A tracking source that went without data, or that recorded next to nothing."""
    label, hint = _source(item)
    recorded = m.get("rows_recorded")
    # Rows that hold no pose were recorded. Unless the source also sent nothing for as long as the limit, what
    # was missing is a pose, so nothing is said of data not sent or of a battery.
    if recorded is not None and m.get("longest_row_gap_s", 0.0) < m["limit_s"]:
        whole = _WHOLE_POSE.get(item, "a pose")
        if m["rows"] < 2:
            return f"The {label} held {whole} in {m['rows']:.0f} of {recorded:.0f} rows of the take."
        return f"The {label} went {m['longest_gap_s']:.1f} s without {whole} (limit {m['limit_s']:g} s)."
    if recorded is not None:
        found = f"The {label} sent no data for {m['longest_row_gap_s']:.1f} s (limit {m['limit_s']:g} s)."
        return _with_hint(found, hint)
    if m["rows"] < 2:
        rows = "1 row" if m["rows"] == 1 else "no row"
        return _with_hint(f"The {label} recorded {rows} in the whole take.", hint)
    found = f"The {label} sent no data for {m['longest_gap_s']:.1f} s (limit {m['limit_s']:g} s)."
    return _with_hint(found, hint)


def _duration_sentence(m: Mapping[str, Any]) -> str:
    """A take shorter or longer than the configured limits."""
    return f"The take lasted {m['duration_s']:.1f} s; the limits are {m['min_s']:g} s to {m['max_s']:g} s."


def _camera_rate_sentence(item: str, m: Mapping[str, Any]) -> str:
    """A camera below its minimum rate: the measured rate, the minimum and what it is a fraction of.

    Or, for a camera whose rate while it ran was not what failed (it ran for a part of the take, or too briefly
    for a rate): how many frames it recorded and how many a take of that length holds.
    """
    if "fps" in m and m["fps"] < m["minimum_fps"]:
        ratio = m["minimum_fps"] / m["expected_fps"]
        return (
            f"Camera {item} averaged {m['fps']:.1f} fps, below the minimum of {m['minimum_fps']:.1f} fps "
            f"({ratio:.2f} of {m['expected_fps']:g} fps). Check the camera's cable and the load on this PC, "
            "then record the take again."
        )
    frames = "1 frame" if m["frames"] == 1 else f"{m['frames']:.0f} frames"
    return (
        f"Camera {item} recorded {frames}; a take of {m['take_s']:.1f} s holds about {m['take_frames']:.0f}. "
        "Check the camera's cable and the load on this PC, then record the take again."
    )


def _freeze_sentence(item: str, m: Mapping[str, Any]) -> str:
    """A pose stream that stopped changing for longer than the limit."""
    label, hint = _stream(item)
    found = f"The {label} did not move for {m['longest_still_s']:.1f} s (limit {m['limit_s']:g} s)."
    return _with_hint(found, hint)


def _flat_sentence(item: str, m: Mapping[str, Any]) -> str:
    """A pose stream that barely moved: a warning, so it says nothing of what to check."""
    label, _hint = _stream(item)
    return f"The {label} barely moved for {m['longest_still_s']:.1f} s (limit {m['limit_s']:g} s)."


def _zero_sentence(item: str, m: Mapping[str, Any]) -> str:
    """Rows of a pose stream that hold a zeroed pose."""
    label, _hint = _stream(item)
    return f"The {label} has a zeroed pose in {m['zero_rows']:.0f} of {m['rows']:.0f} rows."


def _drops_sentence(item: str, m: Mapping[str, Any]) -> str:
    """Frames a camera dropped, at worst within one window and over the whole take."""
    return (
        f"Camera {item} dropped {m['window_max']:.0f} frames within {m['window_s']:g} s "
        f"({m['total']:.0f} in the whole take)."
    )


def _unmeasured_sentence(item: str, m: Mapping[str, Any]) -> str:
    """A camera whose frames span too little time for a rate: the rate rule said nothing about this take."""
    frames = "1 frame" if m["frames"] == 1 else f"{m['frames']:.0f} frames"
    return (
        f"Camera {item} recorded {frames} in {m['span_s']:.2f} s, too short to measure its rate "
        f"(that takes {m['needed_s']:.2f} s), so the camera rate rule did not judge this take."
    )


def _deviation_sentence(item: str, m: Mapping[str, Any]) -> str:
    """A camera whose average rate is far from the one declared for it, in either direction."""
    side = "below" if m["fps"] < m["expected_fps"] else "above"
    return (
        f"Camera {item} averaged {m['fps']:.1f} fps, {m['deviation_pct']:.0f}% {side} its declared "
        f"{m['expected_fps']:g} fps."
    )


def _resolution_sentence(item: str, m: Mapping[str, Any]) -> str:
    """A camera file encoded at another size than the one declared."""
    return (
        f"Camera {item} was encoded at {m['width']:.0f}x{m['height']:.0f}, not the declared "
        f"{m['expected_width']:.0f}x{m['expected_height']:.0f}."
    )


def _dead_sentence(item: str, _m: Mapping[str, Any]) -> str:
    """A pose stream that never changed over the whole take."""
    label, _hint = _stream(item)
    return f"The {label} did not change for the whole take."


#: The sentence for an integrity finding that has one of its own, by the finding as the check writes it.
_INTEGRITY_SENTENCES = {
    no_posed_row_issue(MANUS_GLOVE_SOURCE, MANUS_HAND_FIELDS): (
        "The take holds no moment with a pose for both hands. Check that both gloves are tracked and sending, "
        "then record the take again."
    ),
}

#: The sentence for a failed check, by the check's name. Each reads only the measurements its check stores. A
#: check without an entry is described by its own finding, which is written by the checker and holds no path.
_SENTENCES = {
    "camera_min_fps": _camera_rate_sentence,
    "sustained_freeze": _freeze_sentence,
    "tracking_gap": _gap_sentence,
    "tracking_gap_warning": _gap_sentence,
    "duration": lambda _item, m: _duration_sentence(m),
    "duration_warning": lambda _item, m: _duration_sentence(m),
    "flat_motion": _flat_sentence,
    "dead_stream": _dead_sentence,
    "zero_pose": _zero_sentence,
    "frame_drops": _drops_sentence,
    "camera_rate_measurable": _unmeasured_sentence,
    "camera_fps_deviation": _deviation_sentence,
    "resolution": _resolution_sentence,
}


def _finding(result: CheckResult) -> str:
    """One check's result as the operator reads it."""
    kind, _, item = result.name.partition(":")
    if result.outcome is Outcome.ERROR:
        # What the check raised can be anything, a path included, so only the check and its item are named.
        return f"The {kind} check could not run for {item}." if item else f"The {kind} check could not run."
    sentence = _SENTENCES.get(kind)
    if sentence is not None:
        try:
            return sentence(item, result.measurements)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            # A report stored by an earlier version may lack a measurement this wording reads.
            pass
    return "; ".join(result.issues) or f"The {kind} check failed."


def _reasons(
    integrity: QualityReport | None, capture: QualityReport | None, decision: QcDecision | None
) -> tuple[list[str], list[str]]:
    """Why a take ended as it did and what it was warned about, as (reasons, warnings).

    A failed integrity check is the whole reason: capture quality is not judged on data that failed it.
    """
    if integrity is not None and integrity.outcome is Outcome.FAILED:
        return [
            _INTEGRITY_SENTENCES.get(issue, f"The recorded data failed an integrity check: {issue}.")
            for issue in integrity.issues
        ], []
    decided = deciding_results(capture, decision) if decision is not None else ()
    return [_finding(result) for result in decided], [_finding(result) for result in advisory_results(capture)]


#: What a row of the pending list is, when it is not an ordinary interrupted take. Each is also the sentence for
#: the recorder's own note of that state.
_DISCARD_UNFINISHED = "A discard of this take was started and did not finish."
#: A take that was checked after the settings changed says which rules judged it: the later ones.
_JUDGED_LATER = (
    "The settings were changed after this take was recorded and before it was checked. It was checked by the "
    "later settings."
)
_RECOVER_BY_TODAYS = (
    "The settings were changed after this take was recorded. Recover checks it by the settings in force now and "
    "finishes it."
)
_REJECTED_DATA_KEPT = "This take failed its integrity check; its data was kept on disk."
_RECORD_MISPLACED = "This take's record was written for another session: its folder was copied or renamed by hand."

#: The sentence for each kind of recorder note, by how the note begins. The recorder writes its notes for the
#: log: several end in raw error text, which can name a directory, so only the kind is passed on.
#: A take whose checks failed in a way the recorder had no answer for. It is safe on disk and was not judged.
CHECKS_NOT_FINISHED = "The take's checks did not finish, so it was not judged. Recover runs them again."
CHECKS_GAVE_NO_VERDICT = (
    "The take's checks ended without an answer, so it was not judged. Its data is on disk as it was saved; see "
    "the backend log."
)
_NOTE_KINDS = (
    ("write failed", "Writing the take to disk failed; see the backend log."),
    ("count mismatch", "Not every accepted sample was written, so the take is incomplete."),
    ("quality check errored", "The integrity check could not read the take; see the backend log."),
    ("capture quality check errored", "A capture check could not run; recover the take to run the checks again."),
    ("the take was written and sealed", "The take was written but its record could not be saved."),
    (
        "discard refused: the take is already in its final place",
        "This take is already saved; only its last record is missing. Use Recover to finish it.",
    ),
    (
        "discard refused: the directory under the take's name",
        "The folder under this take's name is not the take's own, so nothing was removed. It has to be looked "
        "at by hand; see the backend log.",
    ),
    ("discard failed", "Discarding the take failed part-way; discard it again."),
    ("start failed", "The take failed to start; see the backend log."),
    ("its checks could not be finished", CHECKS_NOT_FINISHED),
    ("the take's checks ended without a verdict", CHECKS_GAVE_NO_VERDICT),
    ("interrupted while writing", "The recorder stopped while this take was being written."),
    ("recorded with a different configuration", "This take was recorded under different settings."),
    ("judged by later settings", _JUDGED_LATER),
    ("group totals were not refreshed", "The folder's totals were not refreshed; the next take recomputes them."),
    (
        "session beat stopped",
        "The recorder could not write to the recordings folder for a few seconds during this take. If another "
        "PC shares that folder, check there that the take was not treated as left behind.",
    ),
    ("a discard of this take was started", _DISCARD_UNFINISHED),
    ("rejected by the integrity check", _REJECTED_DATA_KEPT),
    ("written for another session", _RECORD_MISPLACED),
)
_STEP_FAILED = re.compile(r"^[a-z]+ step failed")
#: The one fact about the recordings disk an operator has to act on, by the word the recorder puts into a note
#: (``write failed [storage: full]: ...``) or derives from a failed command. The recorder decides the word from
#: the system's error number; nothing here reads the system's text.
STORAGE_SENTENCES = {
    "full": "The recordings disk is full. Free space, then record again.",
    "quota": "The disk quota for the recordings is used up. Free space or raise the quota, then record again.",
    "read-only": "The recordings folder is read-only. Make it writable, then record again.",
    "denied": "The backend may not write to the recordings folder. Fix its permissions, then record again.",
}
#: The recorder's mark, right after the note's own first words and before anything the system said.
_STORAGE_MARK = re.compile(r"^[a-z ]+ \[storage: (?P<problem>[a-z-]+)\]")
_CAPTURE_LOST = "capture lost: "
_UNKNOWN_NOTE = "The recorder reported a problem; see the backend log."
#: What the recorder appends to a note when the encoders of a take that was to be kept did not confirm that they
#: finished its video. It is a problem of its own, so it gets a sentence of its own after the one for the note
#: it was appended to. The take is not saved; a discard of it stops the encoders and removes it.
_ENCODER_NOT_RELEASED = ("; encoder release unconfirmed", "; encoder release failed")
_VIDEO_UNFINISHED = (
    "A video encoder did not confirm that it finished this take's video, so the take was not saved. Discard the "
    "take; that also stops the encoder."
)
#: The recorder's own note, whole or appended to another, when a take's data was being removed and an encoder
#: was still running after it was asked to stop, terminated and killed. Nothing this backend can do ends that.
_ENCODER_STILL_RUNNING = ENCODER_STILL_RUNNING
_ENCODER_RUNNING = (
    "A video encoder of this take was still running when the take was stopped. Discard the take again; if that "
    "fails, restart the backend."
)
#: The two sentences about an encoder: each is about what this backend holds now, not about the take's history.
_ENCODER_SENTENCES = (_VIDEO_UNFINISHED, _ENCODER_RUNNING)
#: What can be done with a take whose video encoder outlived a kill. The recorder tries again at every discard,
#: and a process that was slow to die is gone by then; only when it is not does the backend have to be restarted.
NEEDS_RESTART = (
    "A video encoder of this take was still running after it was killed, so the take was kept. Discard tries "
    "again to stop it and removes the take. If that fails, restart the backend; the take is then listed among "
    "the takes waiting for a decision, where it can be discarded."
)
#: What a discard is answered with when it is the first to find the encoder outliving its kill: the take's row
#: says the same, and another Discard may well end it, so nothing here says yet that only a restart is left.
STILL_RUNNING_AFTER_KILL = _ENCODER_RUNNING
#: What a discard of such a take is answered with when the encoder outlived the kill once more.
STILL_RUNNING_AFTER_RETRY = (
    "The take's video encoder is still running after it was killed again, so the take was kept. Restart the "
    "backend; the take is then listed among the takes waiting for a decision, where it can be discarded."
)
#: Why Recover is refused for such a take.
NOT_RECOVERABLE_ENCODER_RUNNING = (
    "This take cannot be recovered: a video encoder of it was still running when it was stopped. Discard it; if "
    "that fails, restart the backend."
)
#: What can be done with a take whose encoder did not confirm that it finished, whatever phase its record is in.
_DISCARD_STOPS_ENCODER = (
    "A video encoder of this take did not confirm that it stopped, so the take cannot be finished. Discard "
    "removes the take and stops the encoder."
)


def _encoder_unconfirmed(note: str) -> bool:
    """Whether a recorder note says that an encoder did not confirm it finished a take that was to be kept."""
    return note.startswith("encoder release") or any(marker in note for marker in _ENCODER_NOT_RELEASED)


def needs_restart(pending: PendingEpisode) -> bool:
    """Whether a pending take is one whose encoder outlived a kill when the take was last stopped.

    A discard stops a take's encoders by force. This is the take for which that failed, so its data was kept.
    It says what was found then, not what is so now: another discard tries again, and a restart of this
    backend is needed only when that fails too. Read from why the take is pending now, not from the notes
    kept in its record: those outlive the restart, the encoder does not.
    """
    return any(_ENCODER_STILL_RUNNING in note for note in pending.issues)


def encoder_held(pending: PendingEpisode) -> bool:
    """Whether this backend still holds a video encoder of a pending take.

    Either its release was not confirmed when the take was to be kept, which a discard of the take ends, or it
    outlived a kill (:func:`needs_restart`). While one is held the take is not recoverable and its session
    cannot be closed, so no new batch can be started. Read from why the take is pending now, like
    :func:`needs_restart`.
    """
    return needs_restart(pending) or any(_encoder_unconfirmed(note) for note in pending.issues)


def _capture_stopped(note: str) -> str:
    """The sentence for a take interrupted because the recording pipeline failed or a capture source stopped.

    The reason is passed on only when it is one of the readiness sentences this backend writes. Any other text
    after "capture lost" came from CaptureServer or a device, so it stays in the log.
    """
    _before, lost, detail = note.partition(_CAPTURE_LOST)
    if not lost:
        return "The recording pipeline failed while the take was recording; see the backend log."
    reason = readiness_sentence(detail)
    if reason is None:
        return "A capture source stopped while the take was recording."
    return f"A capture source stopped while the take was recording: {reason}."


def _public_sentences(note: str) -> list[str]:
    """The sentences for one recorder note; the note's own text is never returned."""
    encoder = (
        [_ENCODER_RUNNING]
        if _ENCODER_STILL_RUNNING in note
        else [_VIDEO_UNFINISHED]
        if _encoder_unconfirmed(note)
        else []
    )
    # What the note says about the disk is said after the sentence for the note's kind.
    marked = _STORAGE_MARK.match(note)
    storage = STORAGE_SENTENCES.get(marked.group("problem")) if marked else None
    more = [*([storage] if storage else []), *encoder]
    if note.startswith("recording pipeline failed"):
        return [_capture_stopped(note), *more]
    if note.startswith(("encoder release", _ENCODER_STILL_RUNNING)):
        return encoder
    if _STEP_FAILED.match(note):
        return ["Finishing the take failed part-way; see the backend log.", *more]
    for beginning, sentence in _NOTE_KINDS:
        if note.startswith(beginning):
            return [sentence, *more]
    return [_UNKNOWN_NOTE, *more]


def _encoder_gone(notes: list[str]) -> list[str]:
    """The sentences of a take's notes without the ones about an encoder that did not stop.

    For a take that holds no encoder now: one that was resolved, or one read back after a restart. The take's
    record keeps the note, the encoder went with the discard or with the backend that held it, and the
    sentence's advice would be read as advice for now.
    """
    return [note for note in notes if note not in _ENCODER_SENTENCES]


def public_notes(notes: Iterable[str]) -> list[str]:
    """The recorder's notes on a take as fixed sentences, in order and without repeats."""
    return list(dict.fromkeys(sentence for note in notes for sentence in _public_sentences(note)))


def _outcome(disposition: str, decision: str | None, media_removed: bool) -> str:
    """The outcome word for a resolved or interrupted take."""
    if disposition == Disposition.KEPT.value:
        return FLAGGED if decision == QcDecision.FLAGGED_BAD.value else KEPT
    if disposition == Disposition.REJECTED.value:
        return REJECTED if media_removed else REJECTED_DATA_KEPT
    return {
        Disposition.QUARANTINED.value: QUARANTINED,
        Disposition.DISCARDED.value: DISCARDED,
        Disposition.RECOVERY_REQUIRED.value: INTERRUPTED,
        Disposition.CHECKING.value: CHECKING,
    }[disposition]


def _location(result: EpisodeResult) -> str | None:
    """Where a take's data is, relative to the recording output; None once it is gone.

    Read off the tail of the service's path, so no directory above the recording output is ever sent: a
    quarantined take and a routed one sit three levels below it, a take in its session two.
    """
    if result.quarantine_path is not None:
        return "/".join(result.quarantine_path.parts[-3:])
    if result.final_path is not None:
        return "/".join(result.final_path.parts[-3 if result.output_index is not None else -2 :])
    if result.pending_path is not None:
        return "/".join(result.pending_path.parts[-2:])
    return None


def describe_result(result: EpisodeResult) -> dict[str, Any]:
    """The wire form of one take's result: its outcome, why, what it was warned about and where its data is."""
    decision = result.qc_decision
    media_removed = result.disposition is Disposition.DISCARDED or (
        result.disposition is Disposition.REJECTED and decision is QcDecision.REJECTED_CAMERA
    )
    reasons, warnings = _reasons(result.quality, result.capture_quality, decision)
    notes = public_notes(result.issues)
    if result.disposition is not Disposition.RECOVERY_REQUIRED:
        notes = _encoder_gone(notes)
    if result.disposition is Disposition.RECOVERY_REQUIRED:
        # An interrupted take was not decided by the checks: the recorder's note is the reason.
        reasons, warnings = notes or [_UNKNOWN_NOTE], []
    if result.issues:
        _logger.info("take %s: recorder notes: %s", result.episode_id, "; ".join(result.issues))
    return {
        "episode_id": result.episode_id,
        "disposition": result.disposition.value,
        "outcome": _outcome(result.disposition.value, decision.value if decision else None, media_removed),
        "qc_decision": decision.value if decision is not None else None,
        "reasons": reasons,
        "warnings": warnings,
        "media_removed": media_removed,
        "location": _location(result),
        "issues": notes,
        "duration_ms": int(result.duration_seconds * 1000),
    }


def describe_manifest(manifest: EpisodeManifest) -> dict[str, Any]:
    """The same wording for a take read back from its manifest, for the day's summary.

    Returns the fields of a take's record that the page words: its reasons, its warnings, the recorder's notes
    and whether its media was removed. A take that is still pending has no decision yet; its notes say why it
    waits.
    """
    integrity = report_from_dict(manifest.quality) if manifest.quality else None
    capture = report_from_dict(manifest.capture_quality) if manifest.capture_quality else None
    decision = QcDecision(manifest.qc_decision) if manifest.qc_decision else None
    reasons, warnings = _reasons(integrity, capture, decision)
    notes = public_notes(manifest.issues)
    if manifest.storage_phase in UNRESOLVED_PHASES:
        reasons = notes or reasons
    else:
        notes = _encoder_gone(notes)
    # A rejected take's data is gone when the camera check removed it, or once a discard of it was asked for.
    removed = manifest.storage_phase == "DISCARDED" or (
        manifest.storage_phase == "REJECTED"
        and (manifest.finalization == FINALIZATION_REMOVE or manifest.discard_requested)
    )
    return {"reasons": reasons, "warnings": warnings, "issues": notes, "media_removed": removed}


#: What Recover does to a checked take, by the intent recorded with its checks.
_ON_RECOVER = {
    FINALIZATION_KEEP: "Recover finishes saving this take.",
    FINALIZATION_QUARANTINE: "Recover finishes setting this take aside in quarantine.",
    FINALIZATION_REMOVE: "The camera check rejected this take. Recover finishes removing its media.",
    FINALIZATION_RETAIN: "The integrity check failed. Recover closes this take and leaves its data on disk.",
}


#: What a take needs when it is complete and only the station's setup stands between it and being finished. It
#: never says to discard: the take passed its recording, and under the setup it was recorded with it can be saved.
NEEDS_SAME_SETUP = (
    "This take can be finished once the station is set up as when it was recorded: the same cameras and settings."
)
#: While no camera has been accepted there is nothing to compare the take's setup with, so nothing is said about
#: whether it can be finished.
SETUP_NOT_KNOWN_YET = "Whether this take can be finished is known once the cameras are connected."
#: What can be done with the three kinds of row that are not an ordinary interrupted take.
_NOTHING_FOR_MISPLACED = (
    "Nothing is done with this take from this page. On the recordings disk, delete its folder if it is a copy, "
    "or give the folder back the name {written_for} if it was renamed."
)
_DISCARD_ONLY_REJECTED = "This take failed its integrity check and cannot be recovered. Discard removes its data."
_DISCARD_AGAIN = "A discard of this take was started, so its data may be incomplete. Discard it again to finish."


def _waits_for_setup(pending: PendingEpisode) -> bool:
    """Whether a pending take is complete and held back only by the comparison of settings."""
    waiting = pending.storage_phase in ("SEALED", "CHECKED") and not pending.recoverable
    return waiting and not pending.discard_requested and not pending.misplaced


def _recover_note(pending: PendingEpisode, cameras_known: bool) -> str:
    """What Recover does to a pending take, or why it is not offered."""
    if needs_restart(pending):
        return NEEDS_RESTART
    if encoder_held(pending):
        return _DISCARD_STOPS_ENCODER
    if pending.misplaced:
        # The session the record names is the name a renamed folder had, and what a copy is a copy of.
        return _NOTHING_FOR_MISPLACED.format(written_for=pending.written_for or "it had before")
    if pending.discard_requested:
        return _DISCARD_AGAIN
    if pending.storage_phase == "REJECTED":
        return _DISCARD_ONLY_REJECTED
    if pending.storage_phase == "WRITING":
        return "This take was cut off while it was being written, so it is incomplete. It can only be discarded."
    if not pending.recoverable:
        return NEEDS_SAME_SETUP if cameras_known else SETUP_NOT_KNOWN_YET
    if pending.storage_phase == "SEALED":
        return (
            _RECOVER_BY_TODAYS
            if pending.settings_changed
            else "Recover runs the checks on this take and finishes it."
        )
    return _ON_RECOVER.get(pending.finalization, "Recover finishes this take.")


def describe_pending(pending: PendingEpisode, *, current: bool, cameras_known: bool = True) -> dict[str, Any]:
    """The wire form of one take that waits for the operator: what it is, why it waits and what can be done.

    ``current`` marks the take of the session open for recording, which blocks Record until it is resolved.
    ``cameras_known`` is False while no camera has been accepted: a complete take's settings cannot be compared
    with anything then, so ``recoverable_known`` is false and its ``recoverable`` is not a finding: the page
    says nothing either way. ``recoverable`` itself stays a boolean, so a page that does not know the new field
    still reads the row. ``discardable`` is false only for a record nothing may act on. ``needs_restart`` is
    true for a take whose video encoder outlived a kill at its last discard: Discard is still offered, since
    the recorder tries again, and its sentences say that the backend has to be restarted if that fails.
    ``blocks_new_batch`` is true while this backend holds an encoder of the take at all: its session cannot be
    closed until the take is discarded or the backend restarted.
    """
    held, restart = encoder_held(pending), needs_restart(pending)
    notes = public_notes([*pending.recorded_issues, *pending.issues])
    if not held:
        notes = _encoder_gone(notes)
    unknown = _waits_for_setup(pending) and not cameras_known
    # What the row is outranks what the recorder noted while the take was recorded.
    if restart:
        reason = _ENCODER_RUNNING
    elif pending.misplaced:
        reason = _RECORD_MISPLACED
    elif pending.discard_requested:
        reason = _DISCARD_UNFINISHED
    elif pending.storage_phase == "REJECTED":
        reason = _REJECTED_DATA_KEPT
    else:
        # One sentence fits here. When the recorder said what the disk refused, that is the one: it is the only
        # note the operator can act on.
        about_the_disk = next((note for note in notes if note in STORAGE_SENTENCES.values()), None)
        reason = about_the_disk or (notes[0] if notes else "The take was interrupted before it was finished.")
    return {
        "episode_id": pending.episode_id,
        "session_id": pending.session_id,
        "index": pending.episode_index,
        "phase": pending.storage_phase,
        # A take whose encoder is in doubt is never finished from the page, whatever its record says.
        "recoverable": pending.recoverable and not held,
        "recoverable_known": not unknown,
        "discardable": not pending.misplaced,
        "needs_restart": restart,
        "blocks_new_batch": held,
        "current": current,
        "reason": reason,
        "recover_note": _recover_note(pending, cameras_known),
        "task": pending.task,
        "operator": pending.operator,
        "duration_ms": int(pending.duration_seconds * 1000),
    }
