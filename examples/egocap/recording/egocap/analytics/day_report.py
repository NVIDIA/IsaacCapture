# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""One day's takes, read from the recording service's own episode manifests.

Each session directory under the recording output keeps a manifest per take, whatever became of it, so a take
that was rejected, discarded or interrupted is counted here with its actual outcome rather than vanishing from
the day. A take belongs to the day it was recorded on, which is not always the day its session was opened.

Read-only: nothing here writes to a session.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

from egocap.analytics.count_daily_trajectories import _read_session_station_name, _read_zarr_json
from egocap.recording.capture_qc import QcDecision, deciding_results
from egocap.recording.dataset_check import report_from_dict
from egocap.recording.episode_layout import (
    FINALIZATION_QUARANTINE,
    MANIFEST_DIR,
    MISPLACED_RECORD,
    NOT_A_RECORD,
    RECORD_UNREADABLE,
    EpisodeManifest,
    ManifestError,
    final_dir,
    manifest_path,
    quarantine_destination,
    quarantine_group,
    read_identity,
    read_manifest,
    scan_manifests,
)
from egocap.studio.session_studio import session_studio

#: What became of a take, in the order the page lists them. ``recording`` is the take being written right now.
#: A flagged take and a quarantined one were both marked bad by the capture checks; the first stayed with its
#: session, the second was set apart, and each is counted on its own.
KEPT, FLAGGED, QUARANTINED, REJECTED, DISCARDED, PENDING, RECORDING = (
    "kept",
    "flagged",
    "quarantined",
    "rejected",
    "discarded",
    "pending",
    "recording",
)
DISPOSITIONS = (KEPT, FLAGGED, QUARANTINED, REJECTED, DISCARDED, PENDING, RECORDING)

#: Extra fields for a take's record, computed from its manifest: how an application words why the take ended as
#: it did. What it returns replaces the record's own fields of the same name.
Describe = Callable[[EpisodeManifest], Mapping[str, Any]]

_SESSION_STARTED = re.compile(r"^session_(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})_")
#: A take's id as its episode directory states it: the session's own name, then the episode's.
_EPISODE_ID = re.compile(r"^([^/\\]+)/episode_(\d+)$")


def episode_disposition(manifest: EpisodeManifest, active_episode_id: str | None = None) -> str:
    """What became of one take, from its manifest alone.

    A finalized take is kept, or flagged when capture quality marked its data bad; a quarantined one was marked
    bad and set apart. A take still in an earlier storage phase is the one being recorded when its id is
    ``active_episode_id``, and otherwise an interrupted take waiting to be recovered or discarded.
    """
    if manifest.storage_phase == "FINALIZED":
        return FLAGGED if manifest.qc_decision == QcDecision.FLAGGED_BAD.value else KEPT
    if manifest.storage_phase in ("QUARANTINED", "REJECTED", "DISCARDED"):
        return manifest.storage_phase.lower()
    return RECORDING if manifest.episode_id == active_episode_id else PENDING


def take_disposition(output_root: Path, episode_dir: Path) -> str | None:
    """What became of the take whose data lies at ``episode_dir``, by the record of the session that recorded
    it: one of :data:`DISPOSITIONS`. None when no session under ``output_root`` has a record that owns the
    directory: a take recorded without such records, or a copy of one put somewhere else.

    For a program that is handed an episode directory and must not take a take that waits, or one the
    recorder set apart, for a kept one. The directory names its take in its own metadata; the record is read
    in that take's session and must lead back to this very directory, as the take being written or as the
    finished one. ``ManifestError``, in words fit to show, when a record stands there and cannot be used: what
    became of the take is then not known.
    """
    # Damaged metadata, or metadata that is no object, names no take: the reader answers None for both.
    identity = read_identity(Path(episode_dir))
    named = _EPISODE_ID.match(identity) if isinstance(identity, str) else None
    # A directory that names no take, or a session by a name that is no folder's, is nobody's.
    if named is None or named.group(1) in (".", ".."):
        return None
    session = Path(output_root) / named.group(1)
    try:
        manifest = read_manifest(manifest_path(session, int(named.group(2))))
    except (FileNotFoundError, NotADirectoryError):
        return None
    except ManifestError:
        raise
    except OSError:
        raise ManifestError(RECORD_UNREADABLE) from None
    except Exception:  # noqa: BLE001 - damaged JSON, a list for an object, a field nobody declared
        raise ManifestError(NOT_A_RECORD) from None
    # A record written for another session vouches for no data here, as in a session's own scan.
    if manifest.session_id != session.name:
        raise ManifestError(MISPLACED_RECORD)
    here = Path(episode_dir).resolve()
    if here == (session / manifest.pending_path).resolve():
        return episode_disposition(manifest)
    try:
        finished = final_dir(session, manifest).resolve()
    except (OSError, ValueError):
        # The record leads nowhere it may: whatever this directory is, it is not that record's take.
        return None
    return episode_disposition(manifest) if finished == here else None


def _final_attributes(session_path: Path, manifest: EpisodeManifest) -> dict[str, Any]:
    """The attributes of a take's finalized episode; empty when it has none or its location cannot be trusted."""
    try:
        return _read_zarr_json(final_dir(session_path, manifest) / "zarr.json")
    except (ValueError, OSError):
        return {}


def _recorded_date(attributes: dict[str, Any], session_path: Path, manifest: EpisodeManifest) -> str:
    """The day a take was recorded: its finalized episode's own ``recorded_at``, else when its manifest was
    last checkpointed, which for a take that never finalized is when it stopped."""
    recorded_at = attributes.get("recorded_at")
    if isinstance(recorded_at, str) and len(recorded_at) >= 10:
        return recorded_at[:10]
    checkpointed = manifest_path(session_path, manifest.episode_index).stat().st_mtime
    return datetime.date.fromtimestamp(checkpointed).isoformat()


def _location(manifest: EpisodeManifest) -> str:
    """Where a take's data is, relative to the recording output: the quarantine folder, its routed slot, or
    inside its session."""
    if manifest.finalization == FINALIZATION_QUARANTINE:
        return quarantine_destination(manifest)
    if manifest.assignment is not None:
        return f"{manifest.assignment.get('group')}/episode_{manifest.assignment.get('slot')}"
    return f"{manifest.session_id}/{manifest.final_path}"


def _session_started(session_id: str) -> str | None:
    """When a session was opened, from its directory name; None for a name of another shape."""
    match = _SESSION_STARTED.match(session_id)
    if match is None:
        return None
    year, month, day, hour, minute, second = match.groups()
    return f"{year}-{month}-{day}T{hour}:{minute}:{second}"


def is_practice(manifest: EpisodeManifest) -> bool:
    """Whether a take was recorded in a practice batch, by its own record. Only a record that says no is a
    real take: any other word there is not taken for "real", so such a take is never counted as delivered."""
    return manifest.practice is not False


def _no_practice() -> dict[str, float]:
    """The practice takes of a day or a session before any is counted: how many, and their recorded time."""
    return {"count": 0, "seconds": 0.0}


def _empty_tally() -> dict[str, dict[str, float]]:
    """A count and a duration for every disposition, so the page never has to guess a missing key."""
    return {name: {"count": 0, "seconds": 0.0} for name in DISPOSITIONS}


def _add(tally: dict[str, dict[str, float]], disposition: str, seconds: float) -> None:
    """Count one take under its disposition."""
    tally[disposition]["count"] += 1
    tally[disposition]["seconds"] += seconds


def take_reasons(manifest: EpisodeManifest) -> tuple[list[str], list[str]]:
    """Why a take ended as it did, and what it was warned about, as (reasons, warnings) from its stored reports.

    The reasons are the findings that decided: the integrity check's when it failed, else those of the capture
    checks behind the decision. A take that was not judged, or that passed, has none.
    """
    quality, capture = manifest.quality, manifest.capture_quality
    if quality and quality.get("outcome") != "PASSED":
        return list(quality.get("issues", [])), []
    if not capture or not manifest.qc_decision:
        return [], []
    report = report_from_dict(capture)
    decided = deciding_results(report, QcDecision(manifest.qc_decision))
    return [issue for result in decided for issue in result.issues], list(report.warnings)


def _studio(session_path: Path, manifest: EpisodeManifest, attributes: dict[str, Any]) -> str | None:
    """The studio a take is labelled with: its finalized episode's own label, else the label of the session,
    routed group or quarantine folder that holds it, else the studio it was recorded under. None for a take
    with none of these, which is every take of a recording that was never given a studio."""
    own = attributes.get("studio")
    if isinstance(own, str) and own.strip():
        return own
    if manifest.storage_phase == "QUARANTINED":
        # Set apart, it lies in its session's quarantine folder, which a correction of the session leaves alone.
        group = quarantine_group(manifest.session_id)
    else:
        group = manifest.assignment.get("group") if manifest.assignment is not None else None
    # A group's name comes from the manifest; one of another shape names no directory to read a label from.
    holder = session_path.parent / group if isinstance(group, str) and group else session_path
    return session_studio(holder, fallback=manifest.studio)


def episode_task(manifest: EpisodeManifest, attributes: dict[str, Any]) -> str:
    """A take's task, given its finalized episode's ``attributes``: the episode's own when it has one, since a
    task corrected after recording is written there, else what the manifest froze when the take started."""
    corrected = attributes.get("task_description")
    return corrected if isinstance(corrected, str) and corrected else manifest.task


def take_task(session_path: Path, manifest: EpisodeManifest) -> str:
    """A take's task as the report shows it, read from the disk: the one reading for whatever files a take by
    its task (see :func:`episode_task`)."""
    return episode_task(manifest, _final_attributes(session_path, manifest))


def _episode_record(
    session_path: Path,
    manifest: EpisodeManifest,
    disposition: str,
    attributes: dict[str, Any],
    describe: Describe | None,
) -> dict[str, Any]:
    """One take as the report lists it. The task and the studio are the finalized episode's own when it has
    them: a label corrected after recording is written there, while the manifest keeps what the take was
    started with."""
    reasons, warnings = take_reasons(manifest)
    return {
        "index": manifest.episode_index,
        "episode_id": manifest.episode_id,
        "disposition": disposition,
        "duration_seconds": float(manifest.duration_seconds),
        "task": episode_task(manifest, attributes),
        "studio": _studio(session_path, manifest, attributes),
        "task_details": manifest.task_details,
        "operator": manifest.operator,
        "issues": list(manifest.issues),
        # A practice take keeps its outcome, and is counted apart from the takes that are delivered.
        "practice": is_practice(manifest),
        "qc_decision": manifest.qc_decision,
        "reasons": reasons,
        "warnings": warnings,
        "location": _location(manifest),
        **(describe(manifest) if describe is not None else {}),
    }


def _studio_notes(episodes: list[dict[str, Any]]) -> list[str]:
    """A sentence for each folder whose takes carry more than one studio label.

    A studio correction relabels a folder's takes one after another, so one stopped part-way (the process
    killed) leaves two labels in one folder with nothing else to show for it. Takes in different folders (a
    routed group, the quarantine folder) may differ by design and are not compared.
    """
    labels: dict[str, set[str]] = {}
    for episode in episodes:
        if episode["studio"] is not None:
            labels.setdefault(episode["location"].rpartition("/")[0], set()).add(episode["studio"])
    return [
        f"The takes in {folder} carry more than one studio ({', '.join(sorted(found))}). If a studio correction "
        "was interrupted, correct the studio again."
        for folder, found in sorted(labels.items())
        if len(found) > 1
    ]


def _session_record(
    session_path: Path, date: str, active_episode_id: str | None, describe: Describe | None
) -> tuple[dict[str, Any], dict[str, dict[str, float]]] | None:
    """One session's takes of ``date`` and their tally, or None when it has none and nothing unreadable.

    The tally counts the takes that are data: a practice take is listed with the others and counted under
    ``practice`` alone, whatever became of it.
    """
    manifests, problems = scan_manifests(session_path)
    tally = _empty_tally()
    practice = _no_practice()
    episodes = []
    for manifest in sorted(manifests, key=lambda m: m.episode_index):
        try:
            attributes = _final_attributes(session_path, manifest)
            recorded = _recorded_date(attributes, session_path, manifest)
            disposition = episode_disposition(manifest, active_episode_id)
            record = _episode_record(session_path, manifest, disposition, attributes, describe)
        except OSError:
            # The manifest vanished between the scan and here (a discard finishing); the next read is correct.
            continue
        except (KeyError, TypeError, ValueError, AttributeError):
            # A manifest that parses but holds values of the wrong shape is one unaccounted take, not a reason
            # to lose the whole day's report.
            problems.append(f"episode_{manifest.episode_index}.json: malformed take record")
            continue
        if recorded != date:
            continue
        if record["practice"]:
            practice["count"] += 1
            practice["seconds"] += record["duration_seconds"]
        else:
            _add(tally, disposition, record["duration_seconds"])
        episodes.append(record)
    # An unreadable manifest is a take the day cannot account for; it is reported, never dropped.
    started = _session_started(session_path.name)
    unreadable_today = bool(problems) and (started is None or started[:10] == date)
    if not episodes and not unreadable_today:
        return None
    record = {
        "session_id": session_path.name,
        "station": _read_session_station_name(session_path),
        "started_at": started,
        "by_disposition": tally,
        "practice": practice,
        "episodes": episodes,
        "problems": problems if unreadable_today else [],
        "notes": _studio_notes(episodes),
    }
    return record, tally


def _is_session(entry: Path) -> bool:
    """Whether an entry of the recording output is a recording-service session.

    An entry this user may not look into (a file system's own folder, another account's) is not one: it must
    not cost the day its report.
    """
    try:
        return not entry.name.startswith(".") and (entry / MANIFEST_DIR).is_dir()
    except OSError:
        return False


def _session_dirs(root: Path) -> list[Path]:
    """Every recording-service session directly under the recording output, oldest name first."""
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    return [entry for entry in entries if _is_session(entry)]


def _cannot_hold(session_path: Path, date: str) -> bool:
    """Whether a session can be passed over for ``date`` without reading it, judged from its name alone.

    Only a session whose name says it was opened on a later day: no take recorded on ``date`` can be in it.
    A session opened on ``date`` or earlier is always read, since it may have been recorded into across
    midnight or reopened on a later day, and one whose name carries no date is always read too.
    """
    started = _session_started(session_path.name)
    return started is not None and started[:10] > date


def build_day_report(
    root: Path,
    date: str,
    *,
    stations: Collection[str] | None = None,
    active_episode_id: str | None = None,
    describe: Describe | None = None,
) -> dict[str, Any]:
    """Every take recorded on ``date`` (``YYYY-MM-DD``), by session, with totals per disposition.

    The totals count the takes that are data. Takes recorded in a practice batch are listed in their session
    with ``practice`` true and counted under ``practice`` alone, in the session and in the totals: they are
    in no disposition's count and in none of the recorded time.

    ``stations`` limits the report to sessions recorded under one of those station names (a station renamed
    during the day has more than one); None reports every station. ``active_episode_id`` names the take being
    recorded now, if any, so it is not mistaken for an interrupted one. ``describe`` adds an application's own
    fields to each take's record (see :data:`Describe`).
    """
    totals = _empty_tally()
    practice = _no_practice()
    sessions = []
    for session_path in _session_dirs(root):
        # Before its station name is read: that already opens the session's files.
        if _cannot_hold(session_path, date):
            continue
        try:
            if stations is not None and _read_session_station_name(session_path) not in stations:
                continue
            found = _session_record(session_path, date, active_episode_id, describe)
        except OSError:
            # A session whose files cannot be read is passed over, like an entry that is not a session at all.
            continue
        if found is None:
            continue
        record, tally = found
        sessions.append(record)
        practice["count"] += record["practice"]["count"]
        practice["seconds"] += record["practice"]["seconds"]
        for name in DISPOSITIONS:
            totals[name]["count"] += tally[name]["count"]
            totals[name]["seconds"] += tally[name]["seconds"]
    return {
        "date": date,
        "stations": sorted(stations) if stations is not None else None,
        "totals": {
            "episodes": int(sum(entry["count"] for entry in totals.values())),
            "seconds": sum(entry["seconds"] for entry in totals.values()),
            "by_disposition": totals,
            "practice": practice,
        },
        "sessions": sessions,
    }


def recorded_seconds(report: dict[str, Any]) -> tuple[float, float]:
    """A report's recorded time as (everything recorded, kept and unflagged), for the daily activity log.
    Practice takes are in neither: the log's hours are hours of data."""
    return float(report["totals"]["seconds"]), float(report["totals"]["by_disposition"][KEPT]["seconds"])
