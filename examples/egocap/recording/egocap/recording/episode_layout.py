# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Session directory layout, durable manifests and retry-safe episode finalization.

A session directory holds ``episode_<N>.pending`` while an episode is being written and, without routing,
``episode_<N>`` once finalized; with routing a finalized episode lives at ``<Studio>/<timestamp>/episode_<k>``
under the output root instead. A take the capture checks marked bad, on a station that quarantines, is finalized
at ``_quarantine/<session>/episode_<N>`` under the output root: the session itself never moves, only where that
one take is published. The ``.recording/`` sidecar directory holds one ``episode_<N>.json`` manifest per
episode (and, with routing, ``routes.json``). The manifest lives outside the episode so it
stays reachable across the pending-to-final rename; it records what is needed to resume
or safely discard an interrupted episode after a crash.

Every manifest checkpoint is: write a uniquely named temporary file in the sidecar
directory, flush, ``fsync`` the file, atomically replace the manifest, ``fsync`` the
directory. A leftover temporary file is not a committed checkpoint.
"""

from __future__ import annotations

import errno
import fcntl
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
import zarr

from egocap.studio.studio_path_names import sanitize_studio_dir_name

from .constants import PENDING_SUFFIX

logger = logging.getLogger("isaaccapture.egocap.episode_layout")

MANIFEST_DIR = ".recording"
MANIFEST_SCHEMA_VERSION = 7
#: Older records are decoded onto the current fields when read and rewritten at the current version only when
#: next saved; nothing is migrated at startup.
READABLE_SCHEMA_VERSIONS = (1, 2, 3, 4, 5, 6, 7)
#: The first version whose records say whether the take is a practice take. An earlier record has no such word
#: and is not one; a record from this version on that lacks the word is not a usable record.
_PRACTICE_SINCE = 7
_EPISODE_NAME = re.compile(r"^episode_(\d+)(\.pending)?$")

#: What finalization does with a checked take, recorded durably so recovery never re-derives it from policy:
#: KEEP publishes its output, QUARANTINE publishes it in the quarantine folder instead (kept, but marked bad),
#: REMOVE deletes this take's own data (a resolved rejection), RETAIN leaves its data in place for explicit
#: resolution.
FINALIZATION_KEEP = "KEEP"
FINALIZATION_QUARANTINE = "QUARANTINE"
FINALIZATION_REMOVE = "REMOVE"
FINALIZATION_RETAIN = "RETAIN"

#: Storage phases a manifest can record. An episode passes WRITING, SEALED and CHECKED and ends in one of the rest.
PHASES = ("WRITING", "SEALED", "CHECKED", "FINALIZED", "QUARANTINED", "REJECTED", "DISCARDED")

#: The folder under the output root that holds quarantined takes, one folder per session. No studio folder can
#: take this name: a studio name loses its leading underscores when it is made into a directory name.
QUARANTINE_DIR = "_quarantine"


@dataclass
class EpisodeManifest:
    """Recovery metadata for one episode; see the service design for field contracts."""

    session_id: str
    episode_id: str
    episode_index: int
    config_digest: str
    task: str
    operator: str
    sources: list[dict[str, Any]]
    pending_path: str
    final_path: str
    storage_phase: str = "WRITING"
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    quality: dict[str, Any] | None = None
    capture_quality: dict[str, Any] | None = None  # capture-QC report: durable before cleanup/publication
    qc_decision: str | None = None  # a QcDecision value once the checks ran; None on version-1 manifests
    capture_policy: dict[str, Any] | None = None  # the exact policy and algorithm version that made the decision
    finalization: str | None = None  # FINALIZATION_*, recorded with the checked reports
    # Local routing (None when the service is not routed): the studio is frozen when the take starts, and the
    # assignment {"group": "<Studio>/<timestamp>", "slot": k} is made once, durably, just before publication.
    studio: str | None = None
    assignment: dict[str, Any] | None = None
    # Digest of the configuration without the capture-QC policy: what a CHECKED take (its decision is already
    # stored with its own policy) must still match to be finished. None on manifests written before it existed.
    layout_digest: str | None = None
    # Per source, whether its samples were one unbroken stretch: {"scope", "identity", "breaks", "known"} (see
    # recording_service.models.NumericSample.continuity). None on manifests written before it existed, which says
    # nothing about continuity; it never means "no breaks".
    continuity: dict[str, dict[str, Any]] | None = None
    issues: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    # Optional free-text context the operator attached to the task; "" on manifests written before it existed.
    task_details: str = ""
    # True for a take started as exempt from the capture checks (a calibration recording): it is finalized
    # unjudged. Frozen at the start, so a recovery after a restart treats the take the same way.
    capture_checks_exempt: bool = False
    # Whether any accepted sample came from a source its producer marked as generated (mock or replayed): set when
    # the take is sealed. None on a take not yet sealed and on manifests written before it existed.
    synthetic_capture: bool | None = None
    # The generated sources that wrote a row, sorted: what ``synthetic_capture`` summarizes. None when that is,
    # and on manifests written before it existed.
    synthetic_sources: list[str] | None = None
    # True for a take recorded in a batch its operator started as practice (learning, a rehearsal): recorded and
    # checked like any other, and never delivered. Frozen at the start, like the two marks above; False on
    # manifests written before it existed. Nothing turns a practice take into a real one afterwards.
    practice: bool = False
    # True once a discard of this take was asked for, recorded before anything is deleted. Its data may be partly
    # or wholly gone from then on, so the take is never finished as kept, and its emptied directory is still its
    # own: a discard interrupted at any point can be repeated.
    discard_requested: bool = False
    # Diagnostic evidence {"timing": ..., "capture_session": ..., "calibration": ...} kept so a take retained
    # after an interruption still describes itself when it is recovered, even by another process. None on
    # manifests written before it existed, which says nothing about the take's pipeline; it never means
    # "nothing was lost".
    evidence: dict[str, Any] | None = None
    schema_version: int = MANIFEST_SCHEMA_VERSION


def fsync_dir(path: Path) -> None:
    """Flush a directory's entries to stable storage."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_tree(root: Path) -> None:
    """``fsync`` every file under ``root`` and then every directory, deepest first."""
    dirs = []
    for dirpath, _dirnames, filenames in os.walk(root):
        dirs.append(Path(dirpath))
        for name in filenames:
            fd = os.open(Path(dirpath) / name, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    for directory in reversed(dirs):
        fsync_dir(directory)


def episode_dir_names(index: int) -> tuple[str, str]:
    """Return the (pending, final) directory names for an episode index."""
    return f"episode_{index}{PENDING_SUFFIX}", f"episode_{index}"


def next_episode_index(session_path: Path) -> int:
    """Return the first index not used by any pending/final directory or manifest in the session."""
    used = {-1}
    if session_path.is_dir():
        for entry in session_path.iterdir():
            match = _EPISODE_NAME.match(entry.name)
            if match:
                used.add(int(match.group(1)))
    manifests = session_path / MANIFEST_DIR
    if manifests.is_dir():
        for entry in manifests.glob("episode_*.json"):
            used.add(int(entry.stem.split("_")[1]))
    return max(used) + 1


def manifest_path(session_path: Path, index: int) -> Path:
    """Return the sidecar manifest path for an episode index."""
    return session_path / MANIFEST_DIR / f"episode_{index}.json"


@contextmanager
def naming_the_file(path: Path) -> Iterator[None]:
    """Give a failed write the name of the file it was writing, when the system left the name out.

    The system names a file it cannot open, rename or remove. It names none when writing to an open file or
    syncing it fails, which is how a disk that fills up usually shows. The code that was writing knows which
    file that was; with the name on the error, whoever reports it can tell which disk it is about. An error
    that already names a file keeps that name, and one that carries no error number of the system is left as
    it is: it did not come from a write, and a name would replace the text it was raised with.
    """
    try:
        yield
    except OSError as exc:
        if exc.filename is None and exc.errno is not None:
            exc.filename = str(path)
        raise


def write_json_atomic(path: Path, data: Any) -> None:
    """Durably write JSON: temp file in the same directory, flush, fsync, atomic replace, directory fsync."""
    directory = path.parent
    # Everything below writes this one file, through a temporary one beside it.
    with naming_the_file(path):
        directory.mkdir(exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=directory, prefix=path.stem + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as handle:
                json.dump(data, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        fsync_dir(directory)


def write_yaml_atomic(path: Path, data: Any) -> None:
    """Durably write YAML: temp file in the same directory, flush, fsync, atomic replace, directory fsync."""
    directory = path.parent
    # Everything below writes this one file, through a temporary one beside it.
    with naming_the_file(path):
        directory.mkdir(exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=directory, prefix=path.stem + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as handle:
                yaml.safe_dump(data, handle, default_flow_style=False, sort_keys=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        fsync_dir(directory)


def write_manifest(session_path: Path, manifest: EpisodeManifest) -> None:
    """Durably checkpoint ``manifest`` in the session's sidecar directory."""
    write_json_atomic(manifest_path(session_path, manifest.episode_index), asdict(manifest))


#: Sidecar record of the calibration assets preserved in a session: name -> sha256 (null if absent at creation).
CALIBRATION_RECORD = "calibration_assets.json"

#: Session-root (and, once routed, group-root) config snapshot: the station identity under ``meta`` plus the
#: source declarations (names, frame types, recording defaults) that time alignment reads.
#: Written once at session creation and never rewritten on reopen/recovery (see
#: RecordingService._prepare_session_assets); downstream tooling such as
#: analytics/count_daily_trajectories.py reads it to map a session back to its station.
SESSION_CONFIG_FILE = "config.yaml"


_FINALIZATIONS = (FINALIZATION_KEEP, FINALIZATION_QUARANTINE, FINALIZATION_REMOVE, FINALIZATION_RETAIN)


class ManifestError(ValueError):
    """A record that was read and is not a usable take record.

    Its text is written in this module and names no file or directory, so it can be shown to an operator with
    the file's name in front. Anything else a read can raise carries the parser's or the interpreter's own text.
    """


def _decode_older(data: dict[str, Any]) -> dict[str, Any]:
    """Map an older record onto the current fields, once, so everything downstream sees only the current shape.

    The finalization intent did not exist before schema 3: a checked older record gets the intent its stored
    results imply (failed integrity retains; a recorded camera rejection removes; otherwise keep). A record whose
    stored results are missing or damaged is unreadable, not a crash.
    """
    data = dict(data)
    version = data.get("schema_version")
    if version != MANIFEST_SCHEMA_VERSION and data.get("quality") and "finalization" not in data:
        try:
            outcome = data["quality"]["outcome"]
        except (KeyError, TypeError) as exc:
            raise ManifestError(f"schema {version!r} record's check results are missing or damaged") from exc
        if outcome != "PASSED":
            data["finalization"] = FINALIZATION_RETAIN
        elif data.get("qc_decision") == "REJECTED_CAMERA":  # the one legacy value this decode knows about
            data["finalization"] = FINALIZATION_REMOVE
        else:
            data["finalization"] = FINALIZATION_KEEP
    return data


_EVIDENCE_BLOCKS = ("timing", "capture_session", "calibration")


def _readable_evidence(evidence: Any) -> dict[str, Any] | None:
    """The evidence blocks that are objects, or None; a damaged block counts as absent, never as an error."""
    if not isinstance(evidence, dict):
        return None
    kept = {
        name: value for name, value in evidence.items() if name in _EVIDENCE_BLOCKS and isinstance(value, dict)
    }
    return kept or None


def read_manifest(path: Path) -> EpisodeManifest:
    """Load a manifest; unsupported schema versions raise so they are retained and reported, never guessed.

    What it raises about the record's content names no file or directory, so a caller can put the file's name
    in front and show the text to an operator.
    """
    data = json.loads(path.read_text())
    version = data.get("schema_version")
    if version not in READABLE_SCHEMA_VERSIONS:
        raise ManifestError(f"unsupported manifest schema_version {version!r}")
    if version >= _PRACTICE_SINCE and "practice" not in data:
        # A record of a version that always says whether the take is a practice take, and does not: nothing
        # may take it for a real one.
        raise ManifestError("the record does not say whether the take is a practice take")
    manifest = EpisodeManifest(**{**_decode_older(data), "schema_version": MANIFEST_SCHEMA_VERSION})
    manifest.evidence = _readable_evidence(manifest.evidence)
    # Paths are not caller data: they must be exactly the canonical names for the episode index.
    if not isinstance(manifest.episode_index, int) or manifest.episode_index < 0:
        raise ManifestError(f"invalid episode_index {manifest.episode_index!r}")
    if manifest.storage_phase not in PHASES:
        raise ManifestError(f"unsupported storage_phase {manifest.storage_phase!r}")
    checked_without_intent = bool(manifest.quality) and manifest.finalization is None
    if manifest.finalization not in (None, *_FINALIZATIONS) or checked_without_intent:
        raise ManifestError(f"invalid finalization {manifest.finalization!r} for a checked take")
    expected = episode_dir_names(manifest.episode_index)
    if (manifest.pending_path, manifest.final_path) != expected:
        raise ManifestError(f"non-canonical episode paths {manifest.pending_path!r}, {manifest.final_path!r}")
    return manifest


#: The diagnostic for a record written for another session than the directory that holds it.
MISPLACED_RECORD = "written for another session; this session directory was copied or renamed"
#: The diagnostics for a file that is not a record at all, and for one that cannot be opened. Neither carries
#: what the parser, the interpreter or the system said: that text is not written for an operator.
NOT_A_RECORD = "not a take record"
RECORD_UNREADABLE = "the file cannot be read"
#: The diagnostic for a sidecar directory that cannot be listed. It stands alone, with no file's name in front:
#: nothing says which records the directory holds.
RECORDS_UNLISTABLE = "the take records cannot be listed"

_MANIFEST_NAME = re.compile(r"episode_.*\.json")


@dataclass(frozen=True)
class SessionScan:
    """What one session directory's records say.

    ``manifests`` are the records of this session. ``misplaced`` are readable records written for another
    session, which is what a copied or renamed session directory holds: their paths name data this directory
    cannot vouch for, so nothing may act on them. ``problems`` is one diagnostic per record that is unreadable
    or misplaced, naming the file and never a directory, or the one diagnostic of a sidecar directory that
    cannot be listed.
    """

    manifests: tuple[EpisodeManifest, ...]
    misplaced: tuple[EpisodeManifest, ...]
    problems: tuple[str, ...]


def scan_session(session_path: Path) -> SessionScan:
    """Read every record of a session directory, sorting out the ones nothing may act on.

    A sidecar directory that cannot be listed is a diagnostic too, never an empty session: a take waiting in
    it to be recovered would otherwise read as no take at all.
    """
    manifests, misplaced, problems = [], [], []
    directory = session_path / MANIFEST_DIR
    if not directory.is_dir():
        return SessionScan((), (), ())
    try:
        # Listed directly: a glob swallows the error of a directory it may not read and lists nothing.
        with os.scandir(directory) as entries:
            names = sorted(entry.name for entry in entries if _MANIFEST_NAME.fullmatch(entry.name))
    except OSError:
        return SessionScan((), (), (RECORDS_UNLISTABLE,))
    for name in names:
        try:
            manifest = read_manifest(directory / name)
        except ManifestError as exc:
            problems.append(f"{name}: {exc}")
        except OSError:
            problems.append(f"{name}: {RECORD_UNREADABLE}")
        except Exception:  # noqa: BLE001 - damaged JSON, a list for an object, a field nobody declared
            problems.append(f"{name}: {NOT_A_RECORD}")
        else:
            if manifest.session_id == session_path.name:
                manifests.append(manifest)
            else:
                misplaced.append(manifest)
                problems.append(f"{name}: {MISPLACED_RECORD}")
    return SessionScan(tuple(manifests), tuple(misplaced), tuple(problems))


def scan_manifests(session_path: Path) -> tuple[list[EpisodeManifest], list[str]]:
    """Return every manifest of a session plus a diagnostic for each record that is unreadable or misplaced,
    or the one diagnostic of a sidecar directory that cannot be listed."""
    scan = scan_session(session_path)
    return list(scan.manifests), list(scan.problems)


def frozen_station(session_path: Path) -> tuple[bool, str | None]:
    """Whether a session's ``config.yaml`` could be read, and the station name frozen in it (None for none).

    The two are told apart on purpose. A session has its sidecar before its ``config.yaml``, and a file can be
    unreadable for a moment: "could not be read" must never be taken for "names no station", and still less for
    "names another station".
    """
    try:
        frozen = yaml.safe_load((session_path / SESSION_CONFIG_FILE).read_text())
    except (OSError, yaml.YAMLError):
        return False, None
    try:
        name = frozen["meta"]["egocap_station_name"]
    except (KeyError, TypeError):
        return True, None
    return True, name if isinstance(name, str) and name else None


#: Root-group attribute that stamps an episode directory with the episode that owns it.
IDENTITY_ATTR = "recording_episode_id"


def read_identity(episode_dir: Path) -> str | None:
    """Return the owning episode id stamped in an episode directory's root metadata, or None."""
    try:
        data = json.loads((episode_dir / "zarr.json").read_text())
        return data.get("attributes", {}).get(IDENTITY_ATTR)
    except (OSError, ValueError, AttributeError):
        # Unreadable, not text, not JSON, or JSON of another shape: a damaged episode states no owner, and
        # must not fail whoever asks about the episodes beside it.
        return None


def _owned_path(session_path: Path, relative: str, expected: str) -> Path:
    """Resolve a manifest path to a direct child of the session directory, refusing anything non-canonical.

    Rejects absolute paths, separators and traversal, names other than the canonical ``expected`` one,
    and symlinks, so a damaged or hostile manifest can never redirect a rename or delete.
    """
    if relative != expected or Path(relative).name != relative or Path(relative).is_absolute():
        raise ValueError(f"manifest path {relative!r} is not the canonical {expected!r}")
    path = session_path / relative
    if path.is_symlink() or path.parent.resolve() != session_path.resolve():
        raise ValueError(f"{path} escapes the session directory or is a symlink")
    return path


#: Group-directory attribute that stamps a routed group with the session and group that own it.
ROUTE_ATTR = "recording_route_id"


def route_id(session_id: str, group: str) -> str:
    """The ownership stamp value of a routed group."""
    return f"{session_id}|{group}"


def destination_path(assignment: dict[str, Any]) -> str:
    """The output-root-relative path of an assigned output: ``<Studio>/<timestamp>/episode_<slot>``."""
    return f"{assignment['group']}/episode_{assignment['slot']}"


def _owned_route_final(session_path: Path, manifest: EpisodeManifest) -> Path:
    """Resolve a routed final location, refusing anything but exactly ``<Studio>/<group>/episode_<slot>``.

    The studio folder must be the sanitized studio frozen in the manifest, the group must carry this session's
    ownership stamp, and no component may be a symlink or escape the output root, so a damaged or hostile
    manifest can never redirect a rename or delete outside the routed tree.
    """
    if manifest.studio is None or manifest.assignment is None:
        raise ValueError("manifest has no routed assignment")
    group, slot = manifest.assignment["group"], manifest.assignment["slot"]
    if not isinstance(slot, int) or slot < 0:
        raise ValueError(f"manifest slot {slot!r} is not a non-negative integer")
    relative = destination_path(manifest.assignment)
    parts = Path(relative).parts
    bad_part = any(p in ("", ".", "..") or "/" in p or "\\" in p for p in parts)
    if len(parts) != 3 or bad_part or Path(relative).is_absolute():
        raise ValueError(f"manifest route {relative!r} is not a three-part relative path")
    if parts[0] != sanitize_studio_dir_name(manifest.studio):
        raise ValueError(f"manifest route {relative!r} is not under its studio {manifest.studio!r}")
    output_root = session_path.parent.resolve()
    group_dir, final = output_root / parts[0] / parts[1], output_root / relative
    for path in (output_root / parts[0], group_dir):
        if path.is_symlink() or (path.exists() and path.resolve().parent != path.parent.resolve()):
            raise ValueError(f"{path} is a symlink or escapes the output root")
    if final.is_symlink():
        raise ValueError(f"{final} is a symlink")
    try:
        stamp = json.loads((group_dir / "zarr.json").read_text()).get("attributes", {}).get(ROUTE_ATTR)
    except (OSError, json.JSONDecodeError):
        stamp = None
    if group_dir.is_dir() and stamp != route_id(manifest.session_id, group):
        raise PermissionError(f"{group_dir} is not a group owned by session {manifest.session_id!r}")
    return final


def quarantine_group(session_id: str) -> str:
    """The output-root-relative folder that holds one session's quarantined takes."""
    return f"{QUARANTINE_DIR}/{session_id}"


def quarantine_destination(manifest: EpisodeManifest) -> str:
    """The output-root-relative path of a quarantined take: ``_quarantine/<session>/episode_<N>``."""
    return f"{quarantine_group(manifest.session_id)}/{manifest.final_path}"


def _device(path: Path) -> int:
    """The file system a path is on, as the device number the system reports for it."""
    return os.stat(path).st_dev


def quarantine_location_problem(output_root: Path, session_id: str | None = None) -> str | None:
    """Why no take could be renamed into the quarantine folder under ``output_root``, or None when one could.

    A take is quarantined by one rename out of its session, so the quarantine folder (and, when ``session_id``
    is given, that session's folder in it) must be a plain directory on the file system of the recordings: a
    link could lead outside the recording output, and a rename cannot cross file systems. A folder that does not
    exist yet is no problem, since it is created inside the output. The answer names no directory, so it can be
    shown as it is.
    """
    folders = [output_root / QUARANTINE_DIR]
    if session_id is not None:
        folders.append(folders[0] / session_id)
    for folder in folders:
        if folder.is_symlink():
            return "is a link"
        if not folder.exists():
            return None
        if not folder.is_dir():
            return "is not a directory"
        if _device(folder) != _device(output_root):
            return "is on another file system"
    return None


def _quarantine_stamp(group_dir: Path) -> str | None:
    """The ownership stamp of a session's quarantine folder, or None when it has none that can be read."""
    try:
        return json.loads((group_dir / "zarr.json").read_text()).get("attributes", {}).get(ROUTE_ATTR)
    except (OSError, json.JSONDecodeError):
        return None


def _owned_quarantine_final(session_path: Path, manifest: EpisodeManifest) -> Path:
    """Resolve a quarantined take's final location, refusing anything but ``_quarantine/<session>/episode_<N>``.

    The path is built from the session directory's own name and the canonical episode name, never from other
    manifest data. No component may be a symlink or escape the output root, and an existing session folder must
    carry this session's ownership stamp, so a damaged or hostile manifest can never redirect a rename or delete.
    A session folder that is empty and has no stamp counts as absent: it holds nothing to protect, and the claim
    replaces it with the stamped folder.
    """
    canonical = episode_dir_names(manifest.episode_index)[1]
    if manifest.final_path != canonical:
        raise ValueError(f"manifest path {manifest.final_path!r} is not the canonical {canonical!r}")
    # The folder is named after the session the manifest sits in; a manifest claiming another session is refused.
    if manifest.session_id != session_path.name:
        raise ValueError(f"manifest session {manifest.session_id!r} is not the session {session_path.name!r}")
    output_root = session_path.parent.resolve()
    root_dir = output_root / QUARANTINE_DIR
    group_dir = root_dir / manifest.session_id
    final = group_dir / canonical
    for path in (root_dir, group_dir):
        if path.is_symlink() or (path.exists() and path.resolve().parent != path.parent.resolve()):
            raise ValueError(f"{path} is a symlink or escapes the output root")
    if final.is_symlink():
        raise ValueError(f"{final} is a symlink")
    stamp = _quarantine_stamp(group_dir)
    if group_dir.is_dir() and stamp != route_id(manifest.session_id, quarantine_group(manifest.session_id)):
        if stamp is not None or any(group_dir.iterdir()):
            raise PermissionError(f"{group_dir} is not the quarantine folder of session {manifest.session_id!r}")
    return final


def final_dir(session_path: Path, manifest: EpisodeManifest) -> Path:
    """The validated final directory of an episode.

    The quarantine folder when that is the take's recorded intent, its routed slot when one was assigned, else
    the session's own directory.
    """
    if manifest.finalization == FINALIZATION_QUARANTINE:
        return _owned_quarantine_final(session_path, manifest)
    if manifest.assignment is not None:
        return _owned_route_final(session_path, manifest)
    return _owned_path(session_path, manifest.final_path, episode_dir_names(manifest.episode_index)[1])


def write_episode_attributes(episode_dir: Path, attributes: dict[str, Any]) -> None:
    """Merge dataset-level attributes into an episode's root metadata and make the change durable."""
    zarr.open_group(str(episode_dir), mode="r+").attrs.update(attributes)
    fsync_tree(episode_dir)


def finalize_episode_dir(session_path: Path, manifest: EpisodeManifest) -> Path:
    """Rename the pending directory to its final name; a repeat after a crash returns the owned final path.

    The caller must have recorded the intended final location in the manifest before calling. A final
    directory that already exists is accepted only if it carries this episode's identity.
    """
    pending_name, _ = episode_dir_names(manifest.episode_index)
    pending = _owned_path(session_path, manifest.pending_path, pending_name)
    final = final_dir(session_path, manifest)
    if final.exists() and not pending.exists():
        if read_identity(final) != manifest.episode_id:
            raise FileExistsError(f"{final} exists but is not owned by episode {manifest.episode_id!r}")
        return final
    if final.exists():
        raise FileExistsError(f"both {pending} and {final} exist; refusing to overwrite")
    if manifest.finalization == FINALIZATION_QUARANTINE and _quarantine_stamp(final.parent) is None:
        # An unstamped folder was only tolerated as absent: a take renamed into it could never be found again.
        raise PermissionError(f"{final.parent} has not been claimed as the quarantine folder of this session")
    os.rename(pending, final)
    fsync_dir(session_path)
    if final.parent != session_path:
        fsync_dir(final.parent)
    return final


def _require_owned_pending(pending: Path, manifest: EpisodeManifest) -> None:
    """Raise unless the existing ``pending`` directory is this episode's own.

    It must carry this episode's identity. An unstamped directory is accepted only before the stamp exists
    (WRITING), or when it is empty and the manifest durably says this take's data is being removed (a rejection
    by the camera check, or a discard that was asked for): what an interrupted removal leaves after it deletes
    the stamp last. No other take may treat an emptied directory as its own.
    """
    identity = read_identity(pending)
    if identity == manifest.episode_id:
        return
    removal_decided = manifest.discard_requested or (
        manifest.storage_phase == "CHECKED" and manifest.finalization == FINALIZATION_REMOVE
    )
    cleanup_residue = removal_decided and not any(pending.iterdir())
    if identity is not None or not (manifest.storage_phase == "WRITING" or cleanup_residue):
        raise PermissionError(f"{pending} is not owned by episode {manifest.episode_id!r}")


def locate_episode(session_path: Path, manifest: EpisodeManifest) -> str:
    """Return ``"pending"`` or ``"final"`` for the directory that holds this episode, validated before any use.

    The pending name must be a canonical direct child of the session and the final name the canonical session child
    or, when routed, the exact assigned ``<Studio>/<timestamp>/episode_<k>`` or, when quarantined, the exact
    ``_quarantine/<session>/episode_<N>`` (no traversal, absolute path or symlink), the
    directory found must carry this episode's identity (see :func:`_require_owned_pending` for the two cases in
    which an unstamped pending directory is accepted), and pending and final may not both exist.
    Recovery and metadata writes go through this check, so nothing is touched when ownership is unclear.
    """
    pending_name, _ = episode_dir_names(manifest.episode_index)
    pending = _owned_path(session_path, manifest.pending_path, pending_name)
    final = final_dir(session_path, manifest)
    if pending.exists():
        if final.exists():
            raise FileExistsError(f"both {pending} and {final} exist; refusing to choose")
        _require_owned_pending(pending, manifest)
        return "pending"
    if final.exists():
        if read_identity(final) != manifest.episode_id:
            raise FileExistsError(f"{final} exists but is not owned by episode {manifest.episode_id!r}")
        return "final"
    raise FileNotFoundError(f"neither {pending} nor {final} exists")


class AlreadyPublished(PermissionError):
    """The episode is in its final place, so a discard has nothing it may delete: the take is saved."""


def discardable_pending(session_path: Path, manifest: EpisodeManifest) -> Path | None:
    """The pending directory a discard of this episode would delete, or None when it has none left.

    Raises when the episode may not be discarded: it is finalized or quarantined, or the directory under its
    pending name is not its own. Nothing is changed, so a caller can ask before it records that a discard began.

    A pending directory that is this episode's own is its unfinished data wherever the take was going to be
    published, so the final location is not looked at: a destination that cannot be used (a quarantine folder
    that is a link, a slot something else holds) never keeps a take from being discarded. With no pending
    directory there is nothing to delete, and the final location is looked at only to refuse a take that is
    already published there.
    """
    pending_name, _ = episode_dir_names(manifest.episode_index)
    pending = _owned_path(session_path, manifest.pending_path, pending_name)
    if manifest.storage_phase in ("FINALIZED", "QUARANTINED"):
        raise AlreadyPublished(f"{manifest.episode_id!r} is finalized output and is never deleted by discard")
    if not pending.exists():
        final = final_dir(session_path, manifest)
        if final.exists() and manifest.storage_phase != "DISCARDED":
            raise AlreadyPublished(f"{final} is finalized output and is never deleted by discard")
        return None
    _require_owned_pending(pending, manifest)
    return pending


def remove_owned_episode(session_path: Path, manifest: EpisodeManifest) -> None:
    """Delete only this episode's pending directory; refuses to touch a finalized or quarantined episode.

    What may be deleted is decided by :func:`discardable_pending`, and nothing else is.
    """
    pending = discardable_pending(session_path, manifest)
    if pending is None:
        return
    # Everything else goes first and the ownership stamp last: if this is interrupted, what is left still
    # proves it is this episode's, so the removal can be retried instead of stranding unowned data.
    marker = pending / "zarr.json"
    for child in pending.iterdir():
        if child == marker:
            continue
        shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
    marker.unlink(missing_ok=True)
    pending.rmdir()
    fsync_dir(session_path)


#: Manifest phases whose pending data still needs a decision (recover or discard).
UNRESOLVED_PHASES = ("WRITING", "SEALED", "CHECKED")


#: The lock file a recorder holds for as long as it has a session open.
SESSION_LOCK_FILE = "session.lock"
#: How long an owner waits before its one second attempt at a lock it found held. A probe (see
#: :func:`session_lock_is_free`) holds the lock for an instant, an owner for the session's lifetime.
_PROBE_GRACE_SECONDS = 0.005
#: How often the holder of a session rewrites its beat in the lock file, for as long as it holds the session.
BEAT_SECONDS = 1.0
#: How far apart a reader's two looks at a beat must be to tell a session that is open from one that is not:
#: long enough to span two beats, one late beat, and a file system that keeps times to the second.
BEAT_WATCH_SECONDS = 2.5


#: How much of a lock file a look reads: more than any beat a recorder writes.
_BEAT_BYTES = 64


def session_beat(session_path: Path) -> tuple[bytes, int] | None:
    """What a session's lock file holds right now and when it was last written; None when it has none.

    For a reader that must leave alone a session some recorder has open, where the lock itself may not reach
    (another machine on a shared disk). The value means nothing by itself and is compared with no clock: a
    reader looks twice, :data:`BEAT_WATCH_SECONDS` apart or more, and a session whose value changed in between
    is open. The file is opened anew for each look, so a file server's cached attributes are not trusted.
    """
    descriptor = _lock_file_for_a_look(session_path)
    if descriptor is None:
        return None
    try:
        return os.read(descriptor, _BEAT_BYTES), os.fstat(descriptor).st_mtime_ns
    finally:
        os.close(descriptor)


def _lock_file_for_a_look(session_path: Path) -> int | None:
    """A session's lock file opened for reading, for the caller to close; None when the session has none.

    A look never waits and reads only a file of the session's own. A name that is no file must not make the
    open wait, as a pipe with no writer would; a link is not followed; and a folder or a pipe under the name
    is not read. What stands elsewhere, or is no file, is no word of a recorder of this session, so it counts
    as no lock file, as :class:`SessionHold` refuses such a one.
    """
    try:
        descriptor = os.open(
            session_path / MANIFEST_DIR / SESSION_LOCK_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        )
    except FileNotFoundError:
        return None
    except OSError as refused:
        # A link in the lock file's place is refused with this error, and with no other.
        if refused.errno == errno.ELOOP:
            return None
        raise
    # Judged on what was opened, so nothing can be put under the name between a look and the open.
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        return None
    return descriptor


def session_lock_value(session_path: Path) -> bytes | None:
    """What the last recorder to hold a session left in its lock file; None where the file says nothing: it
    is missing, it is empty, or it is no file of the session's own.

    The written value alone, without the file's time: only a recorder writes it, and a new holder never writes
    an earlier holder's, so it tells a session at rest from another under its name. An empty file is what a
    recorder that wrote no beat left, the same in every such session. A link is not followed, and a folder or
    a pipe under the name is not read: what stands elsewhere, or is no file, is no word of a recorder of this
    session, as :class:`SessionHold` refuses such a lock file.
    """
    try:
        # A name that is no file must not make the open wait, as a pipe with no writer would.
        descriptor = os.open(
            session_path / MANIFEST_DIR / SESSION_LOCK_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        )
    except FileNotFoundError:
        return None
    except OSError as refused:
        # A link in the lock file's place is refused with this error, and with no other.
        if refused.errno == errno.ELOOP:
            return None
        raise
    try:
        # Judged on what was opened, so nothing can be put under the name between a look and the open.
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return None
        return os.read(descriptor, _BEAT_BYTES) or None
    finally:
        os.close(descriptor)


def session_lock_is_free(session_path: Path) -> bool:
    """Whether no recorder has the session open, asked without waiting and without keeping the lock.

    For a reader that must leave alone the sessions another recorder is writing. A session nobody ever opened
    has no lock file, and nobody holds it; neither does anybody hold a session through a link, a folder or a
    pipe put under the lock file's name. Nothing is created.
    """
    descriptor = _lock_file_for_a_look(session_path)
    if descriptor is None:
        return True
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    else:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        return True
    finally:
        os.close(descriptor)


class LockFileNotPlain(OSError):
    """A session's lock file is a link, a folder, or a file that has a second name somewhere.

    A recorder writes its beat into that file, so nothing is taken through one that leads elsewhere.
    """


def _require_plain(found: os.stat_result) -> None:
    """Refuse a lock file that is not a regular file with one name."""
    if not stat.S_ISREG(found.st_mode) or found.st_nlink != 1:
        raise LockFileNotPlain("the session's lock is not an ordinary file")


def session_has_lock_file(session_path: Path) -> bool:
    """Whether a recorder ever opened the session: every session one opened has a lock file.

    Looked at, never followed and never created. A session directory that is gone has none.
    :class:`LockFileNotPlain` when something else than an ordinary file is there under the name.
    """
    try:
        found = os.lstat(session_path / MANIFEST_DIR / SESSION_LOCK_FILE)
    except (FileNotFoundError, NotADirectoryError):
        return False
    _require_plain(found)
    return True


class SessionHold:
    """A closed session's lock held by a writer that is not a recorder, until explicitly released.

    For a correction of a session's labels: no recorder can open the session while it is held. Unlike
    :class:`SessionLock` it has no beat and writes nothing, so the lock file keeps what its last recorder wrote:
    a reader that watches the beat sees no recorder where there is none, and a recorder's beat is never
    overwritten by one that is then refused. Where the lock does not reach, the hold excludes nobody; whether a
    recorder there has the session open is the beat's to say, before the hold is taken.
    """

    def __init__(self, session_path: Path) -> None:
        """Take the lock without waiting.

        ``BlockingIOError`` when a recorder holds the session, ``FileNotFoundError`` when it has no lock file
        (nothing is created), :class:`LockFileNotPlain` when the file is not an ordinary one.
        """
        path = session_path / MANIFEST_DIR / SESSION_LOCK_FILE
        try:
            # For writing, since a file server grants an exclusive lock only on such a descriptor; nothing is
            # written. A link is not followed, and a name that is no file must not make the open wait.
            self._descriptor: int | None = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EISDIR):
                raise LockFileNotPlain("the session's lock is not an ordinary file") from None
            raise
        try:
            # Judged on what was opened, so nothing can be put under the name between a look and the open.
            _require_plain(os.fstat(self._descriptor))
            try:
                fcntl.flock(self._descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                # A probe of the lock looks like an owner for an instant; a real owner is still there after it.
                time.sleep(_PROBE_GRACE_SECONDS)
                fcntl.flock(self._descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(self._descriptor)
            raise

    def release(self) -> None:
        """Release the lock; safe to call twice."""
        if self._descriptor is not None:
            # Closing the descriptor is what gives the lock up.
            os.close(self._descriptor)
            self._descriptor = None


class SessionLock:
    """Exclusive ownership of one session directory, held until explicitly released.

    Two signals say the session is taken. The lock tells another recorder on the same machine at once. The beat
    tells a reader anywhere the directory can be seen: for as long as the session is held (recording, sealed,
    being checked, idle between takes) the lock file is rewritten every :data:`BEAT_SECONDS` by a thread of its
    own, which keeps going while the recorder's event loop or storage thread is busy and ends with the process.

    A beat that fails, for whatever reason, is tried again a beat later. A beat that stops is not seen by the
    reader it was meant for, so the holder watches its own: :meth:`silence` says how long the beat has been
    missing once that is long enough to mislead a reader, and :attr:`stalls` counts the times it was.
    """

    def __init__(self, session_path: Path) -> None:
        """Take a non-blocking exclusive lock, creating the lock file of a session that has none.

        ``BlockingIOError`` if another owner holds the session. :class:`LockFileNotPlain` when what stands under
        the lock file's name is a link, a folder, a pipe or a file with a second name: a reader does not look
        through such a one (see :func:`session_beat`), so a recorder that held the session through it would be
        holding a session every reader takes for free, and would write its beat somewhere else. The session
        directory itself may be reached through a link; only the lock file must be the session's own.
        """
        directory = session_path / MANIFEST_DIR
        directory.mkdir(parents=True, exist_ok=True)
        try:
            # Opened without truncating: an opener that is then refused must not wipe the owner's beat. A link
            # is not followed, and a name that is no file must not make the open wait.
            descriptor = os.open(
                directory / SESSION_LOCK_FILE, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644
            )
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EISDIR):
                raise LockFileNotPlain("the session's lock is not an ordinary file") from None
            raise
        try:
            # Judged on what was opened, so nothing can be put under the name between a look and the open.
            _require_plain(os.fstat(descriptor))
        except BaseException:
            os.close(descriptor)
            raise
        self._handle = os.fdopen(descriptor, "r+")  # held for the session's lifetime
        try:
            try:
                fcntl.flock(self._handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                # A probe of the lock looks like an owner for an instant; a real owner is still there after it.
                time.sleep(_PROBE_GRACE_SECONDS)
                fcntl.flock(self._handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self._handle.close()
            raise
        # A value no other holder writes, so a new holder is a change even at the same count.
        self._token = os.urandom(4).hex()
        self._beats = 0
        self._guard = threading.Lock()
        self._released = threading.Event()
        # When the last beat was written, by this process's own clock, and how often one came too late.
        self._last_beat = time.monotonic()
        self._stalls = 0
        self._failing = False
        self.beat()  # at once: a session is never held without a beat
        threading.Thread(target=self._keep_beating, name="session-beat", daemon=True).start()

    def beat(self) -> None:
        """Rewrite the lock file with a value it never held before; nothing once the lock is released."""
        with self._guard:
            if self._handle.closed:
                return
            self._beats += 1
            self._handle.seek(0)
            self._handle.write(f"{self._token} {self._beats}\n")
            self._handle.truncate()
            self._handle.flush()
            # A write may wait in a file server's cache; setting the time is sent to it at once.
            os.utime(self._handle.fileno())
            now = time.monotonic()
            # A reader that looked twice since the beat before this one saw nothing change.
            if now - self._last_beat >= BEAT_WATCH_SECONDS:
                self._stalls += 1
            self._last_beat = now

    def silence(self) -> float | None:
        """How long this holder's beat has been missing, once that is long enough to mislead a reader.

        Seconds since the last beat was written when they reach :data:`BEAT_WATCH_SECONDS`: a reader where the
        lock does not reach may by now have taken the session for one nobody has open. None while the beat is
        kept. Measured on this process's own clock; it reads no file and waits for no lock, so it answers also
        while a beat is stuck in a write.
        """
        silent = time.monotonic() - self._last_beat
        return silent if silent >= BEAT_WATCH_SECONDS else None

    @property
    def stalls(self) -> int:
        """How many beats so far were written a reader's watch time or more after the one before them."""
        return self._stalls

    def _keep_beating(self) -> None:
        """Beat until the lock is released.

        Whatever stops one beat must not stop the next: the lock is still held, and a session without a beat
        looks closed to a reader the lock does not reach. A failure is logged when it begins, not at every
        beat, and again only after a beat got through in between.
        """
        while not self._released.wait(BEAT_SECONDS):
            try:
                self.beat()
            except Exception:  # noqa: BLE001 - nothing a beat can raise may end the thread that beats
                if not self._failing:
                    self._failing = True
                    logger.exception("the session's beat could not be written; it is tried again at every beat")
            else:
                self._failing = False

    def release(self) -> None:
        """Release the lock and stop the beat; safe to call twice.

        A last beat is written first, so the lock file a released session keeps holds a value the session
        showed at no moment while it was held, however short the holding. A reader that knows a session at
        rest by that value can then tell it from a copy taken while it was held.
        """
        self._released.set()
        try:
            self.beat()
        except Exception:  # noqa: BLE001 - nothing a beat can raise may keep the session from being released
            logger.exception("the session's last beat could not be written; the lock is released all the same")
        with self._guard:
            if not self._handle.closed:
                fcntl.flock(self._handle, fcntl.LOCK_UN)
                self._handle.close()
