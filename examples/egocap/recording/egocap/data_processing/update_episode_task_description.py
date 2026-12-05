# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
EOD **Episode Rename** backfill: per-episode and dataset zarr attrs, ``config.yaml``
``meta``, optional **EOD session folder move** (``_unmatched`` or wrong studio →
``<EOD>/<canonical Studio>/``), and session-level zarr **aggregates** matching
:mod:`route`'s own group attrs (``num_episodes``, ``episode_lengths``,
``total_data_time_hours``, plus seed-style ``discarded_*`` fields).

The backend's end-of-day correction route (``POST /api/day-report/correct``) calls this with a
task only, and its studio correction (``POST /api/day-report/studio``) calls
:func:`plan_session_studio`, which relabels a whole session where it lies and can move nothing.
Relocation is for offline callers of legacy sessions: one that also sets "Studio (metadata)"
should call :func:`relocate_session_to_canonical_studio` first, so the whole session tree moves
like a **properly routed** record under ``…/EOD/<Studio>/<timestamp>/``.

Both corrections are all or nothing as far as files allow: every file one will rewrite is opened and
checked before the first write, and when a write still fails the files already written are put
back, so a correction that answers with a failure leaves the session saying what it said. What a
failed correction says of the session is read from the disk, not taken from which calls raised.
Each file is replaced whole through a temporary file beside it, keeps the permissions it had, and
is synced with its directory, as the recorder writes the same files.
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
import logging
import os
import re
import stat
import tempfile
import time
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
import zarr

from egocap.eod.eod_studio_session_move import (
    _episode_index_from_key,
    ensure_dataset_level_seed_fields,
    refresh_session_egocap_zarr_aggregates,
    relocate_session_to_canonical_studio,
)
from egocap.studio.studio_path_names import (
    canonicalize_studio_dir_name,
    sanitize_studio_dir_name,
)
from egocap.studio.task_library_data import TASK_LIBRARY

logger = logging.getLogger("isaaccapture.egocap.update_episode_task_description")

_EPISODE_RE = re.compile(r"^(\d+)(?:-(\d+))?$")
#: No session holds this many takes; a longer range is a slip of the hand, refused before it is walked.
MAX_EPISODE_SPAN = 10_000


class EpisodeRangeError(ValueError):
    """Raised when an episode-range spec can't be parsed."""


def _parse_episode_arg(spec: str) -> range:
    """Parse an episode-range spec ('N' or 'M-N') into its ascending indices.

    A ``range``, never a list: the bounds are a caller's free text, and a list of them would be as large as
    whatever number was typed.
    """
    s = re.sub(r"\s+", "", (spec or "").strip())
    m = _EPISODE_RE.match(s)
    if not m:
        raise EpisodeRangeError(f"expected 'N' or 'M-N' (e.g. 5 or 2-7), got {spec!r}")
    try:
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) is not None else a
    except ValueError:
        # Python refuses to convert a number of thousands of digits.
        raise EpisodeRangeError("the episode number is too long") from None
    if b < a:
        a, b = b, a
    if b - a >= MAX_EPISODE_SPAN:
        raise EpisodeRangeError(f"a range covers at most {MAX_EPISODE_SPAN} episodes")
    return range(a, b + 1)


class SessionConfigError(ValueError):
    """A session's ``config.yaml`` that a correction will not rewrite, in a sentence that names no directory."""


#: What goes before the name of a file of the time-aligned copy, to tell it from the session's own.
_OF_THE_COPY = "the time-aligned copy's "


def _session_config(zarr_root: Path, name: str = "config.yaml") -> dict[str, Any] | None:
    """A session's ``config.yaml`` as a correction rewrites it: the mapping it holds, or None when the session
    has none. :class:`SessionConfigError` for one that cannot be read or is not a mapping: rewriting it would
    replace whatever it holds with the label alone. ``name`` is what the file is called in that sentence."""
    path = zarr_root / "config.yaml"
    if not path.is_file():
        return None
    try:
        data = yaml.safe_load(path.read_bytes())
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SessionConfigError(f"{name} cannot be read") from exc
    # An empty file holds nothing to lose, and is given a meta of its own.
    data = {} if data is None else data
    if not isinstance(data, dict) or not isinstance(data.get("meta", {}), dict):
        raise SessionConfigError(f"{name} does not hold the session's settings")
    return data


def _update_session_config_yaml(
    zarr_root: Path,
    *,
    task_description: str | None,
    task_name: str,
    studio: str,
    data: dict[str, Any] | None = None,
) -> bool:
    """Write the labels into ``config.yaml``'s ``meta``. True when it was written; False only when the session
    has no ``config.yaml``. A file that is there and is not rewritten is a failure and raises, never a False:
    with no root group it is the one place the session's own label lives.

    A ``task_description`` of None leaves the session's task as it is. ``data`` is the file's content when the
    caller has already read it.
    """
    data = _session_config(zarr_root) if data is None else data
    if data is None:
        return False
    meta = dict(data.get("meta", {}))
    if task_description is not None:
        meta["task_description"] = task_description
    if task_name:
        meta["task_name"] = task_name
    if studio:
        meta["studio"] = studio
    _replace_yaml(zarr_root / "config.yaml", {**data, "meta": meta})
    return True


def _mode_of(path: Path) -> int | None:
    """A file's permission bits, or None when there is no such file yet."""
    try:
        return stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        return None


def _sync_directory(directory: Path) -> None:
    """Flush a directory's entries to stable storage, so a replaced file outlives a power cut."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _replace_file(path: Path, content: bytes) -> None:
    """Replace ``path`` whole with ``content`` through a temporary file beside it, so a crash never leaves half
    of one. The new file keeps the permissions of the one it replaces, and it and its directory are synced,
    as the recorder writes the same files."""
    mode = _mode_of(path)
    fd, staged = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            # A temporary file is made owner-only; the file it replaces may have been opened to others.
            if mode is not None:
                os.fchmod(handle.fileno(), mode)
            os.fsync(handle.fileno())
        os.replace(staged, path)
    except BaseException:
        Path(staged).unlink(missing_ok=True)
        raise
    _sync_directory(path.parent)


def _replace_yaml(path: Path, data: Any) -> None:
    """Replace a YAML file whole (see :func:`_replace_file`), written as the recorder writes it: text outside
    ASCII is escaped, so a reader that opens the file in its locale's encoding reads what was recorded."""
    text = yaml.safe_dump(data, default_flow_style=False, sort_keys=False)
    _replace_file(path, text.encode("utf-8"))


def _replace_json(path: Path, document: Any) -> None:
    """Replace a group's metadata file whole (see :func:`_replace_file`), in the layout Zarr and the recorder
    write it in, so a rewritten file differs from the one it replaces in the label alone."""
    _replace_file(path, json.dumps(document, indent=2).encode("utf-8"))


#: The staging files an interrupted correction can leave beside the file it was replacing: Zarr's own (the
#: task correction writes group metadata through Zarr), this module's for a group's metadata in either Zarr
#: format, and for ``config.yaml``.
STRAY_PATTERNS = ("zarr.*.partial", ".zarr.json.*.tmp", "..zattrs.*.tmp", ".config.yaml.*.tmp")
#: How old a staging file is before it is taken for a stray. A writer renames its staging file within
#: moments of making it, and one that the caller's locks do not cover (a time-aligner run by hand) must not
#: lose the file it is about to rename.
STRAY_MIN_AGE_S = 60.0


def _is_stray(entry: Path, now: float) -> bool:
    """Whether a directory entry is a staging file an interrupted correction left: a regular file, named as
    one of :data:`STRAY_PATTERNS`, and no younger than :data:`STRAY_MIN_AGE_S`."""
    if not any(fnmatch.fnmatchcase(entry.name, pattern) for pattern in STRAY_PATTERNS):
        return False
    found = entry.lstat()
    return stat.S_ISREG(found.st_mode) and now - found.st_mtime >= STRAY_MIN_AGE_S


def remove_interrupted_writes(zarr_root: Path, now: float | None = None) -> list[str]:
    """Remove the staging files a correction that was killed part-way left in a session: in the session, in
    each of its episodes, and the same in its time-aligned copy. Returns what was removed, relative to the
    session's parent. ``now`` is the time staging files are aged against; the clock's when not given.

    Only regular files whose names are one of :data:`STRAY_PATTERNS`, directly in those directories: nothing a
    recording holds is named so. A staging file younger than a minute is left, since a writer outside the
    caller's locks may be about to rename it. One that cannot be removed, or a folder that cannot be listed,
    is left too and not raised: the correction's own check then names the folder that cannot be rewritten.
    """
    zarr_root = zarr_root.expanduser().resolve()
    now = time.time() if now is None else now
    removed = []
    for holder in (zarr_root, zarr_root.with_name(f"{zarr_root.name}_aligned")):
        if not holder.is_dir() or holder.is_symlink():
            continue
        episodes = [holder / key for key in _finalized_keys(_episode_keys(holder, None))]
        for directory in (holder, *episodes):
            try:
                for entry in sorted(directory.iterdir()):
                    if _is_stray(entry, now):
                        entry.unlink()
                        removed.append(entry.relative_to(zarr_root.parent).as_posix())
            except OSError as failure:
                logger.warning("Staging files of an interrupted correction were left in place: %s", failure)
    return removed


@contextlib.contextmanager
def _metadata_kept(directory: Path) -> Iterator[None]:
    """Around a write of a group's attributes through Zarr, which replaces the group's metadata file: give
    the new file the permissions of the one it replaced, and sync it and its directory."""
    path = _metadata_file(directory)
    mode = _mode_of(path)
    yield
    if mode is not None:
        os.chmod(path, mode)
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    _sync_directory(directory)


def _metadata_file(directory: Path) -> Path:
    """The file a Zarr group keeps its attributes in: ``zarr.json`` in format 3, ``.zattrs`` in format 2."""
    current = directory / "zarr.json"
    return current if current.is_file() else directory / ".zattrs"


@dataclass
class EpisodeTaskUpdateResult:
    """Outcome of :func:`update_episode_task_description`."""

    zarr_root: Path
    studio_stored: str
    updated_episodes: list[str] = field(default_factory=list)
    missing_episodes: list[str] = field(default_factory=list)
    aggregates_refreshed: bool = False
    config_yaml_updated: bool = False
    #: Whether the correction covered every finalized episode, so that the session's own task was changed too.
    session_task_updated: bool = False


def _relabel_episode(group: Any, task_description: str, task_name: str, studio: str) -> None:
    """Write a corrected task onto one episode. An episode carries the task under two names; both are kept in
    step, or a reader of the other one would still see the task the correction replaced."""
    group.attrs["task_description"] = task_description
    if "instruction_language" in group.attrs:
        group.attrs["instruction_language"] = task_description
    if task_name:
        group.attrs["task_name"] = task_name
    if studio:
        group.attrs["studio"] = studio


def _is_zarr_root(directory: Path) -> bool:
    """Whether a directory is itself a Zarr group, in either on-disk format."""
    return any((directory / marker).is_file() for marker in ("zarr.json", ".zgroup"))


def _episode_keys(zarr_root: Path, store: Any | None) -> list[str]:
    """The names of a session's entries: its root group's members, or its directories when it has no root
    group. A linked directory is left out, since following it would write outside the session."""
    if store is not None:
        return list(store.keys())
    return sorted(child.name for child in zarr_root.iterdir() if child.is_dir() and not child.is_symlink())


def _update_aligned_copy(
    aligned_root: Path,
    indices: range,
    task_description: str,
    task_name: str,
    studio: str,
    whole: bool,
    config: dict[str, Any] | None,
) -> None:
    """Apply the same task, name and studio metadata to an aligned copy's episodes and, when the correction
    covers the ``whole`` session, to its root and ``config.yaml``, whose content is ``config``."""
    # Opened, never created: a directory that is not an aligned copy must not become one.
    store = zarr.open(str(aligned_root), mode="r+")
    # The copy's own labels change only with a correction of the whole session, or of its studio.
    if whole or studio:
        with _metadata_kept(aligned_root):
            if whole:
                store.attrs["task_description"] = task_description
                if task_name:
                    store.attrs["task_name"] = task_name
            if studio:
                store.attrs["studio"] = studio
    for n in indices:
        if f"episode_{n}" in store:
            with _metadata_kept(aligned_root / f"episode_{n}"):
                _relabel_episode(store[f"episode_{n}"], task_description, task_name, studio)
    _update_session_config_yaml(
        aligned_root,
        task_description=task_description if whole else None,
        task_name=task_name if whole else "",
        studio=studio,
        data=config,
    )


def update_episode_task_description(
    zarr_root: Path,
    episodes: str,
    *,
    task_description: str,
    task_name: str = "",
    studio: str = "",
    relocate: bool = False,
    on_session_task_change: Callable[[], None] | None = None,
) -> EpisodeTaskUpdateResult:
    """Backfill task/studio metadata for the episodes of a recorded session that ``episodes`` names, on the
    session and on its time-aligned copy; episodes it names that do not exist are reported, not created.

    Nothing is created: a session whose episodes are groups of their own keeps having no root group, and a
    session that holds none of the named episodes is left exactly as it was.

    All or nothing as far as files allow, as the studio relabel is. Before the first write every file the
    correction will rewrite, of the session and of its time-aligned copy, is read and checked to be
    rewritable: a ``config.yaml`` that cannot be read or is not a mapping is refused
    (:class:`SessionConfigError`), and so is a take whose metadata cannot be read or whose folder is
    read-only (:class:`RelabelError`, naming the take), with nothing changed. When a write still fails, the
    files already written are put back and :class:`RelabelError` says what the session holds now. The
    refresh of the session's totals afterwards is best effort and outside that guarantee: when it fails, a
    warning is logged and ``aggregates_refreshed`` is False.

    ``on_session_task_change`` is called once, after those checks and before the first write, when the
    correction covers every finalized episode and so changes the session's own task as well.
    """
    zarr_root = zarr_root.expanduser().resolve()
    if relocate and not (studio or "").strip():
        raise ValueError("relocate needs a non-empty studio")
    # Parse before relocating: a bad range must fail before the session is
    # physically moved, not after -- otherwise a malformed spec leaves the
    # session relocated with no episode updates applied.
    indices = _parse_episode_arg(episodes)
    known = frozenset(TASK_LIBRARY.keys())
    if relocate and studio:
        zarr_root = relocate_session_to_canonical_studio(zarr_root, studio, known)
    if not zarr_root.is_dir():
        raise FileNotFoundError(f"not a directory: {zarr_root}")

    # The recording service writes each episode as a group of its own, with no group at the session's root.
    store = zarr.open(str(zarr_root), mode="r+") if _is_zarr_root(zarr_root) else None
    keys = _episode_keys(zarr_root, store)
    studio_stored = ""
    if studio:
        # Falls back to the already-truthy `studio` when canonicalization
        # yields nothing, so studio_stored is always truthy here.
        studio_stored = stored_studio_name(studio) or studio
    result = EpisodeTaskUpdateResult(zarr_root=zarr_root, studio_stored=studio_stored)
    named = [f"episode_{n}" for n in indices]
    result.missing_episodes = [key for key in named if key not in keys]
    present = [key for key in named if key in keys]
    # A correction that reaches no episode has nothing to say about the session either.
    if not present:
        return result

    # The session-level task describes every episode, so it follows the correction only when the correction
    # covers all of them; correcting some takes of a session must not relabel the rest.
    finalized = {index for index in map(_episode_index_from_key, keys) if index is not None}
    whole = all(index in indices for index in finalized)
    # The time-aligned copy beside the session carries the same metadata, so it is updated with it.
    aligned_root = zarr_root.with_name(f"{zarr_root.name}_aligned")
    aligned = _is_zarr_root(aligned_root)
    # Read before the first write: a config.yaml that will not be rewritten refuses the correction whole.
    config = _session_config(zarr_root)
    aligned_config = _session_config(aligned_root, f"{_OF_THE_COPY}config.yaml") if aligned else None
    # And so does a take, or the session's own label, that cannot be read or rewritten: a correction that
    # stopped at it would leave the takes before it relabelled, on every repeat. What each file holds now
    # is kept, to be put back if a write fails all the same.
    found = _holder_labels(zarr_root, present, "")
    if aligned:
        found += _holder_labels(aligned_root, present, _OF_THE_COPY)
    if whole and on_session_task_change is not None:
        on_session_task_change()
    result.session_task_updated = whole
    try:
        _write_task(zarr_root, store, present, task_description, task_name, studio_stored, whole, config, result)
        if aligned:
            _update_aligned_copy(
                aligned_root, indices, task_description, task_name, studio_stored, whole, aligned_config
            )
    except Exception as failure:  # noqa: BLE001 -- whatever stops a write, the files written go back
        logger.warning("A task correction stopped at a file it could not write: %s", failure)
        raise _put_back_all(found, "it carries the new task now", "they carry the new task now") from failure

    # The aggregates live on the root group, so a session without one has none to refresh.
    if store is not None:
        try:
            with _metadata_kept(zarr_root):
                refresh_session_egocap_zarr_aggregates(zarr_root)
            result.aggregates_refreshed = True
        except Exception as failure:  # noqa: BLE001 -- the labels are written; the totals are best effort
            logger.warning("The session's totals were not refreshed after a task correction: %s", failure)
            result.aggregates_refreshed = False

    return result


def _write_task(
    zarr_root: Path,
    store: Any | None,
    present: list[str],
    task_description: str,
    task_name: str,
    studio_stored: str,
    whole: bool,
    config: dict[str, Any] | None,
    result: EpisodeTaskUpdateResult,
) -> None:
    """Write a checked task correction onto a session: its root group when it has one, the episodes in
    ``present``, then ``config.yaml``, whose content is ``config``. ``result`` is told what was written."""
    if store is not None:
        with _metadata_kept(zarr_root):
            ensure_dataset_level_seed_fields(store)
            if whole:
                store.attrs["task_description"] = task_description
                if task_name:
                    store.attrs["task_name"] = task_name
            if studio_stored:
                store.attrs["studio"] = studio_stored

    for key in present:
        with _metadata_kept(zarr_root / key):
            group = store[key] if store is not None else zarr.open_group(str(zarr_root / key), mode="r+")
            _relabel_episode(group, task_description, task_name, studio_stored)
        result.updated_episodes.append(key)

    result.config_yaml_updated = _update_session_config_yaml(
        zarr_root,
        task_description=task_description if whole else None,
        task_name=task_name if whole else "",
        studio=studio_stored,
        data=config,
    )


@dataclass
class SessionStudioUpdateResult:
    """Outcome of :func:`update_session_studio`."""

    zarr_root: Path
    #: The label as written: the name given, made a plain segment and spelled as the task library spells it.
    studio_stored: str
    updated_episodes: list[str] = field(default_factory=list)
    config_yaml_updated: bool = False


def stored_studio_name(studio: str) -> str:
    """The label a studio name is stored as: one plain segment, in the task library's spelling when the
    library knows the studio, and in one Unicode form, so that a name typed with a combining accent and the
    same name typed precomposed are one studio. Empty for a name that holds nothing."""
    composed = unicodedata.normalize("NFC", studio)
    return canonicalize_studio_dir_name(sanitize_studio_dir_name(composed), frozenset(TASK_LIBRARY.keys()))


def _finalized_keys(keys: list[str]) -> list[str]:
    """The entries that are finalized episodes, in take order; a pending take is not one."""
    indexed = [(index, key) for key in keys if (index := _episode_index_from_key(key)) is not None]
    return [key for _index, key in sorted(indexed)]


class RelabelError(RuntimeError):
    """A correction of a session's studio or task that was refused or that failed, in a sentence fit for an
    operator: it names files of the session, never a directory. ``left_changed`` names what still carries
    the new label after a failed correction that could not put everything back; it is empty when the
    session says what it said before."""

    def __init__(self, message: str, left_changed: tuple[str, ...] = ()) -> None:
        """``message`` is the sentence, ``left_changed`` the files that could not be put back."""
        super().__init__(message)
        self.left_changed = left_changed


@dataclass
class _Label:
    """One file of a session that carries its labels, as a correction found it."""

    #: What an operator can be told it is: ``episode_3``, ``the session's own label``, ``config.yaml``, each
    #: of the time-aligned copy said to be so.
    name: str
    path: Path
    #: The file's bytes as the relabel found them, which a failed relabel puts back; None for a file that was
    #: not there (a format 2 group that had no attributes yet).
    original: bytes | None
    #: The file's content, and the mapping inside it that holds the label under ``studio``.
    document: dict[str, Any]
    holder: dict[str, Any]
    yaml: bool = False

    def write(self, studio: str) -> None:
        """Replace the file with its content under the new label."""
        self.holder["studio"] = studio
        (_replace_yaml if self.yaml else _replace_json)(self.path, self.document)

    def restore(self) -> None:
        """Put the file back as it was found, byte for byte."""
        if self.original is None:
            self.path.unlink(missing_ok=True)
            _sync_directory(self.path.parent)
        else:
            _replace_file(self.path, self.original)

    def as_found(self) -> bool:
        """Whether the file holds now what it held when the correction found it, read from the disk. A file
        that cannot be read is not known to: it counts as changed."""
        try:
            return self.path.read_bytes() == self.original
        except FileNotFoundError:
            return self.original is None
        except OSError:
            return False


def _unwritable(directory: Path) -> bool:
    """Whether a file in ``directory`` cannot be replaced: replacing one creates and renames an entry there."""
    return not os.access(directory, os.W_OK | os.X_OK)


def _group_label(directory: Path, name: str) -> _Label:
    """The label file of the Zarr group in ``directory``, read and checked to be rewritable;
    :class:`RelabelError` naming ``name`` otherwise."""
    path = _metadata_file(directory)
    current = path.name == "zarr.json"
    try:
        # A format 2 group with no attributes has no such file yet, and holds none.
        original = path.read_bytes() if current or path.is_file() else None
        document = {} if original is None else json.loads(original)
    except (OSError, ValueError, RecursionError) as exc:
        raise RelabelError(f"{name} cannot be read, so nothing was changed") from exc
    # Format 3 keeps a group's attributes under one key of its metadata; format 2 keeps them as the file, beside
    # the file that marks the directory a group.
    holder = document.setdefault("attributes", {}) if current and isinstance(document, dict) else document
    marked = (directory / ".zgroup").is_file() if not current else None
    group = isinstance(document, dict) and (document.get("node_type") == "group" if current else marked)
    if not group or not isinstance(holder, dict):
        raise RelabelError(f"{name} is not a recorded take's metadata, so nothing was changed")
    if _unwritable(directory):
        raise RelabelError(f"{name} cannot be rewritten (its folder is read-only), so nothing was changed")
    return _Label(name, path, original, document, holder)


def _config_label(holder_dir: Path, name: str) -> _Label | None:
    """The label in a session's ``config.yaml``, read and checked to be rewritable; None when the session has
    no such file. :class:`RelabelError` naming ``name`` otherwise."""
    path = holder_dir / "config.yaml"
    try:
        data = _session_config(holder_dir, name)
        original = None if data is None else path.read_bytes()
    except (SessionConfigError, OSError) as exc:
        said = str(exc) if isinstance(exc, SessionConfigError) else f"{name} cannot be read"
        raise RelabelError(f"{said}, so nothing was changed") from exc
    if data is None:
        return None
    if _unwritable(holder_dir):
        raise RelabelError(f"{name} cannot be rewritten (its folder is read-only), so nothing was changed")
    return _Label(name, path, original, data, data.setdefault("meta", {}), yaml=True)


def _holder_labels(holder: Path, present: list[str], said: str) -> list[_Label]:
    """Every file of one holder (the session, or its time-aligned copy) that carries the studio, in the order
    a relabel writes them: the episodes, then the holder's own label, then its ``config.yaml``. ``said`` goes
    before each name, to tell the copy's files from the session's."""
    # A linked episode would lead the write outside the session; the copy may also hold fewer takes.
    episodes = [key for key in present if (holder / key).is_dir() and not (holder / key).is_symlink()]
    labels = [_group_label(holder / key, f"{said}{key}") for key in episodes]
    if _is_zarr_root(holder):
        labels.append(_group_label(holder, f"{said}own label" if said else "the session's own label"))
    config = _config_label(holder, f"{said}config.yaml")
    return labels if config is None else [*labels, config]


@dataclass
class SessionStudioPlan:
    """A studio relabel that has been checked and not yet written: every file it will rewrite was opened,
    read and found rewritable. :meth:`apply` writes it."""

    zarr_root: Path
    #: The label as it will be written.
    studio_stored: str
    #: The finalized episodes it relabels; empty for a session with no recorded take, which it leaves alone.
    episodes: list[str] = field(default_factory=list)
    _labels: list[_Label] = field(default_factory=list)

    def apply(self) -> SessionStudioUpdateResult:
        """Write the label into every file. When a write fails, the files already written are put back and
        :class:`RelabelError` says what was and was not changed: a relabel that fails leaves the session
        with one studio, the one it had."""
        try:
            for label in self._labels:
                label.write(self.studio_stored)
        except Exception as failure:  # noqa: BLE001 -- whatever stops a write, the labels written go back
            logger.warning("A studio relabel stopped at a file it could not write: %s", failure)
            now = self.studio_stored
            raise _put_back_all(self._labels, f"it says {now} now", f"they say {now} now") from failure
        config = any(label.yaml and label.path.parent == self.zarr_root for label in self._labels)
        return SessionStudioUpdateResult(self.zarr_root, self.studio_stored, list(self.episodes), config)


def _put_back_all(labels: list[_Label], one_says: str, several_say: str) -> RelabelError:
    """After a correction failed: put back every file that no longer holds what it held, from the last one
    written to the first, and return the failure that says what the session holds now.

    Both questions are answered by reading the files. A write can raise after its file was replaced, so a
    file counts as written from the moment its write began, whether or not it returned; and a put-back can
    raise after the file is back, so "could not be put back" is said only of a file that still differs.
    ``one_says`` and ``several_say`` are what such files hold now, for one of them and for more.
    """
    stuck = []
    for label in reversed(labels):
        if label.as_found():
            continue
        try:
            label.restore()
        except Exception as failure:  # noqa: BLE001 -- said below, of the file it left changed
            logger.warning("A label could not be put back after a failed correction: %s", failure)
        if not label.as_found():
            stuck.append(label.name)
    if not stuck:
        return RelabelError(
            "the labels could not all be written; those already written were put back, so nothing was changed"
        )
    return RelabelError(
        f"the labels could not all be written, and {', '.join(stuck)} could not be put back: "
        f"{one_says if len(stuck) == 1 else several_say}, and the rest what they said before",
        tuple(stuck),
    )


def plan_session_studio(zarr_root: Path, studio: str) -> SessionStudioPlan:
    """Check a relabel of the studio of a whole recorded session where it lies: on every finalized episode,
    on its root group when it has one, in ``config.yaml``, and the same on the time-aligned copy beside it.

    Nothing is written here. Every file the relabel will rewrite is opened, read and checked to be
    rewritable, and :class:`RelabelError` says which one is not, with nothing changed. A session with no
    finalized episode gives a plan that changes nothing.
    """
    zarr_root = zarr_root.expanduser().resolve()
    stored = stored_studio_name(studio)
    if not stored:
        raise ValueError("a studio correction needs a non-empty studio")
    if not zarr_root.is_dir():
        raise FileNotFoundError(f"not a directory: {zarr_root}")
    present = _finalized_keys(_episode_keys(zarr_root, None))
    plan = SessionStudioPlan(zarr_root, stored)
    # A session that holds no recorded take has no studio to correct, and must not gain metadata from this.
    if not present:
        return plan
    plan.episodes = present
    # The session's own label is written after its episodes', and the copy after the session.
    plan._labels = _holder_labels(zarr_root, present, "")
    aligned_root = zarr_root.with_name(f"{zarr_root.name}_aligned")
    # Opened, never created: a directory that is not an aligned copy must not become one.
    if _is_zarr_root(aligned_root):
        plan._labels += _holder_labels(aligned_root, present, _OF_THE_COPY)
    return plan


def update_session_studio(zarr_root: Path, studio: str) -> SessionStudioUpdateResult:
    """Relabel the studio of a whole recorded session where it lies: on its root group when it has one, on
    every finalized episode, in ``config.yaml`` and on the time-aligned copy beside it.

    Nothing is moved, renamed or created, and no task is touched: the session's folder keeps its name, and
    its episode manifests keep the studio each take was recorded under. A session with no finalized episode
    is left exactly as it was. All or nothing as far as files allow (see :func:`plan_session_studio` and
    :meth:`SessionStudioPlan.apply`).
    """
    return plan_session_studio(zarr_root, studio).apply()
