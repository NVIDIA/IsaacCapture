# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Find the episodes under a path, once, before any process runs.

A scan walks a tree, registers each directory that holds a supported episode layout and does not descend into
it, so an episode's own chunk directories are never searched for episodes. It reads names, sizes, modification
times and small metadata files, and lists every file of each episode it registers; it never decodes video and
never writes. The result is a frozen, sorted list.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .refs import EpisodeRef

#: Suffix of a take still being written. Copied from the native recorder's layout so the SDK never imports it.
PENDING_SUFFIX = ".pending"
#: Group attribute under which the native recorder stamps an episode's identity.
IDENTITY_ATTR = "recording_episode_id"
#: Never episodes and never searched: a take still being written, recorder bookkeeping and staging (dot-prefixed)
#: and the auto-aligner's copies of raw takes, which carry the raw take's identity.
_SKIPPED_SUFFIXES = (PENDING_SUFFIX, "_aligned")
#: Recorded-configuration sidecar, looked for inside an episode directory and then beside it.
SIDECAR_CONFIG = "config.yaml"
#: File that turns a directory into a sharded dataset rather than a plain tree of episodes.
DATASET_MANIFEST = "dataset.json"


#: The scan's episode record is the SDK's reference to one logical episode.
Episode = EpisodeRef


@dataclass
class ScanResult:
    """Everything a scan found, including what it could not read, so an incomplete scan is never silent."""

    episodes: list[Episode] = field(default_factory=list)
    folders_visited: int = 0
    unreadable: list[dict[str, str]] = field(default_factory=list)
    duplicates: list[dict[str, str]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    #: Shard id -> episode ids in manifest order, for a dataset manifest; empty for a plain tree.
    shards: dict[str, list[str]] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        """Whether every part of the requested tree was readable."""
        return not self.unreadable


def _zarr_metadata(path: Path) -> dict[str, Any] | None:
    """The group metadata of a Zarr directory (either on-disk generation), or None if it is not a group."""
    for name in ("zarr.json", ".zgroup"):
        marker = path / name
        try:
            if not marker.is_file():
                continue
            data = json.loads(marker.read_text())
        except (OSError, ValueError):
            # An unreadable directory must reach the walk's own error handling, not abort the scan here.
            return None
        return data if isinstance(data, dict) else None
    return None


def _metadata_error(path: Path) -> str | None:
    """Why a group metadata file that exists could not be read, or None when it is absent or readable."""
    for name in ("zarr.json", ".zgroup"):
        try:
            marker = path / name
            if not marker.is_file():
                continue
            json.loads(marker.read_text())
        except (OSError, ValueError) as exc:
            return f"{name} unreadable: {exc}"
        return None
    return None


def _is_skipped(name: str) -> bool:
    """Whether a directory name is never searched; see ``_SKIPPED_SUFFIXES``."""
    return name.startswith(".") or name.endswith(_SKIPPED_SUFFIXES)


#: Where a LeRobot dataset keeps its metadata.
INFO_PATH = "meta/info.json"


def lerobot_data_files(root: Path, info: dict) -> list[Path]:
    """The episode parquet files ``info['data_path']`` names under ``root``, sorted.

    The template's fields match any value. A template that is absolute, climbs out of ``root`` or is not a string
    names no files: the layout is unsupported, which the reader reports.
    """
    template = info.get("data_path")
    if not isinstance(template, str) or Path(template).is_absolute() or ".." in Path(template).parts:
        return []
    return sorted(p for p in root.glob(re.sub(r"\{[^}]*\}", "*", template)) if p.is_file())


def is_lerobot_episode(path: Path) -> bool:
    """Whether ``path`` is a LeRobot v2.x dataset root.

    Data files are not required here: a root whose layout cannot be read is registered and reported unavailable by
    the reader, rather than silently skipped.
    """
    info = path / INFO_PATH
    try:
        return info.is_file() and str(json.loads(info.read_text()).get("codebase_version", "")).startswith("v2")
    except (OSError, ValueError, AttributeError):
        return False


def is_episode(path: Path) -> bool:
    """Whether path is an episode: a Zarr group with at least one source group that stores capture times."""
    if _zarr_metadata(path) is None:
        return False
    try:
        children = [c for c in path.iterdir() if c.is_dir()]
    except OSError:
        return False
    # A source group is recognised by the timestamp array every recorded stream carries.
    return any((child / name).is_dir() for child in children for name in ("capture_time", "receive_time"))


def _identity(path: Path) -> str | None:
    """The recorder's own identity stamp of an episode, when it has one."""
    meta = _zarr_metadata(path) or {}
    attributes = meta.get("attributes") or {}
    value = attributes.get(IDENTITY_ATTR)
    return value if isinstance(value, str) else None


def source_revision(path: Path) -> str:
    """A fingerprint of every file in an episode: relative name, size and modification time, chunks included.

    It reads no file contents, only directory entries, so it is cheap next to decoding. Editing a sample in a
    chunk changes that file's time (and usually size), so a result cached under the old revision is not reused.
    A tool that rewrites a file and then restores both its size and its modification time would not be noticed.
    """
    digest = hashlib.sha256()
    pending = [path]
    while pending:
        directory = pending.pop()
        for entry in sorted(os.scandir(directory), key=lambda e: e.name):
            if entry.is_dir(follow_symlinks=False):
                pending.append(Path(entry.path))
            elif entry.is_file():
                stat = entry.stat()
                relative = Path(entry.path).relative_to(path).as_posix()
                # surrogateescape: a name with bytes that are not UTF-8 must still hash, not abort the scan.
                digest.update(
                    f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode("utf-8", "surrogateescape")
                )
    # A session-level recorded configuration beside the episode changes what its results mean, so it is part of the
    # revision. The sidecar inside the episode directory was already hashed above.
    sidecar = path.parent / SIDECAR_CONFIG
    if sidecar.is_file():
        stat = sidecar.stat()
        digest.update(f"../{SIDECAR_CONFIG}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:16]


def _episode_id(root: Path, path: Path) -> str:
    """A readable id: the path below the scan root, or the directory name when the root is the episode."""
    relative = path.relative_to(root).as_posix() if path != root else path.name
    return relative or path.name


def safe_name(episode_id: str) -> str:
    """The id as one directory name, made unique by a hash of the original so two ids never collide."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", episode_id).strip("._") or "episode"
    return f"{cleaned[:60]}-{hashlib.sha256(episode_id.encode('utf-8', 'surrogateescape')).hexdigest()[:8]}"


def scan(
    source: Path,
    work_dir: Path | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> ScanResult:
    """Discover the episodes at source: a directory tree, a single episode, or a collection manifest.

    work_dir is skipped wherever it appears so a run never ingests its own output. on_progress is called
    with (folders_visited, episodes_found) as the scan advances.
    """
    result = ScanResult()
    seen: dict[Path, str] = {}  # resolved path -> id already registered, for duplicate references
    skip = work_dir.resolve() if work_dir is not None else None

    def register(
        root: Path,
        path: Path,
        episode_id: str | None = None,
        shard_id: str | None = None,
        reader: str = "native",
    ) -> None:
        """Add one episode, once per real path, and note a second path that claims an identity already seen."""
        real = path.resolve()
        if real in seen:
            result.duplicates.append({"path": str(path), "same_as": seen[real]})
            return
        try:
            episode = Episode(
                episode_id or _episode_id(root, path),
                path,
                source_revision(path),
                reader=reader,
                shard_id=shard_id,
            )
        except OSError as exc:
            result.unreadable.append({"path": str(path), "reason": str(exc)})
            return
        seen[real] = episode.episode_id
        result.episodes.append(episode)
        if on_progress is not None:
            on_progress(result.folders_visited, len(result.episodes))

    manifest = source / DATASET_MANIFEST if source.is_dir() else source
    if manifest.name == DATASET_MANIFEST and manifest.is_file():
        _scan_dataset_manifest(manifest, result, register)
    elif source.is_file():
        _scan_manifest(source, result, register)
    elif source.is_dir():
        _walk(source, source, skip, result, register, on_progress)
    else:
        result.unreadable.append({"path": str(source), "reason": "path does not exist"})
    # A dataset's shards keep manifest order (the SDK freezes it); a plain tree is sorted by id.
    if not result.shards:
        result.episodes.sort(key=lambda e: e.episode_id)
    _flag_conflicts(result)
    return result


def _walk(
    root: Path,
    directory: Path,
    skip: Path | None,
    result: ScanResult,
    register: Callable[..., None],
    on_progress: Callable[[int, int], None] | None,
) -> None:
    """Visit directory: register it if it is an episode, otherwise descend into its subdirectories."""
    if skip is not None and directory.resolve() == skip:
        return
    result.folders_visited += 1
    if on_progress is not None:
        on_progress(result.folders_visited, len(result.episodes))
    if is_lerobot_episode(directory):
        register(root, directory, reader="lerobot")
        return
    if is_episode(directory):
        # An episode owns its subdirectories; descending would visit every chunk directory.
        register(root, directory)
        return
    if (reason := _metadata_error(directory)) is not None:
        # Unreadable metadata is not "no episode here": record it so the scan is not reported complete.
        result.unreadable.append({"path": str(directory), "reason": reason})
        return
    try:
        children = sorted(c for c in directory.iterdir() if c.is_dir())
    except OSError as exc:
        # An unreadable folder is recorded, and the scan carries on with its siblings.
        result.unreadable.append({"path": str(directory), "reason": str(exc)})
        return
    for child in children:
        if _is_skipped(child.name):
            continue
        _walk(root, child, skip, result, register, on_progress)


def _scan_manifest(manifest: Path, result: ScanResult, register: Callable[..., None]) -> None:
    """Register the explicit roots listed by a collection manifest, validating each one.

    The manifest is a JSON list (or an object with an episodes list) of paths or of objects with a source
    path and an optional id.
    """
    try:
        data = json.loads(manifest.read_text())
    except (OSError, ValueError) as exc:
        result.unreadable.append({"path": str(manifest), "reason": f"collection manifest unreadable: {exc}"})
        return
    entries = data.get("episodes") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        result.unreadable.append({"path": str(manifest), "reason": "collection manifest has no episode list"})
        return
    for entry in entries:
        raw = entry.get("source") if isinstance(entry, dict) else entry
        episode_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(raw, str):
            result.unreadable.append({"path": str(manifest), "reason": f"entry without a source path: {entry!r}"})
            continue
        path = Path(raw)
        if not path.is_absolute():
            path = (
                manifest.parent / path
            )  # relative entries are relative to the manifest, not the working directory
        result.folders_visited += 1
        if not is_episode(path):
            result.unreadable.append({"path": raw, "reason": "not a supported episode layout"})
            continue
        register(path.parent, path, episode_id if isinstance(episode_id, str) else None)


def _scan_dataset_manifest(manifest: Path, result: ScanResult, register: Callable[..., None]) -> None:
    """Register the episodes of a dataset manifest: ``{"shards": {shard_id: [episode path, ...]}}``.

    Each path is an episode directory, relative to the manifest. An episode's id is its path below the manifest's
    directory, and it carries its shard id, so a shard-local reference is never mistaken for a global one. A known
    shard with no episodes is kept (it selects an empty list).
    """
    try:
        data = json.loads(manifest.read_text())
        shards = data["shards"]
        if not isinstance(shards, dict):
            raise TypeError("shards must be an object")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result.unreadable.append({"path": str(manifest), "reason": f"dataset manifest unreadable: {exc}"})
        return
    root = manifest.parent
    for shard_id, entries in shards.items():
        if not isinstance(entries, list):
            result.unreadable.append(
                {"path": f"{manifest}#shards/{shard_id}", "reason": "a shard must be a list of episode paths"}
            )
            continue
        result.shards[str(shard_id)] = []
        for raw in entries:
            path = root / str(raw)
            result.folders_visited += 1
            if not is_episode(path):
                result.unreadable.append({"path": str(raw), "reason": "not a supported episode layout"})
                continue
            before = len(result.episodes)
            register(root, path, shard_id=str(shard_id))
            if len(result.episodes) > before:
                result.shards[str(shard_id)].append(result.episodes[-1].episode_id)


def _flag_conflicts(result: ScanResult) -> None:
    """Flag recorder identities claimed by more than one episode path; both stay in the list."""
    by_identity: dict[str, list[str]] = {}
    paths: dict[str, list[str]] = {}
    for episode in result.episodes:
        paths.setdefault(episode.episode_id, []).append(str(episode.path))
        identity = _identity(episode.path)
        if identity is not None:
            by_identity.setdefault(identity, []).append(episode.episode_id)
    result.conflicts = [
        {"identity": identity, "episodes": ids, "paths": [p for i in ids for p in paths[i]]}
        for identity, ids in sorted(by_identity.items())
        if len(ids) > 1
    ]
    # Episode ids must also be unique among themselves, whatever the recorder stamped.
    result.conflicts += [{"episode_id": i, "paths": p} for i, p in sorted(paths.items()) if len(p) > 1]
