# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read finalized native takes: Zarr groups, MP4s and the session files beside them, read-only."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
import zarr

logger = logging.getLogger("isaaccapture.egocap_to_human1m.native")

_EPISODE = re.compile(r"^episode_\d+$")
#: Attributes of a session's own Zarr group (the routed group), which a take's group does not carry.
_SESSION_ATTRS = ("num_episodes", "episode_lengths", "recording_route_id")


def discover(source: str | Path | Sequence[str | Path]) -> list[Path]:
    """The take directories named by ``source``: one take, a session, an archive of sessions, or a list of takes.

    A session is told from a take by its own group attributes or by the ``episode_N`` takes it holds, so a take
    may have any name. Pending takes, quarantined takes and bookkeeping directories are never returned; an empty
    session yields no takes."""
    if isinstance(source, (str, Path)):
        root = Path(source)
        if not root.is_dir():
            raise FileNotFoundError(f"source {root} is not a directory")
        if _is_take(root):
            return [root]
        found = [
            p
            for p in root.rglob("episode_*")
            if p.is_dir() and _EPISODE.match(p.name) and _is_take(p) and "_quarantine" not in p.parts
        ]
        return sorted(found, key=lambda p: (str(p.parent), int(p.name.split("_")[1])))
    takes = [Path(p) for p in source]
    missing = [str(p) for p in takes if not _is_take(p)]
    if missing:
        raise FileNotFoundError(f"not finalized takes: {missing}")
    return takes


def _is_session(path: Path) -> bool:
    """A routed session group: it records how many episodes it holds, or it holds ``episode_N`` takes."""
    if not path.is_dir():
        return False
    attrs = (load_json(path / "zarr.json") or {}).get("attributes")
    if isinstance(attrs, dict) and any(k in attrs for k in _SESSION_ATTRS):
        return True
    return any(
        p.is_dir() and _EPISODE.match(p.name) and not p.name.endswith(".pending") and (p / "zarr.json").is_file()
        for p in path.iterdir()
    )


def _is_take(path: Path) -> bool:
    return (
        path.is_dir()
        and ((path / "zarr.json").is_file() or (path / ".zgroup").is_file())
        and not path.name.endswith(".pending")
        and "_quarantine" not in path.parts
        and not _is_session(path)
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(take_dir: Path) -> tuple[dict[str, str], str]:
    """Per-file hashes of the MP4s and JSON files, and one digest over every file of the take."""
    named: dict[str, str] = {}
    tree = hashlib.sha256()
    for path in sorted(p for p in take_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(take_dir).as_posix()
        digest = sha256_file(path)
        tree.update(f"{rel}\0{digest}\n".encode())
        if path.suffix in (".mp4", ".json"):
            named[rel] = digest
    return named, tree.hexdigest()


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain a mapping")
    return data


class UnsupportedFormat(ValueError):
    """The take is not a Zarr v3 group, the only native format this converter reads."""


class Take:
    """One finalized native take opened read-only."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if (self.path / ".zgroup").exists() or not (self.path / "zarr.json").is_file():
            raise UnsupportedFormat(f"{self.path} is not a Zarr v3 group; only native Zarr v3 takes are read")
        self.session_reads: dict[str, str] = {}
        with warnings.catch_warnings():
            # The MP4s sit beside the Zarr metadata, which zarr reports as unrecognized objects.
            warnings.simplefilter("ignore")
            self.group = zarr.open_group(str(self.path), mode="r")
        self.attrs: dict[str, Any] = dict(self.group.attrs)
        self.session = self.path.parent
        self.groups = sorted(k for k, _ in self.group.groups())
        self.mp4 = sorted(p.stem for p in self.path.glob("*.mp4"))
        self.cameras = [n for n in self.groups if n in self.mp4]
        self.numeric = [n for n in self.groups if n not in self.cameras]

    @property
    def aligned(self) -> bool:
        """An aligned copy is a derived take; the converter reads raw takes only."""
        return "index_source" in self.attrs or "valid_indices" in self.group

    @property
    def quarantined(self) -> bool:
        return bool(self.attrs.get("quarantined") or self.attrs.get("bad_episode"))

    @property
    def mock(self) -> bool:
        """True when the recording says some of its data came from a mock (synthetic) device."""
        return self.attrs.get("synthetic_capture") is True

    def episode_id(self) -> str | None:
        """The recorded episode ID, or None. The ID a delivery uses is resolved in ``prepare.resolve_episode_id``."""
        recorded = self.attrs.get("recording_episode_id")
        return recorded if isinstance(recorded, str) and recorded else None

    def array(self, source: str, name: str) -> np.ndarray:
        return np.asarray(self.group[source][name][...])

    def shape(self, source: str, name: str) -> tuple[int, ...]:
        return tuple(self.group[source][name].shape)

    def endpoints(self, source: str, name: str) -> tuple[float, float]:
        """The first and last stored values of a non-empty one-dimensional array, read without loading the rest."""
        array = self.group[source][name]
        return float(array[0]), float(array[array.shape[0] - 1])

    def has(self, source: str, name: str) -> bool:
        return source in self.group and name in self.group[source]

    def video_path(self, camera: str) -> Path:
        return self.path / f"{camera}.mp4"

    def session_yaml(self, name: str) -> dict[str, Any] | None:
        """A session YAML file as a mapping (hashed into the reads), or None when absent or unreadable."""
        path = self.session / name
        if not path.is_file():
            return None
        try:
            data = load_yaml(path)
        except (OSError, ValueError):
            return None
        self.session_reads[str(path)] = sha256_file(path)
        return data if isinstance(data, dict) else None

    def session_has(self, name: str) -> bool:
        """Whether a session file of this name exists, readable or not."""
        return any((folder / name).exists() for folder in (self.session, self.session.parent))

    def session_json(self, name: str) -> dict[str, Any] | None:
        """A session file, recording its hash so a report can name every external input that was read."""
        unreadable: Path | None = None
        for folder in (self.session, self.session.parent):
            path = folder / name
            data = load_json(path)
            if data is not None:
                if unreadable is not None:
                    logger.warning("%s is unreadable; using %s instead", unreadable, path)
                self.session_reads[str(path)] = sha256_file(path)
                return data
            if unreadable is None and path.exists():
                unreadable = path
        return None

    def timing(self) -> dict[str, Any]:
        """``timing.event_time`` of the take: per source, whether its saved time is a qualified event time."""
        timing = self.attrs.get("timing")
        entries = timing.get("event_time") if isinstance(timing, dict) else None
        return entries if isinstance(entries, dict) else {}

    def qualified(self, source: str) -> bool:
        """Only a literal True counts; an absent attribute, entry or key is unqualified."""
        entry = self.timing().get(source)
        return isinstance(entry, dict) and entry.get("qualified") is True

    def continuity(self) -> dict[str, Any] | None:
        """The per-source continuity evidence stored in the session's episode manifest, or None if absent.

        The manifest is found by the recorded episode ID, because the routed slot is not the recording index."""
        recorded = self.attrs.get("recording_episode_id")
        for path in sorted((self.session / ".recording").glob("episode_*.json")):
            data = load_json(path)
            if data is not None and recorded is not None and data.get("episode_id") == recorded:
                self.session_reads[str(path)] = sha256_file(path)
                found = data.get("continuity")
                return found if isinstance(found, dict) else None
        return None

    def rows(self, source: str) -> int:
        if not self.has(source, "capture_time"):
            return 0
        shape = self.group[source]["capture_time"].shape
        return int(shape[0]) if len(shape) == 1 else 0
