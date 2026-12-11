# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-gate preparation: the step that turns an episode into what a gate's criteria read.

The lifecycle is resolve configuration, prepare the episode once, run the member checks, apply the gate rule. A
gate that reads the native episode uses the pass-through processor and prepares nothing. A transforming processor
writes a derived product into a directory this module publishes atomically under an identity that covers the
processor, its effective settings, the contents of every asset it references and the episode revision. Scoring
thresholds are not part of that identity, so changing one reuses the prepared product.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ValidationError
from .readers import reader_for
from .refs import EpisodeRef
from .storage import entry_intact, file_digest, file_entry, key_lock, write_json_durably

MANIFEST = "prepared.json"
#: Subdirectory of a product that belongs to the processor; bookkeeping files live beside it, never inside.
PRODUCT = "product"


@dataclass(frozen=True)
class PrepareRequest:
    """What a processor receives: the episode and its settings, with file references resolved to paths."""

    episode: EpisodeRef
    settings: Mapping[str, Any]


class Processor:
    """A registered preparation. Subclasses set ``id`` and ``version`` and implement ``build`` and ``load``.

    ``version`` identifies the processor's behaviour; change it whenever the product would differ. Settings keys
    named in ``path_settings`` hold file references, resolved against the declaring file.
    """

    id: str = ""
    version: str = "1"
    path_settings: tuple[str, ...] = ()
    #: True only for the processor that hands the native episode to the criteria unchanged.
    passthrough: bool = False

    def parse(self, settings: Mapping[str, Any]) -> dict[str, Any]:
        """The effective settings, defaults applied. Raise ``ValidationError`` for anything not valid."""
        if settings:
            raise ValidationError(f"processor {self.id!r} takes no settings, got: {', '.join(sorted(settings))}")
        return {}

    def assets(self, settings: Mapping[str, Any]) -> list[Path]:
        """Every file the processor reads, including files its own files reference (resolved settings in)."""
        return [Path(settings[key]) for key in self.path_settings if settings.get(key) is not None]

    def episode_dependencies(self, request: PrepareRequest) -> Mapping[str, str]:
        """Digests of per-episode inputs that live outside the episode directory, by name.

        The episode revision covers the episode and its session configuration sidecar only. A processor that
        reads anything else for this episode (a calibration beside the session, say) returns its content digests
        here, and they become part of the product's identity. The default is none.
        """
        return {}

    def build(self, request: PrepareRequest, output_dir: Path) -> Mapping[str, Any]:
        """Write the derived product into ``output_dir``, a directory the processor owns outright, and return
        JSON-serializable evidence about it.

        Raise ``EvidenceUnavailable`` when the episode lacks a source the processor needs. Any other exception
        is an execution error.
        """
        raise NotImplementedError

    def load(self, request: PrepareRequest, directory: Path, evidence: Mapping[str, Any]) -> Any:
        """The object the gate's criteria receive, rebuilt from the product directory and its evidence."""
        raise NotImplementedError


class PassThrough(Processor):
    """The native episode, unchanged."""

    id = "passthrough"
    passthrough = True


PASSTHROUGH = PassThrough()


def _digest(data: Any) -> str:
    """SHA-256 of canonical JSON."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Preparation:
    """One gate's resolved, transforming preprocessing.

    ``settings`` hold file references as logical paths under ``root``; ``assets`` maps each logical path the
    processor reads to its content digest, and ``digest`` is the identity of processor, settings and assets.
    """

    gate_id: str
    processor: Processor
    settings: Mapping[str, Any]
    root: Path
    assets: Mapping[str, str]
    digest: str

    def request(self, ref: EpisodeRef) -> PrepareRequest:
        """The processor's request for one episode, file references resolved under the root."""
        resolved = dict(self.settings)
        for key in self.processor.path_settings:
            if resolved.get(key) is not None:
                resolved[key] = str(self.root / resolved[key])
        return PrepareRequest(ref, resolved)

    def identity(self, ref: EpisodeRef) -> str:
        """The key of this gate's product for one episode revision."""
        dependencies = dict(sorted(self.processor.episode_dependencies(self.request(ref)).items()))
        return _digest(
            {
                "preparation": self.digest,
                "episode": ref.episode_id,
                "revision": ref.revision,
                "reader": [ref.reader, reader_for(ref).revision],
                "dependencies": dependencies,
            }
        )[:20]

    def verify_assets(self) -> None:
        """Raise ``ValidationError`` unless every asset is still present with the content that was pinned."""
        for logical, digest in sorted(self.assets.items()):
            path = self.root / logical
            try:
                actual = file_digest(path)
            except OSError as exc:
                raise ValidationError(f"gate {self.gate_id}: asset {logical} cannot be read: {exc}") from exc
            if actual != digest:
                raise ValidationError(
                    f"gate {self.gate_id}: asset {logical} changed since the configuration was read"
                )

    def build(self, ref: EpisodeRef, output_dir: Path, identity: str | None = None) -> Mapping[str, Any]:
        """Run the processor into ``output_dir`` and fail if its inputs changed while it ran.

        ``identity`` is what the product will be filed under, hashed before the build; it defaults to the
        identity as of now. The assets and the identity are checked again afterwards, and a mismatch raises
        ``ValidationError`` so nothing is published. This is detection, not a snapshot: the batch runner applies
        the same rule to its own job keys (``batch_processing.planner.job_source``).
        """
        pinned = identity if identity is not None else self.identity(ref)
        self.verify_assets()
        product = output_dir / PRODUCT
        product.mkdir(parents=True, exist_ok=True)
        evidence = self.processor.build(self.request(ref), product)
        self.verify_assets()
        if self.identity(ref) != pinned:
            raise ValidationError(
                f"gate {self.gate_id}: an input of episode {ref.episode_id} changed while it was being prepared"
            )
        return evidence

    def load(self, ref: EpisodeRef, directory: Path, evidence: Mapping[str, Any]) -> Any:
        """The criteria-facing object for a published product, after confirming the pinned assets are unchanged."""
        self.verify_assets()
        return self.processor.load(self.request(ref), directory / PRODUCT, evidence)


class PreparationCache:
    """Published preparations, keyed by identity; concurrent callers build a product once.

    A product is staged beside the cache, written with a manifest listing every file's size and digest, and
    published with one rename under a per-key lock. A directory without a valid manifest is never a result, so a
    failed or interrupted build leaves nothing to reuse and the next caller builds again.
    """

    def __init__(self, root: Path | None = None) -> None:
        """Keep products under ``root``, or in a private temporary directory removed with the cache."""
        self._configured = None if root is None else Path(root)
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        self._verified: set[tuple[str, int, int, str]] = set()
        self._root_lock = threading.Lock()

    @property
    def root(self) -> Path:
        """Where products are kept; a private temporary directory is created on first use, not before."""
        if self._configured is None:
            with self._root_lock:
                if self._temporary is None:
                    self._temporary = tempfile.TemporaryDirectory(prefix="dq-preparation-")
            return Path(self._temporary.name)
        return self._configured

    def get(self, preparation: Preparation, ref: EpisodeRef) -> Any:
        """The criteria-facing object for ``ref``, building and publishing the product if it is missing."""
        identity = preparation.identity(ref)
        directory = self.root / preparation.gate_id / _safe(ref.episode_id) / identity
        manifest = self._read(directory, identity)
        if manifest is None:
            with self._lock(identity):
                manifest = self._read(directory, identity)
                if manifest is None:
                    manifest = self._build(preparation, ref, identity, directory)
        return preparation.load(ref, directory, manifest["evidence"])

    def _build(self, preparation: Preparation, ref: EpisodeRef, identity: str, directory: Path) -> dict[str, Any]:
        """Build into staging and publish; called with the key's lock held."""
        staged = self.root / "staging" / uuid.uuid4().hex
        staged.mkdir(parents=True)
        try:
            evidence = dict(preparation.build(ref, staged, identity))
            files = [file_entry(staged, p) for p in sorted(staged.rglob("*")) if p.is_file()]
            manifest = {
                "identity": identity,
                "gate": preparation.gate_id,
                "processor": {"id": preparation.processor.id, "version": preparation.processor.version},
                "episode_id": ref.episode_id,
                "evidence": evidence,
                "files": files,
            }
            write_json_durably(staged / MANIFEST, manifest)
            directory.parent.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(directory, ignore_errors=True)
            os.rename(staged, directory)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)
            raise
        return manifest

    def _read(self, directory: Path, identity: str) -> dict[str, Any] | None:
        """The manifest of a complete, uncorrupted product, or None."""
        try:
            manifest = json.loads((directory / MANIFEST).read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(manifest, dict) or manifest.get("identity") != identity:
            return None
        files = manifest.get("files")
        if not isinstance(manifest.get("evidence"), dict) or not isinstance(files, list):
            return None
        if not all(entry_intact(directory, f, self._verified) for f in files):
            return None
        return manifest

    def _lock(self, identity: str):
        """An exclusive cross-process lock for one product."""
        return key_lock(self.root / "locks", identity)


def _safe(name: str) -> str:
    """A directory name for an episode id."""
    from .discovery import safe_name

    return safe_name(name)
