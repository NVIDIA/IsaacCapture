# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark configuration by gate.

A benchmark directory holds ``profile.json`` (schema version and benchmark identity) and one
``gates/<gate-id>.json`` per enabled gate. A gate file owns everything configurable about its gate: settings,
minimum levels, preprocessing and references to asset files. A file reference resolves against the file that
declares it and must stay inside the
benchmark directory, so a bundle can be moved intact. The legacy single-file ``Profile`` still loads; it applies to
every gate and keeps its whole-profile digest.

Each gate has a configuration digest over its effective settings, the versions of its rule and members, and the
contents of every asset it references. Results and cached products are keyed by that digest, so editing one gate's
file leaves other gates' results reusable.
"""

from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import shutil
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ValidationError
from .preparation import PASSTHROUGH, Preparation, Processor, file_digest
from .profile import Profile

PROFILE_FILE = "profile.json"
GATES_DIR = "gates"
SCHEMA_VERSION = 2
GATE_SCHEMA_VERSION = 1
#: Keys every gate file may carry besides its own settings.
_COMMON_KEYS = ("schema_version", "preprocessing", "minimum_levels")


def _no_settings(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The parser of a gate with nothing to configure."""
    if raw:
        raise ValidationError(f"unknown settings: {', '.join(sorted(raw))}")
    return {}


@dataclass(frozen=True)
class GateSettings:
    """What a gate registers so its file can be validated.

    ``parse`` turns the gate's own keys into effective settings (defaults applied) or raises ``ValidationError``
    naming the field. ``path_settings`` name keys holding file references. ``processors`` are the preparations the
    gate's file may select; ``profile_fields`` maps effective settings onto the ``Profile`` fields the gate's
    criteria read.
    """

    parse: Callable[[Mapping[str, Any]], dict[str, Any]] = _no_settings
    path_settings: tuple[str, ...] = ()
    processors: tuple[Processor, ...] = (PASSTHROUGH,)
    profile_fields: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None


#: gate id -> how its file is validated. Filled by ``register_gate_settings``.
GATE_SETTINGS: dict[str, GateSettings] = {}


def register_gate_settings(gate_id: str, settings: GateSettings) -> None:
    """Declare how a gate's configuration file is validated. Duplicate ids are refused."""
    if gate_id in GATE_SETTINGS:
        raise ValueError(f"settings for gate {gate_id!r} are already registered")
    GATE_SETTINGS[gate_id] = settings


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)


def _sha(data: Any) -> str:
    return hashlib.sha256(_canonical(data).encode()).hexdigest()


def _owner(criterion_id: str) -> str | None:
    """The first registered gate that has ``criterion_id`` as a member."""
    from .gates import GATES

    return next((g for g, (d, _) in GATES.items() if criterion_id in d.members), None)


def criterion_owner(criterion_id: str) -> str | None:
    """The gate whose configuration a criterion is measured under, or None for a criterion in no gate."""
    return _owner(criterion_id)


@dataclass(frozen=True)
class GateConfig:
    """One gate's resolved configuration. File references are logical paths under the benchmark directory."""

    gate_id: str
    settings: Mapping[str, Any]
    minimum_levels: Mapping[str, int]
    processor: str
    preprocessing: Mapping[str, Any]
    #: Logical path -> content digest of every file the gate references, transitively.
    assets: Mapping[str, str]
    #: The subset of ``assets`` the processor reads; scoring-only files are excluded.
    preprocessing_assets: tuple[str, ...]
    digest: str
    preprocessing_digest: str
    source: str | None = None

    def to_json(self) -> dict[str, Any]:
        """The frozen form stored in a run manifest."""
        return {
            "gate_id": self.gate_id,
            "settings": dict(self.settings),
            "minimum_levels": dict(self.minimum_levels),
            "processor": self.processor,
            "preprocessing": dict(self.preprocessing),
            "assets": dict(self.assets),
            "preprocessing_assets": list(self.preprocessing_assets),
            "digest": self.digest,
            "source": self.source,
        }


def _fail(where: str, message: str) -> ValidationError:
    return ValidationError(f"{where}: {message}")


def _logical(value: Any, base: Path, root: Path | None, where: str) -> str:
    """A file reference as a path relative to the benchmark directory; it must exist inside it."""
    if not isinstance(value, str) or not value:
        raise _fail(where, "must be a file path")
    if root is None:
        raise _fail(where, "file references need a base directory; load the configuration from a directory")
    target = (base / value).resolve()
    if not target.is_relative_to(root.resolve()):
        raise _fail(where, f"{value!r} resolves outside the benchmark directory")
    if not target.is_file():
        raise _fail(where, f"{value!r} does not exist")
    return target.relative_to(root.resolve()).as_posix()


def _resolve_paths(
    raw: Mapping[str, Any], keys: tuple[str, ...], base: Path, root: Path | None, where: str
) -> dict[str, Any]:
    """``raw`` with each named file reference replaced by its logical path."""
    resolved = dict(raw)
    for key in keys:
        if resolved.get(key) is not None:
            resolved[key] = _logical(resolved[key], base, root, f"{where}: {key}")
    return resolved


def _parse_gate(
    gate_id: str, raw: Any, base: Path, root: Path | None, where: str, source: str | None
) -> GateConfig:
    """Validate one gate's configuration object and resolve its assets."""
    from .criteria import CRITERIA
    from .gates import GATES

    if gate_id not in GATES:
        raise _fail(where, f"unknown gate {gate_id!r}; known: {', '.join(sorted(GATES))}")
    if not isinstance(raw, Mapping):
        raise _fail(where, "a gate configuration must be a JSON object")
    if raw.get("schema_version") != GATE_SCHEMA_VERSION:
        raise _fail(where, f"schema_version must be {GATE_SCHEMA_VERSION}")
    spec = GATE_SETTINGS.get(gate_id, GateSettings())
    own = {k: v for k, v in raw.items() if k not in _COMMON_KEYS}
    own = _resolve_paths(own, spec.path_settings, base, root, where)
    try:
        settings = spec.parse(own)
    except ValidationError as exc:
        raise _fail(where, str(exc)) from exc
    assets = {settings[k]: None for k in spec.path_settings if settings.get(k) is not None}

    preprocessing = raw.get("preprocessing")
    if preprocessing is None:
        preprocessing = {}
    if not isinstance(preprocessing, Mapping):
        raise _fail(where, "preprocessing must be an object")
    processors = {p.id: p for p in spec.processors}
    name = preprocessing.get("processor", PASSTHROUGH.id)
    if not isinstance(name, str):
        raise _fail(where, "preprocessing.processor must be a string")
    if name not in processors:
        raise _fail(where, f"preprocessing.processor {name!r} is not supported; use one of {sorted(processors)}")
    processor = processors[name]
    options = _resolve_paths(
        {k: v for k, v in preprocessing.items() if k != "processor"},
        processor.path_settings,
        base,
        root,
        f"{where}: preprocessing",
    )
    try:
        effective = processor.parse(options)
    except ValidationError as exc:
        raise _fail(where, f"preprocessing: {exc}") from exc
    used: dict[str, None] = {}
    if root is not None:
        resolved = {
            k: (str(root / v) if k in processor.path_settings and v is not None else v)
            for k, v in effective.items()
        }
        for path in processor.assets(resolved):
            used[_logical(str(path), root, root, f"{where}: preprocessing asset")] = None
    elif any(effective.get(k) is not None for k in processor.path_settings):
        raise _fail(where, "file references need a base directory; load the configuration from a directory")
    assets.update(used)

    levels = raw.get("minimum_levels", {})
    if levels is None:
        levels = {}
    if not isinstance(levels, Mapping):
        raise _fail(where, "minimum_levels must be an object of criterion id to a non-negative integer")
    members = GATES[gate_id][0].members
    for criterion_id, level in levels.items():
        if criterion_id not in members:
            raise _fail(where, f"minimum_levels names {criterion_id!r}, which is not a member of gate {gate_id!r}")
        if (
            not isinstance(level, int)
            or isinstance(level, bool)
            or not 0 <= level <= CRITERIA[criterion_id][0].max_level
        ):
            top = CRITERIA[criterion_id][0].max_level
            raise _fail(where, f"minimum_levels: {criterion_id} must be an integer from 0 to {top}")

    hashed: dict[str, str] = {}
    for logical in assets:
        try:
            hashed[logical] = file_digest((root or base) / logical)
        except OSError as exc:
            raise _fail(where, f"asset {logical} cannot be read: {exc}") from exc
    return _finish(gate_id, settings, dict(levels), processor, effective, hashed, tuple(used), source)


def _finish(
    gate_id: str,
    settings: Mapping[str, Any],
    levels: Mapping[str, int],
    processor: Processor,
    preprocessing: Mapping[str, Any],
    assets: Mapping[str, str],
    preprocessing_assets: tuple[str, ...],
    source: str | None,
) -> GateConfig:
    """Compute the digests of a validated gate configuration."""
    from .gates import GATES

    descriptor = GATES[gate_id][0]
    pre_identity = {
        "processor": [processor.id, processor.version],
        "settings": dict(sorted(preprocessing.items())),
        "assets": {a: assets[a] for a in sorted(preprocessing_assets)},
    }
    digest = _sha(
        {
            "identity": "gate-configuration/1",
            "gate": [descriptor.id, descriptor.version, descriptor.gate_rule_id, descriptor.gate_rule_version],
            "members": dict(sorted(descriptor.members.items())),
            "settings": dict(sorted(settings.items())),
            "minimum_levels": dict(sorted(levels.items())),
            "preprocessing": pre_identity,
            "assets": dict(sorted(assets.items())),
        }
    )
    return GateConfig(
        gate_id,
        dict(settings),
        dict(levels),
        processor.id,
        dict(preprocessing),
        dict(assets),
        tuple(preprocessing_assets),
        digest,
        _sha({"identity": "preparation/1", **pre_identity}),
        source,
    )


@dataclass(frozen=True)
class Configuration:
    """The resolved benchmark: its identity and the configuration of each enabled gate.

    ``root`` is the directory logical asset paths resolve under. A configuration built from a legacy ``Profile``
    has ``legacy`` set and applies that profile, unchanged, to every gate.
    """

    profile_id: str
    gates: Mapping[str, GateConfig] = field(default_factory=dict)
    root: Path | None = None
    legacy: Profile | None = None

    @classmethod
    def from_profile(cls, profile: Profile) -> Configuration:
        """A legacy profile as a configuration: one profile for every gate, with its whole-profile digest."""
        profile.validate()
        return cls(profile.profile_id, {}, None, profile)

    @classmethod
    def from_json(
        cls, profile: Mapping[str, Any], gates: Mapping[str, Any] | None = None, base_dir: Path | None = None
    ) -> Configuration:
        """Build a configuration from ``profile.json``'s content and each gate file's content, keyed by gate id.

        ``base_dir`` is where file references resolve; it is required when any gate references a file.
        """
        root = base_dir.resolve() if base_dir is not None else None
        return cls._build(profile, gates or {}, root, {})

    @classmethod
    def load(cls, path: Path | str) -> Configuration:
        """Read a benchmark directory, or its ``profile.json``, and every ``gates/*.json`` beside it."""
        target = Path(path)
        file = target / PROFILE_FILE if target.is_dir() else target
        root = file.parent.resolve()
        profile = _read_json(file)
        gates, sources = {}, {}
        directory = root / GATES_DIR
        for gate_file in sorted(directory.glob("*.json")) if directory.is_dir() else []:
            gates[gate_file.stem] = _read_json(gate_file)
            sources[gate_file.stem] = str(gate_file)
        return cls._build(profile, gates, root, sources)

    @classmethod
    def _build(
        cls, profile: Any, gates: Mapping[str, Any], root: Path | None, sources: Mapping[str, str]
    ) -> Configuration:
        """Validate the benchmark identity and each gate file."""
        where = str(root / PROFILE_FILE) if root is not None else PROFILE_FILE
        if not isinstance(profile, Mapping):
            raise _fail(where, "a profile must be a JSON object")
        unknown = sorted(set(profile) - {"schema_version", "profile_id"})
        if unknown:
            raise _fail(where, f"unknown fields: {', '.join(unknown)}")
        if profile.get("schema_version") != SCHEMA_VERSION:
            raise _fail(where, f"schema_version must be {SCHEMA_VERSION}")
        profile_id = profile.get("profile_id")
        if not isinstance(profile_id, str) or not profile_id:
            raise _fail(where, "profile_id must be a non-empty string")
        configured = {}
        for gate_id, raw in gates.items():
            source = sources.get(gate_id)
            label = source or f"{GATES_DIR}/{gate_id}.json"
            base = Path(source).parent if source else (root or Path())
            configured[gate_id] = _parse_gate(gate_id, raw, base, root, label, source)
        return cls(profile_id, configured, root)

    def configures(self, gate_id: str | None) -> bool:
        """Whether the benchmark enables ``gate_id``; a legacy profile enables every gate."""
        return gate_id is None or self.legacy is not None or gate_id in self.gates

    @property
    def digest(self) -> str:
        """The identity of the whole benchmark snapshot."""
        if self.legacy is not None:
            return self.legacy.digest
        return _sha(
            {
                "identity": "benchmark/1",
                "profile_id": self.profile_id,
                "gates": {g: c.digest for g, c in sorted(self.gates.items())},
            }
        )[:12]

    @property
    def base_profile(self) -> Profile:
        """The profile for criteria that belong to no gate."""
        if self.legacy is not None:
            return self.legacy
        return Profile(profile_id=self.profile_id, gate_digest=self.digest)

    def profile_for(self, gate_id: str | None) -> Profile:
        """The profile view a gate and its member criteria are judged against.

        For a legacy profile that is the profile itself. Otherwise the view's digest is the gate's configuration
        digest, so its results stay valid until that gate's own file or assets change.
        """
        if self.legacy is not None or gate_id is None:
            return self.base_profile
        config = self.gates.get(gate_id)
        if config is None:
            return self.base_profile
        spec = GATE_SETTINGS.get(gate_id, GateSettings())
        fields = spec.profile_fields(config.settings) if spec.profile_fields else {}
        return Profile(
            profile_id=self.profile_id,
            minimum_levels=dict(config.minimum_levels),
            config=dict(config.settings),
            gate_digest=_sha({"gate": config.digest, "profile": self.profile_id})[:20],
            **fields,
        )

    def preparation_for(self, gate_id: str | None) -> Preparation | None:
        """The gate's transforming preprocessing, or None when it reads the native episode."""
        config = self.gates.get(gate_id) if gate_id else None
        if config is None or config.processor == PASSTHROUGH.id:
            return None
        spec = GATE_SETTINGS.get(gate_id, GateSettings())
        processor = next(p for p in spec.processors if p.id == config.processor)
        assets = {a: config.assets[a] for a in config.preprocessing_assets}
        return Preparation(
            gate_id, processor, config.preprocessing, self.root or Path(), assets, config.preprocessing_digest
        )

    def to_snapshot(self) -> dict[str, Any]:
        """The frozen form a run stores, so a resume never reads the live files."""
        return {
            "schema_version": SCHEMA_VERSION,
            "profile_id": self.profile_id,
            "digest": self.digest,
            "gates": {g: c.to_json() for g, c in sorted(self.gates.items())},
        }

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any], root: Path) -> Configuration:
        """Restore a frozen configuration whose assets live under ``root``.

        Raises ``ValidationError`` if the snapshot is malformed or any asset is missing or has changed.
        """
        if not isinstance(snapshot, Mapping) or snapshot.get("schema_version") != SCHEMA_VERSION:
            raise ValidationError(f"the frozen configuration must have schema_version {SCHEMA_VERSION}")
        try:
            gates = {}
            for gate_id, data in snapshot["gates"].items():
                gates[gate_id] = cls._restore_gate(gate_id, data, root)
            config = cls(snapshot["profile_id"], gates, root)
            if snapshot.get("digest") != config.digest:
                raise ValidationError("the frozen configuration does not match its recorded digest")
        except (KeyError, TypeError, AttributeError, StopIteration) as exc:
            raise ValidationError(f"the frozen configuration is malformed: {exc!r}") from exc
        return config

    @staticmethod
    def _restore_gate(gate_id: str, data: Mapping[str, Any], root: Path) -> GateConfig:
        """Rebuild one gate from its snapshot and re-verify its assets under ``root``."""
        from .gates import GATES

        if gate_id not in GATES:
            raise ValidationError(f"the frozen configuration names gate {gate_id!r}, which is not installed")
        spec = GATE_SETTINGS.get(gate_id, GateSettings())
        processor = next(p for p in spec.processors if p.id == data["processor"])
        references = [*data["assets"], *data["preprocessing_assets"]]
        references += [
            v for k, v in data["preprocessing"].items() if k in processor.path_settings and v is not None
        ]
        references += [v for k, v in data["settings"].items() if k in spec.path_settings and v is not None]
        for logical in references:
            _contained(root, logical, f"gate {gate_id}")
        for logical, digest in data["assets"].items():
            try:
                actual = file_digest(root / logical)
            except OSError as exc:
                raise ValidationError(f"frozen asset {logical} is missing: {exc}") from exc
            if actual != digest:
                raise ValidationError(f"frozen asset {logical} has changed")
        config = _finish(
            gate_id,
            data["settings"],
            data["minimum_levels"],
            processor,
            data["preprocessing"],
            data["assets"],
            tuple(data["preprocessing_assets"]),
            data.get("source"),
        )
        if config.digest != data["digest"]:
            raise ValidationError(f"gate {gate_id}: the frozen configuration no longer matches its digest")
        return config

    def stage(self, directory: Path) -> Configuration:
        """Copy every referenced file into ``directory`` and return this configuration anchored there.

        The copy keeps each file's logical path, so references between files still resolve. Nothing is read from
        the original location afterwards. An existing directory is reused only if every asset still verifies.
        """
        if self.legacy is not None or self.root is None:
            return self
        wanted = {logical: digest for c in self.gates.values() for logical, digest in c.assets.items()}
        if not wanted:
            return dataclasses.replace(self, root=directory)
        if not directory.exists():
            temporary = directory.parent / f".{directory.name}.{uuid.uuid4().hex}"
            try:
                for logical, digest in wanted.items():
                    source, target = self.root / logical, temporary / logical
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                    if file_digest(target) != digest:
                        raise ValidationError(f"asset {logical} changed while the configuration was staged")
                temporary.mkdir(parents=True, exist_ok=True)
                try:
                    temporary.rename(directory)
                except (FileExistsError, NotADirectoryError):
                    pass  # another writer published first; its files are verified below
                except OSError as exc:
                    if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                        raise
            finally:
                shutil.rmtree(temporary, ignore_errors=True)
        _verify_staged(directory, wanted)
        return dataclasses.replace(self, root=directory)


def _verify_staged(directory: Path, wanted: Mapping[str, str]) -> None:
    """Raise ``ValidationError`` unless ``directory`` holds every asset with its pinned content."""
    try:
        for logical, digest in wanted.items():
            if file_digest(directory / logical) != digest:
                raise ValidationError(f"staged asset {logical} differs from the configuration")
    except OSError as exc:
        raise ValidationError(f"staged configuration is incomplete: {exc}") from exc


def _contained(root: Path, logical: Any, where: str) -> None:
    """Raise ``ValidationError`` unless ``logical`` is a relative path that stays inside ``root``."""
    if not isinstance(logical, str) or not logical or Path(logical).is_absolute():
        raise ValidationError(f"{where}: {logical!r} is not a relative asset path")
    if not (root / logical).resolve().is_relative_to(root.resolve()):
        raise ValidationError(f"{where}: {logical!r} resolves outside the benchmark directory")


def _read_json(path: Path) -> Any:
    """A JSON file's content, or a ``ValidationError`` naming the file."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValidationError(f"{path} cannot be read: {exc}") from exc


def resolve_configuration(value: Any) -> Configuration:
    """A ``Configuration`` from any accepted form: itself, a ``Profile``, a dict, a path or None (the default).

    A path to a directory or to a ``profile.json`` with ``schema_version`` loads a per-gate benchmark; any other
    JSON file is a legacy profile.
    """
    if value is None:
        return Configuration.from_profile(Profile())
    if isinstance(value, Configuration):
        return value
    if isinstance(value, Profile):
        return Configuration.from_profile(value)
    if isinstance(value, Mapping):
        return Configuration.from_profile(Profile.from_json(value))
    path = Path(value)
    if path.is_dir():
        return Configuration.load(path)
    data = _read_json(path)
    if isinstance(data, Mapping) and "schema_version" in data:
        return Configuration.load(path)
    return Configuration.from_profile(Profile.from_json(data))


def export_bundle(profile: Profile, directory: Path) -> Configuration:
    """Write a legacy profile as a per-gate benchmark directory and load it back.

    Only what the Timing gate owns is expressible, so a profile with minimum levels for other gates' criteria is
    refused rather than silently reduced.
    """
    from .gates import GATES

    members = GATES["timing"][0].members
    foreign = sorted(set(profile.minimum_levels) - set(members))
    if foreign:
        raise ValidationError(f"minimum_levels for {', '.join(foreign)} do not belong to the timing gate")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / GATES_DIR).mkdir(exist_ok=True)
    (directory / PROFILE_FILE).write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "profile_id": profile.profile_id}, indent=2) + "\n"
    )
    gate = {
        "schema_version": GATE_SCHEMA_VERSION,
        "streams": {n: dataclasses.asdict(s) for n, s in sorted(profile.streams.items())},
        "camera_streams": None if profile.camera_streams is None else list(profile.camera_streams),
        "minimum_rate_threshold": profile.minimum_rate_threshold,
        "minimum_levels": dict(sorted(profile.minimum_levels.items())),
    }
    (directory / GATES_DIR / "timing.json").write_text(json.dumps(gate, indent=2) + "\n")
    return Configuration.load(directory)


__all__ = [
    "Configuration",
    "GateConfig",
    "GateSettings",
    "criterion_owner",
    "export_bundle",
    "register_gate_settings",
    "resolve_configuration",
]
