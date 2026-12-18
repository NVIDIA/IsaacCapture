# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a process is, and how the selected targets expand into the jobs to run.

A process is an operation on one episode with declared prerequisites, options and outputs. The planner starts at
the requested targets and pulls in each prerequisite once per episode. It knows nothing about directories, the
terminal or run storage.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .episodes import Episode


class RegistryError(ValueError):
    """A process name, option or dependency graph that cannot be used."""


class ProcessUnavailable(Exception):
    """Raised by a process when evidence it requires is missing; the outcome is ``unavailable``, not a failure."""


@dataclass(frozen=True)
class Payload:
    """One file a process produced, relative to its output directory."""

    path: str
    type: str


@dataclass(frozen=True)
class ProcessResult:
    """What a process returns: its payloads, what they cover and anything a consumer needs to interpret them."""

    payloads: tuple[Payload, ...]
    #: What the output covers (episode seconds, invalid intervals, units, frames): free-form, JSON-serializable.
    coverage: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArtifactHandle:
    """A published prerequisite product, as a process sees it."""

    process: str
    key: str
    directory: Path
    manifest: Mapping[str, Any]

    def payload(self, name: str) -> Path:
        """The path of one of the product's payload files."""
        return self.directory / name


@dataclass(frozen=True)
class JobContext:
    """What one invocation may use: the episode, effective options, resolved inputs and output directory."""

    episode: Episode
    options: Mapping[str, Any]
    inputs: Mapping[str, ArtifactHandle]
    output_dir: Path
    #: The run's shared shard opens; a process reads episodes through it when it is set.
    shards: Any = None


@dataclass(frozen=True)
class ProcessDefinition:
    """A registered process.

    ``revision`` identifies the implementation and ``schema`` its output format; either changing makes older
    cached products unusable. ``requires`` names prerequisite processes. ``options`` maps each option name to its
    default, and the default's type is the option's type. ``criterion_inputs`` returns a reason when the episode
    lacks evidence the process needs, so the job is reported unavailable without being started.
    """

    name: str
    revision: str
    schema: str
    run: Callable[[JobContext], ProcessResult]
    description: str = ""
    requires: tuple[str, ...] = ()
    options: Mapping[str, Any] = field(default_factory=dict)
    outputs: tuple[str, ...] = ()
    needs_gpu: bool = False
    criterion_inputs: Callable[[Episode], str | None] | None = None
    #: Digest of per-episode inputs the episode revision does not cover (files beside the session, say); it is
    #: part of the job's cache key, so a change there makes the product and everything built on it stale.
    episode_identity: Callable[[Episode], str] | None = None


class Registry:
    """The set of known processes, by name."""

    def __init__(self, definitions: tuple[ProcessDefinition, ...] = ()) -> None:
        """Register ``definitions``; names must be unique."""
        self._by_name: dict[str, ProcessDefinition] = {}
        for definition in definitions:
            self.register(definition)

    def register(self, definition: ProcessDefinition) -> None:
        """Add one process, refusing a duplicate name."""
        if definition.name in self._by_name:
            raise RegistryError(f"process {definition.name!r} is already registered")
        self._by_name[definition.name] = definition

    def get(self, name: str) -> ProcessDefinition:
        """The process called ``name``, or an error that lists the known names."""
        try:
            return self._by_name[name]
        except KeyError:
            raise RegistryError(f"unknown process {name!r}; known: {', '.join(sorted(self._by_name))}") from None

    def names(self) -> list[str]:
        """Every registered name, sorted."""
        return sorted(self._by_name)

    def order(self, targets: list[str]) -> list[str]:
        """The targets and all their prerequisites, each once, prerequisites first.

        Raises ``RegistryError`` for an unknown name or a dependency cycle.
        """
        ordered: list[str] = []
        state: dict[str, str] = {}  # name -> "visiting" | "done"

        def visit(name: str, path: tuple[str, ...]) -> None:
            """Depth-first walk; meeting a name that is still being visited means a cycle."""
            if state.get(name) == "done":
                return
            if state.get(name) == "visiting":
                raise RegistryError("dependency cycle: " + " -> ".join((*path, name)))
            state[name] = "visiting"
            for dependency in self.get(name).requires:
                visit(dependency, (*path, name))
            state[name] = "done"
            ordered.append(name)

        for target in targets:
            visit(target, ())
        return ordered

    def effective_options(self, name: str, overrides: Mapping[str, Any]) -> dict[str, Any]:
        """The process's options with ``overrides`` applied, each checked against its default's type."""
        definition = self.get(name)
        effective = dict(definition.options)
        for key, value in overrides.items():
            if key not in definition.options:
                raise RegistryError(f"process {name!r} has no option {key!r}")
            expected = type(definition.options[key])
            if isinstance(value, str) and expected is not str:
                value = _parse(value, expected, name, key)
            if not isinstance(value, expected) or (expected is int and isinstance(value, bool)):
                raise RegistryError(f"option {name}.{key} must be {expected.__name__}, got {value!r}")
            effective[key] = value
        return effective


def _parse(text: str, expected: type, process: str, option: str) -> Any:
    """Convert a command-line string to an option's type."""
    try:
        if expected is bool:
            if text.lower() in ("true", "1", "yes"):
                return True
            if text.lower() in ("false", "0", "no"):
                return False
            raise ValueError(text)
        return expected(text)
    except ValueError:
        raise RegistryError(f"option {process}.{option} must be {expected.__name__}, got {text!r}") from None
