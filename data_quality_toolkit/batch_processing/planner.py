# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Expand the selected targets into the concrete jobs of a run, and freeze them.

A job is one episode and one process configuration. The plan is a pure function of the episode list, the
registry, the targets and the options, so a resumed run rebuilds exactly the jobs it was started with.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .artifacts import ArtifactStore, job_key
from .episodes import Episode
from .registry import ArtifactHandle, ProcessDefinition, Registry


@dataclass(frozen=True)
class Job:
    """One unit of scheduling."""

    episode: Episode
    process: str
    key: str
    requires: tuple[str, ...]
    #: Keys of the prerequisite products this job consumes, by process name.
    input_keys: Mapping[str, str]
    options: Mapping[str, Any]
    #: Output types the process must publish; a product lacking one is never reused.
    outputs: tuple[str, ...] = ()
    #: A reason fixed at planning time that the job cannot run (missing evidence); None when it can.
    unavailable: str | None = None
    #: The input fingerprint the key was computed from; the runner re-derives it after the run (``job_source``).
    source: str = ""

    @property
    def ident(self) -> tuple[str, str]:
        """The job's identity within a run."""
        return self.episode.episode_id, self.process


@dataclass(frozen=True)
class Plan:
    """The ordered jobs of a run, grouped by episode."""

    targets: tuple[str, ...]
    order: tuple[str, ...]
    options: Mapping[str, Mapping[str, Any]]
    jobs: Mapping[str, tuple[Job, ...]]

    def all_jobs(self) -> list[Job]:
        """Every job, episode by episode, prerequisites first."""
        return [job for jobs in self.jobs.values() for job in jobs]


def job_source(definition: ProcessDefinition, episode: Episode, revision: str | None = None) -> str:
    """The fingerprint of everything a job reads from outside the work directory, as keyed at planning.

    Inputs are hashed when the plan is made and read again when the job runs. The runner calls this a second
    time with a freshly computed ``revision`` after the process returns and refuses to publish if the two
    differ, so a product is never filed under a key whose inputs changed while it was being built. This is
    detection, not a snapshot: the build may have read mixed bytes, and the job fails instead of publishing.
    """
    source = episode.revision if revision is None else revision
    if definition.episode_identity is not None:
        source = f"{source}+{definition.episode_identity(episode)}"
    return source


def current_job_source(definition: ProcessDefinition, episode: Episode) -> str:
    """``job_source`` recomputed from the episode's external dependencies as they are now.

    The episode's own files are checked by the run's shard scope when the shard is released."""
    return job_source(definition, episode)


def build_plan(
    episodes: list[Episode],
    registry: Registry,
    targets: list[str],
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> Plan:
    """Resolve prerequisites for every episode and compute each job's cache key.

    Raises ``RegistryError`` for unknown targets or options and for dependency cycles; this happens before any
    episode is touched, so a bad request fails early.
    """
    overrides = overrides or {}
    duplicated = sorted(i for i, n in Counter(e.episode_id for e in episodes).items() if n > 1)
    if duplicated:
        # Jobs are keyed by episode id; two episodes sharing one would silently overwrite each other.
        raise ValueError("ambiguous episode ids: " + ", ".join(duplicated))
    order = registry.order(targets)
    for name in overrides:
        if name not in order:
            # An option for a process that is not part of this run is a typo, not something to ignore.
            registry.get(name)
            raise ValueError(f"options were given for {name!r}, which is not part of this run")
    options = {name: registry.effective_options(name, overrides.get(name, {})) for name in order}
    jobs: dict[str, tuple[Job, ...]] = {}
    for episode in episodes:
        keys: dict[str, str] = {}
        built: list[Job] = []
        for name in order:
            definition = registry.get(name)
            input_keys = {dep: keys[dep] for dep in definition.requires}
            source = job_source(definition, episode)
            keys[name] = job_key(name, definition.revision, definition.schema, options[name], source, input_keys)
            reason = definition.criterion_inputs(episode) if definition.criterion_inputs is not None else None
            built.append(
                Job(
                    episode,
                    name,
                    keys[name],
                    definition.requires,
                    input_keys,
                    options[name],
                    definition.outputs,
                    reason,
                    source,
                )
            )
        jobs[episode.episode_id] = tuple(built)
    return Plan(tuple(targets), tuple(order), options, jobs)


def plan_counts(plan: Plan, store: ArtifactStore) -> dict[str, dict[str, int]]:
    """Per process: jobs ready to run, verified cache hits and jobs missing required inputs."""
    counts = {name: {"ready": 0, "cached": 0, "missing_inputs": 0} for name in plan.order}
    for job in plan.all_jobs():
        if job.unavailable is not None:
            counts[job.process]["missing_inputs"] += 1
        elif store.lookup(job.episode.episode_id, job.process, job.key, job.outputs) is not None:
            counts[job.process]["cached"] += 1
        else:
            counts[job.process]["ready"] += 1
    return counts


def inputs_for(job: Job, handles: Mapping[str, ArtifactHandle]) -> dict[str, ArtifactHandle]:
    """The prerequisite products a job consumes, picked out of the episode's settled products."""
    return {dep: handles[dep] for dep in job.requires}
