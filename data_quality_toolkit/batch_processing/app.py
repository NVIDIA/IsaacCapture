# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Start and resume runs: scan, freeze the plan, run it, and write the summary.

This is the only module that joins discovery, planning, execution and run storage; each of those stays
independent of the others and of the terminal.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..sdk.config import Configuration
from ..sdk.errors import ValidationError
from ..sdk.profile import Profile
from .artifacts import ArtifactStore
from .episodes import Episode, ScanResult, scan, source_revision
from .planner import Plan, build_plan, plan_counts
from .progress import Progress
from .registry import Registry, RegistryError
from .runner import JobState, Runner
from .runstate import (
    EVENT_LOG,
    RUN_MANIFEST,
    SUMMARY,
    EventLog,
    RunLockedError,
    read_events,
    run_dir,
    run_lock,
    write_json_atomic,
)
from .summary import build_summary, scan_record

EXIT_OK = 0
EXIT_PROBLEMS = 1  # failed jobs, unsettled jobs, incomplete discovery or conflicting episode identities
EXIT_USAGE = 2  # a bad request, an empty scan, ambiguous episode ids, an overlapping work dir or an unusable run
EXIT_INTERRUPTED = 130


@dataclass(frozen=True)
class RunSettings:
    """How a run executes, as opposed to what it processes."""

    workers: int = 2
    retries: int = 0


def exit_code(summary: Mapping[str, Any]) -> int:
    """The process exit status for a finished run: interruption, then any problem, then success."""
    status = summary["status"]
    if status == "interrupted":
        return EXIT_INTERRUPTED
    return EXIT_OK if status == "complete" else EXIT_PROBLEMS


def new_run_id() -> str:
    """A run id that sorts by start time."""
    return time.strftime("run-%Y%m%d-%H%M%S")


def start_run(
    source: Path,
    work_dir: Path,
    targets: list[str],
    registry: Registry,
    *,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    run_id: str | None = None,
    settings: RunSettings | None = None,
    progress: Progress | None = None,
    profile: Mapping[str, Any] | None = None,
    configuration: Configuration | None = None,
    bind: Callable[[Configuration], Registry] | None = None,
) -> tuple[int, str]:
    """Scan ``source``, freeze the plan under a new run id and run it. Returns ``(exit status, message)``.

    ``profile`` is the legacy quality profile (its JSON form) the registry was built with. ``configuration`` is a
    resolved per-gate configuration; once the source and ``work_dir`` pass their checks its assets are copied into
    ``work_dir``, and ``bind`` (when given) builds the registry that reads those copies. Either is stored in the
    run manifest so a resume rebuilds the same registry without the original files. Nothing is written to
    ``work_dir`` before the checks pass.
    """
    progress = progress or Progress()
    settings = settings or RunSettings()
    # Stored paths must not depend on the directory a later resume is started from.
    source, work_dir = Path(os.path.abspath(source)), Path(os.path.abspath(work_dir))
    try:
        # Validate names and options before touching the filesystem, so a typo costs nothing.
        build_plan([], registry, targets, overrides)
    except (RegistryError, ValueError) as exc:
        return EXIT_USAGE, str(exc)
    found = scan(source, work_dir, progress.scan)
    progress.scan(found.folders_visited, len(found.episodes), final=True)
    if not found.episodes:
        reasons = (
            "; ".join(f"{u['path']}: {u['reason']}" for u in found.unreadable) or "no supported episode layout"
        )
        return EXIT_USAGE, f"no episodes found under {source} ({reasons})"
    ambiguous = [c for c in found.conflicts if "episode_id" in c]
    if ambiguous:
        # Two episodes under one id cannot be told apart in jobs, products or the summary: refuse before any work.
        lines = [f"  {c['episode_id']}: " + " and ".join(c["paths"]) for c in ambiguous]
        return EXIT_USAGE, "ambiguous episode ids; nothing was run:\n" + "\n".join(lines)
    overlapping = [e for e in found.episodes if _overlaps(work_dir, e.path)]
    if overlapping:
        # Derived output must never be written into, or around, a raw recording.
        return EXIT_USAGE, "--work-dir overlaps a raw episode; nothing was written:\n" + "\n".join(
            f"  {e.path}" for e in overlapping
        )
    work_dir.mkdir(parents=True, exist_ok=True)
    if configuration is not None:
        try:
            configuration = freeze_configuration(configuration, work_dir)
        except (ValidationError, OSError) as exc:
            return EXIT_USAGE, str(exc)
        if bind is not None:
            registry = bind(configuration)
    run_id = run_id or new_run_id()
    directory = run_dir(work_dir, run_id)
    plan = build_plan(found.episodes, registry, targets, overrides)
    manifest = _manifest(run_id, source, registry, plan, found, overrides or {})
    if profile is not None:
        manifest["profile"] = dict(profile)
    if configuration is not None:
        manifest["configuration"] = _snapshot(configuration, work_dir)
    try:
        with run_lock(directory):
            # Checked under the lock so two starts of one id cannot both pass it before either writes the manifest.
            if (directory / RUN_MANIFEST).exists():
                return EXIT_USAGE, f"run {run_id} already exists; use resume to continue it"
            write_json_atomic(directory / RUN_MANIFEST, manifest)
            return _execute(
                run_id, work_dir, registry, plan, found.episodes, scan_record(found), {}, settings, progress
            )
    except RunLockedError as exc:
        return EXIT_USAGE, str(exc)


def _overlaps(work_dir: Path, episode: Path) -> bool:
    """Whether the output directory is the episode, inside it or around it."""
    a, b = work_dir.resolve(), episode.resolve()
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def resume_run(
    run_id: str,
    work_dir: Path,
    registry: Registry | None,
    *,
    settings: RunSettings | None = None,
    progress: Progress | None = None,
    bind: Callable[[Configuration | Profile | None], Registry] | None = None,
) -> tuple[int, str]:
    """Reopen a saved run, verify its sources and finish whatever is outstanding.

    Without a ``registry``, ``bind`` builds one from the run's saved configuration or profile.
    """
    progress = progress or Progress()
    settings = settings or RunSettings()
    work_dir = Path(os.path.abspath(work_dir))
    directory = run_dir(work_dir, run_id)
    try:
        manifest = json.loads((directory / RUN_MANIFEST).read_text())
        for key in ("process_revisions", "episodes", "targets", "overrides", "scan"):
            manifest[key]  # a run.json that parses but lacks a part of the plan is unusable, not a crash
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return EXIT_USAGE, f"run {run_id} cannot be resumed: {exc}"
    try:
        # A run's frozen assets are checked here, so a caller that supplies its own registry cannot skip them
        # even when every job is already cached.
        frozen = saved_configuration(run_id, work_dir)
    except ValidationError as exc:
        return EXIT_USAGE, f"run {run_id} cannot be resumed: {exc}"
    if registry is None:
        if bind is None:
            return EXIT_USAGE, f"run {run_id} cannot be resumed: no registry"
        saved = saved_profile(run_id, work_dir)
        registry = bind(frozen or (Profile.from_json(saved) if saved else None))
    changed = [
        n for n in manifest["process_revisions"] if _revision_of(registry, n) != manifest["process_revisions"][n]
    ]
    if changed:
        return EXIT_USAGE, f"run {run_id} was planned with other revisions of: {', '.join(sorted(changed))}"
    episodes = [Episode.from_json(e) for e in manifest["episodes"]]
    try:
        plan = build_plan(episodes, registry, manifest["targets"], manifest["overrides"])
    except (RegistryError, ValueError) as exc:
        return EXIT_USAGE, str(exc)
    try:
        with run_lock(directory):
            states = _replay(plan, ArtifactStore(work_dir), read_events(directory / EVENT_LOG), episodes)
            return _execute(
                run_id, work_dir, registry, plan, episodes, manifest["scan"], states, settings, progress
            )
    except RunLockedError as exc:
        return EXIT_USAGE, str(exc)


def saved_profile(run_id: str, work_dir: Path) -> dict[str, Any] | None:
    """The profile a saved run was started with, or None if it has none or its manifest is unreadable."""
    try:
        manifest = json.loads((run_dir(Path(os.path.abspath(work_dir)), run_id) / RUN_MANIFEST).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    profile = manifest.get("profile")
    return profile if isinstance(profile, dict) else None


def _staged_dir(work_dir: Path, configuration: Configuration) -> Path:
    """Where a configuration's assets are kept, named by its digest."""
    return work_dir / "configs" / configuration.digest


def freeze_configuration(configuration: Configuration, work_dir: Path) -> Configuration:
    """The configuration with its assets copied into ``work_dir``, which is what a run must then use.

    Nothing is read from the original files afterwards, so editing them cannot change a run's scoring.
    Raises ``ValidationError`` if an asset changed while it was being copied.
    """
    work_dir = Path(os.path.abspath(work_dir))
    if configuration.legacy is not None:
        return configuration
    return configuration.stage(_staged_dir(work_dir, configuration))


def _snapshot(configuration: Configuration, work_dir: Path) -> dict[str, Any]:
    """The manifest record of a frozen configuration: its content and where its assets are staged."""
    return {
        **configuration.to_snapshot(),
        "root": _staged_dir(work_dir, configuration).relative_to(work_dir).as_posix(),
    }


def saved_configuration(run_id: str, work_dir: Path) -> Configuration | None:
    """The per-gate configuration a saved run was started with, or None if it was not started with one.

    Raises ``ValidationError`` if the frozen configuration is malformed or any staged asset is missing or changed.
    """
    work_dir = Path(os.path.abspath(work_dir))
    try:
        manifest = json.loads((run_dir(work_dir, run_id) / RUN_MANIFEST).read_text())
    except (OSError, ValueError):
        return None
    snapshot = manifest.get("configuration") if isinstance(manifest, dict) else None
    if not isinstance(snapshot, dict):
        return None
    root = snapshot.get("root")
    if not isinstance(root, str):
        raise ValidationError(f"run {run_id}: the frozen configuration has no asset directory")
    return Configuration.from_snapshot(snapshot, work_dir / root)


def _revision_of(registry: Registry, name: str) -> str | None:
    """A registered process's implementation revision, or None if it is no longer registered."""
    try:
        return registry.get(name).revision
    except RegistryError:
        return None


def _manifest(
    run_id: str,
    source: Path,
    registry: Registry,
    plan: Plan,
    found: ScanResult,
    overrides: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """The frozen description of a run: what was found, what was asked for and which code would do it."""
    return {
        "run_id": run_id,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": str(source),
        "targets": list(plan.targets),
        "order": list(plan.order),
        "overrides": {k: dict(v) for k, v in overrides.items()},
        "options": {k: dict(v) for k, v in plan.options.items()},
        "process_revisions": {name: registry.get(name).revision for name in plan.order},
        "episodes": [e.to_json() for e in found.episodes],
        "scan": scan_record(found),
    }


def _replay(
    plan: Plan, store: ArtifactStore, events: list[dict[str, Any]], episodes: list[Episode]
) -> dict[tuple[str, str], JobState]:
    """Rebuild the outcomes to keep from the event log.

    A recorded success is kept only if its product still verifies; unavailable and failed outcomes are kept as
    they were; a job whose last record is a start, or that has none, is outstanding. An episode whose source
    files changed since planning cannot be trusted, so its outstanding jobs fail with that reason.
    """
    last: dict[tuple[str, str], dict[str, Any]] = {}
    for record in events:
        if record.get("type") == "job_end":
            last[(record["episode"], record["process"])] = record
    states: dict[tuple[str, str], JobState] = {}
    stale = {e.episode_id for e in episodes if _source_changed(e)}
    for job in plan.all_jobs():
        record = last.get(job.ident)
        if record is None or record.get("key") != job.key:
            continue
        outcome = record["outcome"]
        if outcome in ("produced", "reused"):
            if store.lookup(job.episode.episode_id, job.process, job.key, job.outputs) is None:
                continue
        states[job.ident] = JobState(
            outcome,
            int(record.get("attempt", 0)),
            record.get("reason"),
            job.key,
            record.get("artifact"),
            float(record.get("wall_seconds", 0.0)),
            int(record.get("bytes", 0)),
        )
    for job in plan.all_jobs():
        if job.ident not in states and job.episode.episode_id in stale:
            states[job.ident] = JobState("failed", 0, "source changed since the run was planned", job.key)
    return states


def _source_changed(episode: Episode) -> bool:
    """Whether an episode's source files differ from what the plan froze."""
    try:
        return source_revision(episode.path) != episode.revision
    except OSError:
        return True


def _execute(
    run_id: str,
    work_dir: Path,
    registry: Registry,
    plan: Plan,
    episodes: list[Episode],
    scan_info: Mapping[str, Any],
    states: Mapping[tuple[str, str], JobState],
    settings: RunSettings,
    progress: Progress,
) -> tuple[int, str]:
    """Run the plan with the run lock already held, then write the summary and report where it is."""
    directory = run_dir(work_dir, run_id)
    store = ArtifactStore(work_dir)
    _print_plan(progress, plan, plan_counts(plan, store), len(episodes), run_id)
    log = EventLog(directory / EVENT_LOG)
    try:
        runner = Runner(registry, store, log, progress, workers=settings.workers, retries=settings.retries)
        result = runner.run(plan, states)
    finally:
        log.close()
    summary = build_summary(run_id, plan, result.states, scan_info, interrupted=result.interrupted)
    write_json_atomic(directory / SUMMARY, summary)
    code = exit_code(summary)
    return code, f"run {run_id} {summary['status']}; summary: {directory / SUMMARY}"


def _print_plan(
    progress: Progress, plan: Plan, counts: Mapping[str, Mapping[str, int]], episodes: int, run_id: str
) -> None:
    """Print the frozen plan: the process chain and, per process, ready jobs, cache hits and missing inputs."""
    progress.message(f"Scan complete  {episodes} episodes  run {run_id}")
    progress.message("Plan  " + " → ".join(plan.order))
    for name in plan.order:
        c = counts[name]
        progress.message(
            f"  {name}: {c['ready']} ready · {c['cached']} cached · {c['missing_inputs']} missing inputs"
        )
