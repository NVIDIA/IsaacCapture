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
from .episodes import Episode, ScanResult, scan, stale_reasons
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
EXIT_PROBLEMS = 1  # failed jobs, unsettled jobs, or incomplete discovery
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
    delivery_version: str | None = None,
) -> tuple[int, str]:
    """Scan ``source``, freeze the plan under a new run id and run it. Returns ``(exit status, message)``.

    ``profile`` is the legacy quality profile (its JSON form) the registry was built with. ``configuration`` is the
    per-gate benchmark the registry was built from; the run records where it was loaded from and its digest, so a
    resume can check it is unchanged. ``delivery_version`` selects a delivery's version directory
    (``latest_complete`` or a name). Nothing is written to ``work_dir`` before the source checks pass.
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
    if source.is_relative_to(work_dir):
        # The scan skips the work directory, so it would find nothing and blame the delivery.
        return EXIT_USAGE, f"--work-dir {work_dir} is, or contains, the delivery {source}; nothing was written"
    found = scan(source, work_dir, progress.scan, delivery_version)
    progress.scan(found.folders_visited, len(found.episodes), final=True)
    if not found.episodes:
        reasons = "; ".join(f"{u['path']}: {u['reason']}" for u in found.unreadable) or "no Human-1M shard found"
        return EXIT_USAGE, (
            f"no episodes found under {source} ({reasons}). The benchmark reads Human-1M deliveries only; "
            "convert native recordings with egocap-to-human1m first"
        )
    if found.conflicts:
        # Two episodes under one id cannot be told apart in jobs, products or the summary: refuse before any work.
        lines = [f"  {c['episode_id']}: " + " and ".join(c["paths"]) for c in found.conflicts]
        return EXIT_USAGE, (
            "ambiguous episode ids; nothing was run (if the copies are different versions of one delivery, "
            "select one with --delivery-version):\n" + "\n".join(lines)
        )
    resolved_work = work_dir.resolve()
    overlapping = sorted(path for path in set(found.shard_paths) if _overlaps(resolved_work, path))
    if overlapping:
        # Derived output must never be written into, or around, a delivered shard.
        return EXIT_USAGE, "--work-dir overlaps a delivered shard; nothing was written:\n" + "\n".join(
            f"  {path}" for path in overlapping
        )
    work_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_id or new_run_id()
    directory = run_dir(work_dir, run_id)
    plan = build_plan(found.episodes, registry, targets, overrides)
    manifest = _manifest(run_id, source, registry, plan, found, overrides or {})
    manifest["delivery_version"] = delivery_version
    if profile is not None:
        manifest["profile"] = dict(profile)
    if configuration is not None and configuration.profile_file is not None:
        manifest["configuration"] = {"path": str(configuration.profile_file), "digest": configuration.digest}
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


def _overlaps(work_dir: Path, shard: Path) -> bool:
    """Whether the (already resolved) output directory is the shard or inside it.

    A shard inside the output directory is not a problem: the scan skips it."""
    resolved = shard.resolve()
    return work_dir == resolved or work_dir.is_relative_to(resolved)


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

    A per-gate run's benchmark is reloaded from where it was started and must still have the digest it had then.
    Without a ``registry``, ``bind`` builds one from the reloaded configuration or the saved profile.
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
        loaded = _reload_configuration(manifest.get("configuration"))
    except ValidationError as exc:
        return EXIT_USAGE, f"run {run_id} cannot be resumed: {exc}"
    if registry is None:
        if bind is None:
            return EXIT_USAGE, f"run {run_id} cannot be resumed: no registry"
        saved = manifest.get("profile")
        registry = bind(loaded or (Profile.from_json(saved) if isinstance(saved, dict) else None))
    changed = [
        n for n in manifest["process_revisions"] if _revision_of(registry, n) != manifest["process_revisions"][n]
    ]
    if changed:
        return EXIT_USAGE, f"run {run_id} was planned with other revisions of: {', '.join(sorted(changed))}"
    try:
        episodes = [Episode.from_json(e) for e in manifest["episodes"]]
    except (KeyError, TypeError, ValueError) as exc:
        return EXIT_USAGE, f"run {run_id} cannot be resumed: {exc}"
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


def _reload_configuration(saved: Any) -> Configuration | None:
    """The benchmark a run was started with, reloaded once and checked against its recorded digest.

    Returns None for a run that has none. Raises ``ValidationError`` if the files are missing, invalid or changed.
    """
    if not isinstance(saved, dict):
        return None
    path, digest = saved.get("path"), saved.get("digest")
    if not isinstance(path, str) or not isinstance(digest, str):
        raise ValidationError("the run's configuration record is malformed")
    configuration = Configuration.load(path)
    if configuration.digest != digest:
        raise ValidationError(f"the benchmark at {path} changed since the run started")
    return configuration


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

    An episode whose reference no longer matches its shard is rejected first: every job of it fails with that
    reason, whatever was recorded, and its earlier products stay in the store untouched. For the others, a recorded
    success is kept only if its product still verifies; unavailable and failed outcomes are kept as they were; a
    job whose last record is a start, or that has none, is outstanding.
    """
    last: dict[tuple[str, str], dict[str, Any]] = {}
    for record in events:
        if record.get("type") == "job_end":
            last[(record["episode"], record["process"])] = record
    states: dict[tuple[str, str], JobState] = {}
    stale = stale_reasons(episodes)
    for job in plan.all_jobs():
        if job.episode.episode_id in stale:
            reason = f"source changed since the run was planned: {stale[job.episode.episode_id]}"
            states[job.ident] = JobState("failed", 0, reason, job.key)
            continue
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
    return states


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
