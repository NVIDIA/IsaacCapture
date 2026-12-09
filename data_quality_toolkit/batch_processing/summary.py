# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The machine-readable result of a run, derived from its settled job states.

The summary has an entry for every episode and every requested target, so an operator or a downstream consumer
never has to infer that something was skipped. It is regenerated from state, never edited.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .artifacts import MANIFEST_NAME
from .episodes import ScanResult
from .planner import Plan
from .runner import JobState


def build_summary(
    run_id: str,
    plan: Plan,
    states: Mapping[tuple[str, str], JobState],
    scan: Mapping[str, Any],
    *,
    interrupted: bool,
) -> dict[str, Any]:
    """The summary document for one run.

    ``status`` is ``complete`` only when discovery was complete and unambiguous, nothing was interrupted, every
    job settled and none failed. Unavailable jobs are counted apart: missing optional evidence is not a failure.
    """
    episodes: dict[str, Any] = {}
    outcomes = {"produced": 0, "reused": 0, "unavailable": 0, "failed": 0, "unsettled": 0}
    per_process: dict[str, dict[str, Any]] = {
        name: {"jobs": 0, "wall_seconds": 0.0, "bytes_published": 0, "reused": 0, "outcomes": {}}
        for name in plan.order
    }
    for episode_id, jobs in plan.jobs.items():
        entries: dict[str, Any] = {}
        for job in jobs:
            state = states.get(job.ident)
            outcome = state.outcome if state is not None else "unsettled"
            outcomes[outcome] += 1
            entries[job.process] = {
                "outcome": outcome,
                "requested": job.process in plan.targets,
                "key": job.key,
                "artifact": state.artifact if state else None,
                "reason": state.reason if state else None,
                "attempts": state.attempts if state else 0,
            }
            result = _result_of(state.artifact if state else None)
            if result:
                entries[job.process]["result"] = result
            stats = per_process[job.process]
            stats["jobs"] += 1
            stats["outcomes"][outcome] = stats["outcomes"].get(outcome, 0) + 1
            if state is not None:
                stats["wall_seconds"] = round(stats["wall_seconds"] + state.wall_seconds, 3)
                stats["bytes_published"] += state.bytes_published
                stats["reused"] += outcome == "reused"
        episodes[episode_id] = {"jobs": entries}
    incomplete_scan = bool(scan.get("unreadable"))
    if interrupted:
        status = "interrupted"
    elif outcomes["failed"]:
        status = "failed"
    elif incomplete_scan:
        status = "incomplete_discovery"
    elif scan.get("conflicts"):
        # Two paths claiming one recorder identity may be copies of one take; the results are not a clean census.
        status = "conflicting_identities"
    elif outcomes["unsettled"]:
        status = "unsettled"
    else:
        status = "complete"
    return {
        "run_id": run_id,
        "status": status,
        "targets": list(plan.targets),
        "scan": dict(scan),
        "outcomes": outcomes,
        "processes": per_process,
        "episodes": episodes,
    }


def _result_of(artifact: str | None) -> dict[str, Any]:
    """The status, verdict (gates), level (criteria) and score a process recorded in its manifest, if any."""
    if not artifact:
        return {}
    try:
        manifest = json.loads((Path(artifact) / MANIFEST_NAME).read_text())
    except (OSError, ValueError):
        return {}
    metadata = manifest.get("metadata") if isinstance(manifest, dict) else None
    if not isinstance(metadata, dict):
        return {}
    return {k: metadata[k] for k in ("status", "verdict", "level", "score") if k in metadata}


def scan_record(scan: ScanResult) -> dict[str, Any]:
    """The part of a scan a run keeps: counts, and everything that could not be read, duplicated or conflicted."""
    return {
        "folders_visited": scan.folders_visited,
        "episodes": len(scan.episodes),
        "unreadable": scan.unreadable,
        "duplicates": scan.duplicates,
        "conflicts": scan.conflicts,
    }
