# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The coordinator: schedules ready jobs on bounded workers and is the only writer of run state.

Workers run one job each and return a value; they never touch the event log, the summary or the terminal. A
slow or failed job leaves unrelated jobs runnable. A job whose prerequisite did not produce a product is settled
as unavailable without running.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

from .artifacts import ArtifactStore
from .planner import Job, Plan, inputs_for
from .progress import Counts, Progress
from .registry import ArtifactHandle, JobContext, ProcessUnavailable, Registry
from .runstate import EventLog

#: How many characters of a traceback a failed job's diagnostic keeps.
_DIAGNOSTIC_LIMIT = 4000


@dataclass
class JobState:
    """The settled outcome of one job."""

    outcome: str
    attempts: int = 0
    reason: str | None = None
    key: str = ""
    artifact: str | None = None
    wall_seconds: float = 0.0
    bytes_published: int = 0


@dataclass
class RunResult:
    """What a run ended with; the summary is derived from this."""

    states: dict[tuple[str, str], JobState] = field(default_factory=dict)
    interrupted: bool = False


def _directory_bytes(handle: ArtifactHandle) -> int:
    """Bytes of the payloads a product published."""
    return sum(int(p.get("bytes", 0)) for p in handle.manifest.get("payloads", []))


class Runner:
    """Runs a plan against a store, recording every attempt."""

    def __init__(
        self,
        registry: Registry,
        store: ArtifactStore,
        log: EventLog,
        progress: Progress,
        *,
        workers: int = 2,
        retries: int = 0,
    ) -> None:
        """``workers`` bounds concurrent jobs; ``retries`` is the extra attempts a raising job gets."""
        self.registry = registry
        self.store = store
        self.log = log
        self.progress = progress
        self.workers = max(1, workers)
        self.retries = max(0, retries)

    def run(self, plan: Plan, settled: Mapping[tuple[str, str], JobState] | None = None) -> RunResult:
        """Run every job not already settled, returning the outcome of all of them.

        ``settled`` carries outcomes preserved from an earlier attempt of this run. Ctrl-C stops new work, lets
        running jobs finish and returns with ``interrupted`` set; unfinished jobs have no outcome.
        """
        result = RunResult(states=dict(settled or {}))
        jobs = plan.all_jobs()
        handles: dict[str, dict[str, ArtifactHandle]] = {}
        # Before counting: a success whose product no longer verifies is dropped here and so runs again.
        self._restore_handles(plan, result, handles)
        counts = Counts(len(plan.jobs), 0, len(jobs))
        for state in result.states.values():
            counts.outcomes[state.outcome] += 1
        remaining = {job.ident: job for job in jobs if job.ident not in result.states}
        counts.episodes_settled = self._settled_episodes(plan, result)
        running: dict[Future[Any], tuple[Job, int, float]] = {}
        pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="batch")
        try:
            while remaining or running:
                self._dispatch(plan, remaining, running, result, handles, counts, pool)
                self.progress.run(counts)
                if not running:
                    break  # nothing runs and nothing is runnable: whatever remains stays unsettled
                done, _ = wait(running, timeout=0.2, return_when=FIRST_COMPLETED)
                for future in done:
                    job, attempt, started = running.pop(future)
                    self._finish(
                        plan, job, attempt, started, future, remaining, running, result, handles, counts, pool
                    )
        except KeyboardInterrupt:
            result.interrupted = True
            for future in running:
                future.cancel()
        finally:
            pool.shutdown(wait=True)
            # Jobs that were already running when the interrupt arrived finished; record those that did.
            for future, (job, attempt, started) in list(running.items()):
                if future.done() and not future.cancelled():
                    self._finish(plan, job, attempt, started, future, remaining, {}, result, handles, counts, None)
            counts.active = []
            self.progress.run(counts, final=True)
        return result

    def _restore_handles(
        self, plan: Plan, result: RunResult, handles: dict[str, dict[str, ArtifactHandle]]
    ) -> None:
        """Rebuild the products of jobs settled before this attempt, so dependents can consume them.

        A recorded success whose product no longer verifies is unsettled again rather than trusted.
        """
        for job in plan.all_jobs():
            state = result.states.get(job.ident)
            if state is not None and state.outcome in ("produced", "reused"):
                handle = self.store.lookup(job.episode.episode_id, job.process, job.key)
                if handle is None:
                    del result.states[job.ident]
                else:
                    handles.setdefault(job.episode.episode_id, {})[job.process] = handle

    @staticmethod
    def _settled_episodes(plan: Plan, result: RunResult) -> int:
        """Episodes all of whose jobs have an outcome."""
        return sum(1 for jobs in plan.jobs.values() if all(j.ident in result.states for j in jobs))

    def _dispatch(
        self,
        plan: Plan,
        remaining: dict[tuple[str, str], Job],
        running: dict[Future[Any], tuple[Job, int, float]],
        result: RunResult,
        handles: dict[str, dict[str, ArtifactHandle]],
        counts: Counts,
        pool: ThreadPoolExecutor,
    ) -> None:
        """Settle or submit every job whose prerequisites are settled, until nothing more changes."""
        progressed = True
        while progressed:
            progressed = False
            for ident, job in list(remaining.items()):
                if not all((ident[0], dep) in result.states for dep in job.requires):
                    continue
                blocked = next(
                    (
                        dep
                        for dep in job.requires
                        if result.states[(ident[0], dep)].outcome not in ("produced", "reused")
                    ),
                    None,
                )
                if running_slot_full(running, self.workers) and blocked is None and job.unavailable is None:
                    continue
                del remaining[ident]
                progressed = True
                if job.unavailable is not None:
                    self._settle(
                        plan, job, JobState("unavailable", reason=job.unavailable, key=job.key), result, counts
                    )
                elif blocked is not None:
                    reason = f"prerequisite {blocked} {result.states[(ident[0], blocked)].outcome}"
                    self._settle(plan, job, JobState("unavailable", reason=reason, key=job.key), result, counts)
                else:
                    self._start(plan, job, running, result, handles, counts, pool)

    def _start(
        self,
        plan: Plan,
        job: Job,
        running: dict[Future[Any], tuple[Job, int, float]],
        result: RunResult,
        handles: dict[str, dict[str, ArtifactHandle]],
        counts: Counts,
        pool: ThreadPoolExecutor,
        attempt: int = 1,
    ) -> None:
        """Reuse a verified product if there is one, otherwise submit the job to a worker."""
        episode_id = job.episode.episode_id
        hit = self.store.lookup(episode_id, job.process, job.key)
        if hit is not None:
            handles.setdefault(episode_id, {})[job.process] = hit
            self._settle(plan, job, JobState("reused", key=job.key, artifact=str(hit.directory)), result, counts)
            return
        self.log.append(
            {
                "type": "job_start",
                "episode": episode_id,
                "process": job.process,
                "key": job.key,
                "attempt": attempt,
                "t": time.time(),
            }
        )
        counts.active.append(f"{job.process} {episode_id}")
        inputs = inputs_for(job, handles.get(episode_id, {}))
        future = pool.submit(self._execute, job, inputs)
        running[future] = (job, attempt, time.monotonic())

    def _execute(self, job: Job, inputs: Mapping[str, ArtifactHandle]) -> ArtifactHandle:
        """Worker body: run the process into a staging directory and publish it. Raises on any failure."""
        definition = self.registry.get(job.process)
        staged = self.store.stage()
        try:
            output = definition.run(JobContext(job.episode, job.options, inputs, staged))
            return self.store.publish(
                staged,
                episode_id=job.episode.episode_id,
                process=job.process,
                key=job.key,
                result=output,
                details={
                    "revision": definition.revision,
                    "schema": definition.schema,
                    "options": dict(job.options),
                    "source_revision": job.episode.revision,
                    "inputs": dict(job.input_keys),
                },
            )
        except BaseException:
            # Nothing half-written is ever published; the staging directory goes with the failed attempt.
            self.store.discard(staged)
            raise

    def _finish(
        self,
        plan: Plan,
        job: Job,
        attempt: int,
        started: float,
        future: Future[Any],
        remaining: dict[tuple[str, str], Job],
        running: dict[Future[Any], tuple[Job, int, float]],
        result: RunResult,
        handles: dict[str, dict[str, ArtifactHandle]],
        counts: Counts,
        pool: ThreadPoolExecutor | None,
    ) -> None:
        """Record a finished worker: its product, or unavailable, or a retry, or a failure."""
        counts.active = [a for a in counts.active if a != f"{job.process} {job.episode.episode_id}"]
        wall = time.monotonic() - started
        episode_id = job.episode.episode_id
        try:
            handle = future.result()
        except ProcessUnavailable as exc:
            self._settle(
                plan, job, JobState("unavailable", attempt, str(exc), job.key, wall_seconds=wall), result, counts
            )
            return
        except Exception as exc:  # noqa: BLE001 -- any error in a process is that job's failure, never the run's
            if attempt <= self.retries and pool is not None:
                self._start(plan, job, running, result, handles, counts, pool, attempt + 1)
                return
            diagnostic = "".join(traceback.format_exception(exc))[-_DIAGNOSTIC_LIMIT:]
            self._settle(
                plan, job, JobState("failed", attempt, diagnostic, job.key, wall_seconds=wall), result, counts
            )
            return
        handles.setdefault(episode_id, {})[job.process] = handle
        state = JobState("produced", attempt, None, job.key, str(handle.directory), wall, _directory_bytes(handle))
        self._settle(plan, job, state, result, counts)

    def _settle(self, plan: Plan, job: Job, state: JobState, result: RunResult, counts: Counts) -> None:
        """Record a job's terminal outcome in the log, the result and the progress counts."""
        result.states[job.ident] = state
        counts.outcomes[state.outcome] += 1
        counts.episodes_settled = self._settled_episodes(plan, result)
        self.log.append(
            {
                "type": "job_end",
                "episode": job.episode.episode_id,
                "process": job.process,
                "key": job.key,
                "attempt": state.attempts,
                "outcome": state.outcome,
                "reason": state.reason,
                "artifact": state.artifact,
                "wall_seconds": round(state.wall_seconds, 3),
                "bytes": state.bytes_published,
                "t": time.time(),
            }
        )


def running_slot_full(running: Mapping[Any, Any], workers: int) -> bool:
    """Whether every worker already has a job."""
    return len(running) >= workers
