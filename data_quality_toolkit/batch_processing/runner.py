# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The coordinator: schedules ready jobs on bounded workers and is the only writer of run state.

Workers run one job each and return a value; they never touch the event log, the summary or the terminal. A
slow or failed job leaves unrelated jobs runnable. A job whose prerequisite did not produce a product is settled
as unavailable without running.
"""

from __future__ import annotations

import heapq
import time
import traceback
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

from ..sdk.readers.human1m import ShardScope
from .artifacts import ArtifactStore
from .planner import Job, Plan, current_job_source, inputs_for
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
    #: Jobs still without an outcome, per episode; an episode settles when its count reaches zero.
    unfinished: dict[str, int] = field(default_factory=dict)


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
        restored = self._restore_handles(plan, result, handles)
        counts = Counts(len(plan.jobs), 0, len(jobs))
        for state in result.states.values():
            counts.outcomes[state.outcome] += 1
        remaining = {job.ident: job for job in jobs if job.ident not in result.states}
        for job in remaining.values():
            result.unfinished[job.episode.episode_id] = result.unfinished.get(job.episode.episode_id, 0) + 1
        counts.episodes_settled = len(plan.jobs) - len(result.unfinished)
        running: dict[Future[Any], tuple[Job, int, float]] = {}
        pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="batch")
        self._begin(remaining, result)
        self._track_restored(restored)
        try:
            self._admit_initial(remaining, result, handles, counts)
            while self._ready or running:
                self._dispatch(running, result, handles, counts, pool)
                self.progress.run(counts)
                if not running:
                    break  # nothing runs and nothing is runnable: whatever remains stays unsettled
                done, _ = wait(running, timeout=0.2, return_when=FIRST_COMPLETED)
                for future in done:
                    job, attempt, started = running.pop(future)
                    self._finish(job, attempt, started, future, running, result, handles, counts, pool)
        except KeyboardInterrupt:
            result.interrupted = True
            for future in running:
                future.cancel()
        finally:
            pool.shutdown(wait=True)
            # Jobs that were already running when the interrupt arrived finished; record those that did.
            for future, (job, attempt, started) in list(running.items()):
                if future.done() and not future.cancelled():
                    self._finish(job, attempt, started, future, {}, result, handles, counts, None)
            for path in list(self._held):
                self._close_shard(path, result, counts)
            # Shards that never ran a job (fully restored or cache-only) are checked here, not in _close_shard.
            stale = self._scope.release_all()
            for path in list(self._reused):
                self._demote_stale_reuse(path, stale, result, counts)
            counts.active = []
            self.progress.run(counts, final=True)
        return result

    def _restore_handles(
        self, plan: Plan, result: RunResult, handles: dict[str, dict[str, ArtifactHandle]]
    ) -> list[Job]:
        """Rebuild the products of jobs settled before this attempt, so dependents can consume them.

        A recorded success whose product no longer verifies is unsettled again rather than trusted. Returns the
        jobs whose success was kept.
        """
        restored = []
        for job in plan.all_jobs():
            state = result.states.get(job.ident)
            if state is not None and state.outcome in ("produced", "reused"):
                handle = self.store.lookup(job.episode.episode_id, job.process, job.key, job.outputs)
                if handle is None:
                    del result.states[job.ident]
                else:
                    handles.setdefault(job.episode.episode_id, {})[job.process] = handle
                    restored.append(job)
        return restored

    def _track_restored(self, restored: list[Job]) -> None:
        """Check restored successes at release like reused ones: a source change during this run fails them."""
        for job in restored:
            self._scope.note(job.episode)
            self._reused.setdefault(job.episode.path, []).append(job)

    def _begin(self, remaining: dict[tuple[str, str], Job], result: RunResult) -> None:
        """Index once what scheduling needs: unsettled prerequisites, dependents and jobs left per shard."""
        self._scope = ShardScope()
        # Runnable jobs ordered by shard, then plan position: a shard's jobs finish, and the shard is released,
        # before the next shard's jobs start, however the plan interleaves them.
        self._ready: list[tuple[tuple[int, int], Job]] = []
        shard_rank: dict[Any, int] = {}
        self._priority = {}
        for i, (ident, job) in enumerate(remaining.items()):
            self._priority[ident] = (shard_rank.setdefault(job.episode.path, len(shard_rank)), i)
        self._waiting: dict[tuple[str, str], int] = {}
        self._dependents: dict[tuple[str, str], list[Job]] = {}
        self._shard_left: dict[Any, int] = {}
        # Prepared, not yet visible products per shard, held until the shard's last job ran and its source
        # revision was checked again.
        self._held: dict[Any, list[tuple[Job, int, ArtifactHandle, float]]] = {}
        # Jobs settled from a cache hit or restored from an earlier attempt, per shard: their source is checked
        # again when the shard is released.
        self._reused: dict[Any, list[Job]] = {}
        self._prepared: set[tuple[str, str]] = set()
        for ident, job in remaining.items():
            unsettled = [dep for dep in job.requires if (ident[0], dep) not in result.states]
            self._waiting[ident] = len(unsettled)
            for dep in unsettled:
                self._dependents.setdefault((ident[0], dep), []).append(job)
            self._shard_left[job.episode.path] = self._shard_left.get(job.episode.path, 0) + 1
        self._pending = remaining

    def _admit_initial(
        self,
        remaining: dict[tuple[str, str], Job],
        result: RunResult,
        handles: dict[str, dict[str, ArtifactHandle]],
        counts: Counts,
    ) -> None:
        for ident, job in list(remaining.items()):
            if self._waiting.get(ident) == 0 and ident in self._pending:
                self._admit(job, result, counts)

    def _admit(self, job: Job, result: RunResult, counts: Counts) -> None:
        """A job whose prerequisites are all settled: settle it as unavailable, or queue it to run."""
        blocked = next(
            (
                dep
                for dep in job.requires
                if (job.ident[0], dep) not in self._prepared
                and result.states[(job.ident[0], dep)].outcome not in ("produced", "reused")
            ),
            None,
        )
        if job.unavailable is not None:
            self._settle(job, JobState("unavailable", reason=job.unavailable, key=job.key), result, counts)
        elif blocked is not None:
            reason = f"prerequisite {blocked} {result.states[(job.ident[0], blocked)].outcome}"
            self._settle(job, JobState("unavailable", reason=reason, key=job.key), result, counts)
        else:
            heapq.heappush(self._ready, (self._priority[job.ident], job))

    def _dispatch(
        self,
        running: dict[Future[Any], tuple[Job, int, float]],
        result: RunResult,
        handles: dict[str, dict[str, ArtifactHandle]],
        counts: Counts,
        pool: ThreadPoolExecutor,
    ) -> None:
        """Start queued jobs while a worker is free; a job that settles on the spot may queue its dependents."""
        while self._ready and len(running) < self.workers:
            self._start(heapq.heappop(self._ready)[1], running, result, handles, counts, pool)

    def _start(
        self,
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
        hit = self.store.lookup(episode_id, job.process, job.key, job.outputs)
        if hit is not None:
            handles.setdefault(episode_id, {})[job.process] = hit
            self._scope.note(job.episode)
            self._reused.setdefault(job.episode.path, []).append(job)
            self._settle(job, JobState("reused", key=job.key, artifact=str(hit.directory)), result, counts)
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
        """Worker body: run the process into a staging directory and prepare its product. Raises on any failure.

        The product stays in staging, usable by dependents of this run, until the coordinator commits it."""
        definition = self.registry.get(job.process)
        staged = self.store.stage()
        try:
            output = definition.run(JobContext(job.episode, job.options, inputs, staged, self._scope))
            if current_job_source(definition, job.episode) != job.source:
                raise RuntimeError(
                    f"the inputs of {job.process} for {job.episode.episode_id} changed while it was running; "
                    "nothing was published. Resume the run to plan it again"
                )
            return self.store.prepare(
                staged,
                episode_id=job.episode.episode_id,
                process=job.process,
                key=job.key,
                result=output,
                outputs=job.outputs,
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
        job: Job,
        attempt: int,
        started: float,
        future: Future[Any],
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
                job, JobState("unavailable", attempt, str(exc), job.key, wall_seconds=wall), result, counts
            )
            return
        except Exception as exc:  # noqa: BLE001 -- any error in a process is that job's failure, never the run's
            if attempt <= self.retries and pool is not None:
                self._start(job, running, result, handles, counts, pool, attempt + 1)
                return
            diagnostic = "".join(traceback.format_exception(exc))[-_DIAGNOSTIC_LIMIT:]
            self._settle(job, JobState("failed", attempt, diagnostic, job.key, wall_seconds=wall), result, counts)
            return
        handles.setdefault(episode_id, {})[job.process] = handle
        self._held.setdefault(job.episode.path, []).append((job, attempt, handle, wall))
        self._prepared.add(job.ident)
        self._unblock(job, result, counts)
        self._executed(job, result, counts)

    def _settle(self, job: Job, state: JobState, result: RunResult, counts: Counts) -> None:
        """Record the terminal outcome of a job that published nothing and let its dependents proceed."""
        self._record(job, state, result, counts)
        self._unblock(job, result, counts)
        self._executed(job, result, counts)

    def _record(self, job: Job, state: JobState, result: RunResult, counts: Counts) -> None:
        """Record a job's terminal outcome in the log, the result and the progress counts."""
        result.states[job.ident] = state
        counts.outcomes[state.outcome] += 1
        left = result.unfinished.get(job.episode.episode_id, 0) - 1
        if left > 0:
            result.unfinished[job.episode.episode_id] = left
        else:
            result.unfinished.pop(job.episode.episode_id, None)
            counts.episodes_settled += 1
        self._log_end(job, state)

    def _unblock(self, job: Job, result: RunResult, counts: Counts) -> None:
        """Admit each dependent whose last prerequisite this job was."""
        self._pending.pop(job.ident, None)
        for dependent in self._dependents.pop(job.ident, ()):
            self._waiting[dependent.ident] -= 1
            if self._waiting[dependent.ident] == 0:
                self._admit(dependent, result, counts)

    def _executed(self, job: Job, result: RunResult, counts: Counts) -> None:
        """The job will not read its shard again; the shard closes after its last job."""
        path = job.episode.path
        self._shard_left[path] -= 1
        if self._shard_left[path] == 0:
            self._close_shard(path, result, counts)

    def _log_end(self, job: Job, state: JobState) -> None:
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

    def _demote_stale_reuse(
        self, path: Any, stale: dict[str, str], result: RunResult, counts: Counts
    ) -> set[tuple[str, str]]:
        """Fail the reused or restored products of episodes whose source changed; the jobs failed."""
        demoted = set()
        for job in self._reused.pop(path, ()):
            outcome = result.states[job.ident].outcome
            if job.episode.episode_id in stale and outcome in ("produced", "reused"):
                reason = f"source changed while the run was running: {stale[job.episode.episode_id]}"
                counts.outcomes[outcome] -= 1
                counts.outcomes["failed"] += 1
                result.states[job.ident] = JobState("failed", 0, reason, job.key)
                self._log_end(job, result.states[job.ident])
                demoted.add(job.ident)
        return demoted

    def _close_shard(self, path: Any, result: RunResult, counts: Counts) -> None:
        """Release the shard, then publish its held products in plan order, or fail them.

        A product of an episode whose source changed while the run read it is never published, nor is one whose
        prerequisite failed to publish."""
        stale = self._scope.release(path)
        failed: set[tuple[str, str]] = set()
        held = sorted(self._held.pop(path, ()), key=lambda entry: self._priority[entry[0].ident][1])
        failed.update(self._demote_stale_reuse(path, stale, result, counts))
        for job, attempt, prepared, wall in held:
            self._prepared.discard(job.ident)
            reason = None
            if job.episode.episode_id in stale:
                reason = f"source changed while the run was running: {stale[job.episode.episode_id]}"
            else:
                bad = next((dep for dep in job.requires if (job.ident[0], dep) in failed), None)
                if bad is not None:
                    reason = f"prerequisite {bad} was not published"
            handle = None
            if reason is None:
                try:
                    handle = self.store.commit(prepared, job.outputs)
                except Exception as exc:  # noqa: BLE001 -- a failed publish is that job's failure
                    reason = f"the product could not be published: {exc}"
            if handle is None:
                self.store.discard(prepared.directory)
                failed.add(job.ident)
                state = JobState("failed", attempt, reason, job.key, wall_seconds=wall)
            else:
                state = JobState(
                    "produced", attempt, None, job.key, str(handle.directory), wall, _directory_bytes(handle)
                )
            self._record(job, state, result, counts)
