<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Episode batch processing

This application is a client of the [Data Quality SDK](../README.md): each SDK criterion and gate is a process here.
A gate requires its member criteria, so their products are cached and reused, and the gate scores from them. Run
it from the repository root with `python -m data_quality_toolkit.batch_processing` (shown below as `episode-batch`).

`episode-batch` scans a tree of recorded episodes, freezes the list, and runs selected processes over every
episode with caching, resume and progress. Each process publishes named artifacts that later processes, reviewers
and viewers can open. Source recordings are only ever read.

```sh
episode-batch processes
episode-batch run /data/recordings --process timing --profile profile.json --work-dir /data/batch
episode-batch resume RUN_ID --work-dir /data/batch
```

`run` accepts a recordings tree, a single episode, or a collection manifest (a JSON list of paths or of objects
with `source` and optional `id`). `--profile` supplies a legacy profile file or a per-gate benchmark directory (see the SDK README); the
owning gate's configuration digest is part of every revision. A legacy profile is saved in the run manifest, which `resume` reads; a per-gate benchmark stores only the original path and digest, so `resume` needs the benchmark files and assets to remain available and unchanged. `--option process.option=value`, `--workers`, `--retries` and `--run-id` adjust
a run.

## What runs

- **Scan first.** The whole tree is walked before any job starts. A directory holding a Zarr group with source
  groups that store `capture_time` is one episode and is not descended into; `.pending` takes and `.recording`
  bookkeeping are skipped, and so is the work directory. Duplicate references (including through links), conflicting
  ids and unreadable paths are recorded, and an unreadable path makes the run `incomplete_discovery`.
- **Plan.** Targets and their prerequisites are expanded per episode, each job once, and given a cache key. The
  plan prints, per process, jobs ready to run, verified cache hits and jobs missing required inputs.
- **Run.** One coordinator owns the run through an exclusive lock, schedules ready jobs on bounded workers, and
  is the only writer of `events.jsonl`, `summary.json` and the terminal. A job whose prerequisite did not produce
  a product is settled as `unavailable` without running. A raising job fails alone and is retried up to
  `--retries` times; retries are not counted in the progress denominator.
- **Outcomes.** `produced`, `reused`, `unavailable` (required evidence missing: not a failure) and `failed`. The
  exit status is 0 when the run is complete, 1 for failed or unsettled jobs, incomplete discovery or conflicting
  episode identities, 2 for a bad request, an empty scan, ambiguous episode ids or a `--work-dir` that overlaps a
  raw episode, 130 when interrupted.

## Storage

```text
WORK/runs/RUN_ID/run.json        frozen episode list, source revisions, targets, options, process revisions
WORK/runs/RUN_ID/events.jsonl    append-only job records; a torn final line is dropped on resume
WORK/runs/RUN_ID/summary.json    an entry for every episode and requested target, outcomes, artifact paths
WORK/artifacts/<episode>/<process>/<key>/   published products with a manifest.json
```

A product's key covers the process and its implementation and schema revisions, the effective options, the
episode's source revision and the keys of the prerequisites it used. Workers write to a staging directory on the
same filesystem; publishing validates the payloads and manifest and renames the directory atomically under a
per-key lock, so a directory without a valid manifest is never a result. Changing a downstream option reruns only
the jobs whose key changed.

`resume` reloads the frozen manifest, replays complete event records, keeps a recorded success only if its
product still verifies, keeps unavailable and failed outcomes, and requeues anything outstanding. An episode whose
source files changed since planning fails its outstanding jobs with that reason. A new `run` discovers added
episodes.

## Adding a process

Register a `ProcessDefinition` (name, implementation and schema revisions, `requires`, `options`, a `run`
function and optionally `criterion_inputs`). `run` receives a `JobContext` (episode, effective options, prerequisite
products, a private output directory) and returns a `ProcessResult` listing its payloads, coverage and metadata.
It raises `ProcessUnavailable` when required evidence is missing. Processes do not walk directories, draw to the
terminal or write run state.

Shipped: `inventory` (sources, row counts, time spans and which optional evidence an episode stores, without
decoding video). Device quality criteria and hand-video generation are separate processes that build on this
framework.

## Limits

Local files only; S3 discovery is a future extension to the scan step. Workers are threads, so a process doing
heavy native work should release the interpreter lock or be run with `--workers 1`. A source revision fingerprints
every file of the episode, chunks included (names, sizes, modification times), not file contents.
