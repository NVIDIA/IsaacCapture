<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Data Quality SDK

Evaluates Human-1M episodes with named **criteria** and **gates**. Deliveries are read in place through
[`human1m.reader`](human1m/reader/README.md): nothing is re-recorded or annotated. The SDK and batch application read
Human-1M only; convert a native recording first with `egocap-to-human1m`. A measurement the delivery cannot support is
reported `unavailable`, never as a pass.

## Quick start

Run from the repository root (`PYTHONPATH=.`). `profile.json` is a [profile](#profile); omit it for the default.

```python
import asyncio
from data_quality_toolkit import sdk


async def main():
    dataset = sdk.open_dataset("/data/delivery", profile="profile.json")
    criterion = await dataset.get_criterion("timestamp_integrity").run(episode_id="episode_0")
    gate = await dataset.get_gate("timing").run(episode_id="episode_0")
    print(criterion["status"], criterion["level"], criterion["score"])
    print(gate["status"], gate["verdict"], gate["composite_score"], gate["explanation"])


asyncio.run(main())
```

## Entry points

| Call | Input | Returns | Raises |
|---|---|---|---|
| `sdk.open_dataset(source, profile=None, version=None)` | A Human-1M delivery or one shard directory; a `Profile`, its JSON dict, a path to a JSON file, or `None` for the default profile; `version` picks a delivery version directory (`latest_complete` or a name) | `Dataset`: the episode references (each holding the reader's frozen locator), in shard and stored order, and a `revision` hash of the episode ids and revisions | `ValidationError` if no Human-1M episode is found, two shards claim one `episode_id`, or the profile is invalid |
| `sdk.list_criteria()`, `sdk.list_gates()` | none | Descriptors (purpose, evidence needed, metrics, score formula, and each criterion's JSON Schema) without opening an episode | none |
| `dataset.get_criterion(id)`, `dataset.get_gate(id)` | A criterion or gate id | `Criterion` or `Gate` | `ValidationError` for an unknown id |
| `criterion.run(episode_id=None, shard_id=None)` and `gate.run(...)` (async) | An episode id, a shard id, or both | One episode: its result. A shard: `{"dataset_revision", "shard_id", "episodes": [{"episode_id", "result"}]}` in manifest order; an empty shard gives an empty list | `ValidationError`, before any episode is evaluated, for no identifier, an unknown or ambiguous episode, an episode outside the named shard, an unknown shard, or a shard on a dataset that has none |

Evaluation never raises for a bad episode. A delivery that cannot be read or lacks the needed evidence gives
`status: "unavailable"` with the reason in `diagnostic`; an unexpected failure gives `status: "error"`. Work runs in
threads, with a fixed bound on a shard run, so calls overlap without blocking the event loop.

## Result

Scores are unitless fractions; each descriptor's `score_interpretation` says what its number represents, and the raw
metrics carry their own units.

Every result a criterion, gate or `evaluate_criterion` returns is validated against its descriptor's JSON Schema
(Draft 2020-12) before the caller sees it, whatever its status. A result that fails validation is replaced by an
`error` result that says so; `apply_gate_rule` raises `ValidationError` instead, because it has no episode to report on.

- `status`: `completed`, `unavailable` or `error`.
- A **criterion** reports an exact `score` (0 to 1) and a `level`: a small integer defined by the descriptor's `levels`
  rubric, where 0 is not met and the highest is fully met. Both are `null` unless the criterion completed.
  Non-scoring findings go in `advisories`; a criterion carries no verdict.
- A **gate** reports the readiness `verdict` (`Ready`, `Partial`, `Not Ready` or `Incomplete`) and a
  `composite_score`. `Incomplete` when a member could not be assessed, even if another member is at level 0 (those
  stay listed in `failed_criteria`, so a caller can reject at once); else `Not Ready` if a member is at level 0;
  else `Ready` if every member is at its top level, otherwise `Partial` (unreachable for the two shipped binary
  criteria under a valid profile). Members below a profile must-have minimum are listed in `must_have_unmet` whatever
  the verdict. The rule is `sdk.gates.readiness.readiness` and every gate rule uses it.
- `metrics` and `evidence` hold the measurements and name the streams behind the score.
- `source` records the episode revision (the shard revision and the episode's row bounds) and the reader adapter, so a
  result is the same through the SDK, a shard run and the batch application. A reference whose shard has changed or
  moved since discovery is stale: its result is an `error` naming the stale reference.

## Profile

`Profile` is data: per-stream `required` (default true) and `expected_hz`, optional `camera_streams` (the cameras the
camera-rate criterion measures), `minimum_rate_threshold` (default 0.86) and `minimum_levels` (must-have criteria:
criterion id to the lowest level that counts as met). A malformed profile, an unknown field or an
impossible value raises `ValidationError`; opening a dataset also refuses a must-have that names an unregistered
criterion or exceeds that criterion's top level.

Camera names and configured rates come from the profile only (`camera_streams`, each stream's `expected_hz`).
Nominal frame rates in a delivery are never used as a target or a measurement.

## Benchmark configuration by gate

A benchmark directory holds a small `profile.json` and one file per enabled gate; the SDK registry still defines
gate ids, members and rule versions. Pass its path (or `profile.json`) wherever a profile is accepted, to
`open_dataset(source, profile=...)` and to `episode-batch run --profile`.

```text
benchmark/
  profile.json          {"schema_version": 2, "profile_id": "capture-benchmark/v1"}
  gates/timing.json     one file per gate, named by its gate id; presence enables the gate
  models/...            assets a gate file references, kept inside this directory
```

A gate file carries `schema_version` (1), the gate's own settings, `minimum_levels` (only that gate's members) and
an optional `preprocessing` object. `gates/timing.json` takes `streams`, `camera_streams` and
`minimum_rate_threshold` as in the profile; `benchmarks/default/` reproduces the default profile. A gate the
benchmark has no file for returns `unavailable` ("not configured by profile ...").

- **File references** resolve against the file that declares them, must stay inside the benchmark directory and
  must exist, so a directory can be moved intact. Invalid configuration raises `ValidationError` naming the file
  and field.
- **Preparation.** Every gate has a preprocessing stage: resolve configuration, prepare the episode once, run the
  member checks, apply the gate rule. Omitting `preprocessing` selects the pass-through processor, which hands the
  Human-1M episode to the criteria. A gate registers its processors (`sdk.preparation.Processor`: `parse`, `assets`,
  `episode_dependencies`, `build`, `load`) with `register_gate(descriptor, rule, GateSettings(...))`, and the file
  selects one with `"preprocessing": {"processor": "<id>", ...}`. The product is built once per episode and
  identity, published atomically, and shared by a whole-gate run and a direct criterion run. `Processor.assets`
  returns every file the processor reads, including files its own files name, so nested references are pinned
  without a generic scanner; `episode_dependencies` covers per-episode inputs outside the episode directory.
- **Identity.** A gate's configuration digest covers its effective settings, rule and member versions and the
  contents of every referenced asset. Results and cached products are keyed by it, so editing one gate's file
  leaves other gates' results reusable. The preparation digest covers only the processor, its settings and the
  assets it reads: changing a threshold reruns scoring against the same product; changing a processor setting or an
  asset rebuilds it. A legacy `Profile` still applies to every gate with its whole-profile digest.
- **Batch.** A transforming gate adds a `<gate>_prepare` process that its criteria require. `run` loads the benchmark once and
  builds its registry from that in-memory configuration, so editing a gate file mid-run changes nothing. The run
  records the benchmark directory and its digest; `resume` reloads it once and refuses, before using any cached
  result, if a gate file or asset is missing, invalid or changed, so a run cannot be resumed after its
  benchmark moves. A criterion has one owning gate (the first registered); reusing it in another gate is refused under a
  per-gate configuration.

## Criteria and the timing gate

The two criteria judge different evidence and are never substituted for each other.

- **`timestamp_integrity` (scope: delivered observation time):** reads the delivered per-row `timestamp` of the
  `observation` stream through `Episode.read`; it opens no MP4. Each stream's `basis` (field, unit, clock,
  provenance, scope) is in the evidence. Per stream, counts non-finite, repeated and reversed timestamps. Score is the
  fraction of clean rows. Level 2 whenever it completes: defects lower the score and are listed in `advisories`,
  never as a lower level. It says nothing about when a sensor sampled.
- **`minimum_camera_rate` (scope: acquisition):** needs each camera's acquisition timing summary (the optional
  `camera_timing.parquet` of a shard: samples recorded and first and last capture time; format in
  [human1m/extensions.md](human1m/extensions.md)) and a configured rate from
  the profile. A delivery without acquisition evidence is `unavailable` with that reason and the coverage
  (cameras declared, cameras with qualified acquisition times, cameras assessed); delivered rows, video playback times and
  nominal frame rates are not substituted. For each declared camera with a qualified summary, the measured rate is
  `(n - 1) / (last - first)` for `n` samples recorded over the camera's own span, or 0 with fewer than two samples or a
  non-positive span. A camera whose capture times are not qualified (receive-only or an unknown clock) is unassessed
  with the summary's reason. The summary gives an average rate: it cannot show gaps, bursts or jitter. Damaged
  acquisition evidence makes this criterion an error and leaves `timestamp_integrity` unaffected.
  Score is the lowest measured/configured ratio, capped at 1. Level 0 if any camera is strictly below the minimum rate
  threshold (`minimum_rate_threshold` x its configured rate), else level 2. Evidence lists each camera's rates, target,
  threshold and their source. A
  camera without a configured rate is unassessed; if none can be assessed the result is `unavailable`.
- **`timing` gate:** composite is the lower of the two scores; the verdict follows the readiness rule above. If a
  member is unavailable, or a required stream or camera cannot be assessed, the composite is `null`, the verdict is
  `Incomplete` and `coverage.missing_evidence` lists why.
  `limiting` names the member (and camera) with the lowest score; `advisories` lists non-scoring findings.
- **`real_data` gate:** one member, `no_mock_data`. The verdict is `Not Ready` when the episode's shard records
  `isaac_capture_extensions.recorded_with_mock_data: true` in `info.json`, and `Ready` otherwise; a shard without
  the entry is taken to hold no mock data. When the member is unavailable or errors, the verdict is `Incomplete`
  and the diagnostic names why.

A gate scores only the pinned members' valid results for one episode, revision, reader and profile (its id and the digest of its settings), and
raises `ValidationError` otherwise.

## The `joint_quality` gate

It asks whether a configured robot can follow the hands recorded in a Human-1M episode. The episode is the only
input: the `retarget` preprocessing reads the camera pose and the 21 hand joints per side, builds wrist targets in
the robot base and palm-local finger targets, solves arm joints (damped least squares) and finger joints (the public
Sharpa hand kinematics), and four members score the result per side, taking the weaker side:

- `wrist_pose_fidelity`: commanded forward kinematics against the wrist target (position and rotation limits).
- `hand_articulation_fidelity`: finger forward kinematics of the emitted angles against the scaled palm-local targets.
- `command_smoothness`: joint velocity and acceleration over the delivered intervals.
- `joint_feasibility`: emitted joint positions against the model's bounds.

The gate describes the robot's fit to the supplied motion, not the accuracy of the human tracking. Targets are
`base_from_camera0 @ inverse(world_from_camera(0)) @ world_from_camera(t) @ camera_from_joint0(t) @ wrist_from_tool`:
the first camera pose is the reference, so an operator who walks away from it asks for wrist positions the fixed
base cannot reach. `base_from_camera0` and `wrist_from_tool` are benchmark settings stated in the gate file; no
convention is inferred. Rows without a usable observation are not eligible, rows with a target the solver cannot
reach fail, and intervals that do not advance or exceed `maximum_gap_s` carry no weight. A finger backend that is
not installed makes the finger members, smoothness and feasibility `unavailable`, and wrist fidelity is still
measured.

`benchmarks/joint_quality/` is a reproducible example. Stage the robot model beside it before use, because assets
must stay inside the benchmark directory:

```bash
cp -r data_quality_toolkit/benchmarks/joint_quality /path/to/bench && mkdir /path/to/bench/robot
cp deps/third_party/unitree_h2_plus/H2_Plus.urdf deps/third_party/unitree_h2_plus/LICENSE /path/to/bench/robot/
```

Finger solving needs the optional `grounding` dependencies and the `robotic_grounding` package; the limits in the
example (20 mm and 10 degrees, 15 mm, 0.85 and 0.95 fractions, 6 rad/s and 60 rad/s^2) are explicit example
evaluation settings, not certified hardware limits.

## Adding a criterion and pinning it in a gate

A criterion is a descriptor plus a pure function from the episode's timestamps and the profile to the outcome fields.

```python
from data_quality_toolkit import sdk

DESCRIPTOR = sdk.CriterionDescriptor(
    id="stream_count",
    version="1.0",
    purpose="Counts the streams an episode recorded.",
    requires=("a timestamp array per stream",),
    optional=(),
    metrics={"streams": sdk.MetricSpec("integer", "Streams recorded", "streams", "always present", 0)},
    score_formula="score = 1 if any stream was recorded, else unavailable.",
    levels={0: "not met", 2: "met"},
)


def compute(data, profile):
    return {
        "status": "completed",
        "score": 1.0,
        "level": 2,
        "metrics": {"streams": len(data.timestamps)},
        "evidence": {"streams": sorted(data.timestamps)},
    }


GATE = sdk.GateDescriptor(
    id="inventory",
    version="1.0",
    purpose="Streams are present.",
    members={"stream_count": "1.0"},
    gate_rule_id="inventory_gate_rule",
    gate_rule_version="1.0",
    scoring_rule="composite = stream_count's score.",
    min_coverage="stream_count completed",
)


def gate_rule(members, profile):
    member = members["stream_count"]
    return sdk.gate_result(
        GATE,
        members,
        profile,
        status="completed",
        verdict="Ready" if member["level"] == 2 else "Not Ready",
        composite_score=member["score"],
        explanation="stream_count reported",
    )


sdk.register_criterion(DESCRIPTOR, compute)
sdk.register_gate(GATE, gate_rule)
```

A registered criterion appears in `sdk.list_criteria()`, runs through `criterion.run`, and becomes a batch process. A gate's
members must be registered at the pinned versions, and a changed behaviour needs a new version.

## Layout

`sdk/` holds the public API, readers, criteria and gates (`sdk/retarget/` is the `joint_quality` preparation); [`batch_processing`](batch_processing/README.md) runs the
same criteria over a tree with caching and resume. One adapter, `sdk/readers/human1m.py`, maps the reader to the SDK's evidence, and `sdk/discovery.py` discovers
deliveries for both the SDK and the batch application. Each shard directory is a shard id, and several episodes may
share a shard; selecting a shard id runs its episodes in stored order. The timing gate is `Incomplete` for a delivery
without a camera timing summary, because the camera-rate member cannot be assessed.

The proposed criterion catalog and reference dataset are described in [BENCHMARK_PROPOSAL.md](BENCHMARK_PROPOSAL.md).

Tests: `cd data_quality_toolkit && python -m pytest`. The `tests/human1m` suite needs the `human1m` extra
(`uv sync --extra human1m`) and `ffmpeg`/`ffprobe` on `PATH`; it is skipped when they are missing.
