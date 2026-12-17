<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Data Quality SDK

Evaluates saved episodes with named **criteria** and **gates**. Recordings are read in place: nothing is converted,
re-recorded or annotated. A measurement a recording cannot support is reported `unavailable`, never as a pass.

## Quick start

Run from the repository root (`PYTHONPATH=.`). `profile.json` is a [profile](#profile); omit it for the default.

```python
import asyncio
from data_quality_toolkit import sdk


async def main():
    dataset = sdk.open_dataset("/data/recordings", profile="profile.json")
    criterion = await dataset.get_criterion("minimum_camera_rate").run(episode_id="session_1/episode_0")
    gate = await dataset.get_gate("timing").run(episode_id="session_1/episode_0")
    print(criterion["status"], criterion["level"], criterion["score"])
    print(gate["status"], gate["verdict"], gate["composite_score"], gate["explanation"])


asyncio.run(main())
```

## Entry points

| Call | Input | Returns | Raises |
|---|---|---|---|
| `sdk.open_dataset(source, profile=None)` | A tree of episodes, one episode, a collection manifest or a `dataset.json`; a `Profile`, its JSON dict, a path to a JSON file, or `None` for the default profile | `Dataset`: the episode list, frozen in discovery order, and a `revision` hash of the episode ids and file revisions | `ValidationError` if no episode is found or the profile is invalid |
| `sdk.list_criteria()`, `sdk.list_gates()` | none | Descriptors (purpose, evidence needed, metrics, score formula, and each criterion's JSON Schema) without opening an episode | none |
| `dataset.get_criterion(id)`, `dataset.get_gate(id)` | A criterion or gate id | `Criterion` or `Gate` | `ValidationError` for an unknown id |
| `criterion.run(episode_id=None, shard_id=None)` and `gate.run(...)` (async) | An episode id, a shard id, or both | One episode: its result. A shard: `{"dataset_revision", "shard_id", "episodes": [{"episode_id", "result"}]}` in manifest order; an empty shard gives an empty list | `ValidationError`, before any episode is evaluated, for no identifier, an unknown or ambiguous episode, an episode outside the named shard, an unknown shard, or a shard on a dataset that has none |

Evaluation never raises for a bad episode. A recording that cannot be read or has no timestamps gives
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
- `source` records the episode revision and the reader, so a result is the same through the SDK, a shard run and the
  batch application.

## Profile

`Profile` is data: per-stream `required` (default true) and `expected_hz`, optional `camera_streams` (the cameras the
camera-rate criterion measures), `minimum_rate_threshold` (default 0.86) and `minimum_levels` (must-have criteria:
criterion id to the lowest level that counts as met). A malformed profile, an unknown field or an
impossible value raises `ValidationError`; opening a dataset also refuses a must-have that names an unregistered
criterion or exceeds that criterion's top level.

Camera names and configured rates are resolved in this order, and the evidence names which one was used:

1. the profile (`camera_streams`, each stream's `expected_hz`), recorded as `profile:<profile_id>`;
2. the recording's own configuration, a `config.yaml` inside the episode directory or beside it, whose
   `video_sources` give the camera names and whose `record_fps` (per source, else `recording.record_fps`) gives the
   rates, recorded as `recorded_config:<path>@<digest>`.

A camera with neither is unassessed. The sidecar is part of the episode revision, so editing it invalidates cached
results.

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
  native episode to the criteria. A gate registers its processors (`sdk.preparation.Processor`: `parse`, `assets`,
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

Both criteria read each stream's capture timestamps in recorded order, or its receive timestamps when it has no capture
timestamps; the evidence names the field used.

- **`timestamp_integrity`:** per stream, counts non-finite, repeated and reversed timestamps. Score is the fraction
  of clean rows. Level 2 whenever it completes: defects lower the score and are listed in `advisories`, never as a lower
  level.
- **`minimum_camera_rate`:** for each declared camera that is present, the measured rate is
  `(n - 1) / (last - first)` over its timestamps as recorded, every row counting toward `n`, or 0 with fewer than two
  rows or a non-positive span. A camera whose first or last timestamp is not finite has no defined rate and is
  unassessed.
  Score is the lowest measured/configured ratio, capped at 1. Level 0 if any camera is strictly below the minimum rate
  threshold (`minimum_rate_threshold` x its configured rate), else level 2. Evidence lists each camera's rates, target,
  threshold and their source. A
  camera without a configured rate is unassessed; if none can be assessed the result is `unavailable`.
- **`timing` gate:** composite is the lower of the two scores; the verdict follows the readiness rule above. If a
  member is unavailable, or a required stream or camera cannot be assessed, the composite is `null`, the verdict is
  `Incomplete` and `coverage.missing_evidence` lists why.
  `limiting` names the member (and camera) with the lowest score; `advisories` lists non-scoring findings.
  A gate scores only the pinned members' valid results for one episode, revision, reader and profile (its id and the digest of its settings), and
  raises `ValidationError` otherwise.

## Joint quality gate and EgoCap-to-LeRobot conversion

`joint_quality` asks whether a recorded movement can be followed by a robot as smooth commands within its limits.
It converts one EgoCap episode with `convert_episode_to_lerobot` (`sdk/conversion/`), then scores four motion criteria:
`wrist_pose_fidelity`, `hand_articulation_fidelity`, `command_smoothness` and `joint_feasibility`. Source defects (dropouts, freezes, clock gaps) are graded by the Tracking and Timing checks;
the criteria here only name the stream and interval in their evidence. Left-right placement is a diagnostic in
`wrist_pose_fidelity`, computed from the same residuals.

```python
from data_quality_toolkit.sdk import convert_episode_to_lerobot

result = convert_episode_to_lerobot(
    "/data/session/episode_0",
    output_dir="/exports/touch_000",
    robot_profile="/configs/robot.yaml",
    solver="ic",
    fps=30,
)
```

Select it like any gate (`--process joint_quality`). The profile enables it with a `joint_quality` object:
`robot_profile` (a YAML file naming the URDF, `base_link`, `tool_frames`, `arm_joints` and `hand_joints` per side,
`base_from_camera`, `align_gravity`, replay limits), `solver`, `fps` (output rate of a raw episode), optional
`budgets` and `optional_members`, and `commands`: `"published"` (default) scores the joint rows reopened from the published
dataset, so writer defects show; `"mapping"` scores the in-memory commands.
Published datasets are written once per result under `export_dir`/`cache_dir`. Without the object every member is
`unavailable`.

- Targets are computed once from the recorded poses and the session's `head_camera_extrinsics.json` and
  `wrist_calibration_offsets.json` (`pose_source` must be `openxr`); the conventions are in `conversion/targets.py`.
- Arm commands are evaluated with the NumPy forward kinematics in `conversion/kinematics.py`, never the arm solver's
  own model. Finger commands are evaluated with the Sharpa hand model's Pinocchio forward kinematics (`ic` only).
- Solvers are a name-to-factory registry (`conversion/solvers.py`). `ic` solves the arms and the fingers (public Sharpa hand
  kinematics, `robotic_grounding`, imported lazily; a missing install reports the evidence unavailable) and is the
  solver to select when `hand_articulation_fidelity` must be scored. `dls` solves the arms and takes hand angles from
  an optional callable; without one the hand criterion is `unavailable`, so list it under `optional_members`.
- `hand_articulation_fidelity` runs the hand model's forward kinematics on the emitted finger angles and compares the
  compared sites (thumb MCP and tip, and PIP and tip of each finger) with their scaled landmark targets, per side.
- Writing or reading LeRobot Parquet needs `pyarrow`; the rest of the SDK does not.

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

`sdk/` holds the public API, readers, criteria and gates; [`batch_processing`](batch_processing/README.md) runs the
same criteria over a tree with caching and resume. The native Zarr reader ships; a reference names its reader.
Shard selection reads `dataset.json` (`{"shards": {"shard_00": ["episode_a", "episode_b"]}}`, paths relative to the file).

The proposed criterion catalog and reference dataset are described in [BENCHMARK_PROPOSAL.md](BENCHMARK_PROPOSAL.md).

Tests: `cd data_quality_toolkit && python -m pytest`. The `tests/human1m` suite needs the `human1m` extra
(`uv sync --extra human1m`) and `ffmpeg`/`ffprobe` on `PATH`; it is skipped when they are missing.
