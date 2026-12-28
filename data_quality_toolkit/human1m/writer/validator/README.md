<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Human-1M writer validation: API guide

The writer reports every problem it finds as an immutable **finding** passed to your `on_validation` callback. This guide covers how to choose how much the writer checks, what a finding contains, and what the writer guarantees about when and where the callback runs. The complete list of rules, with thresholds and example evidence, is the rule reference generated from the rule registry, published on the same page after this guide.

## Choose a validation level

Pass `validation_level` once, when you open the shard. Every episode and frame inherits it.

```python
from data_quality_toolkit.human1m.writer import begin_shard

shard = begin_shard(destination, config, validation_level="capture", on_validation=handle_finding)
```

| Level | What it adds | Use it for |
|---|---|---|
| `integrity` (default) | Input acceptance, media verification, write failures and the publication gates. Existing callers that omit the argument get exactly this. | Any recording. |
| `capture` | Integrity plus recording-health rules: free space at open, open-file progress, pose and hand quality, clock mapping and alignment, capture cadence and coverage, and take duration. Findings arrive as soon as their evidence exists, including when a video is submitted. | Live recording, where the operator needs early warning. |
| `audit` | Capture plus independent readback of the stored tables: the schema, the per-episode row counts, the stored numeric fields, and the data file's indices, episode bounds, file references, dictionary indices, subtask assignment and annotation tier. | Delivery verification. |

Pass `validation_policy="warn"` to run the same checks but report the publication blocks and the semantic value and timing
problems (`observation.invalid`, `timing.invalid`) as warnings that continue, keeping the value. These behave the same in
both policies: misuse (`UsageError`), values that cannot be stored, real write failures (encode, store, read back,
publish), the other refusals (`input_rejected`), and the blocks that keep the shard readable, which still block publication:
`video.missing`, `video.unreadable`, `video.codec.unrecognized`, `video.frame_count_mismatch`, `video.frame_parity`,
`video.capture_failed`, `frame.abandoned`, `writer.io_failed`, `episode.required_source` when a declared view was never
submitted, the `shard.*` close blocks, `episode.persisted_count`, the `audit.*` blocks and `shard.discard`. The default, `"strict"`, refuses and blocks as listed below.

Levels are cumulative and fixed for the shard's life. An unsupported value raises `UsageError` before anything is created, so no staging directory is left behind. Each rule code has exactly one minimum level; it runs once when the shard's level meets or exceeds that minimum and its evidence is available. A rule's severity and effect do not change with the level.

Omitting the callback changes no decision: rejections and publication gates behave as always.

Capture thresholds (free-space floor, stall time, stale age and so on) have defaults. Override any of them with the `capture_policy` mapping in the shard configuration; the supported names, units and defaults are tabulated at the end of the rule reference, and each rule's entry in the rule reference names its threshold.

```python
config = {
    "layout": "collection",
    "fps": 30,
    "views": ["observation.images.main"],
    "capture_policy": {"stall_s": 5.0},
}
```

**Migrating `freeze_tolerance` to `freeze_version` 2.** Version 2 reads `freeze_tolerance` as camera position in metres and compares orientation separately against `freeze_angle_rad`. A tolerance tuned for version 1, where one value bounded the largest position or quaternion component difference, may need a new value; set `freeze_version` to 1 to keep the old comparison.

## Errors and refused data

Invalid API configuration, arguments or call order raise; recording-data and health validation reports findings, while return values report the immediate checks and, only when requested, the completed longer checks.

**Raised, with no finding.** `UsageError` (a `ValueError`) marks a call the application should not make, whatever the data.

- Configuration: a malformed shard configuration, an unsupported `validation_level` or `validation_policy`, a bad `capture_policy` entry, or a non-callable callback.
- Call order: beginning an episode or frame while one is open, ending the shard while an episode is open, writing a field twice, using a closed shard, episode or finished frame, or shutting down from the callback.
- Arguments: an unknown view or field name, a wrong argument type, a `frame_index` that is not the next consecutive output index, or a missing, doubled or contradictory video submission (no reservation, already submitted, both or neither of `frame_count` and `failure_reason`, an invalid count).
- Destination: a shard destination or `.partial` directory that already exists, or whose parent is not a directory.

Two other exceptions are not misuse. `OSError` is raised for a real filesystem failure while creating staging or a video directory, and `BlockingIOError` from `begin_frame` means the bounded buffer is full: nothing was consumed, so retry.

**Findings, with a return value.** A call whose recorded data or health check fails consumes nothing, delivers a finding with effect `input_rejected` to your callback, and returns a value you can test at once:

| Call | Returns when refused | Findings |
|---|---|---|
| `begin_shard` | `None` | `storage.free_space` |
| `begin_episode` | `None` | `episode.metadata`, `episode.duplicate`, `calibration.inconsistent` |
| `begin_frame` | `None` | `frame.timestamp`, `timing.invalid` |
| `write` | `False` | `observation.invalid` |
| `frame.end()` | `False`; the frame stays open | `observation.missing`, `observation.invalid` |
| `submit_video_file` | `False` | `video.missing`, `timing.invalid` |
| `write_subtask` | `False` | `subtask.invalid` |
| `discard()` | `False` when cleanup failed | `shard.discard` |

On acceptance each returns the handle or `True`; `reserve_video_path` always returns the path. The finding says why. A refused call can be retried with corrected data, but `False` is not by itself a retry instruction: a rejected optional annotation or field can leave otherwise valid output, so inspect the result of each call rather than relying on the close to rediscover it. Whether a returned value means "accepted" or "failed" for an end call depends on waiting, described next.

## The callback and its finding

```python
def handle_finding(finding: ValidationFinding) -> None: ...
```

The callback receives one `ValidationFinding` per occurrence. Fields that do not apply are `None`.

| Field | Meaning and availability |
|---|---|
| `code`, `rule_version` | The rule and its version. Always set. |
| `message` | An explanation for the operator. For `video.capture_failed` it is exactly the `failure_reason` you supplied. |
| `severity` | `info`, `warning` or `error`. |
| `effect` | What the writer did: `continues` (processing carries on), `input_rejected` (the attempted call was refused: it consumed nothing and returned `False`, or `None` where it returns a handle or path) or `publication_blocked` (the shard cannot be published as verified). |
| `phase` | When the writer detected it: `declaration`, `observation`, `video`, `episode_close` or `shard_close`. |
| `destination` | The shard's final directory. Always set. |
| `episode_id`, `episode_index` | The episode, once one is open. `episode_index` is zero-based. |
| `frame_index` | A zero-based observation or image index, when the finding is about one. |
| `field` | The observation field, configuration entry or calibration entry involved. |
| `source_id` | A tracked source (see timing below), or the comparison camera of an alignment finding. |
| `video_id` | The camera, for example `observation.images.main`. |
| `path` | A shard-relative path when a file is involved. |
| `observed`, `expected`, `unit` | The measurement and its constraint, with its unit, when the rule has one. |

### Threads and close guarantees

The callback runs on one writer-owned delivery thread, one finding at a time and in the order they were raised, from entry into `begin_shard()` until the shard is finished. Your capture thread never runs it and never waits for it, so a slow or paused callback delays no frame call. Keep it brief and do not call `end_shard()` or `discard()` from it. A finding about a refused call is therefore delivered shortly after that call returns, not before it. A video finding can arrive after its episode ends. An exception the callback raises is logged and otherwise ignored.

Calls on your capture thread do bounded work: argument checks, a copy of the supplied values and a queue hand-off. File probes, `ffprobe`, Parquet readback and the tracking, timing and audit rules run on writer threads. Row batches are released to the capture thread as soon as they are written. At `capture` and above the tracking rules read from a bounded in-memory backlog that spills to the shard's staging directory when the rules fall behind, so no check is skipped and no capture slot is held. The backlog is drained before the episode's close checks run. `begin_shard()` itself checks the destination and, at `capture` and above, its free space before it returns.

`end_shard()` waits until every queued row write, verification, rule and callback has finished and the shard is published or failed. When it returns, every finding raised for the shard has been delivered. `discard()` behaves the same way, and a `discard()` that fails afterwards delivers `shard.discard` through the same callback.

### Waiting for validation

By default the end calls do not wait for rules or handlers, so the capture thread stays free. When a caller needs the verdict at a boundary, it can ask each end call to wait:

```python
ok = frame.end(wait_for_validation=True)  # row stored, rules run, findings delivered; False if a check failed
ok = episode.end_episode(wait_for_validation=True)  # rows, video and stored-data checks done
ok = shard.end_shard()  # waits by default; end_shard(wait_for_validation=False) closes without waiting
```

`frame.end()` and `end_episode()` return at once unless asked to wait. `end_shard()` waits unless it is given `on_complete` or `wait_for_validation=False`. A wait covers the frame, episode or shard it is called on, and returns after every finding raised so far has reached your callback, so you can read the verdict without polling.

| Call | `False` from the immediate check | Also `False` after waiting | Retry |
|---|---|---|---|
| `frame.end()` | A field is missing or invalid. | The row's write failed, or a finding with effect `publication_blocked` names the row, or the shard was discarded. | After an immediate `False` the frame is still open: correct it and call `end()` again. After an accepted end it is closed; do not retry. |
| `end_episode()` | An open frame had to be abandoned (`frame.abandoned`). | A finding with effect `publication_blocked` names the episode, or the shard was discarded. | The episode is closed either way. |
| `end_shard()` | None; misuse raises `UsageError`. | The shard was not published as verified (`publication_blocked`), or it was discarded. | Call `discard()` to remove a blocked shard. |

Without waiting, `True` means only that the immediate check passed: it does not mean the row was stored, the longer rules passed or the shard was published. A finding raised later never changes a value already returned. Warnings never make a call return `False`. Waiting from the callback, `on_complete` or a writer thread raises `UsageError`, and a wait ends early when the shard is discarded.

For a recording path that must not wait, pass `on_complete`:

```python
shard.end_shard(on_complete=lambda: done.set())
```

This closes admission and returns at once (pass `wait_for_validation=True` as well to also wait). A background thread then calls `on_complete()` exactly once, after every accepted write, rule and callback has finished and publication has succeeded or failed. Every finding, including a failure, is delivered before it, and none follows it. Completion marks a terminal outcome, not success: read the findings (`publication_blocked`) or check that the destination exists. An exception the callback raises is logged.

A common pattern is to queue findings and handle them on your workflow thread:

```python
from queue import SimpleQueue

findings = SimpleQueue()
shard = begin_shard(destination, config, validation_level="capture", on_validation=findings.put)
```

## Camera size and codec

The shard configuration lists each camera's video ID only: `"views": ["observation.images.main", ...]`. Each camera may have its own size, and its video may be H.264 or H.265. The first usable verified file of a camera, in episode order, sets that camera's size and codec for the shard. A later file that differs is reported as `video.resolution` or `video.codec` and blocks publication, because the dataset metadata records one shape and codec per camera. If a declared `camera_intrinsics/<cam>` calibration feature carries `frame` `width` and `height`, every decoded file of that camera is also checked against them, with the same finding. A missing, failed or unreadable file never sets a camera's size, and a later valid file does not clear an earlier failure.

## Timing evidence

Several capture rules need to know when measurements were taken. Both arguments are optional. The per-source measurement and interpolation times and the video clock mapping are consumed by validation only; they are not stored in the observation Parquet. The standard row timestamp is the one defined by the Human-1M specification (§2.1), and the optional [camera timing summary](../../extensions.md) is a separate file. Supplying one is validated at every level; it is evaluated at `capture` and above. Missing timing leaves the corresponding assessment unknown and recording continues.

**A rule whose timing is missing does not run.** It has no evidence, so it raises no finding, and the writer does not warn that timing was left out. The exception is `timing.reference_offset`: when a video has a capture clock but its mapping states no uncertainty, or its image count differs from the row count, it reports `validation.skipped` with the reason; a video with no capture clock is not judged. `tracking.stale` and `tracking.interpolation_gap` need `source_timing` entries (`Measured`, `Interpolated`); `tracking.hand_liveness` needs no timing and counts a `None` entry for a hand as an invalid sample; `timing.mapping_age`, `timing.mapping_uncertainty` and `timing.segment_boundary` need `VideoTiming` segments (`synced_at`, `uncertainty`, indices); `timing.alignment` needs an `uncertainty` on every segment plus `source_timing`; `timing.reference_offset` needs an `uncertainty` on every segment of a mapped capture clock and as many images as rows, and is judged even when every camera agrees; capture-cadence rules need `basis="capture"`. Rules that need no timing, such as free space, pose freeze, take duration and delivered cadence, run either way.

```python
from data_quality_toolkit.human1m.writer import ClockSegment, Interpolated, Measured, VideoTiming

frame = episode.begin_frame(
    42,
    1.400,
    source_timing={
        "head_tracker": Measured(at=1.398),
        "left_hand": Interpolated(before=1.390, after=1.405),
        "right_hand": Measured(at=1.310),  # 90 ms old: tracking.stale
    },
)
episode.submit_video_file(
    camera,
    frame_count,
    timing=VideoTiming(
        basis="capture",
        segments=[
            ClockSegment(0, frame_count, pts_anchor=0.0, episode_anchor=0.012, synced_at=0.0, uncertainty=0.001)
        ],
    ),
)
```

Use the source keys `left_hand` and `right_hand` for the hands so that hand liveness can use them. `Measured` and `Interpolated` times are finite seconds on the episode clock; an interpolation needs `before < after` and `before <= timestamp <= after`. A `None` entry says the source was observed to be unavailable; an omitted key is unknown, and `tracking.hand_liveness` counts it as available.

For a video, `basis="capture"` means the MP4's presentation times keep the measured capture spacing, including gaps, so cadence rules apply. `basis="playback"` is a generated timeline: it supports only delivered-cadence checks, so every capture-cadence rule stays unknown. A `ClockSegment` maps images `start_index <= i < end_index` to the episode clock as `episode_anchor + (pts - pts_anchor) * rate`.

## Worked examples

### An advisory

A recorder reports a hand measurement that is too old. The writer continues and the frame is stored.

```python
# finding: code="tracking.stale", severity="warning", effect="continues", phase="observation",
#          frame_index=42, source_id="right_hand", observed=0.09, expected=0.05, unit="s"
def handle_finding(finding):
    if finding.effect == "continues":
        show_operator_notice(finding.message)
```

### A rejected input

A frame is begun with a timestamp that does not increase (the previous frame was at 1.433 s). The writer refuses it and returns `None`; nothing was consumed, so retry with a later timestamp.

```python
frame = episode.begin_frame(42, 1.400)
if frame is None:
    pass  # finding: code="frame.timestamp", effect="input_rejected", observed=1.4, expected=1.433
```

### A blocked publication

An encoder fails and the caller ends the video as failed. Recording can continue, but the shard cannot be published as verified; `end_shard()` leaves `<destination>.partial` for inspection or `discard()`.

```python
episode.submit_video_file(camera, failure_reason="Encoder stopped: disk full")
# finding: code="video.capture_failed", severity="error", effect="publication_blocked",
#          message="Encoder stopped: disk full", video_id=camera
shard.end_shard()
assert not destination.exists()
```
