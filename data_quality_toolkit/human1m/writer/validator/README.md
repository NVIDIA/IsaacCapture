<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Human-1M writer validation: API guide

The writer reports every problem it finds as an immutable **finding** passed to your `on_validation` callback. This guide covers how to choose how much the writer checks, what a finding contains, and what the writer guarantees about when and where the callback runs. The complete list of rules, with thresholds and example evidence, is the rule reference (`checks.md`, published as "Human-1M validation rules").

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
| `audit` | Capture plus independent readback of the stored tables: the schema, the per-episode row counts and the stored numeric fields. | Delivery verification. |

Levels are cumulative and fixed for the shard's life. An unsupported value raises `ValueError` before anything is created, so no staging directory is left behind. Each rule code has exactly one minimum level; it runs once when the shard's level meets or exceeds that minimum and its evidence is available. A rule's severity and effect do not change with the level.

Omitting the callback changes no decision: rejections and publication gates behave as always.

Capture thresholds (free-space floor, stall time, stale age and so on) have defaults. Override any of them with the `capture_policy` mapping in the shard configuration; the supported names, units and defaults are tabulated at the end of the rule reference, and each rule's entry in the rule reference names its threshold.

```python
config = {"layout": "collection", "fps": 30, "views": {...}, "capture_policy": {"stall_s": 5.0}}
```

## The callback and its finding

```python
def handle_finding(finding: ValidationFinding) -> None: ...
```

The callback receives one `ValidationFinding` per occurrence. Fields that do not apply are `None`.

| Field | Meaning and availability |
|---|---|
| `code`, `rule_version` | The rule and its version. Always set. |
| `message` | An explanation for the operator. For `video.capture_failed` it is exactly the `failure_reason` you supplied. |
| `severity` | `warning` or `error`. |
| `effect` | What the writer did: `continues` (processing carries on), `input_rejected` (the attempted call was refused and raised `WriterError`) or `publication_blocked` (the shard cannot be published as verified). |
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

The callback runs on one writer-owned delivery thread, one finding at a time and in the order they were raised, from entry into `begin_shard()` until the shard is finished. Your capture thread never runs it and never waits for it, so a slow or paused callback delays no frame call. Keep it brief and do not call `end_shard()` or `discard()` from it. A finding about a refused call is therefore delivered shortly after that call raises `WriterError`, not before it. A video finding can arrive after its episode ends. An exception the callback raises is logged and otherwise ignored.

Calls on your capture thread do bounded work: argument checks, a copy of the supplied values and a queue hand-off. File probes, `ffprobe`, Parquet readback and the tracking, timing and audit rules run on writer threads. Row batches are released to the capture thread as soon as they are written. At `capture` and above the tracking rules read from a bounded in-memory backlog that spills to the shard's staging directory when the rules fall behind, so no check is skipped and no capture slot is held. The backlog is drained before the episode's close checks run. `begin_shard()` itself checks the destination and, at `capture` and above, its free space before it returns.

`end_shard()` waits until every queued row write, verification, rule and callback has finished and the shard is published or failed. When it returns, no further call to your callback will happen. `discard()` behaves the same way.

### Waiting for validation

By default the end calls do not wait for rules or handlers, so the capture thread stays free. When a caller needs the verdict at a boundary, it can ask each end call to wait:

```python
ok = frame.end(wait_for_validation=True)  # row stored, rules run, findings delivered; False if a check failed
ok = episode.end_episode(wait_for_validation=True)  # rows, video and stored-data checks done
ok = shard.end_shard()  # waits by default; end_shard(wait_for_validation=False) closes without waiting
```

Each wait covers the frame, episode or shard it is called on and returns after every finding raised so far has reached your callback, so you can read the verdict without polling. The call returns `False` only when it waited and a check failed, meaning a finding with effect `publication_blocked` for that frame, episode or shard (for the shard, one that was not published as verified), or the shard was discarded. Warnings and refused inputs do not make it `False`. Without waiting it returns `True`. The defaults keep the original timing: `frame.end()` and `end_episode()` return at once, and `end_shard()` waits. Waiting from the callback, `on_complete` or a writer thread raises `UsageError`. A refused call raises before any wait. A wait ends early when the shard is discarded.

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

## Timing evidence

Several capture rules need to know when measurements were taken. Both arguments are optional. Supplying one is validated at every level; it is evaluated at `capture` and above. Missing timing leaves the corresponding assessment unknown and recording continues.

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

Use the source keys `left_hand` and `right_hand` for the hands so that hand liveness can use them. `Measured` and `Interpolated` times are finite seconds on the episode clock; an interpolation needs `before < after` and `before <= timestamp <= after`. A `None` entry says the source was observed to be unavailable; an omitted key is unknown.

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

A frame is begun with a repeated index. The writer refuses it and raises; nothing was consumed, so retry with the right index.

```python
try:
    episode.begin_frame(41, 1.433)
except WriterError:
    pass  # finding: code="frame.index", effect="input_rejected", observed=41, expected=42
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

## Migrating from the first release

These codes changed so each condition has exactly one finding. A consumer sees the new code only, never both.

| Before | Now |
|---|---|
| `storage.write` | `writer.io_failed`, with `path` set to the file that failed. |
| `video.frame_count` at episode close | `video.frame_count_mismatch` (decoded versus reported count) and `video.frame_parity` (decoded versus observation rows). `video.frame_count` now means only an invalid `frame_count` argument. |
| `episode.empty`, and `video.missing` for a video that was never submitted | `episode.required_source`. `video.missing` now means the file is absent. |
| `frame.timestamp.precision` | `episode.timestamp_integrity`, naming the first offending frame. |
