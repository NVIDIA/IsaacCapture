<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="human-1m-writer-validation"></a>

# Human-1M writer validation

The [Human-1M shard writer](human1m_writer.md) checks what you hand it while you record and what it
publishes at the end. Every problem it finds is reported as an immutable *finding* passed to your
`on_validation` callback. This page explains how to choose how much the writer checks, what a finding
contains, when and where the callback runs, how to wait for a verdict, and lists every rule. For the call
sequence and method signatures, see [Human-1M shard writer](human1m_writer.md); for recording a shard end to end, see
[Writing a Human-1M dataset in Python](human1m_user_guide.md).

> ##### On this page
> 
> * [Choose a validation level](#choose-a-validation-level)
> * [Errors and refused data](#errors-and-refused-data)
> * [The callback and its finding](#the-callback-and-its-finding)
>   * [Threads and close guarantees](#threads-and-close-guarantees)
>   * [Waiting for validation](#waiting-for-validation)
> * [Camera size and codec](#camera-size-and-codec)
> * [Timing evidence](#timing-evidence)
> * [Worked examples](#worked-examples)
>   * [An advisory](#an-advisory)
>   * [A rejected input](#a-rejected-input)
>   * [A blocked publication](#a-blocked-publication)
> * [Rules](#rules)
>   * [Integrity rules](#integrity-rules)
>   * [Capture rules](#capture-rules)
>   * [Audit rules](#audit-rules)
> * [Capture policy thresholds](#capture-policy-thresholds)

<a id="choose-a-validation-level"></a>

## Choose a validation level

Pass `validation_level` once, when you open the shard. Every episode and frame inherits it.

```python
from data_quality_toolkit.human1m.writer import begin_shard

shard = begin_shard(destination, config, validation_level="capture", on_validation=handle_finding)
```

| Level                 | What it adds                                                                                                                                                                                                                                                                       | Use it for                                              |
|-----------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------|
| `integrity` (default) | Input acceptance, media verification, write failures and the publication gates. Callers that omit the<br/>argument get exactly this.                                                                                                                                               | Any recording.                                          |
| `capture`             | Integrity plus recording-health rules: free space at open, open-file progress, pose and hand quality,<br/>clock mapping and alignment, capture cadence and coverage, and take duration. Findings arrive as soon<br/>as their evidence exists, including when a video is submitted. | Live recording, where the operator needs early warning. |
| `audit`               | Capture plus an independent readback of the stored tables: the schema, the per-episode row counts and<br/>the stored numeric fields.                                                                                                                                               | Delivery verification.                                  |

Pass `validation_policy="warn"` to run the same checks but turn every validation finding, blocking or not, into a
warning that continues, keeping the value. Only validation findings change: misuse (`UsageError`), values that cannot
be stored, and real write failures (encode, store, read back, publish) behave the same in both policies and still
fail. The default, `"strict"`, refuses and blocks as listed below.

Levels are cumulative and fixed for the shard’s life. An unsupported value raises `UsageError` before
anything is created, so no staging directory is left behind. Each rule has exactly one minimum level; it runs
once when the shard’s level meets or exceeds that minimum and its evidence is available. A rule’s severity and
effect do not change with the level. Omitting the callback changes no decision: rejections and publication
gates behave as always.

Capture thresholds have defaults. Override any of them with the `capture_policy` mapping in the shard
configuration (see [Capture policy thresholds](#human1m-validation-policy)):

```python
config = {"layout": "collection", "fps": 30, "views": ["observation.images.main"], "capture_policy": {"stall_s": 5.0}}
```

<a id="errors-and-refused-data"></a>

## Errors and refused data

Invalid API configuration, arguments or call order raise; recording-data and health validation reports
findings, while return values report the immediate checks and, only when requested, the completed longer
checks.

**Raised, with no finding.** `UsageError` (a `ValueError`) marks a call the application should not make,
whatever the data.

* Configuration: a malformed shard configuration, an unsupported `validation_level`, a bad
  `capture_policy` entry, or a non-callable callback.
* Call order: beginning an episode or frame while one is open, ending the shard while an episode is open,
  writing a field twice, using a closed shard, episode or finished frame, or shutting down from the callback.
* Arguments: an unknown view or field name, a wrong argument type, a `frame_index` that is not the next
  consecutive output index, or a missing,
  doubled or contradictory video submission (no reservation, already submitted, both or neither of
  `frame_count` and `failure_reason`, an invalid count).
* Destination: a shard destination or `.partial` directory that already exists, or whose parent is not a
  directory.

Two other exceptions are not misuse. `OSError` is raised for a real filesystem failure while creating
staging or a video directory, and `BlockingIOError` from `begin_frame` means the bounded buffer is full:
nothing was consumed, so retry.

**Findings, with a return value.** A call whose recorded data or health check fails consumes nothing, delivers a
finding with effect `input_rejected` to your callback, and returns a value you can test at once:

| Call                | Returns when refused          | Findings                                     |
|---------------------|-------------------------------|----------------------------------------------|
| `begin_shard`       | `None`                        | `storage.free_space`                         |
| `begin_episode`     | `None`                        | `episode.metadata`, `episode.duplicate`      |
| `begin_frame`       | `None`                        | `frame.timestamp`, `timing.invalid`          |
| `write`             | `False`                       | `observation.invalid`                        |
| `frame.end()`       | `False`; the frame stays open | `observation.missing`, `observation.invalid` |
| `submit_video_file` | `False`                       | `video.missing`, `timing.invalid`            |
| `write_subtask`     | `False`                       | `subtask.invalid`                            |
| `discard()`         | `False` when cleanup failed   | `shard.discard`                              |

On acceptance each returns the handle or `True`; `reserve_video_path` always returns the path. The finding
says why. A refused call can be retried with corrected data, but `False` is not by itself a retry
instruction: a rejected optional annotation or field can leave otherwise valid output, so inspect the result of
each call rather than relying on the close to rediscover it. Whether a returned value means “accepted” or
“failed” for an end call depends on waiting, described below.

<a id="the-callback-and-its-finding"></a>

## The callback and its finding

```python
def handle_finding(finding: ValidationFinding) -> None: ...
```

The callback receives one [`ValidationFinding`](human1m_writer.md#data_quality_toolkit.human1m.types.ValidationFinding) per occurrence.
Fields that do not apply are `None`.

| Field                          | Meaning and availability                                                                                                                                                                                                                                                         |
|--------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `code`, `rule_version`         | The rule and its version. Always set.                                                                                                                                                                                                                                            |
| `message`                      | An explanation for the operator. For `video.capture_failed` it is exactly the `failure_reason`<br/>you supplied.                                                                                                                                                                 |
| `severity`                     | `info`, `warning` or `error`.                                                                                                                                                                                                                                                    |
| `effect`                       | What the writer did: `continues` (processing carries on), `input_rejected` (the attempted call was<br/>refused: it consumed nothing and returned `False`, or `None` where it returns a handle or path) or `publication_blocked` (the shard cannot be published as<br/>verified). |
| `phase`                        | When the writer detected it: `declaration`, `observation`, `video`, `episode_close` or<br/>`shard_close`.                                                                                                                                                                        |
| `destination`                  | The shard’s final directory. Always set.                                                                                                                                                                                                                                         |
| `episode_id`, `episode_index`  | The episode, once one is open. `episode_index` is zero-based.                                                                                                                                                                                                                    |
| `frame_index`                  | A zero-based observation or image index, when the finding is about one.                                                                                                                                                                                                          |
| `field`                        | The observation field, configuration entry or calibration entry involved.                                                                                                                                                                                                        |
| `source_id`                    | A tracked source (see [Timing evidence](#human1m-validation-timing)), or the comparison camera of an alignment<br/>finding.                                                                                                                                                      |
| `video_id`                     | The camera, for example `observation.images.main`.                                                                                                                                                                                                                               |
| `path`                         | A shard-relative path when a file is involved.                                                                                                                                                                                                                                   |
| `observed`, `expected`, `unit` | The measurement and its constraint, with its unit, when the rule has one.                                                                                                                                                                                                        |

<a id="threads-and-close-guarantees"></a>

### Threads and close guarantees

The callback runs on one writer-owned delivery thread, one finding at a time and in the order they were
raised, from entry into `begin_shard()` until the shard is finished. Your capture thread never runs it and
never waits for it, so a slow or paused callback delays no frame call. Keep it brief, and do not call
`end_shard()` or `discard()` from it. A finding about a refused call is therefore delivered shortly after
that call returns, not before it. A video finding can arrive after its episode ends. An
exception the callback raises is logged and otherwise ignored.

Calls on your capture thread do bounded work: argument checks, a copy of the supplied values and a queue
hand-off. File probes, `ffprobe`, Parquet readback and the tracking, timing and audit rules run on writer
threads. Row batches are released to the capture thread as soon as they are written. At `capture` and above
the tracking rules read from a bounded in-memory backlog that spills to the shard’s staging directory when the
rules fall behind, so no check is skipped and no capture slot is held. The backlog is drained before the
episode’s close checks run. `begin_shard()` itself checks the destination and, at `capture` and above, its
free space before it returns.

`end_shard()` waits until every queued row write, verification, rule and callback has finished and the shard
is published or failed. When it returns, no further call to your callback will happen. `discard()` behaves
the same way.

<a id="waiting-for-validation"></a>

### Waiting for validation

By default the end calls do not wait for rules or handlers, so the capture thread stays free. When a caller
needs the verdict at a boundary, it can ask each end call to wait:

```python
ok = frame.end(wait_for_validation=True)           # row stored, rules run, findings delivered
ok = episode.end_episode(wait_for_validation=True)  # rows, video and stored-data checks done
ok = shard.end_shard()                              # waits by default
ok = shard.end_shard(wait_for_validation=False)     # closes without waiting
```

`frame.end()` and `end_episode()` return at once unless asked to wait. `end_shard()` waits unless it is
given `on_complete` or `wait_for_validation=False`. A wait covers the frame, episode or shard it is called
on, and returns after every finding raised so far has reached your callback, so you can read the verdict
without polling.

| Call            | `False` from the immediate check                       | Also `False` after waiting                                                                                            | Retry                                                                                                                                        |
|-----------------|--------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| `frame.end()`   | A field is missing or invalid.                         | The row’s write failed, or a finding with effect `publication_blocked` names the row, or the shard was<br/>discarded. | After an immediate `False` the frame is still open: correct it and call `end()` again. After an<br/>accepted end it is closed; do not retry. |
| `end_episode()` | An open frame had to be abandoned (`frame.abandoned`). | A finding with effect `publication_blocked` names the episode, or the shard was discarded.                            | The episode is closed either way.                                                                                                            |
| `end_shard()`   | None; misuse raises `UsageError`.                      | The shard was not published as verified (`publication_blocked`), or it was discarded.                                 | Call `discard()` to remove a blocked shard.                                                                                                  |

Without waiting, `True` means only that the immediate check passed: it does not mean the row was stored, the
longer rules passed or the shard was published. A finding raised later never changes a value already returned.
Warnings never make a call return `False`. Waiting from the callback, `on_complete` or a writer thread
raises `UsageError`, and a wait ends early when the shard is discarded.

For a recording path that must not wait, pass `on_complete`:

```python
shard.end_shard(on_complete=lambda: done.set())
```

This closes admission and returns at once (add `wait_for_validation=True` to also wait). A background thread
then calls `on_complete()` exactly once, after every accepted write, rule and callback has finished and
publication has succeeded or failed. Every finding, including a failure, is delivered before it, and none
follows it. Completion marks a terminal outcome, not success: read the findings (`publication_blocked`) or
check that the destination exists. An exception the callback raises is logged.

A common pattern is to queue findings and handle them on your workflow thread:

```python
from queue import SimpleQueue

findings = SimpleQueue()
shard = begin_shard(destination, config, validation_level="capture", on_validation=findings.put)
```

<a id="human1m-validation-camera"></a>

<a id="camera-size-and-codec"></a>

## Camera size and codec

The shard configuration lists each camera’s video ID only: `"views": ["observation.images.main", ...]`. Each
camera may have its own size, and its video may be H.264 or H.265. The first usable verified file of a camera, in
episode order, sets that camera’s size and codec for the shard. A later file that differs is reported as
`video.resolution` or `video.codec` and blocks publication, because the dataset metadata records one shape
and codec per camera. If a declared `camera_intrinsics/<cam>` calibration feature carries `frame` `width` and `height`, every
decoded file of that camera is also checked against them, with the same finding. A missing, failed or
unreadable file never sets a camera’s size, and a later valid file
does not clear an earlier failure.

<a id="human1m-validation-timing"></a>

<a id="timing-evidence"></a>

## Timing evidence

Several capture rules need to know when measurements were taken. Both timing arguments are optional.
Supplying one is validated at every level and evaluated at `capture` and above.

**A rule whose timing is missing does not run.** It has no evidence, so it raises no finding, and recording
continues. The writer does not warn that timing was left out, so an absent finding can mean either “nothing
wrong” or “not assessed” for these rules:

| Rule                         | Runs only when you supply                                                                         |
|------------------------------|---------------------------------------------------------------------------------------------------|
| `tracking.stale`             | `Measured` for the source in `source_timing`.                                                     |
| `tracking.interpolation_gap` | `Interpolated` for the source in `source_timing`.                                                 |
| `tracking.hand_liveness`     | A `None` entry (observed unavailable) for `left_hand` or `right_hand`. An omitted key is unknown. |
| `timing.mapping_age`         | `ClockSegment.synced_at`.                                                                         |
| `timing.mapping_uncertainty` | `ClockSegment.uncertainty`.                                                                       |
| `timing.segment_boundary`    | `ClockSegment` indices on a `VideoTiming`.                                                        |
| `timing.alignment`           | `VideoTiming` with an `uncertainty` on every segment, and `source_timing` for the tracked side.   |
| Capture-cadence rules        | `VideoTiming(basis="capture")`. With `basis="playback"` only delivered-cadence checks run.        |

Rules that need no timing, such as free space, open-file progress, pose freeze and flat pose, take duration,
and delivered cadence and coverage from the frame timestamps, run either way.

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

Use the source keys `left_hand` and `right_hand` for the hands so that hand liveness can use them.
`Measured` and `Interpolated` times are finite seconds on the episode clock; an interpolation needs
`before < after` and `before <= timestamp <= after`. A `None` entry says the source was observed to be
unavailable; an omitted key is unknown.

For a video, `basis="capture"` means the MP4’s presentation times keep the measured capture spacing,
including gaps, so cadence rules apply. `basis="playback"` is a generated timeline: it supports only
delivered-cadence checks, so every capture-cadence rule stays unknown. A `ClockSegment` maps images
`start_index <= i < end_index` to the episode clock as `episode_anchor + (pts - pts_anchor) * rate`.

<a id="worked-examples"></a>

## Worked examples

<a id="an-advisory"></a>

### An advisory

A recorder reports a hand measurement that is too old. The writer continues and the frame is stored.

```python
# finding: code="tracking.stale", severity="warning", effect="continues", phase="observation",
#          frame_index=42, source_id="right_hand", observed=0.09, expected=0.05, unit="s"
def handle_finding(finding):
    if finding.effect == "continues":
        show_operator_notice(finding.message)
```

<a id="a-rejected-input"></a>

### A rejected input

A frame is begun with a timestamp that does not increase (the previous frame was at 1.433 s). The writer refuses it and returns `None`; nothing was consumed, so retry with
a later timestamp.

```python
frame = episode.begin_frame(42, 1.400)
if frame is None:
    pass  # finding: code="frame.timestamp", effect="input_rejected", observed=1.4, expected=1.433
```

<a id="a-blocked-publication"></a>

### A blocked publication

An encoder fails and the caller ends the video as failed. Recording can continue, but the shard cannot be
published as verified; `end_shard()` leaves `<destination>.partial` for inspection or `discard()`.

```python
episode.submit_video_file(camera, failure_reason="Encoder stopped: disk full")
# finding: code="video.capture_failed", severity="error", effect="publication_blocked",
#          message="Encoder stopped: disk full", video_id=camera
shard.end_shard()
assert not destination.exists()
```

<a id="rules"></a>

## Rules

Every rule is listed once, under the lowest level that runs it. The tables give each rule’s code, severity,
effect and the condition that raises it; thresholds are named where a rule has one and are listed under
[Capture policy thresholds](#human1m-validation-policy). Each code has `rule_version` 1 unless a later version is noted; `tracking.freeze`,
`video.frame_count_mismatch`, `episode.required_source` and `episode.timestamp_integrity` are at
version 2. The
repository’s `validator/checks.md`, generated from the rule registry, adds each rule’s inputs, finding
fields and example evidence. Effects are `continues` (a warning), `input_rejected` (the call is refused)
and `publication_blocked` (the shard cannot be published as verified).

<a id="integrity-rules"></a>

### Integrity rules

The default level checks every input and stored result the writer needs to produce a consistent shard, and refuses or blocks what would corrupt it.

**Destination, configuration and calibration**

| Code                         | Severity   | Effect           | Reported when                                                                                                                                                                                                                                     |
|------------------------------|------------|------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `episode.metadata`           | error      | `input_rejected` | Episode metadata is invalid, or calibration has malformed intrinsics or a nonrigid transform. Threshold: Intrinsics count equals the declared model parameters; extrinsics are rigid 4x4.                                                         |
| `calibration.inconsistent`   | error      | `input_rejected` | A view’s intrinsics are well formed but cannot describe a camera: a parameter name appears twice, or a `pinhole` view has a zero or negative `fx` or `fy`. Threshold: Each parameter name once; `fx` and `fy` of a `pinhole` view above 0.        |
| `episode.unavailable_fields` | warning    | `continues`      | An episode declares fields unavailable; they are stored as null. Emitted only under `validation_policy="warn"`, once per episode, listing the fields.                                                                                             |
| `validation.skipped`         | info       | `continues`      | An episode declares a field unavailable, or a clock mapping states no uncertainty, so a check that needs it is not evaluated. Reported once per episode and check (per side for a hand), or per video; checks whose inputs are present still run. |
| `episode.duplicate`          | error      | `input_rejected` | The episode ID already exists in the shard.                                                                                                                                                                                                       |
| `backfill.rig_id`            | warning    | `continues`      | `rig_id` was passed as an explicit null.                                                                                                                                                                                                          |
| `backfill.collector_id`      | warning    | `continues`      | `collector_id` was passed as an explicit null.                                                                                                                                                                                                    |
| `backfill.scene_id`          | warning    | `continues`      | `scene_id` was passed as an explicit null.                                                                                                                                                                                                        |
| `backfill.task`              | warning    | `continues`      | `task` was passed as an explicit null.                                                                                                                                                                                                            |
| `backfill.scene`             | warning    | `continues`      | `scene` was passed as an explicit null.                                                                                                                                                                                                           |
| `backfill.environment`       | warning    | `continues`      | `environment` was passed as an explicit null.                                                                                                                                                                                                     |
| `backfill.country`           | warning    | `continues`      | `country` was passed as an explicit null.                                                                                                                                                                                                         |
| `backfill.capture_privacy`   | warning    | `continues`      | `capture_privacy` was passed as an explicit null.                                                                                                                                                                                                 |
| `backfill.task_diversity_id` | warning    | `continues`      | `task_diversity_id` was passed as an explicit null.                                                                                                                                                                                               |
| `backfill.calibration`       | warning    | `continues`      | A view’s calibration was passed as an explicit null.                                                                                                                                                                                              |
| `backfill.extrinsics`        | warning    | `continues`      | An extrinsic transform was passed as an explicit null.                                                                                                                                                                                            |

**Capture and storage failure**

| Code                   | Severity   | Effect                | Reported when                                                                                  |
|------------------------|------------|-----------------------|------------------------------------------------------------------------------------------------|
| `video.capture_failed` | error      | `publication_blocked` | The caller ended a reserved video as failed, for example after recorder backpressure.          |
| `writer.io_failed`     | error      | `publication_blocked` | The writer failed to write, read or publish a file, or could not queue a finding for delivery. |

**Frame sequence and observation validity**

| Code                  | Severity   | Effect                | Reported when                                                                                                                                                                   |
|-----------------------|------------|-----------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `frame.timestamp`     | error      | `input_rejected`      | The timestamp is not finite, nonnegative, increasing and distinct at float32 precision. Threshold: Strictly greater than the previous timestamp; unit s.                        |
| `frame.abandoned`     | error      | `publication_blocked` | A frame was begun and never ended.                                                                                                                                              |
| `observation.invalid` | error      | `input_rejected`      | A field has an invalid shape, rotation or numeric value. Threshold: Finite; unit quaternions; mask 0 or 1; confidence in [0, 1].                                                |
| `observation.missing` | error      | `input_rejected`      | A required field is absent at `frame.end`. Threshold: Every supplied and declared per-frame field.                                                                              |
| `hand.joint_far`      | warning    | `continues`           | A tracked hand joint is farther from the camera than the range. Threshold: 5 m.                                                                                                 |
| `timing.invalid`      | error      | `input_rejected`      | `source_timing` or `timing` is malformed. Threshold: Finite seconds; `before <= timestamp <= after` and `before < after`; positive rate; segments cover half-open index ranges. |
| `subtask.invalid`     | error      | `input_rejected`      | A subtask occurrence is malformed.                                                                                                                                              |
| `subtask.coverage`    | error      | `publication_blocked` | Subtask intervals leave a gap, overlap or do not cover every observation.                                                                                                       |

**Delivered media and source completeness**

| Code                         | Severity   | Effect                                | Reported when                                                                                                                                                                                                                                                                           |
|------------------------------|------------|---------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `video.resolution`           | error      | `publication_blocked`                 | A camera’s file differs in size from the first usable file of that camera in the shard, or from the `frame` width and height of its declared `camera_intrinsics/<cam>` calibration feature. Threshold: The first usable file’s, or the declared frame’s, width and height; unit pixels. |
| `video.codec`                | error      | `publication_blocked`                 | A camera’s file holds another codec than the first usable file of that camera in the shard.                                                                                                                                                                                             |
| `video.missing`              | error      | `input_rejected, publication_blocked` | The MP4 is missing at its reserved path at submission or at close.                                                                                                                                                                                                                      |
| `video.unreadable`           | error      | `publication_blocked`                 | The MP4 cannot be opened or decoded.                                                                                                                                                                                                                                                    |
| `video.interval`             | error      | `publication_blocked`                 | The presentation interval could not be read from every packet.                                                                                                                                                                                                                          |
| `video.fps`                  | error      | `publication_blocked`                 | The decoded frame rate differs from the declared rate. Threshold: Relative difference above 1 %; unit fps.                                                                                                                                                                              |
| `video.fps.unverified`       | warning    | `continues`                           | The decoded frame rate could not be read.                                                                                                                                                                                                                                               |
| `video.codec.unrecognized`   | error      | `publication_blocked`                 | The codec could not be identified.                                                                                                                                                                                                                                                      |
| `video.gop`                  | error      | `publication_blocked`                 | Keyframe spacing exceeds the limit. Threshold: 16 frames.                                                                                                                                                                                                                               |
| `video.gop.unverified`       | warning    | `continues`                           | Keyframe spacing could not be read.                                                                                                                                                                                                                                                     |
| `video.crf`                  | error      | `publication_blocked`                 | The encoder CRF setting exceeds the limit. Threshold: 18.                                                                                                                                                                                                                               |
| `video.crf.unverified`       | warning    | `continues`                           | The file carries no encoder CRF setting.                                                                                                                                                                                                                                                |
| `video.frame_count_mismatch` | error      | `publication_blocked`                 | The decoded image count differs from the count the caller reported for the closed file. Threshold: Equal; unit frames.                                                                                                                                                                  |
| `video.frame_parity`         | error      | `publication_blocked`                 | The decoded image count differs from the episode’s observation rows. Threshold: Equal; unit frames.                                                                                                                                                                                     |
| `episode.required_source`    | error      | `publication_blocked`                 | A required source has no delivered data: no observation rows, or a video that was never submitted or has zero images. Threshold: At least one data item.                                                                                                                                |

**Stored timestamp validity**

| Code                          | Severity   | Effect                | Reported when                                                                                                                        |
|-------------------------------|------------|-----------------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `episode.timestamp_integrity` | error      | `publication_blocked` | A stored observation timestamp moves backward, repeats or is nonfinite at float32 precision. Threshold: Strictly increasing; unit s. |
| `shard.empty`                 | error      | `publication_blocked` | The shard has no episode.                                                                                                            |
| `shard.incomplete`            | error      | `publication_blocked` | An episode did not verify, so nothing is published.                                                                                  |
| `shard.hours`                 | error      | `publication_blocked` | The shard exceeds the duration limit. Threshold: 50 hours.                                                                           |
| `shard.verify`                | error      | `publication_blocked` | The published tables disagree with the written totals.                                                                               |
| `shard.publish`               | error      | `publication_blocked` | Publication by rename failed.                                                                                                        |
| `shard.discard`               | error      | `publication_blocked` | Deleting the staging directory failed.                                                                                               |

<a id="capture-rules"></a>

### Capture rules

Adds recording-health checks of tracking, video output, clocks and cadence, which warn about a take that was written correctly but captured poorly.

**Storage headroom and open-file progress**

| Code                      | Severity   | Effect           | Reported when                                                                                                                                                                                                                                                                                                                                       |
|---------------------------|------------|------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `storage.free_space`      | error      | `input_rejected` | Free space on the filesystem holding the destination, read with `shutil.disk_usage` when the shard opens, is below `min_free_gib`. Exactly the floor passes. Threshold: `min_free_gib` (default 10 GiB).                                                                                                                                            |
| `video.first_output_late` | warning    | `continues`      | More than `first_output_deadline_s` after a video file was reserved, it still holds no readable first sample. The monitor reads MP4 box headers and the first payload bytes: metadata alone, an incomplete movie fragment, or a payload that does not begin like a coded sample does not count. Threshold: `first_output_deadline_s` (default 3 s). |
| `video.output_stalled`    | warning    | `continues`      | After its first readable sample, an open video file’s size has not changed for more than `stall_s` and the video has not been submitted. Threshold: `stall_s` (default 3 s). Encoder buffering can delay growth, so the message names the file-size measurement.                                                                                    |

**Pose and hand quality**

| Code                         | Severity   | Effect      | Reported when                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
|------------------------------|------------|-------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `tracking.freeze`            | warning    | `continues` | The camera position stays within `freeze_tolerance` metres and its orientation within `freeze_angle_rad` radians of the first pose of the run, for longer than `freeze_s` of frame timestamps; orientations `q` and `-q` are equal. Reported once per episode. `rule_version` 2. Threshold: `freeze_s` (default 1 s); `freeze_tolerance` (default 1e-6 m); `freeze_angle_rad` (default 1e-6 rad). `freeze_version` 1 restores the version 1 comparison (largest absolute component difference of position and quaternion together against `freeze_tolerance`); findings made under it carry `rule_version` 1. |
| `tracking.stale`             | warning    | `continues` | A `Measured` source sample is older than `stale_age_s` at its frame: the frame timestamp minus the measurement time. Reported once per source per episode. Threshold: `stale_age_s` (default 0.050 s). Needs `source_timing`.                                                                                                                                                                                                                                                                                                                                                                                 |
| `tracking.interpolation_gap` | warning    | `continues` | The time between the two real samples that bracket a frame (`after` minus `before` of `Interpolated`) exceeds `interpolation_gap_s`. Reported once per source per episode. Threshold: `interpolation_gap_s` (default 0.050 s). Needs `source_timing`.                                                                                                                                                                                                                                                                                                                                                         |
| `tracking.hand_liveness`     | warning    | `continues` | In a `hand_liveness_s` window of frame timestamps, a hand has no change between consecutive valid samples. A sample is valid when its confidence is above 0 and its `source_timing` entry is not `None`; a change is a joint-position difference above `hand_motion_tolerance`. The first valid sample is not a change. Windows run back to back from the first frame. Threshold: `hand_liveness_s` (default 2 s); `hand_motion_tolerance` (default 1e-6, position units).                                                                                                                                    |
| `hand.geometry_missing`      | warning    | `continues` | A hand reports a measured confidence above 0 while all 21 joint positions are exactly zero. Reported once per episode and side. Unknown confidence (reported as `validation.skipped`), a measured 0 and a single zero joint are not reported.                                                                                                                                                                                                                                                                                                                                                                 |
| `tracking.flat_pose`         | warning    | `continues` | A pose block (camera, or a hand with confidence above 0) stays within `flat_tolerance` of the first value of the run for longer than `flat_s`. At episode close, a block constant over the whole take of at least `flat_s` is reported too. Threshold: `flat_s` (default 2 s); `flat_tolerance` (default 1e-3, field units). A zero-confidence hand is not evaluated.                                                                                                                                                                                                                                         |

**Clock mapping and alignment**

| Code                         | Severity   | Effect      | Reported when                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
|------------------------------|------------|-------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `timing.mapping_age`         | warning    | `continues` | For a segment with `synced_at`, the largest absolute difference between its mapped first or last image time and `synced_at` exceeds `mapping_age_s`. Threshold: `mapping_age_s` (default 5 s). Unknown without `synced_at`, which gives no finding.                                                                                                                                                                                                                                                                                                                                     |
| `timing.mapping_uncertainty` | warning    | `continues` | A segment’s stated `uncertainty` exceeds `mapping_uncertainty_s`. Threshold: `mapping_uncertainty_s` (default 0.005 s). Unknown without an estimate, which gives no finding.                                                                                                                                                                                                                                                                                                                                                                                                            |
| `timing.segment_boundary`    | warning    | `continues` | Segments, ordered by start index, do not abut (one ends where the next does not start), or the mapped capture time does not increase across a boundary (the next first image is not later than the previous last). Threshold: Segments cover the presented images in order, with mapped times strictly increasing.                                                                                                                                                                                                                                                                      |
| `timing.alignment`           | warning    | `continues` | Between fully mapped videos, the largest per-image difference of mapped capture time from the first view exceeds `alignment_tolerance_s` plus both mappings’ stated uncertainties. For tracking, the distance from the first view’s image time to the sample, or to its interpolation bracket (zero inside it), exceeds `tracking_alignment_tolerance_s` plus that view’s stated uncertainty. Unknown uncertainty gives no finding. Threshold: `alignment_tolerance_s` (default 0.010 s); `tracking_alignment_tolerance_s` (default 0.050 s); both plus the stated mapping uncertainty. |
| `timing.reference_offset`    | warning    | `continues` | A fully mapped video’s exposure times, matched to the stored rows by position, are offset from the row times by more than `reference_offset_s` plus the mapping’s stated uncertainty on more than `reference_offset_fraction` of rows, even when all cameras agree. Threshold: `reference_offset_s` (default 0.100 s); `reference_offset_fraction` (default 0.10). Unknown uncertainty or an image count different from the row count is reported as `validation.skipped`.                                                                                                              |
| `timing.observation_gap`     | warning    | `continues` | Adjacent stored rows are more than `observation_gap_s` apart. At most five are reported per episode. Threshold: `observation_gap_s` (default 0.25 s).                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `subtask.no_observations`    | warning    | `continues` | A subtask occurrence has no stored observation assigned to it, by the same assignment the stored `subtask_index` uses (float32 timestamps, start inclusive, end exclusive). At most five are reported per episode.                                                                                                                                                                                                                                                                                                                                                                      |

**Capture cadence, coverage and take duration**

| Code                     | Severity   | Effect      | Reported when                                                                                                                                                                                                                                                                |
|--------------------------|------------|-------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `video.rate_span`        | warning    | `continues` | A video’s capture-basis span (last minus first presentation time) is shorter than `rate_span_s`, so the rate rules did not run for it. Threshold: `rate_span_s` (default 1 s).                                                                                               |
| `video.capture_rate`     | warning    | `continues` | The measured rate, images minus one over the capture span, is below `rate_ratio` times the nominal fps. Threshold: `rate_ratio` (default 0.86) of the nominal rate: 25.8 fps at 30.                                                                                          |
| `video.capture_coverage` | warning    | `continues` | Decoded images delivered number fewer than `coverage_ratio` times the longest evidenced source span times fps, less three frames. Spans come from capture videos and stored timestamps. Threshold: Three frame intervals of allowance, then `coverage_ratio` (default 0.86). |
| `video.capture_gap`      | warning    | `continues` | More than `gap_drops` estimated dropped images fall within one `gap_window_s` rolling window. Each interval between images counts as the frames it spans at nominal fps, less one. Threshold: `gap_drops` (default 6 estimated drops); `gap_window_s` (default 2 s).         |
| `video.rate_deviation`   | warning    | `continues` | The measured average capture rate differs from the nominal fps by more than `rate_deviation` of it, in either direction. Threshold: `rate_deviation` (default 10 %).                                                                                                         |
| `episode.duration`       | warning    | `continues` | Last minus first stored timestamp is outside `min_duration_s` to `max_duration_s`, inclusive. Threshold: `min_duration_s` (default 1 s); `max_duration_s` (default 600 s).                                                                                                   |

<a id="audit-rules"></a>

### Audit rules

Adds a readback of the written files to confirm the delivered shard holds what the writer accepted.

**Reopened tables and stored numeric integrity**

| Code                        | Severity   | Effect                | Reported when                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
|-----------------------------|------------|-----------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `shard.schema`              | error      | `publication_blocked` | A field of the reopened data or episode table is absent, or its Arrow type differs from the declared schema. Threshold: Declared field names and Arrow types.                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `episode.persisted_count`   | error      | `publication_blocked` | Rows persisted for an episode differ from rows accepted: checked in the staged rows file at episode close and in the data file at shard close. Threshold: Equal; unit rows.                                                                                                                                                                                                                                                                                                                                                                                                    |
| `episode.numeric_integrity` | error      | `publication_blocked` | A stored float field holds a nonfinite value, or a hand with confidence 0 holds anything but its zero sentinel. Read in bounded Parquet batches from the staged rows at episode close, then from the delivered data file at shard close. The first problem per episode and field is reported. Threshold: Finite; a zero-confidence hand is all zeros. Missing intrinsics are NaN by convention and are not read here.                                                                                                                                                          |
| `audit.read_failed`         | error      | `publication_blocked` | A file needed for the readback cannot be opened or decoded as Parquet. Threshold: Readable Parquet.                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `audit.index_mismatch`      | error      | `publication_blocked` | The written data file’s own indices are inconsistent: a global `index` that differs from the row’s position, episodes out of order, or a `frame_index` that is not the row’s position within its episode. Every row is checked, in bounded batches.                                                                                                                                                                                                                                                                                                                            |
| `audit.reference_mismatch`  | error      | `publication_blocked` | A reference in the written files points at the wrong place: an episode table bound, length, episode number, or data or video file reference that disagrees with the data file and the one-file-per-episode-and-view layout; a video interval that is not finite with `from_timestamp < to_timestamp`; a task, environment or scene index no written dictionary defines (null -1 is allowed); or a stored `subtask_index` or `annotation_tier` that disagrees with the episode’s occurrences. Null or unusable keys, intervals and subtask rows are reported at their location. |

<a id="human1m-validation-policy"></a>

<a id="capture-policy-thresholds"></a>

## Capture policy thresholds

`ShardConfig.capture_policy` overrides any threshold below for one shard. It affects only the `capture`
rules: an unknown name, or a non-numeric, non-finite or non-positive value, makes `begin_shard` raise
`UsageError`. Unnamed thresholds keep their default.

| Name                             |   Default | Unit                                                              |
|----------------------------------|-----------|-------------------------------------------------------------------|
| `min_free_gib`                   |    10     | GiB                                                               |
| `first_output_deadline_s`        |     3     | seconds                                                           |
| `stall_s`                        |     3     | seconds                                                           |
| `monitor_interval_s`             |     0.25  | seconds                                                           |
| `freeze_s`                       |     1     | seconds                                                           |
| `freeze_tolerance`               |     1e-06 | metres (`freeze_version` 2); component units (`freeze_version` 1) |
| `freeze_angle_rad`               |     1e-06 | radians                                                           |
| `freeze_version`                 |     2     | exactly 1 (legacy) or 2                                           |
| `stale_age_s`                    |     0.05  | seconds                                                           |
| `interpolation_gap_s`            |     0.05  | seconds                                                           |
| `hand_liveness_s`                |     2     | seconds                                                           |
| `hand_motion_tolerance`          |     1e-06 | value of the checked field (pose units)                           |
| `flat_s`                         |     2     | seconds                                                           |
| `flat_tolerance`                 |     0.001 | value of the checked field (pose units)                           |
| `mapping_age_s`                  |     5     | seconds                                                           |
| `mapping_uncertainty_s`          |     0.005 | seconds                                                           |
| `alignment_tolerance_s`          |     0.01  | seconds                                                           |
| `tracking_alignment_tolerance_s` |     0.05  | seconds                                                           |
| `rate_span_s`                    |     1     | seconds                                                           |
| `rate_ratio`                     |     0.86  | fraction                                                          |
| `coverage_ratio`                 |     0.86  | fraction                                                          |
| `gap_window_s`                   |     2     | seconds                                                           |
| `gap_drops`                      |     6     | estimated dropped images                                          |
| `rate_deviation`                 |     0.1   | fraction                                                          |
| `min_duration_s`                 |     1     | seconds                                                           |
| `max_duration_s`                 |   600     | seconds                                                           |
| `reference_offset_s`             |     0.1   | seconds                                                           |
| `reference_offset_fraction`      |     0.1   | fraction of rows                                                  |
| `observation_gap_s`              |     0.25  | seconds                                                           |
