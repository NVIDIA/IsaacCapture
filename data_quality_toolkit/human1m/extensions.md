<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Isaac Capture extensions to Human-1M

Isaac Capture supports two independent versioned extensions to Human-1M v1.7.1 (LeRobot v3.0).
A shard can use either, both, or neither. Both work with the collection and packaging layouts.
All paths below are relative to the shard root.

| Question | Extension | How to detect it |
| --- | --- | --- |
| Did the producer have a source for this hand label? | [Hand-label availability](#hand-label-availability) | Check `isaac_capture_extensions.unavailable_fields` in `meta/info.json`, then the episode's `unavailable_fields` list. |
| How fast did a camera record samples before alignment? | [Camera timing](#camera-timing) | Look for `extensions/acquisition/v1/camera_timing.parquet`. |

The base fields `data_format_version` and `codebase_version` remain `v1.7.1` and `v3.0`.
Each extension has its own version. The `isaac_capture_extensions` object in `meta/info.json` carries the hand-label
version and the mock-data flag below; camera timing has no entry there, so a shard can contain it without that key.

## Mock-data flag

When a shard's writer configuration says some of its data came from a mock (synthetic) device,
`meta/info.json` carries `"isaac_capture_extensions": {"recorded_with_mock_data": true}`. A shard without the
entry holds no mock data. Read it through `shard.recorded_with_mock_data`.

## Additional shard and episode metadata

The writer also emits two descriptive fields beyond those listed in the Human-1M v1.7.1
metadata tables. Both use the existing shard and episode metadata files.

| Location | Field and type | Contents |
| --- | --- | --- |
| `meta/info.json` | `delivery_layout`, JSON string | The writer's configured layout, either `collection` or `packaging`. Read it through `episode.capabilities["layout"]`. |
| Episode Parquet table | `tasks`, Arrow `list<string>` | The episode's task label in a one-element list, or an empty list when the label is absent. Read it through `episode.annotations["tasks"]`. |

## Hand-label availability

A camera can record a hand without a visibility label, and a tracker can supply joint poses without
a confidence score. The availability extension preserves the poses and identifies the labels that
were never measured. A declaration applies to **every frame of one episode**.

### On-disk representation

Version 1 adds the following entry to `meta/info.json` when any episode declares an unavailable field.

```json
{
  "isaac_capture_extensions": {
    "unavailable_fields": 1
  }
}
```

The episode tables under `meta/episodes/chunk-*/file-*.parquet` then include an
`unavailable_fields` column of Arrow type `list<large_string>`. Each row contains the sorted,
unique observation names unavailable in that episode. An empty list means all labels are available.
If every episode supplies every label, the writer omits both the marker and the column.

The writer keeps the declared observation columns in `data/chunk-*/file-*.parquet` and stores a
Parquet null in each affected row. Only the fields below may be declared unavailable.

| Observation names | Type | Meaning when present |
| --- | --- | --- |
| `left_hand_mask`, `right_hand_mask` | int64 | Visibility of the corresponding hand. 0 means hidden and 1 means visible. |
| `left_hand_confidence`, `right_hand_confidence` | float32 | Confidence in the range [0, 1]. Zero requires all joint positions and rotations for that hand to be zero. |
| `observation.state.camera_position`, `observation.state.camera_rotation` | float32 vector | The camera pose. |
| `observation.state.hand_left_cam`, `observation.state.hand_left_cam_rotation`, `observation.state.hand_right_cam`, `observation.state.hand_right_cam_rotation` | float32 array | The hand joint poses in the camera frame. |

For example, an episode with `["left_hand_confidence"]` still supplies the left visibility mask and
both hands' geometry. The left confidence column is null throughout that episode. A following episode
in the same data file can supply measured confidence values, including zero.

**A null confidence does not imply tracking failure.** Supply real hand geometry, including unit
joint quaternions, when confidence is unavailable. A visibility value of zero also carries no
implication about tracking quality. A declaration cannot represent a gap in an otherwise labeled
episode or excuse missing geometry.

### Writing and validation

Pass the exact column names to the shard writer when opening the episode. Here `metadata` and
`calibration` are the same arguments used for a fully labeled episode.

```python
episode_writer = shard_writer.begin_episode(
    metadata,
    calibration,
    unavailable_fields=["left_hand_confidence", "right_hand_confidence"],
)
```

Omit the declared fields from every frame. The writer rejects an unknown declaration or an attempt
to write a declared field with `UsageError`. An undeclared missing field prevents frame completion.
For each affected hand, the writer reports an informational `validation.skipped` finding for the mask
range check or the zero-confidence geometry check whose input is missing. Other checks still run.
A skipped check provides no evidence that the label was valid.

The general writer accepts any subset of these names. The live station declares the four label fields unavailable. For native conversion, `hands.evidence: unavailable`
makes the same four-label declaration. Neither producer can use an unmeasured confidence to encode lost tracking.

### Reading and interoperability

The Isaac Capture reader exposes the names as `episode.unavailable`. The matching entries in
`episode.observations` have `nullable=True`. At shard scope, `shard.observations` marks a field
nullable if any episode declares it unavailable.

`episode.read()` returns a NumPy masked array for each unavailable field, with every element masked.
Preserve the mask. The underlying buffer contains zeros, so reading `.data` alone can turn a missing
label into a false measurement. A stored value in a declared unavailable field or an unexpected null
in an ordinary observation raises `ShardFormatError` on read. An unsupported availability version
raises `UnsupportedVersionError` when opening the shard.

Human-1M v1.7.1 does not define these null labels. Consumers that require dense labels should
exclude affected episodes or obtain the missing labels before export. Removing the declaration
alone leaves ambiguous nulls. When combining episodes, preserve their individual lists and write
the shard marker if any list is nonempty.

## Camera timing

Alignment can discard extra exposures or trim the beginning and end of a recording. The resulting
observation count and video playback rate cannot tell you how often the original camera sampled.
The acquisition extension records the count and time span of each camera **before alignment**.

### File and schema

Version 1 uses one optional file, `extensions/acquisition/v1/camera_timing.parquet`.
Each row describes one original camera in one episode. The pair `(episode_id, source_name)`
must be unique. Both strings must be nonblank. The reader requires all seven columns with the
types below and ignores additional columns.

| Column | Arrow type | Nullable | Meaning |
| --- | --- | --- | --- |
| `episode_id` | string | No | Stable ID of an episode in this shard's episode table. |
| `source_name` | string | No | Original, case-sensitive camera stream name used by the benchmark profile. |
| `sample_count` | int64 | No | Nonnegative number of camera samples accepted for this episode, including samples unused by alignment. |
| `first_capture_s` | float64 | Yes | Capture time of the first recorded sample, in seconds. |
| `last_capture_s` | float64 | Yes | Capture time of the last recorded sample, in seconds on the same clock. |
| `basis` | string | No | One of `capture`, `mapped_capture` or `unavailable`. |
| `reason` | string | Yes | Nonblank reason for unavailable timing. Null for qualified timing. |

Use the source name even if a delivered video was renamed. For example, a camera named
`head_left` can supply `observation.images.main`. Join on the episode ID and original name.
Episode indices, file order and video feature names are unsuitable join keys.

### Clocks and sample order

- **`capture`** means the source clock measures the camera's capture event in seconds.
- **`mapped_capture`** means a documented clock mapping converted the capture event to a common
  time base. The event must still represent sensor capture.
- **`unavailable`** preserves a known count when the capture interval cannot be established.
  Both endpoints must be null. Common reasons include `unknown_clock`, `frame_ready_time`,
  `receive_only`, `missing_capture_time`, `clock_discontinuity` and `invalid_endpoint`.
  Consumers should display unfamiliar nonblank reasons as supplied.

Use acquisition order before camera-lag correction. Take the first and last recorded samples
even if the times repeat or run backwards. Do not sort, deduplicate, substitute the nearest
finite value or infer capture times from receipt time, MP4 timestamps or nominal FPS.
An interior sample still counts even if its timestamp is invalid. An invalid endpoint or a known
clock reset without a continuous mapping makes the timing unavailable.

| Source evidence | Stored endpoints | Interpretation |
| --- | --- | --- |
| Count unknown | Omit the row | No count or rate can be inferred. |
| Known count, unqualified clock | Both null | Count known, rate unassessed. |
| Qualified clock, zero samples | Both null | Measured rate is 0 Hz. |
| Qualified clock, one sample | Equal finite values | Measured rate is 0 Hz. |
| Qualified clock, two or more samples | Both finite | Use the recorded span. A zero or negative span gives 0 Hz. |

For example, the first camera below recorded 300 intervals in 10 seconds, or 30 Hz.
The wrist camera recorded 298 samples but has no usable interval. The spare camera was present
and recorded no samples. In the table, `null` denotes a Parquet null.

| episode_id | source_name | sample_count | first_capture_s | last_capture_s | basis | reason |
| --- | --- | --- | --- | --- | --- | --- |
| ep-1 | head_left | 301 | 100.0 | 110.0 | mapped_capture | null |
| ep-1 | wrist | 298 | null | null | unavailable | unknown_clock |
| ep-1 | spare | 0 | null | null | capture | null |

### Producing and preserving the file

In EgoCap, add `--episode-writer human1m --human1m-camera-timing` to the launcher command.
Timing is off by default. LiveKit sensor capture times mapped to the host clock qualify as
`mapped_capture`. Publisher frame-ready times and unverified direct-camera clocks yield
`unavailable` rows. A take can contain only unavailable rows and still be valid.

A shard without the summary, such as one converted from a native take, leaves `minimum_camera_rate` `unavailable`.

Other producers can use the shared module with a private staging directory containing a closed
shard. In this example, `ep-1` must already exist in that shard.

```python
from data_quality_toolkit.human1m.acquisition import CameraTiming, write_camera_timing

rows = [
    CameraTiming("ep-1", "head_left", 301, 100.0, 110.0, "mapped_capture"),
    CameraTiming("ep-1", "wrist", 298, None, None, "unavailable", "unknown_clock"),
    CameraTiming("ep-1", "spare", 0, None, None, "capture"),
]
path = write_camera_timing(staged_shard, rows)
```

The helper validates the rows, sorts by episode ID and source name, and atomically replaces
the complete file. Supplying no rows removes an existing summary and returns `None`.
`read_camera_timing(path)` reads and validates the file independently. Invalid rows or tables
raise `AcquisitionFormatError`. The producer must check membership against the episode table
and verify the written rows before publishing the shard.

When splitting or merging shards, keep only rows belonging to each output shard and update IDs
consistently if episodes are renamed. Omitting the file leaves the aligned observations and
videos intact. Any hand-label availability declarations still apply.

### Benchmark interpretation

The SDK's `minimum_camera_rate` criterion matches `source_name` to the camera streams in the
profile. The profile supplies each expected rate. For a qualified camera with at least two samples
and a positive span, the measured rate in hertz is

```text
(sample_count - 1) / (last_capture_s - first_capture_s)
```

A camera falls below the threshold only when its measured rate is strictly less than the configured
rate times `minimum_rate_threshold` (default 0.86). A missing row, an unavailable clock or a missing
target makes the camera unassessed. If no camera can be assessed, the criterion is unavailable.
A required camera that cannot be assessed makes the timing gate incomplete. A damaged summary
produces a criterion error. The independent `timestamp_integrity` criterion checks the delivered
observation timestamps.

This summary measures an average over each camera's own span. It cannot locate dropped frames,
detect bursts or jitter, or establish synchronization between cameras.

## Reading both extensions

The following example uses the Isaac Capture reader. Set `shard_path` to the shard directory.
Neither extension requires opening a video.

```python
from data_quality_toolkit.human1m import reader

with reader.open_shard(shard_path) as shard:
    for ref in shard.episodes():
        with shard.open_episode(ref) as episode:
            confidence = "left_hand_confidence"
            if confidence in episode.unavailable:
                print(ref.episode_id, "left confidence unavailable")
            else:
                values = episode.read(observations=[confidence])[confidence]
                print(ref.episode_id, values.shape)

            timing = episode.camera_timing
            if timing is None:
                print("No camera timing file")
            elif not timing:
                print(ref.episode_id, "No camera timing rows")
            else:
                for name, row in timing.items():
                    print(name, row.sample_count, row.basis, row.reason)
```

The reader loads the timing table on first access and caches it for the open shard.
`episode.camera_timing` is a read-only mapping of original names to immutable `CameraTiming` rows.
An absent file yields `None`. A file with no rows for this episode yields an empty mapping.
An unreadable or malformed table, duplicate key or unknown episode ID raises `AcquisitionError`
on access. Ordinary observation reads remain available.

The shard revision includes the timing file's presence, size and modification time. Reopen the
shard and refresh episode references after replacing or removing the file. A same-size edit with
an unchanged modification time cannot be detected by this revision check.
