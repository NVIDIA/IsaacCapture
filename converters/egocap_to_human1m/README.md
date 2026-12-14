<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# egocap-to-human1m

Converts finalized native EgoCap takes (Zarr groups, MP4s and the session files beside them) to a verified
Human-1M delivery written through the public shard writer. It reads source files and never modifies them.
Install it on a CPU machine with `ffmpeg` and `ffprobe` on `PATH`; it needs neither the station runtime nor the
Human-1M reader. The shard writer is imported from the repository root, like the rest of
`data_quality_toolkit` (`PYTHONPATH=<repository root>`).

```sh
egocap-to-human1m inspect /archive/session
egocap-to-human1m convert /archive/session --metadata delivery.yaml --output /exports/batch
egocap-to-human1m validate /exports/batch --source /archive/session
```

The same operations exist in Python and return the same report:

```python
import egocap_to_human1m as converter

report = converter.convert("/archive/session", "/exports/batch", metadata="delivery.yaml")
if not report.ok:
    for take in report.takes:
        print(take.source, [f.code for f in take.findings])
```

| Call | Contract |
|---|---|
| `inspect(source, *, metadata=None)` | Inventory one take, a session or group directory, or a list of take paths. Reports streams, counts, missing evidence and possible backfills. Writes nothing. |
| `convert(source, output, *, metadata)` | Inspect, align, write and verify in one blocking call, then publish the complete delivery at `output` by one rename. |
| `validate(output, *, source=None)` | Recheck a delivery without rewriting it. With `source`, also compare it with the native evidence. |

The command line prints the report as JSON and exits 0 on success, 1 when the report is not `ok` and 2 for
invalid arguments or an operational failure (for example an existing output or a missing `ffmpeg`).
Invalid recording data is a finding, never an exception. `convert` refuses an existing `output` and an existing
`.<output>.partial` directory beside it.

## What conversion does

A take is a native raw recording. Aligned copies, quarantined takes and pending takes are reported and not
converted. The reference camera produces one row per exposure. Other cameras are matched one to one to the
nearest exposure within half a reference period. Tracking is bracketed by the nearest samples around each
exposure and interpolated (linear translation, shortest-arc SLERP) only across gaps of at most `clock.max_bracket_s`
seconds (default 0.25). Nothing is extrapolated or reused. Exposures outside the tracking span, or without a
match, are trimmed from the ends and reported as omissions; a missing match inside the recording blocks the take.

Every take is checked before any video is encoded, including a full pass over the row math. If any take is
blocked, nothing is written. Otherwise takes with the same frame rate and view sizes are written into shards
under a private staging directory, each camera is encoded once (libx264, CRF 12, keyframe interval 15), the
writer waits for validation, and the result is verified independently with `pyarrow` and `ffprobe` before the
single atomic rename. Output contains one `shard-NNNN` directory per shard and `delivery.json`, the full report
with source hashes, policy, omissions and the episode-to-source mapping. A failed run leaves `output` untouched
and removes its staging directory. A rerun starts from scratch.

## Delivery file

```yaml
version: 1
delivery: {id: batch-2026-01}
episode_metadata:            # required Human-1M metadata; a missing key is delivered as null with a finding
  rig_id: rig-01
  collector_id: c-17
  scene_id: s-3
  scene: kitchen
  environment: home
  country: US
  capture_privacy: public
  task_diversity_id: t-9
cameras:
  reference: head_camera     # defaults to the session's camera_roles.json "ego" camera
  views: {head_camera: main, left_cam: wrist_left}   # camera -> video ID suffix
tracking: {pico: pico_controller, glove: manus_glove}
transforms:
  head_T_camera: from_session        # or an explicit 4x4; from_session reads T_headset_camera_openxr
  controller_T_glove:                # required; the recording holds no usable form of it
    left: [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    right: [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
  joint_basis: identity              # or 21 explicit 4x4 matrices
hands:
  confidence_when_tracked: 1.0       # required; the recording stores validity, not a confidence
calibration: from_session            # or {main: {model, parameter_names, intrinsics}, ...}
clock:
  offsets: {}                        # seconds added to a stream's capture times, applied once
  max_bracket_s: 0.25
overrides: {}                        # fps: nominal rate when the reference cadence is irregular
shard: {max_episodes: 100}
```

A hand is delivered with mask 1 and `confidence_when_tracked` only when all 21 delivered joints are valid at
both bracketing samples; a hand with no valid joint is delivered as the zero sentinel with confidence 0; a partly
valid hand blocks the take. An identity pose placeholder is never used. Calibration is applied to the delivered
pixels: `from_session` reads only pinhole intrinsics, and a view without them is delivered as an explicit null
with a backfill finding.

Deferred: acquisition extensions (original independent-rate samples and clocks), resuming a partial conversion,
copying media without re-encoding, and fisheye or rectified-lens calibration.
