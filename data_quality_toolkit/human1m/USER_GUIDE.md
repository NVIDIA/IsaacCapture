<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Writing a Human-1M dataset in Python

A **shard** is a directory of recordings that you publish together. Each recording is an **episode**. An episode has one MP4 per declared camera and one observation row per output frame. The row holds numeric measurements such as camera position and hand joints. The writer stores the rows in Parquet, a binary table format, and writes the metadata that connects row 0 to the first presented image in each video, row 1 to the second, and so on.

This guide walks through a single-camera recording. You supply the measured observations, episode metadata and calibration, and use your own video encoder. For method signatures, accepted values and exceptions, see the Python API reference (`docs/source/references/human1m_writer.rst`, published as "Human-1M shard writer").

## Open a shard

From the Isaac Capture source checkout, install the writer dependencies with `uv sync --project data_quality_toolkit --extra human1m`. Run Python from the repository root using `uv run --project data_quality_toolkit --extra human1m python`. The `ffprobe` tool must be on `PATH`: the writer reads each video's presentation interval with it. The destination’s parent directory must exist. Choose a new directory name for each shard.

```python
from pathlib import Path
from queue import SimpleQueue

from data_quality_toolkit.human1m.writer import begin_shard

destination = Path("recordings/shard-001")
destination.parent.mkdir(parents=True, exist_ok=True)
camera = "observation.images.main"
findings = SimpleQueue()
shard = begin_shard(
    destination,
    {"layout": "collection", "fps": 30, "views": {camera: {"width": 1280, "height": 720}}},
    on_validation=findings.put,
)
```

## Describe one episode

Use a stable episode ID so that a finding or a later review can identify the take. Calibration describes the delivered image, including any resize or crop. The numbers below illustrate the expected structure. Substitute your camera’s measured parameters and recording metadata.

```python
metadata = {
    "episode_id": "take-017",
    "rig_id": "rig-2",
    "collector_id": "operator-4",
    "scene_id": "kitchen-a",
    "task": "Wipe the table",
    "scene": "Apartment kitchen",
    "environment": "Apartment kitchen - Household",
    "country": "US",
    "capture_privacy": "private",
    "task_diversity_id": "wipe-table",
}
calibration = {
    "views": {
        camera: {
            "model": "pinhole",
            "parameter_names": ["fx", "fy", "cx", "cy"],
            "intrinsics": [800.0, 800.0, 640.0, 360.0],
        }
    },
    "extrinsics": {},
}
episode = shard.begin_episode(metadata, calibration)
path = episode.reserve_video_path(camera, (1280, 720), "h264")
```

Open your MP4 encoder at `path`. Feed it the images for this episode in presentation order. Keep its count of written images. You can submit observations while the encoder is open.

## Write an observation

For each presented image, open a frame at its zero-based index and measured episode-relative time in seconds. The example uses application variables for the ten measured fields. Supply camera position in meters and rotation as an XYZW unit quaternion. Each hand has 21 joint positions and 21 joint rotations. The visibility mask is 0 or 1 and confidence ranges from 0 to 1.

```python
frame = episode.begin_frame(frame_index, timestamp_s)
frame.write("observation.state.camera_position", camera_position)
frame.write("observation.state.camera_rotation", camera_rotation)
frame.write("observation.state.hand_left_cam", left_positions)
frame.write("observation.state.hand_left_cam_rotation", left_rotations)
frame.write("left_hand_mask", left_visible)
frame.write("left_hand_confidence", left_confidence)
frame.write("observation.state.hand_right_cam", right_positions)
frame.write("observation.state.hand_right_cam_rotation", right_rotations)
frame.write("right_hand_mask", right_visible)
frame.write("right_hand_confidence", right_confidence)
frame.end()
```

A successful field write copies the value, so your application can reuse its buffer. If `begin_frame` raises `BlockingIOError`, retain the measurements and retry the same index once the writer has capacity. To abandon an open frame and start that index again, call `frame.discard()`. To receive a staging notification for a completed frame, pass a zero-argument callable to `frame.end(on_complete=...)`. It runs after that frame’s row group flushes successfully.

## Close the video and publish

Flush and close your encoder first. Pass its count of **presented images** to the writer. The writer checks the closed MP4 against the episode observations.

```python
episode.submit_video_file(camera, frame_count)
episode.end_episode()
shard.end_shard()
```

Episode close queues verification. You can then open the next episode or finish the shard. Shard close waits for verification, publication and outstanding validation callbacks. A recording path that must not wait calls `shard.end_shard(on_complete=callback)`, which returns at once and calls `callback` once, on a background thread, after the shard is published or failed. After successful publication, inspect the delivered observation table independently:

```python
import pyarrow.parquet as pq

table_path = destination / "data" / "chunk-000" / "file-000.parquet"
rows = pq.read_table(table_path, columns=["episode_index", "frame_index", "timestamp"])
print(rows.slice(0, 3))
```

## Handle a recording problem

A validation callback can run on any thread while the shard is open or closing. The queue in this example lets the application handle findings on its workflow thread. Route each finding by its `code` and `effect`. Use `episode_index`, `frame_index`, `field` and `video_id` to locate the problem. An advisory permits recording to continue. A rejected input can be corrected. A publication-blocking finding tells the workflow to hold the shard.

If an encoder fails, close it and report the reason on the reserved video. For example, `episode.submit_video_file(camera, failure_reason="Encoder stopped: disk full")` sends that exact reason in the validation finding’s message. To abandon the entire open shard, stop producers, close their encoders and call `shard.discard()`. After successful cleanup you can open the same destination again.

## Choose how much to validate

By default the writer checks what you hand it and what it publishes. To add recording-health warnings while you record, or readback of the stored tables for delivery, open the shard with `validation_level="capture"` or `"audit"`. The levels, the finding fields, the thread guarantees and the optional timing arguments are in the validation API guide (`writer/validator/README.md`, published as "Human-1M validation API guide"). Every rule, with its level, thresholds and example evidence, is in the rule reference (`writer/validator/checks.md`, published as "Human-1M validation rules").
