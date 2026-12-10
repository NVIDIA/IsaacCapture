<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# humanm1 — Human-1M v1.7.1 shard writer

`data_quality_toolkit.humanm1` writes Human-1M v1.7.1 (LeRobot v3.0) shards. Your application encodes each camera's
MP4 at a path the writer reserves and submits the numeric observations frame by frame; the writer builds the
Parquet tables, verifies the closed videos and publishes the shard atomically. It needs `pyarrow` and
`opencv-python-headless` (`uv sync --extra humanm1`); `ffprobe` is optional and enables the keyframe-spacing check.

```python
from data_quality_toolkit.humanm1.writer import begin_shard

findings = []
shard = begin_shard(
    "out/shard",
    {"layout": "collection", "fps": 30, "views": {"observation.images.main": {"width": 1920, "height": 1080}}},
    on_validation=findings.append,  # called from any thread with an immutable ValidationFinding
)
episode = shard.begin_episode(metadata, calibration)

path = episode.reserve_video_path("observation.images.main", (1920, 1080), "h264")
frame_count = encode_camera_to(path)  # your encoder: write, flush and close the MP4
episode.submit_video_file("observation.images.main", frame_count)

for index, (timestamp, sample) in enumerate(samples):
    while True:
        try:
            frame = episode.begin_frame(index, timestamp)
            break
        except BlockingIOError:  # buffer full; nothing was consumed
            wait_for_capacity()
    frame.write("observation.state.camera_position", sample.camera_position)
    # ... the other nine fields ...
    frame.end(on_complete=None)  # optional zero-argument callback after the row is flushed

episode.end_episode()  # returns immediately; verification runs on the writer thread
shard.end_shard()  # blocks until the shard is published (or blocked) and every finding is delivered
```

Every call returns immediately except `end_shard`. Results come back as `ValidationFinding` values: an
`effect` of `input_rejected` means the call also raised `WriterError`, and `publication_blocked` means the shard
will not be published. After `end_shard` the destination exists only if the shard was published. Use
`shard.discard()` to abandon an unpublished shard. For a step-by-step walkthrough see the [user guide](USER_GUIDE.md); parameters, units and exceptions are in the
[reference page](../../docs/source/references/human1m_writer.rst).
