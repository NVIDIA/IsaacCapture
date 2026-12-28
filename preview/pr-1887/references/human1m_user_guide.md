<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

<a id="writing-a-human-1m-dataset-in-python"></a>

# Writing a Human-1M dataset in Python

A **shard** is a directory of recordings that you publish together. Each recording is an **episode**. An episode has one MP4 per declared camera and one observation row per output frame. The row holds numeric measurements such as camera position and hand joints. The writer stores the rows in Parquet, a binary table format, and writes the metadata that connects row 0 to the first presented image in each video, row 1 to the second, and so on.

This guide walks through a single-camera recording. You supply the measured observations, episode metadata and calibration, and use your own video encoder. For method signatures, accepted values and exceptions, see the Python API reference (`docs/source/references/human1m_writer.rst`, published as “Human-1M shard writer”).

<a id="open-a-shard"></a>

## Open a shard

From the Isaac Capture source checkout, install the writer dependencies with `uv sync --project data_quality_toolkit --extra human1m`. Run Python from the repository root using `uv run --project data_quality_toolkit --extra human1m python`. The `ffprobe` tool must be on `PATH`: the writer reads each video’s presentation interval with it. The destination’s parent directory must exist. Choose a new directory name for each shard.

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
    {"layout": "collection", "fps": 30, "views": [camera]},
    on_validation=findings.put,
)
if shard is None:
    raise RuntimeError("the shard was not opened; read the finding in `findings`")
```

`begin_shard` raises `UsageError` for a configuration or destination that is not valid, and returns `None` only when a validation finding, such as low free space at the `capture` level, refused the open. The rest of this guide checks each result the same way. The complete caller at the end shows the whole flow with cleanup.

<a id="describe-one-episode"></a>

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
if episode is None:
    shard.discard()
    raise RuntimeError("the episode was refused; read the finding in `findings`")
path = episode.reserve_video_path(camera)
```

To record how the stored hand poses were produced, pass `data_sources` to `end_shard`: `{"hands": {"type": "model", "name": "...", "version": "..."}}` for a named, versioned reconstruction (optionally `provider` and a lowercase hex `checkpoint_sha256`; `version` may be `None`), `{"hands": {"type": "hardware", "devices": [{"type": "glove", "side": "left"}]}}` for the devices that supplied them, or `{"hands": {"type": "unknown"}}`. A device may add `sdk_version` beside `firmware_version` and `plugin_version`. `"cameras"` maps a view ID of the shard to its source (`manufacturer`, `model`, `firmware_version`, `backend` of `argus` or `sipl`, `mock`; all optional, none inferred) and may stand without `hands`; a view ID that is not in the shard’s config raises `UsageError`. A model, a device or a camera may add `"mock": true` when it is generated and not a real model run or real equipment (`false` states it is real; absent means not stated). It applies to every episode in the shard, so end a shard per source. It describes poses already stored and never changes them. The writer validates and copies it before closing and stores it in `meta/info.json`; an invalid value, including a category other than `hands` or `cameras`, raises `UsageError` and nothing is closed.

Open your H.264 or H.265 MP4 encoder at `path`, at your camera’s own resolution. Each camera may have a different size; the first usable file of a camera sets its size and codec for the shard, and later episodes must match. Feed it the images for this episode in presentation order. Keep its count of written images. You can submit observations while the encoder is open.

<a id="write-an-observation"></a>

## Write an observation

For each presented image, open a frame at its zero-based index and measured episode-relative time in seconds. The example uses application variables for the ten measured fields. Supply camera position in meters and rotation as an XYZW unit quaternion. Each hand has 21 joint positions and 21 joint rotations. The visibility mask is 0 or 1 and confidence ranges from 0 to 1.

```python
def write_frame(episode, frame_index, timestamp_s, fields, timeout_s=5.0) -> bool:
    """Write one observation row; False means it was refused and nothing was kept."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            frame = episode.begin_frame(frame_index, timestamp_s)
            break
        except BlockingIOError:  # the writer's buffer is full and nothing was consumed: retry the same index
            if time.monotonic() > deadline:
                raise
            time.sleep(0.005)
    if frame is None:
        return False
    for name, value in fields.items():
        if not frame.write(name, value):
            frame.discard()
            return False
    if not frame.end():
        frame.discard()
        return False
    return True


fields = {
    "observation.state.camera_position": camera_position,
    "observation.state.camera_rotation": camera_rotation,
    "observation.state.hand_left_cam": left_positions,
    "observation.state.hand_left_cam_rotation": left_rotations,
    "left_hand_mask": left_visible,
    "left_hand_confidence": left_confidence,
    "observation.state.hand_right_cam": right_positions,
    "observation.state.hand_right_cam_rotation": right_rotations,
    "right_hand_mask": right_visible,
    "right_hand_confidence": right_confidence,
}
if not write_frame(episode, frame_index, timestamp_s, fields):
    ...  # fix the data and call write_frame again with the same index, or abort the take
```

A successful field write copies the value, so your application can reuse its buffer. A call that refuses your data consumes nothing, sends a finding to your callback (asynchronously, so it may arrive just after the call returns) and returns `None` for a handle or `False` for `write` and `frame.end`. Calls with invalid arguments or in the wrong order, such as a repeated field or a frame index that is not the next one, raise `UsageError`.

Each row must stay paired with its image in every view. If you encoded an image already, retry the same index or abort; omit an image only when you omit its row and the images of all other views together, before encoding any of them.

A refused `frame.end()` leaves the frame open. If a field was only missing, write it and call `end()` again. If a field you already wrote is inconsistent with another (for example zero hand confidence with nonzero joint positions), you cannot overwrite it: call `frame.discard()` and rebuild the frame at the same index, as `write_frame` does. An accepted `end()` closes the frame, even if `frame.end(wait_for_validation=True)` later returns `False` because a check blocked publication, so do not rebuild that index. Use an explicit `end()` rather than a `with` block: leaving a `with` block discards a frame whose end was refused without telling you.

`write_frame` retries `begin_frame` on `BlockingIOError` for the same index, with a bounded wait, because the writer has no capacity at that moment. To receive a staging notification for a completed frame, pass a zero-argument callable to `frame.end(on_complete=...)`. It runs after that frame’s row group flushes successfully.

<a id="declare-an-unavailable-field"></a>

## Declare an unavailable field

Some sources never delivered a hand label or a pose. Pass those names to `begin_episode(..., unavailable_fields=[...])` (only these are accepted: `left_hand_mask`, `right_hand_mask`, `left_hand_confidence`, `right_hand_confidence`, `observation.state.camera_position`, `observation.state.camera_rotation`, `observation.state.hand_left_cam`, `observation.state.hand_left_cam_rotation`, `observation.state.hand_right_cam` and `observation.state.hand_right_cam_rotation`; any other name raises `UsageError`) and omit them from every frame of that episode. The writer stores nulls in those columns, records the names in an `unavailable_fields` column of the episode table and the `isaac_capture_extensions` marker in `info.json`, and sends one `validation.skipped` finding (severity `info`) per check it therefore cannot run. Under `validation_policy="warn"` it also sends one `episode.unavailable_fields` warning per episode listing the names. This is an Isaac Capture extension: the shard still declares `v1.7.1`, which does not define nulls, so a strict v1.7.1 reader must treat these columns as absent for those episodes rather than as measurements.

<a id="close-the-video-and-publish"></a>

## Close the video and publish

Flush and close your encoder first. Pass its count of **presented images** to the writer. The writer checks the closed MP4 against the episode observations.

```python
if not episode.submit_video_file(camera, frame_count):
    ...  # refused (a missing file or malformed timing): see the finding, fix and submit again
if not episode.end_episode(wait_for_validation=True):
    ...  # an open frame was abandoned or a check of this episode blocked publication
if not shard.end_shard():
    ...  # not published as verified: inspect the findings, then shard.discard()
```

Episode close queues verification, and `wait_for_validation=True` also waits for it. You can then open the next episode or finish the shard. `end_shard()` waits for verification, publication and outstanding validation callbacks, and returns `True` only if the shard was published as verified, so gate any hand-off of the destination on it. A recording path that must not wait calls `shard.end_shard(on_complete=callback)`, which returns at once and calls `callback` once, on a background thread, after the shard is published or failed. The callback receives no arguments: read `shard.published` inside it, which is `True` only when the shard was published as verified, and use the findings to explain a failure. After successful publication, inspect the delivered observation table independently:

```python
import pyarrow.parquet as pq

table_path = destination / "data" / "chunk-000" / "file-000.parquet"
rows = pq.read_table(table_path, columns=["episode_index", "frame_index", "timestamp"])
print(rows.slice(0, 3))
```

<a id="handle-a-recording-problem"></a>

## Handle a recording problem

A validation callback can run on any thread while the shard is open or closing. The queue in this example lets the application handle findings on its workflow thread. Route each finding by its `code` and `effect`. Use `episode_index`, `frame_index`, `field` and `video_id` to locate the problem. An advisory permits recording to continue. A rejected input can be corrected. A publication-blocking finding tells the workflow to hold the shard.

If an encoder fails, close it and report the reason on the reserved video. For example, `episode.submit_video_file(camera, failure_reason="Encoder stopped: disk full")` sends that exact reason in the validation finding’s message. To abandon the entire open shard, stop producers, close their encoders and call `shard.discard()`. After successful cleanup you can open the same destination again.

<a id="choose-how-much-to-validate"></a>

## Choose how much to validate

By default the writer checks what you hand it and what it publishes. To add recording-health warnings while you record, or readback of the stored tables for delivery, open the shard with `validation_level="capture"` or `"audit"`. The levels, the finding fields, the thread guarantees and the optional timing arguments are in the validation API guide (`writer/validator/README.md`), published on the Human-1M validation page. Every rule, with its level, thresholds and example evidence, is in the rule reference (`writer/validator/checks.md`), published on the same page.

Some findings say what to do:

- `calibration.inconsistent` (every level): a repeated parameter name or a zero or negative pinhole `fx` or `fy` is refused, so `begin_episode` returns `None` and delivers the finding. Correct the intrinsics and call `begin_episode` again; nothing was written.
- `hand.geometry_missing` (`capture`): a hand with positive confidence and every joint at zero means the joint output was not filled in. Write a measured confidence of 0 when the hand was not tracked, or the joints you have.
- `timing.observation_gap` (`capture`): names the two stored rows around a pause longer than `observation_gap_s`. Check whether rows were dropped before submission.
- `timing.reference_offset` (`capture`): a video’s exposure times differ from the stored row times on many rows, whether or not the cameras agree with each other. Check the clock mapping you supplied.
- `subtask.no_observations` (`capture`): an annotated occurrence that no stored row falls in. Correct its interval.
- `audit.index_mismatch` and `audit.reference_mismatch` (`audit`): the written files disagree with each other and publication is blocked. Copy the finding and the staging directory first, because `discard()` deletes staging, then discard the shard and report it.

A check that lacks the evidence it needs usually does not run silently; when the writer knows the evidence is missing, a `validation.skipped` finding of severity `info` says which check was not evaluated and why. Checks that depend on timing you did not supply (see the validation API guide) simply do not run and raise nothing.

<a id="a-complete-caller"></a>

## A complete caller

This function records one shard with one camera and shows the control flow around each result: it gates publication on a successful waiting close and discards the shard on any failure, including an exception, and reports a failed cleanup.

```python
def record_shard(destination, camera, episodes, findings) -> bool:
    shard = begin_shard(
        destination, {"layout": "collection", "fps": 30, "views": [camera]}, on_validation=findings.put
    )
    if shard is None:
        return False
    try:
        for metadata, calibration, frames, encode in episodes:
            episode = shard.begin_episode(metadata, calibration)
            if episode is None:
                return False
            path = episode.reserve_video_path(camera)
            for index, (timestamp_s, fields) in enumerate(frames):
                if not write_frame(episode, index, timestamp_s, fields):
                    return False
            frame_count = encode(path)  # your encoder writes and closes the MP4 at `path`
            if not episode.submit_video_file(camera, frame_count):
                return False
            if not episode.end_episode(wait_for_validation=True):
                return False
        return shard.end_shard()
    finally:
        if not shard.published and not any(shard.discard() for _ in range(3)):
            raise OSError(f"could not remove {destination}.partial")
```

`record_shard` returns `True` only when the shard was published as verified. The `finally` block tests `shard.published`, not whether the destination exists, because the destination can pre-exist. It removes an unpublished shard, so a failed or interrupted run normally leaves no `.partial` directory behind. `discard()` returns `False` if the cleanup failed; the staging directory is then still there, so the function retries it and raises if it still fails, because the caller cannot retry once it has lost the handle. A shard whose findings could not all be delivered is never published, and `end_shard()` returns `False`.

For method signatures, accepted values and exceptions, see [Human-1M shard writer](human1m_writer.md). For validation levels and findings, see [Human-1M writer validation](human1m_validation.md), which also lists every rule.
