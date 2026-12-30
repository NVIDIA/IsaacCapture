<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# human1m.reader — read Human-1M shards

`data_quality_toolkit.human1m.reader` reads Human-1M v1.7.1 (LeRobot v3.0) shards, of either delivery layout, with
NumPy and `pyarrow` only: no decoder, capture runtime or scoring code is imported. Listing shards, episodes, fields
and video references reads metadata only and never opens an MP4.

```python
from data_quality_toolkit.human1m import reader

with reader.open_shard(shard_path) as shard:  # or: for path in reader.discover_shards(delivery, version="v2")
    for name, field in shard.observations.items():
        print(name, field.dtype, field.shape, field.nullable)

    for ref in shard.episodes():
        if ref.frame_count < 300:
            continue
        with shard.open_episode(ref) as episode:
            rows = episode.read(
                observations=["timestamp", "observation.state.hand_left_cam", "left_hand_confidence"],
                num_frames=300,
            )
            joints = rows["observation.state.hand_left_cam"]  # (300, 21, 3)
            video = episode.videos[episode.reference_view]
            print(video.filename, video.start_s, video.end_s, video.frame_count)
```

- **Episode references.** `shard.episodes()` yields frozen `EpisodeRef` values that serialize with `to_dict()` and
  `EpisodeRef.from_dict()`. A reference pins the shard's metadata and file revision; `open_episode` raises
  `StaleReferenceError` if the shard changed or the reference came from another shard.
- **Reading.** `episode.read(first_frame=0, num_frames=None, *, observations=None)` returns a dictionary of arrays in
  stored frame order: scalars `(N,)`, camera position `(N, 3)` and rotation `(N, 4)` (XYZW), hands `(N, 21, 3)` and
  `(N, 21, 4)`, declared per-frame transforms `(N, 4, 4)`, strings as object arrays. Ranges are zero-based and
  episode-local; a negative or out-of-range request raises `ValueError`, and a read at the end returns typed empty
  arrays. `episode.scan(..., batch_size=1024)` yields the same dictionary in bounded, independent batches.
- **Availability.** A field an episode declares unavailable (`isaac_capture_extensions`, `unavailable_fields`) is read
  as a masked array whose mask is true everywhere, and `field.nullable` is true. A stored zero, such as a
  zero-confidence hand sentinel, is data and is not masked. A null in a field that is not declared nullable raises
  `ShardFormatError`.
- **Masked values and writability.** Masked entries hold 0 underneath, so dropping a mask (`.data`, `.filled(0)`)
  reads 0, e.g. a hand confidence of 0.0; keep the mask when it matters. Arrays may be read-only views of Arrow
  buffers; copy before writing in place.
- **Reference portability.** A reference holds the shard's resolved absolute path and a revision derived from file
  modification times, so it is valid only for the same location and unmodified files; copying or moving the shard
  makes it raise `StaleReferenceError`.
- **Revision scope.** A reference's `revision` covers the bytes of `info.json` (hashed) and the size and modification time of the metadata tables, dictionaries, data files and video files (stat only for those; their content is not opened), so it detects a changed or replaced shard, including a same-length edit of `info.json`, but not a same-size edit of another file with an unchanged time. The revision is captured when a `Shard` opens, so the shard's files must not change while it is in use: a file replaced after opening is not detected, and a fresh `Shard` rejects the old reference.
- **Videos.** `episode.videos` maps each full feature key to an immutable `VideoRef` (`name`, `filename`, `start_s`,
  `end_s`, `frame_count`, `width`, `height`, `fps`, `codec`). Frame k of every view is the k-th presented image of
  that view's own `[start_s, end_s)` segment; nothing is inferred from frame rate and no frame is decoded.
- **Camera timing.** A shard may carry `extensions/acquisition/v1/camera_timing.parquet`: per original camera and
  episode, the number of samples recorded and the capture time of the first and last, with the basis of those times.
  `episode.camera_timing` maps source name to an immutable `CameraTiming`, is `None` without the file and is empty
  for an episode the file has no rows for. The file is part of the revision; it is read once per open shard, only on
  first access. Damage (including something other than a regular file at that path) raises `AcquisitionError` there
  and nowhere else; see [Camera timing](https://github.com/NVIDIA/IsaacCapture/blob/main/data_quality_toolkit/human1m/extensions.md#camera-timing) for the format. It holds no per-frame data, so it cannot
  show gaps or jitter, only an average rate over each camera's own span.
- **Metadata.** `shard.info`, `shard.features` and `shard.tables` (Arrow tables) expose what is stored;
  `episode.metadata`, `calibration`, `annotations` and `capabilities` expose per-episode values. Null calibration
  stays `None`.
- **Data sources.** `shard.data_sources` is the `data_sources` declaration (for example `{"hands": ..., "cameras": ...}`, without the storage version) shared by every episode of the shard (for example how its hand poses were produced), or `None` when the shard declares none; the value is a copy and categories this reader does not know are kept as stored. An unsupported version raises `UnsupportedVersionError` and a malformed value `ShardFormatError` when the property is read, not when the shard opens.

Pictures and presentation times need the optional PyAV module (`pip install av`, the `human1m-video` extra); it is imported only when `video.read_frame(frame)`, `video.read(first_frame, num_frames)`, `video.scan(first_frame, num_frames, batch_size=32)` or `video.timestamps()` is called. Frame k is the k-th picture, in presentation order, of that view's own `[start_s, end_s)` segment; timestamps are the container's presentation times in seconds on the MP4's own timeline (`float64`), read from packet timing without decoding. Reads outside the segment raise `ValueError`, and a missing or damaged file, an ambiguous presentation time or a picture count that differs from the episode's frame count raises `MediaError`.

`reader.discover_episodes(delivery)` returns every episode reference of a delivery and raises `AmbiguousIdentityError` when two shards hold the same episode ID.

Errors name the shard, episode and range: `UnsupportedVersionError` (unknown codebase, format or extension
version), `ShardFormatError` (missing, unreadable or inconsistent files, including rows that do not belong to the episode), `MediaError` (video file or decoder problems), `AcquisitionError` (damaged camera timing), `AmbiguousIdentityError` (duplicate
episode index or ID) and `StaleReferenceError`, all subclasses of `ReaderError`.
