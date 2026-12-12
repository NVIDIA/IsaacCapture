<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Human-1M writer validation rules

Generated from `rules.py` by `python -m data_quality_toolkit.human1m.writer.validator`; do not edit by hand.
The API guide (`README.md`) covers levels, the callback and guarantees.

Rules are listed once, grouped by the minimum `validation_level` that runs them: Integrity, Capture, Audit.
The levels are cumulative. `integrity` (the default) runs the Integrity rules; `capture` runs Integrity and Capture;
`audit` runs all three. Each rule is listed once, under its minimum level, and runs whenever the shard's
level is at or above it and its evidence is available. Severity and effect belong to the rule and do not
change with the level.

Phases: `declaration`, `observation`, `video`, `episode_close`, `shard_close`. Effects: `continues` (warn),
`input_rejected` (reject), `publication_blocked` (block). Every code has `rule_version` 1 unless the entry
says otherwise.

## Integrity

The default level checks every input and stored result the writer needs to produce a consistent shard, and refuses or blocks what would corrupt it.

### Destination, configuration and calibration

*Setup arguments and calibration accepted.*

#### shard.destination

- **Failure condition:** The destination exists, or its parent is not a directory.
- **Inputs:** Filesystem state at open.
- **Policy:** None.
- **Callback parameters:** `code` `shard.destination`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard destination; episode and frame fields are None.
- **Example evidence:** observed an existing destination; expected a new path.

#### shard.staging

- **Failure condition:** The ``<destination>.partial`` staging directory exists or cannot be created.
- **Inputs:** Filesystem state at open.
- **Policy:** None.
- **Callback parameters:** `code` `shard.staging`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard destination; episode and frame fields are None. The message names the ``.partial`` path so the workflow can check ownership.
- **Example evidence:** ``/data/shard-001.partial already exists``.

#### config.invalid

- **Failure condition:** The configuration is not a mapping or ``ShardConfig``, or cannot be copied.
- **Inputs:** The ``config`` argument.
- **Policy:** None.
- **Callback parameters:** `code` `config.invalid`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard destination; episode and frame fields are None.
- **Example evidence:** ``config.views must be a mapping``.

#### config.layout

- **Failure condition:** ``layout`` is not ``collection`` or ``packaging``.
- **Inputs:** ``config.layout``.
- **Policy:** None.
- **Callback parameters:** `code` `config.layout`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard destination; episode and frame fields are None.
- **Example evidence:** The message states the observed condition.

#### config.fps

- **Failure condition:** The nominal frame rate is not a positive integer.
- **Inputs:** ``config.fps``.
- **Policy:** Positive integer, frames/s.
- **Callback parameters:** `code` `config.fps`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard, ``field=config.fps``.
- **Example evidence:** observed 0; expected a positive integer; unit frames/s.

#### config.views

- **Failure condition:** No view is declared, a view ID is malformed, or its size is not a positive integer pair.
- **Inputs:** ``config.views``.
- **Policy:** None.
- **Callback parameters:** `code` `config.views`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard destination; episode and frame fields are None.
- **Example evidence:** The message states the observed condition.

#### config.calibration_features

- **Failure condition:** A calibration feature declaration is malformed.
- **Inputs:** ``config.calibration_features``.
- **Policy:** None.
- **Callback parameters:** `code` `config.calibration_features`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard destination; episode and frame fields are None.
- **Example evidence:** The message states the observed condition.

#### config.subtask_columns

- **Failure condition:** An extra subtask column declaration is malformed.
- **Inputs:** ``config.subtask_columns``.
- **Policy:** None.
- **Callback parameters:** `code` `config.subtask_columns`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard destination; episode and frame fields are None.
- **Example evidence:** The message states the observed condition.

#### config.capture_policy

- **Failure condition:** ``capture_policy`` names an unknown threshold or a non-positive value.
- **Inputs:** ``config.capture_policy``.
- **Policy:** None.
- **Callback parameters:** `code` `config.capture_policy`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard destination; episode and frame fields are None.
- **Example evidence:** The message states the observed condition.

#### config.vendor_id

- **Failure condition:** ``vendor_id`` is missing for packaging or present for collection.
- **Inputs:** ``config.vendor_id``.
- **Policy:** None.
- **Callback parameters:** `code` `config.vendor_id`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard destination; episode and frame fields are None.
- **Example evidence:** The message states the observed condition.

#### episode.open

- **Failure condition:** An episode is begun while another is open.
- **Inputs:** Call order.
- **Policy:** None.
- **Callback parameters:** `code` `episode.open`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard.
- **Example evidence:** The message states the observed condition.

#### episode.metadata

- **Failure condition:** Episode metadata is invalid, or calibration has malformed intrinsics or a nonrigid transform.
- **Inputs:** Metadata mapping and calibration.
- **Policy:** Intrinsics count equals the declared model parameters; extrinsics are rigid 4x4.
- **Callback parameters:** `code` `episode.metadata`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Episode; ``field`` names the calibration entry and ``video_id`` the view for intrinsics.
- **Example evidence:** observed 3 parameters; expected 4; unit parameters.

#### episode.duplicate

- **Failure condition:** The episode ID already exists in the shard.
- **Inputs:** ``metadata['episode_id']``.
- **Policy:** None.
- **Callback parameters:** `code` `episode.duplicate`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Episode ID.
- **Example evidence:** The message states the observed condition.

#### backfill.rig_id

- **Failure condition:** ``rig_id`` was passed as an explicit null.
- **Inputs:** Episode metadata.
- **Policy:** None.
- **Callback parameters:** `code` `backfill.rig_id`; severity `warning`; `rule_version` 1; phase / effect `declaration` / `continues`. Location: Episode, ``field=rig_id``.
- **Example evidence:** The message states the observed condition.

#### backfill.collector_id

- **Failure condition:** ``collector_id`` was passed as an explicit null.
- **Inputs:** Episode metadata.
- **Policy:** None.
- **Callback parameters:** `code` `backfill.collector_id`; severity `warning`; `rule_version` 1; phase / effect `declaration` / `continues`. Location: Episode, ``field=collector_id``.
- **Example evidence:** The message states the observed condition.

#### backfill.scene_id

- **Failure condition:** ``scene_id`` was passed as an explicit null.
- **Inputs:** Episode metadata.
- **Policy:** None.
- **Callback parameters:** `code` `backfill.scene_id`; severity `warning`; `rule_version` 1; phase / effect `declaration` / `continues`. Location: Episode, ``field=scene_id``.
- **Example evidence:** The message states the observed condition.

#### backfill.task

- **Failure condition:** ``task`` was passed as an explicit null.
- **Inputs:** Episode metadata.
- **Policy:** None.
- **Callback parameters:** `code` `backfill.task`; severity `warning`; `rule_version` 1; phase / effect `declaration` / `continues`. Location: Episode, ``field=task``.
- **Example evidence:** The message states the observed condition.

#### backfill.scene

- **Failure condition:** ``scene`` was passed as an explicit null.
- **Inputs:** Episode metadata.
- **Policy:** None.
- **Callback parameters:** `code` `backfill.scene`; severity `warning`; `rule_version` 1; phase / effect `declaration` / `continues`. Location: Episode, ``field=scene``.
- **Example evidence:** The message states the observed condition.

#### backfill.environment

- **Failure condition:** ``environment`` was passed as an explicit null.
- **Inputs:** Episode metadata.
- **Policy:** None.
- **Callback parameters:** `code` `backfill.environment`; severity `warning`; `rule_version` 1; phase / effect `declaration` / `continues`. Location: Episode, ``field=environment``.
- **Example evidence:** The message states the observed condition.

#### backfill.country

- **Failure condition:** ``country`` was passed as an explicit null.
- **Inputs:** Episode metadata.
- **Policy:** None.
- **Callback parameters:** `code` `backfill.country`; severity `warning`; `rule_version` 1; phase / effect `declaration` / `continues`. Location: Episode, ``field=country``.
- **Example evidence:** The message states the observed condition.

#### backfill.capture_privacy

- **Failure condition:** ``capture_privacy`` was passed as an explicit null.
- **Inputs:** Episode metadata.
- **Policy:** None.
- **Callback parameters:** `code` `backfill.capture_privacy`; severity `warning`; `rule_version` 1; phase / effect `declaration` / `continues`. Location: Episode, ``field=capture_privacy``.
- **Example evidence:** The message states the observed condition.

#### backfill.task_diversity_id

- **Failure condition:** ``task_diversity_id`` was passed as an explicit null.
- **Inputs:** Episode metadata.
- **Policy:** None.
- **Callback parameters:** `code` `backfill.task_diversity_id`; severity `warning`; `rule_version` 1; phase / effect `declaration` / `continues`. Location: Episode, ``field=task_diversity_id``.
- **Example evidence:** The message states the observed condition.

#### backfill.calibration

- **Failure condition:** A view's calibration was passed as an explicit null.
- **Inputs:** ``calibration.views``.
- **Policy:** None.
- **Callback parameters:** `code` `backfill.calibration`; severity `warning`; `rule_version` 1; phase / effect `declaration` / `continues`. Location: Episode, ``video_id``.
- **Example evidence:** The message states the observed condition.

#### backfill.extrinsics

- **Failure condition:** An extrinsic transform was passed as an explicit null.
- **Inputs:** ``calibration.extrinsics``.
- **Policy:** None.
- **Callback parameters:** `code` `backfill.extrinsics`; severity `warning`; `rule_version` 1; phase / effect `declaration` / `continues`. Location: Episode, ``field`` the transform name.
- **Example evidence:** The message states the observed condition.

### Capture and storage failure

*Failures the capture side reports.*

#### video.capture_failed

- **Failure condition:** The caller ended a reserved video as failed, for example after recorder backpressure.
- **Inputs:** ``failure_reason`` of ``submit_video_file``.
- **Policy:** None.
- **Callback parameters:** `code` `video.capture_failed`; severity `error`; `rule_version` 1; phase / effect `video` / `publication_blocked`. Location: Episode and ``video_id``; ``message`` is the supplied reason, verbatim.
- **Example evidence:** ``Recorder queue retry deadline exceeded``. Temporary row-buffer pressure is ``BlockingIOError`` at frame admission, not a finding.

#### writer.io_failed

- **Failure condition:** The writer failed to write, read or publish a file.
- **Inputs:** Filesystem errors on the writer threads.
- **Policy:** None.
- **Callback parameters:** `code` `writer.io_failed`; severity `error`; `rule_version` 1; phase / effect `observation` / `publication_blocked`; `episode_close` / `publication_blocked`; `shard_close` / `publication_blocked`. Location: Episode and ``path`` of the failing file; ``message`` carries the filesystem error.
- **Example evidence:** phase ``episode_close``, episode 0, ``episode_000.parquet``: ``OSError: No space left on device``.
- **Migration:** Replaces `storage.write`; the same conditions, one finding each, never both.

### Frame sequence and observation validity

*Frame order and observation values.*

#### frame.open

- **Failure condition:** A frame is begun while another is open.
- **Inputs:** Call order.
- **Policy:** None.
- **Callback parameters:** `code` `frame.open`; severity `error`; `rule_version` 1; phase / effect `observation` / `input_rejected`. Location: Episode, frame.
- **Example evidence:** The message states the observed condition.

#### frame.index

- **Failure condition:** The frame index skips or repeats.
- **Inputs:** ``begin_frame`` index.
- **Policy:** Next consecutive index.
- **Callback parameters:** `code` `frame.index`; severity `error`; `rule_version` 1; phase / effect `observation` / `input_rejected`. Location: Episode and submitted frame index.
- **Example evidence:** observed 44; expected 43.

#### frame.timestamp

- **Failure condition:** The timestamp is not finite, nonnegative, increasing and distinct at float32 precision.
- **Inputs:** ``begin_frame`` timestamp.
- **Policy:** Strictly greater than the previous timestamp; unit s.
- **Callback parameters:** `code` `frame.timestamp`; severity `error`; `rule_version` 1; phase / effect `observation` / `input_rejected`. Location: Episode and frame.
- **Example evidence:** observed 1.40 s; expected greater than 1.40 s.

#### frame.abandoned

- **Failure condition:** A frame was begun and never ended.
- **Inputs:** Open frame at ``end_episode``.
- **Policy:** None.
- **Callback parameters:** `code` `frame.abandoned`; severity `error`; `rule_version` 1; phase / effect `episode_close` / `publication_blocked`. Location: Episode and frame.
- **Example evidence:** The message states the observed condition.

#### observation.invalid

- **Failure condition:** A field has an invalid shape, rotation or numeric value.
- **Inputs:** ``frame.write`` value.
- **Policy:** Finite; unit quaternions; mask 0 or 1; confidence in [0, 1].
- **Callback parameters:** `code` `observation.invalid`; severity `error`; `rule_version` 1; phase / effect `observation` / `input_rejected`. Location: Episode, frame and field.
- **Example evidence:** ``camera_position``: observed shape [2]; expected [3].

#### observation.duplicate

- **Failure condition:** A field was written twice in one frame.
- **Inputs:** ``frame.write``.
- **Policy:** None.
- **Callback parameters:** `code` `observation.duplicate`; severity `error`; `rule_version` 1; phase / effect `observation` / `input_rejected`. Location: Episode, frame and field.
- **Example evidence:** The message states the observed condition.

#### observation.missing

- **Failure condition:** A required field is absent at ``frame.end``.
- **Inputs:** Fields written to the frame.
- **Policy:** Every supplied and declared per-frame field.
- **Callback parameters:** `code` `observation.missing`; severity `error`; `rule_version` 1; phase / effect `observation` / `input_rejected`. Location: Episode, frame and the first missing field.
- **Example evidence:** observed absent; expected required.

#### hand.joint_far

- **Failure condition:** A tracked hand joint is farther from the camera than the range.
- **Inputs:** Hand joint positions.
- **Policy:** 5 m.
- **Callback parameters:** `code` `hand.joint_far`; severity `warning`; `rule_version` 1; phase / effect `observation` / `continues`. Location: Episode and frame.
- **Example evidence:** expected 5 m.

#### timing.invalid

- **Failure condition:** ``source_timing`` or ``timing`` is malformed.
- **Inputs:** ``begin_frame(source_timing=)`` and ``submit_video_file(timing=)``.
- **Policy:** Finite seconds; ``before <= timestamp <= after`` and ``before < after``; positive rate; segments cover half-open index ranges.
- **Callback parameters:** `code` `timing.invalid`; severity `error`; `rule_version` 1; phase / effect `observation` / `input_rejected`; `video` / `input_rejected`. Location: Episode, frame or ``video_id``, and ``source_id`` for a source entry.
- **Example evidence:** ``left_hand`` bracket ends before the frame timestamp.

#### subtask.invalid

- **Failure condition:** A subtask occurrence is malformed.
- **Inputs:** ``write_subtask``.
- **Policy:** None.
- **Callback parameters:** `code` `subtask.invalid`; severity `error`; `rule_version` 1; phase / effect `episode_close` / `input_rejected`. Location: Episode, ``source_id``.
- **Example evidence:** The message states the observed condition.

#### subtask.coverage

- **Failure condition:** Subtask intervals leave a gap, overlap or do not cover every observation.
- **Inputs:** Subtask intervals and stored timestamps.
- **Policy:** None.
- **Callback parameters:** `code` `subtask.coverage`; severity `error`; `rule_version` 1; phase / effect `episode_close` / `publication_blocked`. Location: Episode.
- **Example evidence:** The message states the observed condition.

### Delivered media and source completeness

*Delivered videos and required sources.*

#### video.unknown

- **Failure condition:** The video ID is not a declared view.
- **Inputs:** ``reserve_video_path``.
- **Policy:** None.
- **Callback parameters:** `code` `video.unknown`; severity `error`; `rule_version` 1; phase / effect `video` / `input_rejected`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.reserved

- **Failure condition:** The video was already reserved.
- **Inputs:** ``reserve_video_path``.
- **Policy:** None.
- **Callback parameters:** `code` `video.reserved`; severity `error`; `rule_version` 1; phase / effect `video` / `input_rejected`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.resolution

- **Failure condition:** The reserved or encoded size differs from the declaration.
- **Inputs:** Reserved size; decoded size at close.
- **Policy:** Declared width and height; unit pixels.
- **Callback parameters:** `code` `video.resolution`; severity `error`; `rule_version` 1; phase / effect `video` / `input_rejected`; `video` / `publication_blocked`. Location: Episode and ``video_id``.
- **Example evidence:** observed [1280, 720]; expected [1920, 1080]; unit pixels.

#### video.codec

- **Failure condition:** The codec is not h264 or h265, or the file holds another codec than reserved.
- **Inputs:** Reserved and decoded codec.
- **Policy:** None.
- **Callback parameters:** `code` `video.codec`; severity `error`; `rule_version` 1; phase / effect `video` / `input_rejected`; `video` / `publication_blocked`. Location: Episode and ``video_id``.
- **Example evidence:** observed h265; expected h264.

#### video.path

- **Failure condition:** The reserved path resolves outside staging.
- **Inputs:** Reserved path.
- **Policy:** None.
- **Callback parameters:** `code` `video.path`; severity `error`; `rule_version` 1; phase / effect `video` / `input_rejected`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.unreserved

- **Failure condition:** A video is submitted without a reservation.
- **Inputs:** ``submit_video_file``.
- **Policy:** None.
- **Callback parameters:** `code` `video.unreserved`; severity `error`; `rule_version` 1; phase / effect `video` / `input_rejected`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.submitted

- **Failure condition:** A video is submitted twice.
- **Inputs:** ``submit_video_file``.
- **Policy:** None.
- **Callback parameters:** `code` `video.submitted`; severity `error`; `rule_version` 1; phase / effect `video` / `input_rejected`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.failure_reason

- **Failure condition:** Both a frame count and a failure reason, or a blank reason, was given.
- **Inputs:** ``submit_video_file``.
- **Policy:** None.
- **Callback parameters:** `code` `video.failure_reason`; severity `error`; `rule_version` 1; phase / effect `video` / `input_rejected`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.frame_count

- **Failure condition:** The submitted frame count is not a nonnegative integer.
- **Inputs:** ``frame_count``.
- **Policy:** None.
- **Callback parameters:** `code` `video.frame_count`; severity `error`; `rule_version` 1; phase / effect `video` / `input_rejected`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.missing

- **Failure condition:** The MP4 is missing at its reserved path at submission or at close.
- **Inputs:** Reserved path.
- **Policy:** None.
- **Callback parameters:** `code` `video.missing`; severity `error`; `rule_version` 1; phase / effect `video` / `input_rejected`; `video` / `publication_blocked`. Location: Episode, ``video_id`` and ``path``.
- **Example evidence:** ``videos/observation.images.main/chunk-000/file-000.mp4`` is absent.

#### video.unreadable

- **Failure condition:** The MP4 cannot be opened or decoded.
- **Inputs:** Decoder.
- **Policy:** None.
- **Callback parameters:** `code` `video.unreadable`; severity `error`; `rule_version` 1; phase / effect `video` / `publication_blocked`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.interval

- **Failure condition:** The presentation interval could not be read from every packet.
- **Inputs:** ``ffprobe`` packets.
- **Policy:** None.
- **Callback parameters:** `code` `video.interval`; severity `error`; `rule_version` 1; phase / effect `video` / `publication_blocked`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.fps

- **Failure condition:** The decoded frame rate differs from the declared rate.
- **Inputs:** Decoded rate.
- **Policy:** Relative difference above 1 %; unit fps.
- **Callback parameters:** `code` `video.fps`; severity `error`; `rule_version` 1; phase / effect `video` / `publication_blocked`. Location: Episode and ``video_id``.
- **Example evidence:** observed 24; expected 30; unit fps.

#### video.fps.unverified

- **Failure condition:** The decoded frame rate could not be read.
- **Inputs:** Decoder.
- **Policy:** None.
- **Callback parameters:** `code` `video.fps.unverified`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.codec.unrecognized

- **Failure condition:** The codec could not be identified.
- **Inputs:** Decoder.
- **Policy:** None.
- **Callback parameters:** `code` `video.codec.unrecognized`; severity `error`; `rule_version` 1; phase / effect `video` / `publication_blocked`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.inconsistent

- **Failure condition:** Two episodes deliver different sizes or codecs for one view.
- **Inputs:** Decoded size and codec.
- **Policy:** None.
- **Callback parameters:** `code` `video.inconsistent`; severity `error`; `rule_version` 1; phase / effect `video` / `publication_blocked`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.gop

- **Failure condition:** Keyframe spacing exceeds the limit.
- **Inputs:** Packet flags.
- **Policy:** 16 frames.
- **Callback parameters:** `code` `video.gop`; severity `error`; `rule_version` 1; phase / effect `video` / `publication_blocked`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.gop.unverified

- **Failure condition:** Keyframe spacing could not be read.
- **Inputs:** ``ffprobe``.
- **Policy:** None.
- **Callback parameters:** `code` `video.gop.unverified`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.crf

- **Failure condition:** The encoder CRF setting exceeds the limit.
- **Inputs:** Encoder setting in the file header.
- **Policy:** 18.
- **Callback parameters:** `code` `video.crf`; severity `error`; `rule_version` 1; phase / effect `video` / `publication_blocked`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.crf.unverified

- **Failure condition:** The file carries no encoder CRF setting.
- **Inputs:** File header.
- **Policy:** None.
- **Callback parameters:** `code` `video.crf.unverified`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode and ``video_id``.
- **Example evidence:** The message states the observed condition.

#### video.frame_count_mismatch

- **Failure condition:** The decoded image count differs from the count the caller reported for the closed file.
- **Inputs:** Decoded count and ``frame_count``.
- **Policy:** Equal; unit frames.
- **Callback parameters:** `code` `video.frame_count_mismatch`; severity `error`; `rule_version` 2; phase / effect `video` / `publication_blocked`. Location: Episode, ``video_id``, ``frame_index=None``.
- **Example evidence:** observed 299; expected 300; unit frames.
- **Migration:** Replaces the close-time use of `video.frame_count` (reported vs decoded count). `video.frame_count` now means only an invalid `frame_count` argument. The rows-versus-decoded comparison moved to `video.frame_parity`.

#### video.frame_parity

- **Failure condition:** The decoded image count differs from the episode's observation rows.
- **Inputs:** Decoded count of each view and the stored row count.
- **Policy:** Equal; unit frames.
- **Callback parameters:** `code` `video.frame_parity`; severity `error`; `rule_version` 1; phase / effect `episode_close` / `publication_blocked`. Location: Episode and the affected ``video_id``; the message names the comparison views.
- **Example evidence:** observed 299 frames; expected 300 rows.
- **Migration:** Split out of the old combined `video.frame_count` close-time check.

#### episode.required_source

- **Failure condition:** A required source has no delivered data: no observation rows, or a video that was never submitted or has zero images.
- **Inputs:** Stored rows and submitted videos.
- **Policy:** At least one data item.
- **Callback parameters:** `code` `episode.required_source`; severity `error`; `rule_version` 2; phase / effect `episode_close` / `publication_blocked`. Location: Episode and the required ``video_id``, or ``field=observations``.
- **Example evidence:** observed 0 data items; expected at least 1.
- **Migration:** Replaces `episode.empty` and the close-time `video.missing` for a video that was never submitted.

### Stored timestamp validity

*Timestamps as actually stored.*

#### episode.timestamp_integrity

- **Failure condition:** A stored observation timestamp moves backward, repeats or is nonfinite at float32 precision.
- **Inputs:** Stored ``timestamp`` column.
- **Policy:** Strictly increasing; unit s.
- **Callback parameters:** `code` `episode.timestamp_integrity`; severity `error`; `rule_version` 2; phase / effect `episode_close` / `publication_blocked`. Location: Episode, first offending frame and ``field=timestamp``.
- **Example evidence:** observed 1.20 s after 1.23 s; expected greater than 1.23 s.
- **Migration:** Replaces `frame.timestamp.precision`; the finding now names the first offending frame.

#### shard.empty

- **Failure condition:** The shard has no episode.
- **Inputs:** Episode list.
- **Policy:** None.
- **Callback parameters:** `code` `shard.empty`; severity `error`; `rule_version` 1; phase / effect `shard_close` / `publication_blocked`. Location: Shard.
- **Example evidence:** The message states the observed condition.

#### shard.episode_open

- **Failure condition:** ``end_shard`` is called while an episode is open.
- **Inputs:** Call order.
- **Policy:** None.
- **Callback parameters:** `code` `shard.episode_open`; severity `error`; `rule_version` 1; phase / effect `shard_close` / `input_rejected`. Location: Shard.
- **Example evidence:** The message states the observed condition.

#### shard.incomplete

- **Failure condition:** An episode did not verify, so nothing is published.
- **Inputs:** Episode outcomes.
- **Policy:** None.
- **Callback parameters:** `code` `shard.incomplete`; severity `error`; `rule_version` 1; phase / effect `shard_close` / `publication_blocked`. Location: Shard.
- **Example evidence:** The message states the observed condition.

#### shard.hours

- **Failure condition:** The shard exceeds the duration limit.
- **Inputs:** Stored frames and fps.
- **Policy:** 50 hours.
- **Callback parameters:** `code` `shard.hours`; severity `error`; `rule_version` 1; phase / effect `shard_close` / `publication_blocked`. Location: Shard.
- **Example evidence:** The message states the observed condition.

#### shard.verify

- **Failure condition:** The published tables disagree with the written totals.
- **Inputs:** Row counts of the data and episode tables.
- **Policy:** None.
- **Callback parameters:** `code` `shard.verify`; severity `error`; `rule_version` 1; phase / effect `shard_close` / `publication_blocked`. Location: Shard.
- **Example evidence:** The message states the observed condition.

#### shard.publish

- **Failure condition:** Publication by rename failed.
- **Inputs:** Filesystem.
- **Policy:** None.
- **Callback parameters:** `code` `shard.publish`; severity `error`; `rule_version` 1; phase / effect `shard_close` / `publication_blocked`. Location: Shard.
- **Example evidence:** The message states the observed condition.

#### shard.discard

- **Failure condition:** Deleting the staging directory failed.
- **Inputs:** Filesystem.
- **Policy:** None.
- **Callback parameters:** `code` `shard.discard`; severity `error`; `rule_version` 1; phase / effect `shard_close` / `publication_blocked`. Location: Shard; ``path`` the staging name.
- **Example evidence:** The message states the observed condition.

## Capture

Adds recording-health checks of tracking, video output, clocks and cadence, which warn about a take that was written correctly but captured poorly.

### Storage headroom and open-file progress

*Disk space and live video output.*

#### storage.free_space

- **Failure condition:** Free space on the filesystem holding the destination, read with ``shutil.disk_usage`` when the shard opens, is below ``min_free_gib``. Exactly the floor passes.
- **Why it matters:** A shard that fills the disk fails partway and loses the take in progress.
- **Inputs:** ``shutil.disk_usage`` of the destination parent.
- **Policy:** ``min_free_gib`` (default 10 GiB).
- **Callback parameters:** `code` `storage.free_space`; severity `error`; `rule_version` 1; phase / effect `declaration` / `input_rejected`. Location: Shard destination; episode and frame fields are None.
- **Example evidence:** observed 6; expected at least 10; unit GiB.

#### video.first_output_late

- **Failure condition:** More than ``first_output_deadline_s`` after a video file was reserved, it still holds no readable first sample. The monitor reads MP4 box headers and the first payload bytes: metadata alone, an incomplete movie fragment, or a payload that does not begin like a coded sample does not count.
- **Why it matters:** An encoder that never starts leaves a view with no usable video while rows keep arriving.
- **Inputs:** Reserved file size and MP4 box headers, polled from reservation on the monitor thread.
- **Policy:** ``first_output_deadline_s`` (default 3 s).
- **Callback parameters:** `code` `video.first_output_late`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode and ``video_id``.
- **Example evidence:** observed 3.2 s since reservation; expected output within 3 s.

#### video.output_stalled

- **Failure condition:** After its first readable sample, an open video file's size has not changed for more than ``stall_s`` and the video has not been submitted.
- **Why it matters:** A stalled encoder truncates the video while the rest of the take looks complete.
- **Inputs:** File size polled until submission.
- **Policy:** ``stall_s`` (default 3 s). Encoder buffering can delay growth, so the message names the file-size measurement.
- **Callback parameters:** `code` `video.output_stalled`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode, ``video_id`` and ``path``.
- **Example evidence:** observed 4 s since last byte growth; expected progress within 3 s.

### Pose and hand quality

*Frozen, stale or dead tracking.*

#### tracking.freeze

- **Failure condition:** The camera pose (position and rotation together) stays within ``freeze_tolerance`` of the first pose of the run, by largest absolute component difference, for longer than ``freeze_s`` of frame timestamps. Reported once per episode.
- **Why it matters:** A tracker that stops updating still produces well-formed rows, so a frozen pose looks like standing still.
- **Inputs:** Camera position and rotation of each stored frame.
- **Policy:** ``freeze_s`` (default 1 s); ``freeze_tolerance`` (default 1e-6, pose units).
- **Callback parameters:** `code` `tracking.freeze`; severity `warning`; `rule_version` 1; phase / effect `observation` / `continues`. Location: Episode, ending frame, writer-defined ``source_id`` (``camera``, ``left_hand``, ``right_hand``) and ``field``.
- **Example evidence:** observed 1.2 s; expected at most 1 s.

#### tracking.stale

- **Failure condition:** A ``Measured`` source sample is older than ``stale_age_s`` at its frame: the frame timestamp minus the measurement time. Reported once per source per episode.
- **Why it matters:** The row looks current but carries an old measurement.
- **Inputs:** ``Measured(at)`` of ``source_timing`` for each frame.
- **Policy:** ``stale_age_s`` (default 0.050 s). Needs ``source_timing``.
- **Callback parameters:** `code` `tracking.stale`; severity `warning`; `rule_version` 1; phase / effect `observation` / `continues`. Location: Episode, frame and the caller's ``source_id``.
- **Example evidence:** observed 0.09 s; expected at most 0.05 s.

#### tracking.interpolation_gap

- **Failure condition:** The time between the two real samples that bracket a frame (``after`` minus ``before`` of ``Interpolated``) exceeds ``interpolation_gap_s``. Reported once per source per episode.
- **Why it matters:** A complete-looking output row can conceal a gap in native tracking.
- **Inputs:** ``Interpolated(before, after)`` of ``source_timing`` for each frame.
- **Policy:** ``interpolation_gap_s`` (default 0.050 s). Needs ``source_timing``.
- **Callback parameters:** `code` `tracking.interpolation_gap`; severity `warning`; `rule_version` 1; phase / effect `observation` / `continues`. Location: Episode, frame and the caller's ``source_id``.
- **Example evidence:** observed 0.12 s; expected at most 0.05 s.

#### tracking.hand_liveness

- **Failure condition:** In a ``hand_liveness_s`` window of frame timestamps, a hand has no change between consecutive valid samples. A sample is valid when its confidence is above 0 and its ``source_timing`` entry is not ``None``; a change is a joint-position difference above ``hand_motion_tolerance``. The first valid sample is not a change. Windows run back to back from the first frame.
- **Why it matters:** A hand that is stuck or invalid for a whole window passes every shape check but carries no signal.
- **Inputs:** Hand confidence, joint positions and a ``None`` source timing entry for each frame.
- **Policy:** ``hand_liveness_s`` (default 2 s); ``hand_motion_tolerance`` (default 1e-6, position units).
- **Callback parameters:** `code` `tracking.hand_liveness`; severity `warning`; `rule_version` 1; phase / effect `observation` / `continues`. Location: Episode, ending frame, writer-defined ``source_id`` (``camera``, ``left_hand``, ``right_hand``) and ``field``.
- **Example evidence:** observed 0 varying valid samples; expected at least 1 in 2 s.

#### tracking.flat_pose

- **Failure condition:** A pose block (camera, or a hand with confidence above 0) stays within ``flat_tolerance`` of the first value of the run for longer than ``flat_s``. At episode close, a block constant over the whole take of at least ``flat_s`` is reported too.
- **Why it matters:** Constant values, including all zeros, usually mean a disconnected sensor rather than a still subject.
- **Inputs:** Camera and tracked-hand pose fields of each stored frame.
- **Policy:** ``flat_s`` (default 2 s); ``flat_tolerance`` (default 1e-3, field units). A zero-confidence hand is not evaluated.
- **Callback parameters:** `code` `tracking.flat_pose`; severity `warning`; `rule_version` 1; phase / effect `observation` / `continues`; `episode_close` / `continues`. Location: Episode, ending frame, writer-defined ``source_id`` (``camera``, ``left_hand``, ``right_hand``) and ``field``. Whole-take constancy is reported at ``episode_close``.
- **Example evidence:** observed 2.4 s; expected at most 2 s.

### Clock mapping and alignment

*Camera clocks against the episode clock.*

#### timing.mapping_age

- **Failure condition:** For a segment with ``synced_at``, the largest absolute difference between its mapped first or last image time and ``synced_at`` exceeds ``mapping_age_s``.
- **Why it matters:** Clock offsets drift, so a mapping applied long after it was measured can misplace images.
- **Inputs:** ``ClockSegment.synced_at`` and the mapped image times.
- **Policy:** ``mapping_age_s`` (default 5 s). Unknown without ``synced_at``, which gives no finding.
- **Callback parameters:** `code` `timing.mapping_age`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode, ``video_id`` and first affected image index (``frame_index``).
- **Example evidence:** observed 9 s; expected at most 5 s.

#### timing.mapping_uncertainty

- **Failure condition:** A segment's stated ``uncertainty`` exceeds ``mapping_uncertainty_s``.
- **Why it matters:** Alignment between cameras and tracking cannot be better than the mapping it rests on.
- **Inputs:** ``ClockSegment.uncertainty``.
- **Policy:** ``mapping_uncertainty_s`` (default 0.005 s). Unknown without an estimate, which gives no finding.
- **Callback parameters:** `code` `timing.mapping_uncertainty`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode, ``video_id`` and first affected image index (``frame_index``).
- **Example evidence:** observed 0.02 s; expected at most 0.005 s.

#### timing.segment_boundary

- **Failure condition:** Segments, ordered by start index, do not abut (one ends where the next does not start), or the mapped capture time does not increase across a boundary (the next first image is not later than the previous last).
- **Why it matters:** A gap, overlap or reversal leaves some images with no time or two.
- **Inputs:** ``ClockSegment`` indices and the mapped image times.
- **Policy:** Segments cover the presented images in order, with mapped times strictly increasing.
- **Callback parameters:** `code` `timing.segment_boundary`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode, ``video_id`` and first affected image index (``frame_index``).
- **Example evidence:** segments end at 120 and start at 121: observed 121; expected 120. For a reversal, the mapped times on both sides are reported.

#### timing.alignment

- **Failure condition:** Between fully mapped videos, the largest per-image difference of mapped capture time from the first view exceeds ``alignment_tolerance_s`` plus both mappings' stated uncertainties. For tracking, the distance from the first view's image time to the sample, or to its interpolation bracket (zero inside it), exceeds ``tracking_alignment_tolerance_s`` plus that view's stated uncertainty. Unknown uncertainty gives no finding.
- **Why it matters:** Misaligned streams make training pairs whose image and pose describe different moments.
- **Inputs:** Mapped image times and ``source_timing`` brackets.
- **Policy:** ``alignment_tolerance_s`` (default 0.010 s); ``tracking_alignment_tolerance_s`` (default 0.050 s); both plus the stated mapping uncertainty.
- **Callback parameters:** `code` `timing.alignment`; severity `warning`; `rule_version` 1; phase / effect `episode_close` / `continues`. Location: Episode, worst frame, affected ``video_id``; ``source_id`` is the comparison view or tracking source.
- **Example evidence:** inter-camera skew observed 0.018 s; permitted 0.010 s.

### Capture cadence, coverage and take duration

*Frame rate, drops and take length.*

#### video.rate_span

- **Failure condition:** A video's capture-basis span (last minus first presentation time) is shorter than ``rate_span_s``, so the rate rules did not run for it.
- **Why it matters:** The finding says the rate was not judged, so a short clip is not mistaken for a healthy one.
- **Inputs:** Capture-basis presentation times.
- **Policy:** ``rate_span_s`` (default 1 s).
- **Callback parameters:** `code` `video.rate_span`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode and ``video_id``.
- **Example evidence:** observed 0.4 s; expected at least 1 s.

#### video.capture_rate

- **Failure condition:** The measured rate, images minus one over the capture span, is below ``rate_ratio`` times the nominal fps.
- **Why it matters:** A camera well under its nominal rate repeats or skips images behind rows that look regular.
- **Inputs:** Capture-basis presentation times.
- **Policy:** ``rate_ratio`` (default 0.86) of the nominal rate: 25.8 fps at 30.
- **Callback parameters:** `code` `video.capture_rate`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode and ``video_id``.
- **Example evidence:** observed 20 fps; expected at least 25.8 fps.

#### video.capture_coverage

- **Failure condition:** Decoded images delivered number fewer than ``coverage_ratio`` times the longest evidenced source span times fps, less three frames. Spans come from capture videos and stored timestamps.
- **Why it matters:** Rows can exist for moments the camera never captured.
- **Inputs:** Decoded image count, capture-video spans and stored timestamps.
- **Policy:** Three frame intervals of allowance, then ``coverage_ratio`` (default 0.86).
- **Callback parameters:** `code` `video.capture_coverage`; severity `warning`; `rule_version` 1; phase / effect `episode_close` / `continues`. Location: Episode and ``video_id``.
- **Example evidence:** observed 240 images; expected at least 258.

#### video.capture_gap

- **Failure condition:** More than ``gap_drops`` estimated dropped images fall within one ``gap_window_s`` rolling window. Each interval between images counts as the frames it spans at nominal fps, less one.
- **Why it matters:** A burst of drops marks a stalled camera even when the average rate looks fine.
- **Inputs:** Capture-basis presentation-time intervals.
- **Policy:** ``gap_drops`` (default 6 estimated drops); ``gap_window_s`` (default 2 s).
- **Callback parameters:** `code` `video.capture_gap`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode and ``video_id``. ``frame_index`` starts the worst window.
- **Example evidence:** observed 9 estimated drops; expected at most 6.

#### video.rate_deviation

- **Failure condition:** The measured average capture rate differs from the nominal fps by more than ``rate_deviation`` of it, in either direction.
- **Why it matters:** Frame spacing in the dataset assumes the nominal rate, so time-based use drifts when it is wrong.
- **Inputs:** Capture-basis presentation times.
- **Policy:** ``rate_deviation`` (default 10 %).
- **Callback parameters:** `code` `video.rate_deviation`; severity `warning`; `rule_version` 1; phase / effect `video` / `continues`. Location: Episode and ``video_id``.
- **Example evidence:** observed 26 fps; expected 30 fps (13 % below).

#### episode.duration

- **Failure condition:** Last minus first stored timestamp is outside ``min_duration_s`` to ``max_duration_s``, inclusive.
- **Why it matters:** Very short or very long takes usually come from a start or stop error.
- **Inputs:** First and last stored timestamp.
- **Policy:** ``min_duration_s`` (default 1 s); ``max_duration_s`` (default 600 s).
- **Callback parameters:** `code` `episode.duration`; severity `warning`; `rule_version` 1; phase / effect `episode_close` / `continues`. Location: Episode.
- **Example evidence:** observed 0.7 s; expected 1-600 s.

## Audit

Adds a readback of the written files to confirm the delivered shard holds what the writer accepted.

### Reopened tables and stored numeric integrity

*Files read back after writing.*

#### shard.schema

- **Failure condition:** A field of the reopened data or episode table is absent, or its Arrow type differs from the declared schema.
- **Why it matters:** A consumer opens the files, so they must say what the shard declared.
- **Inputs:** Data and episode table schemas read back from staging.
- **Policy:** Declared field names and Arrow types.
- **Callback parameters:** `code` `shard.schema`; severity `error`; `rule_version` 1; phase / effect `shard_close` / `publication_blocked`. Location: Shard-relative Parquet ``path`` and ``field``.
- **Example evidence:** observed string; expected float64.

#### episode.persisted_count

- **Failure condition:** Rows persisted for an episode differ from rows accepted: checked in the staged rows file at episode close and in the data file at shard close.
- **Why it matters:** A mismatch is silent row loss that the writer's own counters cannot see.
- **Inputs:** Accepted frame count; Parquet row counts read back.
- **Policy:** Equal; unit rows.
- **Callback parameters:** `code` `episode.persisted_count`; severity `error`; `rule_version` 1; phase / effect `episode_close` / `publication_blocked`; `shard_close` / `publication_blocked`. Location: Episode and data ``path``.
- **Example evidence:** observed 298 persisted rows; expected 300 accepted rows.

#### episode.numeric_integrity

- **Failure condition:** A stored float field holds a nonfinite value, or a hand with confidence 0 holds anything but its zero sentinel. Read in bounded Parquet batches from the staged rows at episode close, then from the delivered data file at shard close. The first problem per episode and field is reported.
- **Why it matters:** Storage faults can corrupt values after every input check passed, and one NaN spoils downstream statistics.
- **Inputs:** Staged rows and the delivered data file, read back.
- **Policy:** Finite; a zero-confidence hand is all zeros. Missing intrinsics are NaN by convention and are not read here.
- **Callback parameters:** `code` `episode.numeric_integrity`; severity `error`; `rule_version` 1; phase / effect `episode_close` / `publication_blocked`; `shard_close` / `publication_blocked`. Location: Episode, frame, ``field`` and ``path``.
- **Example evidence:** observed nonfinite; expected finite.

#### audit.read_failed

- **Failure condition:** A file needed for the readback cannot be opened or decoded as Parquet.
- **Why it matters:** Unreadable output cannot be verified, so the shard is not published as verified.
- **Inputs:** The staged rows file, or the data and episode tables at shard close.
- **Policy:** Readable Parquet.
- **Callback parameters:** `code` `audit.read_failed`; severity `error`; `rule_version` 1; phase / effect `episode_close` / `publication_blocked`; `shard_close` / `publication_blocked`. Location: Shard-relative ``path``; the episode when the file belongs to one. The message names the error type.
- **Example evidence:** observed OSError; expected readable Parquet.

## Capture policy thresholds

`ShardConfig.capture_policy` overrides any threshold below for one shard. It affects only the `capture`
rules: an unknown name, a non-numeric, non-finite or non-positive value is refused at `begin_shard` as
`config.capture_policy`. Unnamed thresholds keep their default.

| Name | Default | Unit |
|---|---|---|
| `min_free_gib` | 10 | GiB |
| `first_output_deadline_s` | 3 | seconds |
| `stall_s` | 3 | seconds |
| `monitor_interval_s` | 0.25 | seconds |
| `freeze_s` | 1 | seconds |
| `freeze_tolerance` | 1e-06 | value of the checked field (pose units) |
| `stale_age_s` | 0.05 | seconds |
| `interpolation_gap_s` | 0.05 | seconds |
| `hand_liveness_s` | 2 | seconds |
| `hand_motion_tolerance` | 1e-06 | value of the checked field (pose units) |
| `flat_s` | 2 | seconds |
| `flat_tolerance` | 0.001 | value of the checked field (pose units) |
| `mapping_age_s` | 5 | seconds |
| `mapping_uncertainty_s` | 0.005 | seconds |
| `alignment_tolerance_s` | 0.01 | seconds |
| `tracking_alignment_tolerance_s` | 0.05 | seconds |
| `rate_span_s` | 1 | seconds |
| `rate_ratio` | 0.86 | fraction |
| `coverage_ratio` | 0.86 | fraction |
| `gap_window_s` | 2 | seconds |
| `gap_drops` | 6 | estimated dropped images |
| `rate_deviation` | 0.1 | fraction |
| `min_duration_s` | 1 | seconds |
| `max_duration_s` | 600 | seconds |
