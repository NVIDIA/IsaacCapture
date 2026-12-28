<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="human-1m-shard-writer"></a>

# Human-1M shard writer

`data_quality_toolkit.human1m` writes Human-1M v1.7.1 shards on LeRobot v3.0. The application encodes each
camera’s MP4 at a path the writer reserves and submits observations frame by frame. The writer builds the
Parquet tables, verifies the closed videos against the observations and publishes the shard with an atomic
rename. Install the optional dependencies with `uv sync --extra human1m` in `data_quality_toolkit`.

<a id="call-sequence"></a>

## Call sequence

1. [`begin_shard()`](#data_quality_toolkit.human1m.writer.begin_shard) reserves the destination.
2. [`begin_episode()`](#data_quality_toolkit.human1m.writer.ShardWriter.begin_episode) opens one take.
3. For each camera, [`reserve_video_path()`](#data_quality_toolkit.human1m.writer.EpisodeWriter.reserve_video_path),
   encode and close the MP4 at the returned path, then
   [`submit_video_file()`](#data_quality_toolkit.human1m.writer.EpisodeWriter.submit_video_file).
4. For each observation, [`begin_frame()`](#data_quality_toolkit.human1m.writer.EpisodeWriter.begin_frame),
   [`write()`](#data_quality_toolkit.human1m.writer.FrameWriter.write) for every field, then
   [`end()`](#data_quality_toolkit.human1m.writer.FrameWriter.end).
5. [`end_episode()`](#data_quality_toolkit.human1m.writer.EpisodeWriter.end_episode), then
   [`end_shard()`](#data_quality_toolkit.human1m.writer.ShardWriter.end_shard). Use
   [`discard()`](#data_quality_toolkit.human1m.writer.ShardWriter.discard) to abandon an unpublished shard.

Every call returns immediately, except that `discard` waits and `end_shard` waits unless `on_complete` is
given. [`end()`](#data_quality_toolkit.human1m.writer.FrameWriter.end), `end_episode` and `end_shard` accept
`wait_for_validation=True` to wait until their checks have run and every finding raised so far was
delivered. `end_shard(on_complete=callback)` does not wait: it closes admission, returns at
once and calls `callback` once on a background thread after the shard is published or failed and every
finding has been delivered. Validation callbacks run on a writer-owned thread, never on the capture thread. A full observation buffer raises `BlockingIOError` from
`begin_frame` and consumes nothing.

Invalid API configuration, arguments or call order raise
[`UsageError`](#data_quality_toolkit.human1m.writer.UsageError); recording-data and health validation reports
[`ValidationFinding`](#data_quality_toolkit.human1m.types.ValidationFinding) values to the callback, and the return value of
each call reports the immediate checks. A call that refuses its data consumes nothing and returns `False`
(`None` where it returns a handle), `publication_blocked` findings stop the shard from being published, and
`continues` findings are advisories. See [Human-1M writer validation](human1m_validation.md) for which cases raise and which report.

<a id="reference"></a>

## Reference

<a id="data_quality_toolkit.human1m.writer.begin_shard"></a>

### data_quality_toolkit.human1m.writer.begin_shard(destination: str | Path, config: [ShardConfig](#data_quality_toolkit.human1m.types.ShardConfig) | Mapping[str, Any], \*, validation_level: str = 'integrity', validation_policy: str = 'strict', on_validation: Callable[[[ValidationFinding](#data_quality_toolkit.human1m.types.ValidationFinding)], None] | None = None) → [ShardWriter](#data_quality_toolkit.human1m.writer.ShardWriter) | None

Reserve a new shard at `destination` and return its handle, or `None` if it was refused.

* **Parameters:**
  * **destination** (*str* *or* *path*) – Final shard directory. It must not exist and its parent must be a writable directory. Staging lives in
    `<destination>.partial` until the shard is published by an atomic rename.
  * **config** ([*ShardConfig*](#data_quality_toolkit.human1m.types.ShardConfig) *or* *mapping*) – Layout (`collection` or `packaging`), nominal `fps`, the delivered `views` (camera names; each
    camera’s size and codec come from its first usable file) and optional `vendor_id`,
    `subtask_columns` and `calibration_features`. A mapping uses the same keys.
  * **validation_level** ( *{"integrity"* *,*  *"capture"* *,*  *"audit"}* *,* *optional*) – Fixed for the shard’s life and cumulative. `integrity` (default) keeps the input, media and
    publication checks; `capture` adds recording-health rules; `audit` adds readback of the stored
    tables. See `validator/README.md`.
  * **validation_policy** ( *{"strict"* *,*  *"warn"}* *,* *optional*) – `strict` (default) refuses or blocks on every error finding. `warn` runs the same checks but reports
    each failed one as a warning and keeps the value, so the shard still publishes. A value that cannot be
    stored (unknown field, wrong type or shape), misuse, and failures to encode, store, read back or publish
    stay errors.
  * **on_validation** (*callable* *,* *optional*) – Called with one immutable [`ValidationFinding`](#data_quality_toolkit.human1m.types.ValidationFinding) per finding,
    on a delivery thread of the writer, in raise order, until [`ShardWriter.end_shard()`](#data_quality_toolkit.human1m.writer.ShardWriter.end_shard) or
    [`ShardWriter.discard()`](#data_quality_toolkit.human1m.writer.ShardWriter.discard) returns. Keep it brief; do not call `end_shard` or `discard` from it.
    An exception it raises is logged and otherwise ignored.
* **Returns:**
  `None` when the destination’s free space is below the `capture` floor: the `storage.free_space`
  finding is delivered to `on_validation` and nothing was created.
* **Return type:**
  [ShardWriter](#data_quality_toolkit.human1m.writer.ShardWriter) or None
* **Raises:**
  * [**UsageError**](#data_quality_toolkit.human1m.writer.UsageError) – The configuration, `validation_level`, `validation_policy` or `on_validation` is invalid, or the
        destination or its `.partial` staging directory already exists, or the parent is not a directory; nothing
        was created.
  * **OSError** – The staging directory could not be created.

<a id="data_quality_toolkit.human1m.writer.ShardWriter"></a>

### *class* data_quality_toolkit.human1m.writer.ShardWriter(destination: Path, config: [ShardConfig](#data_quality_toolkit.human1m.types.ShardConfig) | Mapping[str, Any], on_validation: Callable[[[ValidationFinding](#data_quality_toolkit.human1m.types.ValidationFinding)], None] | None, validation_level: str = 'integrity', validation_policy: str = 'strict')

Owns episode ordering, the shared tables and publication of one shard directory.

`published` is `True` once the shard directory was published as verified, so a completion callback can
read the outcome from it.

<a id="data_quality_toolkit.human1m.writer.ShardWriter.begin_episode"></a>

#### begin_episode(metadata: Mapping[str, Any], calibration: Mapping[str, Any], \*, unavailable_fields: Iterable[str] = ()) → [EpisodeWriter](#data_quality_toolkit.human1m.writer.EpisodeWriter) | None

Open the next episode and return its handle, or `None` if the values were refused.

* **Parameters:**
  * **metadata** (*mapping*) – `episode_id`, `rig_id`, `collector_id`, `scene_id`, `task`, `scene`, `environment`
    (`"<description> - <category>"`), `country` (uppercase ISO 3166-1 alpha-2), `capture_privacy`
    (`public` or `private`) and, for the collection layout, `task_diversity_id`. Pass an explicit
    `None`
    for a value that is unavailable: it is stored as null and reported as a `backfill.<field>`
    warning.
  * **calibration** (*mapping*) – `views`: for each declared view `{"model", "parameter_names", "intrinsics"}` (or `None`), and
    `extrinsics`: `{"T_<i>_<j>": 4x4 rigid row-major matrix or None}`.
  * **unavailable_fields** (*iterable* *of* *str* *,* *keyword-only*) – Fields this episode has no source for, from `left_hand_mask`, `right_hand_mask`,
    `left_hand_confidence` and `right_hand_confidence`. They are omitted from every frame and
    stored as nulls, and the episode’s availability is persisted. Declaring is the only way to omit
    a field: an undeclared omission is refused and a declared field cannot be written. Empty by default.
* **Returns:**
  `None` when the values were refused (finding `episode.metadata`,
  `episode.duplicate` or `calibration.inconsistent`);
  nothing was opened.
* **Return type:**
  [EpisodeWriter](#data_quality_toolkit.human1m.writer.EpisodeWriter) or None
* **Raises:**
  [**UsageError**](#data_quality_toolkit.human1m.writer.UsageError) – The shard is closed or discarded, another episode is still open, or `unavailable_fields` names a
      field that is unknown or cannot be omitted.

<a id="data_quality_toolkit.human1m.writer.ShardWriter.end_shard"></a>

#### end_shard(on_complete: Callable[[], None] | None = None, \*, wait_for_validation: bool | None = None, data_sources: Mapping[str, Any] | None = None) → bool

Verify and publish the shard.

All episodes must be ended first. The outcome is carried by findings (`effect` is
`publication_blocked` when the shard could not be published) and by the destination, which exists
only when the shard was published. A blocked shard leaves `<destination>.partial` for
[`discard()`](#data_quality_toolkit.human1m.writer.ShardWriter.discard).

`wait_for_validation` chooses whether the call waits until the shard is published or failed, every
rule has run and every finding has been delivered. Left at `None` it waits unless `on_complete` is
given; `False` only closes admission and returns at once. `on_complete()` is called exactly once on
a background thread after every accepted write, rule, finding handler and the publication or failure
handling has finished; every finding, including a failure, is delivered before it, and none follows.
Completion reports a terminal outcome, including failure; an exception from the callback is logged.
Do not call `end_shard` or `discard` from a handler or `on_complete`.

`data_sources` (`{"hands": {...}, "cameras": {view_id: {...}}}`, see `human1m.data_sources`) declares
how the stored hand poses and videos of every episode in the shard were produced. It is validated
and copied before anything closes and stored in `meta/info.json`; an invalid value raises `UsageError`.

Returns `False` only when it waited and the shard was not published as verified (a finding with
effect `publication_blocked`); otherwise `True`. Without waiting, `True` does not mean publication
succeeded. Raises
`UsageError` if the shard is already closing or discarded, or an episode is still open; nothing was
closed in the second case, so end the episode and call again.

<a id="data_quality_toolkit.human1m.writer.ShardWriter.discard"></a>

#### discard() → bool

Abandon this open, unpublished shard and delete its staging directory.

Stop producers and close encoders first. Admission closes, queued work is cancelled without being
written, running callbacks finish, and only this handle’s `<destination>.partial` is removed, so the
destination can be reopened immediately. Repeating a successful discard does nothing; discarding a
published shard raises `UsageError` and never touches it. A cleanup failure is delivered as a
`shard.discard` finding and returns `False`; otherwise returns `True`. Not callable from an
`on_complete` callback.

<a id="data_quality_toolkit.human1m.writer.EpisodeWriter"></a>

### *class* data_quality_toolkit.human1m.writer.EpisodeWriter(shard: [ShardWriter](#data_quality_toolkit.human1m.writer.ShardWriter), index: int, metadata: dict[str, Any], calibration: Mapping[str, Any], unavailable: frozenset[str] = frozenset({}))

One take: its observation rows, camera MP4 reservations and subtask annotations.

<a id="data_quality_toolkit.human1m.writer.EpisodeWriter.reserve_video_path"></a>

#### reserve_video_path(video_id: str) → Path

Return the absolute path where the caller must write this episode’s MP4 for `video_id`.

Open the encoder there once, feed it the camera images, flush and close it, then call
[`submit_video_file()`](#data_quality_toolkit.human1m.writer.EpisodeWriter.submit_video_file). `video_id` must be a declared view. Encode H.264 or H.265 at any size: the
first usable file of a camera sets its size and codec for the shard, and later files must match. An
undeclared `video_id` or reserving one twice raises `UsageError`; the file itself is checked when
the episode closes. Filesystem failures raise `OSError`.

<a id="data_quality_toolkit.human1m.writer.EpisodeWriter.submit_video_file"></a>

#### submit_video_file(video_id: str, frame_count: int | None = None, \*, failure_reason: str | None = None, timing: [VideoTiming](#data_quality_toolkit.human1m.types.VideoTiming) | None = None) → bool

Report a closed MP4, or report that recording this view failed.

Supply exactly one of `frame_count` (images written to the closed file; verified against the decoded
count when the episode closes) or a nonblank `failure_reason`. A failure releases the reservation,
delivers `video.capture_failed` with the reason as its message, and blocks publication. Returns
`False` when the file is missing (`video.missing`) or `timing` is malformed (`timing.invalid`);
otherwise `True`. A `video_id` with no reserved path or one already submitted, neither or both of
`frame_count` and `failure_reason`, a blank reason, an invalid count, or `timing` on a failure,
raises `UsageError`. `timing` (a
[`VideoTiming`](#data_quality_toolkit.human1m.types.VideoTiming)) says what the MP4’s presentation times mean;
it is validated at every level and evaluated at `capture` and above, and omitting it leaves
capture-timing assessments unknown.

<a id="data_quality_toolkit.human1m.writer.EpisodeWriter.write_subtask"></a>

#### write_subtask(label: str, \*, start: float, end: float, source_id: str, attributes: Mapping[str, Any] | None = None) → bool

Record one completed annotation occurrence on the episode clock.

`start` and `end` are finite seconds with `0 <= start < end`; the interval includes `start` and
excludes `end`. `attributes` may only name columns declared in `config.subtask_columns`; a wrong
argument type or an undeclared column raises `UsageError`. With no
subtasks the episode is tier `T1`; with any it is `T1_T2` and the occurrences must cover every
observation without gaps or overlaps, which is checked when the episode closes. Returns `False` when the
values were refused (finding `subtask.invalid`), otherwise `True`.

<a id="data_quality_toolkit.human1m.writer.EpisodeWriter.begin_frame"></a>

#### begin_frame(frame_index: int, timestamp: float, \*, source_timing: Mapping[str, Any] | None = None) → [FrameWriter](#data_quality_toolkit.human1m.writer.FrameWriter) | None

Reserve the next observation row and return its handle, or `None` if the call was refused.

`frame_index` must be the next consecutive integer (starting at 0), or `UsageError` is raised: it
numbers the writer’s output rows, it is not a device sequence. `timestamp` must be a finite,
nonnegative, strictly increasing number of seconds on the episode’s data clock, or the call is refused
(finding `frame.timestamp`) and returns `None`; a refusal consumes nothing. Raises
`BlockingIOError` when the bounded buffer is full; nothing is consumed, so retry the same call. Only
one frame is open at a time: beginning another raises `UsageError`. `source_timing` maps each
independently timed source to `Measured(at)`, `Interpolated(before, after)` or `None` (observed
unavailable); an omitted source is unknown. It is validated at every level and evaluated at `capture`
and above.

<a id="data_quality_toolkit.human1m.writer.EpisodeWriter.end_episode"></a>

#### end_episode(\*, wait_for_validation: bool = False) → bool

Close episode input and queue its verification; returns immediately unless `wait_for_validation`.

An open frame is discarded and reported as `frame.abandoned`, which blocks publication. With
`wait_for_validation=True` the call also waits until every row is stored, the video and stored-data
checks of this episode have run and every finding raised so far has been delivered; otherwise episode
findings may arrive after this returns. Do not wait from a handler or `on_complete`.

Returns `False` when the immediate check failed (an open frame was abandoned) or, if it waited, a
check of this episode blocked publication or the shard was discarded; otherwise `True`. Without
waiting, `True` does not mean the later checks passed.

<a id="data_quality_toolkit.human1m.writer.FrameWriter"></a>

### *class* data_quality_toolkit.human1m.writer.FrameWriter(episode: [EpisodeWriter](#data_quality_toolkit.human1m.writer.EpisodeWriter), frame_index: int, timestamp: float, source_timing: dict | None = None)

One observation row under construction: write every field, then `end`.

<a id="data_quality_toolkit.human1m.writer.FrameWriter.write"></a>

#### write(field: str, value: Any) → bool

Copy one numeric field into the open row.

`field` is one of the ten schema names (camera position and rotation; per hand: joint positions,
joint rotations, visibility mask, confidence) or a declared per-frame `camera_extrinsics/T_<i>_<j>`
feature. The value is copied, so the caller may reuse its buffer at once. Returns `False` for a
refused value, which is not admitted, so the caller can write a corrected one; otherwise `True`.
An unknown field name or writing a field twice raises `UsageError`.

<a id="data_quality_toolkit.human1m.writer.FrameWriter.end"></a>

#### end(on_complete: Callable[[], None] | None = None, \*, wait_for_validation: bool = False) → bool

Check the row is complete and enqueue it; returns immediately unless `wait_for_validation`.

With `wait_for_validation=True` the call also waits until this row is stored, every rule that reads
it has run and every finding raised so far has been delivered to the handler. Do not wait from a
handler or `on_complete`. A refused row returns `False` before any wait and the frame stays open for
correction. An accepted end closes the frame; it returns `False` only if it waited and a check of this
row blocked publication (such as a failed write) or the shard was discarded, otherwise `True`.
Without waiting, `True` does not mean the row was stored or passed the later rules. In a `with`
block a refused end discards the frame on exit.

`on_complete()` runs once on the writer thread after the row group holding this frame is flushed to
the episode’s staging file (handed to the operating system, not synced). It is not called when the
write fails; that is reported as a finding. A missing or inconsistent field is refused and leaves the
frame open.

<a id="data_quality_toolkit.human1m.writer.FrameWriter.discard"></a>

#### discard() → None

Abandon the frame and release its slot, so the same `frame_index` can begin again.

<a id="data_quality_toolkit.human1m.types.ShardConfig"></a>

### *class* data_quality_toolkit.human1m.types.ShardConfig(layout: str, fps: int, views: ~collections.abc.Sequence[str], vendor_id: str | None = None, subtask_columns: ~collections.abc.Mapping[str, ~collections.abc.Mapping[str, ~typing.Any]] = <factory>, calibration_features: ~collections.abc.Mapping[str, ~collections.abc.Mapping[str, ~typing.Any]] = <factory>, capture_policy: ~collections.abc.Mapping[str, float] | None = None, recorded_with_mock_data: bool = False)

Shard-level declarations.

`layout` is `collection` or `packaging` (the latter needs `vendor_id`). `fps` is the nominal
frame rate of every delivered video. `views` lists the full video IDs of the shard’s cameras
(`observation.images.<name>`, letters, digits and underscores, each once); every camera’s size and codec
come from its first usable video file. `subtask_columns` maps extra subtask
column names to `{"type": ..., "description": ...}`. `calibration_features` declares
`camera_intrinsics/<cam>` and per-frame `camera_extrinsics/T_<i>_<j>` observation columns.
`capture_policy` overrides recording-health thresholds (a mapping of
`CapturePolicy` field names); it only matters at
validation level `capture` and above. `recorded_with_mock_data` says some of the shard’s data came from a
mock (synthetic) device; it is stored once in `meta/info.json` and a benchmark can reject such a shard.

<a id="data_quality_toolkit.human1m.types.Measured"></a>

### *class* data_quality_toolkit.human1m.types.Measured(at: float)

A source value that one real measurement supplied, taken at `at` seconds on the episode clock.

<a id="data_quality_toolkit.human1m.types.Interpolated"></a>

### *class* data_quality_toolkit.human1m.types.Interpolated(before: float, after: float)

A source value interpolated between real samples taken at `before` and `after` (episode seconds).

<a id="data_quality_toolkit.human1m.types.ClockSegment"></a>

### *class* data_quality_toolkit.human1m.types.ClockSegment(start_index: int, end_index: int, pts_anchor: float, episode_anchor: float, rate: float = 1.0, synced_at: float | None = None, uncertainty: float | None = None)

Maps presented images `start_index <= i < end_index` of a video to the episode clock.

The mapped time of an image with presentation time `pts` seconds is
`episode_anchor + (pts - pts_anchor) * rate`. `synced_at` is when the clock offset was measured, and
`uncertainty` its bound, both in episode seconds; None leaves the assessment unknown.

<a id="data_quality_toolkit.human1m.types.VideoTiming"></a>

### *class* data_quality_toolkit.human1m.types.VideoTiming(basis: str, segments: Sequence[[ClockSegment](#data_quality_toolkit.human1m.types.ClockSegment)] = (), omitted_frames: int = 0)

What the submitted MP4’s presentation times mean.

`basis` is `"capture"` when they preserve measured capture spacing, including gaps, and
`"playback"` for a generated timeline. `segments` map image indices to the episode clock.
`omitted_frames` is the count of internal exposures removed before submission, whose gaps the presentation
times keep; it lets the `video.fps` rule restore those intervals and is checked against the row timestamps.

### *class* data_quality_toolkit.human1m.writer.validator.CapturePolicy(min_free_gib: float = 10.0, first_output_deadline_s: float = 3.0, stall_s: float = 3.0, monitor_interval_s: float = 0.25, freeze_s: float = 1.0, freeze_tolerance: float = 1e-06, stale_age_s: float = 0.05, interpolation_gap_s: float = 0.05, hand_liveness_s: float = 2.0, hand_motion_tolerance: float = 1e-06, flat_s: float = 2.0, flat_tolerance: float = 0.001, mapping_age_s: float = 5.0, mapping_uncertainty_s: float = 0.005, alignment_tolerance_s: float = 0.01, tracking_alignment_tolerance_s: float = 0.05, rate_span_s: float = 1.0, rate_ratio: float = 0.86, coverage_ratio: float = 0.86, gap_window_s: float = 2.0, gap_drops: float = 6.0, rate_deviation: float = 0.1, min_duration_s: float = 1.0, max_duration_s: float = 600.0, freeze_angle_rad: float = 1e-06, freeze_version: float = 2.0, reference_offset_s: float = 0.1, reference_offset_fraction: float = 0.1, observation_gap_s: float = 0.25)

Every threshold the `capture` level uses; units are in each name. Override through
`ShardConfig.capture_policy`.

<a id="data_quality_toolkit.human1m.types.ValidationFinding"></a>

### *class* data_quality_toolkit.human1m.types.ValidationFinding(destination: Path, code: str, severity: Literal['info', 'warning', 'error'], message: str, effect: Literal['continues', 'input_rejected', 'publication_blocked'], phase: Literal['declaration', 'observation', 'video', 'episode_close', 'shard_close'], rule_version: int = 1, episode_index: int | None = None, frame_index: int | None = None, episode_id: str | None = None, field: str | None = None, video_id: str | None = None, source_id: str | None = None, path: str | None = None, observed: Any = None, expected: Any = None, unit: str | None = None)

One immutable validation result delivered to `on_validation`.

`episode_index` and `frame_index` are zero-based and None when the issue is wider than that level.
`effect` says whether the writer carried on, refused the attempted operation, or can no longer publish
the shard as verified.

<a id="data_quality_toolkit.human1m.writer.WriterError"></a>

### *exception* data_quality_toolkit.human1m.writer.WriterError

Base of the errors the writer raises. Validation outcomes are never raised: they are findings.

<a id="data_quality_toolkit.human1m.writer.UsageError"></a>

### *exception* data_quality_toolkit.human1m.writer.UsageError

A call on a handle that is closed or finished, or from a thread that may not make it.
