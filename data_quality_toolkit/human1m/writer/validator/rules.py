# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The registry of every finding code: its minimum level, severity, outcomes and documentation.

``checks.md`` is generated from this table (``python -m data_quality_toolkit.human1m.writer.validator.rules``)
and a test keeps the two equal, so the rule reference cannot drift from the code.
"""

from __future__ import annotations

from dataclasses import dataclass

LEVELS = ("integrity", "capture", "audit")
DEFAULT_LEVEL = "integrity"

_PHASES = {
    "decl": "declaration",
    "obs": "observation",
    "vid": "video",
    "ep": "episode_close",
    "shard": "shard_close",
}
_EFFECTS = {"warn": "continues", "rej": "input_rejected", "blk": "publication_blocked"}


@dataclass(frozen=True)
class Rule:
    """One finding code. ``outcomes`` lists every ``(phase, effect)`` pair the code is emitted with."""

    code: str
    level: str
    severity: str
    outcomes: tuple[tuple[str, str], ...]
    family: str
    trigger: str
    inputs: str
    threshold: str
    location: str
    example: str
    why: str = ""
    version: int = 1
    gloss: str = ""

    @property
    def rank(self) -> int:
        return LEVELS.index(self.level)


def level_rank(level: str) -> int:
    """The position of ``level`` in the cumulative order; ``ValueError`` for anything unsupported."""
    if not isinstance(level, str) or level not in LEVELS:
        raise ValueError(f"validation_level must be one of {LEVELS}, got {level!r}")
    return LEVELS.index(level)


#: One sentence per level for the generated reference.
LEVEL_INTRO = {
    "integrity": "The default level checks every input and stored result the writer needs to produce a "
    "consistent shard, and refuses or blocks what would corrupt it.",
    "capture": "Adds recording-health checks of tracking, video output, clocks and cadence, which warn about a "
    "take that was written correctly but captured poorly.",
    "audit": "Adds a readback of the written files to confirm the delivered shard holds what the writer accepted.",
}

RULES: dict[str, Rule] = {}
_family = ""
_gloss = ""
#: Family name to its short plain-language gloss.
GLOSSARY: dict[str, str] = {}


def _fam(name: str, gloss: str = "") -> None:
    global _family, _gloss
    _family, _gloss = name, gloss
    GLOSSARY[name] = gloss


def _r(
    code, level, severity, outcomes, trigger, inputs="", threshold="", location="", example="", version=1, why=""
):
    pairs = tuple((_PHASES[p], _EFFECTS[e]) for p, e in (o.split(":") for o in outcomes.split()))
    RULES[code] = Rule(
        code, level, severity, pairs, _family, trigger, inputs, threshold, location, example, why, version, _gloss
    )


_E, _W = "error", "warning"
_SHARD = "Shard destination; episode and frame fields are None."
_VID = "Episode and ``video_id``."

_fam("Destination, configuration and calibration", "Setup arguments and calibration accepted")
_r(
    "shard.destination",
    "integrity",
    _E,
    "decl:rej",
    "The destination exists, or its parent is not a directory.",
    "Filesystem state at open.",
    "",
    _SHARD,
    "observed an existing destination; expected a new path.",
)
_r(
    "shard.staging",
    "integrity",
    _E,
    "decl:rej",
    "The ``<destination>.partial`` staging directory exists or cannot be created.",
    "Filesystem state at open.",
    "",
    _SHARD + " The message names the ``.partial`` path so the workflow can check ownership.",
    "``/data/shard-001.partial already exists``.",
)
_r(
    "config.invalid",
    "integrity",
    _E,
    "decl:rej",
    "The configuration is not a mapping or ``ShardConfig``, or cannot be copied.",
    "The ``config`` argument.",
    "",
    _SHARD,
    "``config.views must be a mapping``.",
)
_r(
    "config.layout",
    "integrity",
    _E,
    "decl:rej",
    "``layout`` is not ``collection`` or ``packaging``.",
    "``config.layout``.",
    "",
    _SHARD,
    "",
)
_r(
    "config.fps",
    "integrity",
    _E,
    "decl:rej",
    "The nominal frame rate is not a positive integer.",
    "``config.fps``.",
    "Positive integer, frames/s.",
    "Shard, ``field=config.fps``.",
    "observed 0; expected a positive integer; unit frames/s.",
)
_r(
    "config.views",
    "integrity",
    _E,
    "decl:rej",
    "No view is declared, a view ID is malformed, or its size is not a positive integer pair.",
    "``config.views``.",
    "",
    _SHARD,
    "",
)
_r(
    "config.calibration_features",
    "integrity",
    _E,
    "decl:rej",
    "A calibration feature declaration is malformed.",
    "``config.calibration_features``.",
    "",
    _SHARD,
    "",
)
_r(
    "config.subtask_columns",
    "integrity",
    _E,
    "decl:rej",
    "An extra subtask column declaration is malformed.",
    "``config.subtask_columns``.",
    "",
    _SHARD,
    "",
)
_r(
    "config.capture_policy",
    "integrity",
    _E,
    "decl:rej",
    "``capture_policy`` names an unknown threshold or a non-positive value.",
    "``config.capture_policy``.",
    "",
    _SHARD,
    "",
)
_r(
    "config.vendor_id",
    "integrity",
    _E,
    "decl:rej",
    "``vendor_id`` is missing for packaging or present for collection.",
    "``config.vendor_id``.",
    "",
    _SHARD,
    "",
)
_r(
    "episode.open",
    "integrity",
    _E,
    "decl:rej",
    "An episode is begun while another is open.",
    "Call order.",
    "",
    "Shard.",
    "",
)
_r(
    "episode.metadata",
    "integrity",
    _E,
    "decl:rej",
    "Episode metadata is invalid, or calibration has malformed intrinsics or a nonrigid transform.",
    "Metadata mapping and calibration.",
    "Intrinsics count equals the declared model parameters; extrinsics are rigid 4x4.",
    "Episode; ``field`` names the calibration entry and ``video_id`` the view for intrinsics.",
    "observed 3 parameters; expected 4; unit parameters.",
)
_r(
    "episode.duplicate",
    "integrity",
    _E,
    "decl:rej",
    "The episode ID already exists in the shard.",
    "``metadata['episode_id']``.",
    "",
    "Episode ID.",
    "",
)
for _key in (
    "rig_id",
    "collector_id",
    "scene_id",
    "task",
    "scene",
    "environment",
    "country",
    "capture_privacy",
    "task_diversity_id",
):
    _r(
        f"backfill.{_key}",
        "integrity",
        _W,
        "decl:warn",
        f"``{_key}`` was passed as an explicit null.",
        "Episode metadata.",
        "",
        f"Episode, ``field={_key}``.",
        "",
    )
_r(
    "backfill.calibration",
    "integrity",
    _W,
    "decl:warn",
    "A view's calibration was passed as an explicit null.",
    "``calibration.views``.",
    "",
    "Episode, ``video_id``.",
    "",
)
_r(
    "backfill.extrinsics",
    "integrity",
    _W,
    "decl:warn",
    "An extrinsic transform was passed as an explicit null.",
    "``calibration.extrinsics``.",
    "",
    "Episode, ``field`` the transform name.",
    "",
)

_fam("Capture and storage failure", "Failures the capture side reports")
_r(
    "video.capture_failed",
    "integrity",
    _E,
    "vid:blk",
    "The caller ended a reserved video as failed, for example after recorder backpressure.",
    "``failure_reason`` of ``submit_video_file``.",
    "",
    "Episode and ``video_id``; ``message`` is the supplied reason, verbatim.",
    "``Recorder queue retry deadline exceeded``. Temporary row-buffer pressure is ``BlockingIOError`` at frame admission, not a finding.",
)
_r(
    "writer.io_failed",
    "integrity",
    _E,
    "obs:blk ep:blk shard:blk",
    "The writer failed to write, read or publish a file.",
    "Filesystem errors on the writer threads.",
    "",
    "Episode and ``path`` of the failing file; ``message`` carries the filesystem error.",
    "phase ``episode_close``, episode 0, ``episode_000.parquet``: ``OSError: No space left on device``.",
)

_fam("Frame sequence and observation validity", "Frame order and observation values")
_r(
    "frame.open",
    "integrity",
    _E,
    "obs:rej",
    "A frame is begun while another is open.",
    "Call order.",
    "",
    "Episode, frame.",
    "",
)
_r(
    "frame.index",
    "integrity",
    _E,
    "obs:rej",
    "The frame index skips or repeats.",
    "``begin_frame`` index.",
    "Next consecutive index.",
    "Episode and submitted frame index.",
    "observed 44; expected 43.",
)
_r(
    "frame.timestamp",
    "integrity",
    _E,
    "obs:rej",
    "The timestamp is not finite, nonnegative, increasing and distinct at float32 precision.",
    "``begin_frame`` timestamp.",
    "Strictly greater than the previous timestamp; unit s.",
    "Episode and frame.",
    "observed 1.40 s; expected greater than 1.40 s.",
)
_r(
    "frame.abandoned",
    "integrity",
    _E,
    "ep:blk",
    "A frame was begun and never ended.",
    "Open frame at ``end_episode``.",
    "",
    "Episode and frame.",
    "",
)
_r(
    "observation.invalid",
    "integrity",
    _E,
    "obs:rej",
    "A field has an invalid shape, rotation or numeric value.",
    "``frame.write`` value.",
    "Finite; unit quaternions; mask 0 or 1; confidence in [0, 1].",
    "Episode, frame and field.",
    "``camera_position``: observed shape [2]; expected [3].",
)
_r(
    "observation.duplicate",
    "integrity",
    _E,
    "obs:rej",
    "A field was written twice in one frame.",
    "``frame.write``.",
    "",
    "Episode, frame and field.",
    "",
)
_r(
    "observation.missing",
    "integrity",
    _E,
    "obs:rej",
    "A required field is absent at ``frame.end``.",
    "Fields written to the frame.",
    "Every supplied and declared per-frame field.",
    "Episode, frame and the first missing field.",
    "observed absent; expected required.",
)
_r(
    "hand.joint_far",
    "integrity",
    _W,
    "obs:warn",
    "A tracked hand joint is farther from the camera than the range.",
    "Hand joint positions.",
    "5 m.",
    "Episode and frame.",
    "expected 5 m.",
)
_r(
    "timing.invalid",
    "integrity",
    _E,
    "obs:rej vid:rej",
    "``source_timing`` or ``timing`` is malformed.",
    "``begin_frame(source_timing=)`` and ``submit_video_file(timing=)``.",
    "Finite seconds; ``before <= timestamp <= after`` and ``before < after``; positive rate; segments cover half-open index ranges.",
    "Episode, frame or ``video_id``, and ``source_id`` for a source entry.",
    "``left_hand`` bracket ends before the frame timestamp.",
)
_r(
    "subtask.invalid",
    "integrity",
    _E,
    "ep:rej",
    "A subtask occurrence is malformed.",
    "``write_subtask``.",
    "",
    "Episode, ``source_id``.",
    "",
)
_r(
    "subtask.coverage",
    "integrity",
    _E,
    "ep:blk",
    "Subtask intervals leave a gap, overlap or do not cover every observation.",
    "Subtask intervals and stored timestamps.",
    "",
    "Episode.",
    "",
)

_fam("Delivered media and source completeness", "Delivered videos and required sources")
_r(
    "video.unknown",
    "integrity",
    _E,
    "vid:rej",
    "The video ID is not a declared view.",
    "``reserve_video_path``.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.reserved",
    "integrity",
    _E,
    "vid:rej",
    "The video was already reserved.",
    "``reserve_video_path``.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.resolution",
    "integrity",
    _E,
    "vid:rej vid:blk",
    "The reserved or encoded size differs from the declaration.",
    "Reserved size; decoded size at close.",
    "Declared width and height; unit pixels.",
    "Episode and ``video_id``.",
    "observed [1280, 720]; expected [1920, 1080]; unit pixels.",
)
_r(
    "video.codec",
    "integrity",
    _E,
    "vid:rej vid:blk",
    "The codec is not h264 or h265, or the file holds another codec than reserved.",
    "Reserved and decoded codec.",
    "",
    "Episode and ``video_id``.",
    "observed h265; expected h264.",
)
_r(
    "video.path",
    "integrity",
    _E,
    "vid:rej",
    "The reserved path resolves outside staging.",
    "Reserved path.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.unreserved",
    "integrity",
    _E,
    "vid:rej",
    "A video is submitted without a reservation.",
    "``submit_video_file``.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.submitted",
    "integrity",
    _E,
    "vid:rej",
    "A video is submitted twice.",
    "``submit_video_file``.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.failure_reason",
    "integrity",
    _E,
    "vid:rej",
    "Both a frame count and a failure reason, or a blank reason, was given.",
    "``submit_video_file``.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.frame_count",
    "integrity",
    _E,
    "vid:rej",
    "The submitted frame count is not a nonnegative integer.",
    "``frame_count``.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.missing",
    "integrity",
    _E,
    "vid:rej vid:blk",
    "The MP4 is missing at its reserved path at submission or at close.",
    "Reserved path.",
    "",
    "Episode, ``video_id`` and ``path``.",
    "``videos/observation.images.main/chunk-000/file-000.mp4`` is absent.",
)
_r(
    "video.unreadable",
    "integrity",
    _E,
    "vid:blk",
    "The MP4 cannot be opened or decoded.",
    "Decoder.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.interval",
    "integrity",
    _E,
    "vid:blk",
    "The presentation interval could not be read from every packet.",
    "``ffprobe`` packets.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.fps",
    "integrity",
    _E,
    "vid:blk",
    "The decoded frame rate differs from the declared rate.",
    "Decoded rate.",
    "Relative difference above 1 %; unit fps.",
    "Episode and ``video_id``.",
    "observed 24; expected 30; unit fps.",
)
_r(
    "video.fps.unverified",
    "integrity",
    _W,
    "vid:warn",
    "The decoded frame rate could not be read.",
    "Decoder.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.codec.unrecognized",
    "integrity",
    _E,
    "vid:blk",
    "The codec could not be identified.",
    "Decoder.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.inconsistent",
    "integrity",
    _E,
    "vid:blk",
    "Two episodes deliver different sizes or codecs for one view.",
    "Decoded size and codec.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.gop",
    "integrity",
    _E,
    "vid:blk",
    "Keyframe spacing exceeds the limit.",
    "Packet flags.",
    "16 frames.",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.gop.unverified",
    "integrity",
    _W,
    "vid:warn",
    "Keyframe spacing could not be read.",
    "``ffprobe``.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.crf",
    "integrity",
    _E,
    "vid:blk",
    "The encoder CRF setting exceeds the limit.",
    "Encoder setting in the file header.",
    "18.",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.crf.unverified",
    "integrity",
    _W,
    "vid:warn",
    "The file carries no encoder CRF setting.",
    "File header.",
    "",
    "Episode and ``video_id``.",
    "",
)
_r(
    "video.frame_count_mismatch",
    "integrity",
    _E,
    "vid:blk",
    "The decoded image count differs from the count the caller reported for the closed file.",
    "Decoded count and ``frame_count``.",
    "Equal; unit frames.",
    "Episode, ``video_id``, ``frame_index=None``.",
    "observed 299; expected 300; unit frames.",
    2,
)
_r(
    "video.frame_parity",
    "integrity",
    _E,
    "ep:blk",
    "The decoded image count differs from the episode's observation rows.",
    "Decoded count of each view and the stored row count.",
    "Equal; unit frames.",
    "Episode and the affected ``video_id``; the message names the comparison views.",
    "observed 299 frames; expected 300 rows.",
)
_r(
    "episode.required_source",
    "integrity",
    _E,
    "ep:blk",
    "A required source has no delivered data: no observation rows, or a video that was never submitted or has zero images.",
    "Stored rows and submitted videos.",
    "At least one data item.",
    "Episode and the required ``video_id``, or ``field=observations``.",
    "observed 0 data items; expected at least 1.",
    2,
)

_fam("Stored timestamp validity", "Timestamps as actually stored")
_r(
    "episode.timestamp_integrity",
    "integrity",
    _E,
    "ep:blk",
    "A stored observation timestamp moves backward, repeats or is nonfinite at float32 precision.",
    "Stored ``timestamp`` column.",
    "Strictly increasing; unit s.",
    "Episode, first offending frame and ``field=timestamp``.",
    "observed 1.20 s after 1.23 s; expected greater than 1.23 s.",
    2,
)
_r("shard.empty", "integrity", _E, "shard:blk", "The shard has no episode.", "Episode list.", "", "Shard.", "")
_r(
    "shard.episode_open",
    "integrity",
    _E,
    "shard:rej",
    "``end_shard`` is called while an episode is open.",
    "Call order.",
    "",
    "Shard.",
    "",
)
_r(
    "shard.incomplete",
    "integrity",
    _E,
    "shard:blk",
    "An episode did not verify, so nothing is published.",
    "Episode outcomes.",
    "",
    "Shard.",
    "",
)
_r(
    "shard.hours",
    "integrity",
    _E,
    "shard:blk",
    "The shard exceeds the duration limit.",
    "Stored frames and fps.",
    "50 hours.",
    "Shard.",
    "",
)
_r(
    "shard.verify",
    "integrity",
    _E,
    "shard:blk",
    "The published tables disagree with the written totals.",
    "Row counts of the data and episode tables.",
    "",
    "Shard.",
    "",
)
_r("shard.publish", "integrity", _E, "shard:blk", "Publication by rename failed.", "Filesystem.", "", "Shard.", "")
_r(
    "shard.discard",
    "integrity",
    _E,
    "shard:blk",
    "Deleting the staging directory failed.",
    "Filesystem.",
    "",
    "Shard; ``path`` the staging name.",
    "",
)

_fam("Storage headroom and open-file progress", "Disk space and live video output")
_r(
    "storage.free_space",
    "capture",
    _E,
    "decl:rej",
    "Free space on the filesystem holding the destination, read with ``shutil.disk_usage`` when the shard opens, "
    "is below ``min_free_gib``. Exactly the floor passes.",
    "``shutil.disk_usage`` of the destination parent.",
    "``min_free_gib`` (default 10 GiB).",
    _SHARD,
    "observed 6; expected at least 10; unit GiB.",
    why="A shard that fills the disk fails partway and loses the take in progress.",
)
_r(
    "video.first_output_late",
    "capture",
    _W,
    "vid:warn",
    "More than ``first_output_deadline_s`` after a video file was reserved, it still holds no readable first "
    "sample. The monitor reads MP4 box headers and the first payload bytes: metadata alone, an incomplete movie "
    "fragment, or a payload that does not begin like a coded sample does not count.",
    "Reserved file size and MP4 box headers, polled from reservation on the monitor thread.",
    "``first_output_deadline_s`` (default 3 s).",
    _VID,
    "observed 3.2 s since reservation; expected output within 3 s.",
    why="An encoder that never starts leaves a view with no usable video while rows keep arriving.",
)
_r(
    "video.output_stalled",
    "capture",
    _W,
    "vid:warn",
    "After its first readable sample, an open video file's size has not changed for more than ``stall_s`` and "
    "the video has not been submitted.",
    "File size polled until submission.",
    "``stall_s`` (default 3 s). Encoder buffering can delay growth, so the message names the file-size measurement.",
    "Episode, ``video_id`` and ``path``.",
    "observed 4 s since last byte growth; expected progress within 3 s.",
    why="A stalled encoder truncates the video while the rest of the take looks complete.",
)

_fam("Pose and hand quality", "Frozen, stale or dead tracking")
_TRACK = "Episode, ending frame, writer-defined ``source_id`` (``camera``, ``left_hand``, ``right_hand``) and ``field``."
_r(
    "tracking.freeze",
    "capture",
    _W,
    "obs:warn",
    "The camera pose (position and rotation together) stays within ``freeze_tolerance`` of the first pose of the "
    "run, by largest absolute component difference, for longer than ``freeze_s`` of frame timestamps. Reported "
    "once per episode.",
    "Camera position and rotation of each stored frame.",
    "``freeze_s`` (default 1 s); ``freeze_tolerance`` (default 1e-6, pose units).",
    _TRACK,
    "observed 1.2 s; expected at most 1 s.",
    why="A tracker that stops updating still produces well-formed rows, so a frozen pose looks like standing still.",
)
_r(
    "tracking.stale",
    "capture",
    _W,
    "obs:warn",
    "A ``Measured`` source sample is older than ``stale_age_s`` at its frame: the frame timestamp minus the "
    "measurement time. Reported once per source per episode.",
    "``Measured(at)`` of ``source_timing`` for each frame.",
    "``stale_age_s`` (default 0.050 s). Needs ``source_timing``.",
    "Episode, frame and the caller's ``source_id``.",
    "observed 0.09 s; expected at most 0.05 s.",
    why="The row looks current but carries an old measurement.",
)
_r(
    "tracking.interpolation_gap",
    "capture",
    _W,
    "obs:warn",
    "The time between the two real samples that bracket a frame (``after`` minus ``before`` of "
    "``Interpolated``) exceeds ``interpolation_gap_s``. Reported once per source per episode.",
    "``Interpolated(before, after)`` of ``source_timing`` for each frame.",
    "``interpolation_gap_s`` (default 0.050 s). Needs ``source_timing``.",
    "Episode, frame and the caller's ``source_id``.",
    "observed 0.12 s; expected at most 0.05 s.",
    why="A complete-looking output row can conceal a gap in native tracking.",
)
_r(
    "tracking.hand_liveness",
    "capture",
    _W,
    "obs:warn",
    "In a ``hand_liveness_s`` window of frame timestamps, a hand has no change between consecutive valid "
    "samples. A sample is valid when its confidence is above 0 and its ``source_timing`` entry is not ``None``; "
    "a change is a joint-position difference above ``hand_motion_tolerance``. The first valid sample is not a "
    "change. Windows run back to back from the first frame.",
    "Hand confidence, joint positions and a ``None`` source timing entry for each frame.",
    "``hand_liveness_s`` (default 2 s); ``hand_motion_tolerance`` (default 1e-6, position units).",
    _TRACK,
    "observed 0 varying valid samples; expected at least 1 in 2 s.",
    why="A hand that is stuck or invalid for a whole window passes every shape check but carries no signal.",
)
_r(
    "tracking.flat_pose",
    "capture",
    _W,
    "obs:warn ep:warn",
    "A pose block (camera, or a hand with confidence above 0) stays within ``flat_tolerance`` of the first value "
    "of the run for longer than ``flat_s``. At episode close, a block constant over the whole take of at least "
    "``flat_s`` is reported too.",
    "Camera and tracked-hand pose fields of each stored frame.",
    "``flat_s`` (default 2 s); ``flat_tolerance`` (default 1e-3, field units). A zero-confidence hand is not evaluated.",
    _TRACK + " Whole-take constancy is reported at ``episode_close``.",
    "observed 2.4 s; expected at most 2 s.",
    why="Constant values, including all zeros, usually mean a disconnected sensor rather than a still subject.",
)

_fam("Clock mapping and alignment", "Camera clocks against the episode clock")
_SEG = "Episode, ``video_id`` and first affected image index (``frame_index``)."
_r(
    "timing.mapping_age",
    "capture",
    _W,
    "vid:warn",
    "For a segment with ``synced_at``, the largest absolute difference between its mapped first or last image "
    "time and ``synced_at`` exceeds ``mapping_age_s``.",
    "``ClockSegment.synced_at`` and the mapped image times.",
    "``mapping_age_s`` (default 5 s). Unknown without ``synced_at``, which gives no finding.",
    _SEG,
    "observed 9 s; expected at most 5 s.",
    why="Clock offsets drift, so a mapping applied long after it was measured can misplace images.",
)
_r(
    "timing.mapping_uncertainty",
    "capture",
    _W,
    "vid:warn",
    "A segment's stated ``uncertainty`` exceeds ``mapping_uncertainty_s``.",
    "``ClockSegment.uncertainty``.",
    "``mapping_uncertainty_s`` (default 0.005 s). Unknown without an estimate, which gives no finding.",
    _SEG,
    "observed 0.02 s; expected at most 0.005 s.",
    why="Alignment between cameras and tracking cannot be better than the mapping it rests on.",
)
_r(
    "timing.segment_boundary",
    "capture",
    _W,
    "vid:warn",
    "Segments, ordered by start index, do not abut (one ends where the next does not start), or the mapped "
    "capture time does not increase across a boundary (the next first image is not later than the previous last).",
    "``ClockSegment`` indices and the mapped image times.",
    "Segments cover the presented images in order, with mapped times strictly increasing.",
    _SEG,
    "segments end at 120 and start at 121: observed 121; expected 120. For a reversal, the mapped times on both "
    "sides are reported.",
    why="A gap, overlap or reversal leaves some images with no time or two.",
)
_r(
    "timing.alignment",
    "capture",
    _W,
    "ep:warn",
    "Between fully mapped videos, the largest per-image difference of mapped capture time from the first view "
    "exceeds ``alignment_tolerance_s`` plus both mappings' stated uncertainties. For tracking, the distance from "
    "the first view's image time to the sample, or to its interpolation bracket (zero inside it), exceeds "
    "``tracking_alignment_tolerance_s`` plus that view's stated uncertainty. Unknown uncertainty gives no finding.",
    "Mapped image times and ``source_timing`` brackets.",
    "``alignment_tolerance_s`` (default 0.010 s); ``tracking_alignment_tolerance_s`` (default 0.050 s); both "
    "plus the stated mapping uncertainty.",
    "Episode, worst frame, affected ``video_id``; ``source_id`` is the comparison view or tracking source.",
    "inter-camera skew observed 0.018 s; permitted 0.010 s.",
    why="Misaligned streams make training pairs whose image and pose describe different moments.",
)

_fam("Capture cadence, coverage and take duration", "Frame rate, drops and take length")
_r(
    "video.rate_span",
    "capture",
    _W,
    "vid:warn",
    "A video's capture-basis span (last minus first presentation time) is shorter than ``rate_span_s``, so the "
    "rate rules did not run for it.",
    "Capture-basis presentation times.",
    "``rate_span_s`` (default 1 s).",
    _VID,
    "observed 0.4 s; expected at least 1 s.",
    why="The finding says the rate was not judged, so a short clip is not mistaken for a healthy one.",
)
_r(
    "video.capture_rate",
    "capture",
    _W,
    "vid:warn",
    "The measured rate, images minus one over the capture span, is below ``rate_ratio`` times the nominal fps.",
    "Capture-basis presentation times.",
    "``rate_ratio`` (default 0.86) of the nominal rate: 25.8 fps at 30.",
    _VID,
    "observed 20 fps; expected at least 25.8 fps.",
    why="A camera well under its nominal rate repeats or skips images behind rows that look regular.",
)
_r(
    "video.capture_coverage",
    "capture",
    _W,
    "ep:warn",
    "Decoded images delivered number fewer than ``coverage_ratio`` times the longest evidenced source span times "
    "fps, less three frames. Spans come from capture videos and stored timestamps.",
    "Decoded image count, capture-video spans and stored timestamps.",
    "Three frame intervals of allowance, then ``coverage_ratio`` (default 0.86).",
    _VID,
    "observed 240 images; expected at least 258.",
    why="Rows can exist for moments the camera never captured.",
)
_r(
    "video.capture_gap",
    "capture",
    _W,
    "vid:warn",
    "More than ``gap_drops`` estimated dropped images fall within one ``gap_window_s`` rolling window. Each "
    "interval between images counts as the frames it spans at nominal fps, less one.",
    "Capture-basis presentation-time intervals.",
    "``gap_drops`` (default 6 estimated drops); ``gap_window_s`` (default 2 s).",
    _VID + " ``frame_index`` starts the worst window.",
    "observed 9 estimated drops; expected at most 6.",
    why="A burst of drops marks a stalled camera even when the average rate looks fine.",
)
_r(
    "video.rate_deviation",
    "capture",
    _W,
    "vid:warn",
    "The measured average capture rate differs from the nominal fps by more than ``rate_deviation`` of it, in "
    "either direction.",
    "Capture-basis presentation times.",
    "``rate_deviation`` (default 10 %).",
    _VID,
    "observed 26 fps; expected 30 fps (13 % below).",
    why="Frame spacing in the dataset assumes the nominal rate, so time-based use drifts when it is wrong.",
)
_r(
    "episode.duration",
    "capture",
    _W,
    "ep:warn",
    "Last minus first stored timestamp is outside ``min_duration_s`` to ``max_duration_s``, inclusive.",
    "First and last stored timestamp.",
    "``min_duration_s`` (default 1 s); ``max_duration_s`` (default 600 s).",
    "Episode.",
    "observed 0.7 s; expected 1-600 s.",
    why="Very short or very long takes usually come from a start or stop error.",
)

_fam("Reopened tables and stored numeric integrity", "Files read back after writing")
_r(
    "shard.schema",
    "audit",
    _E,
    "shard:blk",
    "A field of the reopened data or episode table is absent, or its Arrow type differs from the declared schema.",
    "Data and episode table schemas read back from staging.",
    "Declared field names and Arrow types.",
    "Shard-relative Parquet ``path`` and ``field``.",
    "observed string; expected float64.",
    why="A consumer opens the files, so they must say what the shard declared.",
)
_r(
    "episode.persisted_count",
    "audit",
    _E,
    "ep:blk shard:blk",
    "Rows persisted for an episode differ from rows accepted: checked in the staged rows file at episode close "
    "and in the data file at shard close.",
    "Accepted frame count; Parquet row counts read back.",
    "Equal; unit rows.",
    "Episode and data ``path``.",
    "observed 298 persisted rows; expected 300 accepted rows.",
    why="A mismatch is silent row loss that the writer's own counters cannot see.",
)
_r(
    "episode.numeric_integrity",
    "audit",
    _E,
    "ep:blk shard:blk",
    "A stored float field holds a nonfinite value, or a hand with confidence 0 holds anything but its zero "
    "sentinel. Read in bounded Parquet batches from the staged rows at episode close, then from the delivered "
    "data file at shard close. The first problem per episode and field is reported.",
    "Staged rows and the delivered data file, read back.",
    "Finite; a zero-confidence hand is all zeros. Missing intrinsics are NaN by convention and are not read here.",
    "Episode, frame, ``field`` and ``path``.",
    "observed nonfinite; expected finite.",
    why="Storage faults can corrupt values after every input check passed, and one NaN spoils downstream statistics.",
)
_r(
    "audit.read_failed",
    "audit",
    _E,
    "ep:blk shard:blk",
    "A file needed for the readback cannot be opened or decoded as Parquet.",
    "The staged rows file, or the data and episode tables at shard close.",
    "Readable Parquet.",
    "Shard-relative ``path``; the episode when the file belongs to one. The message names the error type.",
    "observed OSError; expected readable Parquet.",
    why="Unreadable output cannot be verified, so the shard is not published as verified.",
)


def rule(code: str) -> Rule | None:
    return RULES.get(code)


def render_reference() -> str:
    """The text of ``checks.md``: one section per family, one entry per code."""
    lines = [
        "<!--",
        "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "SPDX-License-Identifier: Apache-2.0",
        "-->",
        "",
        "# Human-1M writer validation rules",
        "",
        "Generated from `rules.py` by `python -m data_quality_toolkit.human1m.writer.validator`; do not edit by hand.",
        "The API guide (`README.md`) covers levels, the callback and guarantees.",
        "",
        "Rules are listed once, grouped by the minimum `validation_level` that runs them: Integrity, Capture, Audit.",
        "The levels are cumulative. `integrity` (the default) runs the Integrity rules; `capture` runs Integrity and Capture;",
        "`audit` runs all three. Each rule is listed once, under its minimum level, and runs whenever the shard's",
        "level is at or above it and its evidence is available. Severity and effect belong to the rule and do not",
        "change with the level.",
        "",
        "Phases: `declaration`, `observation`, `video`, `episode_close`, `shard_close`. Effects: `continues` (warn),",
        "`input_rejected` (reject), `publication_blocked` (block). Every code has `rule_version` 1 unless the entry",
        "says otherwise.",
    ]
    for level in LEVELS:
        rules = [r for r in RULES.values() if r.level == level]
        lines += ["", f"## {level.capitalize()}", "", LEVEL_INTRO[level]]
        for family in dict.fromkeys(r.family for r in rules):
            gloss = GLOSSARY.get(family, "")
            lines += ["", f"### {family}", ""] + ([f"*{gloss}.*"] if gloss else [])
            for r in (r for r in rules if r.family == family):
                lines += ["", f"#### {r.code}", ""]
                lines.append(f"- **Failure condition:** {r.trigger}")
                if r.why:
                    lines.append(f"- **Why it matters:** {r.why}")
                lines.append(f"- **Inputs:** {r.inputs or 'The values named in the failure condition.'}")
                lines.append(f"- **Policy:** {r.threshold or 'None.'}")
                outcomes = "; ".join(f"`{p}` / `{e}`" for p, e in r.outcomes)
                lines.append(
                    f"- **Callback parameters:** `code` `{r.code}`; severity `{r.severity}`; "
                    f"`rule_version` {r.version}; phase / effect {outcomes}. Location: "
                    f"{r.location or 'Episode and the field the message names.'}"
                )
                lines.append(
                    f"- **Example evidence:** {r.example or 'The message states the observed condition.'}"
                )
                note = _MIGRATION.get(r.code)
                if note:
                    lines.append(f"- **Migration:** {note}")
    from .policy import CapturePolicy

    defaults = CapturePolicy()
    lines += [
        "",
        "## Capture policy thresholds",
        "",
        "`ShardConfig.capture_policy` overrides any threshold below for one shard. It affects only the `capture`",
        "rules: an unknown name, a non-numeric, non-finite or non-positive value is refused at `begin_shard` as",
        "`config.capture_policy`. Unnamed thresholds keep their default.",
        "",
        "| Name | Default | Unit |",
        "|---|---|---|",
    ]
    for name, unit in CapturePolicy.units().items():
        lines.append(f"| `{name}` | {getattr(defaults, name):g} | {unit} |")
    return "\n".join(lines) + "\n"


#: Callback codes of the first writer release that this follow-up renamed or split.
_MIGRATION = {
    "writer.io_failed": "Replaces `storage.write`; the same conditions, one finding each, never both.",
    "video.frame_count_mismatch": "Replaces the close-time use of `video.frame_count` (reported vs decoded count). "
    "`video.frame_count` now means only an invalid `frame_count` argument. The rows-versus-decoded comparison moved to `video.frame_parity`.",
    "video.frame_parity": "Split out of the old combined `video.frame_count` close-time check.",
    "episode.required_source": "Replaces `episode.empty` and the close-time `video.missing` for a video that was never submitted.",
    "episode.timestamp_integrity": "Replaces `frame.timestamp.precision`; the finding now names the first offending frame.",
}
