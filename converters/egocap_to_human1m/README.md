<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# egocap-to-human1m

Converts finalized native EgoCap takes (Zarr v3 groups, MP4s and the session files beside them) to a standard
Human-1M delivery through the public shard writer. It is a utility for existing recordings, not a validation tool:
it writes what the sources hold and reports what is missing, and leaves quality checks to the separate Human-1M
checks run on the output. It reads source files and never modifies them. Only
Zarr v3 takes are read; a take in another Zarr version is reported as `source.unsupported_format`. It needs
`ffmpeg` and `ffprobe` on `PATH`, and neither the station runtime nor the Human-1M reader.

## Installation

The shard writer is `data_quality_toolkit.human1m` in this repository, which is imported from a checkout and is not
a pip-installable package yet. Until it is, the converter runs from a checkout; standalone installation is pending.

```sh
python -m venv .venv && . .venv/bin/activate
pip install "./converters/egocap_to_human1m[timed]"   # numpy, scipy, zarr, pyyaml, jsonschema, pyarrow, opencv; [timed] adds PyAV, required by alignment.missing_view: omit
export PYTHONPATH="$PWD"                           # repository root, for data_quality_toolkit
egocap-to-human1m --help
```

```sh
egocap-to-human1m inspect /archive/session
egocap-to-human1m convert /archive/session --metadata delivery.yaml --output /exports/batch
```

Add `--camera-timing` to `convert` to write each shard's optional camera timing summary (off by default); the
format and the qualification rule are in [`extensions.md`](https://github.com/NVIDIA/IsaacCapture/blob/main/data_quality_toolkit/human1m/extensions.md).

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
| `convert(source, output, *, metadata, data_sources=None)` | Inspect, align and write in one blocking call, then publish the takes that were written at `output` by one rename. `data_sources` declares the hand source on every shard written. |
| `sources.edit(shard, output, assignment, *, apply=False)` | Copy one shard to a new `output` with its hand source set or removed (`sources.REMOVE`). A dry run unless `apply`; the copy is read back through the public reader before the rename. |

**Hand source.** `convert --hand-model-name N --hand-model-version V` (or `--hand-unknown`) declares how the hand
poses were produced, in each shard's `meta/info.json` only. The name and version are required together and kept
exactly; nothing is inferred from folder names or missing evidence. `edit SHARD --output NEW [--apply]` with the
same options, or `--remove-hand-source`, labels an existing shard as a whole: it is a dry run unless `--apply`,
writes a new destination, leaves every other file, extension and unknown sibling as it was, and does nothing when
the shard already carries the declaration. A shard holding episodes from different sources has to be regrouped by
converting again, not edited. Hash inventories outside the shard, such as a `delivery.json` beside it, are not
carried to the copy.

The command line prints the report as JSON and exits 0 on success, 1 when the report is not `ok` and 2 for
invalid arguments or an operational failure (for example an existing output or a missing `ffmpeg`). Invalid
recording data is a finding, never an exception. `convert` refuses an existing `output` and an existing
`.<output>.partial` directory beside it.

Exit code 1 can accompany a partial delivery: takes that passed are published and takes that failed are listed
with their findings and left out. Read the printed report to see which is which, fix the failed takes
(or drop them), and convert them again to a new `output`; a rerun starts from scratch and never amends a
published delivery.

## What conversion does

A take is a native raw recording. Aligned copies, quarantined takes and pending takes are reported and not
converted. Each take is prepared before any video is encoded; a take whose evidence is unusable is reported and
left out, and the others continue.

**Evidence the take must carry.** Each camera and tracking stream used needs a qualified event time in the
take's `timing` attribute. Times must be strictly increasing, tracking source sequences must increase outside a
restart, and no tracking bracket may cross a restart the manifest records, however short. Continuity evidence for each tracking stream
comes from the session's `.recording/episode_<N>.json` manifest; when a stream has no usable entry (absent,
malformed or explicitly unknown), the report carries `continuity.missing`, the stream's break list is empty and no
restart is assumed, so the restart check cannot fire for it (`clock.accept_missing_continuity` records the acceptance as
`continuity.accepted` instead). The delivery file can accept a stream with unqualified timing
(`clock.accept_unqualified`); every acceptance is recorded in the report and the correspondence of that camera is
then reported as `accepted_unqualified`.

**Alignment.** The reference camera produces one row per exposure. Other cameras are matched one to one to the
nearest exposure within half a reference period. Tracking is bracketed by the nearest samples around each
exposure and interpolated (linear translation, shortest-arc SLERP) across gaps of at most `clock.max_bracket_s`
seconds (default 0.25). Nothing is extrapolated or reused. Exposures outside the tracking span, or without a
match, are trimmed from the ends and reported as omissions; a missing match inside the recording blocks the take.

**Episode ID.** A take's ID is the one it recorded (`recording_episode_id`). Otherwise it is the ID the
delivery's optional `episode_ids` mapping (source-relative take path to ID) supplies, and otherwise a UUIDv5
derived from the take's content digest, so it is stable across reruns and moves. The report records the origin
(`recorded`, `supplied`, `derived`) with the findings `episode_id.supplied` and `episode_id.derived`; a supplied
ID that differs from a recorded one is reported as `episode_id.conflict` and the recorded one is kept, and an
ambiguous mapping key is `episode_id.ambiguous`.

**Cameras.** The expected cameras come from the delivery file or the session's `camera_roles.json`, never from
the files found. The session's recorded roles are authoritative: the delivery's optional `cameras.roles`
(camera to `ego`, `wrist_left` or `wrist_right`) only fills roles the session does not record, and a mapping that
contradicts the record, names another role or binds one role twice blocks the take. A missing stream or MP4, a role bound to the wrong view, or a duplicate video ID blocks the take.
The writer is told the complete view list. When neither the session nor the delivery binds a role, the stream
names `head_human_camera` (ego, reference), `wrist_human_camera_left` and `wrist_human_camera_right` are taken as
those roles, recorded as `camera_roles.fallback`; an explicit view, role or reference always wins over the
fallback.

**Missing evidence.** The controller-to-glove transform, the joint basis and per-joint validity
(`left_hand_joint_valid`, `right_hand_joint_valid`) are never defaulted. When one was not supplied, the take
still converts: the camera-space hand geometry of the affected hands is declared unavailable for that episode
(stored as nulls), each missing input is reported as `evidence.unavailable`, and every other check runs. Evidence
that is supplied but unusable still blocks the take as `evidence.missing`. The original glove samples of such an
episode are kept in the `native_glove` shard extension (`isaac_capture_extensions.native_glove`, version 1, rows in
`extensions/native_glove/v1/samples.parquet`).

**Avatar gloves.** When `tracking.glove` is not named and the take has no `manus_glove` stream but has
`avatar_glove` (Sharpa AvatarExo), that stream is used and `glove.source_selected` (info) says so; an explicitly
named stream is never replaced. Its `{side}_hand_keypoints` arrays stand in for `{side}_hand_pose`. The recorded
keypoint layout is not verified: the recorder is not in this repository, and the Avatar plugin builds its OpenXR
joints from the SDK's own landmark indices through a mapping that is not the identity, with no world-space wrist
pose. So no camera-space hand geometry is derived: the hand fields are declared unavailable and reported as
`evidence.unavailable` naming `avatar_glove_keypoint_layout`, whatever the delivery supplies, and the glove stream
is then not aligned, so it needs no continuity or qualified timing. Every sample is still kept in the
`native_glove` extension, which adds a `source` column and,
per side, the recorded 22-value `raw` and `robot` joint channels (null when the stream has none), with per-joint
validity null because the stream records none. The extension has one schema for every glove stream, so a shard may
mix Manus and Avatar episodes.

**Missing streams and head extrinsics.** A session without `head_camera_extrinsics.json` (and none supplied in the
delivery file), or a take without the pico stream, still converts: `observation.state.camera_position` and
`camera_rotation` are declared unavailable for that episode, and so is every hand pose, which is expressed in the
camera frame. Each missing input is reported as `evidence.unavailable`. A take without the glove stream delivers
no hand geometry, and a recorded stream that is not delivered (a different glove, for example) is reported as
`source.not_delivered`. An extrinsics file that exists but is not a rigid transform still blocks. A take with no
stream arrays at all, only videos and metadata, has no sample times and fails as `source.no_streams`.

**Writer findings.** The converter opens each shard with the writer's `validation_policy="warn"` at its default
level: a finding that policy downgrades (for example a frame rate or omitted-exposure count that disagrees with the
delivered timeline) is a warning in the report and the take is still written with its values; informational
findings such as `validation.skipped` stay `info`, and a finding whose effect is `input_rejected` or
`publication_blocked` is an error. Misuse, real write
failures (encode, store, publish) and a media mismatch (a declared view never submitted, or a video whose images
differ from the reported count or the rows) fail the take as in any writer use. A successful write is not a quality verdict.

**Per-take publication.** Each take is written on its own; a take that cannot be written is reported and left
out, and the delivery holds every take that was written. Nothing is published when none was.

**Historical takes.** Takes from the earlier recorder can be converted only through explicit delivery options,
each recorded in the report policy:

```yaml
tracking: {validity: legacy_zero_matrix}   # an all-zero native matrix is a known failure; any other rigid pose is
                                           # "not known to have failed", never proof of tracking
transforms:
  convention: legacy_umi                   # raw OpenXR head and controller poses conjugated into X-forward,
                                           # Y-left, Z-up axes; extrinsics are read as T_headset_camera
  controller_T_glove: from_session         # inverse([R|t]) @ R_corr @ Rz(z_deg) @ R(flip) from
                                           # wrist_calibration_offsets.json, per side
  legacy_joint_frame: {z_deg: {left: 90, right: -90}, flip_deg: [0, 180, 0]}   # stated by the delivery
  joint_basis: identity
hands: {evidence: unavailable}             # no label file: the four hand mask/confidence fields are unavailable
clock: {latency: click_reference}          # receive_time - latency, applied once; see below
alignment: {missing_view: omit}            # ordinal correspondence; unmatched exposures are omitted and accounted
```

`hands.evidence: unavailable` declares `left_hand_mask`, `right_hand_mask`, `left_hand_confidence` and
`right_hand_confidence` unavailable for every episode: they are stored as nulls, the episode table records the
declaration, and each take reports `hand.tracking_quality_unknown`. Geometry is delivered as recorded; a hand with a
failed joint blocks because no confidence exists to carry it. A native matrix that is neither a rigid pose nor the
all-zero marker blocks the take.

**Legacy geometry is unverified.** The `legacy_umi` chain has been observed to place hands well away from their
position in the image, and the cause is not resolved. A conversion that uses it reports `ok`, but each take carries
the warning `hand.geometry_unverified`, which is recorded in `delivery.json`; nothing in the converter can
detect the offset. Check hand overlays on the delivered video before relying on such a delivery.

`clock.latency: click_reference` reproduces the historical calibration timebase: `receive_time - latency` for every
source, with `capture_time` ignored because the recorders applied different corrections to it. The latency is the
episode's recorded `latency`, else the session `config.yaml` entry. A delivery may also override latencies for
particular source types, which applies when the session streams a named type (the override wins over recorded values
and is reported as `delivery_override`):

```yaml
clock:
  latency: click_reference
  latency_overrides:
    when_session_streams: <source type>
    latency_s: {<camera type>: 0.083, pico: 0.0, manus: 0.0}
```

Without this option `capture_time` is used as
recorded plus `clock.offsets`.

`alignment.missing_view: omit` keeps only reference exposures with a one-to-one, in-tolerance match in every view.
Tracking is not relaxed: a tracking gap or reset around a retained exposure still blocks the take. The same rows are
kept in every view and nothing is filled or reused. Every video is written with each frame at its row's measured
timestamp (90 kHz ticks), so omitted exposures stay gaps in the file and a lookup by timestamp lands on the right
picture. Omit mode needs PyAV (`pip install egocap-to-human1m[timed]`); without it the conversion stops before
anything is written. The writer is told the number of omitted exposures (`VideoTiming.omitted_frames`) and checks it
against the video's own intervals. Each omitted run is reported in `align.view_omitted` with its native reference
rows, times and the views without a match.

**Hands.** Glove joint validity says whether the device tracked a hand, not whether it is visible, and no
constant stands in for a measured confidence. Visibility and confidence come from an independent label file
(`hands.evidence`, `.parquet` or `.jsonl`) with one record per reference exposure:
`episode_id, frame, capture_time, left_mask, left_confidence, right_mask, right_confidence`. `frame` is the native
row of the reference camera and `capture_time` must match that exposure; a delivered exposure without a label,
with a mismatched time or with a mask that is not an integer or a confidence that is not a finite number blocks
that take only; a mask or confidence outside the expected range is passed through unchanged and the writer reports
it as a warning. A record without a usable episode ID, row key or capture time makes the label file unusable. Geometry is delivered for a side only when the
glove tracked all 21 delivered joints and the labelled confidence is above zero. A zero label confidence, or a
side whose tracking failed entirely, is delivered as the format's zero sentinel with the mask preserved; a
tracking failure also forces that row's confidence to zero and is reported (`hand.tracking_failed`). A partly
valid hand blocks the take. An identity pose placeholder is never used.

**Transforms and calibration.** `head_T_camera` (default: the session's `T_headset_camera_openxr`),
`controller_T_glove` and `joint_basis` must be rigid transforms; explicit ones must declare
`transforms.convention: openxr`. Intrinsics come from the session (pinhole with 5, 8, 12 or 14
distortion coefficients, or fisheye with 4, all kept as ordered parameters; other lengths are rejected) or from the delivery file, and must describe the
delivered pixels: the state pixel size must equal the decoded video size, and the writer re-checks it through
`calibration_features`. A view with no calibration is delivered as an explicit null with a backfill finding.
Fixed camera-to-camera transforms `T_<i>_<j>` come from the `extrinsics` section. Per-frame transforms are not
available from native takes and are not delivered.

**Annotations.** `subtasks` supplies T2 occurrences per episode ID in seconds on the corrected reference clock;
they are shifted to the episode clock, clipped to the delivered rows and must then cover every row without a gap
or overlap. With none supplied the episode is tier T1.

**Writing and publishing.** Takes with the same frame rate, view sizes and annotation columns share a shard.
Each camera is encoded once (libx264, CRF 12, keyframe interval 15) into a private staging directory, and one
atomic rename publishes the written shards. Output holds one `shard-NNNN` directory per shard and `delivery.json`,
the full report with policy, omissions, source digests, external inputs and the episode-to-source mapping. When no
take is written, `output` is not created. The staging directory is removed in every case.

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
  views: {head_camera: main, left_cam: wrist_left}   # expected cameras -> video ID suffix
  roles: {left_cam: wrist_left}      # optional; fills roles camera_roles.json does not record
tracking: {pico: pico_controller, glove: manus_glove}
transforms:
  convention: openxr
  head_T_camera: from_session        # or an explicit rigid 4x4
  controller_T_glove:                # required rigid 4x4 per side
    left: [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    right: [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
  joint_basis: identity              # or 21 explicit rigid 4x4 matrices
hands:
  evidence: hand_labels.parquet      # independent per-exposure visibility and confidence
calibration: from_session            # or {main: {model, parameter_names, intrinsics, frame: {width, height}}, ...}
extrinsics: {}                       # optional fixed T_<i>_<j> rigid transforms between delivered views
subtasks: {}                         # optional {episode_id: [{label, source_id, start, end, attributes}, ...]}
clock:
  offsets: {}                        # seconds added to a stream's capture times, applied once
  max_bracket_s: 0.25
  accept_unqualified: []             # sources whose unqualified timing is accepted (recorded in the report)
  accept_missing_continuity: []      # tracking sources without continuity evidence that are accepted
overrides: {}                        # fps: nominal rate when the reference cadence is irregular
shard: {max_episodes: 100}
```

## Scope and deviations

The converter performs no validation of the delivered tables and videos beyond what the writer reports as
findings. Quality assessment belongs to the separate Human-1M checks (reader, benchmark and data-quality tooling)
run on the output.

Not provided: resuming a partial conversion (a rerun starts from scratch), copying media without re-encoding, and
per-frame calibration transforms.
