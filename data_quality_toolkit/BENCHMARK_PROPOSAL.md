<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Data Quality Toolkit: benchmark proposal

**Status: proposal for public review.** This document proposes a catalog of data-quality criteria grouped into seven
gates, and a small public reference dataset for reproducing their results. Seven of the criteria and three gates are
implemented in the revision under review. Everything else is proposed. No reference dataset has been released, and no
claim here should be read as a published benchmark.

## 1. What is implemented and what is proposed

| Item | Status in the revision under review |
| --- | --- |
| `timestamp_integrity` (version 4.0) | Implemented |
| `minimum_camera_rate` (version 4.0) | Implemented; `unavailable` on a delivery without the optional camera timing summary |
| `timing` gate (version 5.0, gate rule `timing_gate_rule` 5.0) | Implemented, with exactly those two members; `Incomplete` when `minimum_camera_rate` is unavailable |
| `no_mock_data` | Implemented; judges the shard's own `recorded_with_mock_data` entry and reads no timestamps |
| `real_data` gate | Implemented, with that one member; `Incomplete` when the member is unavailable or errors |
| `wrist_pose_fidelity`, `hand_articulation_fidelity`, `command_smoothness`, `joint_feasibility` (version 2.0) and the `joint_quality` gate (version 2.0) | Implemented as one gate of four required members; retargets the Human-1M hands onto a configured robot and reports the robot's fit to that motion, not tracking accuracy (see the README) |
| The other criteria and five gates | Proposed; descriptors, formulas and rubrics may change in review |
| Reference dataset, manifest, expected results and comparison command | Proposed; nothing is published |
| Human-1M reader adapter, batch command line, profile format, result schema | Implemented |

The implemented command line can already run the implemented gate; the benchmark-specific parts (fixtures, expected
results, comparison tool) do not exist yet and are labelled as proposed where they appear.

## 2. Shared notation and result contract

Every criterion returns one primary **score** from 0 to 1 and a **level**, or neither. Scores are unitless; each criterion's raw
measurements keep their own units, which the catalog lists. A score of 0.5 is a position on the criterion's scale, not a
50% confidence. The level is a small integer defined by the criterion's published rubric (0 is not met, the highest
is fully met); the score keeps the exact fraction.

| Symbol | Meaning |
| --- | --- |
| `F(a, b)` | `a / b`, where `b` is a positive count or duration of eligible observations. The criterion defines what is eligible and the minimum coverage. |
| `B(condition)` | 1 when the condition holds, otherwise 0. |
| `G(rubric)` | The normalized grade from a versioned rubric or solver policy, with observable anchors. Example for glare: 1 when task detail is clear, 0.5 when glare intermittently obscures detail but the manipulation is still judgeable, 0 when it prevents judging it. |
| `min(...)` | The smallest of the listed assessed values. |
| assessed / eligible | Observations a criterion could measure, and the subset the criterion's rule applies to. Both counts are reported. |

Rules that hold for every criterion:

- **Missing evidence gives no score.** If a measurement is missing, or the eligible population is empty, the result has
  status `unavailable`, a null score and level, and a reason. A criterion never reports a pass for something it could
  not measure. The only exception is a condition a criterion's own rule explicitly grades.
- **Levels and verdicts are separate from scores.** A criterion carries a score and a level and no verdict; a fraction
  can score 0.86 and still be level 0 or level 2, and the descriptor's rubric says which. Non-scoring findings are
  listed as advisories and never lower a level. Only a gate carries a readiness verdict: `Ready`, `Partial`,
  `Not Ready` or `Incomplete`.
- **Raw evidence is preserved:** measurements, assessed coverage, affected intervals, and the profile or rubric
  revision used.
- **Results are schema-validated.** Each result has `status` (`completed`, `unavailable` or `error`),
  `score`, `level`, `advisories`, `metrics`, `evidence`, a `source` block naming the episode revision and reader, and a `diagnostic` when not
  completed. Descriptors are discoverable without opening an episode and include a plain-language
  `score_interpretation`.
- **A profile supplies thresholds and configuration** (configured rates, minimum rate thresholds, budgets, required streams, and
  the must-have minimum level of any criterion). Its identifier is part of every result and its digest is part of every cache key.

### Calibration results (proposed)

EgoCap does not currently save a consolidated calibration result linked to each recording session. Individual calibration tools produce fit measurements, and a session can already contain copies of calibration files. The proposal is to save one `calibration_results.json` per calibration run and retain its immutable identifier in each session that uses it. Record the following items for the components calibrated in that run.

| Item | Contents |
| --- | --- |
| Identity and installation | Calibration run ID, camera role and identity, calibrated image dimensions, installation time, and identifiers of the installed lens, headset, wrist and glove calibration files as applicable. Record the active files' identifiers with the session so a criterion can compare the two. |
| Board observations and image coverage | Counts of views used, skipped and removed as outliers, plus the fraction of image grid cells covered by board corners in the retained views (0-1). |
| Intrinsic fit | Reprojection RMS in pixels and the camera model used for the fit. |
| Extrinsic fit | Selected solver, board-position spread in metres and mean pose-fit reprojection RMS in pixels. |
| Sweep motion and tracking | Head-turn spread along three principal axes in degrees. Link the timestamped head poses from the calibration take so a criterion can measure translation span, frozen poses and jumps. |
| Installation decision and rectification | Component grades, the rule used for installation and the resulting decision. Reference the rectification plan and the per-stream state recording which remap was applied. |

A criterion that reads this artifact is unavailable for a session that cannot be tied to its calibration, because a later install can change the station files.

## 3. Gates and their gate rules

A gate pins its member criteria and versions, its gate rule and gate rule version, its applicability rules and its minimum
coverage. The toolkit runs each member once and hands the member results, and only those, to the gate rule. The report
keeps every member result and adds the gate and gate rule versions, a composite score, a readiness verdict, coverage and an
explanation.

Rules shared by all gate rules, applied through one readiness rule: the verdict is `Incomplete` when a member could not
be assessed, even if another member is at level 0 (the level-0 members stay listed so a caller can reject at once);
else `Not Ready` when a member is at level 0; else `Ready` when every member is at its top level, otherwise
`Partial`. Members below a profile must-have minimum are listed as unmet whatever the verdict. Missing required coverage gives a null composite that names the missing evidence; optional findings
are reported as advisories; a gate that does not apply to an episode returns a null composite with the reason.
Changing membership, scoring, coverage or thresholds changes a version, and the versions travel with the report so
comparisons use equivalent conditions.

| Gate and gate rule | Question | Composite and report |
| --- | --- | --- |
| `device_setup` · `device_setup_gate_rule` | Are the configured cameras and outputs present with the expected geometry? | Combine required-role presence, geometry and output criteria. Identify each missing role or mismatched output. |
| `calibration` · `calibration_gate_rule` | Is the calibration usable for the active devices and geometry? | The lowest grade among the applicable calibration components. Ordinary takes use the binding and alignment criteria; a take linked to a calibration sweep also uses the sweep and fit criteria and the recorded install criteria. Names the limiting fit metric. |
| `lighting` · `lighting_gate_rule` | Is the task detail visible in every required view? | The fraction of assessable required task time with usable visibility. Overlapping defect intervals are merged so each moment counts once, and a profile may credit an alternate view. Cites the limiting camera, region and interval; flicker and drift advisories stay visible. Example: glare and clipping covering the same 0.4 s of a 2 s grasp in the only required view score 0.80; if contact must stay visible in that interval the verdict is `Not Ready`. |
| `timing` · `timing_gate_rule` | Do the required streams meet their delivery and synchronization budgets? | **Implemented for whole-episode members:** the lower of the member scores, a camera below the minimum rate threshold makes the gate `Not Ready`, timestamp findings are advisories, and unavailable members give an `Incomplete` verdict and a null composite with reasons. **Proposed for interval-based members:** affected time divided by assessable coverage, with coincident violations counted once; names the limiting stream or pair, measurement point, units and window. |
| `tracking` · `tracking_gate_rule` | Is every required body or hand supplying usable movement data? | For each required role, the usable-time fraction after removing the union of confirmed invalid intervals; the composite is the weakest required role. Names the affected side and interval. |
| `task_execution` · `task_execution_gate_rule` | Are the hands visible during the assessed manipulation interval? | Return the hand-visibility score and its interval coverage. The task and optional task details identify the activity. |
| `recording_integrity` · `recording_integrity_gate_rule` | Can the saved take be read and used as configured? | A gate on the required artifacts being present and readable, then, for readable episodes, the fraction of applicable consistency requirements met. Names the failing artifact, field or interval. |

## 4. Benchmark criteria

**Human-1M delivery checks.** The sections below group proposed criteria by gate. Tracking measures hand
availability and geometry. Task execution reports reference-view masks alongside independent interaction
visibility. Timing measures playback cadence separately from acquisition. Recording integrity checks the
stored segments and labels. A matching frame count alone cannot establish physical synchronization.

Evaluate each required hand or view separately and report its coverage. A missing required measurement
makes the criterion unavailable. Advisory criteria appear in the report outside the gate composite and
readiness decision. The implemented timing gate retains the two members listed in section 1.

**Proposed recording format.** The baseline is the public Human-1M format built on LeRobot v3.0. It describes delivered episode and frame identities, frame timestamps, camera video and poses, hand joints, per-hand presence and confidence, and task annotations. The per-hand presence flag is a scalar; locating a hand or object within an image requires spatial evidence. [NVIDIA Human-1M field reference](https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K/blob/main/SCHEMA.md)

For this benchmark we propose retaining original device observations alongside the Human-1M delivery, including capture and receipt times, producer sequence IDs, clock mappings, and links from delivered frames to source observations where available. This lets a criterion distinguish acquisition FPS from exported video FPS. Native sequence and timing criteria require recorder evidence. Delivered frame indices and video FPS describe the export. Some calibration criteria use the station’s calibration files or the calibration take when available.

Video-based criteria decode the saved video and analyse frames at their presentation timestamps; EgoCap saves no per-frame lighting scores or hand-presence labels. Each such row says what is measured, what is inferred from the video and by which named, versioned method, and what comes from the profile. Criteria marked as reading `calibration_results.json` use the artifact defined in section 2.

Each criterion can be called on its own, and one call covers all applicable devices, stream pairs and labelled windows
in the episode. Qualitative criteria publish a versioned rubric, and their thresholds and anchors need validation on
representative episodes before release. Status is as of the revision under review.

### Device setup (`device_setup`)

| Criterion | What it assesses and returns&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Raw units&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Score | Reads as |
| --- | --- | --- | --- | --- |
| `source_presence` | Is the required role present? Return expected and observed device IDs. Unavailable if no device inventory is recorded. | role count | B(all required roles observed) | 1 means every required role was found |
| `camera_geometry_match` | Do dimensions, orientation and crop match the configured camera mode? Return expected and observed geometry. Reuse on decoded stored video. Unavailable if no configured mode or no decoded or declared geometry. | pixels, degrees | B(all required image dimensions, crops and orientations match) | 1 means the recorded geometry matches the mode |
| `camera_output_match` | Are the required outputs present in the selected mode? Return missing or mismatched outputs. Unavailable if no declared outputs or no recorded output list. | output count | B(all required outputs match their declarations) | 1 means the selected mode delivered every required output |

### Calibration (`calibration`)

| Criterion | What it assesses and returns&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Raw units&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Score | Reads as |
| --- | --- | --- | --- | --- |
| `lens_calibration_match` | Does the session lens calibration identify the assigned camera and match its image geometry? Reads `calibration_results.json`. Unavailable if no recorded binding or no camera identity. | camera IDs, pixels | B(all required lens bindings match camera and geometry) | 1 means each required lens calibration is applicable |
| `head_extrinsic_match` | Does the session head-camera calibration match the installed calibration for this take? Reads `calibration_results.json`. Unavailable if no recorded active transform or accepted transform. | transform IDs | B(active binding matches accepted transform) | 1 means the accepted head transform is active |
| `glove_profile_match` | Does the session contain the glove calibration pair for the selected operator? Reads `calibration_results.json`. Unavailable if session or operator pair unavailable. | file pair, side | B(both session files match the selected pair) | 1 means both sides match |
| `wrist_offset_match` | Does the session wrist calibration match the installed controller-to-glove offsets for each side? Reads `calibration_results.json`. Unavailable if no recorded wrist binding or assignment. | transform IDs, side | B(all required wrist bindings match) | 1 means each required wrist has the correct offset |
| `camera_pose_motion_alignment` | Does image motion follow tracked headset rotation? Return motion agreement and lag on eligible motion intervals for calibration review and trend analysis. Inferred from the video: image motion, from optical flow, compared with tracked headset rotation. Unavailable if no eligible motion interval or no image or pose evidence. | degrees, milliseconds | F(motion intervals meeting agreement and lag limits, eligible motion intervals) | Share of observed motion consistent with the tracked rotation |
| `calibration_install_currency` | Does the calibration used by the session match the install recorded for that time? Reads `calibration_results.json`. Unavailable if no matching ledger entry or session file. | install time, file identity | B(session file matches the applicable install) | 1 means the session used the recorded install |
| `board_detection` | Fraction of sweep views with usable board corners and number of accepted views. Reads `calibration_results.json`. Unavailable if no sweep observations or attempted/accepted view counts. | views, corner count | F(views with usable corners, attempted sweep views) | Share of sweep views usable for fitting |
| `corner_coverage` | Score spatial coverage of detected corners and report supported field of view, including the field-angle reach as a fraction of the model's end angle (profile defaults: 0.85 for the top level, 0.75 for acceptable). Reads `calibration_results.json`. Unavailable if no intrinsic coverage record. | covered-cell fraction | recorded corner_coverage | Share of intended calibration field sampled |
| `sweep_motion_range` | Compare translation and rotation span against minimum motion for the solve (profile defaults: head turn of at least 2 degrees about the main axis and at least 1 degree about a second axis, RMS). Reads `calibration_results.json`. Unavailable if no sweep pose evidence or corresponding setup report. | metres, degrees | B(all required translation and rotation spans meet minima) | 1 means the sweep supplies the required motion range |
| `sweep_tracking_loss` | Detect frozen translation during rotation and sudden pose jumps over the sweep (profile defaults: position following rotation by less than 0.002 m per degree over 2 s windows with a turn of at least 4 degrees is a freeze; a jump is at least 1 cm and at least 3 times the surrounding motion within 0.04 s; gaps over 0.25 s are ignored). Reads `calibration_results.json`. Unavailable if no sweep pose evidence or corresponding setup report. | events, metres, degrees | B(no rule-defined freeze or jump in eligible sweep) | 1 means the sweep passed tracking continuity criteria |
| `intrinsic_fit` | Grade intrinsic reprojection RMS in pixels against the camera-specific solve policy (profile defaults: below 0.5 px top level, below 1.0 px acceptable, otherwise bad; at least 10 views pinhole or 15 fisheye for the top level, 6 or 10 for acceptable). Reads `calibration_results.json`. Unavailable if no solver report or no grading policy. | pixels RMS | G(profile grade for reprojection RMS) | Normalized intrinsic fit grade |
| `extrinsic_fit` | Grade translation spread and PnP residuals against the headset hand-eye policy (profile defaults: board-position spread 5 mm top level and 10 mm acceptable; PnP RMS 1 px and 2 px; at least 15 views top level, 8 acceptable). Reads `calibration_results.json`. Unavailable if no solver report or no grading policy. | metres, pixels | G(profile grade for translation spread and PnP residual) | Normalized extrinsic fit grade |
| `calibration_install_grade` | Reproduce worst-component grade and install eligibility from saved solver metrics and profile. Reads `calibration_results.json`. Unavailable if no solver metrics or no profile. | component grades | min(normalized required solver grades) | Grade of the weakest installation component |
| `rectification_support` | Does the applied rectification agree with the plan and recorded image geometry (profile default: solve RMS below 0.5 px)? Reads `calibration_results.json`. Unavailable if no selected geometry or remap record. | pixels, area fraction, fallback flag | B(usable field and fallback status meet geometry policy) | 1 means the selected remap supports the required field |
| `intrinsic_view_diversity` | Do the retained intrinsic views span enough board tilt? Grade the tilt spread (profile defaults: 0.02 top level, 0.01 acceptable). Reads `calibration_results.json`. Unavailable if no tilt-spread record. | tilt spread | G(profile grade for tilt spread) | Normalized grade of view diversity |
| `focal_length_uncertainty` | Is the solved focal length well determined? Grade its relative uncertainty (profile defaults: 0.5% top level, 1% acceptable). Reads `calibration_results.json`. Unavailable if no uncertainty record. | percent | G(profile grade for relative focal-length uncertainty) | Normalized grade of focal-length certainty |
| `extrinsic_position_uncertainty` | Is the hand-eye translation well determined? Grade the position uncertainty (profile defaults: 5 mm top level, 10 mm acceptable). Reads `calibration_results.json`. Unavailable if no uncertainty record. | metres | G(profile grade for position uncertainty) | Normalized grade of extrinsic position certainty |
| `extrinsic_view_retention` | Share of extrinsic views kept after outlier removal (profile default: at most 0.25 dropped). Reads `calibration_results.json`. Unavailable if no view counts. | views | F(views retained, views attempted) at or above the profile limit | Share of views that fed the solve |
| `lens_solved_on_corrected_video` | Was the lens solved on video that was already rectified? A displacement between the solved and nominal lens below the profile limit (default: 4 px per 640 px of image width) flags it. Reads `calibration_results.json`. Unavailable if no displacement record. | pixels per 640 px | B(displacement meets the profile limit) | 1 means the solve was made on uncorrected video |
| `wrist_offset_fit` | Is the wrist-offset fit determined by the evidence? Level 0 when the fit sits on its translation bound (profile default 0.20 m), is ambiguous (a second answer at least 30 degrees away fits within 1.5 times the error), is unpinned (uncertainty of 1.0 m), or rests on fewer than 3 clicks; report the hold-out pixel error. Reads `calibration_results.json`. Unavailable if no fit record. | clicks, metres, degrees, pixels | B(off its bound, unambiguous, pinned and enough clicks) | 1 means the offset is pinned by the evidence |
| `camera_latency_measurement` | Is each camera's recorded-time lag, measured against a displayed time code, reliable enough to use? Only differences between cameras are usable. Profile defaults: at least 60 readings, stray readings at most 10%, readings covering at least half the display's refresh period, stated uncertainty at most 5 ms. Reads `calibration_results.json`. Unavailable if no latency measurement. | milliseconds, readings, fraction | B(all measurement-quality limits met) | 1 means the lag is verified; this supplies the verified capture meaning `capture_latency` requires |

### Lighting (`lighting`)

| Criterion | What it assesses and returns&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Raw units&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Score | Reads as |
| --- | --- | --- | --- | --- |
| `exposure_range` | Fraction of assessable windows within the camera’s usable brightness range. Return luma quantiles, luma encoding and exposure/gain when recorded. Measured: luma quantiles per window. Input: usable luma bounds from the camera's declared range and the profile. Unavailable if no decoded pixels. | normalized luma, window count | F(windows within usable luma bounds, assessed windows) | Share of observations with usable exposure |
| `shadow_detail` | How much task detail survives in the darkest regions? Return near-black area fraction, local contrast and affected regions. Measured: near-black area fraction and local contrast. Inferred from the video: the task region (hand, object or work surface), located by a named, versioned localizer so a lamp outside the task area does not lower the grade. Unavailable if no decoded pixels or no task region. | near-black area fraction, local contrast | G(task detail visibility in darkest required region) | How much required shadow detail remains discernible |
| `highlight_glare` | How much required detail remains visible through clipped highlights or glare? Apply the visibility rubric and return clipped-area overlap and intervals. Measured: clipped-pixel fraction and its overlap with the task region. Inferred from the video: the task region, by a named, versioned localizer. Unavailable if no decoded pixels or no task region. | clipped area fraction, visibility grade | G(required detail visibility in glare) | 1 means clear detail, 0.5 intermittent obscuration, 0 unjudgeable |
| `backlight_visibility` | Is the subject recognizable against a bright background? Return subject/background contrast and silhouette assessment. Measured: subject and background luma contrast. Inferred from the video: the subject region, by a named, versioned localizer. Unavailable if no decoded pixels or no subject region. | subject/background luma ratio, visibility grade | G(subject visibility against background) | How clearly the required subject can be judged |
| `illumination_uniformity` | Are all required work regions usable at once? Return brightness spread and the worst affected region. Measured: luma in each required region. Inferred from the video: the required work regions (a configured region for a fixed view, otherwise detected and tracked). Unavailable if no decoded pixels or no required regions. | normalized regional luma spread | F(windows with all required regions usable, assessed windows) | Share of windows adequately lit across the workspace |
| `lighting_flicker` | Is brightness stable over short windows? Return temporal modulation over comparable scene regions and its duration. Measured: short-period luma modulation. Inferred from the video: a comparable region tracked across frames, excluding scene cuts, occlusion and large camera movement. Unavailable if no decoded pixels or no comparable regions. | relative luma modulation, seconds | F(stable comparable windows, comparable windows) | Share of observations within the flicker budget |
| `brightness_drift` | Does exposure remain usable as lighting changes during a take? Return change from baseline and duration outside limits. Measured: luma change from a baseline. Inferred from the video: a comparable region tracked across frames. Unavailable if no decoded pixels. | relative luma change, seconds | F(assessed time within baseline drift budget, assessed time) | Share of observed time with acceptable drift |
| `image_sharpness` | Is stationary task detail resolved? Return texture-qualified sharpness and sustained blur intervals. Measured: edge sharpness. Inferred from the video: stationary windows (from optical flow) and textured patches that can establish blur. Unavailable if no decoded pixels or no texture-qualified stationary window. | profile-defined sharpness units, seconds | F(sharp eligible stationary windows, texture-qualified stationary windows) | Share of eligible stationary observations resolving detail |
| `motion_blur` | Is detail resolved during representative motion? Return motion-conditioned blur and affected intervals. Measured: edge spread during motion. Inferred from the video: moving windows, from optical flow. Unavailable if no decoded pixels or no eligible moving window. | blur extent in pixels, seconds | F(eligible moving windows within blur budget, eligible moving windows) | Share of motion observations retaining detail |
| `view_obstruction` | Is the required view usable, including covered-lens and camera-pointed-at-light cases? Return visible coverage and the observed symptom. Measured: visible coverage. Inferred from the video: the required view region, by a named, versioned localizer. Report sustained black, saturated or near-uniform images as symptoms requiring review. Unavailable if no decoded pixels. | visible area fraction, seconds | F(time required view is usable, assessed required-view time) | Share of assessed time with an unobstructed task view |

### Timing (`timing`)

| Criterion | What it assesses and returns&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Raw units&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Score | Reads as |
| --- | --- | --- | --- | --- |
| `stream_freshness` | Fraction of expected observation time with fresh samples. Distinguish never started, disconnected and stalled when evidence permits. Unavailable if no per-sample age or receipt evidence. | sample age in milliseconds, seconds | F(time within freshness budget, expected observation time) | Share of expected time supplied by fresh samples |
| `sample_rate` | Whole-take cadence advisory across applicable devices. Compare whole-take mean FPS to configured FPS. Flag absolute relative deviation strictly above the configured limit (default 10%), so a device exactly at the limit passes, as a camera exactly at the minimum rate threshold does. Return rates, deviations and affected devices. Unavailable if no timestamps or no configured rate. | Hz, percent deviation | F(devices passing whole-take deviation rule, assessed devices) | Share of devices meeting configured cadence tolerance |
| `dropped_frames` | Fraction of expected camera frames retained. Return confirmed and estimated losses separately, including worst burst and interval. Unavailable if no timestamps or no configured rate (estimate), or no sequence counters (confirmed). | frame count | F(retained frames, expected frames) | Share of expected frames retained on the stated evidence basis |
| `sample_continuity` | Fraction of expected non-video sample IDs delivered once in order. Return missing, duplicate and reordered IDs across reset-aware segments, where the recorded continuity breaks of a source (a restart inside the episode) start a new segment. Unavailable if no sample sequence identifiers. | sample IDs, count | F(expected IDs delivered once in order, expected IDs) | Share of expected sample IDs delivered correctly |
| `sample_gap` | Fraction of adjacent intervals within the source’s gap budget (profile default for tracking sources: a gap of at least 1.0 s fails). Return longest gap and its location. Unavailable if no timestamps or no gap budget. | milliseconds | F(adjacent intervals within gap budget, assessed adjacent intervals) | Share of intervals free of excessive gaps |
| `timing_jitter` | Fraction of intervals within the cadence jitter budget at the selected stage. Return interval-deviation quantiles in milliseconds. Label the timing basis and report playback deviation from the declared grid when a fixed cadence is required. Unavailable if no timestamps or no configured rate. | milliseconds | F(intervals within deviation budget, assessed intervals) | Share of intervals meeting cadence stability limits |
| `video_presentation_continuity` | For each required view, compare successive presentation timestamps in the episode segment with the playback interval budget. Report duplicate times, gaps and the worst interval. Use a fixed grid only when the profile requires one. Missing timestamps leave playback timing unavailable. | milliseconds, interval count | min(F(advancing intervals within budget, assessed intervals)) across views | Weakest playback continuity across required views |
| `timestamp_integrity` | Fraction of delivered observation rows with present, advancing timestamps (scope: delivered observation time, not acquisition). Return missing, repeated and reversed counts. Unavailable if no delivered stream has timestamps. Acquisition timing is assessed by separate checks that need original source evidence. | sample count, seconds | F(rows with valid advancing timestamps, assessed rows) | Share of delivered rows with clean delivered timing |
| `clock_mapping_health` | Fraction of time a source has a verified mapping into the session clock. Report mapping discontinuities, offset changes and uncertainty over the retained history; a mapping is verified when its uncertainty is within the budget (default 5 ms, a policy choice and a profile field) and no discontinuity or in-episode source restart is recorded. Reads the per-source clock-mapping history and continuity record. Unavailable if no verified clock-mapping record. | seconds, uncertainty in milliseconds | F(time with verified clock mapping, assessed mapping time) | Share of time mapped reliably into the session clock |
| `timestamp_sync` | Fraction of eligible paired samples within the skew budget. Return offset, skew distribution and unmatched coverage. Unavailable if no independently comparable timestamps or no defined pairing. | milliseconds, pair count | F(pairs within skew budget, eligible pairs) | Share of paired samples whose recorded timestamps meet the skew budget |
| `capture_latency` | Fraction of samples within capture-to-receipt delay budget. Return median and p95 delay from verified timestamps; capture time is verified only when the source's recorded timing evidence marks it qualified, and an unqualified source, such as a tracking source with no configured device-to-host latency, is unassessed. Unavailable if no verified capture meaning or no comparable capture and receipt timestamps. | milliseconds | F(delays within budget, samples with verified capture and receipt times) | Share of comparable samples delivered on time |
| `stream_overlap` | Common valid time divided by combined time span for the required streams. Return intersection, union and uncovered intervals. Unavailable if a required stream is missing or its time basis cannot be compared. | seconds | F(duration of required-stream intersection, duration of required-stream union) | Share of covered time common to all required streams |
| `camera_frame_count_parity` | Compare recorded frame counts across cameras only when the rig enables this legacy rule. Unavailable if rule not enabled, or no frame counts. | frames per camera | B(configured legacy camera-count comparison passes) | 1 means the enabled count-parity rule passed |
| `minimum_camera_rate` | Apply the minimum rate threshold. For each applicable camera, divide the number of timestamp intervals by the span of its own timestamps. Score the lowest measured/configured FPS ratio, capped at 1. Level 0 below the minimum rate threshold (default 0.86 of the configured rate), else level 2. Return per-camera rates, targets and configuration provenance. Unavailable if no camera has both timestamps and a configured rate. | Hz, measured/configured ratio | min(1, lowest assessed camera ratio) | 0.95 means the slowest assessed camera reached 95% of target |
| `camera_take_coverage` | Did each camera record enough frames for the whole take? Take length is the longest span of any source, never a difference of timestamps across sources. Frames needed are `minimum rate threshold x (configured rate x take length - 3)`, a 3-frame allowance for start and end. Level 0 when recorded frames are below the frames needed (0.01 frame tolerance), else level 2. Counts frames, not edges, so a camera that ran at its rate but started late fails here although `minimum_camera_rate`, which measures a camera over its own span, passes it. Unavailable if the take holds fewer than 13 configured intervals or no configured rate. | frame count, seconds | min(1, lowest recorded / needed frames over assessed cameras) | 0.95 means the worst camera recorded 95% of the frames needed |
| `sustained_rate_loss` | Apply the sustained-drop rule on each stream’s own timestamps. The rule counts both endpoints in complete 1 s windows stepped by 0.25 s and flags counts strictly below 60% of expected. Report assessed coverage, violations and the worst window. Unavailable if no timestamps, no configured rate, or no complete window. | frames per window, Hz | F(windows meeting the minimum frame count, eligible stream-windows) | Share of windows free of sustained rate loss |
| `burst_loss` | Return the worst window of cadence-estimated drops (`round(gap / period) - 1` per gap) and compare it with the configured burst limit (profile default: more than 6 in any 2.0 s window). Unavailable if no timestamps or no configured rate or burst limit. | estimated frame count per window | B(worst window passes configured burst limit) | 1 means no assessed burst triggered the loss rule |

### Tracking (`tracking`)

| Criterion | What it assesses and returns&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Raw units&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Score | Reads as |
| --- | --- | --- | --- | --- |
| `tracking_validity` | Fraction of samples with usable pose/joint validity for the chosen body or side. Return invalid counts and missing flags; for a hand, also count the ticks the recorder skipped for lack of a usable glove sample, by reason (wrist invalid, non-finite, malformed), from its skip log. For delivered hands, report confidence inconsistent with joint geometry and non-unit quaternions. Keep visibility masks separate. Unavailable if no validity flags or pose rows. | sample count | F(rows with required valid poses or joints, assessed rows) | Share of observations usable for tracking |
| `hand_tracking_coverage` | For each required hand, count frames with positive tracking confidence. Report the confidence distribution, longest untracked run and simultaneous coverage when both hands are required. Count measured zero as untracked. Missing confidence is never counted as tracked or untracked: if any required hand lacks confidence on any frame, the criterion is unavailable, and the coverage over frames with known confidence and the missing extent are reported separately. | frames, seconds | min(F(tracked frames, frames with known confidence)) across required hands, only when confidence is present on every frame | Lowest tracking coverage across required hands |
| `hand_bone_consistency` | Compare each bone length with its median over tracked frames for that hand. Normalize absolute deviations by median distance from the wrist to the base of the middle finger. Report the worst bone and affected intervals. Require sufficient baseline samples and positive scale. | metres, relative deviation | min(F(frames within all bone tolerances, eligible frames)) across required hands | Share of tracked frames with consistent bone lengths on the weakest side |
| `hand_joint_limits` | Compute joint angles from tracked finger segments using the profile’s skeleton and angle conventions. Report the worst joint, excess angle and affected frames. Count degenerate segments separately under hand scale. | degrees, frames | min(F(frames within all required angle limits, measurable frames)) across required hands | Share of measurable poses within the configured range on the weakest side |
| `hand_scale_plausibility` | Check the distance from the wrist to the base of the middle finger against the profile’s range in metres and flag collapsed bones. Include zero-length bones on tracked frames. Report distances and affected sides for unit or skeleton review. | metres, frames | min(F(frames within range without collapsed bones, tracked frames)) across required hands | Share of tracked frames with plausible hand scale on the weakest side |
| `pose_freeze` | Compare translation in metres and angular change in radians against separate profile tolerances over a minimum hold time. Normalize valid rotations and treat opposite quaternion signs as equivalent. Report startup holds, the longest run and the fraction matching the first pose. A hold is a candidate; it becomes a confirmed freeze only with independent evidence that motion was expected over the same interval (for example, motion in the paired camera image or in another tracked source). A hold without that evidence is reported but not counted, so a hand that is genuinely still is not penalized. | seconds, repeated-row count | F(time outside confirmed freezes, assessed time) | Share of observation time free of sustained freezes |
| `pose_jump` | Fraction of transitions within plausible translation and rotation limits. Return jump sizes, timestamps and reference-frame changes. Unavailable if no pose stream or no plausibility limits. | metres, degrees | F(transitions within both motion limits, comparable transitions) | Share of pose transitions physically plausible under the profile |
| `hand_liveness` | Apply the per-side missing-field, minimum-row and whole-take freeze rule. Unavailable if no per-side hand stream for a required side. | row count, distinct pose count | B(all required sides pass field, row and freeze rules) | 1 means every required hand passed the liveness policy |
| `dead_stream_signature` | Score near-zero variance or fraction identical to the first pose. Report identity freeze separately, and count frames in which every joint is the identity (tolerance 1e-6). Profile defaults: mean per-element standard deviation below 1e-6, or at least 95% of rows equal to the first. Localize intermittent dead intervals using the same signatures over profile windows. Unavailable if no pose stream. | position variance in m², identical-row fraction | B(no assessed required stream triggers the configured signature) | 1 means no enabled dead-stream signature was detected |
| `zero_pose_rows` | Fraction of rows in which any 4x4 pose block has every element below 1e-4 in magnitude, which a real pose cannot produce (its bottom row holds a 1). Catches an invalid-data signature in a stream that also varies, which `dead_stream_signature` misses. Unavailable if no pose stream. | row count | F(rows with no zeroed pose block, assessed rows) | Share of rows holding real poses |
| `hand_joint_order` | Report how often each finger’s joints lie successively farther from the wrist. A curled finger can violate this pattern with correct joint ordering. Keep this diagnostic advisory pending validation on grasping tasks. | frame fraction | min(F(frames following the pattern, eligible frames)) across required hands | Lowest observed share of outward finger configurations |

### Task execution (`task_execution`)

| Criterion | What it assesses and returns&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Raw units&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Score | Reads as |
| --- | --- | --- | --- | --- |
| `hand_visibility` | Fraction of manipulation time with the required hand or interaction visible in the required views. Include absent and occluded intervals in the denominator. Inferred from the video: whether each required hand is present in each view (a named, versioned hand detector and tracker; ambiguous detections count as unknown coverage) and the manipulation interval, taken from hand motion and contact. EgoCap joint validity is tracking state, not image visibility. Unavailable if no manipulation interval or no visibility evidence. | seconds | F(manipulation time with required visibility, assessed manipulation time) | Share of manipulation time in which the required interaction is visible |
| `hand_visibility_coverage` | Summarize recorded visibility masks for the reference view. Report each hand, simultaneous visibility and visible but untracked frames where confidence is available. Require known masks for every required hand on a scored frame. Advisory only. | frames | F(frames with all required hands marked visible, frames with known required masks) | Share of labelled frames showing the required hands in the reference view |

### Recording integrity (`recording_integrity`)

| Criterion | What it assesses and returns&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Raw units&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Score | Reads as |
| --- | --- | --- | --- | --- |
| `episode_duration` | Does saved duration fall within the recording profile (profile default: 1.0 s to 600 s)? Return seconds and applicable bounds. Unavailable if no recording-profile bounds. | seconds | B(duration meets configured recording bounds) | 1 means the take has an accepted duration |
| `recording_schema` | Fraction of required streams and fields present with expected types, including raw and calibrated data. Return missing or malformed paths. For Human-1M, verify feature shapes, units and availability declarations. Unavailable if no schema declaration. | stream and field count | F(required entries present with correct types, required entries) | Share of the required schema satisfied |
| `sample_readability` | Fraction of required stored samples that can be read or decoded. Return unreadable chunks, frames and intervals. In full-decode mode, identify each damaged view and frame range. Unavailable if no declared set of required samples. | sample or frame count | F(readable required samples, expected required samples) | Share of required samples successfully read or decoded |
| `array_length_consistency` | Do all arrays of one source have the same length? Return the sources and arrays that differ. Unavailable if no source has more than one array. | source count | B(every source has equal-length arrays) | 1 means the arrays of each source line up row for row |
| `numeric_values_finite` | Is every value of every float field finite? Return the first offending source, field and row. Any non-finite value is level 0. Unavailable if no float field is readable. | value count | B(no non-finite value in any assessed field) | 1 means every stored float is a number |
| `video_timestamp_parity` | Compare the presented frame count of each required episode segment with its observation row count. Count only frames inside that view’s interval, including when episodes share a file. Report both counts per view. | frames per camera | B(every camera's frame count equals its row count) | 1 means every required segment has the expected frame count |
| `video_freeze` | Identify sustained runs of identical or near-identical decoded images per view. Report the longest run, affected intervals and repeated duration using presentation times. Pin the comparison method, tolerance and minimum duration in the profile. Advisory only because a scene may be still. | seconds | min(F(time outside repeated runs, assessed playback time)) across required views | Share of playback free of prolonged repetition in the most affected view |
| `video_segment_integrity` | Check each view’s half-open episode interval against media bounds and other episodes sharing that file. Require positive duration, no overlap and unambiguous boundaries in presentation order. Leave frame counts to `video_timestamp_parity`. Report the file, view and conflicting bounds. | seconds, frames | B(all required segments have valid, unambiguous bounds) | 1 means each segment lies within the file and is isolated from its neighbors |
| `annotation_integrity` | Check task references and agreement with the declared annotation tier. For timed subtasks, verify ordered gap-free coverage without overlaps and compare each row with the occurrence containing its timestamp. Report occurrences with no rows as advisories, preserving repeated labels. | occurrences, rows | B(all applicable references, intervals and row assignments agree) | 1 means the labels are structurally consistent |
| `manifest_consistency` | Do the rows on disk equal the counts the recording manifest sealed, and does the episode match the identity in its manifest? Detects data truncated after sealing. Check global row bounds, file locators and dictionary references against the delivery metadata. Unavailable if the layout has no manifest. | row count | B(all sealed counts, identities, bounds and references agree) | 1 means the stored data is what the recorder sealed |

## 5. The implemented timing criteria in detail

**`timestamp_integrity` 4.0.** Reads the delivered observation timestamps in delivered order (scope: delivered
observation time, not acquisition time; the evidence gives each stream's basis). A row is a defect if it is non-finite, equals the
previous finite timestamp, or is earlier than it. Score `1 - defect_rows / rows`, pooled over streams that have rows.
Level 2 whenever the criterion completes: defects lower the score and are listed as an advisory, never as a lower
level. Unavailable (null score and level) when no stream has timestamps.


**`minimum_camera_rate` 4.0.** An acquisition check: it needs each camera's timing summary (samples recorded, first and last capture time) and a profile rate,
and is unavailable, with coverage, for a delivery that carries neither (delivered rows, playback times and nominal
frame rates are not substituted). For each declared camera with a qualified summary, the measured rate is
`(n - 1) / (last - first)` for the `n` samples the camera produced, so a camera that starts late is measured over its
own span. With fewer than two samples, or a non-positive span, the measured rate is 0; a camera whose capture times
are not qualified is unassessed with the summary's reason. The ratio is the
measured rate divided by the camera's configured rate, and the score is the lowest ratio, capped at 1. The level is
0 when any camera's measured rate is **strictly below** the minimum rate threshold times its configured rate (default
0.86), otherwise 2, so a camera exactly at the threshold is level 2. Camera names and configured rates come from the profile only; a camera without a configured rate is unassessed, and so is
a declared camera with no qualified summary. If no camera can be assessed the result is unavailable, with coverage.
Evidence lists each camera's measured and configured rate, ratio, interval count and span, the scope (acquisition),
and the profile source of the camera list, the target and the threshold.

**`timing` gate 5.0.** Composite is the lower of the two member scores. Verdict: `Incomplete` if a member is
unavailable or errored, or a required stream or camera cannot be assessed, even when the other member is at level 0
(`failed_criteria` still lists it, so a station can reject at once); else `Not Ready` if a member is at level 0;
else `Ready`. Members below a profile must-have minimum are listed in `must_have_unmet`. When a member is unavailable the composite is null and
`coverage.missing_evidence` lists why. The result names the limiting member and camera.

Worked example (synthetic): a camera configured at 60 Hz with timestamps spanning 5 s, and a minimum rate threshold of 0.86 (51.6 Hz).

| Timestamps | Measured rate | Ratio | Level |
| --- | --- | --- | --- |
| 258 | 51.4 Hz | 0.8567 | 0 |
| 259 | 51.6 Hz | 0.8600 | 2 (exactly at the threshold) |
| 260 | 51.8 Hz | 0.8633 | 2 |

## 6. Proposed public reference dataset

A small, versioned dataset that an independent team can run through the public toolkit and batch command line and
compare with expected results. It starts with the two implemented timing criteria and grows with the gates. **None of
it exists yet.**

### 6.1 Contents

All identifiers below are invented. Numbers are synthetic, built so each expectation can be computed by hand.
Cameras are named `cam-a` and `cam-b` and declared by the profile `benchmark-example/v1`, with a configured rate
for each camera unless noted.

| Fixture ID | Construction | Expected outcome |
| --- | --- | --- |
| `syn-rate-healthy-30-60` | Two cameras at 30 Hz and 60 Hz with matching configured rates | Both ratio 1; criterion score 1, level 2; gate `Ready`, composite 1 |
| `syn-rate-late-start` | One camera starts 2.5 s after the other and then runs at its configured rate | Measured over its own span: ratio 1, level 2 |
| `syn-threshold-258`, `syn-threshold-259`, `syn-threshold-260` | 60 Hz target, minimum rate threshold 0.86, 258, 259 and 260 timestamps over exactly 5 s, plus a healthy second camera | 51.4 Hz level 0; 51.6 Hz level 2; 51.8 Hz level 2; the slowest camera sets the score |
| `syn-ts-repeat`, `syn-ts-reverse`, `syn-ts-nonfinite` | A clean episode with one known repeated, one reversed (two adjacent rows swapped) or one interior non-finite timestamp; stream and row index labelled | Integrity level 2 with exactly one defect of the labelled kind and one advisory; camera criterion level 2 with ratio 1 (the non-finite row still counts as a row in the rate); gate `Ready` with the advisory |
| `syn-ts-nonfinite-endpoint` | The first or last timestamp of a camera is non-finite | Camera unassessed (its rate is not defined); integrity level 2 with an advisory; gate `Incomplete` with a null composite naming the camera |
| `syn-ts-combined` | One repeated timestamp plus a camera with 258 timestamps over 5 s at a 60 Hz target (below the 0.86 threshold) | Gate `Not Ready`; composite is the lower score; both findings reported |
| `syn-single-timestamp`, `syn-zero-span` | A camera with one timestamp; a camera whose timestamps all coincide | Measured rate 0, ratio 0, camera criterion level 0, gate `Not Ready`; in the zero-span case integrity also adds an advisory (every row after the first is a repeat) |
| `syn-no-rate` | No configured rate for a required camera | Camera unassessed with a reason; gate `Incomplete` (null composite) naming it |
| `syn-camera-absent` | A required camera named by the profile is not in the episode | Camera unassessed; gate `Incomplete` |
| `syn-receive-only` | Streams carry only receive timestamps | Integrity completes, evidence names the receive field |

**Equivalent layouts.** For each saved-episode layout the toolkit supports, the same observations and effective settings
are encoded in that layout (`syn-layout-<name>-...`); measurements, scores and verdicts must be equivalent across them.
**Representative takes.** A few short real recordings per layout (`take-<layout>-<n>`) are included only if they pass
the release rules in section 6.3; their timing variation is kept, and expected results come from the toolkit with the
numbers independently recomputed.

**Paired examples for future gates.** Each pair changes one observable condition, with independent annotations,
measurements or controlled construction establishing the expected outcome, and reviewer disagreements recorded for
qualitative grades:

- Lighting: the same action with usable light, with a shadow hiding the hand, and with glare clipping the work
  surface; the view, task region, time interval and rubric anchor are labelled.
- Tracking: genuine stillness paired with a frozen pose stream during independently observed motion.
- Hand geometry and coverage — a valid closed fist, then separate variants with a stretched finger bone,
  a collapsed hand, an out-of-range joint, zero confidence or a missing visibility mask.
- Playback — a static scene and a moving scene with repeated images, plus a separate clip with a timing gap.
- Recording integrity — adjacent episodes sharing a video, then overlapping bounds or a row assigned to
  the wrong occurrence of a repeated subtask.
- Calibration: a session lens file paired with the wrong camera role.

### 6.2 Layout, labels and manifest (proposed)

```
timing-reference-v0/
  MANIFEST.json
  LICENSES/                     license texts, unmodified
  profiles/timing-example.json  the profile used for the expected results
  fixtures/<fixture-id>/        one saved episode per directory, in its layout
  expected/<fixture-id>.json    expected timing-gate result, plus member results
  labels/<fixture-id>.json      what was constructed: defect kind, stream, row index, interval
```

`MANIFEST.json` lists, per fixture: the invented ID, the layout, the SHA-256 of every file, the data license, a
provenance statement (synthetic generator and parameters, or the release record of a recorded take), and the effective
profile. It also pins the reader, criterion, gate and gate rule versions and the result schema version the expectations were
produced with.

```json
{
  "dataset": "timing-reference-v0",
  "pins": {
    "reader": "human1m-3",
    "criteria": {"timestamp_integrity": "4.0", "minimum_camera_rate": "4.0"},
    "gate": {"id": "timing", "version": "5.0", "gate_rule": "timing_gate_rule 5.0"},
    "result_schema_version": 4
  },
  "fixtures": [
    {
      "id": "syn-threshold-259",
      "layout": "human1m",
      "license": "CC-BY-4.0",
      "provenance": "synthetic: 259 timestamps over 5 s, 60 Hz target, minimum rate threshold 0.86",
      "profile": "profiles/timing-example.json",
      "files": [{"path": "fixtures/syn-threshold-259/...", "sha256": "<64 hex digits>"}]
    }
  ]
}
```

**Licenses (proposed).** Generators and scripts under Apache-2.0; fixture data, labels and expected results under
CC-BY-4.0; a recorded take only with the contributor's written permission to redistribute and its own license entry.
This needs the repository's licensing review before release.

### 6.3 Release rules for recorded takes

Recorded takes must be redistributable and safe to publish. Timing fixtures need only timestamps and the
configuration, so media is replaced by placeholders or omitted. Before release, inspect **file names and all embedded
metadata** (episode attributes, sidecar files, configuration, calibration and device records) for personal names,
hostnames, absolute paths, serial numbers and other identifiers; replace them with invented ones and record the scrub
transform. The manifest hashes the released bytes, not the originals. Confirm that consent covers redistribution.

### 6.4 Expected results and comparison

Each `expected/<fixture-id>.json` holds the full gate result: per-criterion measurements with units, scores, levels,
advisories, coverage, and the gate composite, verdict, failed criteria and limiting item. An excerpt for `syn-threshold-259`:

```json
{
  "episode_id": "syn-threshold-259",
  "gate": {"id": "timing", "version": "5.0"},
  "profile": "benchmark-example/v1",
  "profile_digest": "3f9a1c5d7b20",
  "status": "completed",
  "verdict": "Ready",
  "failed_criteria": [],
  "composite_score": 0.86,
  "limiting": {"criterion": "minimum_camera_rate", "stream": "cam-a",
               "measured_hz": 51.6, "configured_hz": 60.0}
}
```

Comparison rules (proposed): the following must match exactly: `status`, `verdict`, criterion and gate identifiers and
versions, counts (rows, defects, cameras assessed, intervals), which streams are assessed or unassessed, and the
limiting item. Floating-point values compare with an absolute tolerance of 1e-9 for scores and ratios and 1e-6 Hz for
measured rates; fixtures at a threshold are built so the comparison is exact in IEEE double precision, and that is
verified on two platforms before release. Reason texts are exact for the pinned version and informative across
versions. Source revision hashes and file paths are not compared.

### 6.5 Reproduction (proposed invocation)

The batch command exists today; the fixtures and the `compare` step do not.

```
python -m data_quality_toolkit.batch_processing run <dataset-root>/fixtures \
    --process timing --profile <dataset-root>/profiles/timing-example.json \
    --work-dir <work-dir> --run-id reference
python -m data_quality_toolkit.benchmark compare <work-dir> <dataset-root>/expected   # proposed, not implemented
```

A release is reproducible when a second installation runs the published command on the published files and matches the
expected results under the rules above. Expected results are reviewed independently of the code that produced them.
