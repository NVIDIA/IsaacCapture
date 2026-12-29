<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Hand checker

Decides whether a hand or glove integration works, from one MCAP recording of the
prescribed hand script and its label sidecar. It reads the `core.HandPoseRecord` channels
of both hands, runs its checks over them and returns one verdict.

Recording the take is [`../README.md`](../README.md). This page is the reference for
the checker itself.

| Verdict | Exit status | Meaning |
|---|---|---|
| `pass` | 0 | Nothing in the recording argues against the integration. |
| `fail` | 1 | A failure attributable to the device or its plugin. |
| `retake` | 2 | The capture is unusable because of how it was performed — a step was not held. The device is not implicated. |
| `insufficient_data` | 3 | The recording cannot answer the question: too short, no hand channel, or a required check could not answer. |
| — | 4 | The check could not run: a usage error, an unknown `--check` name, or the recording or its labels cannot be read. One line on stderr says which. Nothing is concluded about the device. |

`fail` and `retake` are kept apart on purpose: a performer who did not press the palms
together has not shown that the glove is broken.

The checker imports no `isaaccapture` package. It needs only `mcap` and `flatbuffers`
and the FlatBuffers schema text under `src/core/schema/fbs/`.

## Set up

```bash
cd src/python/isaaccapture/cts/hand/checker
./setup_env.sh
```

Needs `uv`, `curl` and `unzip` on a Linux or macOS host. The script builds `.venv`,
fetches **flatc v24.3.25** into `toolchain/`, generates the Python bindings into
`generated/`, and verifies that the `.bfbs` it produces is byte-identical to
`src/core/schema/golden/hand.bfbs` — the schema bytes a real recording embeds. It is
idempotent and writes nothing outside this directory.

## Run the checks

```bash
.venv/bin/python -m hand_cts.cli ~/isaaccapture-cts/<take>/<take>-hand.mcap
```

Open the original `.mcap`, with its labels beside it. The checker looks for
`<recording>.labels.json` at the path as you wrote it, so a lone copy, or a symlink
with no labels beside it, hides them: the window checks go unanswered and a `retake` can
read `pass`. The report then has a missing-label note. `--labels` names the file directly.

| Option | Effect |
|---|---|
| `--json` | Machine-readable report: per-check status, severity, attribution, and every measurement. |
| `--check NAME` | Run only this check. Repeatable. |
| `--labels SIDECAR` | Use these labels instead of `RECORDING.labels.json` beside the file. |
| `--list-checks` | Print the check names with their group, severity and a one-line summary. Needs no recording. |

Labels are optional. Without them the report carries a note, the window checks and
`consistency.position_orientation_same_frame` (which reads the roll windows) report that
they could not be answered, and the rest are judged as usual.

## Package without the viewer

```bash
.venv/bin/python -m hand_cts.package /path/to/take-hand.mcap --output-dir /path/to/output
```

This uses the viewer's bundle builder: it reruns all checks on a private copy of the
take's four files, packs that same copy, and prints the archive's verdict and SHA-256. It
writes no archive when a file is missing, or when the originals no longer match the copy
at the end. It does not require the optional panel dependencies.
Existing archives are never overwritten.

## Read the report

```text
verdict  RETAKE

  [pass] rate.interval_regularity                      left: 60.0 Hz, jitter 0.24 ms; right: ...
  [meas] pinch.contact_distance                        left: pinch_index 13 mm, ...
  [FAIL] posture.fist_closure                          left: fist straightness 0.70 (needs at most 0.6); right: ...
  [n/a ] table.level                                   left: no window was held flat on the table
```

Per-hand checks run on the left and right channels separately and report both in one
line.

| Mark | What it means |
|---|---|
| `pass` | The check was answered and the answer is acceptable. |
| `FAIL` | The check was answered and the answer is not. Whether that makes the verdict `fail` or `retake` depends on whom the check blames. |
| `meas` | A number was measured and nobody judged it. Read the value; do not read it as approval. |
| `n/a ` | Not answered. Either there was not enough data, or a check this one depends on failed, which makes the measurement describe the wrong frames. It never becomes a pass. Unanswered checks are listed again at the end. |
| `note` | An advisory check failed. It is reported and does not move the verdict. |

How the verdict follows from the marks:

- `fail` — a `FAIL` on a check that blames the device.
- `retake` — no such failure, but a `FAIL` on a check that blames the performance.
- `insufficient_data` — neither, but a required check was unanswered.
- `pass` — otherwise.

The window checks and `consistency.position_orientation_same_frame` are not required: a
take without labels is judged on the rest. Its report carries `no motion-step labels
beside the recording`, which is the sign to check the path before trusting a `pass`. A
labels file that lacks only some steps gets no note: `segmentation.label_windows_wellformed`
must say 11 windows.

Tolerances are provisional and deliberately loose. A `pass` says nothing in the take
argued against the integration, not that the integration is good.

## View a take

```bash
./setup_env.sh --panel     # once; installs viser, the viewer's renderer
.venv/bin/python -m hand_cts.panel ~/isaaccapture-cts/<take>/<take>-hand.mcap
```

![The hand checker's viewer](../../../../../../docs/source/_static/cts/hand-checker-panel.png)

Prints the same report, then serves a viewer on port 8080, or the next free one; open the address it
prints. Options:
`--labels SIDECAR`, `--host` (`0.0.0.0` to reach it from another machine) and `--port`.

| | |
|---|---|
| **Both hands, one playhead** | Each digit in its own colour (legend in the sidebar). A joint whose `is_valid` went false is drawn **red at the position it was last seen**; tick *name held joints* to label them. Under *View*, *separate hands* moves the left hand 15 cm to −x and the right to +x, so a take with no wrist pose does not draw both hands on top of each other; *left hand* and *right hand* show or hide a whole hand, and the five digit boxes hide that digit on both hands without bringing back a hidden hand. *fill missing joints* draws PALM and any metacarpal the glove never reported in light grey, estimated from the wrist and knuckles, so a 21-joint layout shows connected fingers; the estimates are never checked. *joint axes* draws each joint's recorded orientation, X red, Y green, Z blue; in the OpenXR joint frame +Z points back toward the wrist and +Y out of the back of the hand. |
| **The labelled step** | The step under the playhead, or `unlabelled`. |
| **Frame rate and valid joints** | Per hand: rate over the last 8 s, valid joints over the whole take, and the valid count at the playhead. |
| **Grid** | At the table height the flat steps measured, or on the stage floor when no flat step was held. |
| **Results** | The verdict banner, the checks that decide the take, then the four groups below, worst result first. |
| **Submission** | `package for submission` zips the recording, its sidecars and this report into `<take>-hand.<verdict>.zip` and downloads it through the browser; [`../README.md`](../README.md#send-a-take) shows what is inside. |

`play` runs the take at its own rate; `speed` and the `time s` slider move the playhead.
The list always shows the **final** result of every check, because the window checks need
the whole recording.

The viewer is an optional extra. Without `--panel` the checker runs on `mcap` and
`flatbuffers` alone.

## What is checked

The four groups are what `--list-checks` prints in its group column and what the viewer
shows as its sections.

| Group | Checks |
|---|---|
| signal | schema, finite values, no valid joint at the origin, unit quaternions, timestamps, payload presence, rate regularity, minimum rate (30 Hz), gaps, joint speed |
| shape | required joints valid, how often all 26 joints are valid (measured), stable valid set, radius, metres, bone-length constancy, proportions, joint index assignment, handedness, flex direction, optional joints |
| placement | not at the origin, wrist not frozen, quaternion component order, no finger joint turned over about its bone, position and orientation in one frame |
| windows | label structure and alignment, each step performed and in order, flat hand, fist, pinch finger identity and contact, fingers coplanar and level on the table, both hands at one table height, drift between the flat windows, fingertip gap with palms pressed together, fingertip contact while each hand rolls |

The required joints are the wrist and the 20 finger joints. PALM and the four non-thumb
metacarpals are optional: a 21-joint glove passes without them and a 25-joint optical
hand without PALM, but when they are marked valid they must sit where OpenXR puts them.

Handedness, component order and flex direction are read from the OpenXR joint frame (−Z
along the bone toward the tip, +Y dorsal), so they need no threshold.

Finger flexion between open and fist is not measured; the fist check asks only that the
fingers are fully curled.

### What each step is judged on

*Straightness* is the window's median of each frame's average over the four fingers: 1
when they are straight, lower as they curl. The last column is what a miss contributes. A
device failure (`fail`) outweighs a performance one (`retake`), and a failed check can
leave the checks that build on it unanswered.

| Step | Check | Limit | Verdict |
|---|---|---|---|
| 1, 11 flat | `posture.flat_hand_extension` | straightness 0.80 or more | `retake` |
| | `table.fingers_coplanar` | in each resting frame, take the finger joint furthest from that frame's fitted plane; the median of those distances is 15 mm or less | `fail` |
| | `table.level` | the plane's median tilt is 10° or less | `fail` |
| | `table.hands_same_height` | with both hands resting, their median height difference is 3 cm or less | `fail` |
| 2 fist | `posture.fist_closure` | straightness 0.60 or less | `retake` |
| 3–6 pinches | `pinch.finger_identity` | the named fingertip is nearest the thumb in 60% or more of the frames where one is within 4 cm | `fail`; a pinch with fewer than 5 such frames is skipped |
| | `pinch.contact_distance` | measured only | — |
| 7 palms | `palms.fingertip_gap` | in the frames where the palm centres are within 8 cm and the palms face each other (normals 120° or more apart), each pair of same-named fingertips has a median gap of 5 cm or less | `fail`; `retake` with fewer than 10 such frames |
| 8 fingertips | `tips.roll_contact` | the median offset between the middle fingertips is 8 cm or less | `retake` |
| 9, 10 rolls | `tips.roll_contact` | that offset, right tip minus left, changes from step 8 by 3 cm or less in 95% of the frames | `fail` |
| | `tips.roll_contact` | the hand turns 90° or more | `retake` |
| | `consistency.position_orientation_same_frame` | the wrist quaternion stays within 30° of the turn its positions show, in 95% of the frames | `fail`; unanswered when the hand turns less than 90° |
| 11 flat | `drift.flat_hand_between_windows` | measured only: hand shape and table height against step 1 | — |

The fingertip check needs 30 usable left-right pairs in step 8 and 30 in each roll. A
shorter roll is skipped; without step 8 or any roll it goes unanswered.

Two more checks cover the whole script, and a miss on either contributes a `retake`.
`segmentation.labelled_step_actually_performed` asks for the gross motion that each label
names; for a roll that is a 60° turn. `segmentation.step_order_matches_labels` asks that
the fist is more curled than each flat step, and that each hand turns at least as far in
its own roll as in the other.

Each label window needs a frame, and at least 98% of it inside the recorded span. A
labels file that misses this, has no windows, or has them empty, overlapping, duplicated or
out of order, gives a `fail`
(`segmentation.label_windows_wellformed`, `segmentation.label_alignment`). Without labels
the window checks go unanswered.

## Labels

The window checks read `<recording>.labels.json`, written by [`../capture/`](../capture/README.md)
when the take ends. Each step is one window on the recording's sample clock. A held
window is measured over its trailing 60%, since the first 40% may still hold the move into
the pose; the two roll windows are measured whole. Time between windows is reported, not
judged.

The table, the pressed palms and the touching middle fingertips are contact the
performer can feel, so the data is held to them: fingers flat on the table lie in one
level plane, both hands sit at one height, same-named fingertips meet, and a fingertip on
the axis a hand rolls about stays on the other hand's. Each of these first checks that
the pose was struck. A missed contact pose (palms not facing and close, tips not
touching, a roll under 90 deg) asks for a retake; a hand never held flat on the table
leaves the table checks unanswered.

Left and right records are paired when their sample times lie within 8 ms; a take with no such pair leaves these checks unanswered.

## Tests

```bash
.venv/bin/python -m pytest
```

The unit tests build hands in memory. The oracle tests run over
`../oracle/fixtures_index.json` and skip until `../oracle/generate.sh` has built the
recordings; set `HAND_FIXTURES` if you built them elsewhere.
