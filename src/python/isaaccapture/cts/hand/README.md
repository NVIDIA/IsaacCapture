<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Recording a hand take

> **Preview.** The hand CTS tolerances are provisional: they have not yet been
> calibrated against glove recordings, so treat a result close to a limit as indicative.

The hand CTS checks that a hand-tracking integration — a glove plugin, or a
headset's own optical hands — delivers `core.HandPoseRecord` data a
retargeter can use: 26 OpenXR joints per hand (a glove may omit PALM and the four
non-thumb metacarpals, giving 21), in metres, in the OpenXR joint frame, with the
fingers where their names say and placed where the hands really are.

One take is one recording of a prescribed eleven-step hand script, plus the label
sidecar that [the checker](checker/README.md) reads. A panel in your browser speaks
each step to the performer and counts them in; nothing is pressed during the take. The
whole script takes about two minutes.

This page covers recording, checking, viewing and packaging a hand take. The setup, the
headset connection and the submission are the same for every suite and are in
[`../README.md`](../README.md).

Commands and file names here use a fictional Glove X. Replace `glovex` with a name for
your device, and `glove_x_plugin` with the `name:` in your plugin's `plugin.yaml`. For
each plugin in the repository, that file is `src/plugins/*/plugin.yaml` or
`plugin.yaml.in`; one that provides hands lists a `hand_tracker` device.

Nothing under [`capture/`](capture) is meant to be edited — see
[Do not edit the script](#do-not-edit-the-script).

## Before you start

- **The setup in [`../README.md`](../README.md#set-up)**: the project built for Python
  3.12, `hand/checker` and `hand/capture` set up, and the headset connected. The headset
  is needed even when a glove produces the joints.
- **For a glove, its plugin built and installed** into `install/plugins/`. Its page in
  [Hand tracking](../../../../../docs/source/device/hand_tracking/index.rst) covers the
  vendor software, pairing and calibration.
- **A table and a chair.** The performer sits at the table; several steps rest the
  hands flat on it. Two people is easier than one — one performs while the other watches
  the panel.

## Record

The first argument names the device. It names the take's directory and files and is
stored as `device` in the provenance file, so use something that identifies the
hardware, such as `quest3` or `pico4u`.

**The headset's own optical hands** — no plugin:

```bash
src/python/isaaccapture/cts/hand/capture/record.sh quest3
```

**A glove, through its plugin:**

```bash
src/python/isaaccapture/cts/hand/capture/record.sh glovex --plugin glove_x_plugin
```

A glove with no absolute wrist pose takes one from the headset's hand tracking
(`hand_tracking`), or from a controller fixed to the glove (`controller`). The plugin's
own guide gives the choices and the default. Name the one you use, on the same command
line, in the variable the plugin reads:

```bash
GLOVE_X_WRIST_SOURCE=hand_tracking \
  src/python/isaaccapture/cts/hand/capture/record.sh glovex --plugin glove_x_plugin
```

The capture also writes the wrist source into the take's provenance file. It reads
`NAME_WRIST_SOURCE` for every `--plugin NAME`, upper-cased and without a trailing
`_plugin`. `--wrist-source TEXT` overrides what is written there: use it when the plugin
names its variable another way or has none. It is required when two plugins' variables
disagree, and it does not change what a plugin does.

`--plugin NAME` takes the plugin's name as its `plugin.yaml` spells it and looks it up
under `plugins/` and `install/plugins/`. It is launched as required: a plugin that
fails to load stops the take rather than recording a file with no hands in it. It starts
with the `args:` in its `plugin.yaml`; the capture cannot pass it others. Do not start the
plugin yourself. Other
options kept with the take: `--plugin-version NAME=VERSION` (otherwise read from
`plugin.yaml`) and `--note TEXT`.

Open the panel at <http://localhost:8081>. It listens on every interface; for the
headset's own browser, use the `[capture] headset:` address the run prints. If the port
is taken the panel moves to the next free one, and both printed addresses follow it.

The panel idles with the CloudXR runtime state, the hand source and where the take will
be written. Nothing is open against the device yet; the provenance `.json` and the
`.log` already exist, but the recording does not. Press **Start recording**. That
creates the recording; the script itself begins once both hands have had a valid joint.

If ten seconds go by without that, a red box titled **No hand data after 10 s** lists
what to check. It stops nothing: the take is running, and the script starts on its own
when both hands arrive.

### The eleven steps

Both hands perform every step together, except the two rolls. For each step the panel
shows the step name, the spoken text and a large number, and the same things happen
every time:

1. The cue is spoken. The panel says **listen**.
2. Three short tones, one second apart, count in. The panel says **get into position**
   and counts 3, 2, 1. The performer moves into the pose during the cue and the count.
3. A beep opens the step. The panel says **hold** and counts the seconds down. Hold the
   pose still.
4. A tick closes it, and the next cue follows.

Without speakers, keep the panel in the performer's view or have a helper read each cue
aloud. The beep is the moment the panel switches to **hold**.

Nothing is pressed at any point: no trigger, no key. A timer paces the script.

| # | Step | The performer | Held for |
|---|---|---|---|
| 1 | `flat_on_table_open` | Both hands flat on the table, palms down, fingers together | 4 s |
| 2 | `fist` | Two tight fists | 4 s |
| 3 | `pinch_index` | Thumb to index fingertip, pad to pad, the other fingers open, both hands | 3 s |
| 4 | `pinch_middle` | The same with the middle finger | 3 s |
| 5 | `pinch_ring` | The same with the ring finger | 3 s |
| 6 | `pinch_little` | The same with the little finger | 3 s |
| 7 | `palms_together` | Palms pressed together, fingers up | 4 s |
| 8 | `tips_together` | Both hands raised, palms facing you, middle fingertips touching | 3 s |
| 9 | `right_tip_roll` | Fingertips touching. At the beep, turn the right palm out, then back | 6 s |
| 10 | `left_tip_roll` | Fingertips touching. At the beep, turn the left palm out, then back | 6 s |
| 11 | `flat_on_table_close` | Both hands flat on the table again | 4 s |

Three things to know before the first take:

- **Be in the pose by the beep and keep still.** The checker ignores the first 40% of
  each held step, so a slightly slow arrival is fine; a pose that is not held is
  reported as a missed step and the take is asked to be repeated, not blamed on the
  device. The two roll steps are measured from beep to tick, so start the turn at the
  beep.
- **The table, the pressed palms and the touching fingertips are what the data is held
  to.** Press and touch for real: fingers flat on the table, palms against each other,
  middle fingertips meeting. Do not hover.
- **The performer cannot pause or skip.** If a step goes wrong, let the script finish
  and record again.

After the eleventh step the recording closes and *"Done. You can stop now."* plays. The
panel then writes the label sidecar and audits it against the finished file, listing
rows marked `ok` or `BAD`:

- **`hand channels`** — both hands produced records. `BAD` means one hand never arrived.
- **`segmentation.label_alignment`** — every step window is backed by frames from the
  recording.
- **`segmentation.labelled_step_actually_performed`** — each window shows the motion
  its name asks for. Its detail names the steps that were not performed.

`BAD` means the audit could not confirm the row, so read its detail. For a missed motion,
record another take. For a missing channel, windows without frames or a step that could
not be measured, check the data stream first. The same lines are printed in the terminal
and saved to the take's `.log`.

The process keeps serving the report; Ctrl+C when you have read it.

The grid in the 3D view starts on the stage floor and moves onto the table once the
first flat step has found it.

## What you get

One directory per take, under `~/isaaccapture-cts/`, named for the device and the
moment you ran `record.sh`:

```text
glovex_2026-03-04_101530/glovex_2026-03-04_101530-hand.mcap          the recording
                        /glovex_2026-03-04_101530-hand.labels.json   one window per step
                        /glovex_2026-03-04_101530-hand.json          what produced it
                        /glovex_2026-03-04_101530-hand.log           the panel's output
```

The `.json` records the device, hand source, plugin versions, wrist source, the pacing and
the repository commit. Run `record.sh` again for another take and both are kept. A name
carries the second it was started, so do not start two takes for one device in the same
second.

The four files travel together, which is why they share a directory and repeat its name.
The label windows are stamped while the take runs and **cannot be regenerated** from the
recording afterwards.

Do not rename the files, and open the original `.mcap`, not a symlink to it or a lone
copy. The checker looks for the labels at `<recording>.labels.json` **as you spelled the
recording**. Without them the window checks go unanswered, and a `retake` can read `pass`.

## Check the take

```bash
src/python/isaaccapture/cts/hand/checker/.venv/bin/python -m hand_cts.cli \
    ~/isaaccapture-cts/<take>/<take>-hand.mcap
```

This needs only the checker's environment, not the capture one. It prints one verdict and
one line per check. The exit status is the verdict: 0 `pass`, 1 `fail`, 2 `retake`,
3 `insufficient_data`, or 4 when the check could not run.
[What to do with each verdict](../README.md#record-and-check) is in the shared guide.

**A step with no label is not checked, and the verdict comes from the other checks only.**
Before trusting a `pass`, see that the `segmentation.label_windows_wellformed` line says
11 windows. With fewer, the labels file lacks a step: record again. If the report says
`no motion-step labels beside the recording`, the sidecar was not found: check the path
and the file name.

[`checker/README.md`](checker/README.md) explains the verdicts, the marks in the report
and what each step is judged on. Add `--list-checks` instead of a recording to print
every check.

## View the take

```bash
src/python/isaaccapture/cts/hand/checker/.venv/bin/python -m hand_cts.panel \
    ~/isaaccapture-cts/<take>/<take>-hand.mcap
```

This needs the checker set up with `--panel`. It prints the same report, then serves a
viewer at port 8080, or the next free one; open the address it prints. To reach it from
another machine, add `--host 0.0.0.0` and use this workstation's address with that port.
`--port` moves it. It shows:

- **Both hands on one playhead**, each digit in its own colour (the legend is in the
  sidebar). A joint whose `is_valid` went false is drawn **red where it was last seen**,
  because its recorded position is arbitrary. Tick *name held joints* to label them.
- **The labelled step under the playhead**, or `unlabelled` between steps.
- **Frame rate over the last 8 seconds and valid joints over the whole take**, per hand,
  and the count of valid joints (of 26) at the playhead.
- **A grid at the table height** the flat steps measured, or on the stage floor when no
  flat step was held.
- **The results**, with the verdict banner on top: the checks that decide the take first,
  then four groups — schema, envelope and signal quality; hand shape; placement and
  frames; poses over the labelled steps. Each group lists its worst result first and
  opens by default when it is not all `pass`.

`play` runs the take at its own rate; `speed` (0.25x to 2x) and the `time s` slider move
the playhead. The result list always shows the **final** result of every check: several
need the whole recording, so a result taken mid-playback would mean nothing.

## Send a take

Build the archive with a command, which needs no viewer:

```bash
src/python/isaaccapture/cts/hand/checker/.venv/bin/python -m hand_cts.package \
    ~/isaaccapture-cts/<take>/<take>-hand.mcap
```

It checks a private copy of the take, packs that same copy, writes the archive beside the
recording and prints its path, verdict and SHA-256. It writes no archive when one of the
four files is missing, or when the originals no longer match the copy at the end; the
viewer packs what is there.

**`package for submission`** in the viewer builds an archive with the same layout and
downloads it through the browser, so it lands on the machine you will send it from, even
when the viewer is reached over `--host`. Right-click the link it offers for *Save as…* to
choose where. It packs the files beside the recording, so start the viewer on the take in
its own directory under `~/isaaccapture-cts/`, as above.

```text
glovex_2026-03-04_101530-hand.retake.zip             the take and the verdict, so a mailbox
└── glovex_2026-03-04_101530-hand.retake/            of these can be triaged unopened
    ├── report.json                                  verdict, checks, groups, per-hand
    │                                                series, input hashes, tool commit
    ├── report.txt                                   the same report, for reading
    ├── glovex_2026-03-04_101530-hand.mcap           the recording, byte for byte
    ├── glovex_2026-03-04_101530-hand.labels.json    one window per step
    ├── glovex_2026-03-04_101530-hand.json           what produced it
    └── glovex_2026-03-04_101530-hand.log            the panel's output
```

The name is the take's own, which already carries the device and the moment it was
recorded, so two devices recording at once cannot collide.

`report.json` is a superset of `--json` and reads out of the archive without
decompressing the recording. Each check in it carries its **`mark`** and its group, and
`series` holds each hand's frame rate and valid-joint count against time, under `left`
and `right`.

The recording and its sidecars are the evidence; the packed report is a convenience. To
check an archive again, extract it, keep its files together and run the checker at the
report's `tool.commit`. **The labels sidecar cannot be regenerated** from the recording:
without it the window checks go unanswered and the verdict can change. The viewer names a
missing companion in `inputs.missing`.

Then [submit it](../README.md#submit).

## If something goes wrong

Problems with the setup, CloudXR or the headset connection are in
[`../README.md`](../README.md#if-the-setup-goes-wrong).

| What you see | What to do |
|---|---|
| `usage: …/record.sh DEVICE [capture_panel.py options]` | The device name is required and goes first. |
| `--plugin given but no plugins/ or install/plugins/ in the repo` | Build and install the glove plugin first. |
| **the session did not open**, on the panel | CloudXR could not start, or a `--plugin` failed to load. The message names the reason. Nothing was recorded; fix it and run `record.sh` again. *Required plugin … was not discovered*: `--plugin` must match the `name:` in the `plugin.yaml` of an installed plugin. |
| **No hand data after 10 s**, in red | With a plugin: it is not running or exited; the glove is off, unpaired, uncalibrated, or its vendor service is down; or the plugin needs a wrist from the headset or a controller and neither is tracked. Without one: the headset is not streaming, hand tracking is off in the headset, or the hands are out of view. The take is still running and starts on its own once both hands are valid. |
| One hand shows `inactive`, or `n / 26 valid` in red, in the sidebar | That hand's channel is missing or has invalid joints right now. The sidebar shows it live; the script waits for both hands to have had a valid joint, not for all 26. `21 / 26 valid` is normal for a glove that omits only PALM and the four non-thumb metacarpals; the count does not say which joints are missing. |
| **Spoken cues are off**, on the panel | `aplay` is missing. The take still records, paced the same, with on-screen cues only. To hear the cues, install `alsa-utils` and restart the panel. |
| The headset's browser cannot load the panel | Use the `[capture] headset:` address the run prints. If that does not load, the port is not reachable from the headset: check the host firewall; the panel listens on every interface. |
| `BAD` on `segmentation.labelled_step_actually_performed` in the label audit | If its detail names steps that were not performed, record another take. If it says they could not be measured, check the data stream first. |
| `no sidecar beside the recording` from `make_labels.py` | There is no `.labels.json` next to that recording, or it was renamed. |
| The report says `no motion-step labels beside the recording` | The checker could not find `<recording>.labels.json` at the path you gave. Check the spelling and that you did not go through a symlink. |
| `hand_cts.panel` exits with `The panel's renderer is an optional extra` | Run `checker/setup_env.sh --panel`. |

To run the label audit again on an existing take:

```bash
src/python/isaaccapture/cts/hand/checker/.venv/bin/python \
    src/python/isaaccapture/cts/hand/capture/make_labels.py \
    ~/isaaccapture-cts/<take>/<take>-hand.mcap
```

## Do not edit the script

The eleven steps, their spoken cues and their hold durations are part of the CTS
specification, and the checker looks its measurements up by step name. Changing any of
them under `capture/` silently changes what the verdict means.

The cue audio is checked against the script's wording. If the panel exits at start-up
with

```text
the wording of cue 'fist' changed, so fist.wav no longer says it
```

then the script and its audio disagree: restore `capture/session.py` rather than working
around it.

## Directories

| Directory | What it is |
|---|---|
| [`capture/`](capture/README.md) | records one scripted take and its label sidecar |
| [`checker/`](checker/README.md) | reads a take and returns a verdict; needs `mcap` and `flatbuffers` only |
| [`oracle/`](oracle/README.md) | generates synthetic recordings with known defects, for testing the checker itself |
