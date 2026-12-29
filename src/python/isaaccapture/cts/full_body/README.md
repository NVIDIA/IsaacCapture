<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Recording a take

One recording of a prescribed ten-step motion script, plus the label sidecar that
[the checker](checker/README.md) reads. A panel in your browser tells the performer
what to do; they press a button once they are in each pose.

**Linux only**: recording goes through Isaac Capture, whose wheel is `linux_x86_64`. The
checker has no such constraint, so a take recorded here can be verified on macOS too.

This page covers recording a full-body take. The setup, the headset connection and the
submission are the same for every suite and are in [`../README.md`](../README.md).
[`checker/README.md`](checker/README.md) covers checking, viewing and packaging it.

Nothing under [`capture/`](capture) is meant to be read or edited — see
[Do not edit the script](#do-not-edit-the-script).

## Before you start

- **The setup in [`../README.md`](../README.md#set-up)**: the project built for Python
  3.12, `full_body/checker` and `full_body/capture` set up, and the headset connected.
- **For headset body tracking** (PICO only), the Motion Trackers calibrated and body
  tracking active. Read
  [`body_tracking/index.rst`](../../../../../docs/source/device/body_tracking/index.rst)
  before your first take: without body tracking the recording holds no usable joints and
  only the container checks can run.
- **For your own device**, its vendor backend and plugin built and installed, and its own
  streaming software running.
- **A performer who can stand up and follow spoken instructions**, with room to raise both
  arms, squat and march. Two people is easier than one — see the note about the space bar
  below.

## Recording from your own device

The joints come from the headset's own `body.pico-xr` backend unless you say otherwise.
Another full-body device arrives as a **vendor**, a backend id the session resolves when
it is constructed, fed by a **plugin** process the session launches. Both are
`capture_panel.py` flags, and `record.sh` passes them through:

```bash
src/python/isaaccapture/cts/full_body/capture/record.sh mysuit \
    --plugin my_body_plugin \
    --vendor body.my-vendor \
    --vendor-param collection_id=my_body
```

- `--plugin NAME` is the `name:` in the plugin's `plugin.yaml`, looked up under
  `plugins/` and `install/plugins/`, so the plugin must be installed
  (`cmake --install build`) first. It is launched as required:
  one that fails to load stops the take rather than recording a file with no body in it.
  It starts with the `args:` in its `plugin.yaml`; the capture cannot pass it others. If
  your device needs other values, such as the address of another machine, change them there
  and install again. Do not start the plugin yourself.
- `--vendor ID` is the id the backend registers, as in
  `src/core/live_trackers/cpp/live_full_body_tracker_*_impl.hpp`. It is rejected at
  session construction if the registry does not know it, not at the first frame.
- `--vendor-param KEY=VALUE` is repeatable; use the parameters your backend supports,
  since a backend can reject others. `collection_id` must match what the plugin publishes
  under, usually the `--collection-id=` in its `args:`; leave it out when both use the
  backend's default. A mismatch records an empty take and looks exactly like a device that
  never connected.
- **A headset still has to be connected.** Not for the joints — for the OpenXR session,
  which CloudXR will not create until one is. With a suit, open the windows with the space
  bar in a focused browser; a controller trigger still works if one is tracked.

Everything in [Record](#record) below then applies unchanged, and so does the checker:
it reads the recorded `full_body` channel and never asks what produced it.

Dropping the headset means handing the process a different OpenXR runtime:
`--no-launch-cloudxr-runtime` leaves `XR_RUNTIME_JSON` alone, so a system runtime such
as Monado serves the session instead. It is documented under *Use a system OpenXR
runtime* in [`cloudxr.rst`](../../../../../docs/source/references/cloudxr.rst); this
capture flow has not been validated with one.

**A device the registry does not know needs a backend and a plugin.** Write both first —
see [`trackers/index.rst`](../../../../../docs/source/device/trackers/index.rst) under
*Vendor Selection*. The backend must deliver the 24 joints right-handed, Y up, in metres,
with quaternions as (x, y, z, w) and a performer who faces −Z at the start.

## Record

```bash
src/python/isaaccapture/cts/full_body/capture/record.sh pico4u
```

The argument names the device: it names the take's directory and files and is stored as
`device` in the provenance file. `pico4u` is the default.

Open the panel at <http://localhost:8081>. It binds every interface; for the headset's
own browser, use the `[capture] headset:` address the run prints.

The cues sit in a column down the right edge and the skeleton gets the room to the left
of it. Drag the column's inner edge to change the split. If the text is too small to
read from where the performer stands, zoom the browser in with `Ctrl+=` — it scales the
text and the column together, and the browser remembers the setting for that address.

The panel idles. Nothing is open against the device yet; the provenance `.json` and the
`.log` already exist, but the recording does not. Press **Start recording** when the
performer is standing ready — that is when the recording is created. The script itself
begins at the first frame with valid joints, which is normally the next moment but is
not the same one.

If ten seconds go by with no valid joint, a red box appears at the bottom left of the
skeleton area listing what to check. It stops nothing: the take is still running, the
file is still being written, and the script still starts at the first valid frame
whenever it arrives. The box clears itself when it does.

### The ten steps

| # | Step | The performer | Window |
|---|---|---|---|
| 1 | `a_pose_still` | Stands still, straight arms angled down away from the sides | 5 s |
| 2 | `t_pose_hold_open` | Both arms straight out to the sides, level, palms down | 6 s |
| 3 | `neutral_stance` | Lowers the arms and stands relaxed and still | 7 s |
| 4 | `left_arm_raise` | Raises the straight left arm sideways to overhead and lowers it, upright | 5 s |
| 5 | `right_arm_raise` | The same with the right arm | 5 s |
| 6 | `left_leg_raise` | Lifts the left knee to about hip height and lowers it | 5 s |
| 7 | `right_leg_raise` | The same with the right knee | 5 s |
| 8 | `squat_x2` | Squats slowly and stands fully up, twice, both to the same depth | 10 s |
| 9 | `march_in_place` | Lifts the knees in turn at a steady pace, on the spot | 6 s |
| 10 | `t_pose_hold_close` | The T-pose again, as in step 2 | 6 s |

Steps 1–3 and 10 are held poses: get into the pose, then press. Steps 4–9 are motions:
press, then move. For each step:

1. The cue is spoken and shown on the panel — *"T pose. Hold."*
2. The performer gets into the pose, or gets ready to move. Take as long as you need;
   nothing is running out.
3. **Press the controller trigger, or the space bar.**
4. A beep. Hold the pose, or do the motion, while the countdown on the panel runs down.
5. A tick. That step is recorded, and the next cue follows.

Two things to know before your first take:

- **The space bar is a key in the _browser_, not in the terminal.** It works in whichever
  browser has the panel open and focused — the headset's or the one on your desk. With
  two people, the one at the screen does the pressing.
- **A press opens a window only while the panel waits for one.** During the spoken cue it
  cuts the cue short, and you press again to start. During a hold it does nothing.

After the tenth pose the recording closes, *"Done. You can stop now."* plays, and the
panel reports what the labels came out as. The first rows are about the file — record
count, timestamps, whether all ten windows resolved. The rest are named after the steps
and look for that pose in the recording. There, `BAD` means the pose was not found or the
window had no measurable frames, so read the detail, and check the tracking and the
checker's report before you decide what caused it. The pose is not looked for in `a_pose_still`,
`neutral_stance` and `march_in_place`; they get a row only when they had no measurable
frames.

When no frame has all the joints the rows need, the report shows one `BAD` row, `all
steps`. A suit that does not track the hands always gives it. In that case go on to the
checker, which leaves the arm-raise reach check unanswered.

The process keeps serving the report; Ctrl+C when you have read it.

## What you get

One directory per take, under `~/isaaccapture-cts/`, named for the device and the
moment `record.sh` started:

```text
pico4u_2026-03-04_101530/pico4u_2026-03-04_101530-body.mcap          the recording
                        /pico4u_2026-03-04_101530-body.labels.json   the motion-step windows
                        /pico4u_2026-03-04_101530-body.json          what produced it
                        /pico4u_2026-03-04_101530-body.log           the panel's output
```

Run `record.sh` again for another take and both are kept. A name carries the second it was
started, so do not start two takes for one device in the same second.

The four files travel together, which is why they share a directory and repeat its name:
sending a take is sending the directory, and the recording still says what it is once it
is out of there. The labels **cannot** be regenerated afterwards.

Open the original `.mcap`, not a symlink to it or a lone copy. The checker looks for the
labels at `<recording>.labels.json` **as you spelled the recording**. Without them the
posture checks go unanswered, and a `retake` can read `pass`. One missing step can do the
same with no note in the report, so before trusting a `pass`, see that the
`segmentation.label_windows_wellformed` line says 10 windows. With fewer, record again.

**With a suit, ten windows are not enough.** The capture reads at most 60 times a second.
When a suit sends faster than that, the windows land too early in the recording, every
capture row can still say `ok`, and the verdict can be wrong either way, a `pass` included.
The capture stops about 2 s after the last window, so read the tail on the
`segmentation.label_alignment` line. If it is not close to 2 s, do not trust the verdict:
report it with the take's `.log`. A tail close to 2 s does not prove that the windows fit.

## Check, view and send the take

From the repository root:

```bash
CHECK_PY=src/python/isaaccapture/cts/full_body/checker/.venv/bin/python
TAKE=~/isaaccapture-cts/pico4u_2026-03-04_101530/pico4u_2026-03-04_101530-body.mcap  # yours

$CHECK_PY -m full_body_cts.cli "$TAKE"       # the verdict and one line per check
$CHECK_PY -m full_body_cts.panel "$TAKE"     # the viewer; needs setup_env.sh --panel
$CHECK_PY -m full_body_cts.package "$TAKE"   # the archive to send, beside the recording
```

The checker's exit status is the verdict: 0 `pass`, 1 `fail`, 2 `retake`,
3 `insufficient_data`, or 4 when the check could not run.
[What to do with each verdict](../README.md#record-and-check) is in the shared guide, and
[`checker/README.md`](checker/README.md) explains the report and what each step is judged
on. When you have the archive, [submit it](../README.md#submit).

## If something goes wrong

Problems with the setup, CloudXR or the headset connection are in
[`../README.md`](../README.md#if-the-setup-goes-wrong).

| What you see | What to do |
|---|---|
| `usage: …/record.sh [DEVICE] [capture_panel.py options]` | An option came first. The device name goes before any option; give `pico4u` to keep the default. |
| **the session did not open**, on the panel | CloudXR could not start, or a `--plugin` failed to load. The message names the reason. Nothing was recorded; fix it and run `record.sh` again. *Required plugin … was not discovered*: `--plugin` must match the `name:` in the `plugin.yaml` of an installed plugin. *no live vendor* or *does not support parameter*: the installed wheel lacks that backend, or a `--vendor-param` key is wrong; rebuild and run `capture/setup_env.sh` again. |
| **no joint has been valid yet**, in the cue column | Your own device: check that its streaming software is running, that the plugin is still up and that `collection_id` matches. Headset body tracking: the headset is not sending it. Use the headset's own browser, then check the headset, trackers and calibration against [`body_tracking/index.rst`](../../../../../docs/source/device/body_tracking/index.rst). |
| **No body data after 10 s**, in red under the skeleton | The same thing as the row above, once it has lasted ten seconds, with the causes spelled out. Two red things, one problem. Nothing has been lost: no joint has been valid since you pressed **Start recording**, so the script has not begun. Fix what the box names and the script starts on its own — same take, same file, nothing to redo. |
| **Spoken cues are off**, on the panel | `aplay` is missing. The take still records, paced the same, with on-screen cues only. To hear the cues, install `alsa-utils` and restart the panel. |
| The panel is not at 8081 | Something else held that port, so it moved to the next free one. Use the `http://localhost:…` line the run prints, which is always the real one. |
| The headset's browser cannot load the panel | Use the `[capture] headset:` address the run prints. If that does not load, the port is not reachable from the headset: check the host firewall; the panel itself listens on every interface. |
| `frames recorded` or `windows labelled` is `BAD` | The step windows do not match the recording, and some steps may have no label. Do not trust any verdict on this take. Record again; if the row is `BAD` again, report it with the take's `.log`: with a suit, the capture can miscount the frames when the suit's rate differs from its own. |
| One `BAD` row in the label report, the rest `ok` | Read its detail. If the pose was missed, or pressed at the wrong moment, record another take. If the window had no measurable frames, check the tracking first. |
| Most rows `BAD`, with numbers that do not change (`pelvis drops 0 cm`, both hands at one height) | The joint stream may be frozen. The checker shows it as `continuity.max_joint_velocity` at `peak 0.0 m/s`; if so, fix the device or plugin before you record again. |

## Do not edit the script

The ten steps, their spoken cues and their hold durations are part of the CTS
specification, and the checker looks its measurements up by step name. Changing any of
them under `capture/` silently changes what the verdict means.

If the panel exits at start-up with

```text
the wording of cue 'squat_x2' changed, so squat_x2.wav no longer says it
```

then the capture side is out of sync with its own audio. Report it rather than working
around it.
