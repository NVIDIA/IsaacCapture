<!--
SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DAYANGlove physical hand contact demo

A single right glove controls a white MANO hand surface beside a rigid mineral
water bottle. The default view uses the existing DGlove MANO mesh, with its
native rest skeleton driving a physical articulation. The bottle rests on a collidable table. Finite-force finger drives
follow the incoming pose; collision constraints stop the physical fingers at the
bottle surface. Stronger closing targets load the contact through the drives,
up to their configured torque limits. PhysX contact friction supports grasping
and lifting; opening the hand releases the bottle to gravity.

The open right-palm tactile atlas stays fixed in the camera overlay while the
physical hand moves. Its default view displays **simulated normal contact
pressure in kPa**. The `Glove ADC` button shows incoming raw tactile channels
with their original ADC units. The atlas preserves the existing DAYAN channel
registration: 196 physical sensor sites from a 210-channel packet; the 14
no-sensor channels remain in the received data and have no invented pad.

For light physical contact, unload the real glove and click `Set ADC baseline
(unloaded hand)`. This explicit action activates `Delta ADC`, displaying
`max(raw ADC - baseline ADC, 0)` with a fixed 0–300 delta ADC scale and logarithmic
color contrast. `Glove ADC` still shows the original 0–4095 raw values. The delta
view is not a pressure calibration and never changes transmitted data. A new
glove or sender session clears the display baseline.

This is a composition of reusable components under
`src/plugins/dayanglove/hand_interaction/`. The example composes the bottle-scene
helper and optional recorded lift motion; the UDP input, retargeting, finite-force
hand, pressure projection and UI can be composed with other objects and applications.
`ContactUprightMotion` plans a shared, eased rotation around an object pivot;
`ContactRotationConstraint` provides the bounded, breakable physics assistance
used by the demo's explicit upright command.

## Requirements and source launch

Use the standalone Python launcher of Isaac Sim 5.1. The existing DAYAN v1
receiver and generated Protobuf schema are used directly. This demo does not
require a CloudXR session, a native Isaac Capture wheel or DGlove inference
dependencies inside Isaac Sim. The default hand renderer reads the user's
existing external DGlove `source_assets.npz` and `mano_faces.npz` resources.
Those files remain outside this repository under their existing MANO license;
the demo contains renderer and simulation code rather than bundled model data.

### 1. Set up from the source checkout

Run the commands below from the Isaac Capture repository root. Set
`ISAAC_SIM_ROOT` to your Isaac Sim installation and `MANO_ASSETS_DIR` to the
directory containing both MANO files. Install Protobuf in a temporary directory
for the Isaac Sim Python interpreter.

```bash
ISAAC_SIM_ROOT=/path/to/isaac-sim
MANO_ASSETS_DIR=/path/to/DGlove/src/dglove/assets
DEMO_DEPS=$(mktemp -d "${TMPDIR:-/tmp}/dayanglove-deps.XXXXXX")
"$ISAAC_SIM_ROOT/python.sh" -m pip install --target "$DEMO_DEPS" protobuf==5.29.5
```

### 2. Check that the scene starts

Run this bounded, headless check before connecting the glove.

```bash
"$ISAAC_SIM_ROOT/python.sh" examples/dayanglove_contact/run.py \
  --python-deps "$DEMO_DEPS" --mano-assets-dir "$MANO_ASSETS_DIR" \
  --headless --no-hud --steps 120 --summary "$DEMO_DEPS/scene-summary.json"
```

The terminal prints `DAYANGlove contact demo ready`. The process exits after
120 physics steps and records `"physics_steps": 120` in `scene-summary.json`.

### 3. Start the interactive scene

Launch the demo from the same terminal. Once the ready message appears, follow
[Live glove](#live-glove) to connect a right glove or
[Replay through the actual DGlove inference pipeline](#replay-through-the-actual-dglove-inference-pipeline)
to use a compatible right-hand recording.

```bash
"$ISAAC_SIM_ROOT/python.sh" examples/dayanglove_contact/run.py \
  --python-deps "$DEMO_DEPS" --mano-assets-dir "$MANO_ASSETS_DIR" \
  --host 127.0.0.1 --port 50051
```

The MANO demo bottle defaults to a 0.022 m radius (44 mm diameter). Use
`--bottle-radius 0.020`, for example, to try a 40 mm diameter bottle. The body,
shoulder, neck, cap and collision shapes derive their widths from this radius.
The default pose is open; the hand's palm faces the bottle, and the four fingers
are horizontal relative to the upright bottle. Its smooth white surface uses
all 778 MANO vertices. A 20-DOF physical articulation follows the inferred pose;
the skin follows the **measured physical link transforms**, including blocked
finger motion. It is not rendered independently from the raw target pose.
To preview the scene with the built-in simplified hand, pass `--proxy-hand`
in place of `--mano-assets-dir "$MANO_ASSETS_DIR"`. The hand waits for valid
right-hand pose data before responding.

WASD translates the hand mount:

| Hold | Motion |
| --- | --- |
| W | +Z, upward |
| S | -Z, downward |
| A | -X, left |
| D | +X, right |

The semi-transparent inverted-T buttons accept mouse holds and highlight active
keys. Keyboard input requires the Isaac Sim application to have focus. Focus
loss, mouse release outside a button and shutdown clear the held input. Diagonal
movement is normalized to the configured `--move-speed` in metres per second.

Press `R` or click `Reset scene` to restore the hand and bottle for another
trial. After startup or reset, open the real hand before control resumes; the
overlay shows this prompt. Reset is an explicit operator action and is never
triggered automatically by a grasp or a contact. A unilateral finger push can
move the bottle away; use thumb opposition and close the other fingers slowly
to form opposing contacts before lifting.

Press `U` or click `U Upright bottle` while the hand touches a tilted bottle.
The hand and bottle rotate together around the bottle's base until its axis is
vertical. The quintic ease starts and ends at rest: the default motion lasts at least
1.5 seconds, with a peak angular speed limited to 35 degrees per second. Use
`--upright-duration 2.5` to request a longer minimum duration. The HUD displays
progress; WASD translation pauses during this motion and resumes afterwards.

This explicit operator assist temporarily adds a breakable external fixed joint
between the palm and bottle, preserving their measured relative pose. Only the
hand mount receives motion targets; the bottle remains a dynamic rigid body.
The joint is disabled at completion. Press `U` again to cancel; opening a held
grasp, losing contact or the input stream, reaching the workspace or force limit,
resetting, and shutdown also disable it. Its inactive USD prim is retained to
avoid invalidating Isaac Sim tensor views. Normal grasping continues to use contact
friction, and opening the hand releases the bottle to gravity. Without contact,
the command is ignored; an upright bottle needs no correction.

Use `--glove-id RIGHT_ID` to accept only the intended right glove. With no fresh
right pose for `--stale-after` seconds (default 0.35), the controller commands an
open hand and clears simulated pressure. A newly started sender can take over
after the prior stream has become stale. The UDP receiver retains the existing
schema validation, session ownership, per-hand ordering and expiry checks.

Only one receiver binds this address/port. **Do not run the plugin's `source.py`
or standalone `receiver.py` concurrently on the same port.** If simultaneous
CloudXR publication is required, use a deliberate fan-out or a different
receiver port; two socket listeners are not a duplication mechanism.

## Replay through the actual DGlove inference pipeline

### Prepare a recording and model

Replay uses a completed right-hand sensor recording from GloveStudio's guided
capture workflow. This HDF5 file contains timestamps and raw ADC readings from
the back of the hand and palm, grouped into recorded gesture trials. Pass the
path to the saved file as `--recording`. The file can have any name.

- **If you have access to a right-hand glove**, complete a guided capture session
  in GloveStudio and save its HDF5 file. On Linux, look under
  `~/.local/share/GloveStudio/sessions` (case-sensitive).
- **If you have no glove to record with**, obtain an existing completed
  right-hand session and its matching DGlove inference model from the team or
  provider that collected it. This repository does not ship a recording or a
  model for replay.

Use a DGlove source checkout with its native inference core built. DGlove must
be able to load a model that matches the recording's glove ID, right hand and
response version.

### Check the file and start replay

Leave the Isaac Sim scene running in the first terminal. In a second terminal,
change to the Isaac Capture repository root and set these paths for your system.

```bash
DGLOVE_ROOT=/path/to/DGlove
DGLOVE_PY="$DGLOVE_ROOT/.venv/bin/python"
RECORDING=/path/to/my-right-hand-session.h5
```

Use `--list-trials` to check the recording format and see which gesture trials
are available. This check reads the file without loading a model or sending UDP
data. After Isaac Sim prints `DAYANGlove contact demo ready`, run the second
command to send the replay to the running scene over UDP.

```bash
"$DGLOVE_PY" examples/dayanglove_contact/replay_dglove.py \
  --recording "$RECORDING" --list-trials

"$DGLOVE_PY" examples/dayanglove_contact/replay_dglove.py \
  --dglove-root "$DGLOVE_ROOT" --recording "$RECORDING" \
  --host 127.0.0.1 --port 50051 --cycles 0 \
  --summary /tmp/dglove-replay-summary.json
```

The tool opens the recording in read-only mode. Each recorded right-hand logical
`raw_adc` sample passes through DGlove's authenticated native model, frozen input
parameters and production Kalman filter. The inferred pose and original
`raw_palm` are submitted to DGlove's production `ProtoSender`. Stored filtered
ADC, `template_pose45` and target curls do not become inference inputs or pose
outputs. `pose_id` remains capture provenance rather than a recognized gesture.

The default sequence is `open all_quarter all_half fist_outside open`, using the
recorded samples in each selected take. If the recording has different gestures
or repeated pose IDs, add `--trials` to the replay command and pass the desired
pose IDs or their unique HDF5 group keys in order. Use the keys shown by
`--list-trials` to select a particular take. The gap between takes defaults to
0.25 seconds. Replay uses samples from the selected takes. Each take begins with
fresh model filter state. Source timestamps retain the original capture times.

`--cycles 0` repeats until Ctrl+C. `--seconds` bounds wall time, `--speed` changes
replay timing, and `--rate` sets the production sender's per-hand limit (default
100 Hz, maximum 500 Hz). Faster replay can intentionally rate-limit output.
The summary reports inferred and sent frame counts, sender errors, model
identity/hash and recording hash.

The model must authenticate the exact recording glove ID, right hand and
response version. Authentication or inference failure stops replay. Native
resources must match DGlove's current Release metadata. Customer update packages
retain their normal priority through `load_for_glove`; the adapter does not
bypass that selection.

Replay frames carry `simulation=true`, `identity_source=recording`,
`pose_source=model_replay`, `device_sequence_valid=false`, original source
timestamps and wear number. Frame/output sequences increase across loops;
starting another process creates a new sender session ID. Optional newer DGlove
device-timestamp fields are safely ignored by the v1 receiver.

## Live glove

Stop replay, connect the physical right glove in DGlove and enable its normal
UDP/Protobuf output to `127.0.0.1:50051`. Keep the same scene process, or restart
it with `--glove-id` matching the real glove. DGlove owns hardware transport,
channel mapping, filtering and pose inference. The scene receives canonical
right-hand wrist-relative joints and all original palm ADC channels.

The wire format has no absolute wrist tracking. WASD controls the simulated
hand's translation; pose inference controls its finger articulation. The
incoming tactile ADC and simulated contact kPa are independent signals.

## Validation and telemetry

For a bounded run, add `--seconds 35 --summary /tmp/contact-summary.json` and
optionally `--telemetry /tmp/contact-telemetry.jsonl`. Telemetry includes target
and measured joint angles, normal contact force, simulated peak pressure and
bottle position/velocity. Add `--capture-directory /tmp/contact-frames` and
`--capture-every 1` to save operator-view PNGs at simulated one-second intervals;
GUI captures include the tactile overlay and held-key highlight, while headless
captures contain the scene only. `--recorded-lift` adds an explicit scripted upward
motion during recorded fist takes to exercise lifting without keyboard input.
This verification mode labels the HUD `AUTO LIFT` and highlights a virtual W
hold. Normal keyboard subscriptions remain active in the interactive mode.
It does not attach the bottle or provide a grasp constraint.

Use `--status-file /tmp/contact-status.json` for an atomic diagnostic snapshot
updated every second while the scene remains open. Telemetry also records input
identity, sequence and clock fields, raw joint inputs, thumb opposition, per-link
normal forces, and operator reset count. Receiver and sender timestamps remain
distinct; their difference is not a hardware-to-display latency measurement.
Upright telemetry includes progress, active state, measured bottle tilt and hand
mount orientation, so planned motion can be compared with the physical result.
For a long-running interactive scene, `--diagnostic-seconds 180` stops appended
telemetry and screenshots after three minutes while leaving control and the
one-second status snapshot active.

For unattended physics runs, add `--headless --no-hud`. Keep normal pacing for a
live or real-time replay sender. `--unpaced` is intended for controlled offline
physics checks; advancing simulation faster than the separate sender changes
the relationship between wall-time input and simulated dynamics.

Run the CPU tests from the repository root:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  uv run --project tests/python/examples/dayanglove_contact \
  pytest tests/python/examples/dayanglove_contact
```

Transport replay was checked using the local right-hand recording and the
production `dglove._native` inference engine. All 2505 sent frames were accepted
by the v1 receiver, with increasing sequences and no sender errors or dropped
frames in that bounded run. This establishes the recorded inference/UDP
contract; it does not establish physical glove accuracy.

Local validation on 2026-11-27 used Isaac Sim 5.1 and an RTX 5070 Ti Laptop GPU.
The anatomical MANO GUI run accepted every sent datagram, produced pressure
increases from quarter to half to full grip, lifted the bottle approximately
10 cm, and released it under gravity. An isolated native-physics run lifted
approximately 19 cm and held the bottle; setting both materials to zero friction
prevented lifting with the same pose sequence. Abrupt release produced an
approximately 14.5 cm free fall with about 1.3 mm horizontal drift before impact.
The bottle can topple after striking the table. No vertical-axis constraint is
applied. Millimetre-scale capsule/skin contact tolerances remain.

The CPU interaction/skin/UI suite and existing receiver/source regression suite
passed, as did the complete pre-commit hook set with CI's copyright-year skip.
These checks used recorded input, not a connected physical glove.

On 2026-12-01, a physical right glove (`E3277A10477E`, `simulation=false`,
`pose_source=model`) was checked through DGlove's live UDP output. The operator
confirmed pose following, a W-driven lift and release, and R scene reset.
The operator also confirmed physical touch in `Delta ADC` after capturing an
unloaded baseline; the recorded increment reached about 168 ADC counts.
Telemetry measured about 5.7 cm bottle lift with opposing thumb/finger contacts.
A bounded run accepted 49,439 datagrams without invalid frames. This checks
the live input and interaction path; it does not establish anatomical pose
accuracy or calibrated real contact pressure.

## Reuse and model boundaries

| Component | Responsibility |
| --- | --- |
| `RightHandStream` | Validate, order and expire the existing v1 UDP input |
| `JointAngleRetargeter`, `TargetFilter` | Convert wrist-relative joints to bounded hinge targets and filter in simulation time |
| `IsaacHandBackend`, `HandPhysicsConfig` | Build and control a collidable, finite-torque articulation from the loaded rest skeleton |
| `ManoModel`, `ManoSkinDeformer`, `ManoHandSkin` | Load external MANO topology and skin the white surface using measured physical transforms |
| `ContactPressureMap`, `ContactAreas` | Convert simulated normal force to assumed effective-area kPa on the physical channel atlas |
| `MovementInput`, `ContactHud` | Input holds and a fixed camera-facing tactile overlay |
| `BottleScene`, `BottleSceneConfig` | Compose the demonstration table, rigid bottle and lighting |
| `HandInteractionController` | Coordinate source-independent targets, workspace motion and pressure output |

The displayed white hand is the loaded MANO mesh. Its collision representation
is a reduced 20-DOF rigid articulation derived from the same external rest
geometry. The physics joints do not reproduce all 45 MANO pose dimensions, and
the mesh is not a soft-tissue simulation. The retargeter subtracts the loaded
rest-joint reference so natural rest curvature does not become an unintended
closing command. Thumb opposition has its own bounded target range.

Finger segments stop through the rigid-body contact solver; small contact and
solver tolerances are finite. The skin uses the resulting measured transforms,
so a continued closing input increases drive effort rather than independently
closing the displayed mesh through the bottle. The bottle remains a dynamic
body throughout the interaction. No pose-triggered bottle attachment or bottle
teleport is used.

Pressure is an average simulated normal pressure:

```text
pressure_kPa = normal_contact_force_N / effective_contact_area_m2 / 1000
```

Default effective areas are 120 mm² per phalanx and 1200 mm² for the palm.
These are explicit model assumptions, independent of atlas pixel sizes. The
same segment average is assigned to its registered sensor sites; this is not a
resolved per-taxel pressure distribution or calibrated physical pressure.
More closing effort can increase contact load while the finger is blocked;
force limits, contact redistribution and object motion bound that response.
The color scale clips for display; reported kPa values remain unclipped.

Physical friction, geometry, drive gains and contact areas are configurable.
The live check above verifies streaming and demo operation; anatomical pose
accuracy, friction coefficients and effective contact areas remain uncalibrated.
