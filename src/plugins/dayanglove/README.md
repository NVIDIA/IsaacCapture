<!--
SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

![DAYANGlove hand pose, surface tactile heatmap, and particle tactile heatmap](dayanglove-effect-github.png)

<h1 align="center">DAYANGlove for Isaac Capture</h1>

<p align="center"><strong>Capture hand pose and palm tactile data from a liquid-metal sensing glove.</strong></p>

<p align="center">
  <img alt="Platform: Linux" src="https://img.shields.io/badge/Platform-Linux-315A84">
  <img alt="Python 3.11 or newer" src="https://img.shields.io/badge/Python-3.11%2B-315A84">
  <img alt="Plugin license: Apache 2.0" src="https://img.shields.io/badge/Plugin-Apache%202.0-315A84">
</p>

---

## Overview

DAYANGlove is a device integration plugin for NVIDIA Isaac Capture that provides
access to hand pose and palm tactile data from a custom liquid-metal tactile
glove. The external DGlove application communicates with the glove, processes
sensor data, and estimates hand pose. It sends Protobuf frames over UDP. The
plugin validates the incoming frames and publishes them as FlatBuffers
`DAYANGloveFrame` records for downstream applications. The illustration shows hand pose, a continuous surface heatmap, and a particle heatmap from left to right.

<table align="center" width="480">
<tr><td width="480">

[VIDEO_URL](https://github.com/user-attachments/assets/7fcf5024-e2e7-4618-b48a-7b1e5c86c827)

</td></tr>
</table>

The operator wears a DAYANGlove to control a simulated MANO hand in Isaac Sim. When the fingers touch the bottle, collision constraints limit further closing. Squeezing harder can increase the contact load within the finger actuators’ torque limits. Contact friction lets the hand grasp and lift the bottle. When the hand opens, the bottle falls under gravity. The tactile map stays fixed on screen as the hand moves. It can show simulated normal contact pressure (kPa), raw tactile readings from the glove (ADC), or changes in ADC relative to an unloaded baseline, so viewers can see how the readings change from light touch to a firm grasp.

### Run the demo

#### Start the Isaac Sim scene

Install Isaac Sim 5.1. For the MANO hand shown in the video, obtain the DGlove
resources `source_assets.npz` and `mano_faces.npz`. The demo receives UDP
directly and runs without CloudXR. In the first terminal, run these commands
from the Isaac Capture repository root. Set the first two paths to your Isaac
Sim installation and the directory containing both MANO files.

```bash
ISAAC_SIM_ROOT=/path/to/isaac-sim
MANO_ASSETS_DIR=/path/to/DGlove/src/dglove/assets
DEMO_DEPS=$(mktemp -d "${TMPDIR:-/tmp}/dayanglove-deps.XXXXXX")

"$ISAAC_SIM_ROOT/python.sh" -m pip install --target "$DEMO_DEPS" protobuf==5.29.5
```

For a first-run check, start the scene without a window. It exits after 120
physics steps and writes `"physics_steps": 120` to `scene-summary.json`.

```bash
"$ISAAC_SIM_ROOT/python.sh" examples/dayanglove_contact/run.py \
  --python-deps "$DEMO_DEPS" --mano-assets-dir "$MANO_ASSETS_DIR" \
  --headless --no-hud --steps 120 --summary "$DEMO_DEPS/scene-summary.json"
```

Launch the interactive scene in the same terminal.

```bash
"$ISAAC_SIM_ROOT/python.sh" examples/dayanglove_contact/run.py \
  --python-deps "$DEMO_DEPS" --mano-assets-dir "$MANO_ASSETS_DIR" \
  --host 127.0.0.1 --port 50051
```

To use the built-in simplified hand, replace
`--mano-assets-dir "$MANO_ASSETS_DIR"` with `--proxy-hand` in the scene commands.
Wait for `DAYANGlove contact demo ready`, then use one of the two input methods
below. Keep port `50051` available for the demo receiver. If the CloudXR plugin's
`source.py` or standalone `receiver.py` is already listening on that port, stop
it or use a different port for the demo and its sender.

#### With a glove: connect a physical right glove

Stop any running replay. Connect a right-hand glove in DGlove and enable its
UDP/Protobuf output. When DGlove and Isaac Sim run on the same machine, send to
`127.0.0.1:50051`. Open your hand when prompted by the overlay to begin control.

#### Without a glove connected: replay a recording

**Prepare the recording and model.** Use a completed GloveStudio guided capture
of a right-hand glove. The HDF5 file contains timestamps and raw ADC readings
from the back of the hand and palm, grouped by recorded gesture. The filename
can be anything. If you can record a session, complete and save the guided
capture in GloveStudio. On Linux, recordings are stored under
`~/.local/share/GloveStudio/sessions`. Otherwise, obtain a completed recording
and the matching DGlove model from the team or provider that collected it.
These replay resources are distributed separately from Isaac Capture.

Use a DGlove source environment with its native inference core built and Python
packages `numpy` and `h5py` available. The environment must be able to load an
authenticated model for the recording's glove ID, right hand and response
version. Replay uses that model to infer finger poses from the recorded sensor
data and sends them to the scene over UDP.

**Check the recording in a second terminal.** Leave Isaac Sim running in the
first terminal. In a second terminal, change to the Isaac Capture repository
root. Set `DGLOVE_ROOT` to your DGlove source checkout, adjust `DGLOVE_PY` if you
use another DGlove Python environment, and set `RECORDING` to your HDF5 file.
`--list-trials` checks the file and lists the available gesture IDs and HDF5
group keys. It only reads the file and does not load a model or send data.

```bash
DGLOVE_ROOT=/path/to/DGlove
DGLOVE_PY="$DGLOVE_ROOT/.venv/bin/python"
RECORDING=/path/to/my-right-hand-session.h5

"$DGLOVE_PY" examples/dayanglove_contact/replay_dglove.py \
  --recording "$RECORDING" --list-trials
```

**Start replay from the second terminal.** The default sequence is
`open all_quarter all_half fist_outside open`. If your recording uses different
gesture IDs, append `--trials` followed by the IDs in the desired order. If an
ID occurs more than once, use the unique group keys shown by `--list-trials`.

```bash
"$DGLOVE_PY" examples/dayanglove_contact/replay_dglove.py \
  --dglove-root "$DGLOVE_ROOT" --recording "$RECORDING" \
  --host 127.0.0.1 --port 50051 --cycles 0 \
  --summary /tmp/dglove-replay-summary.json
```

`--cycles 0` repeats until you press Ctrl+C. Use `--cycles 1` for one pass,
`--seconds` for a time limit, or `--speed` to adjust playback speed. `--rate`
sets the maximum sending rate for one hand (100 Hz by default, up to 500 Hz).
To exercise lifting during recorded fist gestures, add `--recorded-lift` to
the Isaac Sim launch command. Otherwise, use `W` to lift while the scene has
keyboard focus.

#### Scene controls

- Hold `W` or `S` to move up or down, and `A` or `D` to move left or right.
- Press `R` or select `Reset scene` to reset the hand and bottle.
- Press `U` or select `U Upright bottle` while the hand touches a tilted bottle
  to run the upright assist.
- The tactile map shows simulated normal contact pressure in kPa by default.
  Select `Glove ADC` for raw readings. To see changes from light touch with a
  real glove, unload the glove and select `Set ADC baseline (unloaded hand)`
  to display `Delta ADC`.

## Data

- **45** local MANO axis-angle components in radians.
- **21** wrist-relative 3D joint positions in metres.
- **210** raw palm tactile ADC channels.

## Quick start

1. Build the plugin on Linux with `-DBUILD_PLUGIN_DAYANGLOVE=ON`.
2. Start CloudXR, load its exported environment, and launch the DAYANGlove plugin.
3. Connect the glove in the DGlove application and enable UDP output. If the
   application and plugin run on the same machine, send data to
   `127.0.0.1:50051`. If you change the port, use the same port in the application
   and receiver. Run `dayanglove_reader` to inspect the published frames.

See the [setup and usage guide](USAGE.md) for commands, UDP diagnostics, and
synthetic tests.

**Validation:** The plugin was built and tested locally on Linux. An end-to-end
CloudXR test recovered all 240 synthetic frames. Live hardware validation of
that CloudXR publisher/reader path remains pending. The direct UDP-to-Isaac-Sim
demonstration has separate
[validation results](https://github.com/wmyuan97/IsaacCapture/blob/DAYANGlove/examples/dayanglove_contact/README.md#validation-and-telemetry).

## MANO citation

The simulated hand shown in the demo uses the MANO model developed at the Max
Planck Institute for Intelligent Systems.

Javier Romero, Dimitrios Tzionas, and Michael J. Black. 2017.
[Embodied Hands: Modeling and Capturing Hands and Bodies Together](https://doi.org/10.1145/3130800.3130883).
*ACM Transactions on Graphics (SIGGRAPH Asia)*, 36(6), Article 245.
