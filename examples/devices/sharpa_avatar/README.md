<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 Avatar SDK contributors. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sharpa AvatarExo Glove Visualization Example

Live OpenXR hands from Sharpa AvatarExo Gloves in the browser, plus pinch haptic.
CloudXR and `avatar_hand_plugin` start with the example unless you opt out.

```text
gloves -> avatar_hand_plugin -> TeleopSession -> visualization and haptics
```

The C++ plugin and Avatar SDK stay under
[`src/plugins/sharpa_avatar`](../../../src/plugins/sharpa_avatar/README.md).
Install them first, then run this example against the installed plugin.

## Run

Run the last two commands in a venv set up as in [Running an example](../../README.md#running-an-example).

```bash
./src/plugins/sharpa_avatar/install_avatar_sdk.sh
cmake -B build \
  -DBUILD_PLUGIN_SHARPA_AVATAR=ON \
  -DAVATAR_SDK_ROOT=/opt/avatar-sdk
cmake --build build --parallel
cmake --install build
uv pip install -e ./examples/devices/sharpa_avatar --no-sources
python -m isaaccapture_examples.sharpa_avatar --print-health
```

Open the URL it prints (default <http://127.0.0.1:8080>). The left hand is cyan
and the right hand is orange. The terminal reports the OpenXR hands plus the
22-DoF RAW and ROBOT joint streams. Bringing a fingertip close to the thumb
vibrates that finger. Ctrl+C stops it.

If the plugin binary is missing, run the SDK install and top-level CMake commands
above first. `uv pip install -e` pulls `viser`; CloudXR comes from the
`isaaccapture[cloudxr]` extra.

## Options

```text
--no-haptic                   disable pinch feedback
--no-viz                      terminal + haptic only (no browser view)
--print-health                print Sharpa device health initially and on changes
--host / --port               viser bind (default 127.0.0.1:8080)
--no-launch-plugin            connect to an already running plugin
--no-launch-cloudxr-runtime   connect to an already running CloudXR runtime
--world-frame                 display the unmodified OpenXR poses
--plugin-search-path DIR      directory that contains sharpa_avatar/
```

## Behavior

`live_view.py` launches the plugin through `TeleopSession`, reads `/hand/left`
and `/hand/right` plus the RAW/ROBOT joint collections, and draws both
skeletons in a stable local frame (the gloves have no world-space wrist). Pass
`--world-frame` to skip that placement.

Pinch haptic uses the same per-finger `HapticSink` path as the generic glove
example, targeted at collection `avatar_glove_haptic`.
