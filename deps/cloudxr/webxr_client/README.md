<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Isaac Teleop WebXR client

The client is built with React, Three.js and WebXR. It streams VR/AR content
from a CloudXR Runtime server to the browser. For setup and commands, see
[Build WebXR Client](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/webxr.html).

## CloudXR.js SDK

[The download script](../../../scripts/download_cloudxr_sdk.sh) downloads the
CloudXR.js SDK into `deps/cloudxr/`. [package.json](package.json) is configured
to install the SDK from the downloaded local package.

## Production build

Output in `build/`

- `index.html` — entry page
- `bundle.js` — main application (in-VR panel and its font, icons, loaded on first paint)
- `bundle.emulator.js` — desktop XR / IWER stack (DevUI, synthetic environments,
  and related deps), loaded only when emulation is used

## Development build (one-shot)

Outputs to `./build/` with source maps for debugging.
