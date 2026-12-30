<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Out-of-band teleop in the WebXR client

For the host command and manual headset connection, see the [OOB quick start](https://nvidia.github.io/IsaacCapture/main/references/oob_teleop_control.html#quick-start).

## Web client integration

The web client connects to the hub when the page URL contains
`oobEnable=1` plus `serverIP` and `port`.

```text
https://nvidia.github.io/IsaacCapture/client/main/?oobEnable=1&serverIP=10.0.0.1&port=48322#?controlToken=<CONTROL_TOKEN>
```

The client builds `wss://{serverIP}:{port}/oob/v1/ws` for the following steps.

1. Register as role `"headset"`
2. Report `clientMetrics` periodically (default every 500 ms)
3. Receive `config` pushes from the operator

## URL query parameter overrides

On page load, URL parameters can override settings restored from
`localStorage`. The client applies these values to the form without saving
them. Examples:

- `serverIP` — CloudXR server IP address
- `port` — CloudXR server port
- `codec` — video codec
- `panelHiddenAtStart` — hide the control panel on load

For the full list of form overrides, see the entries with an `elementId` in
[`params.ts`](src/config/params.ts). The client skips values rejected by a
parameter's validator.

When no URL override is present, form fields restore from `localStorage`.
A saved device profile other than `Custom` is re-applied from the current
profile table at startup, so profile default updates (frame rate, bitrate, codec)
reach returning clients. Only `Custom` keeps manually edited values.

## Bookmark authentication

The headset bookmark carries the token in the URL fragment
(`#<route>?controlToken=<secret>`), which the browser never sends in a
request or `Referer`. The web client moves it into `sessionStorage` for that
tab and removes it from the address bar, so reloads keep working. Treat bookmark
URLs as secrets because the fragment is visible to the page, to `adb` command
arguments and to anyone who sees the URL.

A client build predating fragment support only reads `?controlToken=` from the
query and will not authenticate against a fragment bookmark. With
`--host-client` and `--setup-oob`, the host refuses a cached `bundle.js` that
lacks fragment support. Rebuild `deps/cloudxr/webxr_client` and point
`TELEOP_WEB_CLIENT_STATIC_DIR` at the build output. A hand-built
`?controlToken=` query link still works, but that URL has already been sent in
the request.

## Browser health support

Production webpack emits `bundle.js` (main app, including the in-VR panel and
its font) and `bundle.emulator.js` (desktop emulation only).

The browser bundle must implement `healthProbe` /
`healthReport`. An older non-empty
`TELEOP_WEB_CLIENT_STATIC_DIR/bundle.js` is not replaced automatically. OOB
startup checks for the protocol and fails with an asset diagnostic if the local
bundle is too old. For source-tree testing, run
`npm run build` in `deps/cloudxr/webxr_client` and point
`TELEOP_WEB_CLIENT_STATIC_DIR` at its `build` directory before starting
the service.

See the [hub protocol](../../../src/python/isaaccapture/cloudxr/oob_teleop_hub.md#browser-health-exchange) for the health messages and stream phases.

## CONNECT capability checks

The web client's capability check (`App.tsx`) sets the button
label to `CONNECT (capability check failed)` and disables it when a
required feature is missing (WebGL2, `requestVideoFrameCallback`,
immersive-VR support). ADB automation detects this and aborts instead of
clicking a dead button.

Open the teleop URL on the headset manually and read the
`errorMessageBox` — it names the specific missing capability. Common
causes include launching in WebLayer instead of Meta Quest Browser (no WebXR
support → IWER fallback silently activates) and WebGL2 disabled by device
policy.
