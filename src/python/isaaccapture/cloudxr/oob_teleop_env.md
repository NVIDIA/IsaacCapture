<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Out-of-band teleop environment variables

See the [OOB quick start](https://nvidia.github.io/IsaacCapture/main/references/oob_teleop_control.html#quick-start) for host setup and the headset bookmark.

## Proxy, hub and streaming host

| Variable | Description |
| --- | --- |
| `PROXY_PORT` | WSS proxy port (default `48322`). Also the hosted `/client/` origin for both `--host-client` and `--usb-local`. The page and signaling share this socket. In `--usb-local` mode `adb reverse` maps it to the headset. |
| `CONTROL_TOKEN` | Auth token for hub access. A random per-session token is generated if unset |
| `TELEOP_STREAM_SERVER_IP` | Override the auto-detected LAN IP in hub initial config |
| `TELEOP_PROXY_HOST` | Override the LAN IP used for headset bookmark URLs |
| `TELEOP_WEB_CLIENT_BASE` | Override the web client origin URL |
| `TELEOP_STREAM_PORT` | Override the signaling port (default same as proxy port) |

## Web client bookmarks

| Variable | Description |
| --- | --- |
| `TELEOP_CLIENT_CODEC` | Default video codec for headset bookmarks |
| `TELEOP_CLIENT_PANEL_HIDDEN_AT_START` | Hide control panel on load (`true` / `false`) |
| `TELEOP_CLIENT_IMMERSIVE_MODE` | WebXR session mode (`vr` or `ar`). PICO 4 Ultra needs `vr`. |
| `TELEOP_CLIENT_REFERENCE_SPACE` | XR reference space (`auto`, `local-floor`, `local`, `viewer` or `unbounded`). Pin it to compare replays across runs. |
| `TELEOP_CLIENT_REPLAY_PACING` | Set replay pacing to `frame` (one recorded frame per XR frame, independent of server speed) or `time`. |
| `TELEOP_CLIENT_SHOW_RECORDING_CONTROLS` | Enable the recording and replay controls (`true` / `false`). |
| `TELEOP_CLIENT_ROUTE` | HashRouter fragment appended to the bookmark URL. Default empty (no fragment — the web client picks its own landing route). Set to e.g. `/real/gear/dexmate` to force a specific route. A leading `#` is stripped automatically. |

## Headset setup

### `TELEOP_OOB_HUB_ONLY`

Set to any non-empty value (e.g. `1`) to start the OOB hub
without any `adb` interaction. The hub starts normally and
accepts WebSocket connections, but the launcher skips
`adb devices`, `adb shell` wakefulness checks, CDP port
forwarding, and the automated browser open + CONNECT click.
Useful in environments where `adb` is unavailable or
unreliable (CI, containers, wireless-only setups). The operator
must open the teleop page on the headset manually with the
correct `oobEnable=1&serverIP=<HOST>&port=<PORT>` parameters.
Has no effect without `--setup-oob`. **Not compatible with** `--usb-local` — hub-only
mode supports WiFi setup only. The launcher rejects the
combination at startup.

### `ANDROID_SERIAL`

Pin the intended headset before starting OOB when more than one ADB
transport is visible. Without it, the first observation must contain
exactly one serial. That serial is pinned even while `unauthorized`
or `offline`. An ambiguous first observation fails with a restart
instruction, rather than selecting by list order or by which device
becomes ready first. Every device command then uses `-s <serial>`.
If the selected serial disappears or loses authorization, the service
waits for it and ignores later devices. Once accessible, the selected
device must identify as a Meta Quest or PICO headset through Android
manufacturer/brand and a nonempty model property. Connect a supported
HMD and set `ANDROID_SERIAL` if the wrong device was selected.
Before each new browser launch, ADB must confirm
`mWakefulness=Awake`. Wear or unlock the headset (or cover its
proximity sensor) when the service reports that it is asleep.

### `TELEOP_OOB_RECORDING`

Select a recording in the client before CONNECT. Use a host path, pushed to
the headset, or `latest`, the newest
`isaacteleop-input-recording*.json` (the client's Save name) in its
Download folder.
Starting the replay is left to the operator. Unset by default.

### `TELEOP_HEADSET_BROWSER_PACKAGE`

Headset browser package. Unset, the vendor's browser is used. On PICO,
set `com.pico.browser`. In hand-tracking mode the OS holds VR from
non-system browsers behind a "requires controllers" dialog.

## Recovery and reconnects

### `TELEOP_OOB_RECOVERY_TIMEOUT_SEC`

Positive finite recovery-episode duration in seconds (default `60`).
Expiry changes to observation mode. It never stops the host. If this is
shorter than the browser reconnect budget, the host caps browser grace
early enough to leave one retry interval for a bounded fallback.

### `TELEOP_OOB_RETRY_INTERVAL_SEC`

Positive finite retry and observation interval in seconds (default `5`).

### `TELEOP_CLIENT_RECONNECT_MAX_ATTEMPTS`

Non-negative number of browser-local reconnect attempts (default `10`).
The WebXR client's stream reconnect loop is opt-in — off unless an
explicit `reconnectEnabled=true` URL param or the 2D debug UI's
checkbox turns it on — and OOB has no way to know which, so the host
always waits out this budget before taking over, whether or not the
client is actually retrying. The value is also included in the
generated headset URL.

### `TELEOP_CLIENT_RECONNECT_DELAY_MS`

Non-negative delay between browser-local attempts in milliseconds
(default `3000`). The host derives its bounded recovery grace from
this value and the maximum-attempt count.

## USB-local ports

| Variable | Description |
| --- | --- |
| `USB_BACKEND_PORT` | CloudXR backend port the headset reaches via `adb reverse` in `--usb-local` mode (default `49100`). |
| `USB_TURN_PORT` | coturn TURN-server port for WebRTC ICE relay in `--usb-local` mode (default `3478`). `adb reverse`-mapped to the headset. |
