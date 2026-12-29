<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Out-of-band teleop setup and recovery

See the [OOB quick start](https://nvidia.github.io/IsaacCapture/main/references/oob_teleop_control.html#quick-start) for the launch commands and manual fallback.

## ADB automation

The `--setup-oob` flag automates headset setup via USB `adb`.

1. **adb devices** selects one ready headset and pins its serial for the service lifetime
2. **am start** opens the teleop bookmark URL in the headset browser with
   the correct `oobEnable=1`, `serverIP`, and `port` parameters
3. **CDP connect** forwards the browser's DevTools socket over `adb`,
   accepts the self-signed certificate interstitial, and clicks CONNECT
   via Chrome DevTools Protocol (`Input.dispatchMouseEvent`)

Streaming and web page access use WiFi, not USB tethering. The headset
reaches the streaming host directly over WiFi. `adb forward` is used only
temporarily during CDP automation to reach the browser's DevTools socket.

## Recovery and progress

Ordinary headset absence, an `offline` or `unauthorized` transport, and
browser recovery failures leave the host running with a degraded OOB status.
The lifecycle retries for 60 seconds at a 5-second cadence, then keeps
observing every 5 seconds. A meaningful device, network, rule, or browser
change opens a fresh 60-second recovery episode. Override the positive,
finite values with `TELEOP_OOB_RECOVERY_TIMEOUT_SEC` and
`TELEOP_OOB_RETRY_INTERVAL_SEC`. Invalid values fail host preflight.

At INFO, OOB progress reports headset waiting and connection, browser readiness,
and streaming loss or recovery. ADB authorization, missing headset Wi-Fi, and
USB-health blocks remain visible with operator action. An unchanged wait for
an absent headset is announced once. Routine setup steps are DEBUG messages.
Progress uses the `isaaccapture.cloudxr.oob_teleop_env.oob-progress` logger.
It remains visible through filters selecting its parent logger, while embedded
applications can also select progress alone.

### Automatic presence recovery

While `--setup-oob` owns the selected headset, automatic power recovery runs
in both Wi-Fi and USB-local streaming, with normal menus or headless clients.
It stops with the OOB service. It requires authorized ADB access to that pinned
device. A network-only connection does not provide automatic wake.

On supported PICO hardware, the live `stk_stk3x1x` wakeup proximity sensor
must report NEAR and Android must report Asleep before a wake request is sent.
FAR, missing sensor data, or sensor privacy leave PICO wake to the operator.
Quest presence probing is currently unsupported. Positively identified Meta/Oculus
headsets retain the existing one-shot wake request before browser automation,
which still waits for confirmed Awake. Unknown devices require manual wake. The worker
rechecks presence before each attempt, confirms Awake afterward, and allows
at most three attempts five seconds apart. A brief Awake bounce does not reset
that budget. Remove and put on the headset again, or press its power button,
after a failed recovery. No headset settings are changed.

See [XR presence](oob_teleop_hub.md#xr-presence) for head tracking, controller poses and the freshness of XR frames.

### Browser recovery

If CONNECT was dispatched but a fresh browser report has not arrived, the
lifecycle remains degraded in `VERIFYING_BROWSER` and continues probing
without clicking CONNECT again. After a USB cable replug, the lifecycle enters
`VERIFYING_EXISTING_BROWSER` and gives the client's configured reconnect loop
time to finish. Fresh post-repair stream metrics return it to `ACTIVE` without
closing, reloading, or navigating the surviving tab. One stable terminal event permits
one same-tab CONNECT click. A full browser launch is reserved for the case where
no usable tab survives the bounded grace period. The lifecycle is the sole
owner of CDP/browser mutations. Its error monitor only reports evidence.

A lost browser/control connection or broken device-side prerequisite starts a
new recovery attempt. See the [browser health exchange](oob_teleop_hub.md#browser-health-exchange)
for the probe and reply and the [web client build requirements](../../../../deps/cloudxr/webxr_client/oob_teleop.md#browser-health-support) for local bundles.

## Lifecycle status

The same redacted lifecycle snapshot appears in `service status`, through
`CloudXRLauncher.oob_status()`, and at
`<cloudxr-install-dir>/run/oob_status.json`. A normal shutdown removes the
status file. The `selectedSerial` and `explicitSerial` fields identify the
session's headset selection, and `ignoredSerials` lists other observed ADB
devices (up to eight display-safe serials). Selection is scoped to the current
service session. A previous status file never pins a new session.

### Readiness

- `socketBound` means the WSS listener is serving.
- `transportReady` means the selected headset's network and, in USB-local
  mode, TURN and reverse rules have been verified.
- `clientLoaded` means the browser's CONNECT control is actionable or a
  matching browser health report was received.
- `connectDispatched` records a host CONNECT click.
- `streamConfirmed` requires a streaming report with fresh metrics.

`readinessStage` and `readinessSince` show the latest
milestone and when it was entered. `lastMetricsAt` is the latest metric observation
time in host epoch milliseconds, derived from receipt time minus sample age.
`lastSeenAt` remains the browser message receipt time. The launcher accepts `streamConfirmed`
only while those metrics and the lifecycle status are less than five seconds
old. Recovery can move the stage backward, and a surviving browser can resume
a stream without another host CONNECT click.

`CloudXRLauncher.wait_for_oob_stage("streamConfirmed", timeout_sec=90)`
waits for live status and raises on a fatal worker failure or timeout. Call it
after creating the OpenXR session when the application needs a confirmed
headset stream before announcing startup. Starting the standalone CloudXR
service confirms its listener only. Headset setup continues with bounded
retries and is visible through the OOB status.

### Fatal failures

If the OOB lifecycle worker or listening WSS proxy exits unexpectedly, the
service publishes a terminal snapshot with `health=fatal` and `state=FATAL`,
clears readiness and streaming flags, and stops the runtime. Unlike a normal
shutdown, it retains `oob_status.json` so `service status` can show the
failure reason after the runtime stops. Foreground `service run` prints one
actionable `OOB stopped` message and exits nonzero. The per-session WSS
log contains the worker traceback, or a clear message if the worker returned
without an exception. This also applies in hub-only mode. A blocked status
writer does not keep the runtime alive after a fatal worker exit. A writer
stall can delay the status file update. The in-memory fatal snapshot remains
available while the service process is running. An intentional shutdown does
not create a fatal snapshot.

## USB-local mode (`--setup-oob --usb-local`)

`--usb-local` routes teleop signalling, the web client, and WebRTC media
over the USB cable on the headset's loopback via `adb reverse`. It requires
`--setup-oob` because the OOB hub is the only path that delivers TURN relay
configuration to the client (without it the headset has no way to discover the
coturn endpoint). See the [USB-local launch command](https://nvidia.github.io/IsaacCapture/main/references/oob_teleop_control.html#usb-local-mode-setup-oob-usb-local).

### Launcher startup and repair

1. Pre-flights host tools, ports, and static assets. It can start with no
   headset attached.
2. Resolves the WebXR static directory from
   `TELEOP_WEB_CLIENT_STATIC_DIR` (default `~/.cloudxr/static-client`)
   and syncs missing `index.html`, `bundle.js`, and `bundle.emulator.js` from
   the published client (see [Build WebXR Client](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/webxr.html)).
3. Serves that directory at `https://localhost:48322/client/` on the WSS
   proxy's existing TLS listener.
4. After the selected headset is ready, checks its non-loopback network,
   starts/verifies coturn, and creates `adb reverse` rules for 48322
   (WSS and static UI), 49100 (backend), and 3478 (TURN).
5. Launches the teleop URL and clicks CONNECT via CDP. After cable loss,
   replugging the same serial first rebuilds all three reverse rules, verifies
   coturn, and repairs CDP forwarding without mutating a surviving browser tab.
   The WebXR client owns its bounded reconnect attempts. Fresh post-repair
   stream metrics resume the existing session as described in
   [Browser recovery](#browser-recovery).

ADB loss, missing reverse rules, TURN failure or restart, and control/CDP/stream
transport loss all enter this preservation-first repair path. While preserving
an active browser, the launcher checks recovery prerequisites at most once per
second instead of waiting for the ordinary five-second observation cadence.

### Browser storage and caching

In `--usb-local` mode the launcher also wipes localStorage / IndexedDB /
cookies / HTTP cache for the teleop UI origin (`https://localhost:<proxy_port>`)
once for the selected session — the SDK and web client both cache settings
(e.g. `general.iceTransportPolicy` for ICE transport policy,
`cxr.isaac.teleopPath` for the last-used project) in localStorage, and a
stale value can silently win over a fresh URL param. The origin is owned
by the launcher so clearing it has no collateral effect. The step is a
no-op when the headset browser isn't running yet.

USB-local static responses use `Cache-Control: no-store`. Before each local-client
CONNECT, CDP reloads the page with HTTP caching disabled so a previously cached
`bundle.js` cannot mask the updated client.

### Network checks

Wi-Fi must stay associated on the headset throughout the
session, even in `--usb-local` mode. No teleop traffic actually flows
over Wi-Fi — every byte goes over the USB cable via `adb reverse` —
but Chromium's WebRTC `rtc::NetworkManager` excludes loopback
interfaces when enumerating networks for ICE. If the only active
network on the headset is `lo`, ICE gathering hangs at `gathering`
forever (no local candidates emitted, no error fires) until the CloudXR
session times out with "No local connection candidates" (0xC0F2220F).

Associate the headset with any Wi-Fi network and retry.
Internet is **not** required — a phone hotspot with no SIM works, an
open AP you never authenticate to works. The packets still route over
USB (the kernel short-circuits loopback regardless of source
interface). The Wi-Fi interface just needs to *exist* with an IP so
WebRTC's enumeration is non-empty.

The lifecycle checks this via `adb shell ip -o -4 addr show` after the
host is listening. A successful command with no non-loopback interface
reports a network block. A failed ADB command reports cable/transport loss
and never claims that Wi-Fi dropped. Wi-Fi restoration resumes recovery.
