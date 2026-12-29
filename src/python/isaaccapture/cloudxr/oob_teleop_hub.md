<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Out-of-band teleop control hub

For startup, headset connection and verification, see the [OOB quick start](https://nvidia.github.io/IsaacCapture/main/references/oob_teleop_control.html#quick-start).

## WebSocket protocol

Connect to `wss://<host>:<port>/oob/v1/ws`.
All messages are JSON text frames with `{"type": ..., "payload": ...}`.

### Registration (first message)

```json
{
  "type": "register",
  "payload": {
    "role": "headset",
    "deviceLabel": "Quest 3",
    "token": "<CONTROL_TOKEN>"
  }
}
```

`role` must be `"headset"`. The hub replies with a `hello` message.

```json
{
  "type": "hello",
  "payload": {
    "clientId": "<uuid>",
    "configVersion": 0,
    "config": {"serverIP": "...", "port": 48322}
  }
}
```

### Headset → hub — `clientMetrics`

```json
{
  "type": "clientMetrics",
  "payload": {
    "t": 1712800000000,
    "sampleAgeMs": 125,
    "cadence": "frame",
    "metrics": {
      "streaming.framerate": 72.0,
      "render.pose_to_render_time": 18.5
    }
  }
}
```

One message is sent per cadence per tick, carrying the last known value of every metric
reported so far in that cadence. Metric names are the CloudXR.js `MetricsName` values,
so they match the SDK documentation. The hub stores them as an arbitrary
`{name: value}` map per cadence, so metrics added by a future SDK need no hub change.
`sampleAgeMs` is the elapsed client monotonic time since the last SDK observation
in that cadence. Repeating cached metrics increases their age rather than renewing
freshness. The hub subtracts this age from receipt time, independently of the device's
wall clock. Older clients that omit the field retain receipt-time freshness. They
must be updated to distinguish cached samples from new observations.

### XR presence

Power recovery preserves the browser page and XR session. Awake does not prove
that tracking resumed. The client reports paused/waking/recovery-failed status,
and confirms restored head tracking only after fresh visible XR frames and head
poses. Controller pose ages remain separate. Absent controllers do not imply
that head-only or hand-tracking modes failed.

The hub's `xrPresence` reports these independently of cached SDK metrics.
The `xr` cadence contains `sessionActive`, `generation`, `visibility`
(2 visible, 1 blurred, 0 hidden, -1 unknown), `frameAgeMs`, `headAgeMs`,
`leftAgeMs`, `rightAgeMs`, and controller configuration flags. Client ages
use a monotonic clock and -1 for unknown. The hub exposes unknown ages as null
and adds monotonic receipt age. Session and visibility changes reset freshness.
This heartbeat does not refresh stream-metric timestamps.

### Browser health exchange

After each automated CONNECT, the hub sends
`healthProbe {probeId, lifecycleGeneration}` to a newly registered
browser page. That page answers
`healthReport {probeId, lifecycleGeneration, pageTimestamp, streamStatus,
streamPhase, terminalEventId, terminalDetail, lastMetricsAt, metricCadences}`.
`streamPhase` is one of `idle`, `connecting`, `retrying`, `streaming`,
or `terminal`. A terminal event ID remains stable while that failure is
replayed and changes only for a later, distinct terminal failure. Older clients
that send only the boolean `streamStatus` remain supported. The hub accepts
only the matching probe and generation from the target connection. It uses its
own receive time for freshness. The headset clock is diagnostic only. A
matching reply means the UI, WSS, and bidirectional browser control path are
ready. The lifecycle reports `browser_ready` while waiting for a stream. In USB-local relay
mode, `active` additionally requires `streamStatus=true` and fresh
post-CONNECT client metrics. Coturn listening and ADB rules alone are only
TURN prerequisites.

See the [OOB lifecycle](oob_teleop_lifecycle.md#browser-recovery) for browser recovery, readiness stages and fatal failures.

### Metrics reported per cadence (CloudXR.js 6.3.0)

| Cadence | Metric | Meaning |
| --- | --- | --- |
| `render` | `render.framerate` | Client render rate (FPS), rolling average. |
| `render` | `pose.send_framerate` | Rate at which poses are sent upstream (FPS), rolling average. For teleop this is the rate operator intent reaches the robot. |
| `render` | `latency.xr_pose_age_ms` | Age of the displayed frame's pose at render time. |
| `frame` | `streaming.framerate` | Streamed video rate (FPS), rolling average. |
| `frame` | `streaming.frame_count` | Monotonic count of streamed frames. |
| `frame` | `render.pose_to_render_time` | Pose-to-render latency (ms), rolling average. |
| `frame` | `latency.pose_upload_ms` | Time spent uploading the pose. |
| `frame` | `latency.pose_to_frame_received_ms` | Time from pose send to frame received. |
| `frame` | `frame_pipeline.compositor_skipped_percent` | Share of frames the compositor skipped. |
| `frame` | `frame_pipeline.out_of_order_percent` | Share of frames that arrived out of order. |
| `frame` | `frame_pipeline.mismatched_percent` | Share of frames whose pose did not match the rendered pixels. |
| `network` | `network.streaming_rate_mbps` | Current streaming rate. |
| `network` | `network.available_bandwidth_mbps` | Estimated available bandwidth. |
| `network` | `network.rtt_ms` | Round-trip time. |
| `network` | `network.packet_loss` | Cumulative count of lost packets, not a ratio. |
| `network` | `network.avg_decode_time_ms` | Average video decode time. |
| `network` | `network.quality_score` | Composite network quality, 0-100, the lowest of the three component scores, smoothed. |
| `network` | `network.bandwidth_score` | Bandwidth component of the quality score, 0-100. |
| `network` | `network.network_loss_score` | Loss component of the quality score, 0-100. |
| `network` | `network.latency_score` | Latency component of the quality score, 0-100. |
| `network` | `session.quality` | Overall session quality, 0-4. Also drives the in-XR quality bars. |

The four `network.*_score` metrics run from 0 to 100, with higher scores indicating better quality. Only
`session.quality` uses the SDK's `QualityScore` scale (0 NoData,
1 Unsustainable, 2 Degraded, 3 Good, 4 Excellent).

Metrics are cleared when the stream stops, so a new session never reports the previous
session's last known values.

## HTTP API

All endpoints use **GET** with query parameters on the proxy TLS port.

### `GET /api/oob/v1/state`

Returns the current hub state, including connected headsets, latest metrics
and config version.

```bash
curl -k -H "X-Control-Token: <CONTROL_TOKEN>" https://localhost:48322/api/oob/v1/state
```

After headset registration, before streaming, the response can look like this.

```json
{
  "updatedAt": 1776112022900,
  "configVersion": 0,
  "config": {"serverIP": "<HOST_IP>", "port": 48322},
  "headsets": [
    {
      "clientId": "193f3758-281e-4292-8c36-6541b58963ef",
      "connected": true,
      "deviceLabel": null,
      "registeredAt": 1776112022805,
      "lastSeenAt": null,
      "lastMetricsAt": null,
      "metricsByCadence": {}
    }
  ],
  "lifecycle": {"health": "browser_ready", "state": "ACTIVE"}
}
```

Example response with streaming metrics

```json
{
  "updatedAt": 1712800000000,
  "configVersion": 0,
  "config": {"serverIP": "10.0.0.1", "port": 48322},
  "headsets": [
    {
      "clientId": "abc-123",
      "connected": true,
      "deviceLabel": "Quest 3",
      "registeredAt": 1712799990000,
      "metricsByCadence": {
        "frame": {
          "at": 1712800000000,
          "metrics": {"streaming.framerate": 72.0}
        }
      }
    }
  ]
}
```

### `GET /api/oob/v1/config`

Push config to connected headsets via query parameters.

```bash
curl -k -H "X-Control-Token: <CONTROL_TOKEN>" "https://localhost:48322/api/oob/v1/config?serverIP=10.0.0.5&port=48322"
```

Example response

```json
{
  "ok": true,
  "changed": true,
  "configVersion": 1,
  "targetCount": 1
}
```

Supported query keys are `serverIP`, `port`, `panelHiddenAtStart` and `codec`.
Optional `targetClientId` restricts the push to a single headset (returns 404
if not connected).

### `GET /api/oob/v1/connect`

Releases headset setup on a service started with `--defer-oob-connect`.
Returns `{"connectRequested": true, "alreadyRequested": false}`. Repeating
it is harmless (`"alreadyRequested": true`). A service that was not started
deferred answers 409.

## Authentication

Every hub operation requires a token. Set `CONTROL_TOKEN=<secret>` to choose
it. If it is unset or empty, the hub generates a random token for the session and
prints it in the startup banner. Requests without the token, and WebSocket
`register` frames without it, are rejected. Pass it with each operation.

- For WebSocket, use the `"token"` field in the `register` payload.
- For HTTP, use the `?token=<secret>` query parameter or the `X-Control-Token` header.

An application that embeds `CloudXRService(setup_oob=True)` has no startup
banner. Read the token from `service.control_token` (`None` without
`setup_oob`). It is never written to the logs.

See the [web client’s bookmark authentication](../../../../deps/cloudxr/webxr_client/oob_teleop.md#bookmark-authentication) for token storage, URL exposure and compatibility with older clients.
