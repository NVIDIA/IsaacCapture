<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# remote_device_bridge

Building, starting and running the bridge are on the docs page [Remote Device
Bridge](https://nvidia.github.io/IsaacCapture/main/references/remote_device_bridge.html).
This README holds the bridge's options, behavior and status fields, and the detail a plugin author
or a tool writer needs. The manual test tools, `remote_hand_sender_synthetic` included, are in
[tools/README.md](tools/README.md).

Contents:

- [Architecture](#architecture)
- [Options](#options)
- [Behavior and limits](#behavior-and-limits), with [Wrist poses](#wrist-poses)
- [Status output](#status-output)
- [Wire protocol](#wire-protocol)
- [Stats CSV](#stats-csv)
- [Plugin status line](#plugin-status-line)
- [Add `--remote` to a plugin](#add---remote-to-a-plugin)
- [Build limits of `--remote`](#build-limits-of---remote)

## Architecture

| Role | Software | What it does |
| --- | --- | --- |
| **Device plugin** (device machine) | A plugin started with `--remote`, such as [MANUS](https://nvidia.github.io/IsaacCapture/main/device/hand_tracking/manus.html) (`manus_hand_plugin`) | Reads the device, sends its samples to the bridge, and receives wrist poses back. MANUS sends hand joints and sensor (schema) samples. |
| **Bridge** (workstation) | `remote_device_bridge` | Listens for plugins and starts one bridge child process per plugin. Each child pushes that plugin's data into the Isaac Capture session. |
| **Isaac Capture session** (workstation) | An OpenXR application, for example one built on [TeleopSession](https://nvidia.github.io/IsaacCapture/main/teleop/teleop_session.html), and the runtime it uses | Receives the pushed samples, provides the wrist poses, and reads the data as if the plugin were local. |

Schema samples are the FlatBuffer samples a plugin pushes through its session's schema channel.
Device data other than hand joints travels this way.

The bridge is a standalone executable, not a device plugin. Start it by hand or from your own service
before the plugins. The transport sits behind an interface in the code, so it can be replaced on both
the bridge and the plugin side with one that meets a deployment's performance and security needs.

## Options

An unknown flag or a bad value stops
`remote_device_bridge` with exit status 1.

| Flag | Default | Meaning |
|---|---|---|
| `--listen=<host>[:<port>]` | `0.0.0.0:47500` | Address to listen on. Give an interface address to accept plugins on that interface only. |
| `--max-clients=<n>` | `8` | Plugins served at once, at least 1. A further plugin is refused. |
| `--max-sample-age-ms=<n>` | `250` | Drop a sample older than this instead of pushing it. `0` turns the check off. |
| `--max-schema-bytes=<n>` | `32768` | Largest schema sample size a plugin may open a channel for, at least 1. The default is the largest size known to work. Whatever this is set to, a plugin sends no schema sample larger than 8388564 bytes. |
| `--clock-source=two-way\|one-way` | `two-way` | How plugin timestamps are mapped to the workstation clock. `two-way` measures round trips and falls back to `one-way` when the plugin does not answer; `one-way` includes the smallest network delay. |
| `--stats-csv=<path>` | off | Write one row per pushed sample to `<path>`, emptied at start (see [Stats CSV](#stats-csv)). |
| `--help`, `-h` | | Print usage and exit. |

A plugin's `--remote=<host>[:<port>]` uses port 47500 when it names none. An IPv6 address needs brackets when it has
a port, as in `--remote=[2001:db8::10]:47500`. The default `--listen` address is IPv4 only; for plugins that connect
over IPv6, start the bridge with `--listen=[::]`.

`remote_hand_sender_synthetic` takes `--remote` the same way; [tools/README.md](tools/README.md) lists its other
flags with their defaults and ranges.

## Behavior and limits

- The bridge serves up to `--max-clients` plugins at once and refuses further ones. A plugin that exits ends only its
  own bridge child, and a plugin that connects again after that child has exited is admitted at once.
- A left or right hand is accepted from one plugin at a time, through the bridge or locally on the workstation: a
  second plugin that sends the same hand keeps its other data streaming, but that hand is refused.
- A schema channel whose sample size is above `--max-schema-bytes` is refused; the plugin's other channels keep
  streaming.
- The bridge maps each sample's timestamp to the workstation clock, pushes only the newest waiting sample of each
  channel, and drops samples older than `--max-sample-age-ms`.
- The plugin connects once, at startup, and does not reconnect. It waits up to 30 s for the bridge to accept it,
  because the bridge answers only once the plugin's OpenXR session exists. If it cannot start (no bridge answers, or
  the bridge refuses it), the MANUS plugin logs a warning and keeps running without pushing; started with
  `--plugin-root-id` (device monitoring), it stops instead. If the bridge goes away later, every push fails and the
  MANUS plugin exits with status 1 at its next hand or sensor push.
- Stopping the bridge with Ctrl+C or `SIGTERM` stops every bridge child.
- Remote mode carries no haptic feedback: with `--remote` the MANUS plugin serves only the `human` and `sensors` data
  sets and rejects `haptic`.
- The bridge needs no change to the runtime or to the application.
- The link is plain TCP, meant for a local network and for testing, with no authentication and no encryption.
  Anything that reaches the bridge's port can push hand data into the runtime, and anything on the path can read
  the samples. Use the bridge on a trusted network only.

### Wrist poses

The bridge sends the workstation's wrist poses, from headset hand tracking or controllers, to the plugin at 90 Hz,
and the MANUS plugin places the hand joints with them. Without a headset or controllers the poses are not valid: the
MANUS plugin then keeps the last valid pose and marks the joints as not tracked. A pose that no newer one replaces
within 250 ms is reported as not tracked.

## Status output

At startup the bridge logs its settings in a `listening on` line. Then, every 5 s, it logs one status line per plugin;
counts cover the last 5 s. With `remote_hand_sender_synthetic` (two hands at 90 Hz, no headset) a line
reads as follows, without the usual prefix of time, level, logger and process ID:

```text
[bridge c1] 5s: rx hand=900 schema=0 | applied=900 coalesced=0 stale=0 queue_max=2 | tx wrist=900 | age_ms p50=0.1 p99=0.4 max=3.3 | rtt_ms min=0.0 last=0.0 | offset_ms=0.001 clock=two-way
```

| Field | Meaning |
|---|---|
| `[bridge c<N>]` | Connection number, counted from 1 since the bridge started; refused connections count too. |
| `rx hand`, `schema` | Samples received, including samples on a refused channel, which are never pushed. |
| `applied` | Samples pushed into the runtime. |
| `coalesced` | Samples skipped because a newer sample of the same channel arrived before they were pushed. |
| `stale` | Samples dropped because they were older than `--max-sample-age-ms`. |
| `queue_max` | Most received messages waiting at once to be applied. |
| `tx wrist` | Wrist poses sent. |
| `age_ms p50 p99 max` | Milliseconds from a sample's mapped time to its age check; `-` when no sample was checked. |
| `rtt_ms min last` | Smallest and latest clock round trip, in milliseconds; `-` with `clock=one-way`. |
| `offset_ms` | Workstation clock minus plugin clock, in milliseconds. |
| `clock` | `two-way` or `one-way`: the clock mapping in use. |

## Wire protocol

The header files are the definition: frames in
[`session/inc/remote_plugin_session/protocol_frame.hpp`](session/inc/remote_plugin_session/protocol_frame.hpp),
payloads in
[`session/inc/remote_plugin_session/protocol_payloads.hpp`](session/inc/remote_plugin_session/protocol_payloads.hpp),
with the field order in [`session/protocol_payloads.cpp`](session/protocol_payloads.cpp). This text follows them;
where they differ, the code is right.

This section describes wire version 1. Frames are sent back to back on
one TCP connection per plugin. Every integer and float is little-endian. A frame is a 24-byte header followed by its
payload, which is at most 16 MiB. The plugin side sends no sample frame larger than 8 MiB (see
[Plugin status line](#plugin-status-line)).

Both ends must be built from the same source. On a mismatch the plugin logs
`protocol: peer speaks protocol version <v>, this build speaks version <n>; rebuild the sender and the bridge from the same source`.

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | Magic `0x30535052` (`RPS0`) |
| 4 | 1 | Frame type |
| 5 | 1 | Protocol version, `1` |
| 6 | 2 | Channel ID; `0` is the session itself |
| 8 | 4 | Sequence number |
| 12 | 4 | Payload size in bytes |
| 16 | 8 | Send time: the sending side's `CLOCK_MONOTONIC` in nanoseconds, stamped when the frame is written to the socket |

In payloads, `str` is a u32 length followed by that many bytes, `bool` is a u8 of 0 or 1, `hand` is a u8 (0 left,
1 right), and `pose` is 7 f32: orientation x, y, z, w, then position x, y, z.

| Type | Name | Direction | Payload |
|---|---|---|---|
| 1 | `HELLO` | plugin → bridge | `str` app name, `bool` schema push, `bool` hand push, `bool` wrist pull; with wrist pull: u8 mode (0 auto, 1 hand tracking, 2 controller), `pose` left and `pose` right aim-to-wrist offset |
| 2 | `HELLO_ACK` | bridge → plugin | `bool` accepted, `str` reason |
| 3 | `OPEN_HAND` | plugin → bridge | `hand` |
| 4 | `OPEN_SCHEMA` | plugin → bridge | `str` collection ID, u64 maximum sample size, `str` tensor identifier, `str` localized name, `str` app name |
| 5 | `OPEN_PULL` | plugin → bridge | none. Opens the session's one pull channel; `WRIST_SAMPLE` flows on it only if `HELLO` asked for wrist pull. A second `OPEN_PULL` ends the session. |
| 6 | `CLOSE` | plugin → bridge | none; closes the header's channel |
| 7 | `HAND_SAMPLE` | plugin → bridge | i64 sample time, then 26 joints of u64 location flags, `pose`, f32 radius (1048 bytes) |
| 8 | `SCHEMA_SAMPLE` | plugin → bridge | i64 sample time, i64 raw device time, u32 `n`, `n` bytes |
| 9 | `WRIST_SAMPLE` | bridge → plugin | i64 sample time (bridge clock), `hand`, `bool` valid, `bool` tracked, `pose` (39 bytes) |
| 10 | `HEARTBEAT` | both | none |
| 11 | `ERROR` | bridge → plugin | `str` message. On channel 0 it ends the session; on another channel it refuses that channel only. |
| 12 | `PING` | bridge → plugin | none |
| 13 | `PONG` | plugin → bridge | i64 PING send time (bridge clock), i64 PING receive time (plugin clock) |

Handshake:

1. The plugin connects. With `--max-clients` plugins already connected, the bridge answers `HELLO_ACK` with
   `bridge full` at once, without waiting for `HELLO`.
2. The plugin sends `HELLO`. The bridge creates an OpenXR session for the plugin, with the app name from `HELLO` as
   its application name (`remote_device_bridge` when that is empty), and answers `HELLO_ACK`. A refusal carries the
   reason, for example `plugin session creation failed: …`, and the bridge closes the connection.
3. The plugin opens its channels with `OPEN_HAND`, `OPEN_SCHEMA` and `OPEN_PULL`, each on a non-zero channel ID that
   is not in use; reusing an ID ends the session with an `ERROR` on channel 0. A refused channel gets an `ERROR` on
   its own ID, and that ID stays taken until the plugin sends `CLOSE` for it.
4. Samples flow until either side closes the connection.

## Stats CSV

`--stats-csv=<path>` writes one row per sample pushed, on every hand and schema channel of every plugin. Times are
the workstation's `CLOCK_MONOTONIC` in nanoseconds unless noted.

| Column | Meaning |
|---|---|
| `push_mono_ns` | After the push into the runtime returned. |
| `recv_mono_ns` | When the frame was read from the socket. |
| `capture_sender_ns` | Sample time as the plugin sent it, plugin clock. |
| `capture_mapped_ns` | Sample time mapped to the workstation clock. |
| `age_ms` | Staleness-check time minus `capture_mapped_ns`, in milliseconds. |
| `channel` | `hand_left`, `hand_right`, or `schema:<collection ID>`. Quoted as in RFC 4180 when the collection ID contains a comma, a double quote or a line break. |
| `seq` | Frame sequence number from the plugin. |
| `curl` | Hand rows: index-tip to wrist distance, in meters. Empty on schema rows. |

## Plugin status line

The plugin side logs a line every 5 s:
`5s: sent hand=… schema=… wrist_rx=… hb=… | dropped queue=… | tx_bytes=… | offset_ns=… | connected=1`.
`dropped queue` counts samples its latest-wins queues dropped, including every sample whose frame is larger than
8 MiB, such as a schema sample above 8388564 bytes; such a sample is never sent, and the first one on each channel is
also logged. `offset_ns` is its own clock minus the bridge's, in nanoseconds.

## Add `--remote` to a plugin

These steps follow the MANUS plugin. See also [Build limits of `--remote`](#build-limits-of---remote).

1. Create the plugin's session through a `core::PluginSessionFactory`
   instead of constructing `core::OpenXRSession` directly, as
   [`src/plugins/manus/core/manus_hand_tracking_plugin.cpp`](../manus/core/manus_hand_tracking_plugin.cpp) does.
2. In the executable's `main.cpp` ([`src/plugins/manus/app/main.cpp`](../manus/app/main.cpp)),
   accept `--remote=<host>[:<port>]`, parse it with
   `remote_plugin_session::parse_remote` before the plugin starts, and pass
   `remote_plugin_session::make_remote_plugin_session_factory` instead of the
   local factory.
3. In the executable's `CMakeLists.txt`
   ([`src/plugins/manus/app/CMakeLists.txt`](../manus/app/CMakeLists.txt)), link
   `Teleop::remote_plugin_session` and define a compile flag only when that
   target exists. Put the code of step 2 under that flag, and stop with an
   error when `--remote` is given without it.

The remote session carries hand-tracking pushes, schema pushes and wrist
poses. Its pull channel exposes no trackers, so a plugin that reads trackers of
the workstation cannot use them over the bridge.

## Build limits of `--remote`

The library behind `--remote` has these limits:

- `Teleop::remote_plugin_session` exists only for plugins added after `remote_device_bridge` in
  [`src/plugins/CMakeLists.txt`](../CMakeLists.txt); a plugin added before it builds without `--remote` and without
  an error.
- `Teleop::remote_plugin_session` is a static library that is not installed or exported, so only plugins built in
  this repository's CMake tree can link it. Like the bridge, it is built on Linux only.
