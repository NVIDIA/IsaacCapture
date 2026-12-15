<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Media bridge plugins

The sender reads a running camera plugin through `CameraReader`, encodes with
NVENC and publishes encoded video. The receiver decodes with NVDEC and
writes directly into caller-owned CUDA NV12 slots and publishes them through
`CameraHost`, using the standard camera-plugin runner. Local camera readers can consume
these remote cameras. Neither process creates a viewer window.

## Transport contract and backends

The [transport contract](../../core/media_transport/cpp/inc/media_transport/transport.hpp)
exchanges owned encoded frames and keyframe/bitrate feedback. It does not decode
images; capture timestamps remain in the source clock domain. To add a backend,
implement `Transport`, `Publisher` and `Subscriber` under `src/core/media_transport`,
gate its sources and SDK dependencies behind a CMake option, and register its name
in `make_transport`. Test framing, bounded queues and disconnect/recovery behavior.
Keep decoding and camera publication in the receiver.

## Build

Follow the repository [build prerequisites](../../../CONTRIBUTING.md).
Enable `BUILD_PLUGINS` and choose the plugin needed on each machine:

- Camera machine: `-DBUILD_PLUGIN_MEDIA_BRIDGE_SENDER=ON`; build `media_bridge_sender`.
- NVIDIA GPU host: `-DBUILD_PLUGIN_MEDIA_BRIDGE_RECEIVER=ON`; build `media_bridge_receiver`.

Both require CUDA and automatically enable the codec components they need.
See the [codec library](../../core/media_codec/README.md) for hardware backend
selection, SDK locations and Jetson cross-build requirements. TCP is enabled
by default with `BUILD_MEDIA_TRANSPORT_TCP`.

## Configure and run

Start the camera plugin separately. Create `sender.yaml` on the client, replacing
`CLIENT_IP` with its reachable IPv4 address:

```yaml
backend: tcp
url: tcp-listen://CLIENT_IP:17600/client-camera
codec: h264
bitrate: 15000000
idr_frames: 30
cameras:
  - group: head
```

The sender preserves the camera stream IDs, such as `head/left`. An optional
`tracks: [head/left, head/right]` list selects particular streams. `codec` accepts
`h264` or `hevc`, subject to the local NVENC hardware. The transport and decoder
also describe AV1, but this sender does not yet implement AV1 hardware encoding.
Bitrate is per stream. Each camera group has an independent worker.

Create `receiver.yaml` on the host, using the same client address:

```yaml
cameras:
  remote-head:
    backend: media-bridge
    transport: tcp
    url: tcp://CLIENT_IP:17600/host-camera
    publisher: client-camera
    camera: head
    streams: left,right
```

Run on the respective machines, from the repository root:

```bash
build/src/plugins/media_bridge/sender/media_bridge_sender --config=sender.yaml
build/src/plugins/media_bridge/receiver/media_bridge_receiver --config=receiver.yaml
```

Use the actual build directory in place of `build`. The receiver serves group
`remote-head` at the standard `camera-media-bridge.sock` endpoint; the runner
option `--endpoint=PATH` selects another socket path. It publishes complete paired frame sets and retries
camera or network failures until interrupted. An idle camera keeps its subscription
while its publisher remains reachable. TCP sends a heartbeat after one second
without video. Five seconds without either video or a heartbeat triggers a reconnect.
Build both TCP endpoints from matching revisions for this protocol (version 2).
Format changes also reconnect the group. Published stream
IDs use the local group, such as `remote-head/left`. Receiver settings belong
to each camera in the standard camera configuration; `calibration` can name its
local calibration file. Stop with Ctrl-C.

TCP carries unencrypted video and requires direct network reachability; allow
inbound TCP port 17600 on the client only for intended hosts. Source capture times
are preserved in each image's `device_time_ns`; they are not qualified to the
receiver's clock, so the receiver leaves `capture_ns` unknown.

Receiver `publisher` is required and must match the sender participant identity.
`camera` names the source camera; `streams` lists its unqualified stream names.
The local camera id may differ. Explicit streams are required because the transport
contract does not provide stream discovery.
## LiveKit backend

Build with `-DBUILD_MEDIA_TRANSPORT_LIVEKIT=ON` and `-DLiveKit_DIR=...` pointing to
an unmodified LiveKit C++ SDK 1.13.1 installation for the machine's architecture.
On the receiver host also enable `-DBUILD_MEDIA_LIVEKIT_RTP=ON` and build
`media_bridge_livekit_rtp` with the Go version declared in the helper’s `go.mod`. This backend currently sends
H.264. TCP remains available in the same build.

Provision the SFU, TLS certificates and participant tokens with LiveKit's own
server and CLI tools. In the sender YAML, set `backend: livekit`, `url` to the
`wss://` server address and `token_file` to the publisher's token. Configure the
certificate trust on each machine; private credentials do not belong in source
control.

On the host, start the RTP helper using a separate subscriber identity:

```bash
build/src/core/media_transport/cpp/livekit/rtp/media_bridge_livekit_rtp \
  --url "$LIVEKIT_URL" --token-file "$HOST_TOKEN_FILE" \
  --socket "$XDG_RUNTIME_DIR/media-bridge-rtp.sock" \
  --publisher client-camera --tracks head/left,head/right
```

In the receiver YAML, use `backend: livekit` and
`url: unix:/absolute/path/to/media-bridge-rtp.sock`, matching that socket. Keep the
same `cameras` configuration and receiver command as TCP. The Go helper handles
RTP reassembly and keyframe requests; the C++ receiver performs NVDEC decoding and
CameraHost publication. Neither the server nor the SDK requires patching.
