<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Media bridge plugins

The sender reads a running camera plugin through `CameraReader`, encodes with
NVENC and publishes encoded video. The receiver decodes with NVDEC and
publishes CUDA NV12 images through `CameraHost`. Local camera readers can consume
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
Configure with `-DBUILD_PLUGINS=ON -DBUILD_PLUGIN_MEDIA_BRIDGE=ON` and enable
`-DBUILD_MEDIA_BRIDGE_SENDER=ON` on the camera machine or
`-DBUILD_MEDIA_BRIDGE_RECEIVER=ON` on the NVIDIA GPU host. Build the corresponding
`media_bridge_sender` or `media_bridge_receiver` target. Both require CUDA.
`MEDIA_CODEC_ENCODER_BACKEND=AUTO` selects Jetson V4L2 on aarch64 and Video Codec
SDK NVENC on other architectures; choose `NVENC` explicitly for an ARM discrete
GPU or `V4L2` for a Jetson cross-build. V4L2 requires matching JetPack Multimedia
API sources/libraries (`JETSON_MMAPI_ROOT`); NVENC requires the NVIDIA encode
driver. `MEDIA_CODEC_DECODER_BACKEND=AUTO` selects Jetson V4L2 on aarch64 and
SDK `NVDEC` elsewhere; select `NVDEC` explicitly on ARM discrete-GPU systems.
The Jetson decoder accepts 8-bit H.264/HEVC without B-frame reordering and returns
leased CUDA NV12 images through EGL interop. GPU camera input remains on the
GPU during NVENC preparation; host camera input is uploaded. No FFmpeg or software
codec fallback is used.
TCP is enabled by default with `BUILD_MEDIA_TRANSPORT_TCP`.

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
backend: tcp
url: tcp://CLIENT_IP:17600/host-camera
cameras:
  - group: remote-head
    publisher: client-camera
    tracks: [head/left, head/right]
```

Run on the respective machines, from the repository root:

```bash
build/src/plugins/media_bridge/sender/media_bridge_sender --config=sender.yaml
build/src/plugins/media_bridge/receiver/media_bridge_receiver --config=receiver.yaml
```

Use the actual build directory in place of `build`. The receiver serves group
`remote-head` at the standard `camera-media-bridge.sock` endpoint; `endpoint` can
select another socket path. It publishes complete paired frame sets and retries
camera or network failures until interrupted. A stream silent for five seconds
triggers reconnection of its group; shorter gaps are tolerated. Published stream
IDs retain their full names, such as `head/left`. Stop with Ctrl-C.

TCP carries unencrypted video and requires direct network reachability; allow
inbound TCP port 17600 on the client only for intended hosts. Source capture times
are preserved in each image's `device_time_ns`; they are not qualified to the
receiver's clock, so the receiver leaves `capture_ns` unknown.
