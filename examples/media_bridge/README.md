<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
# Media Bridge

The default bridge sends CameraReader video, bounded opaque messages and continuous
binary streams over TCP. Camera plugins own acquisition; the sender owns encoding;
the receiver decodes and displays video. No transport SDK or server is required.
Transport plugins can replace TCP through `--transport-plugin /absolute/provider.so`.

## Identify the two sites

Run `ip -brief -4 address` on each computer. Choose addresses reachable from each
other; for the simplest setup, use the same local network. These example addresses
are typical of a configured direct Ethernet connection, not automatic assignments.
On the host, replace them and the client's login name:

```bash
export HOST_IP=192.168.90.1
export CLIENT_IP=192.168.90.2
export CLIENT_USER=username_on_client
ssh "$CLIENT_USER@$CLIENT_IP"
```

TCP is an unauthenticated, unencrypted research baseline. Use a trusted network or
an authenticated tunnel. Allow TCP port 17600 on the client from the host only.
The client sender listens; start it before the host receiver.

## One-time preparation

Use `~/IsaacCapture` on both sites, checked out to the same stack layer. Follow
[build prerequisites](../../CONTRIBUTING.md). The baseline additionally requires
FFmpeg development libraries (`libavcodec-dev`, `libavutil-dev`, `libswscale-dev`)
and SDL2 (`libsdl2-dev`). Software encoding requires an FFmpeg build with libx264,
libx265 or libaom-av1 support for the chosen codec.

On the client, build the sender. This portable example uses software encoding:

```bash
export IC_DIR="$HOME/IsaacCapture"
cd "$IC_DIR"
cmake -S . -B build-media-bridge -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON \
  -DBUILD_MEDIA_BRIDGE_SENDER=ON -DBUILD_MEDIA_BRIDGE_RECEIVER=OFF \
  -DMEDIA_BRIDGE_V4L2=OFF -DMEDIA_BRIDGE_SOFTWARE_ENCODER=ON \
  -DBUILD_TRANSPORT_LIVEKIT_NATIVE=OFF -DBUILD_PLUGINS=OFF \
  -DBUILD_VIZ=OFF -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF \
  -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF
cmake --build build-media-bridge --target media_bridge_sender --parallel 4
```

On a Jetson with Multimedia API and CUDA development packages installed, use
`-DMEDIA_BRIDGE_V4L2=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`
instead of `-DMEDIA_BRIDGE_V4L2=OFF` to enable the hardware encoder. The
sender then defaults to V4L2. `--encoder software` remains available when built.

On the host, build the CPU receiver:

```bash
export IC_DIR="$HOME/IsaacCapture"
cd "$IC_DIR"
cmake -S . -B build-media-bridge -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON \
  -DBUILD_MEDIA_BRIDGE_SENDER=OFF -DBUILD_MEDIA_BRIDGE_RECEIVER=ON \
  -DBUILD_TRANSPORT_LIVEKIT_NATIVE=OFF -DBUILD_PLUGINS=OFF \
  -DBUILD_VIZ=OFF -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF \
  -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF
cmake --build build-media-bridge --target media_bridge_receiver --parallel 4
```

## Camera plugin — client terminal 1

Build and start a camera plugin using its own instructions:
[ZED](../../src/plugins/camera_zed/README.md),
[OAK](../../src/plugins/camera_oak/README.md), or
[Argus/Sensing](../../src/plugins/camera_argus/README.md).
CameraReader accepts compatible plugin output independently of camera brand.

For an OAK plugin built into `build-camera`, start a stereo example:

```bash
export IC_DIR="$HOME/IsaacCapture"
"$IC_DIR/build-camera/src/plugins/camera_oak/app/camera_oak_plugin" \
  --config="$IC_DIR/examples/media_bridge/oak-stereo.yaml"
```

For stereo plus color, use `oak-three-streams.yaml` instead. Leave the plugin running.

## Sender — client terminal 2

Set the client's actual address in this terminal. Discovery lists the group and
stream names to use; the example selects OAK stereo `head/left` and `head/right`.

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=192.168.90.2
export MEDIA_BRIDGE_SENDER="$IC_DIR/build-media-bridge/examples/media_bridge/sender/media_bridge_sender"
"$MEDIA_BRIDGE_SENDER" --list
"$MEDIA_BRIDGE_SENDER" --group head --all-streams \
  --encoder software --codec h264 --bitrate 4000000 --idr-frames 30 \
  --camera-timeout 15 --seconds 3600 --profiling on \
  --url "tcp-listen://$CLIENT_IP:17600/client-camera"
```

On a Jetson hardware build, replace `--encoder software` with `--encoder v4l2`.
For all three OAK streams add `--group face`; bitrate is per track.
`--seconds 3600` runs for one hour; `--seconds 0` runs until interrupted.
`--camera-timeout 15` permits a 15-second camera recovery window before failing.
A single selected stream is published as `cam` by default; multiple streams retain
their CameraReader stream IDs.

## Viewer — host terminal

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=192.168.90.2
export MEDIA_BRIDGE_RECEIVER="$IC_DIR/build-media-bridge/examples/media_bridge/receiver/media_bridge_receiver"
"$MEDIA_BRIDGE_RECEIVER" --url "tcp://$CLIENT_IP:17600/host-viewer" \
  --publisher client-camera --track head/left --track head/right \
  --stereo head/left,head/right --display window --seconds 3600 \
  --profiling on --clock-file "$HOME/media-bridge-results/clock.txt"
```

For three OAK streams, add `--track face/color`. For one stream use `--track cam`
and omit `--stereo`. Connection refused means the sender is not listening at the
specified address/port; check its terminal and the client's actual IP first.

## Online profiling — additional host terminal

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=192.168.90.2
export CLIENT_USER=username_on_client
mkdir -p "$HOME/media-bridge-results"
python3 "$IC_DIR/examples/media_bridge/tools/clock_probe.py" \
  --client "$CLIENT_USER@$CLIENT_IP" \
  --output "$HOME/media-bridge-results/clock.txt"
```

Keep the probe running. Sender/receiver `--profiling on` is the default; the viewer
reports clock-qualified SDK-ready-to-viewer-submit latency every five seconds.
It excludes camera exposure and display scanout, so it is partial P2P, not optical
photon-to-photon latency. Unavailable or uncertain clock brackets remain unqualified.
`--profiling verbose` adds stage breakdowns in the viewer; in the sender it equals
`on`. `--profiling off` disables sender markers or receiver reporting respectively.

## Codec experiments

Use `--codec hevc --encoder software` or `--codec av1 --encoder software` on the
sender. TCP carries the codec and the receiver selects the matching decoder.
Software encoding may not sustain camera frame rate. V4L2 hardware H.264 and HEVC
are supported where the driver supplies them; hardware AV1 is not implemented.
Both sites need this version: the transport ABI is v5 and TCP wire format is v2.

## Opaque messages and continuous streams

Build `media_bridge_messages` on both sites for small application-defined payloads.
Use `--url tcp-listen://CLIENT_IP:17601/client-messages --peer host-messages --topic demo`
on the client and `--url tcp://CLIENT_IP:17601/host-messages --peer client-messages --topic demo`
on the host. Add `--payload-file PATH` to send bytes, and `--verify-payload` when
both sites send identical test payloads. Run `--help` for delivery and duration options.

`media_bridge_streams --help` demonstrates bounded continuous binary blocks for
synthetic audio/tactile-shaped data. It is a transport exercise, not microphone or
robot hardware integration. Applications supply schemas and safety policy.
