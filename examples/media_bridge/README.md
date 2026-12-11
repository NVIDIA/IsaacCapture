<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Media Bridge

Native C++ camera plugin → CameraReader → H.264 encoder → built-in TCP or transport plugin →
receiver/display. LiveKit uses the unmodified C++ SDK. Camera SDKs stay in their
plugins; the bridge supports host NV12/GRAY8 and, with format conversion,
BGRA8/RGBA8 and CUDA pixels. Linux clients can use Jetson V4L2/NVENC or the
optional FFmpeg/libx264 software encoder. No Python or GStreamer process is needed.

The stock LiveKit C++ provider returns CPU RGBA. The [experimental RTP receive path](#experimental-patch-free-rtp-receive-and-cuda-ipc)
adds GPU receive, CUDA IPC and clock-qualified partial-P2P measurement without SDK patches. Frame metadata
alone does not synchronize the two machines. TCP also supports continuous sample
blocks, demonstrated below with synthetic audio and tactile streams; device capture,
playback and actuation integrations remain application work.

## Built-in TCP baseline

TCP is the default when `--transport-plugin` is omitted. No LiveKit SDK, SFU,
Go helper, certificates or token bundle is needed. The camera client listens;
the host connects to it. This baseline currently supports H.264 video and reliable
opaque messages and continuous sample blocks. It has no encryption or
authentication: use it on a trusted LAN or protected VPN. TCP retransmissions can
increase latency under loss; this is a simple research baseline, not a promise of
LiveKit's congestion control or Internet connectivity features.

Use the same source revision on both sites. The TCP implementation is currently
on the local `jsepulveda/media-bridge-tcp-baseline` branch. In each new terminal:

```bash
export IC_DIR="$HOME/IsaacCapture"
cd $IC_DIR
```

### TCP build — host

Install the repository [build prerequisites](../../CONTRIBUTING.md), plus FFmpeg
and SDL2 development packages. CPU decoding is the default. To build CUDA decoding
and the GPU/IPC viewers, set `MEDIA_BRIDGE_GPU=ON` with a working CUDA Toolkit.

```bash
sudo apt-get install -y pkg-config libavcodec-dev libavutil-dev libswscale-dev libsdl2-dev libglew-dev
cmake -S . -B build-media-bridge -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON \
  -DBUILD_MEDIA_BRIDGE_SENDER=OFF -DBUILD_MEDIA_BRIDGE_RECEIVER=ON \
  -DBUILD_TRANSPORT_LIVEKIT_NATIVE=OFF -DBUILD_PLUGINS=OFF \
  -DBUILD_VIZ=OFF -DBUILD_MEDIA_BRIDGE_XR=OFF -DMEDIA_BRIDGE_GPU=OFF \
  -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF
cmake --build build-media-bridge --parallel 4 --target media_bridge_receiver media_bridge_messages
```

### TCP build — camera client

For a Jetson with NVENC, install the JetPack-matched CUDA Toolkit and Jetson
Multimedia API, plus `pkg-config libavcodec-dev libavutil-dev libswscale-dev`.
Build the sender independently of any network SDK:

```bash
cmake -S . -B build-media-bridge -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON \
  -DBUILD_MEDIA_BRIDGE_SENDER=ON -DBUILD_MEDIA_BRIDGE_RECEIVER=OFF \
  -DMEDIA_BRIDGE_V4L2=ON -DMEDIA_BRIDGE_SOFTWARE_ENCODER=OFF -DMEDIA_BRIDGE_GPU=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=native \
  -DBUILD_TRANSPORT_LIVEKIT_NATIVE=OFF -DBUILD_PLUGINS=OFF -DBUILD_VIZ=OFF \
  -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF
cmake --build build-media-bridge --parallel 4 --target media_bridge_sender media_bridge_messages
```

On a machine without NVENC, replace `MEDIA_BRIDGE_V4L2=ON` with `OFF`, set
`MEDIA_BRIDGE_SOFTWARE_ENCODER=ON`, and omit the CUDA compiler/architecture flags.
The software backend requires FFmpeg with libx264 and host-memory camera output.

### TCP camera and sender — client terminals

Build the desired [camera plugin](#camera-plugin-build--client) separately.
The transport uses CameraReader and does not depend on a particular camera SDK.
For example, launch the OAK stereo plugin in client terminal 1:

```bash
export IC_DIR="$HOME/IsaacCapture"
"$IC_DIR/build-camera/src/plugins/camera_oak/app/camera_oak_plugin" \
  --config="$IC_DIR/examples/media_bridge/oak-stereo.yaml"
```

In client terminal 2, set the client's address and allow the host through the
client firewall if UFW is active. Replace both addresses with your site values:

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=10.29.90.226
export HOST_IP=10.29.90.137
sudo ufw allow from "$HOST_IP" to "$CLIENT_IP" port 17600 proto tcp
"$IC_DIR/build-media-bridge/examples/media_bridge/sender/media_bridge_sender" \
  --group head --all-streams --bitrate 15000000 --idr-frames 30 \
  --camera-timeout 15 --seconds 3600 --latency \
  --url "tcp-listen://$CLIENT_IP:17600/client-camera"
```

The one-hour duration is a test limit; Ctrl-C stops earlier. `--latency` carries
video timing markers without SDK patches. Omit it to disable them. The sender
keeps encoding without a viewer and requests a fresh keyframe when one connects.
One viewer is served per track; a replacement connection supersedes the old one.

### TCP stereo viewer — host terminal

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=10.29.90.226
"$IC_DIR/build-media-bridge/examples/media_bridge/receiver/media_bridge_receiver" \
  --url "tcp://$CLIENT_IP:17600/host-viewer" --publisher client-camera \
  --track head/left --track head/right --stereo head/left,head/right --seconds 3600
```

CPU window display is the default. In a CUDA-enabled host build, append
`--display gpu` for direct GPU display or `--display gpu-ipc` for CUDA IPC.
Single-stream cameras use one `--track` and omit `--stereo`. Track names must match
`media_bridge_sender --list` or explicit sender track mappings.

For clock-qualified PP2P, keep this additional host terminal running, then append
`--clock-file "$HOME/media-bridge-results/tcp/clock.txt"` to the viewer command:

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=10.29.90.226
export CLIENT_USER="[username_on_client]"
mkdir -p "$HOME/media-bridge-results/tcp"
python3 "$IC_DIR/examples/media_bridge/tools/clock_probe.py" \
  --client "$CLIENT_USER@$CLIENT_IP" --output "$HOME/media-bridge-results/tcp/clock.txt"
```

Replace the username placeholder. PP2P excludes camera exposure and display scanout;
frames without qualified clocks remain unqualified. Sender queue residence is
included in the transport span. Logs are optional: append `2>&1 | tee FILE` to
process commands when collecting a test run.

### TCP opaque messages — independent of video

Start the listener on the client first (a separate port avoids sharing a listener
between processes):

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=10.29.90.226
export HOST_IP=10.29.90.137
sudo ufw allow from "$HOST_IP" to "$CLIENT_IP" port 17601 proto tcp
"$IC_DIR/build-media-bridge/examples/media_bridge/messages/media_bridge_messages" \
  --url "tcp-listen://$CLIENT_IP:17601/client" --peer host --topic demo \
  --seconds 120 --verify-payload
```

Then run on the host:

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=10.29.90.226
"$IC_DIR/build-media-bridge/examples/media_bridge/messages/media_bridge_messages" \
  --url "tcp://$CLIENT_IP:17601/host" --peer client --topic demo \
  --seconds 30 --verify-payload
```

The default binary payload exercises opaque data exchange. TCP rejects
`--delivery lossy`. Message queues are bounded; reliable network delivery does not
mean application processing is acknowledged. A disconnected message session must
be recreated. When the shorter host test ends, the listener reports that peer
disconnection; stop it or restart both commands for another test. Video reconnects likewise require restarting the receiver.

## Continuous streams without extra hardware

`media_bridge_streams` tests the continuous-stream API with synthetic stereo
48 kHz signed 16-bit little-endian PCM (960 samples/channel per 20 ms block) and
an eight-channel unsigned 16-bit little-endian tactile signal (one sample/channel
per 1 ms block). Every received byte and the sample metadata are verified. This
is a transport test, not microphone recording, audio playback or actuator control.
It needs neither a camera nor a LiveKit server. The current LiveKit providers do
not implement this optional extension and reject stream requests explicitly.

Build on **both sites** using the TCP preparation above:

```bash
export IC_DIR="$HOME/IsaacCapture"
cd $IC_DIR
cmake -S . -B build-media-bridge
cmake --build build-media-bridge --target media_bridge_streams --parallel 4
```

**Client:** start a five-minute sender. Port 17602 is separate from the camera
sender's TCP port 17600, so they can run concurrently. Substitute site addresses:

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=10.29.90.226
export HOST_IP=10.29.90.137
sudo ufw allow from "$HOST_IP" to "$CLIENT_IP" port 17602 proto tcp
"$IC_DIR/build-media-bridge/examples/media_bridge/streams/media_bridge_streams" \
  --role send --url "tcp-listen://$CLIENT_IP:17602/source" \
  --modality both --seconds 300
```

**Host:** start the receiver while the sender is running. It drains until the
sender's end-of-stream; its longer limit allows time to start it manually:

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=10.29.90.226
"$IC_DIR/build-media-bridge/examples/media_bridge/streams/media_bridge_streams" \
  --role receive --url "tcp://$CLIENT_IP:17602/sink" --peer source \
  --modality both --seconds 360
```

Use `--modality audio` or `--modality tactile` on both ends for an isolated test.
The example reports local drops, sequence gaps, verified blocks, receiver queue
residence and arrival gaps. It also counts late source scheduling cycles, so
source pacing is not confused with network loss. Publishing before a subscriber
connects is rejected and counted; those startup drops are expected. After startup,
check for increasing verified counts with no payload mismatch or queue growth.
Abrupt disconnects fail; Ctrl-C deliberately aborts. With no clock file, remote
latency is reported as `unavailable`.

For qualified source-availability-to-consumer latency, keep the existing
`clock_probe.py` process running on the host (as in the TCP video section), and
append `--clock-file "$HOME/media-bridge-results/tcp/clock.txt"` to the receiver.
The synthetic source uses its own monotonic boot identity. The report checks
fresh bracketing samples, boot identity and uncertainty before using remote times;
unqualified observations are counted. This metric excludes real device buffering,
playback/actuation and any sample accumulation before the block became available.
It is not video PP2P and should not be compared numerically to that boundary.

The API's default overflow policy rejects new blocks when either the block-count
or byte budget is full. Applications may select `DropOldest` for fresh independent
samples. Neither policy guarantees lossless recording. See
[continuous stream contracts](../../src/core/media_transport/README.md#continuous-sample-streams)
for implementing a device source or another transport provider. Synthetic tests
validate transport mechanics; real audio/tactile quality and device synchronization
require the corresponding hardware integration.

## Substituting a transport provider

The same sender, receiver and messaging executables select built-in TCP when
`--transport-plugin` is omitted, or load the explicitly selected library. Changing
providers does not require rebuilding the application or changing camera capture,
pixel conversion, encoder settings, stereo matching or display code. Build each
optional provider and its dependencies first; both network endpoints must agree
on the protocol. A URL alone never switches the selected provider.

| Selection | Sender | Receiver | Opaque messages | Complete online video timing |
| --- | --- | --- | --- | --- |
| Built-in TCP | H.264 | CPU RGBA or CUDA NV12 | Reliable | Yes |
| Stock LiveKit C++ plugin | H.264 | CPU RGBA | Reliable or lossy | No: receive markers are unavailable |
| LiveKit C++ sender + RTP receive plugin | H.264 | CPU RGBA or CUDA NV12 | Use the C++ plugin separately | Yes |

CUDA receive requires a GPU-enabled build and compatible hardware. Both CUDA
providers work with direct GPU display or CUDA IPC. TCP and the LiveKit RTP
adapter use the shared decoder; stock LiveKit C++ receive uses the SDK decoder.
No LiveKit source patches are needed for these selections. The RTP adapter is
receive-only: it cannot replace the publishing or messaging plugin.

For an equivalent comparison, keep the camera scene, resolution, frame rate,
encoder/preset/bitrate ceiling, timestamp source and display mode fixed. Only
change the provider library, endpoint and required credentials/helper. Record
actual payload bitrate as well as the configured ceiling: LiveKit congestion
feedback can change the encoder target, whereas TCP does not adapt it. Start a
fresh sender for each run and exclude the same startup interval from statistics.
Keep clock qualification running and report missing/unqualified samples rather
than treating them as zero latency. PP2P measures SDK availability to viewer
submission, not exposure to display scanout.

The [TCP commands](#built-in-tcp-baseline), [LiveKit setup](#livekit-setup-optional-transport-provider)
and [RTP receive commands](#experimental-patch-free-rtp-receive-and-cuda-ipc)
provide the complete site-specific alternatives. Stop the previous sender and
receiver before switching; simultaneous LiveKit connections with the same token
identity evict each other. A receive-only provider rejects publishing/messaging,
and a CPU-only provider rejects GPU receive instead of silently falling back.

## LiveKit setup (optional transport provider)

The following sections retain the LiveKit deployment path. Selecting its library
with `--transport-plugin` uses LiveKit instead of the built-in TCP implementation.

### One-time preparation — both sites

Use the same revision on both sites. Before these changes merge, check out the
review branch supplied with the PR after cloning. Set `IC_DIR` in each terminal:

```bash
git clone --branch jsepulveda/media-bridge-operations \
  https://github.com/NVIDIA/IsaacCapture.git "$HOME/IsaacCapture"
export IC_DIR="$HOME/IsaacCapture"
cd $IC_DIR
```

Install the repository [build prerequisites](../../CONTRIBUTING.md) and extract the
[LiveKit C++ SDK 1.13.1](https://github.com/livekit/client-sdk-cpp/releases/tag/v1.13.1)
archive matching each machine's OS/architecture outside the checkout. Set
`LIVEKIT_CPP_DIR` to that installation. Bundles transfer credentials, not source
or libraries; build at the checkout path you actually use on each computer.

### Host build

Install Docker Engine with Compose separately. This build needs SDL2 and OpenSSL;
the native setup tool generates certificates and tokens without downloading Python packages.

```bash
sudo apt-get install -y libsdl2-dev libssl-dev curl pkg-config libavcodec-dev libavutil-dev libswscale-dev
export LIVEKIT_CPP_DIR="$HOME/media-bridge-deps/livekit-sdk-ubuntu-24.04-x64-1.13.1"
cd $IC_DIR
cmake -S . -B build-media-bridge -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_VIZ=OFF -DBUILD_MEDIA_BRIDGE_XR=OFF -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON \
  -DBUILD_MEDIA_BRIDGE_SENDER=OFF -DBUILD_MEDIA_BRIDGE_RECEIVER=ON \
  -DBUILD_TRANSPORT_LIVEKIT_NATIVE=ON -DBUILD_PLUGINS=OFF \
  -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF \
  -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF -DISAAC_TELEOP_PYTHON_VERSION=3.12 \
  -DLiveKit_DIR="$LIVEKIT_CPP_DIR/lib/cmake/LiveKit"
cmake --build build-media-bridge --parallel 4 --target \
  media_bridge_receiver media_bridge_messages media_bridge_setup_network isaac_transport_livekit_native
```

### Client build

For Jetson Orin/Thor install Jetson Multimedia API and CUDA matching JetPack.
The `v4l2` backend uses NVIDIA's MMAPI encoder, not an arbitrary Linux V4L2 device.
Install `pkg-config libavcodec-dev libavutil-dev libswscale-dev` as well: FFmpeg's `h264_metadata`
bitstream filter normalizes encoded colour signalling without decoding video.

```bash
sudo apt-get install -y pkg-config libavcodec-dev libavutil-dev libswscale-dev
```

```bash
source /etc/os-release
export LIVEKIT_CPP_DIR="$HOME/media-bridge-deps/livekit-sdk-ubuntu-$VERSION_ID-arm64-1.13.1"
cd $IC_DIR
cmake -S . -B build-media-bridge -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_VIZ=OFF -DBUILD_MEDIA_BRIDGE_XR=OFF -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON \
  -DBUILD_MEDIA_BRIDGE_SENDER=ON -DBUILD_MEDIA_BRIDGE_RECEIVER=OFF \
  -DMEDIA_BRIDGE_V4L2=ON -DMEDIA_BRIDGE_SOFTWARE_ENCODER=OFF \
  -DBUILD_TRANSPORT_LIVEKIT_NATIVE=ON -DBUILD_PLUGINS=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=native \
  -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF \
  -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF -DISAAC_TELEOP_PYTHON_VERSION=3.12 \
  -DLiveKit_DIR="$LIVEKIT_CPP_DIR/lib/cmake/LiveKit"
cmake --build build-media-bridge --parallel 4 \
  --target media_bridge_sender media_bridge_run media_bridge_messages isaac_transport_livekit_native
```

**Without NVENC:** install `libavcodec-dev libavutil-dev libswscale-dev` and an
FFmpeg build with `libx264`. Run the client configure above with
`-DMEDIA_BRIDGE_V4L2=OFF -DMEDIA_BRIDGE_SOFTWARE_ENCODER=ON`, omit the CUDA options,
and select the SDK archive for your architecture. Use `--encoder software` on
sender commands. This path needs host-memory camera frames and no CUDA/MMAPI;
it consumes CPU and may not sustain every resolution/rate. Both backends can be
built on Jetson and selected explicitly. libx264 is an optional system dependency;
review its licensing when distributing an FFmpeg installation.

### Camera plugin build — client

Use any compatible CameraReader plugin. Camera and sender run as the same normal
user. Do not run two plugins with the same group name. The host needs no camera
YAML: stream names are selected below and dimensions arrive with the video.

**Argus / Sensing S56 on Orin:** install the board vendor's driver and trigger
setup first. Build Farbod's [Argus plugin](../../src/plugins/camera_argus/README.md)
from this checkout. This example uses the daemon-client build, so
`nvargus-daemon` must be running (the plugin's default in-process build instead
requires it stopped). The CUDA Toolkit and Jetson Multimedia API must match JetPack:

```bash
cd $IC_DIR
cmake -S . -B build-camera-argus -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_VIZ=OFF -DBUILD_EXAMPLES=OFF -DBUILD_PLUGINS=ON \
  -DBUILD_PLUGIN_CAMERA_ARGUS=ON -DCAMERA_ARGUS_USE_DAEMON=ON \
  -DCUDAToolkit_ROOT=/usr/local/cuda \
  -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF \
  -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF -DISAAC_TELEOP_PYTHON_VERSION=3.12
cmake --build build-camera-argus --target camera_argus_plugin --parallel 4
```

After a reboot, prepare the Sensing driver/PWM at **30 Hz** using the vendor's
instructions, then start/restart `nvargus-daemon`. Do not reload drivers while
any camera process is using them. `v4l2-ctl --list-devices` confirms device nodes,
not that frames are arriving. The sample
[argus-s56-stereo.yaml](argus-s56-stereo.yaml) selects Argus sensors 0/1, mode 0.
Mode numbering depends on the installed driver: verify **2560x1984 at 30 fps**
with the sender's `--list` command after starting the plugin, and adjust `mode`
if needed. Verify the physical left/right order too; Argus indices are not
`/dev/video` indices. Other sensors/modes need their own configuration, not
changes to the transport.

Use `layout: blocks` for Argus NV12 video: CameraReader exposes its DMA-BUFs
directly to V4L2/NVENC, avoiding a conversion from row layout. The sender keeps
the camera frame set leased until both encoders finish. On failure it stops encoder reads before
releasing that lease. Row-layout DMA-BUF input also works, but was slower in our
Orin test. Host/CUDA pixel inputs retain the copy/conversion path. Use the
V4L2 sender for DMA-BUF input, not the host-memory software encoder.
CameraReader retains the plugin's capture timeline; the stock
transport currently stamps frames with `sdk_ready_ns`, not sensor exposure time,
and does not provide clock-qualified partial-P2P measurements.

**S56 exposure and gain:** the sample YAML defaults to fixed controls to favor
stable streaming performance. Under `cameras.head` in
[argus-s56-stereo.yaml](argus-s56-stereo.yaml):

```yaml
    exposure_us: 9000
    analog_gain: 1.3
    digital_gain: 1.0
```

These select 9 ms exposure, 1.3× analog gain and 1× ISP digital gain for both
eyes. Comment out all three values to restore automatic exposure and gain,
then restart the camera plugin. Automatic controls adapt to changing lighting,
but may increase encoding latency and reduce streaming frame rate; fixed values
improved performance in our S56 flashing-light tests. Adjust manual values for
your lighting; they are not a latency guarantee. Sensor exposure itself is outside
the online partial-P2P measurement. See the
[Argus controls reference](../../src/plugins/camera_argus/README.md) for supported values.

**OAK:** install the C++ DepthAI 3 SDK and USB udev rules following the
[OAK plugin guide](../../src/plugins/camera_oak/README.md). Python `depthai` alone
is insufficient. Existing working installations can be reused. Adjust these SDK
and dependency paths (including the architecture triplet):

```bash
sudo apt-get install -y libusb-1.0-0-dev libssl-dev
export DEPTHAI_PREFIX="$HOME/media-bridge-deps/depthai-install"
export DEPTHAI_DEPENDENCIES="$HOME/media-bridge-deps/depthai-build/vcpkg_installed/arm64-linux"
cd $IC_DIR
cmake -S . -B build-camera -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_VIZ=OFF -DBUILD_EXAMPLES=OFF -DBUILD_PLUGINS=ON \
  -DBUILD_PLUGIN_CAMERA_OAK=ON -DBUILD_TESTING=OFF \
  -DBUILD_PYTHON_BINDINGS=OFF -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF \
  -DISAAC_TELEOP_PYTHON_VERSION=3.12 \
  -DCMAKE_PREFIX_PATH="$DEPTHAI_PREFIX;$DEPTHAI_DEPENDENCIES"
cmake --build build-camera --target camera_oak_plugin --parallel 4
export CAMERA_PLUGIN="$IC_DIR/build-camera/src/plugins/camera_oak/app/camera_oak_plugin"
```

**ZED:** install the [ZED SDK](https://www.stereolabs.com/developers/release)
matching the client's L4T release, including C++ headers (not `runtime_only`).
Confirm USB 3 enumeration and capture in ZED Explorer first. Build the
[ZED plugin](../../src/plugins/camera_zed/README.md):

```bash
cd $IC_DIR
cmake -S . -B build-camera-zed -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_VIZ=OFF -DBUILD_EXAMPLES=OFF -DBUILD_PLUGINS=ON \
  -DBUILD_PLUGIN_CAMERA_ZED=ON -DBUILD_TESTING=OFF \
  -DBUILD_PYTHON_BINDINGS=OFF -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF \
  -DISAAC_TELEOP_PYTHON_VERSION=3.12 -DZED_SDK_ROOT=/usr/local/zed
cmake --build build-camera-zed --target camera_zed_plugin --parallel 4
export CAMERA_PLUGIN="$IC_DIR/build-camera-zed/src/plugins/camera_zed/app/camera_zed_plugin"
export CAMERA_CONFIG="$IC_DIR/examples/media_bridge/zed-cameras.yaml"
```

The ZED example supplies GPU BGRA8; use the V4L2/CUDA build above. Software
encoding requires changing the camera configuration to supported host output.

## Network setup for two computers

### Host Site Setup

**1. Generate matched credentials.** Inspect addresses with:

```bash
ip -brief -4 address
```

Stop existing sender/receiver/message processes before replacing credentials.
Use your reachable LAN/VPN addresses; these are direct-Ethernet examples:

```bash
export IC_DIR="$HOME/IsaacCapture"
export HOST_IP=192.168.90.1
export CLIENT_IP=192.168.90.2
export CLIENT_USER="[username_on_client]"  # Replace with the client's login
export TRANSPORT=livekit
export BUNDLE="$HOME/media-bridge-$TRANSPORT"
cd $IC_DIR
if [[ -f "$BUNDLE/host/compose.yaml" ]]; then
  docker compose -f "$BUNDLE/host/compose.yaml" down
fi &&
"$IC_DIR/build-media-bridge/src/plugins/transport_livekit/setup/media_bridge_setup_network" \
  --host-ip "$HOST_IP" --output "$BUNDLE" --replace
```

`--replace` stages new credentials, replaces only a recognized bundle, and keeps
no archive after success. Tokens last 24 hours (`--hours` allows 1–168); certificates
last seven days. Every regeneration requires retransferring the client bundle and
restarting both sites. Never transfer the host's server secrets. The room is created
on first join. This is a LAN/VPN test deployment, without TURN or public DNS setup.

**2. Start LiveKit and check TLS.** Stop any older server using its own Compose
file first; servers cannot share ports.

```bash
docker compose -f "$BUNDLE/host/compose.yaml" up -d
curl --fail --silent --show-error --noproxy '*' --connect-timeout 5 \
  --cacert "$BUNDLE/host/ca.crt" --write-out '\nLiveKit HTTP status: %{http_code}\n' \
  "https://$HOST_IP:8443/"
```

Expect `OK` and status `200`; retry if the server is still starting.

**3. Transfer only client credentials** after stopping client processes:

```bash
export CLIENT_BUNDLE_NAME="media-bridge-$TRANSPORT-client"
ssh "$CLIENT_USER@$CLIENT_IP" "umask 077; mkdir -p \"\$HOME/$CLIENT_BUNDLE_NAME\"" &&
scp -r "$BUNDLE/client/." "$CLIENT_USER@$CLIENT_IP:$CLIENT_BUNDLE_NAME/"
```

Do not restart clients until transfer succeeds. Reuse these stable directories;
keep recordings and logs elsewhere.

### Firewall Setup

For UFW with outgoing traffic allowed, on the **host**:

```bash
sudo ufw allow from "$CLIENT_IP" to any port 8443 proto tcp
sudo ufw allow from "$CLIENT_IP" to any port 7881 proto tcp
sudo ufw allow from "$CLIENT_IP" to any port 7882 proto udp
```

On the **client**, set `HOST_IP` to the same host address, then:

```bash
sudo ufw allow from "$HOST_IP" proto udp
```

These add rules without enabling/disabling UFW. Client UDP ports are dynamic;
the rule permits all UDP from that host. Use equivalent rules for other firewalls.
Port 7880 stays loopback-only. To remove a rule you added, repeat it with
`ufw delete allow`; preserve pre-existing rules.

### Client Site Processes

**4. Start the camera plugin** in its own terminal. Choose one complete command.

Argus **S56 stereo, 2560x1984 at 30 fps** (Orin client):

```bash
export IC_DIR="$HOME/IsaacCapture"
"$IC_DIR/build-camera-argus/src/plugins/camera_argus/app/camera_argus_plugin" \
  --config="$IC_DIR/examples/media_bridge/argus-s56-stereo.yaml"
```

Wait until the plugin reports `head` ready before starting the sender. If it
reports a missing sensor or mode, fix the board/configuration first. The initial
pair can take several seconds to arrive.

OAK **mono color**:

```bash
export IC_DIR="$HOME/IsaacCapture"
"$IC_DIR/build-camera/src/plugins/camera_oak/app/camera_oak_plugin" \
  --config="$IC_DIR/examples/media_bridge/oak-cameras.yaml"
```

OAK **two-stream stereo**:

```bash
export IC_DIR="$HOME/IsaacCapture"
"$IC_DIR/build-camera/src/plugins/camera_oak/app/camera_oak_plugin" \
  --config="$IC_DIR/examples/media_bridge/oak-stereo.yaml"
```

OAK **three streams (stereo + color)**:

```bash
export IC_DIR="$HOME/IsaacCapture"
"$IC_DIR/build-camera/src/plugins/camera_oak/app/camera_oak_plugin" \
  --config="$IC_DIR/examples/media_bridge/oak-three-streams.yaml"
```

ZED **two-stream stereo**:

```bash
export IC_DIR="$HOME/IsaacCapture"
"$IC_DIR/build-camera-zed/src/plugins/camera_zed/app/camera_zed_plugin" \
  --config="$IC_DIR/examples/media_bridge/zed-cameras.yaml"
```

**5. Start the sender**, in a new client terminal:

```bash
export IC_DIR="$HOME/IsaacCapture"
export TRANSPORT=livekit
export CLIENT_BUNDLE="$HOME/media-bridge-$TRANSPORT-client"
source "$CLIENT_BUNDLE/connection.env"
export SSL_CERT_FILE="$CLIENT_BUNDLE/ca.crt"
export TRANSPORT_PLUGIN="$IC_DIR/build-media-bridge/src/plugins/transport_livekit/cpp/libisaac_transport_livekit_native.so"
export MEDIA_BRIDGE_SENDER="$IC_DIR/build-media-bridge/examples/media_bridge/sender/media_bridge_sender"
"$MEDIA_BRIDGE_SENDER" --list
curl --fail --silent --show-error --noproxy '*' --connect-timeout 5 \
  --cacert "$CLIENT_BUNDLE/ca.crt" --write-out '\nHTTP status: %{http_code}\n' \
  "${LIVEKIT_URL/wss:/https:}/"
```

Choose a sender. Add `--encoder software` for the CPU build. `--bitrate` is per track.

**Mono color** (OAK `head/color`, published as `cam`):

```bash
"$MEDIA_BRIDGE_SENDER" --group head --stream head/color --track cam \
  --bitrate 4000000 --camera-timeout 10 --seconds 3600 \
  --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$CLIENT_BUNDLE/video.token"
```

**Two streams** (stereo group `head`):

```bash
"$MEDIA_BRIDGE_SENDER" --group head --all-streams \
  --bitrate 4000000 --camera-timeout 10 --seconds 3600 \
  --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$CLIENT_BUNDLE/video.token"
```

**S56 high-resolution stereo** (15 Mbps per eye, about 30 Mbps encoded payload):

```bash
"$MEDIA_BRIDGE_SENDER" --group head --all-streams \
  --bitrate 15000000 --camera-timeout 15 --seconds 3600 \
  --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$CLIENT_BUNDLE/video.token"
```

Use the host's **2 stream window** or **2 stream XR** command below, unchanged.
The camera YAML stays on the Orin; rebuild the sender and plugin there from this
branch. Bundle transfer alone does not update executables or camera configuration.
The 15-second delivery timeout accommodates Argus startup/recovery; it is not
a latency target. Stop the sender before stopping the camera plugin.

**Three streams** (OAK `head` stereo and `face` color):

```bash
"$MEDIA_BRIDGE_SENDER" --group head --group face --all-streams \
  --bitrate 4000000 --camera-timeout 10 --seconds 3600 \
  --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$CLIENT_BUNDLE/video.token"
```

`--seconds 3600` is a one-hour maximum. `--camera-timeout 10` allows ten seconds
for camera delivery to recover before the sender exits; it does not restart the
camera. Multi-stream track names equal camera stream IDs. Stereo eyes retain one
frame-set identity; independent groups are not exposure-synchronized. An isolated
encoder test uses `--output /tmp/new-recording.h264` instead of transport options;
recording refuses an existing filename. No camera discovery means the plugin is
not running/reachable under this user, not a transport failure.

### Host Site Processes

**6. Receive and display**, in a new host terminal:

```bash
export IC_DIR="$HOME/IsaacCapture"
export TRANSPORT=livekit
export HOST_BUNDLE="$HOME/media-bridge-$TRANSPORT/host"
source "$HOST_BUNDLE/connection.env"
export SSL_CERT_FILE="$HOST_BUNDLE/ca.crt"
export TRANSPORT_PLUGIN="$IC_DIR/build-media-bridge/src/plugins/transport_livekit/cpp/libisaac_transport_livekit_native.so"
export MEDIA_BRIDGE_RECEIVER="$IC_DIR/build-media-bridge/examples/media_bridge/receiver/media_bridge_receiver"
```

**Mono window:**

```bash
"$MEDIA_BRIDGE_RECEIVER" --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$HOST_BUNDLE/video.token" --publisher client-camera --track cam --seconds 3600
```

**2 stream window:**

```bash
"$MEDIA_BRIDGE_RECEIVER" --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$HOST_BUNDLE/video.token" --publisher client-camera \
  --track head/left --track head/right --stereo head/left,head/right --seconds 3600
```

**3 stream window:**

```bash
"$MEDIA_BRIDGE_RECEIVER" --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$HOST_BUNDLE/video.token" --publisher client-camera \
  --track head/left --track head/right --track face/color \
  --stereo head/left,head/right --seconds 3600
```

**2 stream XR:** configure the host build with `-DBUILD_VIZ=ON
-DBUILD_MEDIA_BRIDGE_XR=ON` and rebuild `media_bridge_receiver` after installing
[visualization prerequisites](../camera_viz/README.md). Start the NVIDIA CloudXR
runtime and connect an NVIDIA CloudXR client first. In the receiver terminal:

```bash
source "$HOME/.cloudxr/run/cloudxr.env"
echo "$NV_CXR_RUNTIME_DIR"
"$MEDIA_BRIDGE_RECEIVER" --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$HOST_BUNDLE/video.token" --publisher client-camera \
  --track head/left --track head/right --stereo head/left,head/right \
  --display xr --seconds 3600
```

Use your launcher's `cloudxr.env` location if different. XR accepts exactly two
tracks; the three-stream sender can continue publishing color, but XR subscribes
only to the stereo pair. This is a stationary stereo screen, not calibrated
immersive reconstruction. Stock CPU decoded pixels are uploaded for rendering.

Use `--headless` for a delivery check. Escape/Ctrl+C stops the receiver; stop sender
and camera separately. Compare received FPS with stereo-pair FPS, not just sender
FPS. Payload Mbps excludes network overhead. Encoding is sequential across streams.
A frame timeout is not proof of camera failure: keep camera/sender/receiver logs
when diagnosing it. Append `2>&1 | tee /path/to/trial.log` if desired; log capture
is optional and `tee` overwrites that file.

For cadence diagnostics, `target_bps` is the encoder target after transport feedback;
`--bitrate` is its ceiling, not a guaranteed network rate. The V4L2 encoder limits its
rate-control buffer to one frame at the configured bitrate to reduce large
keyframe bursts. This can increase keyframe quantization; check image detail
and motion quality as well as delivery cadence. `previous_report_ms`
measures sender status-report work. The window receiver reports
`max_update_gap_ms` between texture updates, not photon-to-photon latency.
Set `ISAACCAPTURE_LOG_LEVEL=debug` before launching to include keyframe sizes,
individual window-update gaps over 100 ms, and asynchronous LiveKit RTP statistics.
These include cumulative packet-send delay and packet counts; compare their deltas.
Redirect diagnostic output to a file when investigating terminal-related stalls.

## Optional opaque-message test

Send application-defined binary status/control records without a camera. Start
both commands within 60 seconds; each fails if no message is received. First run
the site exports from steps 5/6 in the appropriate terminal.

**Host:**

```bash
"$IC_DIR/build-media-bridge/examples/media_bridge/messages/media_bridge_messages" \
  --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$HOST_BUNDLE/messages.token" --peer client-session \
  --topic media-bridge/demo --seconds 60 --verify-payload
```

**Client:**

```bash
"$IC_DIR/build-media-bridge/examples/media_bridge/messages/media_bridge_messages" \
  --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$CLIENT_BUNDLE/messages.token" --peer host-session \
  --topic media-bridge/demo --seconds 60 --verify-payload
```

Expect nonzero received totals without payload mismatches. Repeat with
`--delivery lossy` on both commands. Binary payloads are 1–1024 bytes; use
`--payload-file FILE` for custom data. Reliable delivery is not application
acknowledgement or actuator safety; applications own freshness and validation.

## Extending the bridge

For the provider implementation workflow and validation checklist, start with the
[media transport guide](../../src/core/media_transport/README.md).
Contracts, ownership and error behavior are documented beside their declarations:
[transport.hpp](../../src/core/media_transport/cpp/inc/media_transport/transport.hpp)
and [messages.hpp](../../src/core/media_transport/cpp/inc/media_transport/messages.hpp).
Implement the factories and session interfaces in a selected shared library; match
the experimental C++ ABI/toolchain. Camera drivers, encoding and presentation stay
outside the provider. Video handles with the same URL/token share a LiveKit room;
use unique track names and one process per identity.

## Sender profiles, recovery and deployment

Use [sender-profile.yaml](sender-profile.yaml) to keep stream selection, published
track names, URL, token path, encoder settings, clock peers and GPU steps together.
The sender reads YAML in C++; no Python process is added to the video path. Unknown
or duplicate keys are rejected. Paths are relative to the YAML file; `${NAME}`
requires an environment variable. An explicit CLI option replaces that YAML key,
including the whole sequence for repeated options. `track-map` maps CameraReader
stream IDs to published names; it does not change camera discovery or GPU-step
selectors. Set `clock-peer` to the recorder's actual LiveKit identity if needed.

**Choose one sender launch method below:** run locally on the client, or deploy
from the host over SSH. Both start the sender on the client; neither starts a
receiver. Running both with the same LiveKit identity makes them disconnect each
other repeatedly. Start the host receiver separately using **Host Site Processes**.

Before either option, build the launcher on the client:

```bash
cmake --build "$IC_DIR/build-media-bridge" \
  --target media_bridge_sender media_bridge_run --parallel 4
```

### Option A: Run the sender on the client

On a **prepared client**, keep the camera plugin running. Copy the template once,
then edit this copy; repeating the copy would overwrite your settings:

```bash
export IC_DIR="$HOME/IsaacCapture"
export TRANSPORT=livekit
export CLIENT_BUNDLE="$HOME/media-bridge-$TRANSPORT-client"
source "$CLIENT_BUNDLE/connection.env"
cp -n "$IC_DIR/examples/media_bridge/sender-profile.yaml" "$CLIENT_BUNDLE/sender.yaml"
export MEDIA_BRIDGE_SENDER="$IC_DIR/build-media-bridge/examples/media_bridge/sender/media_bridge_sender"
export MEDIA_BRIDGE_RUN="$IC_DIR/build-media-bridge/examples/media_bridge/supervisor/media_bridge_run"
"$MEDIA_BRIDGE_SENDER" --config "$CLIENT_BUNDLE/sender.yaml" --check-config
"$MEDIA_BRIDGE_RUN" --sender "$MEDIA_BRIDGE_SENDER" \
  --config "$CLIENT_BUNDLE/sender.yaml" \
  --restart-attempts 5 --restart-delay 1 --seconds 3600
```

`--check-config` checks parsing and basic option constraints, not camera discovery,
calibration files, credentials or network readiness. The default profile preserves
the two `head` stereo track names, with processing disabled. For another camera,
use the IDs from `--list`; the receiver/recorder must subscribe to the published
names you choose.

The supervisor retries failed sender processes with delays of 1, 2, 4, 8, 16 seconds
by default, capped at 30 seconds. Five retries means at most six sender sessions.
Each session rereads the profile/token, reopens CameraReader, rebuilds its encoders,
and starts with a keyframe. It cannot repair an expired token or an unresponsive
camera driver. The SDK handles transient network reconnection; a terminal room
failure is reported by the plugin so a new sender can join. Restart gaps are real
missing data, not continuous recording; recorders must reset/requalify their clock
mapping and track sessions. The desktop example exits when a selected track ends;
restart that receiver after a sender restart. A recorder must handle republished
tracks through its subscription callbacks.

When the profile sets a single-stream `output`, each supervised session writes a
new file named `<output>.<unique suffix>` and logs its path. Partial recordings are
preserved across retries. Direct sender runs keep the exact output filename and
refuse to overwrite it; `--segment-output` opts into separate files.

Normal sender completion does not restart. Ctrl+C/SSH hangup stops the supervisor
and its sender, with a three-second grace period before forced termination. The
supervisor's `--seconds` bounds the whole run, including retry delays, while the
profile's `seconds` bounds each sender session. Its lock prevents two supervisors
from using the same profile; it does not stop separately launched manual senders.
Stop your manual sender before starting this launcher. Camera plugins remain
under the camera framework/operator's control.

### Option B: Deploy and run the sender from the host

Stop Option A before using this alternative. For **host-initiated deployment**, create a directory containing only the client
bundle and profile, plus any per-eye remap tables. This uses the existing matched
client credentials; it does not create or replace the LiveKit server:

```bash
export PROFILE_DIR="$HOME/media-bridge-client-profile"
mkdir -p "$PROFILE_DIR"
chmod 700 "$PROFILE_DIR"
cp "$BUNDLE/client/video.token" "$BUNDLE/client/ca.crt" \
  "$BUNDLE/client/connection.env" "$PROFILE_DIR/"
cp -n "$IC_DIR/examples/media_bridge/sender-profile.yaml" "$PROFILE_DIR/sender.yaml"
# Edit sender.yaml here; keep remap paths relative to this directory.
bash "$IC_DIR/examples/media_bridge/tools/deploy_and_run.sh" \
  --client "$CLIENT_USER@$CLIENT_IP" --profile-dir "$PROFILE_DIR" \
  --client-checkout IsaacCapture --seconds 3600 --restart-attempts 5
```

The script uploads into a private temporary directory on the client, runs the
native supervisor over SSH, and removes uploaded files from the client on normal
exit or a handled hangup. Recordings created there are retained, and the client
prints their directory; prefer an absolute persistent `output` path. A failed
upload or an interrupted connection before launch may leave credentials behind;
the script reports the staging path for inspection/removal after reconnecting. Your original
client bundle is unchanged. Both sites need `ssh` and `rsync`; the client needs the
matching built sender, supervisor, transport plugin and SDK from one-time setup.
The client camera plugin and the host LiveKit server/receiver (or egocap recorder)
must already be running. Only one deployed supervisor per client user is allowed.
Logs stay in the terminal unless you explicitly redirect them.

For egocap integration, its launcher can invoke this script with the recorder's
room credentials, track mapping, clock peer and remap tables in the profile. Keep
the egocap backend/recorder and remove its legacy camera-streamer/receiver/bridge
processes for this route. This branch provides that launch boundary; it does not
silently change `examples/egocap/tools/start_system.py` or its station definitions.
Validate an actual recorded take before replacing an existing capture deployment.

## Optional GPU processing before encoding

The V4L2 sender can run an ordered chain of GPU operations between CameraReader
and NVENC. Nothing runs unless `--gpu-step` is supplied; the default S56 NV12
DMA-BUF path is unchanged. Processing currently accepts **NV12** from host memory,
CUDA rows, or Jetson DMA-BUFs. Other pixel formats remain supported by the ordinary
sender, but must be converted to NV12 before using this processing chain.

On the **client**, with the camera plugin running and the sender environment from
above, this S56 example downscales both 2560×1984 eyes to 1280×992:

```bash
"$MEDIA_BRIDGE_SENDER" --group head --all-streams \
  --gpu-step box-downscale=2 \
  --bitrate 15000000 --idr-frames 30 --camera-timeout 15 --seconds 3600 \
  --color-range limited --color-matrix bt601 --timestamp sdk-ready \
  --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$CLIENT_BUNDLE/video.token"
```

For calibrated rectification, obtain one remap table per eye from your calibration
workflow. Set `LEFT_REMAP` and `RIGHT_REMAP` to their paths **on the client**. Each
must match the resolution and orientation delivered by CameraReader, which may
be different from Gareth's receiver-oriented pipeline. A size check cannot detect
the wrong lens or eye. The table may already include crop and resize; omit the
extra downscale if it does.

```bash
"$MEDIA_BRIDGE_SENDER" --group head --all-streams \
  --gpu-step "head/left:rectify=$LEFT_REMAP" \
  --gpu-step "head/right:rectify=$RIGHT_REMAP" \
  --gpu-step box-downscale=2 \
  --bitrate 15000000 --idr-frames 30 --camera-timeout 15 --seconds 3600 \
  --color-range limited --color-matrix bt601 --timestamp sdk-ready \
  --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$CLIENT_BUNDLE/video.token"
```

On the **host**, use the same stereo receiver command as before; the published
track dimensions follow the processed output:

```bash
"$MEDIA_BRIDGE_RECEIVER" \
  --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$HOST_BUNDLE/video.token" --publisher client-camera \
  --track head/left --track head/right --stereo head/left,head/right \
  --seconds 3600
```

Steps run in command-line order. Prefix a step with a CameraReader stream ID to
apply it only there; stereo rectification requires explicit per-eye selection.
Bad tables, unknown stream IDs and incompatible dimensions fail before joining
the room. Frame IDs and capture/SDK-ready timestamps are preserved through every
step. Add `--clock-peer` only when using a configured recorder as described below.

**Extending processing:** implement `camera_bridge::GpuStep` in the shared
[gpu_ops library](../camera_livekit_bridge/gpu_ops/inc/gpu_ops/gpu_step.hpp), then
register its name in `make_gpu_step()`. `prepare()` allocates and uploads once;
`output_size()` describes the result; `enqueue()` queues pixel operations on the
provided CUDA stream without allocation or synchronization. The sender waits for
completion before releasing camera leases. No transport interface or LiveKit
patch is needed. `sine-warp` is an example effect, not lens rectification.

This reuses Gareth Morgan's processing framework and Shawn Hwang's remap kernels
from [the rectification change](https://github.com/NVIDIA/IsaacCapture/commit/c99d2aac6701bf09127674650c3d0c55ffd7d212).
The [table format and calibration-tool documentation](https://github.com/NVIDIA/IsaacCapture/blob/c99d2aac6701bf09127674650c3d0c55ffd7d212/examples/camera_livekit_bridge/GPU_PROCESSING.md#lens-rectification-the-rectify-step)
describe the `ICRMAP01` tables; the bridge itself does not estimate calibration.
Block-linear input is copied on the GPU into rows for the kernels; processed
output is a DMA-BUF handed directly to NVENC. Processing adds work, so measure
its latency separately from the unprocessed baseline.

## Recorder compatibility

The sender can answer egocap's `isaaccapture.clock-sync` protocol on the same
LiveKit participant that publishes video. Add `--clock-peer RECORDER_ID`, using
the **identity in the recorder's join token**, not its track name or room name.
Repeat this option for distinct recorder identities (up to eight). The publisher
needs permission to publish data as well as video. A dedicated worker services
clock requests without waiting for capture or encoding. The recorder must still
qualify the resulting clock mapping and refuse stale or uncertain mappings;
clock replies alone do not establish accurate synchronization.

For a prepared client, after starting its camera plugin and sourcing the client
bundle as above:

```bash
"$MEDIA_BRIDGE_SENDER" --group head --all-streams \
  --bitrate 15000000 --idr-frames 30 --camera-timeout 15 --seconds 3600 \
  --color-range limited --color-matrix bt601 --timestamp sdk-ready \
  --clock-peer "$RECORDER_ID" \
  --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$CLIENT_BUNDLE/video.token"
```

Set `RECORDER_ID` to the identity provisioned by your egocap deployment first.
Colour settings in this command retain the example's defaults: select the values
that actually describe your camera's NV12 output. For SIPL output known to be
full-range BT.709, use `--color-range full --color-matrix bt709`. NV12 input is
not recoloured: these flags describe its samples and control H.264 VUI signalling.
On V4L2, a compressed-bitstream filter ensures those flags are present even when
the JetPack driver accepts a colour control but emits different flags. This adds
compressed-packet processing, not a decoded-frame CPU copy; its high-resolution
performance still needs validation.
For RGB/BGRA/gray input they also select the conversion into encoded YUV. Camera
exposure, gain and white balance remain camera-plugin settings.

`--idr-frames N` sets the encoder's keyframe interval in frames (1–36000);
omitting it retains one second at the camera frame rate. Transport keyframe
requests and encoder reconfiguration can create additional keyframes. Bitrate is
per track and remains subject to transport feedback. The one-frame V4L2
rate-control buffer and direct NV12 DMA-BUF path remain enabled.

| Sender option | Frame metadata time | egocap `timestamp_basis` |
| --- | --- | --- |
| `--timestamp sdk-ready` (default) | CameraReader `sdk_ready_ns`, converted to microseconds | `PUBLISHER_MONOTONIC_US` |
| `--timestamp capture` | CameraReader `capture_ns`, converted to microseconds | `SENSOR_CAPTURE_MONOTONIC_US` |

Both times use the **sender machine's monotonic clock**. Capture mode rejects
unknown, invalid or non-advancing times; it never silently substitutes SDK-ready
time. The camera plugin defines which exposure moment `capture_ns` represents;
this mode does not establish hardware stereo synchronization or add a camera
clock-accuracy guarantee. Configure egocap's stream basis to match the sender;
this selection is not automatically advertised to the recorder. Frame ID and time
remain shared by all eyes of one CameraReader frame set. The recorder must map
these timestamps using clock replies from the same publisher identity.

This adds recorder protocol compatibility. GPU processing and sender supervision
are described above; egocap station/launcher integration and recorded-take validation remain
separate work. Test the recorder's actual SDK metadata support before recording a
take. No additional LiveKit SDK patches are required for these options.

## Experimental patch-free RTP receive and CUDA IPC

The unmodified LiveKit Go SDK receives
RTP/H.264 and passes complete access units over a private Unix socket to a C++
receive plugin. FFmpeg/NVDEC decodes into CUDA NV12; the existing GPU viewer can
consume it directly or through CUDA IPC. Decoded pixels never pass through host
memory on these GPU paths. Compressed bytes do pass through host memory.

It does **not** load the patched LiveKit SDK. It uses the stock sender and LiveKit
server from the setup above. The helper negotiates public packet-trailer support
and preserves frame IDs, timestamps and optional application timing markers.
Thus stereo pairing and clock-qualified PP2P work without SDK patches, too.
It delivers complete frames immediately after bounded RTP reordering; it does not
use libwebrtc's playout-delay controller. This experimental provider is receive-only;
keep the existing provider for publishing and opaque messages.

### Build on the host

Install [Go 1.27.5 or newer](https://go.dev/doc/install), and the host SDK/build
prerequisites above, plus `libavcodec-dev libavutil-dev libswscale-dev libglew-dev`
and the NVIDIA CUDA Toolkit. Older Go installations require automatic toolchain
downloads to satisfy the module minimum. The Go module pins the unmodified SDK revision and
checksums; no vendor source patches are applied. Build in a separate directory:

```bash
export IC_DIR="$HOME/IsaacCapture"
export PATH="$HOME/media-bridge-deps/go/bin:$PATH"
cd $IC_DIR
cmake -S . -B build-media-bridge-rtp \
  -DBUILD_VIZ=OFF -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON \
  -DBUILD_MEDIA_BRIDGE_SENDER=OFF -DBUILD_MEDIA_BRIDGE_RECEIVER=ON \
  -DBUILD_MEDIA_BRIDGE_XR=OFF -DBUILD_PYTHON_BINDINGS=OFF \
  -DBUILD_TRANSPORT_LIVEKIT_NATIVE=ON \
  -DMEDIA_BRIDGE_LIVEKIT_RTP=ON \
  -DMEDIA_BRIDGE_GPU=ON \
  -DLiveKit_DIR="$HOME/media-bridge-deps/livekit-sdk-ubuntu-24.04-x64-1.13.1/lib/cmake/LiveKit"
cmake --build build-media-bridge-rtp \
  --target isaac_transport_livekit_rtp media_bridge_receiver --parallel 4
(cd src/plugins/transport_livekit/rtp/go && \
  go test -race ./... && \
  go build -o "$IC_DIR/build-media-bridge-rtp/bin/media_bridge_rtp" .)
```

### Run the camera and sender on the client

Keep the matching LiveKit server and bundles from Network setup. Start the camera
plugin as above. Rebuild the stock sender and provider from this branch to match the frame ABI. Run only one sender:

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_BUNDLE="$HOME/media-bridge-livekit-client"
source "$CLIENT_BUNDLE/connection.env"
export SSL_CERT_FILE="$CLIENT_BUNDLE/ca.crt"
"$IC_DIR/build-media-bridge/examples/media_bridge/sender/media_bridge_sender" \
  --group head --all-streams --bitrate 15000000 --idr-frames 30 \
  --camera-timeout 15 --seconds 3600 --timestamp sdk-ready \
  --color-range limited --color-matrix bt601 --latency \
  --transport-plugin "$IC_DIR/build-media-bridge/src/plugins/transport_livekit/cpp/libisaac_transport_livekit_native.so" \
  --url "$LIVEKIT_URL" --token-file "$CLIENT_BUNDLE/video.token"
```

### Host terminal 1: clock qualification

Use the client login and address configured above. `--host-key-alias` is only
needed when using a previously verified SSH identity under another address.
Pass `--host-key-alias VERIFIED_NAME` in that case. Do not disable host-key checking.

```bash
export IC_DIR="$HOME/IsaacCapture"
export LOG_DIR="$HOME/media-bridge-results/rtp"
export CLIENT_USER="[username_on_client]"
export CLIENT_IP=192.168.90.2
mkdir -p "$LOG_DIR"
python3 "$IC_DIR/examples/media_bridge/tools/clock_probe.py" \
  --client "$CLIENT_USER@$CLIENT_IP" --output "$LOG_DIR/clock.txt"
```

### Host terminal 2: RTP helper

Stop any other receiver that uses this bundle's video token: two connections with
one identity evict each other. The helper uses TLS verification through `ca.crt`.
Its socket is owner-only and is removed on normal exit; an existing socket causes
a clear startup failure rather than replacing a running helper.

```bash
export IC_DIR="$HOME/IsaacCapture"
export HOST_BUNDLE="$HOME/media-bridge-livekit/host"
source "$HOST_BUNDLE/connection.env"
export SSL_CERT_FILE="$HOST_BUNDLE/ca.crt"
"$IC_DIR/build-media-bridge-rtp/bin/media_bridge_rtp" \
  --url "$LIVEKIT_URL" --token-file "$HOST_BUNDLE/video.token" \
  --publisher client-camera --tracks head/left,head/right \
  --socket "$XDG_RUNTIME_DIR/media-bridge-rtp.sock"
```

### Host terminal 3: stereo CUDA IPC viewer

```bash
export IC_DIR="$HOME/IsaacCapture"
export HOST_BUNDLE="$HOME/media-bridge-livekit/host"
export LOG_DIR="$HOME/media-bridge-results/rtp"
"$IC_DIR/build-media-bridge-rtp/examples/media_bridge/receiver/media_bridge_receiver" \
  --transport-plugin "$IC_DIR/build-media-bridge-rtp/src/plugins/transport_livekit/rtp/cpp/libisaac_transport_livekit_rtp.so" \
  --url "unix:$XDG_RUNTIME_DIR/media-bridge-rtp.sock" \
  --token-file "$HOST_BUNDLE/video.token" --publisher client-camera \
  --track head/left --track head/right --stereo head/left,head/right \
  --display gpu-ipc --clock-file "$LOG_DIR/clock.txt" --seconds 3600
```

For direct GPU display, change `--display gpu-ipc` to `--display gpu`. To omit
PP2P reporting, omit `--clock-file` and the clock-probe process. The viewer's token
argument is retained for CLI compatibility; only the helper connects to LiveKit.
For other cameras, match the helper/viewer track names to the sender's published
tracks. Stereo matching requires real sender metadata; RTP timestamps alone are
not used to invent matching camera identities.

The adapter bounds reordering and compressed-frame queues, requests IDRs after
loss, and resets decode references after discontinuities. Publisher stop/start is
supported within the viewer's existing 15-second no-frame limit. A lost helper or
room connection requires restarting the helper/viewer. PP2P ends at viewer submit,
not display scanout; these results are not optical latency measurements.
For continuous supervised service, pass `--seconds 0` to `media_bridge_run`; it
also runs the sender without a time limit and retries unexpected successful exits.
The retry budget and delay reset after 60 seconds of child uptime. Stop with Ctrl-C.
