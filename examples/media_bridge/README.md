<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Media Bridge

Media bridge distributes the workload of robotic activity between the robot site itself,
designated the role of CLIENT, and a workstation, designated the role of HOST. Multi-modal
media can be transfessred both directions between the two, be it loss-less, lossy, or
abstracted into an opaquae data channel by the operator.
Media bridge extensively uses two abstractions, one for the camera (or sensor) and one
for the network transport between the two roles. A typical video installation will take
the form:

> Native camera plugin → CameraReader → Video encoder → Native transport plugin →
Receiver/Recorder/Display

TCP is built in and is the default; LiveKit is a sample of an optional
transport plugin. LiveKit uses the unmodified C++ SDK. Camera SDKs stay in their
plugins; the bridge supports host NV12/GRAY8 and, with format conversion,
BGRA8/RGBA8 and CUDA pixels. Linux clients can use V4L2/NVENC or the
optional FFmpeg software encoder. No Python or GStreamer process is needed.

The stock LiveKit C++ provider returns CPU RGBA. The [real-time protocol (RTP) receive path](#option-c-gpu-or-cuda-ipc--livekit-rtp)
adds GPU receive, CUDA IPC and clock-qualified partial-P2P measurement without SDK patches. Frame metadata
alone does not synchronize the two machines. TCP also supports continuous sample
blocks, demonstrated below with synthetic audio and tactile streams.

## Choose your transport

Start with **TCP** for a direct connection on a trusted LAN/VPN. Install **LiveKit**
only if you want its SFU, congestion control and room-based publishing/subscription.
You can install both and use the same bridge executables for either path.

| Choice | One-time installation | How the run commands select it |
| --- | --- | --- |
| TCP (default) | Bridge and a camera plugin; no transport SDK or server | Omit `--transport-plugin`; use `tcp-listen://` on the client and `tcp://` on the host |
| LiveKit | Bridge, camera plugin, LiveKit SDK/plugin; Docker Compose on the server host | Pass the LiveKit library with `--transport-plugin`, a `wss://` URL and a token file |
| Third-party transport | Bridge, camera plugin and that provider's library/dependencies | Pass its library with `--transport-plugin` and use its documented endpoint/credentials |

TCP commands deliberately omit the plugin argument. Both sites must use matching
transport protocols; there is no automatic fallback between them.

## Identifying the Host/Client Network

For this guide, connect both computers to the same reachable LAN or VPN so that
host and client can communicate. This can be a shared office network or a direct
Ethernet cable. Routed networks can also work when routing and firewall rules
permit the connection; sharing a network alone does not open the required ports.

On **each computer**, open a terminal and run:

```bash
ip -brief -4 address
```

This lists network interfaces, their state and their IPv4 addresses. For example,
`eno1 UP 192.168.90.2/24` means that interface has address `192.168.90.2`; omit
`/24` when entering the address below. Choose the Ethernet, Wi-Fi or VPN interface
that connects the two computers. Do not use `lo` / `127.0.0.1` (the computer itself)
or Docker/container bridge addresses. If an interface has no IPv4 address,
configure its network connection first; attaching a direct cable does not
necessarily assign addresses automatically.

On the **host**, set these variables using the addresses you found:

```bash
export HOST_IP=192.168.90.1
export CLIENT_IP=192.168.90.2
export CLIENT_USER=username
```

These are example addresses for a configured hardwired connection. Replace them
with your host and client's actual network addresses. Replace `username` with
the login name on the **client**, which may differ from your host login. Run
`whoami` in a local client terminal if you are unsure of that name.

To operate client processes from the host, open another host terminal, repeat
the variable exports above, and connect with:

```bash
ssh $CLIENT_USER@$CLIENT_IP
```

The client must have an SSH server running and allow SSH through its firewall.
On first connection, verify the displayed host-key fingerprint against the client
before accepting it, then authenticate with your client password or SSH key.
After login, commands in that terminal run on the **client**; use a separate
terminal for each long-running process. Run `hostname` and `whoami` to check
which computer and account you are using. `exit` returns to the host.

Variables belong to the terminal where you set them: new terminals and SSH
sessions do not automatically inherit these settings. Set the needed variables
again there. Later command blocks include example addresses; replace those with
the same addresses you identified here so they do not overwrite your settings
with a different network. The transport-specific firewall steps appear below.

# One-time Preparation for Two Computer Sites

Clone Isaac Capture to **both the host and client** first, using the same source
revision. Set the installation path in each terminal. In the most common video
application, the host receives/displays; the client captures/encodes.

```bash
export TRANSPORT=tcp
export IC_DIR="$HOME/IsaacCapture"
cd $IC_DIR
```

`TRANSPORT` is a shell variable used to name credential bundles, **not a
C++ build define or an automatic provider selector**. To use a plugin like LiveKit,
use `TRANSPORT=livekit`, but additionally follow the LiveKit commands, which pass
the library, URL and credentials explicitly.

Install the repository [build prerequisites](../../CONTRIBUTING.md). Choose
**Option A** for TCP only, **Option B** for LiveKit plus the built-in TCP baseline,
or follow a third-party provider's installation instructions after building the
baseline. You do not need to install LiveKit to use TCP or another provider.
Build the [camera plugin](#camera-plugin-build--client) once on the client,
regardless of transport. Credentials never install source code or libraries.

### Option A: TCP only (default)

#### Host build — TCP

Install FFmpeg and SDL2 development packages. CPU decoding is the default. To build CUDA decoding
and the GPU/IPC viewers, set `MEDIA_BRIDGE_GPU=ON` with a working CUDA Toolkit.
CMake retains options in an existing build directory. The CPU-only commands below
explicitly turn off host GPU processing and the optional LiveKit RTP adapter;
enable them later only when selecting those paths.

```bash
export IC_DIR="$HOME/IsaacCapture"
cd $IC_DIR
sudo apt-get install -y pkg-config libavcodec-dev libavutil-dev libswscale-dev libsdl2-dev libglew-dev
cmake -S . -B build-media-bridge -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON \
  -DBUILD_MEDIA_BRIDGE_SENDER=OFF -DBUILD_MEDIA_BRIDGE_RECEIVER=ON \
  -DBUILD_TRANSPORT_LIVEKIT_NATIVE=OFF -DBUILD_PLUGINS=OFF \
  -DBUILD_VIZ=OFF -DBUILD_MEDIA_BRIDGE_XR=OFF -DMEDIA_BRIDGE_GPU=OFF \
  -DMEDIA_BRIDGE_HOST_PROCESSING=OFF -DMEDIA_BRIDGE_LIVEKIT_RTP=OFF \
  -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF
cmake --build build-media-bridge --parallel 4 --target media_bridge_receiver media_bridge_messages
```

#### Client build — TCP

For a Jetson with NVENC, install the JetPack-matched CUDA Toolkit and Jetson
Multimedia API, plus `pkg-config libavcodec-dev libavutil-dev libswscale-dev`.
Build the sender independently of any network SDK:

```bash
export IC_DIR="$HOME/IsaacCapture"
cd $IC_DIR
cmake -S . -B build-media-bridge -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON \
  -DBUILD_MEDIA_BRIDGE_SENDER=ON -DBUILD_MEDIA_BRIDGE_RECEIVER=OFF \
  -DMEDIA_BRIDGE_V4L2=ON -DMEDIA_BRIDGE_SOFTWARE_ENCODER=OFF -DMEDIA_BRIDGE_GPU=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=native \
  -DBUILD_TRANSPORT_LIVEKIT_NATIVE=OFF -DBUILD_PLUGINS=OFF -DBUILD_VIZ=OFF \
  -DBUILD_MEDIA_BRIDGE_XR=OFF \
  -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF
cmake --build build-media-bridge --parallel 4 --target media_bridge_sender media_bridge_messages
```

On a machine without NVENC, replace `MEDIA_BRIDGE_V4L2=ON` with `OFF`, set
`MEDIA_BRIDGE_SOFTWARE_ENCODER=ON`, and omit the CUDA compiler/architecture flags.
The software backend requires FFmpeg with libx264 and host-memory camera output.

### Option B: LiveKit plugin (TCP remains available)

Extract the [LiveKit C++ SDK 1.13.1](https://github.com/livekit/client-sdk-cpp/releases/tag/v1.13.1)
archive matching each machine's OS/architecture outside the checkout. Set
`LIVEKIT_CPP_DIR` to that installation. These builds include the built-in TCP
provider too, so you can test both without two application builds. If you already
built Option A, reconfigure the same build directory with the commands below.
The stock LiveKit receiver returns CPU frames; the optional
[RTP receive path](#option-c-gpu-or-cuda-ipc--livekit-rtp) adds GPU decode.

#### Host build — LiveKit

Install Docker Engine with Compose separately. This build needs SDL2 and OpenSSL;
the native setup tool generates certificates and tokens without downloading Python packages.

```bash
export IC_DIR="$HOME/IsaacCapture"
export TRANSPORT=livekit
sudo apt-get install -y pkg-config libavcodec-dev libavutil-dev libswscale-dev libsdl2-dev libssl-dev curl
export LIVEKIT_CPP_DIR="$HOME/media-bridge-deps/livekit-sdk-ubuntu-24.04-x64-1.13.1"
cd $IC_DIR
cmake -S . -B build-media-bridge -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_VIZ=OFF -DBUILD_MEDIA_BRIDGE_XR=OFF -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON \
  -DBUILD_MEDIA_BRIDGE_SENDER=OFF -DBUILD_MEDIA_BRIDGE_RECEIVER=ON \
  -DMEDIA_BRIDGE_GPU=OFF -DMEDIA_BRIDGE_HOST_PROCESSING=OFF -DMEDIA_BRIDGE_LIVEKIT_RTP=OFF \
  -DBUILD_TRANSPORT_LIVEKIT_NATIVE=ON -DBUILD_PLUGINS=OFF \
  -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF \
  -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF -DISAAC_TELEOP_PYTHON_VERSION=3.12 \
  -DLiveKit_DIR="$LIVEKIT_CPP_DIR/lib/cmake/LiveKit"
cmake --build build-media-bridge --parallel 4 --target \
  media_bridge_receiver media_bridge_messages media_bridge_setup_network isaac_transport_livekit_native
```

#### Client build — LiveKit

For Jetson Orin/Thor install Jetson Multimedia API and CUDA matching JetPack.
The `v4l2` backend uses NVIDIA's MMAPI encoder, not an arbitrary Linux V4L2 device.
Install `pkg-config libavcodec-dev libavutil-dev` as well: FFmpeg's `h264_metadata`
and `hevc_metadata` filters normalize encoded colour signalling without decoding video.

```bash
sudo apt-get install -y pkg-config libavcodec-dev libavutil-dev
```

```bash
export IC_DIR="$HOME/IsaacCapture"
export TRANSPORT=livekit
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

### Option C: LiveKit RTP receive with GPU/CUDA IPC — host

Complete [Option B](#option-b-livekit-plugin-tcp-remains-available) on both sites.
On the host, install [Go](https://go.dev/doc/install) matching the minimum version
in [go.mod](../../src/plugins/transport_livekit/rtp/go/go.mod),
`libavcodec-dev libavutil-dev libswscale-dev libglew-dev`, and the NVIDIA CUDA Toolkit. Older Go installations require automatic toolchain downloads to satisfy the module minimum. The Go module pins the unmodified SDK revision and
checksums; no vendor source patches are applied. Build in a separate directory:

```bash
export IC_DIR="$HOME/IsaacCapture"
export PATH="$HOME/media-bridge-deps/go/bin:$PATH"
cd $IC_DIR
cmake -S . -B build-media-bridge-rtp -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_VIZ=OFF -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON \
  -DBUILD_MEDIA_BRIDGE_SENDER=OFF -DBUILD_MEDIA_BRIDGE_RECEIVER=ON \
  -DBUILD_MEDIA_BRIDGE_XR=OFF -DBUILD_PYTHON_BINDINGS=OFF \
  -DBUILD_TRANSPORT_LIVEKIT_NATIVE=ON -DBUILD_PLUGINS=OFF -DBUILD_TESTING=OFF \
  -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF \
  -DMEDIA_BRIDGE_PATCHED_LIVEKIT=OFF -DMEDIA_BRIDGE_LIVEKIT_RTP=ON \
  -DMEDIA_BRIDGE_GPU=ON \
  -DLiveKit_DIR="$HOME/media-bridge-deps/livekit-sdk-ubuntu-24.04-x64-1.13.1/lib/cmake/LiveKit"
cmake --build build-media-bridge-rtp \
  --target isaac_transport_livekit_rtp media_bridge_receiver --parallel 4
(cd src/plugins/transport_livekit/rtp/go && \
  go test -race ./... && \
  go build -o "$IC_DIR/build-media-bridge-rtp/bin/media_bridge_rtp" .)
```

This host-only receive mode uses the same stock LiveKit sender, SFU and credentials
as Option B. It receives compressed RTP through the unmodified Go SDK, then
decodes with NVDEC. Compressed bytes use CPU memory; decoded GPU pixels remain
on the GPU, including when passed to the managed viewer through CUDA IPC.
No LiveKit SDK patches are required.

### Camera plugin build — client

This preparation is shared by TCP, LiveKit and third-party transports.
Use any compatible CameraReader plugin. Camera and sender run as the same normal
user. Do not run two plugins with the same group name. The host needs no camera
YAML: stream names are selected below and dimensions arrive with the video.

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

**OAK:** install the C++ DepthAI 3 SDK and USB udev rules following the
[OAK plugin guide](../../src/plugins/camera_oak/README.md). Python `depthai` alone
is insufficient. Existing working installations can be reused. Adjust these SDK
and dependency paths (including the architecture triplet). Keep both prefixes:
the SDK installation alone may not include its static-link dependencies. If
CMake reports a missing imported target such as `fmt::fmt`, verify the dependency
prefix and update this checkout before retrying configure:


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

**Argus / Sensing:** install the board vendor's driver and trigger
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
CameraReader retains the plugin's capture timeline. The default timestamp is
`sdk_ready_ns`, not sensor exposure time. TCP and the LiveKit RTP receive path
support clock-qualified partial-P2P; stock LiveKit C++ receive lacks the markers
needed for that complete measurement.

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

# Network Setup for Two Computer Sites

Follow these steps for either transport. Choose one connection block per process;
the camera, encoding and display commands are otherwise shared. All command blocks
use Bash. Arrays such as `SENDER_CONNECTION` hold explicit CLI arguments and preserve
quoting; they are not launch scripts and do not choose a provider automatically.
Repeat the appropriate connection block in every new process terminal. Use the
addresses and client username identified above; sample IPs must be replaced.

| Mode | One-time build | Host processes for video | Qualified PP2P |
| --- | --- | --- | --- |
| TCP CPU window | Option A | Receiver/viewer | Yes, with clock probe |
| TCP GPU or CUDA IPC | Option A with `MEDIA_BRIDGE_GPU=ON` | Receiver (launches its viewer child for IPC) | Yes, with clock probe |
| LiveKit CPU window | Option B | SFU + receiver/viewer | Unavailable in stock C++ receive |
| LiveKit RTP GPU or CUDA IPC | Option B + host Option C | SFU + RTP helper + receiver (managed viewer child for IPC) | Yes, with clock probe |

For the full LiveKit RTP/CUDA IPC test, follow LiveKit setup in steps 1–2, the
shared camera and LiveKit sender in steps 3–4, **Option C** in step 5, and profiling
in step 7. Messaging in step 6 is independent and optional. The clock probe is
an additional host terminal only when measuring latency; it is not needed for video.

## 1. Prepare transport services and credentials

**TCP:** skip this step. The sender itself listens on the client; no SFU, SDK,
certificates or token bundle is needed. This baseline has no encryption or
authentication; use a trusted LAN or protected VPN. TCP retransmission can add
latency under loss. It does not provide LiveKit's congestion control or room service.

**LiveKit (including RTP receive):** perform the host setup below. For another
plugin, follow its service/credential instructions here and use its library and
endpoint in the connection blocks below. Not every provider offers every capability.

### LiveKit — host

**Generate matched credentials.**

Stop existing sender/receiver/message processes before replacing credentials.
Use your reachable LAN/VPN addresses; these are direct-Ethernet examples:

```bash
export HOST_IP=192.168.90.1     # Replace with the host's IP
export CLIENT_IP=192.168.90.2   # Replace with the client's IP
export CLIENT_USER="[username]" # Replace with the client's login

export TRANSPORT=livekit
export BUNDLE="$HOME/media-bridge-$TRANSPORT"

export IC_DIR="$HOME/IsaacCapture"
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

**Start LiveKit and check TLS.** Stop any older server using its own Compose
file first; servers cannot share ports.

```bash
docker compose -f "$BUNDLE/host/compose.yaml" up -d
curl --fail --silent --show-error --noproxy '*' --connect-timeout 5 \
  --cacert "$BUNDLE/host/ca.crt" --write-out '\nLiveKit HTTP status: %{http_code}\n' \
  "https://$HOST_IP:8443/"
```

Expect `OK` and status `200`; retry if the server is still starting.

**Transfer only client credentials** after stopping client processes:

```bash
export CLIENT_BUNDLE_NAME="media-bridge-$TRANSPORT-client"
ssh "$CLIENT_USER@$CLIENT_IP" "umask 077; mkdir -p \"\$HOME/$CLIENT_BUNDLE_NAME\"" &&
scp -r "$BUNDLE/client/." "$CLIENT_USER@$CLIENT_IP:$CLIENT_BUNDLE_NAME/"
```

Do not restart clients until transfer succeeds. Reuse these stable directories;
keep recordings and logs elsewhere.

## 2. Configure firewalls

Use your site addresses in each terminal. These commands add UFW rules without
enabling or disabling UFW; they assume outgoing traffic is allowed. Use equivalent
rules if your machines use another firewall.

**TCP — client:** allow the host to reach the video listener. The optional messaging
listener uses a different port; no additional host inbound rule is needed for
these client-listener examples.

```bash
export HOST_IP=192.168.90.1
export CLIENT_IP=192.168.90.2
sudo ufw allow from "$HOST_IP" to "$CLIENT_IP" port 17600 proto tcp
sudo ufw allow from "$HOST_IP" to "$CLIENT_IP" port 17601 proto tcp
```

**LiveKit — host:**

```bash
export CLIENT_IP=192.168.90.2
sudo ufw allow from "$CLIENT_IP" to any port 8443 proto tcp
sudo ufw allow from "$CLIENT_IP" to any port 7881 proto tcp
sudo ufw allow from "$CLIENT_IP" to any port 7882 proto udp
```

**LiveKit — client:** client UDP ports are dynamic; permit UDP from the host.

```bash
export HOST_IP=192.168.90.1
sudo ufw allow from "$HOST_IP" proto udp
```

LiveKit port 7880 stays loopback-only. The RTP helper's local Unix socket needs
no network firewall rule. To remove a rule you added, repeat it with
`ufw delete allow`; preserve pre-existing rules.

## 3. Start the camera plugin — client

Choose one command below and leave it running in its own client terminal.
Then start the sender in a separate client terminal using step 4.

ZED **two-stream stereo**:

```bash
export IC_DIR="$HOME/IsaacCapture"
"$IC_DIR/build-camera-zed/src/plugins/camera_zed/app/camera_zed_plugin" \
  --config="$IC_DIR/examples/media_bridge/zed-cameras.yaml"
```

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

Argus **S56 stereo, 2560x1984 at 30 fps** (Orin client):

```bash
export IC_DIR="$HOME/IsaacCapture"
"$IC_DIR/build-camera-argus/src/plugins/camera_argus/app/camera_argus_plugin" \
  --config="$IC_DIR/examples/media_bridge/argus-s56-stereo.yaml"
```

Wait until the plugin reports `head` ready before starting the sender. If it
reports a missing sensor or mode, fix the board/configuration first. The initial
pair can take several seconds to arrive.

## 4. Start the sender — client terminal

Keep the camera plugin running. Choose **one** connection block in a new client
terminal, then run one of the shared sender commands below.

**TCP connection:**

```bash
export IC_DIR="$HOME/IsaacCapture"
export TRANSPORT=tcp
export CLIENT_IP=192.168.90.2
export MEDIA_BRIDGE_SENDER="$IC_DIR/build-media-bridge/examples/media_bridge/sender/media_bridge_sender"
SENDER_CONNECTION=(--url "tcp-listen://$CLIENT_IP:17600/client-camera")
"$MEDIA_BRIDGE_SENDER" --list
```

**LiveKit connection (also used with RTP/GPU receive):**

```bash
export IC_DIR="$HOME/IsaacCapture"
export TRANSPORT=livekit
export CLIENT_BUNDLE="$HOME/media-bridge-$TRANSPORT-client"
source "$CLIENT_BUNDLE/connection.env"
export SSL_CERT_FILE="$CLIENT_BUNDLE/ca.crt"
export TRANSPORT_PLUGIN="$IC_DIR/build-media-bridge/src/plugins/transport_livekit/cpp/libisaac_transport_livekit_native.so"
export MEDIA_BRIDGE_SENDER="$IC_DIR/build-media-bridge/examples/media_bridge/sender/media_bridge_sender"
SENDER_CONNECTION=(--transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL"
  --token-file "$CLIENT_BUNDLE/video.token")
"$MEDIA_BRIDGE_SENDER" --list
curl --fail --silent --show-error --noproxy '*' --connect-timeout 5 \
  --cacert "$CLIENT_BUNDLE/ca.crt" --write-out '\nHTTP status: %{http_code}\n' \
  "${LIVEKIT_URL/wss:/https:}/"
```

Expect TLS status `200`. The camera list must show the streams selected below.
No camera discovery means the camera plugin is not running/reachable under this
user; a successful server HTTP check alone does not prove camera readiness.

**Mono color** (OAK `head/color`, published as `cam`):

```bash
"$MEDIA_BRIDGE_SENDER" "${SENDER_CONNECTION[@]}" \
  --group head --stream head/color --track cam \
  --bitrate 4000000 --idr-frames 30 --camera-timeout 15 --seconds 3600 \
  --profiling on
```

**Two streams** (ZED/OAK stereo group `head`):

```bash
"$MEDIA_BRIDGE_SENDER" "${SENDER_CONNECTION[@]}" \
  --group head --all-streams \
  --bitrate 4000000 --idr-frames 30 --camera-timeout 15 --seconds 3600 \
  --profiling on
```

**Argus/Sensing S56 high-resolution stereo** (15 Mbps ceiling per eye):

```bash
"$MEDIA_BRIDGE_SENDER" "${SENDER_CONNECTION[@]}" \
  --group head --all-streams \
  --bitrate 15000000 --idr-frames 30 \
  --camera-timeout 15 --seconds 3600 --profiling on
```

**Three streams** (OAK `head` stereo plus `face/color`; use `oak-three-streams.yaml`):

```bash
"$MEDIA_BRIDGE_SENDER" "${SENDER_CONNECTION[@]}" \
  --group head --group face --all-streams \
  --bitrate 4000000 --idr-frames 30 --camera-timeout 15 --seconds 3600 \
  --profiling on
```

`--bitrate` is per stream. Add `--encoder software` for a software-only build.
`--seconds 3600` is a one-hour maximum; Ctrl-C stops earlier. The camera timeout
allows 15 seconds for frame delivery to recover, then exits; it does not restart
the camera plugin. Stop the sender before the camera. Restart the existing sender
to change streams; do not start a competing sender on the same port or LiveKit identity.

Multi-stream track names equal camera stream IDs unless explicitly mapped.
Stereo eyes retain one frame-set identity; independent groups such as OAK `head`
and `face` are not exposure-synchronized. Camera YAML stays on the client;
credential transfer does not update source, executables or camera configuration.
TCP keeps encoding without a viewer and requests a fresh keyframe on connection.
One viewer is served per track; a replacement connection supersedes the old one.

## 5. Receive and display — host

Choose one receive mode below, then run the matching shared mono/stereo/three-stream
command. Start the sender first: TCP `Connection refused` usually means no sender
is listening at the selected client address/port. Choose only one LiveKit receiver
identity: stop stock receive before starting the RTP helper with the same token.

### Option A: CPU window — TCP or LiveKit

**TCP connection:**

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=192.168.90.2
export MEDIA_BRIDGE_RECEIVER="$IC_DIR/build-media-bridge/examples/media_bridge/receiver/media_bridge_receiver"
export VIEWER_MODE=window
RECEIVER_CONNECTION=(--url "tcp://$CLIENT_IP:17600/host-viewer")
```

**LiveKit connection:**

```bash
export IC_DIR="$HOME/IsaacCapture"
export TRANSPORT=livekit
export HOST_BUNDLE="$HOME/media-bridge-$TRANSPORT/host"
source "$HOST_BUNDLE/connection.env"
export SSL_CERT_FILE="$HOST_BUNDLE/ca.crt"
export MEDIA_BRIDGE_RECEIVER="$IC_DIR/build-media-bridge/examples/media_bridge/receiver/media_bridge_receiver"
export TRANSPORT_PLUGIN="$IC_DIR/build-media-bridge/src/plugins/transport_livekit/cpp/libisaac_transport_livekit_native.so"
export VIEWER_MODE=window
RECEIVER_CONNECTION=(--transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL"
  --token-file "$HOST_BUNDLE/video.token")
```

Stock LiveKit C++ receive returns CPU RGBA and cannot provide complete PP2P timing.
For GPU decoding or complete timing, select Option C instead.

### Option B: GPU or CUDA IPC — TCP

Requires the host TCP build with `MEDIA_BRIDGE_GPU=ON` and a working NVIDIA CUDA
Toolkit/GPU. Choose `gpu` for direct display or `gpu-ipc` for the managed viewer
process. In the host viewer terminal:

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=192.168.90.2
export MEDIA_BRIDGE_RECEIVER="$IC_DIR/build-media-bridge/examples/media_bridge/receiver/media_bridge_receiver"
export VIEWER_MODE=gpu-ipc
RECEIVER_CONNECTION=(--url "tcp://$CLIENT_IP:17600/host-viewer")
```

### Option C: GPU or CUDA IPC — LiveKit RTP

Requires host **one-time Option C**. Use the normal LiveKit sender from step 4.
This mode requires two host terminals for video; a third is optional for clock
qualification in step 7. The receiver launches the IPC viewer child automatically.
Terminal 1 runs the helper. Terminal 2 runs both the connection exports below and
the selected shared viewer command; do not open a separate terminal for that command.

**Host terminal 1 — RTP helper:** keep this running. The helper verifies TLS with
`ca.crt`. Select tracks matching the sender and the viewer. The default below is
stereo; for OAK three-stream viewing, replace the value of `RTP_TRACKS` with
`head/left,head/right,face/color`; for the mono sender use `cam`.
Restart the helper after changing its track list. Requesting a track the running
helper was not configured to serve can close the viewer with
`RTP adapter disconnected`.

```bash
export IC_DIR="$HOME/IsaacCapture"
export TRANSPORT=livekit
export HOST_BUNDLE="$HOME/media-bridge-$TRANSPORT/host"
source "$HOST_BUNDLE/connection.env"
export SSL_CERT_FILE="$HOST_BUNDLE/ca.crt"
export RTP_TRACKS=head/left,head/right
"$IC_DIR/build-media-bridge-rtp/bin/media_bridge_rtp" \
  --url "$LIVEKIT_URL" --token-file "$HOST_BUNDLE/video.token" \
  --publisher client-camera --tracks "$RTP_TRACKS" \
  --socket "$XDG_RUNTIME_DIR/media-bridge-rtp.sock"
```

The private socket is owner-only and removed on normal exit. An existing socket
causes a startup failure; first check for an already-running helper. The helper
and viewer must run as the same user with the same `XDG_RUNTIME_DIR`.

**Host terminal 2 — receiver connection:** choose `gpu-ipc` for CUDA IPC or `gpu`
for direct GPU display. Then run a shared viewer command below in this terminal.

```bash
export IC_DIR="$HOME/IsaacCapture"
export HOST_BUNDLE="$HOME/media-bridge-livekit/host"
export MEDIA_BRIDGE_RECEIVER="$IC_DIR/build-media-bridge-rtp/examples/media_bridge/receiver/media_bridge_receiver"
export VIEWER_MODE=gpu-ipc
RECEIVER_CONNECTION=(
  --transport-plugin "$IC_DIR/build-media-bridge-rtp/src/plugins/transport_livekit/rtp/cpp/libisaac_transport_livekit_rtp.so"
  --url "unix:$XDG_RUNTIME_DIR/media-bridge-rtp.sock"
  --token-file "$HOST_BUNDLE/video.token"
)
```
After this, choose one of the viewers below to run in this same terminal.

Only the helper connects to LiveKit; the receiver's token option is retained for
CLI compatibility. The adapter bounds RTP reordering and compressed-frame queues,
requests IDRs after loss and resets decode references after discontinuities.
It delivers complete frames without libwebrtc's playout-delay controller.
Publisher restarts must recover within the viewer's 15-second no-frame limit;
a lost helper or room connection requires restarting the helper/viewer.

### Shared viewer commands

After your chosen connection block, run **one** of these complete commands.
All modes default to PP2P summary reporting; the clock-file path below is shared
with step 7. Until the probe runs, timing-capable receivers explain that clocks
are unqualified. For video without profiling, use `--profiling off` and omit
`--clock-file`. The selected connection and display mode remain unchanged.

**Mono window:**

```bash
"$MEDIA_BRIDGE_RECEIVER" "${RECEIVER_CONNECTION[@]}" \
  --publisher client-camera --track cam --display "$VIEWER_MODE" --seconds 3600 \
  --profiling on --clock-file "$HOME/media-bridge-results/clock.txt"
```

**2 stream window:**

```bash
"$MEDIA_BRIDGE_RECEIVER" "${RECEIVER_CONNECTION[@]}" \
  --publisher client-camera --track head/left --track head/right \
  --stereo head/left,head/right --display "$VIEWER_MODE" --seconds 3600 \
  --profiling on --clock-file "$HOME/media-bridge-results/clock.txt"
```

**3 stream window:**

```bash
"$MEDIA_BRIDGE_RECEIVER" "${RECEIVER_CONNECTION[@]}" \
  --publisher client-camera --track head/left --track head/right --track face/color \
  --stereo head/left,head/right --display "$VIEWER_MODE" --seconds 3600 \
  --profiling on --clock-file "$HOME/media-bridge-results/clock.txt"
```

Use `face/color`, not the group name `face`. The sender must include `--group face`;
with LiveKit RTP the helper must subscribe to that track too.

**2 stream XR:** configure your selected receiver build with `-DBUILD_VIZ=ON
-DBUILD_MEDIA_BRIDGE_XR=ON` and rebuild after installing the
[visualization prerequisites](../camera_viz/README.md). Start the NVIDIA CloudXR
runtime and connect an NVIDIA CloudXR client first. Select a connection block above,
then run this command in the same receiver terminal:

```bash
source "$HOME/.cloudxr/run/cloudxr.env"
echo "$NV_CXR_RUNTIME_DIR"
"$MEDIA_BRIDGE_RECEIVER" "${RECEIVER_CONNECTION[@]}" \
  --publisher client-camera --track head/left --track head/right \
  --stereo head/left,head/right --display xr --seconds 3600 \
  --profiling on --clock-file "$HOME/media-bridge-results/clock.txt"
```

Use your launcher's `cloudxr.env` path if different. XR accepts exactly two tracks;
a three-stream sender may still publish color. This is a stationary stereo screen,
not calibrated immersive reconstruction. The XR path uses CPU decoded pixels
uploaded for rendering; `--display xr` is not the GPU/IPC display path.

Escape/Ctrl-C stops the receiver; stop sender and camera separately. Logs are
optional: append `2>&1 | tee /path/to/trial.log` when collecting results.
The file is overwritten by `tee`. See [online profiling](#7-optional-online-profiling)
for summary/verbose reports and measurement limits.

## 6. Optional opaque messaging

Send application-defined status/control records independently of video. No camera
is needed. Use separate terminals for messages and start both ends within 60 seconds.
For TCP, start the **client listener first**. For LiveKit, either end can start first;
use the C++ provider even if video uses the RTP helper. That helper is receive-only.

**Host — TCP connection:**

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=192.168.90.2
export MEDIA_BRIDGE_MESSAGES="$IC_DIR/build-media-bridge/examples/media_bridge/messages/media_bridge_messages"
MESSAGE_CONNECTION=(--url "tcp://$CLIENT_IP:17601/host" --peer client)
```

**Host — LiveKit connection:**

```bash
export IC_DIR="$HOME/IsaacCapture"
export HOST_BUNDLE="$HOME/media-bridge-livekit/host"
source "$HOST_BUNDLE/connection.env"
export SSL_CERT_FILE="$HOST_BUNDLE/ca.crt"
export MEDIA_BRIDGE_MESSAGES="$IC_DIR/build-media-bridge/examples/media_bridge/messages/media_bridge_messages"
MESSAGE_CONNECTION=(
  --transport-plugin "$IC_DIR/build-media-bridge/src/plugins/transport_livekit/cpp/libisaac_transport_livekit_native.so"
  --url "$LIVEKIT_URL" --token-file "$HOST_BUNDLE/messages.token" --peer client-session
)
```

**Client — TCP connection:**

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_IP=192.168.90.2
export MEDIA_BRIDGE_MESSAGES="$IC_DIR/build-media-bridge/examples/media_bridge/messages/media_bridge_messages"
MESSAGE_CONNECTION=(--url "tcp-listen://$CLIENT_IP:17601/client" --peer host)
```

**Client — LiveKit connection:**

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_BUNDLE="$HOME/media-bridge-livekit-client"
source "$CLIENT_BUNDLE/connection.env"
export SSL_CERT_FILE="$CLIENT_BUNDLE/ca.crt"
export MEDIA_BRIDGE_MESSAGES="$IC_DIR/build-media-bridge/examples/media_bridge/messages/media_bridge_messages"
MESSAGE_CONNECTION=(
  --transport-plugin "$IC_DIR/build-media-bridge/src/plugins/transport_livekit/cpp/libisaac_transport_livekit_native.so"
  --url "$LIVEKIT_URL" --token-file "$CLIENT_BUNDLE/messages.token" --peer host-session
)
```

After selecting the connection in each terminal, run this same command on both sites:

```bash
"$MEDIA_BRIDGE_MESSAGES" "${MESSAGE_CONNECTION[@]}" \
  --topic media-bridge/demo --seconds 60 --verify-payload
```

Expect nonzero received totals without payload mismatches. TCP is reliable-only;
LiveKit also supports `--delivery lossy` on both commands. Default binary payloads
are 1–1024 bytes; use `--payload-file FILE` for custom data. Queues are bounded;
reliable delivery does not acknowledge application processing or actuator safety.
When a TCP peer exits, the other may report disconnection: stop it and restart
both commands for another test. TCP video reconnection requires restarting its receiver.

## 7. Optional online profiling

Sender and receiver accept `--profiling on|off|verbose`, default `on`:

| Mode | Sender | Final receiver/viewer log |
| --- | --- | --- |
| `on` | Attaches timing markers | Per-track PP2P mean every five seconds |
| `verbose` | Same markers as `on` | Stage means, p95, sample counts, total and clock uncertainty every five seconds |
| `off` | Omits timing markers | No PP2P report or latency title updates; operational logs remain |

Choose the report mode on the **host receiver**, not the camera plugin. To disable
marker attachment as well as reports, select `off` on both sender and receiver.
`--latency` remains a legacy sender enable alias. Sender YAML accepts `profiling`;
legacy `latency: false` still disables markers. Do not set both YAML keys.

For qualified cross-machine timing, start this additional **host terminal** and
keep it running alongside the viewer. Replace the client login/address with your
network settings. SSH access must work first.

```bash
export IC_DIR="$HOME/IsaacCapture"
export CLIENT_USER="[username_on_client]"
export CLIENT_IP=192.168.90.2
mkdir -p "$HOME/media-bridge-results"
python3 "$IC_DIR/examples/media_bridge/tools/clock_probe.py" \
  --client "$CLIENT_USER@$CLIENT_IP" --output "$HOME/media-bridge-results/clock.txt"
```

The viewer commands in step 5 already reference this path. `--clock-file` is a
**receiver option only**; never append it to the sender. The sender produces
markers, and the host probe estimates the clock offset/uncertainty. If using a
verified SSH host-key alias, pass it to the probe with `--host-key-alias`; do not
disable host-key checking.

For detail, change the viewer's `--profiling on` to `--profiling verbose` and
restart that viewer. Missing/stale clocks, missing markers or unsupported receive
timing produce an explanation rather than a zero or fabricated latency. Stock
LiveKit C++ receive lacks complete timing; use the patch-free RTP adapter instead.
Headless operation cannot measure viewer submission. The same reporting modes
apply to window, GPU, CUDA IPC and XR; XR still requires its runtime.

PP2P spans **SDK frame availability to viewer submission**, excluding camera
exposure and display scanout. Verbose reports available boundaries along the
selected data path. Display preparation and CUDA IPC are currently combined in
the final span, not separately instrumented. Stage means sum to TOTAL for the same
qualified frames; stage p95 values do not. Independent camera groups need not have
the same latency. Use an optical test to establish full photon-to-photon latency.

# Further Topics

Profiling reports use the shared Isaac Capture logger. In a standalone terminal,
`tee` captures console reports. If `ISAACCAPTURE_LOG_SOCKET` forwards to a session,
collect that session's logs instead; the receiver terminal may contain no reports.
Reports may also persist in the configured rotating log files under
`ISAACCAPTURE_LOG_DIR`. `--profiling off` suppresses new profiling reports.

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

## HEVC and AV1 over TCP

H.264 remains the default. TCP also supports `--codec hevc` (alias `h265`) and
`--codec av1`. HEVC supports V4L2 hardware encoding on supported Jetsons; AV1
currently uses software encoding in this bridge. For software encoding, FFmpeg must include
`libx265` for HEVC or `libaom-av1` for AV1 (`libx264` for H.264). It accepts
host-memory NV12, GRAY8, RGBA8 or BGRA8 camera output, including OAK streams.
DMA-BUF-only camera output needs a host-memory path before using this software
backend. CPU encoding can be much slower than NVENC at high resolutions;
this is a functional baseline, not a claim of equivalent latency.

First update both checkouts to the same codec-capable revision. Rebuilding alone
does not update source code. `media_bridge_sender --help` must list `--codec`;
if it does not, check the client branch and executable path before continuing.

### Software encoding — HEVC or AV1

On the **client**, enable the software backend in the existing build:

```bash
export IC_DIR="$HOME/IsaacCapture"
cd $IC_DIR
cmake -S . -B build-media-bridge -DMEDIA_BRIDGE_SOFTWARE_ENCODER=ON
cmake --build build-media-bridge --parallel 4 --target media_bridge_sender
"$IC_DIR/build-media-bridge/examples/media_bridge/sender/media_bridge_sender" --help
```

Optionally install the separate FFmpeg command-line tool and list its encoders:

```bash
sudo apt-get install -y ffmpeg
ffmpeg -hide_banner -encoders | grep -E 'libx264|libx265|libaom-av1'
```

The CMake command retains the other options from one-time preparation. Both encoder
backends can coexist; `--encoder software` explicitly selects CPU encoding.
LiveKit/Adamo codec integration remains a separate follow-up; SDK support alone
does not enable those codecs in our plugins.

With the camera plugin running, send **HEVC stereo** from the client (use the
client's IP from network setup):

```bash
"$IC_DIR/build-media-bridge/examples/media_bridge/sender/media_bridge_sender" \
  --group head --all-streams --encoder software --codec hevc \
  --bitrate 4000000 --idr-frames 30 --camera-timeout 15 --seconds 3600 \
  --url "tcp-listen://$CLIENT_IP:17600/client-camera" --profiling on
```

Alternatively, stop that sender and send **AV1 stereo**:

```bash
"$IC_DIR/build-media-bridge/examples/media_bridge/sender/media_bridge_sender" \
  --group head --all-streams --encoder software --codec av1 \
  --bitrate 4000000 --idr-frames 30 --camera-timeout 15 --seconds 3600 \
  --url "tcp-listen://$CLIENT_IP:17600/client-camera" --profiling on
```

### Hardware encoding — HEVC on Jetson

The camera plugin and CameraReader remain unchanged. Build the client using the
V4L2 option in one-time preparation (`MEDIA_BRIDGE_V4L2=ON`), then select
`--encoder v4l2 --codec hevc`. This uses MMAPI hardware encoding, with host pixel
conversion or the existing NV12 DMA-BUF path as appropriate to the camera.

Stop the software sender first, then run on the **client**:

```bash
"$IC_DIR/build-media-bridge/examples/media_bridge/sender/media_bridge_sender" \
  --group head --all-streams --encoder v4l2 --codec hevc \
  --bitrate 4000000 --idr-frames 30 --camera-timeout 15 --seconds 3600 \
  --url "tcp-listen://$CLIENT_IP:17600/client-camera" --profiling on
```

Thor hardware HEVC was verified with OAK monochrome stereo and colour camera
output. H.264 remains available with `--codec h264`. This bridge uses 8-bit HEVC
Main, no B frames and repeated parameter sets for late-joining viewers.

Thor supports hardware H.264/HEVC encoding, but **not AV1 encoding**, according to
[NVIDIA's Jetson Multimedia API documentation](https://docs.nvidia.com/jetson/archives/r38.2/ApiReference/l4t_mm_16_multivideo_transcode.html).
AV1 hardware availability differs across Jetson devices; this bridge's V4L2
backend currently rejects AV1 even on a device whose hardware may support it.
Use `--encoder software --codec av1` until a hardware AV1 backend is implemented
and validated. Device age alone does not establish codec support.

### Receiving any TCP codec

The **host** learns the codec from the TCP handshake; the viewer command is the
same for all three codecs. Restart the viewer when switching codecs:

```bash
export IC_DIR="$HOME/IsaacCapture"
"$IC_DIR/build-media-bridge/examples/media_bridge/receiver/media_bridge_receiver" \
  --url "tcp://$CLIENT_IP:17600/host-viewer" --publisher client-camera \
  --track head/left --track head/right --stereo head/left,head/right \
  --seconds 3600 --profiling on --clock-file "$HOME/media-bridge-results/clock.txt"
```

CPU decoding is the default. On a CUDA-enabled receiver build, add `--display gpu`
(or `gpu-ipc`) for GPU decoding; the GPU and installed FFmpeg must support the
selected codec. AV1 GPU decoding uses FFmpeg's `av1_cuvid` decoder. Unsupported
hardware fails explicitly instead of silently falling back. Clock qualification
from the profiling step is still required for PP2P; codec changes preserve the
same frame IDs and timing markers. Sender profiles may set `codec: hevc` or
`codec: av1` alongside `encoder: software`.

All three paths currently use 8-bit 4:2:0 without frame reordering. H.264/HEVC
carry Annex-B access units; AV1 carries low-overhead OBUs, not IVF. Forced
keyframes repeat initialization headers so a new viewer can join. Software
HEVC/AV1 bitrate is fixed for the session; dynamic bitrate changes are rejected.
10-bit/HDR and reordered encoding are outside this initial contract.

**Rebuild both sites and any transport plugins after updating.** The codec field
requires plugin ABI v5 and TCP wire version 2. Older binaries are intentionally
incompatible; rebuild the LiveKit plugins as well even when continuing to use H.264.

## Sender profiles, recovery and deployment

The deployment commands below use the LiveKit credential bundles from network
setup. TCP startup above requires no bundle or SFU.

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

The OAK colour stream is NV12, but its stereo monochrome streams are GRAY8 and
cannot use this sender hook yet. Resolution alone does not determine support.
On Thor, processed CUDA rows are staged through the GPU encoder's supported
pinned input buffers; this adds a copy. Orin retains native DMA-BUF submission.

On the **client**, with the camera plugin running and the sender environment from
above, this S56 example adds a visible ripple to both eyes without resizing:

```bash
"$MEDIA_BRIDGE_SENDER" --group head --all-streams \
  --gpu-step sine-warp=12,160,0 \
  --bitrate 15000000 --idr-frames 30 --camera-timeout 15 --seconds 3600 \
  --color-range limited --color-matrix bt601 --timestamp sdk-ready \
  --transport-plugin "$TRANSPORT_PLUGIN" --url "$LIVEKIT_URL" \
  --token-file "$CLIENT_BUNDLE/video.token"
```

For **OAK colour**, run the plugin with `oak-three-streams.yaml`, then use this
ripple example. Explicitly name the published track: a single-stream sender
otherwise defaults to `cam`.

```bash
"$MEDIA_BRIDGE_SENDER" "${SENDER_CONNECTION[@]}" \
  --group face --stream face/color --track face/color \
  --gpu-step sine-warp=12,160,0 \
  --bitrate 15000000 --idr-frames 30 --camera-timeout 15 --seconds 3600
```

The ripple arguments are amplitude in pixels, wavelength in pixels and phase in
radians. For downsampling instead, replace the step with `box-downscale=2`:
S56 becomes 1280×992 and OAK colour becomes 640×360. For a center-magnifying
fisheye-style effect using the same remap kernel, see the
[fisheye sample](CLIENT_RECTIFICATION_SAMPLE.md).

On the **host**, receive the colour example with this mono command, using the
connection environment from step 5 in the same terminal:

```bash
"$MEDIA_BRIDGE_RECEIVER" "${RECEIVER_CONNECTION[@]}" \
  --publisher client-camera --track face/color --display "$VIEWER_MODE" \
  --seconds 3600 --profiling on --clock-file "$HOME/media-bridge-results/clock.txt"
```

For the LiveKit RTP receive mode, its helper must subscribe to `face/color` too.
Do not request a stereo pair when the sender publishes only the colour track.

The following stereo example requires NV12 input, such as S56/Argus. It does
not support the OAK GRAY8 left/right streams at this client processing hook.
For an OAK remap-table demonstration, use the single NV12 colour stream in the
[client rectification sample](CLIENT_RECTIFICATION_SAMPLE.md).

For calibrated stereo rectification, obtain one remap table per eye from your calibration
workflow. Set `LEFT_REMAP` and `RIGHT_REMAP` to their paths **on the client**. Each
must match the resolution and orientation delivered by CameraReader, which may
be different from the IC Capture receiver-oriented pipeline. A size check cannot detect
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

This reuses the IC Capture processing framework and remap kernels
from [the rectification change](https://github.com/NVIDIA/IsaacCapture/commit/c99d2aac6701bf09127674650c3d0c55ffd7d212).
The [table format and calibration-tool documentation](https://github.com/NVIDIA/IsaacCapture/blob/c99d2aac6701bf09127674650c3d0c55ffd7d212/examples/camera_livekit_bridge/GPU_PROCESSING.md#lens-rectification-the-rectify-step)
describe the `ICRMAP01` tables; the bridge itself does not estimate calibration.
Block-linear input is copied on the GPU into rows for the kernels; processed
output is a DMA-BUF handed directly to NVENC on Orin; Thor uses the pinned-input
staging path described above. Processing adds work, so measure
its latency separately from the unprocessed baseline.

## Optional GPU processing after encoding

This optional **host-side** hook runs **after GPU decoding and stereo pairing,
before display or CUDA IPC export**. Compressed video crosses the network as usual;
rectification and downsampling then run on decoded NV12 GPU buffers. This moves
processing work from the camera computer to the host. It does not reduce network
bandwidth; use pre-encoding processing when that is the goal. Choose either hook,
or deliberately combine them with calibration appropriate to each input.

On the **host**, first load the receiver connection environment from step 5 in
this terminal. Then enable processing in that receiver's build directory below.
This requires the CUDA toolkit including `nvcc`, in addition to the GPU receiver
prerequisites above:

```bash
export IC_DIR="$HOME/IsaacCapture"
export RECEIVER_BUILD="$(dirname "$(dirname "$(dirname "$(dirname "${MEDIA_BRIDGE_RECEIVER:?Complete step 5 first}")")")")"
cmake -S "$IC_DIR" -B "$RECEIVER_BUILD" \
  -DMEDIA_BRIDGE_GPU=ON -DMEDIA_BRIDGE_HOST_PROCESSING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build "$RECEIVER_BUILD" --target media_bridge_receiver --parallel 4
export MEDIA_BRIDGE_RECEIVER="$RECEIVER_BUILD/examples/media_bridge/receiver/media_bridge_receiver"
```

Keep these connection variables and the receiver export in **this same terminal**.
Do not repeat step 5 after selecting the processing-enabled executable.
TCP GPU receive and the patch-free LiveKit RTP helper both support this hook.
The stock LiveKit CPU receiver, ordinary CPU window and XR path do not currently
support it; selecting an incompatible display gives an error rather than silently
copying images through the CPU.

Processing is synchronous and retains source pixels until GPU reads finish. Each
track has a bounded pool of eight output leases. Exhausting that pool is an explicit
error rather than permission to overwrite a frame; the synchronous viewer normally
holds only its prior output and the current result.

To try host downsampling without calibration, this complete stereo command applies
`box-downscale=2` to both eyes and displays them through CUDA IPC:

```bash
"$MEDIA_BRIDGE_RECEIVER" "${RECEIVER_CONNECTION[@]}" \
  --publisher client-camera --track head/left --track head/right \
  --stereo head/left,head/right --display gpu-ipc --seconds 3600 \
  --gpu-step box-downscale=2 --profiling verbose \
  --clock-file "$HOME/media-bridge-results/clock.txt"
```

For a runnable mirror, flip and aspect-ratio example without camera calibration,
see [Host GPU transform sample](HOST_RECTIFICATION_SAMPLE.md).

For host rectification, set `LEFT_REMAP` and `RIGHT_REMAP` to your calibrated
`ICRMAP01` files **on the host**, then run this alternative. Each table must match
the decoded eye's resolution, orientation and lens. The table can incorporate
crop and resize. Keep the clock probe from step 7 running for qualified PP2P:

```bash
"$MEDIA_BRIDGE_RECEIVER" "${RECEIVER_CONNECTION[@]}" \
  --publisher client-camera --track head/left --track head/right \
  --stereo head/left,head/right --display gpu-ipc --seconds 3600 \
  --gpu-step "head/left:rectify=$LEFT_REMAP" \
  --gpu-step "head/right:rectify=$RIGHT_REMAP" \
  --profiling verbose --clock-file "$HOME/media-bridge-results/clock.txt"
```

Use `--display gpu` instead for display in the receiver process. Add
`--track face/color` to either command for an OAK third view: unprefixed steps
apply to every selected track; per-eye rectification leaves that third view
unchanged. Steps run in command-line order. Invalid calibration is rejected when
the first decoded frame establishes the input dimensions.

This uses the same `GpuStep` framework and rectification kernels credited above;
no LiveKit SDK patch or transport interface change is required. Frame identity,
source timestamps and colour metadata are preserved. Output buffers remain on
the GPU, with bounded leases retained until downstream GPU reads complete.
Omitting `--gpu-step` bypasses processing. PP2P includes its cost, and `verbose`
adds a separate GPU-processing contributor; the total still ends at viewer
submission, not physical display illumination.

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
`clock_probe.py` process running on the host (as in step 7), and
append `--clock-file "$HOME/media-bridge-results/clock.txt"` to the receiver.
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
| Built-in TCP | H.264, HEVC, AV1 | CPU RGBA or CUDA NV12 | Reliable | Yes |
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

For continuous supervised service, pass `--seconds 0` to `media_bridge_run`; it
also runs the sender without a time limit and retries unexpected successful exits.
The retry budget and delay reset after 60 seconds of child uptime. Stop with Ctrl-C.
