<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Media bridge end-to-end testing

This layer is a testing aid, outside the proposed merge stack. The compact
plugin instructions remain in [the plugin README](../../src/plugins/media_bridge/README.md).
The production receiver publishes cameras; this separate viewer consumes them.
[Implementation notes](DEVELOPMENT.md) describe the backend and codec boundaries.

## Identify the machines

Run `ip -brief -4 address` on both machines. Choose reachable addresses on the
same LAN or routed network, excluding loopback and container interfaces. On the
host, set these values once, replacing the direct-cable examples and username:

```bash
export HOST_IP=192.168.90.1
export CLIENT_IP=192.168.90.2
export CLIENT_USER=username_on_client
export IC_DIR="$HOME/IsaacCapture"
```

Open client terminals with `ssh "$CLIENT_USER@$CLIENT_IP"`. After SSH, `hostname`
and `whoami` identify the client. Each terminal needs its own `IC_DIR`; variables
from the host shell do not automatically follow SSH. Do not replace working IP
values with sample values in later steps.

## Build the client sender

Use matching source revisions on both machines and install the repository's
[build prerequisites](../../CONTRIBUTING.md). On the camera client (Jetson or a machine with a supported NVIDIA GPU):

```bash
export IC_DIR="$HOME/IsaacCapture"
cd "$IC_DIR"
cmake -S . -B build-media-bridge -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_PLUGINS=ON \
  -DBUILD_PLUGIN_MEDIA_BRIDGE_SENDER=ON -DBUILD_PLUGIN_MEDIA_BRIDGE_RECEIVER=OFF \
  -DBUILD_MEDIA_TRANSPORT_TCP=ON -DBUILD_EXAMPLE_MEDIA_BRIDGE=OFF \
  -DBUILD_EXAMPLES=OFF -DBUILD_VIZ=OFF -DBUILD_TESTING=OFF \
  -DBUILD_PYTHON_BINDINGS=OFF -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF
cmake --build build-media-bridge --target media_bridge_sender --parallel 4
```

Build and start the Argus camera plugin using its
[README](../../src/plugins/camera_argus/README.md). The S56 sample here selects
Argus devices 0/1 and mode 0: verify those for the installed camera driver. Keep
this process running in its own client terminal:

```bash
"$IC_DIR/build-camera-argus/src/plugins/camera_argus/app/camera_argus_plugin" \
  --config="$IC_DIR/examples/media_bridge/argus-s56-stereo.yaml"
```

A camera already running need not be restarted for transport changes. Other
camera plugins also work; select their published group and stream IDs in YAML.
The merge stack does not modify camera-plugin exposure or gain controls.

## Build the host receiver and test viewer

On the host:

```bash
export IC_DIR="$HOME/IsaacCapture"
cd "$IC_DIR"
cmake -S . -B build-media-bridge -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_PLUGINS=ON \
  -DBUILD_PLUGIN_MEDIA_BRIDGE_SENDER=OFF -DBUILD_PLUGIN_MEDIA_BRIDGE_RECEIVER=ON \
  -DBUILD_MEDIA_TRANSPORT_TCP=ON \
  -DBUILD_EXAMPLE_MEDIA_BRIDGE=ON -DBUILD_EXAMPLES=OFF -DBUILD_VIZ=OFF \
  -DBUILD_TESTING=OFF -DBUILD_PYTHON_BINDINGS=OFF -DENABLE_CLOUDXR_BUNDLE_CHECK=OFF
cmake --build build-media-bridge --parallel 4 \
  --target media_bridge_receiver media_bridge_camera_viewer
```

The encoder defaults to Jetson V4L2 on aarch64 and Video Codec SDK NVENC elsewhere.
The decoder similarly selects Jetson V4L2 or SDK NVDEC. Use
`-DMEDIA_CODEC_DECODER_BACKEND=NVDEC` on an ARM discrete-GPU receiver, or
`-DMEDIA_CODEC_DECODER_BACKEND=V4L2` for a Jetson receiver with matching JetPack
Multimedia API installed. The Jetson decoder supports 8-bit H.264/HEVC without
B-frame reordering; receiver configuration and CameraReader consumers stay the same.
Use `-DMEDIA_CODEC_ENCODER_BACKEND=NVENC` explicitly on an ARM discrete-GPU
machine. GPU input stays on the GPU; host-memory camera input is uploaded. The
public sender command and YAML are the same for both hardware backends.

The viewer additionally needs SDL2, GLEW and OpenGL development packages. Its
CUDA/OpenGL window must run in the host's graphical desktop session.

## Optional LiveKit build

Skip this for TCP. Install the unmodified LiveKit C++ SDK 1.13.1 matching **each
machine's architecture and Ubuntu version**, then set `LiveKit_DIR` to its
`lib/cmake/LiveKit` directory. An x86-64 host SDK cannot be used on a Jetson.
On an **x86-64 Ubuntu 24.04 host**, if the SDK was unpacked under
`~/media-bridge-deps`, set and verify the path in the terminal where you will run
CMake:

```bash
export LiveKit_DIR="$HOME/media-bridge-deps/livekit-sdk-ubuntu-24.04-x64-1.13.1/lib/cmake/LiveKit"
ls "$LiveKit_DIR/LiveKitConfig.cmake"
```

If that file is missing, or you are configuring the **Jetson client**, locate the
SDK installed for that machine instead:

```bash
find "$HOME/media-bridge-deps" -name LiveKitConfig.cmake
```

Set `LiveKit_DIR` to the directory containing the matching file, excluding
`LiveKitConfig.cmake` itself. If no file is found, install/unpack the matching
SDK before continuing. Do not use the host's x64 SDK path on the Jetson.
The export applies only to the current terminal; repeat it in a new terminal.

After the file check succeeds, reconfigure the existing build on each machine:

```bash
cmake -S "$IC_DIR" -B "$IC_DIR/build-media-bridge" \
  -DBUILD_MEDIA_TRANSPORT_LIVEKIT=ON -DLiveKit_DIR="${LiveKit_DIR:?Set SDK path}"
```

On the **host**, the RTP helper also needs the Go toolchain version declared by
[go.mod](../../src/core/media_transport/cpp/backends/livekit/rtp/go.mod). This is separate
from the LiveKit C++ SDK. If Go is not installed, obtain the matching Linux archive
for your host architecture from [Go downloads](https://go.dev/dl/) and unpack it
under `~/media-bridge-deps` (the archive creates a `go` directory).

In the same terminal used for CMake, expose that installation and verify it:

```bash
export PATH="$HOME/media-bridge-deps/go/bin:$PATH"
command -v go
go version
awk '$1 == "go" {print "Required Go version: " $2}' \
  "$IC_DIR/src/core/media_transport/cpp/backends/livekit/rtp/go.mod"
```

If Go is installed elsewhere, use its `bin` directory instead. Do not continue
until `go version` succeeds and matches the required version. Repeat the PATH
export in new terminals. The helper uses the local toolchain rather than
implicitly downloading another version.

Reconfigure with the verified executable and rebuild. The LiveKit backend
automatically enables its receive helper when Go is found:

```bash
cmake -S "$IC_DIR" -B "$IC_DIR/build-media-bridge" \
  -DBUILD_MEDIA_TRANSPORT_LIVEKIT=ON -DGO_EXECUTABLE="$(command -v go)"
cmake --build "$IC_DIR/build-media-bridge" --parallel 4 \
  --target media_bridge_receiver media_bridge_livekit_rtp media_bridge_camera_viewer
```

Rebuild `media_bridge_sender` on the client after enabling LiveKit there.

## LiveKit service and credentials — skip for TCP


These are ordinary LiveKit, OpenSSL and Docker commands; Isaac Capture does not
provision servers. The SFU forwards media, while nginx terminates TLS for signaling.
This example is for two Linux machines on a LAN/VPN. For Internet deployment, use
[LiveKit's deployment guide](https://docs.livekit.io/transport/self-hosting/deployment/)
with public DNS, trusted certificates and TURN as appropriate.

**Install the vendor CLI once on the host.** Docker Engine with Compose, OpenSSL,
`curl` and `tar` are also required. The following installs LiveKit CLI 3.0.1 for
an x86-64 host; use the matching architecture from the
[official releases](https://github.com/livekit/livekit-cli/releases/tag/v3.0.1)
for other hosts. No CLI installation is needed on the camera client.

```bash
mkdir -p "$HOME/media-bridge-deps/livekit-cli" "$HOME/.local/bin"
curl --fail --location \
  https://github.com/livekit/livekit-cli/releases/download/v3.0.1/lk_3.0.1_linux_amd64.tar.gz \
  --output "$HOME/media-bridge-deps/livekit-cli/lk.tar.gz"
tar -xzf "$HOME/media-bridge-deps/livekit-cli/lk.tar.gz" \
  -C "$HOME/media-bridge-deps/livekit-cli"
install -m 755 "$HOME/media-bridge-deps/livekit-cli/lk" "$HOME/.local/bin/lk"
export PATH="$HOME/.local/bin:$PATH"
lk --version
```

**Prepare the host directory and credentials.** Keep the host/client IP variables
from the network section. Stop the sender, RTP helper, viewer processes before replacing an existing deployment. This block stops the server
belonging to this directory; a server started from another directory must be
stopped using its own Compose file. Run the preparation and certificate blocks
once per deployment, not before every video trial.

```bash
export TRANSPORT=livekit
export BUNDLE="$HOME/media-bridge-$TRANSPORT"
: "${HOST_IP:?Set HOST_IP to the reachable IPv4 address of this host}"
export LIVEKIT_HTTP_PORT=7880
export LIVEKIT_TLS_PORT=8443
export LIVEKIT_TCP_PORT=7881
export LIVEKIT_UDP_PORT=7882
umask 077
mkdir -p "$BUNDLE/host/tls" "$BUNDLE/client"
if [[ -f "$BUNDLE/host/compose.yaml" ]]; then
  docker compose -f "$BUNDLE/host/compose.yaml" down
fi
export LIVEKIT_API_KEY=media-bridge
export LIVEKIT_API_SECRET="$(openssl rand -hex 32)"
export LIVEKIT_ROOM=media-bridge
export LIVEKIT_URL="wss://$HOST_IP:$LIVEKIT_TLS_PORT"
printf 'export LIVEKIT_API_KEY=%s\nexport LIVEKIT_API_SECRET=%s\n' \
  "$LIVEKIT_API_KEY" "$LIVEKIT_API_SECRET" > "$BUNDLE/host/server.env"
printf 'export LIVEKIT_URL=%s\nexport LIVEKIT_ROOM=%s\n' \
  "$LIVEKIT_URL" "$LIVEKIT_ROOM" > "$BUNDLE/host/connection.env"
cp "$BUNDLE/host/connection.env" "$BUNDLE/client/connection.env"
```

**Create a LAN test certificate.** The private test CA is explicitly trusted by
our native clients through `SSL_CERT_FILE`; it is not a publicly trusted browser
certificate. The server certificate contains the host IP, so changing that IP
requires a new certificate and retransferring the client files. CA and server
private keys stay on the host.

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -keyout "$BUNDLE/host/tls/ca.key" -out "$BUNDLE/host/ca.crt" \
  -subj '/CN=Media Bridge LAN Test CA' \
  -addext 'basicConstraints=critical,CA:TRUE' \
  -addext 'keyUsage=critical,keyCertSign,cRLSign'
openssl req -new -newkey rsa:2048 -nodes \
  -keyout "$BUNDLE/host/tls/server.key" -out "$BUNDLE/host/tls/server.csr" \
  -subj "/CN=$HOST_IP"
cat > "$BUNDLE/host/tls/server.ext" <<EOF_CERT
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=IP:$HOST_IP
EOF_CERT
openssl x509 -req -days 30 -sha256 \
  -in "$BUNDLE/host/tls/server.csr" \
  -CA "$BUNDLE/host/ca.crt" -CAkey "$BUNDLE/host/tls/ca.key" -CAcreateserial \
  -extfile "$BUNDLE/host/tls/server.ext" -out "$BUNDLE/host/tls/server.crt"
cp "$BUNDLE/host/ca.crt" "$BUNDLE/client/ca.crt"
openssl verify -CAfile "$BUNDLE/host/ca.crt" "$BUNDLE/host/tls/server.crt"
```

**Write the standard server configurations.** LiveKit binds signaling to loopback;
nginx exposes TLS on the selected host address. The media ports are separate from
signaling. The image versions below match the tested deployment.

```bash
cat > "$BUNDLE/host/livekit.yaml" <<EOF_SERVER
port: $LIVEKIT_HTTP_PORT
bind_addresses: [127.0.0.1]
keys:
  $LIVEKIT_API_KEY: $LIVEKIT_API_SECRET
rtc:
  node_ip: $HOST_IP
  use_external_ip: false
  tcp_port: $LIVEKIT_TCP_PORT
  udp_port: $LIVEKIT_UDP_PORT
  ips:
    includes: [$HOST_IP/32]
  data_channel_max_buffered_amount: 1048576
logging:
  level: info
EOF_SERVER
cat > "$BUNDLE/host/nginx.conf" <<EOF_PROXY
events {}
http {
  access_log off;
  map \$http_upgrade \$connection_upgrade { default upgrade; '' close; }
  server {
    listen $HOST_IP:$LIVEKIT_TLS_PORT ssl;
    ssl_certificate /etc/nginx/tls/server.crt;
    ssl_certificate_key /etc/nginx/tls/server.key;
    ssl_protocols TLSv1.2 TLSv1.3;
    location / {
      proxy_pass http://127.0.0.1:$LIVEKIT_HTTP_PORT;
      proxy_http_version 1.1;
      proxy_set_header Upgrade \$http_upgrade;
      proxy_set_header Connection \$connection_upgrade;
      proxy_set_header Host \$host;
      proxy_read_timeout 3600s;
      proxy_buffering off;
    }
  }
}
EOF_PROXY
cat > "$BUNDLE/host/compose.yaml" <<'EOF_COMPOSE'
name: media-bridge-livekit
services:
  livekit:
    image: livekit/livekit-server:v1.13.7
    network_mode: host
    command: [--config, /etc/livekit.yaml]
    volumes: ["./livekit.yaml:/etc/livekit.yaml:ro"]
  signaling:
    image: nginx:1.28.0-alpine
    network_mode: host
    depends_on: [livekit]
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
      - ./tls/server.crt:/etc/nginx/tls/server.crt:ro
      - ./tls/server.key:/etc/nginx/tls/server.key:ro
EOF_COMPOSE
docker compose -f "$BUNDLE/host/compose.yaml" up -d
curl --fail --silent --show-error --noproxy '*' --connect-timeout 5 \
  --cacert "$BUNDLE/host/ca.crt" --write-out '\nLiveKit HTTP status: %{http_code}\n' \
  "${LIVEKIT_URL/wss:/https:}/"
```

Expect `OK` and status `200`; retry the curl command if startup is still in progress.
Use `docker compose -f "$BUNDLE/host/compose.yaml" logs --tail 50` to inspect errors.

**Create the room access tokens using LiveKit CLI.** The room is created on first
join; both sites use the same room and distinct participant identities. The CLI's
`--legacy-auth` selects this self-hosted server's API key rather than a Cloud login.
Tokens last 24 hours. To renew them, run just this block, transfer the client files
again, and restart participants; no certificate regeneration or SFU restart is needed.

```bash
export TRANSPORT=livekit
export BUNDLE="$HOME/media-bridge-$TRANSPORT"
export PATH="$HOME/.local/bin:$PATH"
umask 077
source "$BUNDLE/host/server.env"
source "$BUNDLE/host/connection.env"
lk --legacy-auth token create --join --room "$LIVEKIT_ROOM" \
  --identity client-camera --valid-for 24h --token-only \
  --grant '{"canPublish":true,"canSubscribe":false,"canPublishData":false}' \
  > "$BUNDLE/client/video.token"
lk --legacy-auth token create --join --room "$LIVEKIT_ROOM" \
  --identity host-video --valid-for 24h --token-only \
  --grant '{"canPublish":false,"canSubscribe":true,"canPublishData":false}' \
  > "$BUNDLE/host/video.token"
export CLIENT_BUNDLE_NAME="media-bridge-$TRANSPORT-client"
ssh "$CLIENT_USER@$CLIENT_IP" "umask 077; mkdir -p \"\$HOME/$CLIENT_BUNDLE_NAME\"" &&
scp -r "$BUNDLE/client/." "$CLIENT_USER@$CLIENT_IP:$CLIENT_BUNDLE_NAME/"
```

Do not restart clients until transfer succeeds. Later, restart the same services
with `docker compose -f "$BUNDLE/host/compose.yaml" up -d`; stop them with `down`.
The `server.env` file is for host-side administration only; streaming processes
need only `connection.env`, their token, and the CA certificate.


## Select the transport and create the sender YAML

On the client, choose one block. TCP listens on all client interfaces here; the
host must use the client's reachable address. Restrict port 17600 in the client
firewall to the host. Stop an existing sender before replacing it.

**TCP client:**

```bash
mkdir -p "$HOME/media-bridge-test"
cat > "$HOME/media-bridge-test/sender.yaml" <<'YAML'
backend: tcp
url: tcp-listen://0.0.0.0:17600/client-camera
codec: h264
bitrate: 15000000
idr_frames: 30
cameras:
  - group: head
YAML
```

**LiveKit client:**

```bash
export CLIENT_BUNDLE="$HOME/media-bridge-livekit-client"
source "$CLIENT_BUNDLE/connection.env"
export SSL_CERT_FILE="$CLIENT_BUNDLE/ca.crt"
mkdir -p "$HOME/media-bridge-test"
cat > "$HOME/media-bridge-test/sender.yaml" <<YAML
backend: livekit
url: "$LIVEKIT_URL"
token_file: "$CLIENT_BUNDLE/video.token"
codec: h264
bitrate: 15000000
idr_frames: 30
cameras:
  - group: head
YAML
```

**Start the sender in that same client terminal:**

```bash
"$IC_DIR/build-media-bridge/src/plugins/media_bridge/sender/media_bridge_sender" \
  --config="$HOME/media-bridge-test/sender.yaml"
```

## Start reception on the host

**TCP:** create the receiver configuration and proceed to the shared command:

```bash
: "${CLIENT_IP:?Set CLIENT_IP from the network section}"
mkdir -p "$HOME/media-bridge-test"
cat > "$HOME/media-bridge-test/receiver.yaml" <<YAML
cameras:
  remote-head:
    backend: media-bridge
    transport: tcp
    url: "tcp://$CLIENT_IP:17600/host-camera"
    publisher: client-camera
    camera: head
    streams: left,right
YAML
```

**LiveKit:** the backend starts and stops its RTP helper automatically. Allow the
configured signaling/media ports through the SFU host firewall (8443/TCP,
7881/TCP, 7882/UDP for the service example). In the host receiver terminal:

```bash
export IC_DIR="$HOME/IsaacCapture"
export HOST_BUNDLE="$HOME/media-bridge-livekit/host"
source "$HOST_BUNDLE/connection.env"
export SSL_CERT_FILE="$HOST_BUNDLE/ca.crt"
mkdir -p "$HOME/media-bridge-test"
cat > "$HOME/media-bridge-test/receiver.yaml" <<YAML
cameras:
  remote-head:
    backend: media-bridge
    transport: livekit
    url: "$LIVEKIT_URL"
    token_file: "$HOST_BUNDLE/video.token"
    publisher: client-camera
    camera: head
    streams: left,right
YAML
```

Do not also start a standalone RTP helper with the same subscriber identity.
Manual helper operation remains a debugging option in the
[backend README](../../src/core/media_transport/cpp/backends/livekit/README.md).

**Shared receiver command**, in the terminal where its configuration was created:

```bash
"$IC_DIR/build-media-bridge/src/plugins/media_bridge/receiver/media_bridge_receiver" \
  --config="$HOME/media-bridge-test/receiver.yaml"
```

Wait for the CameraHost log describing camera `remote-head` and its streams.
This process has no window. It owns NVDEC and publishes the remote camera's
CUDA images for local readers. A camera that is off remains pending until frames arrive.

## Start the test viewer — another host terminal

```bash
export IC_DIR="$HOME/IsaacCapture"
"$IC_DIR/build-media-bridge/examples/media_bridge/viewer/media_bridge_camera_viewer" \
  remote-head 3600
```

This uses CameraReader and displays every stream in the group. Both TCP and
LiveKit use two host terminals (receiver, viewer); LiveKit manages its helper
process automatically. The 3600-second duration applies only to this test viewer;
plugins continue until Ctrl-C. No clock-probe process is needed.

The viewer logs frame rate, skipped frame sets and **local receiver-ready-to-reader
handoff time**, not photon-to-photon latency. Source capture timestamps are not
qualified to the host clock. Do not compare this local number with earlier PP2P
or optical measurements.

## Logs and comparison

Use a fresh trial name on each machine and keep camera position, sensor mode,
exposure/gain, codec, bitrate, encoder preset and power mode unchanged. Save each
process's stdout/stderr with `2>&1 | tee "$LOG_DIR/PROCESS.log"` after defining:

```bash
export TRIAL=tcp-stereo-1
export LOG_DIR="$HOME/media-bridge-results/$TRIAL"
mkdir -p "$LOG_DIR"
git -C "$IC_DIR" rev-parse HEAD > "$LOG_DIR/source-commit.txt"
```

On the host, collect the matching client trial:

```bash
: "${TRIAL:?Set the completed trial name}"
export LOG_DIR="$HOME/media-bridge-results/$TRIAL"
mkdir -p "$LOG_DIR/client"
scp -r "$CLIENT_USER@$CLIENT_IP:media-bridge-results/$TRIAL/." "$LOG_DIR/client/"
```

See [COMPARISON.md](COMPARISON.md) for completed checks and the remaining
same-board `examples/camera_streamer` comparison. Keep optical measurements
separate from local timing counters, and capture the source event and displayed
image in the same high-speed video frame when an optical camera is available.

The LiveKit SDK archives are published with the
[1.13.1 release](https://github.com/livekit/client-sdk-cpp/releases/tag/v1.13.1).
Keep downloaded dependencies outside the source tree. Existing SDK installations
can be reused; switching branches does not require provisioning the SFU again.
