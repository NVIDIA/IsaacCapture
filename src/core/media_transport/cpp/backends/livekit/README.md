<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# LiveKit video backend


Build with `-DBUILD_MEDIA_TRANSPORT_LIVEKIT=ON` and `-DLiveKit_DIR=...` pointing to
an unmodified LiveKit C++ SDK 1.13.1 installation for the machine's architecture.
The backend automatically builds its receive helper when Go is found. Install the
Go version declared in `rtp/go.mod` before configuring a receiver. Without Go,
CMake reports a send-only backend; automatic receive fails with an explicit
installation diagnostic. Install Go and reconfigure to enable it. This backend
currently sends H.264; TCP remains available in the same build.

Provision the SFU, TLS certificates and participant tokens with LiveKit's own
server and CLI tools. In the sender YAML, set `backend: livekit`, `url` to the
`wss://` server address and `token_file` to the publisher's token. Configure the
certificate trust on each machine; private credentials do not belong in source
control.

## Automatic receiver helper

Configure the receiver using the same SFU URL and a separate subscriber token:

```yaml
cameras:
  remote-head:
    backend: media-bridge
    transport: livekit
    url: wss://HOST_IP:8443
    token_file: /absolute/path/to/host/video.token
    publisher: client-camera
    camera: head
    streams: left,right
```

`publisher` is the remote LiveKit participant identity, not the local camera ID.
Run `media_bridge_receiver --config=receiver.yaml` as for TCP. The backend starts
one helper shared by subscriptions with the same URL and token, and registers
tracks as cameras open. Use the same subscriber token for cameras in that room;
independent receiver processes need different participant identities.

Tokens travel over a private control socket, not command-line arguments or
additional credential files. Startup has a bounded readiness wait. A helper
failure disconnects its subscribers; the camera runner retries their cameras.
Releasing the last subscription stops and reaps the helper. A receiver crash
closes its lifetime channel so the helper exits too. Private socket directories
are removed during cleanup. Helper diagnostics appear in the receiver terminal.

The Go helper reassembles encoded access units; the receiver performs GPU decoding
and CameraHost publication. Neither LiveKit server nor SDK needs patching. The
helper is installed under `libexec/isaaccapture`; build-tree receivers find their
built helper automatically.

## Manually managed helper (debugging)

The standalone command remains available when inspecting RTP separately:

```bash
build/src/core/media_transport/cpp/backends/livekit/rtp/media_bridge_livekit_rtp \
  --url "$LIVEKIT_URL" --token-file "$HOST_TOKEN_FILE" \
  --socket "$XDG_RUNTIME_DIR/media-bridge-rtp.sock" \
  --publisher client-camera --tracks head/left,head/right
```

Set the camera's `url` to `unix:/absolute/path/to/media-bridge-rtp.sock`. In this
mode the receiver neither starts nor stops the external helper. Do not run an
external and automatically managed helper with the same participant identity.

## Optional Go toolchain

The RTP helper is a separate executable, built when the backend finds Go.
TCP and the C++ LiveKit sender do not require Go. The helper uses LiveKit's public
Go SDK to obtain encoded RTP access units for native GPU decoding without SDK
patches. Its `go.mod` and `go.sum` pin the dependency graph. Install the Go version
specified there; builds use the installed toolchain and do not download a replacement.


Run `go test -race ./...` in `rtp/` to check reassembly, bounded fragments, loss
recovery and socket lifetimes. The socket must be an absolute filesystem path;
abstract Unix addresses are rejected. It is created with owner-only permissions.
Publication replacement closes attached readers, and the native receiver also
checks the shared camera acquisition generation before pairing eyes.

The `LiveKit RTP helper` workflow builds the CMake helper target and runs formatting,
module integrity, static analysis, race checks and native process-lifecycle tests on Linux x64 and ARM64. It uses
`go.mod` for the toolchain version and needs no GPU, SFU or credentials. Camera,
NVDEC and end-to-end network validation remain separate hardware tests.
