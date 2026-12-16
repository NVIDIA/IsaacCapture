<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# LiveKit video backend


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
build/src/core/media_transport/cpp/backends/livekit/rtp/media_bridge_livekit_rtp \
  --url "$LIVEKIT_URL" --token-file "$HOST_TOKEN_FILE" \
  --socket "$XDG_RUNTIME_DIR/media-bridge-rtp.sock" \
  --publisher client-camera --tracks head/left,head/right
```

In each receiver camera’s YAML entry, keep `backend: media-bridge`, set
`transport: livekit`, and use
`url: unix:/absolute/path/to/media-bridge-rtp.sock`, matching that socket. Keep the
same `cameras` configuration and receiver command as TCP. The Go helper handles
RTP reassembly and keyframe requests; the C++ receiver performs NVDEC decoding and
CameraHost publication. Neither the server nor the SDK requires patching.

## Optional Go toolchain

The RTP helper is a separate executable, enabled only by `BUILD_MEDIA_LIVEKIT_RTP`.
TCP and the C++ LiveKit sender do not require Go. The helper uses LiveKit's public
Go SDK to obtain encoded RTP access units for native GPU decoding without SDK
patches. Its `go.mod` and `go.sum` pin the dependency graph. Install the Go version
specified there; builds use the installed toolchain and do not download a replacement.
Review acceptance of this additional toolchain remains a separate decision.

Run `go test -race ./...` in `rtp/` to check reassembly, bounded fragments, loss
recovery and socket lifetimes. The socket must be an absolute filesystem path;
abstract Unix addresses are rejected. It is created with owner-only permissions.
Publication replacement closes attached readers, and the native receiver also
checks the shared camera acquisition generation before pairing eyes.
