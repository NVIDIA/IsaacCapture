<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Testing-stack implementation notes

## Encoded video transport

`core::media_transport` moves complete encoded video access units. It neither
captures nor decodes images. Publishers accept `EncodedFrame`; subscribers return
the same type in order and can request a keyframe. A capture timestamp remains in
the source clock domain. H.264/HEVC use Annex B and AV1 uses size-delimited OBUs;
streams must be 8-bit 4:2:0 without reordered frames.

Backends are compiled in behind individual CMake options and selected with
`make_transport(name)`. TCP is enabled by `BUILD_MEDIA_TRANSPORT_TCP` and uses
`tcp-listen://ADDRESS:PORT/IDENTITY` for publishers and
`tcp://ADDRESS:PORT/IDENTITY` for subscribers. One listener serves distinct track
names; each track admits one receiver, replaced on reconnect. The bounded send
queue drops a dependency chain on overload and requests a new keyframe.

TCP is for trusted networks: there is no authentication, encryption or relay.
Connection and partial-record deadlines bound stalled peers. Caller code owns
reconnection. A failed session must be destroyed before retrying.

To add a backend, implement `Transport`, `Publisher` and `Subscriber`, add its
build option and factory branch, and test its framing and failure handling.
Keep SDK dependencies private to that backend. Decoding and camera publication
belong in the receiver application. Messages, general sample streams, viewer
windows and detailed profiling are outside this video contract.

## Hardware video codecs

`core::media_codec` encodes camera images with NVIDIA hardware and decodes encoded
access units with NVDEC. It has no transport dependency and no software fallback.
Enable `BUILD_MEDIA_CODEC_ENCODER` and/or `BUILD_MEDIA_CODEC_DECODER` as needed.

The encoder backend is selected at build time with `MEDIA_CODEC_ENCODER_BACKEND`:
`NVENC` uses the Video Codec SDK and `V4L2` uses JetPack Multimedia API. `AUTO`
defaults to V4L2 on aarch64 and NVENC elsewhere; ARM discrete-GPU systems must
select NVENC explicitly. The SDK encoder registers a CUDA NV12 surface and copies
or converts camera pixels into it on the GPU, without downloading GPU input.

The V4L2 encoder requires a matching JetPack Multimedia API installation. Set
`JETSON_MMAPI_ROOT` for an installed SDK or a cross-build sysroot; its sample
wrapper classes provide NVIDIA’s buffer and control API. A native V4L2 rewrite
would need equivalent buffer ownership and driver controls and is not included.
Host CI can compile the SDK encoder and decoder with CUDA and the SDK headers;
runtime tests need a GPU supporting both NVENC and NVDEC. The V4L2 encoder needs a
Jetson runner or a matching aarch64 toolchain, sysroot, CUDA toolkit and JetPack
libraries. `MEDIA_CODEC_DECODER_BACKEND=AUTO` selects Jetson `V4L2` on aarch64
and SDK `NVDEC` elsewhere; select `NVDEC` explicitly on ARM discrete-GPU systems.
The Jetson implementation decodes 8-bit H.264/HEVC without B-frame reordering,
imports decoded surfaces through CUDA/EGL, and copies them device-to-device into
caller-owned CUDA destinations before returning surfaces to the decoder.
It preserves source timestamps, resets on sequence gaps, and skips publication
when no destination is available while keeping reference state. Decoder waits have deadlines;
errors invalidate the session and require a new keyframe. AV1 on Jetson is not
implemented in this backend.

NVDEC uses pinned NVIDIA Video Codec SDK headers and loads the NVIDIA driver’s
`libnvcuvid.so.1` only when a decoder is constructed. Output is CUDA NV12 written into a caller-provided destination with camera
stream metadata. The decoder completes its writes before publication.
H.264/HEVC encoding and H.264/HEVC/AV1 decoding depend on hardware support.
Colour signalling is preserved without FFmpeg; unsupported formats fail explicitly.

## LiveKit encoded-video backend

The C++ SDK publishes encoded H.264 and supplies bitrate/keyframe feedback.
Sessions with the same URL and token share a room, avoiding participant eviction
when another camera track is published. A room owns its SDK lifetime.

The unmodified C++ SDK does not expose received encoded access units. The Go
server SDK therefore subscribes to RTP, reconstructs complete H.264 access units
and sends them over a private local Unix socket. The native subscriber returns
those units without decoding. The helper bounds queues and discards dependent
frames after loss until an IDR arrives.

The stock LiveKit packet-trailer metadata carries the source capture timestamp
and an `MVC2` descriptor: little-endian width, height, nominal frame rate and initial bitrate
(each uint32), followed by the uint64 access-unit sequence and uint64 camera-generation
nonce shared by that camera's tracks. Receivers reject mixed generations before pairing.
TCP protocol version 1 carries the same generation; rebuild both endpoints together.
This descriptor is backend-specific and does not change the camera interface.
The helper's `MBR1` local framing is documented beside `writeAU` in `rtp/main.go`.
Its arrival-time field is reserved as zero; no profiling protocol is required.

Enable `BUILD_MEDIA_TRANSPORT_LIVEKIT` for native publication/subscription.
The receive helper is built automatically when Go is found and is owned by
the backend at runtime. Credentials, SFU provisioning and
certificate management remain external to this library.
