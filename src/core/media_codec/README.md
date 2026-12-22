<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Hardware video codec

Link `media_codec::media_codec`. Enable `BUILD_MEDIA_CODEC_ENCODER` and/or
`BUILD_MEDIA_CODEC_DECODER` for the operations the application needs.

`MEDIA_CODEC_ENCODER_BACKEND=AUTO` selects Jetson V4L2 on aarch64 and Video Codec
SDK NVENC elsewhere. `MEDIA_CODEC_DECODER_BACKEND=AUTO` uses SDK NVDEC on
aarch64 when the target system provides `libnvcuvid.so.1`, and V4L2 otherwise.
Other architectures use NVDEC. On ARM with a discrete GPU, select NVENC and
NVDEC explicitly. There is no FFmpeg or software codec fallback.

The Thor driver (R38.4.0) provides both `libnvidia-encode.so.1` and
`libnvcuvid.so.1`. Keep V4L2 encoding for Argus on both Thor and Orin.
Only the V4L2 encoder accepts the camera's DMA-BUF input directly, so
`AUTO` cannot select the SDK encoder based on library presence alone.

Orin (R36.4.3) also uses V4L2 for decoding. Thor uses NVDEC because its
R38.4.0 V4L2 decoder can stall on the first access unit. When cross-compiling
for Thor without driver libraries in the sysroot, set
`-DMEDIA_CODEC_DECODER_BACKEND=NVDEC`.

For SDK builds, `MEDIA_CODEC_SDK_ROOT` can point to an unpacked header directory
containing `nvEncodeAPI.h`, `nvcuvid.h` and `cuviddec.h`. This skips downloading
the pinned SDK archive. The NVIDIA driver supplies the runtime libraries.

For Jetson, set `JETSON_MMAPI_ROOT` to matching JetPack Multimedia API sources.
Cross-builds also need a CMake toolchain and target sysroot containing the matching
CUDA, EGL, nvv4l2 and nvbufsurface libraries; pointing at the sources alone is
insufficient. The V4L2 decoder accepts 8-bit H.264/HEVC without B-frame reordering.

Encoder colour options use camera `ColorRange` and `ColorMatrix`. UNKNOWN means
inherit known NV12 source metadata through `encoder_options_for_stream`; remaining
unknown values use limited-range BT.601. Conflicting NV12 overrides are rejected
because changing metadata alone does not convert the pixels.

The decoder calls a caller-supplied acquisition callback with the decoded format
and source metadata. Return a CUDA destination large enough for `slot_bytes`, or
an empty destination to discover the format or discard an output under pressure.
Decoder copies finish on its own CUDA stream before `decode()` returns; the caller
can then publish its slot without another copy or device-wide synchronization.
The caller owns the destination and must release it on both success and failure.
