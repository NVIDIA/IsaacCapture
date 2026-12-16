<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Hardware codec boundary

- Declare codec build options centrally; keep backend selection independent of transport and viewers.
- V4L2 camera capture and Jetson V4L2 encoding are separate operations; share camera images through the camera interface.
- Video Codec SDK input preparation keeps GPU pixels on the device. Only compressed output is copied to host memory.
- Missing hardware or SDK support must fail explicitly, without a software codec fallback.
- Jetson decoding must copy surfaces before requeue and retain the CUDA context with every exported image lease.
- Keep one codec library and one public header directory; hardware backend files name their implementation.
- Express colour overrides with camera colour enums; UNKNOWN means inherit source metadata.
- Skip the codec target when both components are disabled, and enable CUDA before creating a target with CUDA sources so architecture defaults are initialized.
