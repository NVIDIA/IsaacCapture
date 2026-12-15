<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Media bridge application boundary

- Transports exchange encoded video; the receiver owns decoding and CameraHost publication.
- Keep windows, performance experiments and extended runbooks in the testing layer.
- Camera and network outages are isolated to their camera worker; do not terminate other cameras.
- Remote capture timestamps remain source-clock values, never host capture timestamps.
- Camera stream IDs are already qualified; preserve them rather than adding a group prefix.
- Both entry points must accept launcher-supplied arguments, including `--plugin-root-id`, alongside their configuration.
