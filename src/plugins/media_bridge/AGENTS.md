<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Media bridge application boundary

- Transports exchange encoded video; the receiver owns decoding and CameraHost publication.
- Keep windows, performance experiments and extended runbooks in the testing layer.
- Camera and network outages are isolated to their camera worker; do not terminate other cameras.
- Remote capture timestamps remain source-clock values, never host capture timestamps.
- Remote tracks are qualified; map their stream suffix to the configured local camera group.
- Both entry points must accept launcher-supplied arguments, including `--plugin-root-id`, alongside their configuration.

- Receiver lifecycle belongs to `run_camera_plugin`; decode directly into acquired camera slots, publishing or abandoning each slot before releasing the output.
- Parallel stream workers must all finish before releasing their shared camera frame, including error and shutdown paths.

- Receiver stream workers serialize FrameOutput calls and expose a slot to pairing only after decoder writes finish; join all workers before releasing slots.
