<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
# Encoded video transport

- Backends exchange encoded video only; they do not depend on camera or codec libraries.
- Select compiled backends with individual CMake options and a factory; no dynamic C++ plugin ABI.
- Keep camera capture, decoding, viewing, profiling and non-video modalities outside this contract.
- Bound record sizes and partial reads, and request a keyframe after dropping a dependency chain.
- Bound fragmented payloads before depacketizer buffering; track loss timers only for retained packets.
- Receive access units into caller-owned reusable storage; avoid intermediate payload copies in wire framing.
- When changing a shared socket syscall, update fault-injection tests to intercept that syscall and cover partial header/payload progress.

- Managed helper lifetime belongs to the backend: share room identities, serialize replacement with final shutdown, and never put tokens in process arguments.
- Run Go checks from the helper module directory; run repository-relative edits/build commands from the repository root.

- Keep SPDX license identifiers on their own comment line so compliance scanners recognize them.
- Compliance reports must replace superseded blocker statements and distinguish scan coverage from approval.
