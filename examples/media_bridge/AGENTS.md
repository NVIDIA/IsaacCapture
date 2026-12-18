<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Media bridge testing layer

- Keep viewers, experimental measurements and detailed operator runbooks outside the mergeable plugins.
- Report local handoff timing separately from clock-qualified or optical latency.
- Match sensor controls and codec settings before claiming a same-board performance comparison.
- Independent layer builds may share FetchContent source trees, but must use separate dependency binary directories.
- SDK and toolchain setup instructions must show environment exports and file/version checks before consuming them; distinguish host and client architectures.
- When restacking this layer, update sample configuration schemas, backend paths and process ownership to match the new production base.
