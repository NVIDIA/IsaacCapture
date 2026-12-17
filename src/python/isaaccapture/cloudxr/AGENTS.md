<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CloudXR process status

- Probe process status through `background.process_is_probeable`: reject booleans,
  nonpositive IDs, and out-of-range values. Use POSIX signal zero;
  Windows `os.kill` would terminate the process instead.
- A successful probe does not establish process ownership. Preserve the separate
  identity checks before stopping a service or signaling its process group.
