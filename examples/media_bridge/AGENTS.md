<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
# Media Bridge

- Use CameraReader for acquisition; camera SDKs remain in camera plugins.
- Keep the TCP baseline independently buildable without transport SDKs, GPU display, processing or deployment tools.
- Review layers must build against their own tree; test the foundation without optional providers before propagating changes upward.
- Preserve frame leases through asynchronous device reads and report unavailable timing explicitly.
- Operator commands must identify host/client terminals and work in a fresh shell.

- During stack extraction, match conflict markers as complete lines; substring replacement can corrupt CMake heading separators and comment out following statements.
