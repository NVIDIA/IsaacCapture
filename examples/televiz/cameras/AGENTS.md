<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# televiz_cameras setup

- Source-build fallback must offer its system prerequisites before starting the
  wheel build. Keep that provisioning out of index-wheel and sender-only paths.
- Validate clean-host setup through its own package-installation flow. Manually
  installing prerequisites before a successful rerun does not verify that flow.
