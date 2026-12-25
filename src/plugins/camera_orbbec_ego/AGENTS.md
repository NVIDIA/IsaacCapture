<!--
SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Orbbec EGO camera

Follow the [repository preflight](../../../AGENTS.md) and read “Publishing cameras” in
[the camera library's agent notes](../../core/camera/AGENTS.md) before editing.

- Write the README for people using the camera. Explain what they receive,
  how to interpret it and what they can do when something goes wrong.
  Keep measurements focused on the latency users can expect for each output.
  Leave detailed benchmark comparisons in the review notes.
- Keep a single EGO entry point. Leave recording to camera readers and keep
  EGO-specific trackers and replay schemas out of the plugin.
- Apply only requested controls for the active profile and restore the original
  settings when the source is released, including on partial startup failure.
- Reopen the EGO by its original serial number or UID. Leave calibration
  overrides and the reader's published calibration to the camera library.
- Match eyes by device capture time with the camera library's `PairMatcher`.
  The SDK numbers each eye independently. Preserve both original numbers.
  Pair acceleration and angular velocity by equal device timestamps.
- Prefer each eye's SDK intrinsics for the selected profile. Adapt flash
  calibration only for documented image transforms. Never infer a crop or
  scale from dimensions alone. Express poses in the left optical frame and
  convert translations from millimetres to metres.
- For EGO migrations, check the previous implementation, recorded device
  capabilities and test results first. Focus hardware checks on changed
  behaviour and gaps for the target firmware and profile.
- Run hardware cases with exclusive access to the EGO. Keep the camera test
  resource lock when adding cases.
