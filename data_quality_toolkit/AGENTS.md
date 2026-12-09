<!--
SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Data Quality SDK — agent notes

- `sdk/` is independent of any capture application and of the batch application; do not import either from it.
- One code path computes a result (`dataset.evaluate_criterion`, `apply_gate_rule`); the SDK entry points and the batch
  processes call it. Do not reimplement scoring in a client.
- A criterion that cannot measure returns `unavailable` with the reason. Never default a missing rate or stream to a pass.
- Process revisions include the profile digest and reader revisions; changing a criterion's behaviour bumps its version.
- A criterion carries a score and a level and never a verdict; only a gate carries the readiness verdict, and every gate
  rule gets it from `sdk.gates.readiness.readiness`. An unassessable member makes a gate `Incomplete`, never `Ready`.
- A change to the result schema bumps `RESULT_SCHEMA_VERSION` and the affected criterion and gate versions, so results
  cached under the old contract are not reused.
