<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DVRKPSMGripperRetargeter

## Jaw targets

Latched trigger movement maps to two mirrored PSM jaw targets. The output
is not a scalar closedness value.

The trigger value captured at squeeze engagement is neutral. The first jaw
movement requires at least `0.05` travel from that value. Positive travel
past the threshold starts closing immediately. Negative travel must first
be observed at least `0.05` below its reference, then remain there for `0.1`
seconds before opening begins. Once opening is active, further release opens
the jaws continuously.

Releasing the arm clutch (squeeze), losing tracking, or stopping the session
cancels a pending opening and holds the last target. Travel is capped at the
configured physical endpoints:

```text
open endpoint:   [-0.50, +0.50] rad
closed endpoint: [-0.09, +0.09] rad
```

Those are library defaults, not a claim about every PSM asset.  Pass the
articulation's measured open and grip targets through
`DVRKPSMGripperConfig` when the simulator uses different endpoints.

`initial_closedness` selects the reset target: `0` is open and `1` is
closed.  It does not inspect contact or attach an object.

See the [dVRK README](README.md) for the shared squeeze threshold, per-arm IK,
Python pipeline and validation.
