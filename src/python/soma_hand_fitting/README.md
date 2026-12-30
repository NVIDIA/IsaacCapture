<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: LicenseRef-OpenMDW-1.1
-->

# SOMA hand fitting

`HandArticulation` checks the pose prior in an open `SOMAHand.npz` against
the supplied hand layer. It decodes pose coefficients and evaluates 25
joints and 21 landmarks. The caller selects the SOMA-X release, verifies
the assets and prepares the identity before posing.

- The [sequence converter](../isaaccapture_egopost/keypoint_2_soma_converter)
  packages this source and supplies its own trainable identity, image losses
  and temporal constraints.
- The [editor](../../../scripts/tactile_metadata) calls the SDK’s
  [fitting API](../isaaccapture/soma/fitting.py). The SDK converts OpenXR
  joints and creates one optimizer per stream. Each damped Gauss–Newton
  step fits joint positions and the three bone vectors of each non-thumb
  finger. A missing joint disables both adjacent vectors. The final skinning
  pass keeps fingertip rotations fixed relative to the distal bones because
  joint positions cannot determine those rotations.

The checkout uses relative links for both import roots. Neither consumer
imports the other. The [OpenMDW-1.1](LICENSE) code is separate from the
Isaac Capture SDK distribution. To use the SDK's `FrameFitter` outside
these source trees, install this package from the repository root with
`python -m pip install ./src/python/soma_hand_fitting` in the environment
that provides the SDK and `py-soma-x==0.3.1`.

## Fit an OpenXR hand with the SDK

Create a fitter once per stream. The SDK resolves the v0.3.1 assets on
first use. Pass a local directory to `SomaHandLoader` for offline use.

```python
from isaaccapture.soma import SomaHandLoader
from isaaccapture.soma.fitting import FrameFitter, to_landmarks

model = SomaHandLoader().load("right", lod="mid", global_scale=1.12)
fitter = FrameFitter.from_model(model, steps=10)


def fit_frame(positions_m, orientations_xyzw, valid, frame_id):
    try:
        points, weights, session_from_wrist = to_landmarks(
            positions_m, orientations_xyzw, valid
        )
    except ValueError:
        fitter.reset()
        raise
    return fitter.fit(points, weights, model.hand_side, frame_id), session_from_wrist
```

Supply OpenXR positions `(26, 3)` in meters, XYZW orientations `(26, 4)`
and validity flags `(26,)`. Conversion requires a tracked wrist with a
unit quaternion and at least six tracked landmarks including the wrist.
The result contains wrist-local vertices and 25 joints in meters. Check
`FrameFit.error` before using them. A failed fit clears the previous pose.
Call `reset()` if the stream stops delivering hand samples. The optimizer
also restarts from the aligned neutral pose when a tracked point moves
more than 50 mm between consecutive wrist-local frames.
