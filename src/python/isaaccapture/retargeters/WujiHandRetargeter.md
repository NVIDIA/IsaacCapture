<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-FileCopyrightText: Copyright (c) 2026 Wuji Technology. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# WujiHandRetargeter

## Joint commands and setup

`WujiHandRetargeter` accepts any OpenXR `XR_EXT_hand_tracking` source and
does not depend on the Wuji glove plugin.

| Stage | What happens |
| --- | --- |
| Input | A 26-joint OpenXR `HandInput` for the configured side. |
| Mapping | The OpenXR joints are reduced to the 21-joint MediaPipe hand layout (positions only; joint orientations are not used). |
| Retargeting | `wuji_sdk.retargeting.RetargetSession` maps the hand pose to the selected Wuji Hand or Wuji Hand 2. |
| Output | `hand_joints` contains 20 joint angles in firmware order. `hand_valid` indicates whether they came from a valid input frame. |
| Tracking loss | Invalid input resets the retargeting session. The hardware demo holds the last valid command instead of forwarding the invalid output. |

See [Wuji Hand](https://nvidia.github.io/IsaacCapture/main/references/retargeting/wuji.html)
for installation, synthetic input, replay and driving real hardware.

## Use it from Python

```python
from isaaccapture.retargeters import (
    WujiHandRetargeter,
    WujiHandRetargeterConfig,
)

config = WujiHandRetargeterConfig(
    model="wuji_hand_2",
    hand_side="right",
)
retargeter = WujiHandRetargeter(config, name="wuji_right")
```

`model` accepts `"wuji_hand"` or `"wuji_hand_2"`. `hand_side` accepts
`"left"` or `"right"`.

## Validate

The tests import the Python package staged by a full build, so build the project
first — the glove plugin's `install.sh` only builds the plugin target:

```console
$ cmake --build build
$ ctest --test-dir build \
    -R 'retargeting_test_wuji_(hand_retargeter|mapping_tables)' \
    --output-on-failure
```

Both tests run by default — CTest installs the `wuji` extra for the
end-to-end retargeter test. Configure with `-DTEST_WUJI_RETARGETER=OFF` to
keep the Wuji SDK out of the test environment; the retargeter test then skips,
while the mapping-table cross-check still runs because it needs no SDK.
