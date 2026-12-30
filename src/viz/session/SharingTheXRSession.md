<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sharing the XR session

Only one OpenXR session is allowed per process. In XR mode `VizSession` creates a **graphics-bound**
session (Isaac Teleop's own `OpenXRSession` is headless and cannot render). When you use `VizSession`
*and* `TeleopSession` together, let `VizSession` own the session and hand its live handles to
`TeleopSession` so trackers attach to the same session — one CloudXR connection, synchronized
timing.

Declare the extensions your trackers need in `required_extensions` (the module adds its own rendering
extensions automatically), then pass the handles through:

```python
import isaaccapture.viz as viz
from isaaccapture.teleop_session_manager import TeleopSession, TeleopSessionConfig
from isaaccapture.deviceio import DeviceIOSession
from isaaccapture.oxr import OpenXRSessionHandles

viz_cfg = viz.VizSessionConfig()
viz_cfg.mode = viz.DisplayMode.kXr
# Aggregate the XR extensions downstream trackers need so they're present
# on the XrInstance the VizSession is about to create.
viz_cfg.required_extensions = DeviceIOSession.get_required_extensions(trackers)
viz_session = viz.VizSession.create(viz_cfg)

teleop_cfg = TeleopSessionConfig(
    app_name="MyApp",
    pipeline=pipeline,
    oxr_handles=OpenXRSessionHandles(*viz_session.get_oxr_handles()),
)
with TeleopSession(teleop_cfg) as session:
    while running:
        session.step()
        cam_layer.submit(camera_frame)
        viz_session.render()
```

`get_oxr_handles()` returns `(instance, session, space, proc_addr)` as raw `uint64`
values (or `None` outside `kXr`); wrap them with `OpenXRSessionHandles(*tuple)` for
`TeleopSessionConfig.oxr_handles`. `VizSession` and `TeleopSession` keep **independent** state
machines and lifecycles — either can run without the other. In the unified pattern the underlying
OpenXR session is shared, so if it is lost both must be recreated. See
[TeleopSession](https://nvidia.github.io/IsaacCapture/main/teleop/teleop_session.html) for the `TeleopSession` side.
