<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Isaac Capture visualization module

[Installation and quick start](https://nvidia.github.io/IsaacCapture/main/development/visualization.html)

- [Session](session/README.md) — display modes, configuration and session state
- [Layers](layers/README.md) — composition, shared configuration and frame submission
- [Frame loop](session/FrameLoop.md) — rendering, timing and diagnostics
- [Sharing the XR session](session/SharingTheXRSession.md) — tracker extensions and OpenXR handles
- [Python API](python/README.md) — session and texture layer methods, properties and data types

## C++ API

The module is a C++ library built on Vulkan + OpenXR + CUDA with no external rendering-framework
dependency. `isaaccapture.viz` is a thin pybind11 binding over it. The Python and C++ APIs share
the same type and method names (`VizSession`, `QuadLayer`, `submit`, `set_placement`,
`DisplayMode::kXr`, …), so everything in the [Python API](python/README.md) maps directly to C++.
All symbols live in `namespace viz`, and headers use nested include paths:

```cpp
#include <viz/session/viz_session.hpp>
#include <viz/layers/quad_layer.hpp>
#include <viz/core/viz_buffer.hpp>
```

`BUILD_VIZ` auto-enables when Vulkan and the CUDA toolkit are detected
(force it with `-DBUILD_VIZ=ON` / `-DBUILD_VIZ=OFF`); link the relevant CMake target:

| Target | Alias | Provides |
| --- | --- | --- |
| `viz_core` | `viz::core` | Core types (`VizBuffer`, `Pose3D`, `HostImage`, `DeviceImage`) and Vulkan / CUDA infrastructure |
| `viz_layers` | `viz::layers` | The built-in layers (`QuadLayer`, `CylinderLayer`, `EquirectLayer`, `ProjectionLayer`) and their shared `ImageLayerBase` mailbox |
| `viz_session` | `viz::session` | `VizSession`, the compositor, `FrameInfo`, window / offscreen backends |
| `viz_xr` | `viz::xr` | OpenXR backend — per-eye swapchains, depth composition layer |

Public headers live under [`src/viz/<module>/cpp/inc/viz/`](./). One difference from
the Python bindings: in C++, layers are added with a single templated
`VizSession::add_layer<L>(args...)` method, which also accepts your own `LayerBase` subclasses —
the route for plugging in a custom renderer. See [Build](https://nvidia.github.io/IsaacCapture/main/references/build.html) for build options and
output locations.
