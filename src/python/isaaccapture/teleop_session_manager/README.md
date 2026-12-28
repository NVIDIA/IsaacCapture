<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Teleop Session

TeleopSessionManager provides a declarative, configuration-based API for
setting up complete teleop pipelines. It eliminates boilerplate code and makes
examples more readable by focusing on **what** you want to do rather than
**how** to set it up.

## Overview

The main component is [TeleopSession](teleop_session.py), which manages the complete lifecycle
of a teleop session. It wraps the lower-level
[DeviceIOSession](../../../../src/core/deviceio_session/cpp/inc/deviceio_session/deviceio_session.hpp)
and [device trackers](https://nvidia.github.io/IsaacCapture/main/device/trackers/index.html) so that callers don't need to
manage them directly.

1. Creates and configures trackers (head, hands, controllers)
2. Sets up OpenXR session with required extensions
3. Initializes and manages plugins
4. Runs retargeting pipeline with automatic updates
5. Handles cleanup via RAII

## Guides

| Guide | Topics |
| --- | --- |
| [Configuration classes](TeleopSessionConfig.md) | Live and replay sessions, external OpenXR handles, tracker vendors and plugins |
| [Remote sessions](RemoteSessions.md) | Teleop Session Server, TCP and WebSocket, tracker status and connection errors |
| [Retargeting execution](RetargetingExecutionConfig.md) | Synchronous and pipelined steps, frame timing and deadline pacing |
| [API reference](TeleopSession.md) | Session methods, properties, cleanup and helper functions |
| [Teleop control state machine](DefaultTeleopStateManager.md) | Control outputs, button wiring and execution events in application logic |

## Quick Start

### Minimal example

```python
from isaaccapture.teleop_session_manager import (
    TeleopSession,
    TeleopSessionConfig,
)
from isaaccapture.retargeting_engine.deviceio_source_nodes import ControllersSource
from isaaccapture.retargeting_engine.interface import OutputCombiner
from isaaccapture.retargeters import GripperRetargeter, GripperRetargeterConfig

# Create source and build pipeline (one GripperRetargeter per side)
controllers = ControllersSource(name="controllers")
gripper_left = GripperRetargeter(
    GripperRetargeterConfig(hand_side="left"),
    name="gripper_left",
)
connected_left = gripper_left.connect({
    ControllersSource.LEFT: controllers.output(ControllersSource.LEFT),
})
gripper_right = GripperRetargeter(
    GripperRetargeterConfig(hand_side="right"),
    name="gripper_right",
)
connected_right = gripper_right.connect({
    ControllersSource.RIGHT: controllers.output(ControllersSource.RIGHT),
})
pipeline = OutputCombiner({
    "gripper_left": connected_left.output("gripper_command"),
    "gripper_right": connected_right.output("gripper_command"),
})

# Configure session
config = TeleopSessionConfig(
    app_name="MyTeleopApp",
    pipeline=pipeline,
    trackers=[],  # Auto-discovered
)

# Run!
with TeleopSession(config) as session:
    while True:
        result = session.step()
        # Access outputs
        left = result["gripper_left"][0]
        right = result["gripper_right"][0]
```

## Examples

### Complete Examples

**Simplified Gripper Example**

[`examples/teleop/python/isaaccapture_examples/teleop/gripper_retargeting_example_simple.py`](../../../../examples/teleop/python/isaaccapture_examples/teleop/gripper_retargeting_example_simple.py)
shows the minimal configuration approach and demonstrates auto-creation
of input sources. Install `isaaccapture` into the active environment first
from your source build as in
[step 4 of Build from source](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html#install-the-isaaccapture-pip-package), or
from the package index as in the [Quick Start](https://nvidia.github.io/IsaacCapture/main/teleop/quick_start.html). Then install
this example from the project root.

```bash
uv pip install -e ./examples/teleop
python -m isaaccapture_examples.teleop.gripper_retargeting_example_simple
```

### Before vs After

**Before (verbose, manual setup)**

```python
# Create source and its tracker
controllers = ControllersSource(name="controllers")
controller_tracker = controllers.get_tracker()

# Get extensions
required_extensions = deviceio.DeviceIOSession.get_required_extensions([controller_tracker])

# Create OpenXR session
oxr_session = oxr.OpenXRSession("MyApp", required_extensions)
oxr_session.__enter__()

# Create DeviceIO session
handles = oxr_session.get_handles()
deviceio_session = deviceio.DeviceIOSession.run([controller_tracker], handles)
deviceio_session.__enter__()

# Setup plugins
plugin_manager = pm.PluginManager([...])
plugin_context = plugin_manager.start(...)

# Setup pipeline
gripper_left = GripperRetargeter(
    GripperRetargeterConfig(hand_side="left"),
    name="gripper_left",
)
connected_left = gripper_left.connect({
    ControllersSource.LEFT: controllers.output(ControllersSource.LEFT),
})
gripper_right = GripperRetargeter(
    GripperRetargeterConfig(hand_side="right"),
    name="gripper_right",
)
connected_right = gripper_right.connect({
    ControllersSource.RIGHT: controllers.output(ControllersSource.RIGHT),
})
pipeline = OutputCombiner({
    "gripper_left": connected_left.output("gripper_command"),
    "gripper_right": connected_right.output("gripper_command"),
})

# Main loop
while True:
    deviceio_session.update()
    # Manual data injection needed for new sources
    inputs = {"controllers": controllers.poll_tracker(deviceio_session)}
    result = pipeline(inputs)
    # ... error handling, cleanup ...
```

**After (declarative)**

```python
# Configuration
config = TeleopSessionConfig(
    app_name="MyApp",
    trackers=[controller_tracker],
    pipeline=pipeline,
)

# Run!
with TeleopSession(config) as session:
    while True:
        result = session.step()  # Everything handled automatically!
```

## Benefits

- **Reduced Boilerplate** — ~70% reduction in code length
- **Declarative** — Focus on configuration, not implementation
- **Auto-Initialization** — Plugins and sessions all managed automatically
- **Self-Documenting** — Configuration structure makes intent clear
- **Error Handling** — Automatic error handling and cleanup
- **Plugin Management** — Built-in plugin lifecycle management
- **Maintainable** — Changes to setup logic happen in one place

## Advanced Features

### Custom Update Logic

```python
with TeleopSession(config) as session:
    while True:
        result = session.step()

        # Custom logic
        left_gripper = result["gripper_left"][0]
        if left_gripper > 0.5:
            print("Left gripper activated!")

        # Frame timing
        if session.frame_count % 60 == 0:
            print(f"Running at {60 / session.get_elapsed_time():.1f} FPS")
```
