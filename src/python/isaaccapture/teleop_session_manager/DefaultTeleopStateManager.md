<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Teleop Control State Machine

This page describes the default teleop control state machine used by
`DefaultTeleopStateManager` and how to connect button inputs.

## Output contract

`TeleopSession` expects the optional `teleop_control_pipeline` to expose
two outputs.

- `teleop_state` — one-hot execution state channels in the order
  `stopped`, `paused`, `running`
- `reset_event` — bool pulse

When provided, `TeleopSession` decodes these outputs into
`ComputeContext.execution_events` so downstream retargeters and high-level app
logic can read both fields.

- `context.execution_events.execution_state`
- `context.execution_events.reset`

Isaac Teleop provides `DefaultTeleopStateManager` as a ready-to-use default
state machine. It should work for most setups, but you can also implement your
own control state machine as long as it preserves the same output contract.

For transitions and safety behavior, see [Default State Machine Behavior](https://nvidia.github.io/IsaacCapture/main/teleop/control_state_machine.html#default-state-machine-behavior).

## Connecting Inputs

The inputs are all optional bool signals.

- `kill_button`
- `run_toggle_button`
- `reset_button`

The state machine needs both `kill_button` and `run_toggle_button` to operate.
If either is unavailable, it forces `STOPPED`.

Use one debounced selector per signal (simple wiring, no multi-input lambdas).
See [teleop_controls_simple_example.py](../../../../examples/teleop_session_manager/python/isaaccapture_examples/teleop_session_manager/teleop_controls_simple_example.py)
for the full runnable setup.

```python
from isaaccapture.retargeting_engine.deviceio_source_nodes import ControllersSource
from isaaccapture.retargeting_engine.tensor_types import ControllerInputIndex
from isaaccapture.teleop_session_manager import (
    DefaultTeleopStateManager,
    create_bool_selector,
)

controllers = ControllersSource(name="controllers")
left = controllers.output(ControllersSource.LEFT)

kill_signal = create_bool_selector(
    left,
    name="kill_signal_selector",
    selector_fn=lambda selected: selected[ControllerInputIndex.SECONDARY_CLICK],
)
run_toggle_signal = create_bool_selector(
    left,
    name="run_toggle_signal_selector",
    selector_fn=lambda selected: selected[ControllerInputIndex.PRIMARY_CLICK],
)
reset_signal = create_bool_selector(
    left,
    name="reset_signal_selector",
    selector_fn=lambda selected: selected[ControllerInputIndex.THUMBSTICK_CLICK],
)

manager = DefaultTeleopStateManager(name="teleop_manager")
control_pipeline = manager.connect(
    {
        manager.INPUT_KILL: kill_signal.output("value"),
        manager.INPUT_RUN_TOGGLE: run_toggle_signal.output("value"),
        manager.INPUT_RESET: reset_signal.output("value"),
    }
)
```

To run the full example, install `isaaccapture` into the active environment
first, from your source build as in
[step 4 of Build from source](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html#install-the-isaaccapture-pip-package), or
from the package index as in the [Quick Start](https://nvidia.github.io/IsaacCapture/main/teleop/quick_start.html). Then install and run the example from
the project root.

```bash
uv pip install -e ./examples/teleop_session_manager
python -m isaaccapture_examples.teleop_session_manager.teleop_controls_simple_example
```

### Debounce behavior

Configure debounce behavior in `create_bool_selector`.

- `threshold` / `release_threshold` for float hysteresis
- `activate_frames` / `deactivate_frames` for rising/falling debounce length
- automatic `None` propagation when upstream input is absent

### Input availability

- `create_bool_selector` propagates unavailable upstream input as `None`.
- `DefaultTeleopStateManager` treats `None` on any required control input
  as a safety fault and immediately transitions to `STOPPED`. When required
  inputs first become unavailable it emits a single loss-driven
  `reset_event = True` pulse.

## Using Context in High-Level App Logic

After `session.step()`, use `session.last_context` to gate robot enablement
or other high-level behavior.

```python
from isaaccapture.retargeting_engine.interface.execution_events import ExecutionState

outputs = session.step()
context = session.last_context
if context is not None:
    robot_enabled = context.execution_events.execution_state != ExecutionState.STOPPED
    if context.execution_events.reset:
        handle_reset()
```
