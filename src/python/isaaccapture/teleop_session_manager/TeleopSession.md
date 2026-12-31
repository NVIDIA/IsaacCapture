<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# API Reference

## TeleopSession

### Methods

- `step(*, external_inputs=None, graph_time=None, execution_events=None) -> Dict[str, TensorGroup]`
  — Execute one step. In default sync mode, all work completes before
  `step()` returns. In pipelined mode, the first call seeds an initial output,
  then later calls submit DeviceIO update, tracker polling, `external_inputs`
  merge, and retargeting work to the worker before returning the latest
  completed output. Unstarted pending work may be replaced by a newer
  submission.
  `graph_time` can be provided explicitly. When omitted, monotonic time is used
  for both sim/real time. If `execution_events` is provided, it is injected into
  `ComputeContext` and `teleop_control_pipeline` is skipped for that step.
  Extra top-level external inputs and extra per-leaf keys are ignored. Raises
  `ValueError` if required external inputs are missing or collide with DeviceIO
  source names.
- `get_external_input_specs() -> Dict[str, RetargeterIOType]` — Return the
  input specifications for all external (non-DeviceIO) leaf nodes that require
  caller-provided inputs in `step()`.
- `has_external_inputs() -> bool` — Whether this pipeline has external leaf
  nodes that require caller-provided inputs.
- `get_status() -> StatusSnapshot` — Return the current immutable provider
  and device snapshot without performing I/O.
- `get_provider_status(provider_id) -> ProviderStatus | None` — Return one
  cached provider record.
- `get_device_status(device_id) -> DeviceStatus | None` — Return one cached
  device record.
- `get_elapsed_time() -> float` — Get elapsed time since session started.
- `publish_robot_state(series, values, *, velocities=None, efforts=None, valid=None, faults=None, time_ns=None) -> bool`
  — Publish a reading of a declared series. Call this inside a session configured
  with `robot_description`. Otherwise the call raises `RuntimeError`. Invalid
  readings raise `ValueError`. The call returns `False` if the session cannot
  publish the reading, for example when the link is down.
  See [Publish Robot State](../../../../docs/source/teleop/robot_state.rst#publish-robot-state).
- `publish_robot_record(series, record, *, time_ns=None) -> bool` — Publish
  a reading of a custom series. Pass a mapping of field names to values.

#### Example (explicit GraphTime + ExecutionEvents override)

```python
import time

from isaaccapture.retargeting_engine.interface.execution_events import (
    ExecutionEvents,
    ExecutionState,
)
from isaaccapture.retargeting_engine.interface.retargeter_core_types import GraphTime

now_ns = time.monotonic_ns()
result = session.step(
    graph_time=GraphTime(sim_time_ns=123_000_000, real_time_ns=now_ns),
    execution_events=ExecutionEvents(
        execution_state=ExecutionState.PAUSED,
        reset=False,
    ),
)
```

### Properties

- `frame_count: int` — Current frame number
- `start_time: float` — Session start time
- `config: TeleopSessionConfig` — The configuration object
- `oxr_session: Optional[OpenXRSession]` — The internal OpenXR session, or
  `None` when using external handles or outside `LIVE` mode (read-only)
- `last_context: Optional[ComputeContext]` — Context corresponding to the
  most recent returned output
- `robot_state_active: bool` — Indicates that a local session serves robot
  state or a remote session has queued its series declarations after the
  server agreed to receive them. It can stay true after link loss.
  Check the result of each publish call.
- `last_step_info: RetargetingStepInfo` — Age and timing metadata for
  the most recent returned output

### Cleanup

If resource cleanup fails during entry rollback or exit, `cleanup_failed`
becomes true. Hosts lending OpenXR handles must retain their renderer/session
while this is true. If stopping the retarget worker was interrupted or failed,
calling `__exit__` again retries that stop before releasing any resources.
Successful retry clears the failure flag. Failures while unwinding the resource
stack remain terminal. Later entry, stepping and exit raise the stored error.
An entry failure with successful rollback still permits reuse. The original
setup error remains primary in either case.

## Helper Functions

The module also exports two utility functions.

- `get_required_oxr_extensions_from_pipeline(pipeline) -> List[str]` —
  Discover the OpenXR extensions needed by a retargeting pipeline by
  traversing its DeviceIO source leaf nodes. Returns a sorted, deduplicated
  list of extension name strings. Extensions are vendor-dependent, but each
  source carries its own vendor selection, so the result already reflects them
  — when you create the OpenXR session yourself and feed the handles in via
  `oxr_handles`, the enabled extensions match the session that gets built
  with no extra argument. Select a vendor on the source (e.g.
  `FullBodySource(name="full_body", vendor=deviceio.TrackerVendor("body.pico-xr"))`).

- `create_standard_inputs(trackers) -> Dict[str, IDeviceIOSource]` —
  Convenience function that creates `HandsSource`, `ControllersSource`,
  and/or `HeadSource` instances from a list of tracker objects.
