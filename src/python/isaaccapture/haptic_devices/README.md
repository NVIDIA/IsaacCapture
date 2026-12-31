<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Haptic feedback

For installation and run instructions, see
[Haptic Feedback](https://nvidia.github.io/IsaacCapture/main/references/haptic_feedback.html#running).

## Architecture

Haptic output is a graph phase symmetric to the input phase. An input source
feeds device data *into* the retargeting graph. A haptic **sink** consumes
graph outputs and writes them *out* to a device after the graph runs.

- **Device-side schemas** (`TensorGroupType`) describe what a device consumes.
  `ControllerHapticPulse` carries `[amplitude, frequency_hz, duration_s]`.
  `EndEffectorForce` carries a 3-DoF force for future grounded devices. They
  live in `isaaccapture.retargeting_engine.tensor_types`.
- **Retargeters** in `isaaccapture.retargeters.tactile_retargeters` map
  sim-side tactile data (a `TactileVector` / `TactileHeatmap`) to a
  device-side schema — e.g. `TactileVectorToControllerPulse`.
- **HapticSink** (`IDeviceIOSink`) is the vendor-neutral output node. It stores
  each frame's values per endpoint. After the graph runs, `TeleopSession`
  flushes them to the device or discards them in REMOTE mode. Register the
  sink with `TeleopSessionConfig(sinks=[...])`.
- **IHapticDevice** is the vendor adapter. `ControllerHapticDevice` is the
  in-process reference. It drives the controller's vibration actuator through the
  same `ControllerTracker` that `ControllersSource` reads on the input side
  (via the per-side `apply_left_haptic_feedback` / `apply_right_haptic_feedback`).
  OpenXR specifics stay in the live tracker layer, so the device, sink, and schema
  are runtime-neutral.

```text
Sim / input signal      Retargeter                 Sink (IDeviceIOSink)
(contact force,    -->  (TactileVectorTo-     -->   HapticSink
 trigger value)          ControllerPulse)            -> ControllerHapticDevice
                                                         (flushed after the graph)
                                                      -> ControllerTracker
                                                         .apply_left/right_haptic_feedback
```

## Controller example

`controller_haptic_example` in `examples/haptic_feedback` is the minimal
end-to-end wiring. Pull a controller's trigger and that **same** controller
rumbles. `TriggerToTactile` turns the trigger value into a `TactileVector`,
`TactileVectorToControllerPulse` turns that into a `ControllerHapticPulse`,
and the `HapticSink` drives the controller. Swap `TriggerToTactile` for any
`TactileVector`-producing source (e.g. an Isaac Lab `ContactSensor` fetch) to
rumble from sim contact instead.

`ControllerHapticDevice` must reuse the `ControllerTracker` owned by
`ControllersSource` (pass `controllers.get_tracker()`) so the session creates
a single controller tracker and there is no OpenXR action-set contention.

## Adding a new haptic device

A new haptic device implements `IHapticDevice` (`accepted_type`,
`endpoints`, `apply`, `flush`, `get_tracker`) and is wired into a
`HapticSink`. Endpoints are named — `"left"` / `"right"` by convention, or
`"device"` for a single grounded device — so single-actuator and
multi-actuator rigs share the same contract without a hardcoded handedness
assumption.

If your adapter buffers commands in `apply`, override `discard_pending()`
to clear all endpoints without writing to the device. This prevents a
pulse from a REMOTE session from playing when a LIVE session reuses the
same adapter.

Devices that run their vendor SDK in a separate process (haptic
gloves, exoskeletons) implement the same interface but exchange data with their
plugin over a tensor collection. Those integrations land on top of this
foundation.
