<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robot state example

Read simulated joint positions, gripper openings, status and faults in a
remote Isaac Teleop session. You can run the example on one Linux workstation
without a robot, a headset, CloudXR or an OpenXR runtime.

## Run on one machine

From the Isaac Capture repository root, activate the Python environment
where you installed Isaac Capture. Install the example and run it for
10 seconds.

```bash
uv pip install -e ./examples/robot_state --no-sources
python -m isaaccapture_examples.robot_state --duration-s 10
```

The example prints readings for `rebot_b601` once per second. Look for
`joint1` through `joint6`, the gripper opening and the status series.
The robot application periodically reports a simulated overtemperature
fault and clears it. The launcher exits with an error if the server or
robot application exits unexpectedly or the final snapshot has no fresh
measurements. Omit `--duration-s` to run until Ctrl+C.

Try the second [robot description](python/isaaccapture_examples/robot_state/descriptions/two_arm_robot.toml).

```bash
python -m isaaccapture_examples.robot_state --description two_arm_robot --duration-s 10
```

Look for the two arms, the waist and both wrist force readings for
`two_arm_example`. Use `--period-s` to change how often the reader prints.

## How it works

The [launcher](python/isaaccapture_examples/robot_state/__main__.py) starts
the Teleop Session Server with `--no-headset` on an available loopback port
and uses a temporary reader socket. It starts the stand-in robot application
and runs the robot state reader in the launcher's process.

```text
Robot application    ──remote session──►    Teleop Session Server
                                                       │
                                                 local socket
                                                       ▼
                                               Robot state reader
```

The [robot application](python/isaaccapture_examples/robot_state/stand_in_robot.py)
loads a description, sets `wait_for_headset=False` and publishes each series
20 times per second by default. It generates all values locally. It sends no
commands to a robot. The server keeps the latest reading of each series.
The [reader](python/isaaccapture_examples/robot_state/stand_in_harness.py)
uses `RobotState.connect()` to get the first snapshot. It calls `refresh()`
before each subsequent display and reads all series from the same snapshot.

## Run on two machines

Install the same version of Isaac Capture and the example on both machines.
Use a trusted network. The connection has no authentication or encryption.
Allow only the robot machine to connect to the server port.

On the workstation, replace `WORKSTATION_IP` with an address reachable
from the robot machine.

```bash
python -m isaaccapture.teleop_session_server --no-headset --listen tcp://WORKSTATION_IP:47600
```

On the robot machine, use the same workstation address.

```bash
python -m isaaccapture_examples.robot_state.stand_in_robot --endpoint tcp://WORKSTATION_IP:47600
```

In another terminal on the workstation, run the reader as the user who
started the server.

```bash
python -m isaaccapture_examples.robot_state.stand_in_harness
```

The reader can start before the robot application. It has no description
to print until the server receives one. If another program owns the reader
socket, stop that program or pass the same `--robot-state-socket PATH`
to the server and the reader. Stop each program with Ctrl+C.

The example requests no tracker input. A server started with
`--no-headset` never starts tracking. To receive tracker samples later,
start a normal server, add a source such as `ControllersSource` to the
robot application's pipeline and keep `wait_for_headset=False`. The [robot state guide](../../docs/source/teleop/robot_state.rst)
covers local sessions, missing input, freshness and reader socket ownership.

## Check the example

Build Isaac Capture with `BUILD_TESTING`, `BUILD_EXAMPLES` and
`BUILD_PYTHON_BINDINGS` enabled (the defaults). From the repository
root, run the loopback tests.

```bash
ctest --test-dir build -R robot_state_example_ --output-on-failure --no-tests=error
```
