<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Vehicle Teleop Example

This example sends steering wheel and pedal input (specifically the Logitech G923, other Logitech and similar models may still work, YMMV) through Isaac Capture, retargets it to a vehicle command, and publishes that command over ZMQ for a Panda worker.

The remote side uses the native Linux steering wheel plugin and Isaac Teleop OpenXR session. The vehicle side subscribes to the command stream and writes to `PandaRunner`.

![Vehicle teleoperation flow](assets/vehicle_teleop_flow.svg)

| Keyboard worker demo | Steering wheel worker demo |
| --- | --- |
| ![Remote vehicle teleoperation using the keyboard worker](assets/remote-teleop-keyboard-worker.gif) | To be added soon... |

## Setup

Build and install Isaac Teleop with examples enabled, after the [source-build prerequisites](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html).
From the Isaac Teleop repository root:

```bash
cmake -B build -DBUILD_EXAMPLES=ON
cmake --build build --parallel 4
cmake --install build
```

Create the example virtual environment in this directory, install the
`isaaccapture` build into it, then install the example:

```bash
cd examples/integrations/vehicle_teleop
# Replace 3.11 with your ISAAC_TELEOP_PYTHON_VERSION and X.Y with the first two numbers of VERSION.
uv venv --python 3.11 --seed .venv   # skip if .venv already runs 3.11; --clear switches it (deletes its packages)
source .venv/bin/activate
uv pip install "isaaccapture[cloudxr]==X.Y+local" --find-links=../../../install/wheels/ --reinstall-package isaaccapture
uv pip install -e .
```

This is the install from [step 4 of Build from source](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html#install-the-isaaccapture-pip-package),
which [Running an example](../../README.md#running-an-example) also uses, except
that the venv lives in this directory because the scripts call
`.venv/bin/python`. Rerun the `isaaccapture` line after every rebuild to replace
the installed wheel.

Clone the vehicle-side dependencies into this example's `thirdparty` directory. These repositories are intentionally not added as git submodules.

```bash
mkdir -p thirdparty
git clone https://github.com/commaai/panda.git thirdparty/panda
git clone https://github.com/commaai/opendbc.git thirdparty/opendbc
```

You can use existing local checkouts instead, as long as the paths match `thirdparty/panda` and `thirdparty/opendbc`.
In our usage, the `opendbc` and `panda` repos are not a "one-size-fits-all" solution for every car. We recommend debugging as needed if the Panda device cannot connect to the car.

## Remote Side

Start the CloudXR runtime:

```bash
.venv/bin/python -m isaaccapture.cloudxr.service run
```

In a separate terminal, activate the CloudXR environment printed by that command, then start the Isaac Teleop steering worker:

```bash
source ~/.cloudxr/run/cloudxr.env
./scripts/run_isaac_remote_steering_worker.sh --verbose
```

By default, the worker binds to `tcp://*:5555` on topic `vehicle_control`.

The native plugin and steering worker must run on the same host for sample-age
checks. A disconnected wheel or a sample older than `--sample-timeout-s` (default
0.5 seconds) makes the worker publish neutral and exit. Restart it to recalibrate
after reconnecting. Rebuild both the plugin and Python package for these checks.

Useful options:

```bash
./scripts/run_isaac_remote_steering_worker.sh --device /dev/input/js0
./scripts/run_isaac_remote_steering_worker.sh --bind "tcp://*:5555"
./scripts/run_isaac_remote_steering_worker.sh --log-mcap logs/vehicle_control.mcap
./scripts/run_isaac_remote_steering_worker.sh --plugin-binary /path/to/steering_wheel_plugin
```

Steering wheel axis mapping is configured in `config/steering_wheel_config.yaml`. The default mapping is for a Logitech G920/G923-style setup where steering, throttle, brake, and clutch are raw Linux joystick axes.

For IsaacTeleop keyboard fallback without a steering wheel, run:

```bash
./scripts/run_isaac_keyboard_control_worker.sh --verbose
```

Keyboard controls are `W`/`S` for gas-brake, `A`/`D` for steering, `R` or `C` for neutral, and `Q` or `Esc` to quit.

## Vehicle Side

Run the Panda worker on the vehicle machine:

```bash
./scripts/run_panda_worker.sh --connect "tcp://<remote-ip>:5555"
```

For local testing without opening PandaRunner, use dry-run mode:

```bash
./scripts/run_panda_worker.sh --connect "tcp://<remote-ip>:5555" --dry-run
```

Do not run the live vehicle-side worker unless the vehicle-side hardware and safety process are ready.

## Replay Logs

If the remote worker was started with `--log-mcap`, replay the recorded commands with:

```bash
./scripts/replay_command_mcap.sh logs/vehicle_control.mcap
./scripts/replay_command_mcap.sh logs/vehicle_control.mcap --realtime
```

The replay command prints the retargeted vehicle command values. It does not write to PandaRunner.

## Running the Modules Directly

The example has no single entry point: each script in `scripts/` runs one module
with `.venv/bin/python -m`. To run a module yourself, from this directory:

```bash
.venv/bin/python -m isaaccapture_examples.vehicle_teleop.isaac_remote_steering_worker
.venv/bin/python -m isaaccapture_examples.vehicle_teleop.isaac_keyboard_control_worker
PYTHONPATH=thirdparty/opendbc:thirdparty/panda .venv/bin/python -m isaaccapture_examples.vehicle_teleop.panda_worker --connect "tcp://<remote-ip>:5555"
.venv/bin/python -m isaaccapture_examples.vehicle_teleop.replay_command_mcap logs/vehicle_control.mcap
```

The Panda worker needs `thirdparty/opendbc` and `thirdparty/panda` on
`PYTHONPATH`; `run_panda_worker.sh` sets that for you.

## Troubleshooting

If the steering worker cannot find the native plugin, pass `--plugin-binary` explicitly. In a source build, the default location is usually `build/src/plugins/steering_wheel/steering_wheel_plugin`. In an install tree, it is usually `plugins/steering_wheel/steering_wheel_plugin`.

The default `--config` and `--plugin-binary` are found relative to this example directory, so they resolve in a source checkout set up as in [Setup](#setup) and in an install tree. If you installed the example as a regular, non-editable package, pass both explicitly, with `--config` pointing at this directory's `config/steering_wheel_config.yaml`.

If the worker fails while creating the OpenXR session, confirm that the CloudXR runtime is running, the CloudXR environment has been sourced in the worker terminal, and the OpenXR client is connected.

If the Panda worker cannot import `opendbc` or `panda`, confirm the two dependency repositories were cloned under `examples/integrations/vehicle_teleop/thirdparty/`.

If `python -m` reports `No module named 'isaaccapture_examples'`, the example is not installed in that virtual environment. Rerun `uv pip install -e .` from [Setup](#setup).
