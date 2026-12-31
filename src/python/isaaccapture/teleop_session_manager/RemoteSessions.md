<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Remote Sessions

Use `SessionMode.REMOTE` to run the robot application on a separate Linux
machine. The workstation runs CloudXR and the Teleop Session Server.
The robot machine runs the retargeting pipeline and needs no OpenXR runtime.

## Connect the robot application

Follow [Remote Sessions](../../../../docs/source/teleop/teleop_session.rst#remote-sessions)
to install the same version of Isaac Capture on both machines, start the
server and connect the headset. Use a trusted network or VPN. The server
accepts unauthenticated, unencrypted connections.

**On the robot machine**, replace `workstation` with the workstation's host
name or IP address. This example displays the right controller's trigger
value for about 10 seconds without commanding a robot.

```python
import time

from isaaccapture.retargeting_engine.deviceio_source_nodes import ControllersSource
from isaaccapture.retargeting_engine.interface import OutputCombiner
from isaaccapture.retargeting_engine.tensor_types import ControllerInputIndex
from isaaccapture.teleop_session_manager import (
    SessionMode,
    TeleopSession,
    TeleopSessionConfig,
)

controllers = ControllersSource(name="controllers")
pipeline = OutputCombiner({"right": controllers.output(ControllersSource.RIGHT)})
config = TeleopSessionConfig(
    app_name="RemoteController",
    pipeline=pipeline,
    mode=SessionMode.REMOTE,
    remote_endpoint="workstation:47600",
)
with TeleopSession(config) as session:
    for _ in range(100):
        right = session.step()["right"]
        trigger = None if right.is_none else right[ControllerInputIndex.TRIGGER_VALUE]
        age = session.last_step_info.remote_tick_age_s
        print("Trigger", trigger, "tick age (s)", age)
        time.sleep(0.1)
```

By default, entering the session waits for the server to report `READY`.
The headset must stay tracked for about a second. Squeeze and release the right trigger
and check that the value changes. `None` in the trigger column means the
controller input is missing, even if the server is still sending updates.

To use an existing pipeline, set `mode` and `remote_endpoint` as above.
Omit `CloudXRLauncher.launch_context` on the robot machine. Start any
plugins separately on the workstation and leave `plugins` empty.

## Tracker data and status

The server reads the trackers once per tick at `remote_tick_rate_hz`
(90 Hz by default, limited to 1–240 Hz). The robot application reads the
most recent samples available without waiting for the network.

- `session.last_step_info.remote_tick_age_s` reports the age of the latest
  server tick when the session read the inputs for the returned frame.
  A tick can arrive without new samples. A plugin tracker can keep its
  last sample until the plugin publishes a new one or its collection
  disappears.
- When reading inputs, the robot checks both the estimated age of the
  latest server tick and the time since it received that tick. If either
  exceeds `remote_max_tick_age_s` (0.25 s by default), all trackers report
  no data and the tick age is `None`.
  Individual inputs can disappear sooner. For example, when the headset
  sleeps and the OpenXR session stops, the controller input becomes
  unavailable even while ticks continue.
- In [pipelined mode](RetargetingExecutionConfig.md), `step()` can reuse a
  completed frame and its recorded tick age. To estimate the tick age at
  return, add `session.last_step_info.returned_age_s` to `remote_tick_age_s`
  when both are available. This estimate is conservative because it can
  count time in the queue twice. Individual samples can be older.
- `session.get_status()` reports `openxr/runtime` and `openxr/headset`
  from the workstation. After about a second without a tracked head pose,
  the headset changes to `DISCONNECTED`. With a controller source,
  `openxr/controller/left` and `openxr/controller/right` follow the
  controller samples. See [Device provider monitoring](device_provider_monitoring.md).

> [!IMPORTANT]
> A headset can remain `CONNECTED` on a desk. Check for the required
> inputs and a deliberate operator action before commanding the robot.
> The pipeline can still produce output when input is missing. For example,
> `GripperRetargeter` outputs `1.0` (open) when both the controller and
> hand inputs are missing. `SO101GripperRetargeter` keeps its last command
> until a reset restores the open position.
>
> Without a `teleop_control_pipeline` or explicit `execution_events`,
> the execution state defaults to `RUNNING`. A `DefaultTeleopStateManager`
> in the control pipeline switches to `STOPPED` when its kill or run-toggle
> input disappears. See [Teleop control state machine](DefaultTeleopStateManager.md).
>
> A link failure can cause `step()` to raise before the control pipeline
> sees the missing inputs. Handle the exception in the robot application.
> If you reuse the pipeline in a new session, the state manager can still
> be in `RUNNING`. Rebuild the control pipeline with a new state manager
> or require the operator to re-enable control in the application. Wait
> for the operator to release the controls and deliberately start again
> before sending commands to the robot.

## Supported inputs and outputs

Remote sessions support head, hand, controller and full-body trackers, and
plugin trackers that read a `collection_id` and require no metadata.

- Keyboard and message-channel inputs, `TactileSource` and trackers that
  require metadata, such as `TactileTracker`, raise `ValueError`.
  `PluginDeviceStatusTracker` is omitted. The server does not monitor
  plugins, so they do not appear in `get_status()` and a plugin exit does
  not raise `PluginCrashException`.
- Leave `mcap_config`, `oxr_handles`, `oxr_session_factory` and
  `joint_publisher` unset. `session.oxr_session` is `None`.
- Sink subgraphs run without writing to devices. The session logs a warning
  on entry and calls `discard_pending()` on each sink after it runs. Override
  this method in custom sinks that buffer commands for a later device write.

## Teleop Session Server

By default the server listens on TCP port 47600. To also accept WebSocket
connections on port 47601, start it on the workstation with both listeners.

```bash
python -m isaaccapture.teleop_session_server \
    --listen tcp://0.0.0.0:47600 --ws-listen ws://0.0.0.0:47601
```

Use `workstation:47600` or `tcp://workstation:47600` for TCP and
`ws://workstation:47601` for WebSocket. `remote_endpoint` also accepts
a WebSocket path. Omitting the port selects the default for that protocol.
`wss://` is unsupported.

The server accepts the [CloudXR launcher options](https://nvidia.github.io/IsaacCapture/main/references/cloudxr.html)
`--accept-eula`, `--cloudxr-install-dir`, `--cloudxr-env-config`,
`--cloudxr-device-profile`, `--host-client` and `--no-host-client`.
Use `--no-launch-cloudxr-runtime` to use an already configured OpenXR
runtime. Use `--verbose` for debug logging.

To serve robot state without a headset, run the following command on the
workstation.

```bash
python -m isaaccapture.teleop_session_server --no-headset
```

Set `wait_for_headset=False` on the robot machine. With `--no-headset`,
the server never opens an OpenXR session, sends tracker samples or
reports `READY`. Restart it without the flag to enable tracking.
On a normal server, `wait_for_headset=False` lets the robot application
publish before the headset connects and receive tracker data later.

By default, the server opens an OpenXR session when a headset connects and keeps it
between robot applications. It serves one robot application at a time. A
second connection waits up to 4 s for the first to close. If the first
connection stays open, the server returns a `busy` error. While one
connection waits, the server refuses additional connections.

Use `--robot-state-socket PATH` to change the local socket that robot
state readers use on the workstation. The server opens the socket for
the first robot application that publishes state and keeps it between
connections. If another process owns that path, the server refuses
sessions that request robot state. Other sessions can still connect.
See [Reader Socket](../../../../docs/source/teleop/robot_state.rst#reader-socket) for the default path and retry behavior.

## Troubleshooting

The robot application can start first. It retries if the server is not
listening or closes the connection before sending a response. By default,
`remote_connect_timeout_s` allows 60 s for connection and startup. Set it
to `None` to wait indefinitely. Press Ctrl-C to cancel. A host name
lookup can outlast the timeout.

A `TimeoutError` reports how far startup progressed.

- `server did not answer` or `no status from the server yet` — Check the
  server log, workstation address, port and firewall.
- `connecting_openxr` — Check that CloudXR is running and connect the
  headset. The server retries once per second while it waits for a headset.
- `waiting_for_headset` — Wake the headset and keep it tracked until the
  server reports `READY`.

An unresolvable host name, a mismatch between the protocol and port, or a
server refusal raises `RuntimeError`. Resolve the cause and enter a new
session. If a web client disconnects while waiting for video, check
**Headless**. For clients that still time out, set **Warm-up End Timeout**
to `0` in the web client before connecting. If you use CloudXR's
`--setup-oob` option, set `TELEOP_CLIENT_WARMUP_END_TIMEOUT_MS=0` when
starting the CloudXR service to supply that default.

## Disconnection and shutdown

- The server refuses an invalid tracker request. If a valid tracker
  cannot start, check the workstation log for the cause and retry status.
- If the link closes or no messages arrive for 3 s, `step()` raises
  `RuntimeError`. The session does not reconnect automatically.
- Ctrl-C or `SIGTERM` on the workstation stops the server. It sends
  `The Teleop Session Server is shutting down`, closes the trackers and
  OpenXR session, and exits with code 0. CloudXR continues running.
- If CloudXR stops or OpenXR becomes unavailable, the server can keep
  the robot connected and continue serving robot state. Tracker inputs
  become unavailable. Check the workstation log, restore the runtime and
  reconnect the headset. The restart command in the log uses the server's
  install directory, environment file and web client setting. If you
  started a separate service, restore its original settings. The server
  retries tracker startup. If tracker shutdown fails, the connection can
  close. See [Troubleshooting](../../../../docs/source/teleop/robot_state.rst#troubleshooting).
