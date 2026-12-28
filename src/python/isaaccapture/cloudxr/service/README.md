<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CloudXR service

See [CloudXR Service](https://nvidia.github.io/IsaacCapture/main/references/cloudxr.html)
for startup, service management, headset connection and troubleshooting.

## Optional launch modes

The `run` and `start` subcommands of `python -m isaaccapture.cloudxr.service`
accept the same optional flags, which can be combined to control how the
headset connects and how the web client is delivered. Only the service
exposes the out-of-band (OOB) automation flags `--setup-oob` and `--usb-local`.

| Command | What it does |
| --- | --- |
| `service start` | Plain: headset navigates to GitHub Pages URL over WiFi. |
| `service start --host-client` | Serves the web client at `https://<ip>:48322/client/` via the WSS proxy. No separate port, no USB or TURN relay required. Useful when GitHub Pages is unreachable. |
| `service start --setup-oob` | OOB hub + CDP automation: opens the browser on the headset and auto-clicks CONNECT over USB adb. Client URL is GitHub Pages. |
| `service start --setup-oob --host-client` | OOB hub + CDP with client at `/client/` on the WSS proxy (air-gapped / proxy use). |
| `service start --setup-oob --usb-local` | All traffic over USB: adb-reverse + coturn TURN relay; serves `/client/` on the WSS port via loopback. Requires `coturn` and a WiFi-associated headset. |

`--usb-local` requires `--setup-oob`. See
[Out-of-band teleop control](https://nvidia.github.io/IsaacCapture/main/references/oob_teleop_control.html)
for full OOB documentation. The OOB hub prints a banner as it comes up, so
`run` is often the more useful command while setting those modes up for the
first time.

Examples that use `CloudXRLauncher` host CloudXR.js at
`https://<host>:48322/client/` by default when they start the service.
Pass `--no-host-client` to use the GitHub Pages client instead.

See [USB-local startup checks](../usb_health.md) for the transfer test and
JSON report, and [Configuration](configuration.md) for the runtime environment,
launcher overrides and what happens when an application attaches.

## Use a system OpenXR runtime (no CloudXR attach)

Examples that call `CloudXRLauncher.add_launcher_arguments`
accept `--no-launch-cloudxr-runtime`. That returns a `NoopContext`:
the process does not start or attach to CloudXR and leaves `XR_RUNTIME_JSON` and
related environment variables unchanged. Use this when another runtime is already
configured (for example Monado) or when a host singleton must not be duplicated
(see [`examples/robot_viz/README.md`](../../../../../examples/robot_viz/README.md)
and `--no-launch-cloudxr-runtime` there).

`OpenXRSession` refuses to start unless `NV_CXR_RUNTIME_DIR` and `XR_RUNTIME_JSON`
are both set; `ISAAC_TELEOP_DISABLE_CXR_ENV_CHECKS` skips that check for a runtime
other than CloudXR:

```bash
export XR_RUNTIME_JSON=/path/to/your/openxr.json
export ISAAC_TELEOP_DISABLE_CXR_ENV_CHECKS=1
python -m isaaccapture_examples.teleop.gripper_retargeting_example_simple --no-launch-cloudxr-runtime
```

## Run the service in a container or CI

Use `run`, never `start`. `start` detaches and returns, so as a
container's main process it would exit immediately and take the runtime with
it; `run` stays in the foreground where signals reach it and the runtime's
lifetime is the container's. This is what
[`deps/cloudxr/runtime/entrypoint.sh`](../../../../../deps/cloudxr/runtime/entrypoint.sh)
does:

```bash
exec python -m isaaccapture.cloudxr.service run
```

Nothing can answer an EULA prompt without a terminal, so accept it up front —
either pass `--accept-eula` or pre-write the marker, as that image does:

```bash
mkdir -p ~/.cloudxr/run && printf 'accepted\n' > ~/.cloudxr/run/eula_accepted
```

When the application *is* the entrypoint, it can own the runtime in-process
instead of running a second one beside it — construct
`CloudXRLauncher(run_embedded=True)`, as the ROS 2 example node does. It
refuses to start where a runtime is already serving the install directory:
the options that configure the WSS proxy (`host_client`, `setup_oob`,
`usb_local`) only apply to a proxy the process starts itself. Attaching can
report a `host_client` mismatch, but it cannot change the running proxy.
Stop that service, or drop `run_embedded` to attach.

To let other containers attach, share the run directory as a volume and point
them at it with `XR_RUNTIME_JSON` and `NV_CXR_RUNTIME_DIR`;
[`deps/cloudxr/docker-compose.test.yaml`](../../../../../deps/cloudxr/docker-compose.test.yaml)
mounts it read-only into the test container that way.

Setting `CI` skips the interactive pause described under
[Attaching to a running service](configuration.md#attaching-to-a-running-service),
alongside the check for a non-interactive stdin, so automated runs never wait.
