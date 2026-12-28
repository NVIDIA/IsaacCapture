<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CloudXR service configuration

## Load CloudXR environment variables

On every start the service writes the runtime's resolved environment to
`~/.cloudxr/run/cloudxr.env` (the exact path is printed in the startup
output). Sourcing it points the OpenXR loader at CloudXR — it sets
`XR_RUNTIME_JSON` along with the `NV_CXR_*` variables, including
`NV_CXR_RUNTIME_DIR` — so any OpenXR
application started from that terminal connects to the running runtime.

Open a new terminal and source the setup script:

```bash
source ~/.cloudxr/run/cloudxr.env
```

> **Important**
>
> Make sure to run the rest of the commands in the same terminal. If you have
> to open a new terminal, source the CloudXR environment variables again.

Applications that embed `CloudXRLauncher` — the teleop examples — do this
for themselves and need no sourcing.

To inspect the active settings after startup:

```bash
cat ~/.cloudxr/run/cloudxr.env
```

## Runtime options

The service accepts the same configuration options as the launcher embedded in
an application:

- `--cloudxr-env-config <PATH>` — a `KEY=value` env file of CloudXR
  runtime overrides, e.g. `NV_DEVICE_PROFILE=auto-native`. See
  [Configure CloudXR](https://nvidia.github.io/IsaacCapture/main/teleop/quick_start.html#run-cloudxr-server)
  in the quick start for the list of supported environment variables.
- `--cloudxr-install-dir <PATH>` — CloudXR install directory
  (default: `~/.cloudxr`).

## Attaching to a running service

These options configure a runtime as it starts, so they belong to the service that owns
it. An application that attaches to a running runtime cannot apply them: it
compares the requested settings against the runtime's resolved environment,
reports the ones that would have changed, and uses the running configuration.

`--host-client` / `--no-host-client` follow the same rule. They apply when
the launcher starts a service. When attaching, the launcher recovers the
detached service flags from its command line and reports a mismatch when the
running hosting differs. A foreground service leaves no recoverable flags, so
that case stays quiet. Restart the service to change the hosting.

A launcher requesting `--setup-oob` or `--usb-local` checks the mode of an
already running detached service before attaching. A mismatch fails with a
stop-and-restart instruction; the launcher cannot enable OOB or USB-local mode
on a service that is already running. A foreground service has no recoverable
launch flags, so a requested OOB/USB mode also fails until the service is
restarted in a verifiable mode. Plain attaches without a requested OOB/USB
mode continue to use the running service.

```text
./custom.env is ignored: the CloudXR runtime already serving this host was started with its own configuration.
  NV_DEVICE_PROFILE: auto-native requested, Quest3 in effect
  Restart the service to apply it:
    python -m isaaccapture.cloudxr.service stop
    python -m isaaccapture.cloudxr.service start --cloudxr-env-config ./custom.env
  Continuing with the running configuration in 5s — press any key to abort.
```

Only settings that actually differ are listed, so passing the same
`--cloudxr-env-config` on every run stays quiet. Restart the service as the
message says to apply a change.

The five-second hold keeps the notice from scrolling away under a chatty
application; press any key to stop there instead. It is skipped when nothing
could be watching — a non-interactive stdin, or `CI` set — so container
entrypoints and automated runs continue immediately rather than waiting.

## Launcher overrides

On Jetson Orin the service already selects the experimental runtime package
and main-thread join. The following are Isaac Capture launcher overrides only
(not CloudXR native settings). Export them in the process environment, or add
them to `--cloudxr-env-config` if you need them:

| Variable | Default | Description |
| --- | --- | --- |
| `ISAAC_TELEOP_CLOUDXR_EXP` | unset (auto on Orin) | Select the experimental package (`isaaccapture.cloudxr_exp`). `ISAAC_TELEOP_CLOUDXR_EXP=0` forces the stable runtime on Orin; `ISAAC_TELEOP_CLOUDXR_EXP=1` forces the experimental package elsewhere (launcher fails if it is missing). |
| `ISAAC_TELEOP_CLOUDXR_JOIN_MAIN` | unset (auto on Orin) | Join the CloudXR service on the main thread (avoids a `Couldn't create autoTSSkey mapping` abort on some platforms). `ISAAC_TELEOP_CLOUDXR_JOIN_MAIN=0` forces worker-thread join on Orin; `ISAAC_TELEOP_CLOUDXR_JOIN_MAIN=1` forces main-thread join elsewhere. |
