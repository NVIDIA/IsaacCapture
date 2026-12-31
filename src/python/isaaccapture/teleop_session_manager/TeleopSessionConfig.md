<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Configuration Classes

> [!NOTE]
> Currently, to customize the teleop session, you need to configure it via Python code. We are
> working on a more declarative configuration API that takes a YAML file as input. Follow
> [issue #229](https://github.com/NVIDIA/IsaacCapture/issues/229) for progress.

## TeleopSessionConfig

`TeleopSessionConfig` is the main configuration object.

```python
@dataclass
class TeleopSessionConfig:
    app_name: str                            # OpenXR application name
    pipeline: Any                            # Connected retargeting pipeline
    mode: SessionMode = SessionMode.LIVE     # LIVE, REPLAY or REMOTE
    trackers: List[Any] = []                 # Tracker instances (optional)
    plugins: List[PluginConfig] = []         # Plugin configurations (optional)
    verbose: bool = True                     # Print progress info
    oxr_handles: Optional[...] = None        # External OpenXR handles (optional)
    mcap_config: Optional[...] = None        # Required for REPLAY, optional for LIVE
    retargeting_execution: RetargetingExecutionConfig = ...
    remote_endpoint: Optional[str] = None    # Teleop Session Server (REMOTE only)
    remote_tick_rate_hz: float = 90.0        # Server ticks (tracker reads) per second
    remote_max_tick_age_s: float = 0.25      # Older ticks count as missing
    remote_connect_timeout_s: Optional[float] = 60.0  # None waits indefinitely
    robot_description: Optional[...] = None  # Description object or path to a TOML file
    wait_for_headset: bool = True            # Wait for headset input on session entry
```

When `mode` is `SessionMode.REPLAY`, `TeleopSession` skips OpenXR
session creation and reads tracking data from the MCAP file specified in
`mcap_config` (a `McapReplayConfig`).  `mcap_config` is **required** in
replay mode — omitting it raises `ValueError`.  In the default `LIVE`
mode, `mcap_config` is optional. Passing an `McapRecordingConfig` enables
recording to disk.  See [MCAP Recording & Replay](https://nvidia.github.io/IsaacCapture/main/references/mcap_record_replay.html) for full
details.

When `mode` is `SessionMode.REMOTE`, set `remote_endpoint` to the workstation
address. See [Remote sessions](RemoteSessions.md) for the server options
and the behavior when tracker input is missing.

Set `robot_description` to publish measurements. In a remote session,
use `wait_for_headset=False` to publish before a headset connects.
See [Robot State](../../../../docs/source/teleop/robot_state.rst) for
startup behavior in each session mode.

When `oxr_handles` is provided (live mode), `TeleopSession` uses the
supplied handles instead of creating its own OpenXR session. The caller is
responsible for the external session's lifetime. Construct handles with
`OpenXRSessionHandles(instance, session, space, xr_get_instance_proc_addr)` where each
argument is a `uint64` handle value.

```python
from isaaccapture.oxr import OpenXRSessionHandles

handles = OpenXRSessionHandles(
    instance_handle, session_handle, space_handle, proc_addr
)
config = TeleopSessionConfig(
    app_name="MyApp",
    pipeline=pipeline,
    oxr_handles=handles,  # Skip internal OpenXR session creation
)
```

### Tracker vendor selection

In live mode, a vendored source selects the backend ("vendor") for its tracker
— for example which backend drives a `FullBodySource`. The selection is
carried **on the source** via its `vendor` argument, a
`deviceio.TrackerVendor(id, params)`. Sources left at the default use their
tracker's default vendor. Because the vendor travels with the source, it is part
of the pipeline. `TeleopSession` picks it up automatically, and
`get_required_oxr_extensions_from_pipeline(pipeline)` reports the matching
OpenXR extensions with no extra argument (important for the external-`oxr_handles`
flow). See [Vendor Selection](https://nvidia.github.io/IsaacCapture/main/device/trackers/index.html#vendor-selection) for the underlying DeviceIO mechanism and the
available vendor ids.

```python
import isaaccapture.deviceio as deviceio
from isaaccapture.retargeting_engine.deviceio_source_nodes import FullBodySource

# Select the backend on the source; it flows through the pipeline into the session.
full_body = FullBodySource(
    name="full_body", vendor=deviceio.TrackerVendor("body.pico-xr")
)
```

### Retargeting execution

See [Retargeting execution and deadline pacing tuning](RetargetingExecutionConfig.md).

## PluginConfig

Configure plugins and pass them as `TeleopSessionConfig(plugins=[...])`.

```python
from pathlib import Path

from isaaccapture.teleop_session_manager import PluginConfig

plugin = PluginConfig(
    plugin_name="controller_synthetic_hands",
    plugin_root_id="synthetic_hands",
    search_paths=[Path("/path/to/IsaacCapture/install/plugins")],
    enabled=True,
    plugin_args=["--arg1=val1", "--arg2=val2"],
    required=True,
)
```

A source build installs `controller_synthetic_hands` and the other plugins
into `install/plugins/`. The plugins shipped inside the `isaaccapture`
wheel are under `BUNDLED_PLUGINS_DIR`, which you import from
`isaaccapture.teleop_session_manager` and pass as a search path instead.

Plugins are optional by default. If none of their search paths exist or the
configured plugin is not discovered, session startup continues without them.
Set `required=True` to make either condition fail session startup with a
`RuntimeError`. Setting `enabled=False` always disables the plugin,
regardless of `required`.

> [!NOTE]
> Any `--plugin-root-id=...` in `plugin_args` is ignored so that the
> `plugin_root_id` parameter cannot be overridden.

Plugins with device monitoring support appear as providers in the status
inventory. Other enabled plugins retain their existing launch behavior without
appearing there. See
[Device provider monitoring](https://nvidia.github.io/IsaacCapture/main/references/device_provider_monitoring.html) for status identities, state
precedence, and plugin integration guidance.
