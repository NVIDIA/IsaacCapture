<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
SPDX-License-Identifier: Apache-2.0
-->

# AgiLink OmniGlove

The Linux plugin publishes OmniGlove finger tracking as OpenXR hands for
Isaac Capture.

Installation, wrist calibration, running, licensing and troubleshooting:
[AgiLink OmniGlove documentation](https://nvidia.github.io/IsaacCapture/main/device/hand_tracking/omniglove.html).


## Optional tactile input

The plugin also publishes standard `TactileDataArray` forces and
`TactileMetadata` layouts for 746 taxels per configured hand. It copies the
SDK's POSE_DATA tactile regions using the same session as POST_DATA hand
tracking. Each configured glove has its own tactile worker, so a BONE read
can delay that glove's tactile recovery while hand tracking and the other
glove's tactile publication continue. Failed BONE reads are retried while
the affected tactile source is inactive.

Prepare the SDK's personal hand calibration separately, then use
`tools/prepare_tactile.py` to generate a configuration for each glove. The
installed `layouts/left-layout.json` and `layouts/right-layout.json` provide
reference layouts for the SDK's 746-channel order. They derive from
OmniGlove Toolbox v1.0.3 (revision
`a0249567b8a468c42dda5308d51d23514adaca3e`) with the Isaac Capture thumb-pad
channel correction. Use the current glove's device token and BONE snapshot
to generate its configuration.

```bash
python install/plugins/omniglove/tools/prepare_tactile.py \
  install/plugins/omniglove/layouts/right-layout.json \
  --output /path/to/right-config \
  --device-token 'EXACT_SDK_DISCOVERY_TOKEN' --calibration-id 'my-revision' \
  --newtons-per-lsb 0.00980665 --bone-file /path/to/raw-bone-v4.bin \
  --allow-estimated-layout
./install/plugins/omniglove/omniglove_plugin \
  --check-tactile-right=/path/to/right-config/config.json
./install/plugins/omniglove/omniglove_plugin \
  --right-tactile-config=/path/to/right-config/config.json
```

The example scale is valid when one SDK count is confirmed to be one gram-force.
The default local force is `(0, 0, -raw * newtons_per_lsb)` N; shear is unmeasured.
Use `--geometry-verified --axes-verified` after checking geometry and force axes
on the glove. Without a complete raw BONE snapshot, explicit
`--allow-unverified-calibration` is required. BONE comparison checks bone
configuration, not all personal calibration parameters or factory force accuracy.
Re-export after calibration changes. If `metadata.bin` changes, stop the
recording and close the tracker session before starting the plugin with the
new config. Use a fresh tracker session and MCAP file for the updated layout.

The exporter requires Isaac Capture's Python schema and NumPy. It writes the
`omniglove-openxr-v2` joint convention, including PR #1445's thumb roll; old v1
configurations must be regenerated. Export never overwrites an output directory.
The offline check above needs no USB device or OpenXR runtime. Live publication
verifies hand, opaque device token and any BONE snapshot before the first
publication in each SDK connection generation. A short data gap within a
generation reuses the prior verification.

Use `--left-tactile-config` for the left glove. `TeleopSession` accepts the same
flags in `PluginConfig.plugin_args`. Omitting a side's path disables tactile
input for that side. Read `/glove/omniglove_right` or
`/glove/omniglove_left` with `TactileTracker`; the companion `/metadata`
collection carries the `metadata` tensor. Metadata precedes forces and refreshes
periodically. Invalid or 200 ms stale samples trigger withdrawal of both
collections. Recovery waits for any failed withdrawal to succeed before
recreating the collections. A tactile configuration, startup or publication
error affects only that side's tactile output. The per-hand worker retries
SDK stream configuration or startup after one second. The device monitor
reports disabled, disconnected or degraded tactile paths alongside hand
tracking. Read forces after a successful session update. The tracker can retain
its last sample while the runtime still reports the collection as registered.
Shutdown checks up to three close attempts on the worker and one
final attempt at channel destruction. If they all fail, the plugin logs the
error and OpenXR handles cleanup at session teardown. Removal and ID reuse
after that failure depend on the runtime.

Live use retains the hand plugin's runtime/headset and wrist-source requirements.
The SDK common timestamp is monotonic; a valid device UTC timestamp is preserved
as raw nanoseconds. Queue drops and source sequence gaps are logged. Runtime
consumer rediscovery after collection withdrawal must be qualified separately.
The hand CTS evidence does not qualify tactile measurements.

Full usage: [OmniGlove tactile documentation](https://nvidia.github.io/IsaacCapture/main/device/tactile/omniglove.html).
