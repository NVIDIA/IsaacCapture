<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
SPDX-License-Identifier: Apache-2.0
-->

# Kavana plugin

The plugin reads a Mudra Ultimate band per hand through the Kavana C SDK and
turns each band's EMG into the hand's joint angles, then into the 26 OpenXR
hand joints, which it injects into the OpenXR hand-tracking layer at the
headset's wrist pose. See the device page,
`docs/source/device/hand_tracking/kavana.rst`.

| Directory | Contents |
| --- | --- |
| `core/` | Sidecar parsing, filtfilt, preprocessing, the EMG ring, the built-in toy model, the ONNX Runtime model, pose limits, One Euro smoothing and the hold states; unit-tested without a band |
| `app/` | The band readers (`band.cpp`), the per-hand model threads, the OpenXR output (`openxr_output.cpp`: injectors, wrist, holds, device status) and `main` |

## Build

Linux only. `-DKAVANA_SDK_ROOT=<dir>` points at an unpacked Kavana C SDK
package (`include/kavana.h`, `lib/libkavana.so`); it is required until the SDK
has a release to download. The configure downloads Microsoft's ONNX Runtime
release pinned in `CMakeLists.txt` and checks its SHA-256
(`-DKAVANA_ONNXRUNTIME_ROOT=<dir>` uses an unpacked one instead).

```bash
cmake -B build -DBUILD_PLUGIN_KAVANA=ON -DKAVANA_SDK_ROOT=<kavana-c-sdk>
cmake --build build --target kavana_plugin kavana_core_tests
ctest --test-dir build -R kavana --output-on-failure
cmake --install build --component kavana
```

`<install-prefix>/plugins/kavana` then holds the plugin with `libkavana.so`
and the ONNX Runtime library next to it (found through `$ORIGIN`).

## Settings

| Variable | Meaning | Default |
| --- | --- | --- |
| `KAVANA_BAND_LEFT`, `KAVANA_BAND_RIGHT` | The band's name, as it advertises over Bluetooth, or its address; unset turns that hand off | at least one |
| `KAVANA_MODEL_LEFT`, `KAVANA_MODEL_RIGHT` | A trained `.onnx`, with its `.json` sidecar next to it | the toy model |
| `KAVANA_BLUETOOTH_ADAPTER` | e.g. `hci1` | BlueZ's default |
| `KAVANA_WRIST_SOURCE` | `auto`, `hand_tracking` or `controller` | `auto` |
| `KAVANA_AIM_TO_WRIST_LEFT`, `_RIGHT` | Controller aim → wrist, `px,py,pz,qx,qy,qz,qw` | identity |

Sign in once with `kavana-cli signin <email>` (from the SDK package): the
plugin resumes that session, and each band gets the account's licence. 2 kHz
EMG needs a PLUS or PRO licence; a refused start is logged with what the
band's tier allows. Keep other Bluetooth devices off the bands' adapter.

## Models

Each hand runs, every `hop_s`: the last `window + pad` samples in model units
(count over full scale), a 20 Hz high-pass and a 50 Hz notch (scipy
`filtfilt`), the last `window` samples z-scored per channel, the model (20
joint angles in degrees), the sidecar's joint limits and a One Euro filter.

The built-in toy model needs no file: it maps the RMS of each channel through
fixed weights onto nominal joint ranges, so a hand moves a little when the
wearer tenses the arm. It does not track fingers. A trained model is an ONNX
file with input `emg` `[1, 8, window]` and output `angles_deg` `[1, 20]`, and a
`kavana-kinematics/1` sidecar. The log says at start whether a hand
runs the toy or a trained model.

## Run

```bash
python -m isaaccapture.cloudxr.service start
source ~/.cloudxr/run/cloudxr.env
KAVANA_BAND_LEFT=<band> ./install/plugins/kavana/kavana_plugin
```

Every 11 ms the plugin pushes each hand at the wrist pose from
`WristPoseSource`; the fingers change every model hop, together with the next
new wrist pose (after 50 ms at the latest). `--plugin-root-id=<id>` (the plugin
manager passes it) publishes `/hand/left` and `/hand/right` device status. The log gives
each hold and wrist change, and every 10 s each hand's state, samples per second
and lost samples. Band addresses, the account and the model's label are
only at debug level; the SDK's messages pass through `log_text()`, which hides
them.

## Band check

```bash
KAVANA_BAND_LEFT=<band> build/src/plugins/kavana/app/kavana_plugin --band-check
```

One line per hand per second: band state, samples and frames per second, gaps
(with the samples lost, from the band clock) and queue drops, model runs and
time, the hand's hold state (`live`, `hold`, `invalid`, `released`), the 20
angles by finger, and the process CPU. A lost band is closed and opened again
every few seconds.

## Tests

`kavana_core_tests` is configured with the plugin while `BUILD_TESTING` is ON
and needs neither a band nor a model file.
