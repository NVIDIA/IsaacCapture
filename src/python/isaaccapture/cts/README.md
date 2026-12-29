<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Conformance Test Suite (CTS)

The CTS shows whether a device that provides hand or full-body poses works with Isaac
Capture. You record one scripted take, and a checker reads the recording and returns a
verdict.

| Suite | For | Guide |
|---|---|---|
| Hand (preview) | gloves, or a headset's own hand tracking | [`hand/README.md`](hand/README.md) |
| Full body | mocap suits, or headset body tracking | [`full_body/README.md`](full_body/README.md) |

A device that provides both runs both. This page holds what the suites share: the setup,
the headset connection and the submission.

For a new device, work in this order:

1. Build and install the plugin, and open a pull request with it.
2. [Set up](#set-up) the workstation, once per clone.
3. Record and check a take from a commit you have pushed to the pull request.
4. [Submit](#submit) the take with the link to the pull request.

A coding agent can run every command here. These steps are yours: accept the CloudXR
licence, connect the headset, press **Start recording** and perform, and send the form.

## Set up

Run every command from the repository root.

### 1. Check the requirements

| Requirement | Details |
|---|---|
| Linux workstation | Recording is Linux only. The checker and the viewer also run on macOS. CloudXR's own needs are in [System Requirements](../../../../docs/source/references/requirements.rst). |
| Source clone with `git-lfs` | The CTS is not in the `isaaccapture` package. The spoken cues are Git LFS audio; in a clone made without it, run `git lfs pull`. |
| `uv`, `curl`, `unzip`, `python3` | The setup scripts use the first three; a full-body recording uses `python3`. |
| `aplay` | Plays the cues on the workstation; `sudo apt install alsa-utils`. Without it a take runs with on-screen cues only. |
| An XR headset | Connect one for every take, even when your device produces the data: the OpenXR session comes from CloudXR. |
| Your plugin | Built and installed (step 2). A headset's own tracking needs none. |

### 2. Build for Python 3.12

A new capture environment uses Python 3.12 and needs a `cp312` wheel; the default build
makes a 3.11 one. A build tree keeps the Python version it was configured with: if your
`build/` used another version, use a new directory name in its place in every command,
such as `build-py312`. The capture setup takes the newest wheel in `install/wheels/` and
`build/wheels/`, so do not skip the install step.

Install the prerequisites first:
[Build from Source](../../../../docs/source/development/build_from_source/index.rst).
Configuring stops without `clang-format-14` unless you add
`-DENABLE_CLANG_FORMAT_CHECK=OFF`.

```bash
cmake -B build -DISAAC_TELEOP_PYTHON_VERSION=3.12
cmake --build build --parallel
cmake --install build
```

Some plugins build only when you add `-DBUILD_PLUGIN_<NAME>=ON` to the first line, or need
a vendor SDK: see the plugin's own README. If the plugin has an install script, run the
first line before it, because the script would create a build tree for Python 3.11.

### 3. Create the tool environments

Set up each suite you need. The checker comes first because the capture uses the bindings
it generates.

For the hand suite:

```bash
src/python/isaaccapture/cts/hand/checker/setup_env.sh --panel
src/python/isaaccapture/cts/hand/capture/setup_env.sh
```

For the full-body suite:

```bash
src/python/isaaccapture/cts/full_body/checker/setup_env.sh --panel
src/python/isaaccapture/cts/full_body/capture/setup_env.sh
```

`--panel` adds the viewer. Run the scripts again after you pull or rebuild. To only check
takes on a machine, run the checker script alone.

### 4. Connect the headset

CloudXR is the OpenXR runtime that the capture runs on. **Start recording** waits, with no
timeout, until that runtime reports a headset, and Ctrl+C may only act once it does. The
workstation's firewall must allow the CloudXR ports: see *Whitelist ports for Firewall* in the
[Quick Start](../../../../docs/source/teleop/quick_start.rst).

Use the capture interpreter of either suite, and set `PY` in each terminal you open:

```bash
PY=src/python/isaaccapture/cts/hand/capture/.venv/bin/python
# or src/python/isaaccapture/cts/full_body/capture/.venv/bin/python
```

1. Start the service in a terminal of its own and leave it open. Run one per workstation.

   ```bash
   $PY -m isaaccapture.cloudxr.service run
   ```

   The first time, it links to the CloudXR licence and asks you to accept it. Read and
   accept it yourself: any answer but `y` or `yes`, or none, exits. `--accept-eula`
   accepts without asking, so an agent must never pass it. By default the answer
   is kept in `~/.cloudxr/run/eula_accepted`.

   Once it runs, it prints where the runtime and proxy logs are. If a headset does not
   connect, look there for the reason.
2. In a second terminal, print the client address:

   ```bash
   $PY -m isaaccapture.cloudxr.webclient --print-only
   ```

   The `stream` row shows `<host>:48322`; the client URL follows. Without `--print-only`,
   the command opens the URL on a headset: connect one over USB and authorise USB
   debugging on it.
3. Put the headset on the same network as the workstation. In its browser, open
   `https://<host>:48322/` **first** and accept the self-signed certificate: **Advanced**,
   then **Proceed**.
4. Open the client URL and press **CONNECT**.

`record.sh` starts a service of its own when none is running, but one kept open serves any
number of takes. `record.sh` also takes CloudXR options, such as `--cloudxr-install-dir`
(default `~/.cloudxr`) and `--cloudxr-device-profile` (default `Quest3`). A service that is
already running keeps the profile it started with.

Device profiles, the detached service and USB-only setups are in
[CloudXR Service](../../../../docs/source/references/cloudxr.rst). For headset body
tracking, set up the trackers as in
[Body tracking](../../../../docs/source/device/body_tracking/index.rst).

### If the setup goes wrong

| What you see | What to do |
|---|---|
| `no isaaccapture wheel in …/{install,build}/wheels; build the repo first` | Build and install (step 2), then run the capture setup script again. |
| `isaaccapture… has no wheels with a matching Python version tag (e.g., cp312)` | The newest wheel is not for Python 3.12. Build again as in step 2, then run the capture setup script again. |
| `run …/checker/setup_env.sh first` | Run the checker's setup script before the capture one. |
| `missing …/.venv; run …/setup_env.sh` | Run step 3. |
| `bfbs differs from the repo golden` | Your schema is not the one the CTS judges. Restore `src/core/schema/` to the commit you are testing. |
| `… is a Git LFS pointer, not audio; run git lfs pull` | Install `git-lfs` and run `git lfs pull`. |
| **Start recording** does nothing, and the terminal shows `waiting for a system...` once | The OpenXR runtime reports no headset yet. Check CONNECT, the device profile and which OpenXR runtime is in use; the take goes on by itself once a headset appears. The wait has no timeout and Ctrl+C may only act after it, so to give up, close the terminal. |
| The client page loads but CONNECT does nothing | Accept the certificate at `https://<host>:48322/` first. Check that both are on one network and that the firewall allows the CloudXR ports. |
| A second CloudXR service will not start | One is already running. `service status` reports it, `service stop` ends a detached one, Ctrl+C a foreground one. |

## Record and check

Follow the suite's guide: [hand](hand/README.md) or [full body](full_body/README.md).
What to do with the verdict:

| Verdict | What to do |
|---|---|
| `pass` | Check that every step was labelled, then submit the take. The report's `segmentation.label_windows_wellformed` line must say 11 windows for hand or 10 for full body. With fewer, or no labels at all, some poses were not checked and the `pass` does not count: see that the labels file is beside the recording, or record again. For a full-body take with a suit, [check the tail too](full_body/README.md#what-you-get). |
| `fail` | The checker puts a failure down to the device or its plugin. Read the checks that decided it, and check the labels file, which can also cause one. Fix it, push and record again, or submit with an explanation. |
| `retake` | A step was not performed as asked. Record again. |
| `insufficient_data` | The take cannot answer the question. Check that the device streamed for the whole take, then record again. |

## Submit

You can submit any verdict.

1. **Check what you recorded from.** Record from a commit pushed to the pull request, with
   no tracked file under this directory changed. The take stores that commit; the
   archive's report stores the checker's commit and whether the checker's code was
   modified.
2. **Package the take.** Keep its four files together and never rename them.
   Use the suite's packaging command, or the viewer:
   [hand](hand/README.md#send-a-take), [full body](full_body/checker/README.md#send-a-take).
3. **Send the form.** Open the [submission form](https://forms.gle/hLqAhNkae4bhAUX79), sign
   in with a Google account, paste the pull request link and upload the archive. Send one
   form per archive.
4. **Describe the take in the pull request.** Add one block per suite to its description:

   ```text
   Device conformance
   Suite:    hand
   Take:     glovex_2026-03-04_101530
   Verdict:  pass
   Archive:  glovex_2026-03-04_101530-hand.pass.zip, sha256 <first 12 characters>
   Notes:    <for any other verdict: which checks failed, and why>
   ```

We run the checker again on your take at its commit and reply on the pull request.

The archive holds recorded human motion and details of your workstation. Send it through
the form only, never in the pull request.
