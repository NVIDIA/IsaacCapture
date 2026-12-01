<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# televiz

A stereo camera view for an XR headset that stays where the camera is
looking. The camera's orientation is tracked with
[cuVSLAM](https://github.com/nvidia-isaac/cuVSLAM), and the picture is shown on
a flat plane that turns with the camera and moves with your head. When a
robot turns its head, the picture moves to where the robot now looks; when
you turn your own head, it stays put.

Use it for a camera on something that moves on its own, such as a robot's
head. For a feed that is simply placed in front of you, see
[camera_viz](../camera_viz).

## Requirements

- Ubuntu 22.04 or 24.04 on x86_64, an NVIDIA GPU and the CUDA Toolkit 12 or 13.
- git, a C++ compiler, CMake and make
  (`sudo apt install git build-essential cmake`).
- An XR headset that connects through CloudXR.

## Setup

Run every command from the repository root.

1. **Isaac Capture.** Build it from source, with the viz module (`BUILD_VIZ`),
   and install its wheel into `.venv`, as
   [Running an example](../README.md#running-an-example) describes. Activate
   that environment in every terminal you install or run from:

   ```bash
   source .venv/bin/activate
   ```

2. **This example.**

   ```bash
   uv pip install -e ./examples/televiz --no-sources
   ```

3. **CuPy for CUDA 13.** Only on a machine with the CUDA 13 Toolkit: the
   steps above install CuPy for CUDA 12, so swap it, and again whenever you
   reinstall the wheel.

   ```bash
   uv pip uninstall cupy-cuda12x
   uv pip install --reinstall-package cupy-cuda13x cupy-cuda13x
   ```

4. **cuVSLAM.** It is not part of Isaac Capture; read [cuVSLAM](#cuvslam)
   first, which says what this command does and under which license.

   ```bash
   python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license
   ```

## cuVSLAM

The command in [Setup](#setup) installs cuVSLAM
[17.0.1](https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1).

Where that release has a wheel for your Python and system, the command
downloads the wheel, checks its SHA-256 and installs it. Today that is Python
3.12 on Ubuntu 24.04.

Otherwise it downloads the release's C++ SDK archive and checks its SHA-256,
clones [cuVSLAM](https://github.com/nvidia-isaac/cuVSLAM) at tag `v17.0.1` and
checks the commit, then builds cuVSLAM's Python package against the SDK and
installs it. The build takes about 15 seconds and fetches its build tools,
nanobind and scikit-build-core, at pinned versions from your package index.
`--build` does this where there is a wheel too.

What it downloads is kept in `~/cuvslam` (`--prefix` names another directory,
outside this checkout): the wheel, or the SDK with cuVSLAM's `LICENSE` file
and the clone. It matches the CUDA version of the installed CuPy (`--cuda 12`
or `--cuda 13` overrides that).

cuVSLAM is not part of Isaac Capture and is not distributed with it. It is
licensed under the
[NVIDIA Community License](https://github.com/nvidia-isaac/cuVSLAM/blob/v17.0.1/LICENSE),
dated February 25, 2026, which includes a restriction to NVIDIA Platforms;
`--accept-license` accepts it. This example's Apache-2.0 license does not
apply to cuVSLAM. Read [External materials](#external-materials) before
running the script.

## External materials

The cuVSLAM script retrieves software from its own project. It keeps its own
license; the Apache-2.0 license of Isaac Capture does not apply to it.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or
interacts with external materials. Those retrieved materials are not
distributed with this software and are governed solely by separate terms,
conditions and licenses. You are solely responsible for finding, reviewing and
complying with all applicable terms, conditions, and licenses, and for
verifying the security, integrity and suitability of any retrieved materials
for your specific use case. This software is provided "AS IS", without warranty
of any kind. The author makes no representations or warranties regarding any
retrieved materials, and assumes no liability for any losses, damages,
liabilities or legal consequences from your use or inability to use this
software or any retrieved materials. Use this software and the retrieved
materials at your own risk.

## Tests

`tests/python/examples/televiz` runs without a GPU, a camera or a headset.
After a source build:

```bash
ctest --test-dir build -L televiz --output-on-failure
```
