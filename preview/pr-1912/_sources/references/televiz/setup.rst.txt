.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Setup
=====

One environment runs both views of :doc:`Televiz </references/televiz>`. The base install runs
the :doc:`fixed view <fixed_view>`. The :doc:`stabilized view <stabilized_view>` adds cuVSLAM
to track the camera.

Requirements
------------

- Ubuntu 22.04 or 24.04 on x86_64 with an NVIDIA GPU and the CUDA Toolkit 12 or 13; see the
  :doc:`system requirements </references/requirements>`.
- Or a Jetson; see :ref:`televiz-jetson`:

  - **Orin:** `JetPack 6.2.x <https://developer.nvidia.com/embedded/jetpack-sdk-62>`__ or
    `7.2.1 <https://docs.nvidia.com/jetson/agx-orin-devkit/user-guide/latest/setup_jetpack.html>`__.
    cuVSLAM's release has files for an Orin with JetPack 6 only; with JetPack 7 the stabilized
    view needs a cuVSLAM you build (:ref:`how <televiz-cuvslam-from-source>`).
  - **Thor:** `JetPack 7.x <https://developer.nvidia.com/embedded/jetpack>`__
  - A camera's own SDK can narrow this: check which JetPack releases the vendor's SDK
    supports for your camera.
- **CUDA development components:** the runtime, NVRTC and the headers of your toolkit. On a
  Jetson see :ref:`camera-streaming-jetson-cuda`.
- Where setup builds Isaac Capture from this checkout: about 3 GB of free disk, git, a C++
  compiler, CMake 3.24 or newer (the ``cmake`` of Ubuntu 22.04 is too old) and the
  prerequisites of :doc:`/development/build_from_source/index`. Setup offers to install what
  is missing.
- **Camera — optional:** the first run draws one. See :ref:`televiz-cameras`.
- **Headset — optional:** an XR headset as the CloudXR client; see :ref:`connect-xr-headset`,
  the :ref:`first-launch requirements <run-cloudxr-server>` and the
  :ref:`firewall configuration <whitelist-firewall-ports>`. ``--mode window`` shows the view
  in a desktop window instead. XR controllers adjust the view.

.. _televiz-setup:

Install
-------

Run every command from the repository root. The base install is all the fixed view needs;
`Add the stabilized view`_ comes after it.

Base install: the fixed view
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

0. **Isaac Capture.** Build it from source if you have not already, for Python 3.12
   (:doc:`/development/build_from_source/index` lists the prerequisites):

   .. code-block:: bash

      cmake -B build -DISAAC_TELEOP_PYTHON_VERSION=3.12
      cmake --build build --parallel && cmake --install build

1. **The example.** One script builds its environment, in ``examples/televiz/cameras/.venv``,
   using ``--wheel`` to install the wheel from step 0. Set ``--python`` to the Python version
   that wheel was built for. Activate the environment in every terminal you run from.

   .. code-block:: bash

      examples/televiz/televiz.sh setup --python 3.12 --wheel install/wheels/isaaccapture-*-cp312-*.whl
      source examples/televiz/cameras/.venv/bin/activate

2. **Check the install.** ``--check`` prints what would run without opening a camera or
   headset. A successful check ends with ``check ok``.

   .. code-block:: bash

      python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/replay.yaml --mode window --check

   Then do the :ref:`first run <recorded-camera-streaming>` of the fixed view.

3. **Your camera.** Follow the setup steps for your camera under `Cameras`_.

.. _televiz-setup-stabilized:
.. _televiz-cuvslam:

Add the stabilized view
^^^^^^^^^^^^^^^^^^^^^^^

The stabilized view tracks the camera with cuVSLAM, which has its own license: read the terms
below before you accept them. With the base environment active, install cuVSLAM and
check the config with ``--mode none`` to select a run without a display.

.. code-block:: bash

   python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license
   # Check: needs no camera and no headset, and ends with "check ok"
   python -m isaaccapture_examples.televiz examples/televiz/configs/stabilized/synthetic.yaml --mode none --check

Then do the :ref:`first run <televiz-first-run>` of the stabilized view.

The first command installs cuVSLAM
`17.0.1 <https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1>`__ from a wheel
when available, otherwise from the C++ SDK and source. See **External materials** in the
:code-file:`Televiz README <examples/televiz/README.md>` for wheel availability, the
download directory and how to request a build.

cuVSLAM is not part of Isaac Capture and is not distributed with it. It is licensed under the
`NVIDIA Community License <https://github.com/nvidia-isaac/cuVSLAM/blob/v17.0.1/LICENSE>`__,
dated February 25, 2026, which includes a restriction to NVIDIA Platforms; ``--accept-license``
accepts it. The ZED SDK, for a ZED camera, also keeps its own license. The Apache-2.0 license
of Isaac Capture applies to neither.

.. dropdown:: Notice on software this example downloads

   NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with
   external materials. Those retrieved materials are not distributed with this software and are
   governed solely by separate terms, conditions and licenses. You are solely responsible for
   finding, reviewing and complying with all applicable terms, conditions, and licenses, and for
   verifying the security, integrity and suitability of any retrieved materials for your
   specific use case. This software is provided "AS IS", without warranty of any kind. The
   author makes no representations or warranties regarding any retrieved materials, and assumes
   no liability for any losses, damages, liabilities or legal consequences from your use or
   inability to use this software or any retrieved materials. Use this software and the
   retrieved materials at your own risk.

.. _televiz-cuvslam-from-source:

.. dropdown:: If the release has no files for your CUDA version and system

   Build cuVSLAM ``v17.0.1`` with `its own instructions
   <https://github.com/nvidia-isaac/cuVSLAM/tree/v17.0.1#building-from-source>`__, then install
   its Python package into the Televiz environment in place of ``fetch_cuvslam``:

   .. code-block:: bash

      # with the Televiz environment active; <src> is your cuVSLAM checkout, <build> its build directory
      CUVSLAM_BUILD_DIR=<build> uv pip install --reinstall-package cuvslam <src>/python/

.. _televiz-jetson:

On a Jetson
^^^^^^^^^^^

The steps are the same on an Orin with JetPack 6 and a Thor with JetPack 7, with ``--jetson``
to find the CUDA libraries (:ref:`camera-streaming-jetson-cuda`):

.. code-block:: bash

   examples/televiz/televiz.sh setup --jetson --python 3.12 --wheel install/wheels/isaaccapture-*-cp312-*.whl
   source examples/televiz/cameras/.venv/bin/activate
   # For the stabilized view only
   python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license

- ``fetch_cuvslam`` installs cuVSLAM's wheel on a Thor and builds its Python package on an
  Orin, in about a minute. ``--target orin`` or ``--target thor`` names the board where
  ``/proc/device-tree/model`` does not.
- **An Orin with JetPack 7** has no cuVSLAM files in the release. Build cuVSLAM yourself
  (:ref:`how <televiz-cuvslam-from-source>`), or skip that
  command and the stabilized view's first run and start with :ref:`recorded-camera-streaming`.
- **In a headset on an Orin**, set the built-in compositor first: ``render.composition:
  builtin`` in a stabilized-view config, ``compositor: builtin`` on every camera of a camera list.
  :code-file:`configs/fixed/synthetic_orin.yaml
  <examples/televiz/configs/fixed/synthetic_orin.yaml>` and
  :code-file:`configs/stabilized/synthetic_orin.yaml
  <examples/televiz/configs/stabilized/synthetic_orin.yaml>` have it. No other shipped config sets
  it, and without it the example refuses the headset run and ``--check``
  (to check a shipped config as it is, add ``--mode window`` for a fixed-view config and
  ``--mode none`` for a stabilized one). In the CloudXR web client select
  **H.264** as **Video Codec**, or **H.265** if the client then says Running and shows no
  image.

.. _televiz-cameras-setup:

**Setup flags.** Setup includes USB / UVC and OAK-D support by default. See
:code-file:`Televiz commands <examples/televiz/commands.md>` for wheel and environment
options, additional cameras, split mode and a sender-only install.

.. _camera-streaming-external-venv:
.. _televiz-setup-own-environment:

.. dropdown:: Using your own virtual environment

   To reuse a Python 3.12 environment, pass its path with ``--venv``. Setup installs there and links
   ``examples/televiz/cameras/.venv`` to it:

   .. code-block:: bash

      examples/televiz/televiz.sh setup --venv /absolute/path/to/venv

   .. dropdown:: Without the setup script

      In the environment of a :doc:`source build </development/build_from_source/index>` (built
      with visualization enabled by ``BUILD_VIZ: ON`` and the wheel installed), install the
      camera package first, then the example.
      ``--no-sources`` keeps the installed wheel (:ref:`why <build-from-source-editable-examples>`):

      .. code-block:: bash

         uv pip install -e "./examples/televiz/cameras[oakd]" --no-sources
         uv pip install -e ./examples/televiz --no-sources

      On a machine with the CUDA 13 Toolkit, swap CuPy afterwards, and again after every
      reinstall:

      .. code-block:: bash

         uv pip uninstall cupy-cuda12x
         uv pip install --reinstall-package cupy-cuda13x cupy-cuda13x

.. _camera-streaming-jetson-cuda:

Jetson CUDA prerequisites
^^^^^^^^^^^^^^^^^^^^^^^^^

CuPy compiles its GPU kernels at run time with NVRTC and the CUDA headers. **Skip this if they
are installed.** On JetPack 7.2.1 the `JetPack CUDA development package
<https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/latest/setup_jetpack.html#install-specific-jetpack-components>`__
provides them:

.. code-block:: bash

   sudo apt update
   sudo apt install nvidia-cuda-dev

Use the CUDA toolkit that matches your JetPack; ``--jetson`` finds its libraries.

.. _televiz-cameras:
.. _camera-streaming-sources:

Cameras
-------

Attach the camera to the machine that runs the example. The stabilized view needs both eyes of
one capture and a stereo calibration. Use the fixed view for single-view cameras, Jetson Argus
or cameras streamed from a robot (:doc:`/references/camera_streaming`). See **Cameras**
in the :code-file:`camera package README <examples/televiz/cameras/README.md>` for
source types, extra setup and which views support each source.

Where a camera needs a setup flag, rerun setup with the flags of your first run and that
flag. Keep ``--python`` and ``--wheel``: without ``--wheel`` setup looks for a release of
Isaac Capture, and offers to build it from this checkout when there is none.

ZED
^^^

Install the ZED SDK, then rerun setup with ``--with-zed`` to install its Python API.
Use ``--zed-sdk PATH`` to locate an SDK outside ``/usr/local/zed``. The ZED SDK has its own
license. It also gives the stabilized view the calibration and the IMU.

.. _camera-streaming-oakd-usb:

OAK-D
^^^^^

An OAK-D needs the Luxonis udev rule; without it ``depthai`` reports ``Insufficient
permissions to communicate with X_LINK_UNBOOTED device``. Setup offers to install it. By hand:

.. code-block:: bash

   echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger

Then unplug and reconnect the camera, on a USB 3 port.

USB / UVC cameras
^^^^^^^^^^^^^^^^^

Nothing to install. List what the camera offers, then set the device, resolution and frame
rate in the config to match:

.. code-block:: bash

   v4l2-ctl --list-devices
   v4l2-ctl --device=/dev/videoN --list-formats-ext   # repeat for each node of the camera

Jetson Argus / GMSL cameras
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Argus support captures on the Jetson itself, from Argus EGLStreams, for the lowest
camera-to-display latency. Install it, then confirm the sensor indices before editing the
YAML. The ``--with-argus`` flag builds the Jetson Argus source.

.. code-block:: bash

   examples/televiz/televiz.sh setup --jetson --python 3.12 --wheel install/wheels/isaaccapture-*-cp312-*.whl --with-argus
   /usr/sbin/nvargus_nvraw --lps

:code-file:`configs/fixed/argus_shw5g.yaml <examples/televiz/configs/fixed/argus_shw5g.yaml>` is
for a SENSING SHW5G stereo pair on a Jetson AGX Thor. See **Jetson Argus / GMSL cameras**
in the :code-file:`camera package README <examples/televiz/cameras/README.md>` for
the sensor sessions, capture settings and the Argus daemon setting required by
some SENSING driver stacks.

Command overview
----------------

One command runs the example. ``CONFIG`` is a YAML path, such as
``examples/televiz/configs/stabilized/synthetic.yaml``:

.. code-block:: bash

   python -m isaaccapture_examples.televiz CONFIG [OPTIONS]

Use ``--check`` to see which view the config runs and why, without opening a camera or
headset. It also checks for cuVSLAM for the stabilized view. Use ``--help`` to list
options and ``Ctrl+C`` to stop the run.

:code-file:`Televiz commands <examples/televiz/commands.md>` covers viewer options and
the script commands for setup, local streaming tests, deployment and sender service
management.

.. _televiz-display-modes:

Display modes
-------------

The default is a headset. Use ``--mode window`` for a desktop window without a
headset. The fixed view shows only the left image of a stereo camera there.
In the stabilized window, press ``R`` to reset the view.

Only the stabilized view can run without a display (``--mode none``) or print
per-stage rates and latency (``--stats``). See **Display modes** in
:code-file:`Televiz commands <examples/televiz/commands.md>` for the display
choices and window controls.

.. _camera-streaming-web-client:

Connecting the headset
----------------------

The default `Isaac Teleop Web Client`_ shows an in-XR control panel with connection information
and controls that are useful during development. To hide this panel for camera viewing, open
**Advanced settings → In-XR comfort** before connecting and set **Control panel when entering XR
(saved per teleop application)** to **Hide control panel**.

This preference is saved for the selected teleop application and takes effect when entering XR.
If already connected, leave and re-enter XR to apply it. Use the small **Show** control to reopen
the panel and **Hide** to dismiss it while the camera stream continues.

Follow the :ref:`headset connection steps <connect-quest-pico>` for the server address,
certificate acceptance, and connection.

.. _camera-cloudxr-runtime:

In XR mode the example attaches to the running CloudXR runtime or starts one.
When it starts one, open the printed client URL on the headset, accept the self-signed
certificate and click **CONNECT**. Use these commands to inspect or stop the service.

.. code-block:: bash

   python -m isaaccapture.cloudxr.service status
   python -m isaaccapture.cloudxr.service stop

YAML overrides apply only when Televiz starts the runtime. A running service keeps
its own settings. The launcher lists differences, and the newest
``~/.cloudxr/logs/cxr_server.*.log`` shows the resolved settings at the top.
See **CloudXR runtime flags and settings** in
:code-file:`Televiz commands <examples/televiz/commands.md>` for the device profile,
web client, YAML overrides and which settings take precedence.

.. _televiz-troubleshooting:
.. _camera-streaming-troubleshooting:

Troubleshooting
---------------

- **"No module named 'isaaccapture_examples'"**, or **"... the camera package, which is not in
  this environment"** — the environment is not active, or the example is not installed in it.
  Activate it, or rerun step 1 of :ref:`televiz-setup`.
- **"... needs cuVSLAM, and cuVSLAM is not installed"**, or **"pose.type cuvslam needs the
  cuvslam Python package"** — run ``fetch_cuvslam`` to install the tracker
  (:ref:`televiz-cuvslam`).
  If the wheel cannot be installed, rerun the install command with ``--build`` to build from source.
- **A source fails asking for CuPy / CUDA**, or **CUDA kernel errors** — check the CUDA
  headers and NVRTC (:ref:`camera-streaming-jetson-cuda` on a Jetson), rerun setup, and test
  from ``examples/televiz/cameras``; expect ``CuPy kernel check passed``:

  .. code-block:: bash

     .venv/bin/python scripts/check_cuda.py

.. _televiz-headset-after-source-build:

- **"The CloudXR service exited during startup"**, and ``~/.cloudxr/logs/service.log`` ends
  with **"CloudXR SDK missing native/libcloudxr.so"** — setup built Isaac Capture itself, and
  that build has no CloudXR runtime. Do step 0 of :ref:`televiz-setup`, then rerun step 1 with
  the flags of your first setup. cuVSLAM stays installed.

- **The run waits for the headset, or the XR session fails to create** — connect a headset as
  in :ref:`connect-xr-headset`. By default Televiz waits for a headset. Use ``--xr-wait S``
  to give up after ``S`` seconds or ``--mode window`` to run without one. The runtime logs
  are in ``~/.cloudxr/logs/``.
- **On a Jetson Orin: the plane is black, the runtime exits when the headset connects, or
  there is no video** — use the built-in compositor. Set ``render.composition: builtin`` (in a
  camera list ``compositor: builtin`` under the camera's ``display.placements`` entry),
  and select **H.264** as **Video Codec** in the CloudXR web client before you connect.
  If the client then says Running and shows no image, try **H.265** and reconnect. See
  :ref:`Jetson Orin, XR <orin-openxr-composition>`.
- **"display.mode window needs a desktop session"**, or no window over SSH — ``--mode window``
  needs a local display; run on the machine you are sitting at.
- **"camera ... delivered nothing within 15 s of starting"** — the camera did not open; its
  own messages are next to the error. Check the cable and the port (USB 3 for an OAK-D), the
  udev rule for an OAK-D, and ``setup --with-zed`` to install the ZED SDK's Python API.


.. _cuVSLAM: https://github.com/nvidia-isaac/cuVSLAM
