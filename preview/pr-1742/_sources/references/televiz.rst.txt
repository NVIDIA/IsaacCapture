.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Televiz
========

Televiz is an example that shows cameras in an XR headset. It does two things.

**A tracked view.** One stereo camera is shown so that the picture stays where the camera is
looking. Televiz tracks the camera's orientation with `cuVSLAM`_ and shows the picture on a flat
plane that turns with the camera and moves with your head. When a robot turns its head, the
picture moves to where the robot now looks; when you turn your own head, it stays put.

.. figure:: ../_static/televiz_headset.gif
   :alt: Televiz in a headset: a camera's picture that turns as the camera turns
   :width: 420px
   :class: no-image-zoom

   ``televiz`` in a headset — the picture follows where the camera on a robot's head looks.

The stabilization is rotation only for now: the picture follows the camera's turns, not its
moves from place to place, which one flat image cannot show.

**An untracked view.** Any number of cameras are each simply placed in front of you, one surface
per camera: single-view cameras, recordings, panoramas, and cameras streamed from a robot to a
workstation.

.. figure:: ../_static/camera_viz_2d.gif
   :alt: televiz in window mode with synthetic multi-camera feeds
   :width: 420px
   :class: no-image-zoom

   ``televiz`` in XR mode — one plane per camera.

The example lives at :code-dir:`examples/televiz/ <examples/televiz>`; its cameras, the streaming
and the setup script are the camera package inside it,
:code-dir:`examples/televiz/cameras/ <examples/televiz/cameras>`. It draws with the
:doc:`visualization module </development/visualization>`. It does not send robot commands or
record demonstrations; see `Next steps`_ for those.

.. note::

   **Coming from** ``camera_viz``? This example replaces it. The script
   ``examples/camera_viz/camera_viz.sh`` is now ``examples/televiz/televiz.sh``, the
   module ``isaaccapture_examples.camera_viz`` is now ``isaaccapture_examples.televiz``, and
   ``deploy`` copies the sender to ``~/televiz_cameras`` on the robot, no longer ``~/camera_viz``.
   Your configs are read as before.

.. contents:: On this page
   :local:
   :depth: 2


.. _televiz-what-runs:

What runs with what
-------------------

One command runs every config. Which view a config gets follows from its camera:

.. list-table::
   :header-rows: 1
   :widths: 44 14 14 28

   * - Camera
     - Tracked
     - Untracked
     - Config to start from
   * - A drawn room, no hardware
     - yes
     - yes
     - ``configs/synthetic.yaml``
   * - ZED, both eyes (needs the ZED SDK)
     - yes
     - yes
     - ``configs/zed.yaml``
   * - OAK-D, stereo pair
     - yes
     - yes
     - ``configs/oakd.yaml``
   * - A side-by-side stereo recording
     - yes
     - yes
     - ``configs/replay.yaml``
   * - ZED or OAK-D with one eye, USB / UVC camera, Jetson camera (``argus``), a test pattern,
       a single-view recording
     - no
     - yes
     - ``cameras/configs/``
   * - Cameras streamed from a robot (RTP)
     - no
     - yes
     - :doc:`/references/camera_streaming`

- **Tracked:** one stereo camera on a flat plane, stabilized with cuVSLAM, which is installed
  separately. It also runs without a display (``--mode none``).
- **Untracked:** any number of cameras, each on a flat plane, a cylinder or an equirect sphere.
  A list of several cameras is always untracked, and ``pose: {type: none}`` shows any camera
  list untracked (:ref:`televiz-camera-lists`).
- Both run on x86_64, a Jetson Orin and a Jetson Thor. In a headset on an Orin the built-in
  compositor is required (:ref:`televiz-jetson`).

Requirements
------------

- Ubuntu 22.04 or 24.04 on x86_64 with an NVIDIA GPU and the CUDA Toolkit 12 or 13; see the
  :doc:`system requirements </references/requirements>`.
- Or a Jetson; see :ref:`televiz-jetson`:

  - **Orin:** `JetPack 6.2.x <https://developer.nvidia.com/embedded/jetpack-sdk-62>`__ or
    `7.2.1 <https://docs.nvidia.com/jetson/agx-orin-devkit/user-guide/latest/setup_jetpack.html>`__.
    The tracked view needs JetPack 6 there: cuVSLAM has no SDK for an Orin with JetPack 7.
  - **Thor:** `JetPack 7.x <https://developer.nvidia.com/embedded/jetpack>`__
- **CUDA development components:** the runtime, NVRTC and the headers of your toolkit. On a
  Jetson see :ref:`camera-streaming-jetson-cuda`.
- Where setup builds Isaac Capture from this checkout: about 3 GB of free disk, git, a C++
  compiler, CMake 3.24 or newer (the ``cmake`` of Ubuntu 22.04 is too old) and the
  prerequisites of :doc:`/development/build_from_source/index`. Setup offers to install what
  is missing.
- **Camera — optional:** the first run draws one. See :ref:`televiz-what-runs`.
- **Headset — optional:** an XR headset as the CloudXR client; see :ref:`connect-xr-headset`,
  the :ref:`first-launch requirements <run-cloudxr-server>` and the
  :ref:`firewall configuration <whitelist-firewall-ports>`. ``--mode window`` shows the view
  in a desktop window instead. XR controllers adjust the view.


.. _televiz-setup:

Setup
-----

Run every command from the repository root.

1. **The example.** One script builds its environment, in ``examples/televiz/cameras/.venv``.
   Activate it in every terminal you run from:

   .. code-block:: bash

      examples/televiz/televiz.sh setup
      source examples/televiz/cameras/.venv/bin/activate

   While no release of this checkout's series is on the package index, setup asks before it
   builds Isaac Capture from the checkout, which takes a few minutes. Answer yes, or pass
   ``--build-from-source``; a run without a terminal (over SSH, in a script) needs the flag.

   .. note::

      That build has no CloudXR runtime: the window and ``--mode none`` work with it, the
      headset view does not. For the headset, build the wheel and give it to setup; see
      :ref:`the headset view after a source build <televiz-headset-after-source-build>`.

2. **cuVSLAM**, for the tracked view only. It is not part of Isaac Capture and has its own
   license: read :ref:`televiz-cuvslam` first.

   .. code-block:: bash

      python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license

3. **Check the install** with the :ref:`first run <televiz-first-run>`, which needs no camera
   and no headset.

4. **Your camera.** A ZED needs ``setup --with-zed`` and an OAK-D a udev rule; see
   :ref:`televiz-cameras`.

.. _televiz-jetson:

On a Jetson
^^^^^^^^^^^

The steps are the same on an Orin with JetPack 6 and a Thor with JetPack 7, with ``--jetson``
added (:ref:`camera-streaming-jetson-cuda`):

.. code-block:: bash

   examples/televiz/televiz.sh setup --jetson --build-from-source
   source examples/televiz/cameras/.venv/bin/activate
   python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license

- The source build takes about four minutes on a Thor and eight on an Orin.
- ``fetch_cuvslam`` installs cuVSLAM's wheel on a Thor and builds its Python package on an
  Orin, in about a minute. ``--target orin`` or ``--target thor`` names the board where
  ``/proc/device-tree/model`` does not.
- **An Orin with JetPack 7** has no cuVSLAM SDK. Skip that command and the tracked first run
  there, and start with :ref:`recorded-camera-streaming`.
- **In a headset on an Orin**, set the built-in compositor first: ``render.composition:
  builtin`` in a tracked config, ``compositor: builtin`` on every camera of a camera list, as
  :code-file:`cameras/configs/synthetic_orin.yaml
  <examples/televiz/cameras/configs/synthetic_orin.yaml>` has it. No other shipped config sets
  it, and without it the example refuses the headset run and ``--check``
  (add ``--mode none`` to check a shipped config as it is). In the CloudXR web client select
  **H.264** as **Video Codec**, or **H.265** if the client then says Running and shows no
  image.

Run on a Jetson AGX Orin with JetPack 6.2 and a Jetson AGX Thor with JetPack 7.2.1: the setup,
``--check``, and the run without a display. A headset session and the window were not run on
either board.

.. _televiz-cameras-setup:

Setup flags
^^^^^^^^^^^

By default ``setup`` installs support for USB / UVC cameras and the OAK-D. Split mode, Jetson
Argus and the ZED are opt-in:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Flag
     - Effect
   * - ``--build-from-source``
     - Build ``isaaccapture`` from this checkout without asking.
   * - ``--wheel PATH``
     - Install an ``isaaccapture`` wheel you built; its ``cp`` tag must match ``--python``.
   * - ``--python VERSION``
     - Python of the environment that setup creates (default 3.12).
   * - ``--venv PATH``
     - Use an environment of your own; see :ref:`camera-streaming-external-venv`.
   * - ``--jetson``
     - Find the CUDA libraries of a Jetson.
   * - ``--with-zed``
     - Install the ZED SDK's Python API (``--zed-sdk PATH`` for an SDK outside
       ``/usr/local/zed``).
   * - ``--with-argus``
     - Build the Jetson Argus source (``type: argus``).
   * - ``--with-rtp``
     - Install what split mode and ``loopback`` need: GStreamer, PyGObject and the native
       codec. On a Jetson the codec build is skipped and the sender uses GStreamer's encoder.
   * - ``--sender-only``
     - The robot-side install: the sender alone, without ``isaaccapture`` and ``televiz``.
   * - ``--no-v4l2``, ``--no-oakd``
     - Leave out USB / UVC or OAK-D support.

.. _camera-streaming-external-venv:
.. _televiz-setup-own-environment:

Using an external virtual environment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To reuse a Python 3.12 environment, pass it to setup, which installs there and links
``examples/televiz/cameras/.venv`` to it:

.. code-block:: bash

   examples/televiz/televiz.sh setup --venv /absolute/path/to/venv

.. dropdown:: Without the setup script

   In the environment of a :doc:`source build </development/build_from_source/index>` (built
   with ``BUILD_VIZ: ON``, wheel installed), install the camera package first, then the example.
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

.. _camera-streaming-oakd-usb:

OAK-D USB permissions
^^^^^^^^^^^^^^^^^^^^^

An OAK-D needs the Luxonis udev rule; without it ``depthai`` reports ``Insufficient
permissions to communicate with X_LINK_UNBOOTED device``. Setup offers to install it. By hand:

.. code-block:: bash

   echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger

Then unplug and reconnect the camera.

Command overview
----------------

One command runs the example. ``CONFIG`` is a YAML path, such as
``examples/televiz/configs/synthetic.yaml``:

.. code-block:: bash

   python -m isaaccapture_examples.televiz CONFIG [OPTIONS]

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Option
     - Effect
   * - ``--mode xr|window|none``
     - Where the view goes; see :ref:`televiz-display-modes`.
   * - ``--check``
     - Check the config and print what would run. Opens no camera and no headset.
   * - ``--stats S``
     - Print each stage's rate and latency every ``S`` seconds (:ref:`televiz-statistics`).
   * - ``--max-runtime S``
     - Stop after ``S`` seconds.
   * - ``--xr-wait S``
     - Give up after ``S`` seconds without a headset. The default waits.
   * - ``--accept-eula``
     - Accept the CloudXR EULA without the prompt (first launch only).
   * - ``--no-launch-cloudxr-runtime``
     - Use the OpenXR runtime already configured in the process.
   * - ``--verbose``
     - Debug logging.

``--help`` lists the rest, and ``Ctrl+C`` stops the run. The example's script,
``examples/televiz/televiz.sh``, sets the example up and manages the robot's sender:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Command
     - Purpose
   * - ``televiz.sh setup [FLAGS]``
     - Build the example's environment; see :ref:`televiz-setup`.
   * - ``televiz.sh loopback CONFIG``
     - Run a local sender and receiver to test RTP. Requires ``setup --with-rtp``.
   * - ``televiz.sh deploy CONFIG [DEPLOY_FLAGS]``
     - Install the sender on a remote Jetson and start its service; see :ref:`split-mode`.
   * - ``televiz.sh service-status`` / ``service-logs`` / ``service-restart``
     - Inspect, follow or restart the remote sender.

.. _camera-streaming-web-client:

Web client for camera visualization
-----------------------------------

The default `Isaac Teleop Web Client`_ shows an in-XR control panel with connection information
and controls that are useful during development. To hide this panel for camera viewing, open
**Advanced settings → In-XR comfort** before connecting and set **Control panel when entering XR
(saved per teleop application)** to **Hide control panel**.

This preference is saved for the selected teleop application and takes effect when entering XR.
If already connected, leave and re-enter XR to apply it. Use the small **Show** control to reopen
the panel and **Hide** to dismiss it while the camera stream continues.

Follow the :ref:`headset connection steps <connect-quest-pico>` for the server address,
certificate acceptance, and connection.

.. _televiz-first-run:

First run — a drawn room, no camera required
--------------------------------------------

:code-file:`configs/synthetic.yaml <examples/televiz/configs/synthetic.yaml>` names no hardware:
the camera package draws a pair of eyes that turns slowly in a furnished room, and the tracker
follows it. Start without a display, which needs no headset and opens no window:

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/synthetic.yaml \
       --mode none --max-runtime 10 --stats 5

**You should see** both stages at about 60 Hz. Each line starts with a time and its logger,
left out here, and other ``INFO`` lines come between:

.. code-block:: text
   :class: code-100col

   starting pipeline: camera:synthetic -> pose:cuvslam
   camera:synthetic: 1280x720 rectified by the camera, 1280x720 out, fx=800.0 baseline=0.0630 m
   pose:cuvslam tracks a 2x downsampled pair: 1280x720 -> 640x360
   --- pipeline stats @ monotonic 1205058.7s ---
   camera:synthetic   60.01 Hz  work   0.05 ms (p95   0.06)  wait   0.01 ms  age    0.0 ms (p95    0.1)  n=256
   pose:cuvslam       60.01 Hz  work   0.38 ms (p95   0.48)  wait  16.22 ms  age    0.5 ms (p95    0.6)  n=256

Then run it in the headset, the default mode. On a Jetson Orin, first add ``composition:
builtin`` under ``render`` in the config (:ref:`televiz-jetson`):

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/synthetic.yaml

The example attaches to the running CloudXR runtime, or starts one (accept the EULA on first
launch, or pass ``--accept-eula``), and waits for the headset. Connect it as in
:ref:`connect-xr-headset`.

**You should see** an image plane 2 m in front of you that starts to swing left and right after
two seconds, as the drawn camera turns.

.. _recorded-camera-streaming:

First run without tracking — a recording
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:code-file:`cameras/configs/replay.yaml <examples/televiz/cameras/configs/replay.yaml>` replays
a test clip through the same path a live camera uses. It needs no cuVSLAM. Fetch the clip with
Git LFS if your checkout holds only its pointer, then run:

.. code-block:: bash

   git lfs pull --include="examples/televiz/cameras/test_data/recording.mp4"
   python -m isaaccapture_examples.televiz examples/televiz/cameras/configs/replay.yaml                 # XR headset (default)
   python -m isaaccapture_examples.televiz examples/televiz/cameras/configs/replay.yaml --mode window   # desktop window instead

In XR mode, open the printed client URL in the headset's browser, accept the host's
certificate, and click **Connect** (:ref:`connect-xr-headset`). On a Jetson Orin see
:ref:`televiz-jetson` first.

**You should see** the source come up, a live status panel, and the clip looping on a plane::

   [video] opening...
   [video] connected
   [video] streaming
   televiz_cameras  xr · local · 1 camera

.. _camera-streaming-first-session:

First-session checklist
^^^^^^^^^^^^^^^^^^^^^^^

In the headset, with the drawn room (the tracked view):

- **The plane follows the camera:** it swings left and right as the drawn camera turns.
- **Head movement:** turn your head; the plane stays where it is.
- **Leaning:** lean or step sideways; the plane comes with you. The stabilization is rotation
  only.
- **Recenter:** press space in the terminal, or click the right stick; the plane comes back in
  front of you.

With the recording (the untracked view):

- **Playback:** one plane is visible and the clip loops, the same image in both eyes.
- **Lazy recentering:** look more than 45° away for about a second; the plane glides back in
  front of you.
- **Controllers:** right-stick click recenters, ``A`` changes the lock mode, ``Y`` restores
  the config.

With either, stay connected for two minutes: the picture keeps updating with no freezing,
flicker or wrong colors. Then press ``Ctrl+C`` and rerun. If a check fails, see
:ref:`televiz-troubleshooting`.

Replaying your own recording
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Point ``path`` at any file OpenCV's FFmpeg backend reads (mp4, mkv or webm with H.264, HEVC,
AV1 and so on). A missing or unreadable file fails at once:

.. code-block:: yaml

   source: local

   cameras:
     - name: replay
       type: video
       path: ../test_data/recording.mp4   # required; relative to this YAML's directory
       loop: true                         # false = hold the last frame at end of file
       fps: 0                             # 0 = the file's native rate
       stereo: false                      # true = split a side-by-side recording into eyes

   display:
     mode: xr                             # or: window
     placements:
       replay: { lock_mode: lazy, distance: 1.5 }

With ``source: rtp``, ``width``, ``height`` and ``fps`` are required and ``stereo`` is
rejected; see :ref:`split-mode`. To track a stereo recording, see :ref:`televiz-cameras`.

.. _camera-streaming-sources:

Supported sources
-----------------

The ``type`` of a camera entry selects its source:

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - ``type:``
     - Notes
   * - ``v4l2``
     - USB / UVC cameras — anything ``v4l2-ctl --list-formats-ext`` reports.
   * - ``oakd``
     - OAK-D RGB / LEFT / RIGHT; mono or ``stereo: true``. The two eyes of a capture are
       matched by device timestamp.
   * - ``zed``
     - ZED 2 / Mini / X One; mono or ``stereo: true``. Needs ``setup --with-zed``.
   * - ``argus``
     - Jetson libargus cameras, including GMSL sensors. Needs ``setup --with-argus``.
   * - ``video``
     - A video file, looped by default; ``stereo: true`` splits a side-by-side recording into
       eyes. See :ref:`recorded-camera-streaming`.
   * - ``synthetic``
     - A GPU-generated test pattern. With ``stereo: true`` and ``scene: room`` it draws a
       furnished room for a slowly turning pair of eyes (Linux with the NVIDIA driver's EGL);
       ``scene`` also takes an MJCF file of your own. Local only.

.. _televiz-cameras:

Running with a real camera
--------------------------

The tracked view needs both eyes of one capture and a stereo calibration. Start from the
camera's config in :code-dir:`configs/ <examples/televiz/configs>`:

.. list-table::
   :header-rows: 1
   :widths: 30 16 54

   * - Camera
     - Config
     - Notes
   * - A ZED stereo camera on USB
     - ``zed.yaml``
     - Needs the ZED SDK, which also gives the calibration and the IMU.
   * - An OAK-D on USB 3
     - ``oakd.yaml``
     - A model ending in 97. The tracker runs on the mono pair; the picture is the colour
       camera's.
   * - A side-by-side stereo recording
     - ``replay.yaml``
     - No recording is shipped: name your own, with its calibration file.

Attach the camera to the machine that runs the example. Check it once without a display, then
run it in the headset:

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/zed.yaml \
       --mode none --max-runtime 30 --stats 5
   python -m isaaccapture_examples.televiz examples/televiz/configs/zed.yaml

**You should see** an image plane 2 m in front of you, locked to the camera: turn your head and
it stays put, rotate the camera and it turns with it. With an IMU, hold the camera still for
the first two seconds while gravity is measured. A camera that delivers nothing ends the run
after 15 seconds with an error. When tracking is lost the picture stays where it is, and the
headset says ``tracking lost`` until it is back.

ZED
^^^

Install the ZED SDK, then rerun setup with ``--with-zed`` (and ``--zed-sdk PATH`` for an SDK
outside ``/usr/local/zed``). The ZED SDK has its own license; see
:ref:`televiz-external-materials`.

OAK-D
^^^^^

The machine needs the Luxonis udev rule (:ref:`camera-streaming-oakd-usb`). ``oakd.yaml``
tracks the gray pair and shows the colour camera's picture (``mode: stereo_rgb``), which needs
the OV9782 colour sensor of the OAK-D models whose name ends in 97. ``mode: stereo`` shows the
gray pair and runs on any OAK-D.

A recording
^^^^^^^^^^^

The recording is one video with the left and the right eye side by side, unrectified. In
``replay.yaml`` set ``source.camera.path`` to it and ``source.calibration`` to its calibration
file, in the format of :code-file:`configs/calibrations/calibration_params.yaml
<examples/televiz/configs/calibrations/calibration_params.yaml>`: ``K1``, ``D1``, ``K2``,
``D2``, ``R`` and ``T`` in OpenCV's conventions, and one eye's ``image_width`` and
``image_height``. Two recordings, one per eye, become one with:

.. code-block:: bash

   ffmpeg -i left.mp4 -i right.mp4 -filter_complex hstack sbs.mp4

.. _televiz-camera-lists:

Tracked or untracked: which one a config runs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

There are two kinds of config, and the same command runs both:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Tracked config
     - Camera list
   * - Where
     - :code-dir:`examples/televiz/configs/ <examples/televiz/configs>`
     - :code-dir:`examples/televiz/cameras/configs/ <examples/televiz/cameras/configs>`
   * - Holds
     - One stereo camera under ``source.camera``
     - Any number of cameras under ``cameras``
   * - Shown
     - Tracked: the picture stays where the camera looks
     - Untracked: one surface per camera in front of you
   * - Keys
     - :ref:`televiz-configuration`
     - :ref:`televiz-list-configuration`

A camera list is the form of the ``camera_viz`` example of earlier releases; its configs run
here unchanged (in a headset on a Jetson Orin each camera needs ``compositor: builtin``):

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/cameras/configs/multi_camera.yaml

One exception: a camera list that holds **exactly one stereo camera** on a flat plane (a ZED,
an OAK-D in a stereo mode, the drawn room) is tracked too, if cuVSLAM is installed. Add
``pose: {type: none}`` to the file to show it untracked.

``--check`` says which of the two a file runs, and why. The untracked view takes ``--mode xr``
or ``window``; ``--mode none`` and ``--stats`` belong to the tracked view.

.. _camera-streaming-live-camera:

Untracked: USB, OAK-D, ZED and Jetson cameras
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These run from a camera list, in :code-dir:`examples/televiz/cameras/configs/
<examples/televiz/cameras/configs>`.

Attach the camera, keep ``source: local``, and edit the config's device, resolution and frame
rate to match it. ``v4l2.yaml`` defaults to a ZED Mini's 2560×720 UVC mode; list what your
camera offers first:

.. code-block:: bash

   v4l2-ctl --list-devices
   v4l2-ctl --device=/dev/videoN --list-formats-ext   # repeat for each node of the camera
   python -m isaaccapture_examples.televiz examples/televiz/cameras/configs/v4l2.yaml     # or oakd.yaml / zed.yaml / argus_shw5g.yaml

**You should see** the startup lines with the camera's tag (``[v4l2]``, ``[oakd]``, ``[zed]``,
``[argus]``) and the live feed, one plane per entry of the list. A node without the configured
resolution logs ``requested 1920x1080, got 1280x720`` with ``0.0 submit/s``.

A ZED Mini in its UVC mode shows the packed side-by-side image on one plane. For per-eye
stereo use ``configs/zed.yaml`` (``type: zed``, ``stereo: true``) after ``setup --with-zed``.

Jetson Argus / GMSL cameras
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Argus support captures on the Jetson itself, from Argus EGLStreams, for the lowest
camera-to-display latency. Install it, then confirm the sensor indices before editing the
YAML:

.. code-block:: bash

   examples/televiz/televiz.sh setup --with-argus --jetson
   /usr/sbin/nvargus_nvraw --lps

:code-file:`configs/argus_shw5g.yaml <examples/televiz/cameras/configs/argus_shw5g.yaml>` is
for a SENSING SHW5G stereo pair on a Jetson AGX Thor: independent Argus sessions for sensors
``0`` and ``1``, ``repeat_capture: true``, ``pair_emit_mode: both`` and ``swap_uv: true``.
Some SENSING driver stacks also need ``nvargus-daemon`` run with
``enableCamInfiniteTimeout=1``.

.. _televiz-display-modes:

Display modes
-------------

``display.mode`` in the config, or ``--mode`` on the command line, selects where the view goes:

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Mode
     - Behavior
   * - ``xr``
     - The default. The view is shown in the headset through the active OpenXR runtime; a
       stereo camera shows each eye its own image.
   * - ``window``
     - A desktop window, with no headset or runtime. The tracked view is seen from outside,
       with a marker where the headset would be: left-drag orbits, right-drag pans, scroll
       zooms, ``R`` resets. An untracked stereo camera shows its left eye.
   * - ``none``
     - No display: the camera and the tracker run and print their rates. Tracked view only.

.. _televiz-placement:

Placement and lock modes
^^^^^^^^^^^^^^^^^^^^^^^^

Where a picture sits is set with the same keys in both views: in ``placement`` for the tracked
view, and per camera under ``display.placements.<name>`` in a camera list. ``lock_mode`` says
how the picture follows you. In the tracked view it also turns with the camera, in every mode
but ``head``:

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - Mode
     - Behavior
   * - ``gimbal``
     - Follows your position but not your rotation: turn your head and it stays where it is,
       walk and it comes with you. The tracked view's default.
   * - ``world``
     - Stays where it was placed.
   * - ``lazy``
     - As ``world``, and it glides back in front of you once you have looked away
       (``look_away_angle_deg``, 45° by default) or moved away. The untracked view's default.
   * - ``head``
     - Stays in front of your eyes; nothing is stabilized.

The picture is ``distance`` metres away. With ``size`` left out, the tracked view covers the
camera's field of view, so what it shows keeps its true angular size; ``size: [width, height]``
in metres makes it a screen of that size.

.. _televiz-controls:
.. _camera-streaming-controls:

Controller bindings
^^^^^^^^^^^^^^^^^^^

In the headset the controllers retune the view live. Both views use one layout: the right hand
changes how the picture reads, the left its size and shape. Only ``X`` differs.

.. figure:: ../_static/televiz-controls.png
   :alt: Televiz XR controller bindings: the left controller sets the picture's size and
         height, switches the stabilization and resets the view; the right controller sets
         depth, lock mode, mono or stereo, and recenters.
   :width: 100%

   The tracked view's bindings at a glance.

.. figure:: ../_static/camera-viz-controls.png
   :alt: televiz XR controller bindings: left controller adjusts surface and shape;
         right controller adjusts depth and placement.
   :width: 100%

   The untracked view's bindings at a glance.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Input
     - Tracked view (binding)
     - Untracked view
   * - Right stick ←/→
     - ``stereo_gap``: the gap between the two eyes' planes. Stereo pictures only.
     - The same; on ``equirect`` it pans the panorama.
   * - Right stick click
     - ``recenter`` (:ref:`televiz-recenter`).
     - Recenter on your view.
   * - ``A``
     - ``lock_mode``: cycles ``world`` → ``head`` → ``gimbal`` → ``lazy``.
     - The same.
   * - ``B``
     - ``mono_stereo``: both eyes see the left image, or each its own.
     - The same.
   * - ``X``
     - ``stabilization``: off and on. Off, the picture no longer turns with the camera.
     - Cycles the shape: ``quad`` → ``cylinder`` → ``equirect``.
   * - ``Y``
     - ``reset``: back to the YAML's values.
     - The same.
   * - Left stick
     - ``size`` (←/→) and ``height`` (↑/↓).
     - Size and height of a ``quad``, arc and height of a ``cylinder``, span of an
       ``equirect``.

A change shows for about 2.5 seconds on a panel in the headset, and in the log or on the
:ref:`status panel <televiz-status-panel>`. Nothing is written back to the YAML.

In the tracked view the layout is the ``bindings`` section. Each line gives one function its
input, and ``none`` takes it away:

.. code-block:: yaml

   bindings:
     recenter: right_thumbstick       # click
     lock_mode: right_primary         # A
     mono_stereo: right_secondary     # B
     reset: left_secondary            # Y
     stabilization: left_primary      # X
     size: left_thumbstick_x
     height: left_thumbstick_y
     stereo_gap: right_thumbstick_x

A button is ``left_`` or ``right_`` followed by ``squeeze``, ``trigger``, ``primary``,
``secondary`` or ``thumbstick``; a stick axis ends in ``thumbstick_x`` or ``thumbstick_y``.

.. note::

   Controllers worn for teleoperation already give their buttons a meaning. In a config for
   such a rig, leave ``bindings`` out, which binds nothing, or set ``hold: left_squeeze`` so
   that every binding acts only while the left grip is held.

In the untracked view, changes apply to every camera at once, and the settings are under
``display.controls``:

.. code-block:: yaml

   display:
     controls:
       enabled: true                      # false disables the bindings
       hud: true                          # false disables the in-headset readout
       shape_switching: true              # keep all three shapes resident for X
       deadzone: 0.2                      # stick rest-position tolerance
       plane_distance_rate_cm_per_s: 2.0  # held-stick ramp rates
       size_rate_m_per_s: 0.5
       offset_rate_m_per_s: 0.5
       angle_rate_deg_per_s: 40.0

:code-file:`cameras/configs/zed.yaml <examples/televiz/cameras/configs/zed.yaml>` shows the
limits of each control.

Stereo plane distance
^^^^^^^^^^^^^^^^^^^^^

A stereo layer draws each eye's image on its own plane. ``stereo_plane_distance_cm`` sets the
gap between them: at zero both eyes share one plane, and widening it pushes the scene back.

.. code-block:: yaml

   display:
     placements:
       zed:
         distance: 1.0                  # how far away the planes are, in meters
         stereo_plane_distance_cm: 5.0  # how far apart they are, in centimeters

The right stick adjusts it in 0.1 cm steps, up to the headset's measured IPD. The status panel
shows the current and a suggested value (for example ``5.0/5.2``). It is separate from the
camera's lens baseline, and has no effect on an equirect sphere.

.. _televiz-recenter:

Recenter
^^^^^^^^

Recentering puts the picture back in front of you: press **space** in the terminal or in the
window, or the controller input bound to ``recenter`` (a click of the right stick).

In the tracked view a recenter also starts the tracker over, which clears drift and a tilted
world: keep the camera still for a moment. After a recenter on the headset itself, recenter
the example too.

.. _televiz-untracked-view:

Display surfaces
----------------

An untracked list shows one surface per camera. The default is a flat plane; wide and
panoramic sources look better on a curved one. Set ``shape`` per camera under
``display.placements.<name>``:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Shape
     - Behavior
   * - ``quad`` (default)
     - Flat plane. All lock modes apply.
   * - ``cylinder``
     - Curved arc facing you: ``cylinder_radius_m`` (default 2.0) sets its distance and
       ``cylinder_angle_deg`` (default 90) its width. All lock modes apply.
   * - ``equirect``
     - Full 360°×180° sphere around you, for equirectangular panoramas. Lock modes don't
       apply.

Curved shapes exist only in XR mode. Surfaces are composited by the OpenXR runtime
(:ref:`OpenXR composition layers <openxr-composition-layers>`); for a flat plane,
``compositor: builtin`` uses the visualization module's compositor instead, which a Jetson
Orin needs (:ref:`Jetson Orin, XR <orin-openxr-composition>`).

Aiming an equirect
^^^^^^^^^^^^^^^^^^

The middle of the texture points where the headset faced when it last recentered. Aim a camera
mounted facing another way with ``equirect_yaw_deg``; positive turns left:

.. code-block:: yaml

   display:
     placements:
       sky:
         shape: equirect
         equirect_yaw_deg: -90.0  # heading the middle of the feed points at

The right stick pans live, its click centers the panorama on your view, and ``Y`` restores the
YAML value.

.. _televiz-cuvslam:

cuVSLAM
-------

``fetch_cuvslam`` installs cuVSLAM
`17.0.1 <https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1>`__: the release's wheel
where it has one for your Python and system (today Python 3.12 on Ubuntu 24.04, x86_64 or a
Jetson Thor), and otherwise its C++ SDK and the source of `cuVSLAM`_ at tag ``v17.0.1``, from
which it builds the Python package. Every download is checked against a SHA-256 and kept in
``~/cuvslam`` (``--prefix`` names another directory). ``--build`` builds where there is a
wheel too, and ``--cuda 12`` or ``--cuda 13`` overrides the CUDA version it takes from CuPy.

cuVSLAM is not part of Isaac Capture and is not distributed with it. It is licensed under the
`NVIDIA Community License <https://github.com/nvidia-isaac/cuVSLAM/blob/v17.0.1/LICENSE>`__,
dated February 25, 2026, which includes a restriction to NVIDIA Platforms; ``--accept-license``
accepts it. This example's Apache-2.0 license does not apply to cuVSLAM. Read
:ref:`televiz-external-materials` before running the script.

.. _televiz-tracker-modes:

Tracker modes
^^^^^^^^^^^^^

``pose.mode`` chooses how cuVSLAM tracks the camera:

- ``slam``, the default: visual odometry with loop closure, which keeps the orientation from
  drifting (within a degree over 15 minutes with the drawn room).
- ``vo``: visual odometry alone. The orientation drifts one to two degrees a minute; a
  recenter puts the picture back in front of you.

.. _camera-cloudxr-runtime:

CloudXR runtime flags
---------------------

In XR mode the example attaches to the running CloudXR runtime, or starts one if none is
serving. Useful flags:

- ``--accept-eula`` — accept the CloudXR EULA non-interactively (first run only).
- ``--cloudxr-device-profile PROFILE`` — ``NV_DEVICE_PROFILE`` (default ``Quest3``).
- ``--no-host-client`` — do not serve CloudXR.js at ``https://<host>:48322/client/``.

When the example starts the runtime it prints the ``/client/`` URL: open it on the headset,
accept the self-signed certificate, and click **CONNECT**. To inspect or stop a running
service::

   python -m isaaccapture.cloudxr.service status
   python -m isaaccapture.cloudxr.service stop

Runtime settings are declared in the config under ``display.cloudxr``, in both config forms.
List only what you want to change:

.. code-block:: yaml

   display:
     cloudxr:
       NV_DEVICE_PROFILE: apple-vision-pro
       NV_ENABLE_POSE_WAIT: null   # null drops a default

They reach a runtime that this run starts, and outrank variables exported in the shell. A
runtime that is already serving keeps its own settings, and the launcher lists the ones that
differ; with ``--no-launch-cloudxr-runtime`` the key is not applied. To confirm what the
runtime resolved, read the settings dump at the top of the newest
``~/.cloudxr/logs/cxr_server.*.log``.

.. _televiz-camera-streaming:

Camera streaming
----------------

The cameras can be captured on a robot and shown on a workstation: a sender on the robot
streams each camera as RTP H.264, and this example shows the streams as an untracked camera
list. :doc:`/references/camera_streaming` describes that split mode, the sender, and how to
deploy and try it.


.. _televiz-configuration:

Configuration
-------------

A single YAML drives the example. In the tracked form every key is shown below with its
default. An unknown key is an error, and a relative path is resolved against the config file's
directory. ``--check`` prints the resolved values, and
:code-dir:`configs/ <examples/televiz/configs>` has a commented YAML per camera.

.. dropdown:: The whole configuration, with its defaults

   .. code-block:: yaml

      display:
        mode: xr                   # xr | window | none
        window_width: 1280         # window mode
        window_height: 720
        window_fov_deg: 70.0       # the window camera's vertical field of view
        cloudxr: {...}             # xr: variables for the CloudXR runtime, by name

      source:
        camera: {...}              # one entry of a cameras: list
        calibration: ""            # stereo calibration YAML, for a camera that
                                   # stores none
        rectify_alpha: 0.0         # for images the example rectifies. 0: zoom in
                                   # until valid pixels fill the frame; 1: keep
                                   # every source pixel; -1: use the rectification
                                   # stored in the calibration file

      pose:
        type: cuvslam              # cuvslam | none (none: display.mode none, or
                                   # a cameras list shown without tracking)
        mode: slam                 # vo: odometry only, smooth but it drifts
                                   # slam: odometry with loop closure
        downsample: 0              # of the pair the tracker reads; the picture
                                   # keeps its resolution. 0: automatic, near
                                   # VGA; 1: off; 2; 4
        sync: false                # slam: loop closure on the tracking thread
        camera: ""                 # in a cameras list: the camera to track

      corrections:
        gravity_align_s: 2.0       # hold the first pose this long and level the
                                   # world from the camera's IMU; 0 skips it, as
                                   # does a camera without an IMU

      placement:
        lock_mode: gimbal          # gimbal | world | lazy | head
        distance: 2.0              # metres from the viewer
        size: null                 # [width, height] in metres; null: the
                                   # camera's field of view at that distance
        offset_x: 0.0              # metres to the right of straight ahead
        offset_y: 0.0              # metres up; both as the camera sees it, and
                                   # in head mode as you do
        look_away_angle_deg: 45.0  # lazy: the picture this far from where you look,
        reposition_distance: 0.5   # or this many metres from where it would be
                                   # seated now (0: the angle alone decides),
        reposition_delay_s: 0.5    # for this long, brings it back
        transition_duration_s: 0.3 # over this long
        stereo_plane_distance_cm: 0.0
                                   # the gap between the two eyes' planes,
                                   # within -10..10 and held at nine tenths of
                                   # the distance between your eyes

      render:
        stereo: true               # false: both eyes show the same image
        composition: openxr        # openxr: the runtime composites the plane
                                   # builtin: the visualization module draws it,
                                   # for a runtime that shows a native quad black
                                   # (the CloudXR runtime on a Jetson Orin)

      viewpoint:
        recenter_on_first_pose: true
        auto_relatch: false        # true: recenter when the headset's origin jumps
        auto_recenter_threshold_m: 0.0
                                   # recenter when the head stays farther than
                                   # this from the anchor; 0: off
        latch: gravity             # gravity: a recenter changes heading and
                                   # position only, so it cannot tilt the world
                                   # 6dof: match the full attitudes
        anchor_eye: left           # the eye placed at the camera's optical
                                   # centre: left | right | midpoint

      bindings:                    # none: no controller input
        hold: none                 # an input that must be held for the others
        recenter: none
        lock_mode: none
        mono_stereo: none
        reset: none
        stabilization: none
        size: none
        height: none
        stereo_gap: none

      controls:
        hud: true                  # show a change on a panel in the headset
        deadzone: 0.2              # a stick this near its centre is at rest
        size_rate_m_per_s: 0.5     # what a stick held all the way changes
        offset_rate_m_per_s: 0.5   # in a second
        plane_distance_rate_cm_per_s: 2.0

      pipeline:
        stats_interval_s: null     # seconds between statistics; --stats replaces it
        max_runtime_s: null        # --max-runtime replaces it
        stop_timeout_s: 5.0        # time the stages get to stop

   A camera that is shown as the picture of its one colour sensor, such as the OAK-D of
   ``oakd.yaml``, needs ``render.stereo: false``, and ``anchor_eye: midpoint`` puts that picture
   between the eyes.

.. _televiz-list-configuration:

A camera list's configuration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In the list form each entry of ``cameras`` becomes its own surface (and, in split mode, its
own RTP port). :code-dir:`cameras/configs/ <examples/televiz/cameras/configs>` has a commented
YAML per source kind. Abbreviated:

.. dropdown:: A camera list, abbreviated

   .. code-block:: yaml

      source: local | rtp
      streaming:
        host: 192.168.1.100         # workstation IP (overridden at deploy time)
      encoder: auto | native | gstreamer

      cameras:
        - name: cam
          enabled: true
          type: v4l2                # v4l2 | oakd | zed | argus | video | synthetic
          width: 2560               # video: optional — defaults to the file's size
          height: 720               # (required when source: rtp)
          fps: 30
          stereo: false             # zed / oakd / argus / video / synthetic — per-eye capture + SBS in XR
          path: clip.mp4            # video only — file to replay, relative to this YAML
          loop: true                # video only — rewind at end of file
          sensor_id: 0              # argus mono only; use sensor_id_left/right for stereo
          sensor_mode: 0            # argus only
          repeat_capture: true      # argus only — use repeat requests when supported
          pair_emit_mode: both      # argus independent stereo only: either | both
          scene: room               # synthetic stereo only, optional — in place of the test pattern,
                                    # draw a scene for a slowly turning pair of eyes: room, or the
                                    # path of an MJCF file, relative to this YAML (Linux with EGL;
                                    # local only: not sent over RTP)
          exposure: auto            # zed only, optional — auto | 0..100; also gain, white_balance
                                    # (auto | 2800..6500), brightness, contrast, saturation,
                                    # sharpness (0..8), gamma (1..9). Absent keys leave the camera
                                    # as the last application set it.
          rtp:
            port: 5000              # left eye when stereo
            port_right: 5001        # required when stereo + source: rtp
            bitrate_mbps: 15
            # gop: 150              # default fps*5
            # gpu_id: 0             # multi-GPU pin

      display:
        mode: xr | window           # default: xr
        window: { width, height }
        xr:
          near_z: 0.05              # default
          far_z: 100.0              # default
          system_wait_seconds: -1   # default; wait forever (0 fails fast)
        clear_color: [r, g, b, a]
        placements:
          cam:
            lock_mode: lazy         # world | head | lazy | gimbal
            distance: 1.5
            offset_x: 0.0
            offset_y: 0.0
            # size: [w_m, h_m]
            # stereo_plane_distance_cm: 0   # gap between the eyes' planes
            # shape: quad           # quad | cylinder | equirect (cylinder/equirect are XR-only)
            # equirect_yaw_deg: 0.0  # equirect: heading the middle of the feed points at
            # compositor: openxr    # openxr (default) | builtin — quads only
            # cylinder_radius_m: 2.0
            # cylinder_angle_deg: 90

.. _televiz-status-panel:

Status panel
------------

In a terminal, a list shown without tracking redraws a snapshot in place:

.. code-block:: text
   :class: code-100col

   televiz_cameras  xr · local · 1 camera
   ────────────────────────────────────────────────────────────────────
     render 58.0 fps (target 72)   missed 0   gpu 2.1 ms

     camera      shape          lock    eyes   size m  height m  planes cm   submit/s
     zed         cylinder       lazy    stereo 1.00    +0.00     5.0/5.2     64.0

     headset IPD 63 mm

     stereo planes: 5.0 cm  ·  suggested: 5.2 cm · IPD: 63 mm

``planes cm`` shows the current and suggested stereo gaps, and ``-`` means a field does not
apply. When stderr is not a terminal, the viewer prints one line every five seconds with the
same numbers.

.. _televiz-statistics:

Statistics
----------

With ``--stats S``, or ``pipeline.stats_interval_s`` in the config, the tracked view prints one
line per stage every ``S`` seconds:

.. code-block:: text
   :class: code-100col

   --- pipeline stats @ monotonic 1205058.7s ---
   camera:synthetic   60.01 Hz  work   0.05 ms (p95   0.06)  wait   0.01 ms  age    0.0 ms (p95    0.1)  n=256
   pose:cuvslam       60.01 Hz  work   0.38 ms (p95   0.48)  wait  16.22 ms  age    0.5 ms (p95    0.6)  n=256

``Hz`` is the steps a stage completed per second, ``work`` the processing time of a step (mean
and 95th percentile), ``wait`` the rest of the step, ``age`` how old the frame is when the
stage is done with it, and ``n`` the number of steps counted. With a display a third line,
``render:quad``, gives the view; its ``age`` is the end-to-end latency.

.. _televiz-troubleshooting:
.. _camera-streaming-troubleshooting:

Troubleshooting
---------------

- **"No module named 'isaaccapture_examples'"**, or **"... the camera package, which is not in
  this environment"** — the environment is not active, or the example is not installed in it.
  Activate it, or rerun step 1 of :ref:`televiz-setup`.
- **"pose.type cuvslam needs the cuvslam Python package"** — run step 2 of
  :ref:`televiz-setup`. If the wheel cannot be installed, rerun that command with ``--build``.
- **"ZedSource requires CuPy + pyzed"** — rerun setup with ``--with-zed``.
- **A source fails asking for CuPy / CUDA**, or **CUDA kernel errors** — check the CUDA
  headers and NVRTC (:ref:`camera-streaming-jetson-cuda` on a Jetson), rerun setup, and test
  from ``examples/televiz/cameras``; expect ``CuPy kernel check passed``:

  .. code-block:: bash

     .venv/bin/python scripts/check_cuda.py

- **Thor: ``CUDA_ERROR_NO_BINARY_FOR_GPU``** — select your JetPack's CUDA 13.x toolkit and
  rerun setup. As a temporary workaround, run with ``CUPY_COMPILE_WITH_PTX=1``.

.. _televiz-headset-after-source-build:

- **"The CloudXR service exited during startup"**, and ``~/.cloudxr/logs/service.log`` ends
  with **"CloudXR SDK missing native/libcloudxr.so"** — Isaac Capture was built by setup from
  the checkout, and that build has no CloudXR runtime. Build the wheel, which has it, for the
  environment's Python (3.12 unless you chose another), and rerun setup with it. This needs
  the prerequisites of :doc:`/development/build_from_source/index` and takes a few minutes:

  .. code-block:: bash

     cmake -B build -DISAAC_TELEOP_PYTHON_VERSION=3.12
     cmake --build build --parallel && cmake --install build
     examples/televiz/televiz.sh setup --wheel install/wheels/isaaccapture-*-cp312-*.whl

  Add the flags of your first setup (``--jetson``, ``--with-zed``, ...). cuVSLAM stays
  installed. A release from the package index has the runtime and needs none of this.

- **The run waits at "waiting for the headset to connect"** — connect a headset as in
  :ref:`connect-xr-headset`. ``--xr-wait S`` gives up after ``S`` seconds, and ``--mode
  window`` needs no headset.
- **The XR session fails to create** — check ``~/.cloudxr/logs/cxr_server.*.log`` and
  ``~/.cloudxr/logs/runtime_worker_stderr.log``. ``XR_ERROR_FORM_FACTOR_UNAVAILABLE`` (-35)
  means the runtime is up and no headset has connected yet.
- **On a Jetson Orin: the plane is black, the runtime exits when the headset connects, or
  there is no video** — set ``render.composition: builtin`` (in a camera list ``compositor:
  builtin`` under the camera's ``display.placements`` entry), and select **H.264** as **Video
  Codec** in the CloudXR web client before you connect; the Quest 3 profile's default is AV1.
  If the client then says Running and shows no image, try **H.265** and reconnect. See
  :ref:`Jetson Orin, XR <orin-openxr-composition>`.
- **"display.mode window needs a desktop session"**, or no window over SSH — ``--mode window``
  needs a local display; run on the machine you are sitting at.
- **"the display is on CUDA device N and the camera stages on device M"** — set
  ``CUDA_VISIBLE_DEVICES`` to the GPU that drives the display.
- **"camera ... delivered nothing within 15 s of starting"** — the camera did not open; its
  own messages are above the error. Check the cable and the port (USB 3 for an OAK-D), the
  udev rule for an OAK-D, and ``--with-zed`` for a ZED.
- **"source.camera: no recording at ..."**, or **"video source: no such file"** — a relative
  ``path`` is resolved against the YAML's directory. The tracked ``replay.yaml`` ships without
  a recording: name your own.
- **"this camera is shown as the picture of its one colour sensor, so render.stereo must be
  false"** — set ``render.stereo: false``, as ``oakd.yaml`` does.
- **"[MuJoCo] OpenGL error 0x502 in or before mjr_makeContext"** — the drawn room can log this
  once at start. The room is still drawn; judge by the rates that follow.
- **"tracking lost"** — the tracker lost the scene, for example with the lens covered. The
  picture stays where it was and turns with the camera again when tracking is back.
- **The world is tilted, or the picture is no longer where the camera looks** — recenter with
  the camera still. With ``pose.mode: vo`` the orientation drifts
  (:ref:`televiz-tracker-modes`).
- **``type: argus`` is unavailable, or capture stalls** — rerun setup on the Jetson with
  ``--with-argus``, confirm the ``sensor_id`` values with ``/usr/sbin/nvargus_nvraw --lps``,
  and see the note on ``nvargus-daemon`` under :ref:`camera-streaming-live-camera`.
- **Split mode renders nothing** — check that the sender is up (``televiz.sh
  service-status``), that ``$STREAMING_HOST`` was the workstation's IP at deploy time, and
  that the UDP ports (default 5000+) aren't firewalled.
- **Not sure which side is slow or stuck?** — run the tracked view with ``--stats 5``
  (:ref:`televiz-statistics`); in a camera list set ``verbose: true`` at the top of the YAML.

How it works
------------

A tracked run is a pipeline of stages, each on its own thread, that hand each other the newest
result: ``camera -> tracker -> view``. An untracked list is run by the camera package's viewer.

.. code-block:: text
   :class: code-100col

   examples/televiz/
   ├── configs/               — one YAML per camera, and an example calibration
   ├── python/isaaccapture_examples/televiz/
   │   ├── app.py             — command line, CloudXR runtime, session, shutdown
   │   ├── fetch_cuvslam.py   — downloads, builds and installs cuVSLAM
   │   ├── pipeline/          — config, stage base, mailboxes, statistics
   │   ├── sources/           — the camera stage and its rectification
   │   ├── stages/            — the tracker stage and the corrections to its pose
   │   └── render/            — the plane, its placement and controls, recenter, the window
   ├── televiz.sh             — setup / loopback / deploy / service-*
   └── cameras/               — the camera package
       ├── configs/           — one YAML per source kind
       └── python/isaaccapture_examples/televiz_cameras/
           ├── viewer.py          — the viewer of an untracked list
           ├── camera_streamer.py — robot-side RTP sender
           ├── sources/           — V4L2 / OAK-D / ZED / Argus / video / synthetic / RTP
           ├── transports/        — RTP sender and receiver
           ├── placements/        — the lock modes
           └── controls/          — controller bindings, shapes, the in-headset panel

- **The camera stage** opens ``source.camera`` through ``build_stereo_camera`` of the camera
  package and rectifies, on the camera's GPU, images that the camera does not.
- **The tracker stage** runs cuVSLAM on the gray pair, downsampled to near VGA. The picture
  keeps its resolution.
- **The view stage** joins each image to the pose of the same timestamp and places one flat
  plane: a native OpenXR quad layer on a ``VizSession`` in the headset, drawn by the example in
  the window.
- **The viewer** adds one layer per enabled camera to a ``VizSession`` and submits each frame
  to it. Placement is application policy: the visualization module renders a layer at
  whatever pose the application sets.

Sharing the XR session with TeleopSession
-----------------------------------------

Only one OpenXR session is allowed per process, so when this example runs alongside
teleoperation the ``VizSession`` owns the session and hands its handles to ``TeleopSession``:

.. code-block:: python

   cfg.required_extensions = DeviceIOSession.get_required_extensions(trackers)
   viz_session = viz.VizSession.create(cfg)

   config = TeleopSessionConfig(
       app_name="MyApp",
       pipeline=pipeline,
       oxr_handles=OpenXRSessionHandles(*viz_session.get_oxr_handles()),
   )

See the *Sharing the XR session* section of :doc:`/development/visualization` for the full
pattern, and :doc:`/teleop/teleop_session` for the ``TeleopSession`` side.

Tests
-----

:code-dir:`tests/python/examples/televiz <tests/python/examples/televiz>` runs without a GPU, a
camera, or a headset. After a :doc:`source build by hand </development/build_from_source/index>`,
which leaves the ``build`` directory that setup's own build does not:

.. code-block:: bash

   ctest --test-dir build -L televiz --output-on-failure

.. _televiz-external-materials:

External materials
------------------

The cuVSLAM script and the ZED SDK's ``get_python_api.py`` retrieve software from their own
projects. Each keeps its own license; the Apache-2.0 license of Isaac Capture does not apply to
it.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external
materials. Those retrieved materials are not distributed with this software and are governed
solely by separate terms, conditions and licenses. You are solely responsible for finding,
reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the
security, integrity and suitability of any retrieved materials for your specific use case. This
software is provided "AS IS", without warranty of any kind. The author makes no representations or
warranties regarding any retrieved materials, and assumes no liability for any losses, damages,
liabilities or legal consequences from your use or inability to use this software or any retrieved
materials. Use this software and the retrieved materials at your own risk.

Next steps
----------

- :ref:`Connect a camera <televiz-cameras>`, or replay
  :ref:`your own recording <recorded-camera-streaming>`.
- :ref:`Change what the controllers do <televiz-controls>`, or bind nothing beside a teleop
  stack.
- :ref:`Show several cameras at once <televiz-untracked-view>`, or
  :ref:`stream them from a robot <split-mode>`.
- :ref:`Share the XR session with teleoperation <sharing-the-xr-session>` and map inputs with
  the :doc:`retargeting interface </references/retargeting/index>`.
- Control a physical SO-101 and record demonstrations with
  :doc:`LeRobot </integrations/lerobot/data_collection_real>`.
- Teleoperate a simulated SO-101 and record demonstrations with
  :doc:`Isaac Lab </integrations/lerobot/data_collection_sim>`.
- Read about the compositor underneath in :doc:`/development/visualization`.

.. _cuVSLAM: https://github.com/nvidia-isaac/cuVSLAM
