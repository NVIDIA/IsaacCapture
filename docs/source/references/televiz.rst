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

.. contents:: On this page
   :local:
   :depth: 2

.. _televiz-what-runs:

What runs with what
-------------------

One command runs every config. Which view a config gets follows from its camera:

.. list-table::
   :header-rows: 1
   :widths: 30 14 14 42

   * - Camera
     - Tracked
     - Untracked
     - Notes
   * - ZED, both eyes
     - yes
     - yes
     - Needs the ZED SDK, which also gives the calibration and the IMU.
   * - OAK-D, stereo pair
     - yes
     - yes
     - With the colour camera's picture on the models ending in 97; see :ref:`televiz-cameras`.
   * - A drawn room
     - yes
     - yes
     - No hardware: the :ref:`first run <televiz-first-run>`.
   * - A side-by-side stereo recording
     - yes
     - yes
     - Tracked with a calibration file, in this example's own config form.
   * - ZED or OAK-D, one eye
     - no
     - yes
     -
   * - USB / UVC camera (``v4l2``)
     - no
     - yes
     -
   * - Jetson camera (``argus``)
     - no
     - yes
     - On a Jetson only.
   * - A camera streamed from a robot (RTP)
     - no
     - yes
     - The sender runs on the robot, the viewer on an x86_64 workstation.
   * - A test pattern
     - no
     - yes
     -

A list of several cameras is always untracked. :ref:`televiz-camera-lists` gives the exact rule,
and ``pose: {type: none}`` shows any config untracked.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * -
     - Tracked view
     - Untracked view
   * - Cameras in one run
     - One
     - Several
   * - Surface
     - A flat plane
     - A flat plane, a cylinder, or an equirect sphere
   * - Tracker
     - cuVSLAM, installed separately
     - None
   * - Controllers
     - :ref:`Recenter, lock mode, stabilization, size, stereo gap <televiz-controls>`
     - :ref:`Lock mode, shape, size, stereo gap <camera-streaming-controls>`
   * - Status
     - ``--stats`` and the log
     - A :ref:`status panel <televiz-status-panel>` in the terminal
   * - Without a display (``--mode none``)
     - Yes
     - No
   * - Runs on
     - x86_64, Jetson Orin, Jetson Thor
     - The same
   * - In a headset on a Jetson Orin
     - Needs ``render.composition: builtin``
     - Needs ``compositor: builtin`` on every camera; flat planes only

Requirements
------------

- Ubuntu 22.04 or 24.04 on x86_64 with an NVIDIA GPU and the CUDA Toolkit 12 or 13; see the
  :doc:`system requirements </references/requirements>`. Or a Jetson: an Orin with JetPack 6,
  or a Thor with JetPack 7; see :ref:`televiz-jetson`.
- **CUDA development components:** the runtime, NVRTC and the headers of your toolkit, which
  the image kernels are compiled with. On a Jetson see :ref:`camera-streaming-jetson-cuda`.
- Where setup builds Isaac Capture from this checkout, the tools for a source build: git, a C++
  compiler, CMake 3.24 or newer, and make (``sudo apt install git build-essential cmake``; the
  ``cmake`` of Ubuntu 22.04 is too old), plus the prerequisites listed in
  :doc:`/development/build_from_source/index`. They include what the visualization module is
  built from, the Vulkan headers among them (``sudo apt install libvulkan-dev``). Setup offers
  to install what is missing.
- **Camera — optional:** any camera from :ref:`televiz-what-runs`. ``configs/synthetic.yaml``
  draws one, so the first run needs none. A Jetson camera (``argus``) needs a Jetson image with
  libargus, CUDA, EGL and the Jetson Multimedia API headers, and setup run with ``--with-argus``.
- For the headset view, an XR headset to connect as the CloudXR client — follow the
  :doc:`quick start </teleop/quick_start>` step :ref:`connect-xr-headset`. The example launches
  the CloudXR runtime itself. No headset handy? ``--mode window`` shows the view in a desktop
  window instead.
- **XR controllers — optional:** for adjusting the view.
- **CloudXR setup:** see Quick Start for :ref:`first-launch requirements <run-cloudxr-server>`
  and :ref:`firewall configuration <whitelist-firewall-ports>`.


.. _televiz-setup:

Setup
-----

Run every command from the repository root.

1. **The example.** One script builds its environment, in ``examples/televiz/cameras/.venv``.
   Activate that environment in every terminal you run from:

   .. code-block:: bash

      examples/televiz/cameras/cameras.sh setup
      source examples/televiz/cameras/.venv/bin/activate

   It installs ``isaaccapture[cloudxr]``, the example with its camera package, and CuPy for
   your CUDA Toolkit, and it names the system packages it needs before it installs any.
   ``isaaccapture`` is a release of this checkout's series from the package index; while there
   is none, setup asks before it builds Isaac Capture from the checkout instead.
   :ref:`Setup on the cameras page <televiz-cameras-setup>` says where it takes
   ``isaaccapture`` from and lists its flags, among them ``--with-zed`` for a ZED,
   ``--with-rtp`` for cameras streamed from a robot, and ``--wheel`` or
   ``--build-from-source`` for Isaac Capture built from this checkout.

2. **cuVSLAM.** It is not part of Isaac Capture, and only a tracked picture needs it: without
   it the example shows :ref:`camera lists <televiz-camera-lists>` untracked. Read
   :ref:`televiz-cuvslam` first, which says what this command does and under which license:

   .. code-block:: bash

      python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license

3. **Check the install.** Run the :ref:`first run <televiz-first-run>` below, which needs
   no camera and no headset.

4. **Your camera.** A ZED needs its SDK's Python API and an OAK-D a udev rule; see
   :ref:`televiz-cameras`.

.. _televiz-jetson:

On a Jetson
^^^^^^^^^^^

The steps are the same on a Jetson Orin with JetPack 6 and on a Jetson Thor with JetPack 7. Add
``--jetson`` to the setup command, which then checks the board's CUDA libraries
(:ref:`camera-streaming-jetson-cuda`):

.. code-block:: bash

   examples/televiz/cameras/cameras.sh setup --jetson
   source examples/televiz/cameras/.venv/bin/activate
   python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license

- The second command takes cuVSLAM's files for the board. The 17.0.1 release has one SDK for
  an Orin, for CUDA 12 on Ubuntu 22.04, and one for a Thor, for CUDA 13 on Ubuntu 24.04. The
  command reads which board it is on from ``/proc/device-tree/model`` (``--target orin`` or
  ``--target thor`` names it where that file does not) and builds cuVSLAM's Python package on
  the board, in about a minute on an Orin. For another combination, such as an Orin with
  JetPack 7, the release has no SDK, and the command says so.
  :ref:`Camera lists <televiz-camera-lists>` are shown untracked there.
- **In the headset**, the CloudXR runtime on an Orin needs ``render.composition: builtin`` and
  H.264; see :ref:`televiz-troubleshooting`. The example does not start a tracked headset run
  on an Orin without that setting, and says so.

On a Jetson AGX Orin with JetPack 6.2 and on a Jetson AGX Thor with JetPack 7.2.1, whose CUDA
13.2 runs the files cuVSLAM built for CUDA 13.0, these were run: the setup, ``--check``, and the
run without a display. A headset session and the window were not run on either board.

.. _televiz-setup-own-environment:

Into an environment of your own
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To run the example from an environment you already have, such as the ``.venv`` of a source
build, install its parts yourself in place of step 1, then go on with step 2:

.. dropdown:: Into an environment of your own: details

   a. **Isaac Capture.** Build it from source with the visualization module (``BUILD_VIZ``, on when
      Vulkan and the CUDA Toolkit are detected) and install its wheel into ``.venv``, following
      :doc:`/development/build_from_source/index` through
      :ref:`step 4 <build-from-source-install-package>`. The configure step prints
      ``-- BUILD_VIZ: ON`` when the module will be built, and the example needs it. If the line
      says ``OFF``, it also names which of Vulkan and the CUDA Toolkit was not found. Activate
      that environment in every terminal you install or run from:

      .. code-block:: bash

         source .venv/bin/activate

   b. **The example.** Run both commands, whatever your camera, and the camera package first:
      every camera is opened by its code, ``televiz`` requires it, and it is on no package index.
      The ``oakd`` extra adds depthai for an OAK-D and does no harm without one. A ZED needs no
      extra here: its Python API comes from the ZED SDK, in step 4 of :ref:`televiz-setup`.
      ``--no-sources`` keeps the wheel installed
      (:ref:`why <build-from-source-editable-examples>`):

      .. code-block:: bash

         uv pip install -e "./examples/televiz/cameras[oakd]" --no-sources
         uv pip install -e ./examples/televiz --no-sources

   c. **CuPy for CUDA 13.** Only on a machine with the CUDA 13 Toolkit: the steps above install CuPy
      for CUDA 12, so swap it, and again whenever you reinstall the wheel, the camera package or
      ``televiz``:

      .. code-block:: bash

         uv pip uninstall cupy-cuda12x
         uv pip install --reinstall-package cupy-cuda13x cupy-cuda13x

Command overview
----------------

One command runs the example. ``CONFIG`` is a YAML path, such as
``examples/televiz/configs/synthetic.yaml``:

.. code-block:: bash

   python -m isaaccapture_examples.televiz CONFIG [OPTIONS]

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Effect
   * - ``--mode xr|window|none``
     - Replace ``display.mode`` from the config; see :ref:`televiz-display-modes`.
   * - ``--check``
     - Resolve the config and print it and the pipeline, without starting anything. Needs no
       camera and no headset. It checks the config; that cuVSLAM and the camera's SDK are
       installed shows in the first run.
   * - ``--stats S``
     - Print each stage's rate and latency every ``S`` seconds; see
       :ref:`televiz-statistics`.
   * - ``--max-runtime S``
     - Stop the run after ``S`` seconds.
   * - ``--verbose``
     - Turn on debug logging.
   * - ``--xr-wait S``
     - In the headset mode, give up after ``S`` seconds without a headset. The default waits until
       one connects; ``0`` fails at once.
   * - ``--accept-eula``
     - Accept the CloudXR EULA non-interactively (first launch only).
   * - ``--no-launch-cloudxr-runtime``
     - Use the OpenXR runtime already configured in the process instead of attaching to or
       starting the CloudXR runtime.

``--help`` lists the CloudXR launcher's other options, such as ``--cloudxr-device-profile`` and
``--no-host-client``. ``Ctrl+C`` stops the run.

The camera script
^^^^^^^^^^^^^^^^^

After setup, run the following commands from ``examples/televiz/cameras``. ``CONFIG`` is a YAML
path, such as ``configs/replay.yaml``:

.. dropdown:: The camera script: details

   .. list-table::
      :header-rows: 1
      :widths: 45 55

      * - Command
        - Purpose
      * - ``./cameras.sh run CONFIG [FLAGS]``
        - Run ``televiz`` from the example's environment; flags after ``CONFIG`` are forwarded to
          ``python -m isaaccapture_examples.televiz``.
      * - ``./cameras.sh loopback CONFIG``
        - Run a local sender and receiver to test RTP. Requires ``setup --with-rtp``.
      * - ``./cameras.sh deploy CONFIG [DEPLOY_FLAGS]``
        - Install the sender on a remote Jetson and start its systemd user service.
      * - ``./cameras.sh service-status``
        - Inspect the remote camera-streamer service.
      * - ``./cameras.sh service-logs``
        - Follow the remote camera-streamer logs.
      * - ``./cameras.sh service-restart``
        - Restart the remote camera-streamer service.

   ``deploy`` and ``service-*`` use the SSH credentials described in :ref:`split-mode`.
   The ``service-*`` commands manage the robot's RTP sender; CloudXR has separate
   :ref:`service commands <camera-cloudxr-runtime>`.

   Run ``.venv/bin/python -m isaaccapture_examples.televiz --help`` for the flags of ``televiz``
   and of the CloudXR launcher. A list shown without tracking is run by the camera package's
   viewer, which takes the display and CloudXR flags named on this page;
   :ref:`televiz-camera-lists` says what the others do there.

.. _televiz-first-run:

First run — a drawn room, no camera required
--------------------------------------------

:code-file:`configs/synthetic.yaml <examples/televiz/configs/synthetic.yaml>` names no hardware:
the camera package draws the camera, a pair of eyes that turns slowly in a furnished room (``scene:
room`` under :ref:`camera-streaming-sources`), and the tracker follows it. The run checks the
install, the tracker, and the display.

Start without a display. This needs no headset and opens no window:

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/synthetic.yaml \
       --mode none --max-runtime 10 --stats 5

**You should see** both stages come up and then their rates, both about 60 Hz:

.. code-block:: text
   :class: code-100col

   starting pipeline: camera:synthetic -> pose:cuvslam
   camera:synthetic: 1280x720 rectified by the camera, 1280x720 out, fx=800.0 baseline=0.0630 m
   pose:cuvslam tracks a 2x downsampled pair: 1280x720 -> 640x360
   --- pipeline stats @ monotonic 1205058.7s ---
   camera:synthetic   60.01 Hz  work   0.05 ms (p95   0.06)  wait   0.01 ms  age    0.0 ms (p95    0.1)  n=256
   pose:cuvslam       60.01 Hz  work   0.38 ms (p95   0.48)  wait  16.22 ms  age    0.5 ms (p95    0.6)  n=256

Then run it in the headset, which is the default mode:

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/synthetic.yaml

The example attaches to the running CloudXR runtime, or starts one if none is serving (accept the
EULA on first launch, or pass ``--accept-eula``), and waits for the headset. Connect the headset
as in :ref:`connect-xr-headset`.

**You should see** an image plane 2 m in front of you. After two seconds it starts to swing left
and right, nodding a little, as the drawn camera turns. The log warns that the camera is assumed
level at start; the drawn camera has no IMU, and it is level.

.. _recorded-camera-streaming:

First run without tracking — a recording
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The recorded-camera source (``type: video``) replays a video file through exactly the same
source → layer → compositor path a live camera uses. It is the supported way to stream recorded
camera data, it needs no extra setup, and it is the quickest end-to-end check. A test clip ships
with the repo, and :code-file:`configs/replay.yaml <examples/televiz/cameras/configs/replay.yaml>`
already points at it. Fetch the clip with Git LFS if your checkout contains only its pointer:

.. code-block:: bash

   git lfs pull --include="examples/televiz/cameras/test_data/recording.mp4"

Replay decodes with OpenCV, which setup installs. From the repository root:

.. code-block:: bash

   cd examples/televiz/cameras
   ./cameras.sh run configs/replay.yaml                 # XR headset (default)
   ./cameras.sh run configs/replay.yaml --mode window   # desktop window instead

In XR mode the viewer first brings up the CloudXR runtime (accept the EULA on first launch, or
pass ``--accept-eula``). Open the printed client URL in your headset browser, accept the host's
certificate, and click **Connect**, following :ref:`connect-xr-headset`. On Jetson Orin, select
**H.264** in the client's **Video Codec** setting before connecting.

**You should see** the terminal report the source coming up, followed by a live status panel
headed with the display mode, source, and camera count::

   [video] opening...
   [video] connected
   [video] streaming
   televiz_cameras  xr · local · 1 camera

and the clip looping on a plane in the headset once it connects — or in a desktop window
(``window · local · 1 camera``) with the ``--mode window`` override, which starts no runtime.

First-session checklist
^^^^^^^^^^^^^^^^^^^^^^^

In the headset, with the drawn room (``configs/synthetic.yaml``, the tracked view):

- **The plane follows the camera:** it swings left and right as the drawn camera turns.
- **Head movement:** turn your head; the plane stays where it is.
- **Leaning:** lean or step sideways; the plane follows you, with no parallax. The
  stabilization is rotation only.
- **Recenter:** press space in the terminal, or click the right controller's stick; the plane
  comes back in front of you.
- **Controllers:** push the left stick to resize the plane; :ref:`televiz-controls` lists the
  rest.

.. _camera-streaming-first-session:

With the recording (``cameras/configs/replay.yaml``, the untracked view):

- **Playback:** one plane is visible and the clip loops.
- **Head movement:** small turns and leaning change your viewpoint; the plane stays anchored.
- **Lazy recentering:** look more than 45° away for about a second; the plane moves smoothly
  back in front of you.
- **Image quality:** no freezing, flicker, torn regions, or unexpected colors while still or
  moving. This mono clip should show the same source image in both eyes.
- **Controllers, if available:** right-stick click recenters; ``A`` changes lock mode;
  ``Y`` restores the config.

With either:

- **Restart:** press ``Ctrl+C``, rerun, and reconnect if needed.

In window mode, check playback, image quality, and restart. If a check fails, see
:ref:`televiz-troubleshooting`.


Replaying your own recording
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Point ``path`` at any file OpenCV's FFmpeg backend reads — mp4 / mkv / webm carrying H.264,
HEVC, AV1, and so on. The file is probed once at startup for its size and frame rate (a missing
or absurd rate falls back to 30 fps); a missing or unreadable file is a configuration error and
fails immediately instead of retrying like a camera would. A complete config:

.. dropdown:: Replaying your own recording: details

   .. code-block:: yaml

      source: local

      cameras:
        - name: replay
          enabled: true
          type: video
          path: ../test_data/recording.mp4   # required; relative to this YAML's directory
          loop: true                         # false = hold the last frame at end of file
          fps: 0                             # 0 = the file's native rate
          stereo: false                      # true = split a side-by-side recording into eyes
          # width/height default to the file's native size (per eye when stereo)

      display:
        mode: xr                             # or: window
        placements:
          replay: { lock_mode: lazy, distance: 1.5 }

   With ``source: rtp``, ``width``, ``height``, and ``fps`` become required — the sender paces its
   encode loop at ``fps`` and the receiver sizes its decoder from the config — and ``stereo`` is
   rejected, since the sender needs per-eye streams. A mono recording is otherwise a fine capture
   side for :ref:`split mode <split-mode>` and for ``loopback``, which exercises the whole
   encode → UDP → decode path with no camera attached.

More about setup
----------------

.. _televiz-cameras-setup:

The setup script and its flags
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Clone the repository if you haven't already (quick start step :ref:`check-out-code-base`), then
run the example's one-time setup:

.. dropdown:: The setup script and its flags: details

   .. code-block:: bash

      examples/televiz/cameras/cameras.sh setup
      source examples/televiz/cameras/.venv/bin/activate

   On Jetson, add ``--jetson``. If CUDA components are missing, see
   :ref:`camera-streaming-jetson-cuda` below.

   There is no need to install the ``isaaccapture`` pip package yourself. ``setup`` builds the
   example's own environment: ``isaaccapture[cloudxr]`` — the ``cloudxr`` extra is not optional here,
   since XR is the default display mode and the viewer launches the runtime itself — plus every
   other Python dependency, into an isolated ``.venv/`` via ``uv`` (no ``--system-site-packages``).
   For ``isaaccapture`` it resolves a release matching the checkout's major/minor version, falling
   back to a release candidate and then, after asking, to a source build of the surrounding
   checkout (see :code-file:`scripts/_install_deps.sh
   <examples/televiz/cameras/scripts/_install_deps.sh>`; ``--wheel`` and ``--build-from-source`` override
   the choice). It also installs the example there as two editable packages, the camera package
   and ``televiz`` itself, which is what ``python -m isaaccapture_examples.televiz`` runs. cuVSLAM,
   which a tracked picture needs, is a step of its own: :ref:`televiz-setup`. When required system packages are
   missing, it prints the exact ``apt-get`` line to approve — declining, or a non-interactive run,
   aborts. When a source build is selected, this includes the visualization module's development
   headers and build tools; setup offers to install them before starting the build.

   Setup selects CuPy for the toolkit at ``CUDA_PATH``, if set. Otherwise it takes the first CUDA
   12 or 13 toolkit among those of each ``nvcc`` on ``PATH`` and ``/usr/local/cuda``: first one
   with a version file (``version.json``, ``version.txt``, or a ``cuda-X.Y`` directory), then one
   whose ``nvcc --version`` it can read and whose ``include/`` holds the CUDA headers, such as the
   distro ``nvidia-cuda-toolkit`` at ``/usr``. CuPy finds the headers of that second kind only
   through ``CUDA_PATH``, so setup records it in the venv, and ``televiz``,
   ``camera_streamer.py`` and ``scripts/check_cuda.py`` set it unless ``CUDA_PATH`` or
   ``CUDA_HOME`` already is. Setup checks the loaded NVRTC version and executes a GPU kernel
   before reporting success.

   By default ``setup`` provisions the direct-mode path — USB / UVC and OAK-D camera support. Split
   mode (RTP), Jetson Argus, and ZED support are opt-in because they need additional native
   dependencies or vendor SDKs. Flags trim or extend that:

   .. list-table::
      :header-rows: 1
      :widths: 22 78

      * - Flag
        - Effect
      * - ``--no-v4l2``
        - Skip the check of OpenCV's V4L2 backend, which USB / UVC webcams are read with. OpenCV
          itself comes with the viewer; only a ``--sender-only`` setup leaves it out with this
          flag.
      * - ``--no-oakd``
        - Skip OAK-D support (``depthai``).
      * - ``--with-rtp``
        - Also install the split-mode dependencies: the GStreamer system packages, PyGObject, and the
          native NVENC/NVDEC codec build. Required for ``loopback`` and for any config with
          ``source: rtp``; implied by ``--sender-only``. Direct mode does not need it.
      * - ``--with-argus``
        - Build the optional Jetson Argus native source (``type: argus``). Requires libargus, CUDA,
          EGL, and Jetson Multimedia API headers on the machine.
      * - ``--with-zed``
        - Also build + install the ZED SDK's Python API (``pyzed``). Requires the ZED SDK on the
          machine (default ``/usr/local/zed``; override with ``--zed-sdk PATH``).
      * - ``--sender-only``
        - Split mode only — robot-side install of just the sender's dependencies, without
          ``isaaccapture`` and ``televiz``.
      * - ``--jetson``
        - Enable Jetson CUDA library discovery for direct or split mode. With RTP enabled, also
          check for the matching NVRTC package.
      * - ``--venv PATH``
        - Use ``PATH`` for the environment and link the example's ``.venv`` to it; see
          :ref:`camera-streaming-external-venv`.
      * - ``--wheel PATH``
        - Install a locally built ``isaaccapture`` wheel instead of resolving one from the index — for
          developing Isaac Capture itself.
      * - ``--python VERSION``
        - Python for the venv that ``setup`` creates (default 3.12). An existing ``.venv`` keeps its
          Python.
      * - ``--build-from-source``
        - Skip the package index and build ``isaaccapture`` from the surrounding checkout without
          confirming the build choice — a full C++ / CUDA / Vulkan build (see
          :doc:`/development/build_from_source/index`). Missing system packages still require approval.

   For example, to use a wheel built from this checkout, run from the repository root. Name one
   wheel: ``install/wheels/`` keeps earlier builds, and ``--wheel`` takes a single path. ``X.Y`` is as
   in :ref:`step 4 of Build from source <build-from-source-install-package>`, and both the wheel's
   ``cp`` tag and ``--python`` must match the build's ``ISAAC_TELEOP_PYTHON_VERSION`` (3.11 by
   default):

   .. code-block:: bash

      examples/televiz/cameras/cameras.sh setup --python 3.11 \
          --wheel install/wheels/isaaccapture-X.Y+local-cp311-cp311-linux_x86_64.whl

.. _camera-streaming-external-venv:

Using an external virtual environment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. dropdown:: Using an external virtual environment: details

   To reuse a Python 3.12 environment, run from the repository root:

   .. code-block:: bash

      examples/televiz/cameras/cameras.sh setup --venv /absolute/path/to/venv

   Setup installs dependencies there and links ``examples/televiz/cameras/.venv`` to it. Move an existing
   ``.venv`` directory aside first. The wrapper uses ``.venv/bin/python`` regardless of the active
   shell environment; activation is optional. Add ``--jetson`` on Jetson.


.. _camera-streaming-jetson-cuda:

Jetson CUDA prerequisites
^^^^^^^^^^^^^^^^^^^^^^^^^

.. dropdown:: Jetson CUDA prerequisites: details

   CuPy compiles GPU kernels at runtime using NVRTC and CUDA headers
   (`CuPy requirements <https://docs.cupy.dev/en/stable/install.html#cupy-always-raises-nvrtc-error-compilation-6>`__).
   **If these components are already installed, skip this step.**

   On JetPack 7.2.1 / CUDA 13.2, the `JetPack CUDA development package
   <https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/latest/setup_jetpack.html#install-specific-jetpack-components>`__
   provides them. With the matching NVIDIA repositories configured:

   .. code-block:: bash

      sudo apt update
      sudo apt install nvidia-cuda-dev

   Use the CUDA toolkit matching your JetPack. ``--jetson`` configures library discovery. A separate ``nvcc`` compiler is needed for CUDA source builds, such as the native
   RTP codec, rather than ordinary CuPy kernel execution.


.. _camera-streaming-oakd-usb:

OAK-D USB permissions
^^^^^^^^^^^^^^^^^^^^^

.. dropdown:: OAK-D USB permissions: details

   OAK-D cameras need the Luxonis udev rule. Without it, ``depthai`` reports
   ``Insufficient permissions to communicate with X_LINK_UNBOOTED device`` and cannot find the
   camera. ``setup`` offers to install the rule when an OAK-D is attached and no rule covers it;
   declining that optional step does not abort setup. To install it manually:

   .. code-block:: bash

      echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
      sudo udevadm control --reload-rules && sudo udevadm trigger

   Then unplug and reconnect the camera.

.. _televiz-cameras:

Running with a real camera
--------------------------

The tracker needs both eyes of one capture and a stereo calibration. Each camera has a config in
:code-dir:`configs/ <examples/televiz/configs>` to start from:

.. list-table::
   :header-rows: 1
   :widths: 28 16 56

   * - Camera
     - Config
     - Notes
   * - A ZED stereo camera on USB
     - ``zed.yaml``
     - Needs the ZED SDK, which also gives the calibration and the IMU.
   * - An OAK-D on USB 3
     - ``oakd.yaml``
     - A model ending in 97, whose colour camera is frame-synced with the stereo pair. The tracker
       runs on the mono pair; the picture is the colour camera's, mono, at 45 fps.
   * - A side-by-side stereo recording
     - ``replay.yaml``
     - No recording is shipped: name your own, with its calibration file.
   * - None: a drawn room
     - ``synthetic.yaml``
     - The :ref:`first run <televiz-first-run>`.

Attach the camera to the machine that runs the example and name its config:

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/zed.yaml

In the headset mode the camera and the tracker start once the headset has connected. To check a
camera before putting the headset on, run its config once without a display, as in the
:ref:`first run <televiz-first-run>`: ``--mode none --max-runtime 10 --stats 5``.

**You should see** an image plane 2 m in front of you, its orientation locked to the camera. Turn
your head and it stays put in the world; rotate the camera and the plane rotates with it. With an
IMU, the log first asks you to hold the camera still for two seconds while it measures gravity,
so that the world is level whatever the camera's tilt at start. The headset says ``starting: keep
the camera still`` meanwhile, and the picture appears with the first tracked pose.

A camera that stops delivering ends the run with an error: three seconds without an image, or
fifteen at start. When the tracker loses tracking, the picture stays where it is and goes on
showing the camera's image; the headset says ``tracking lost`` meanwhile, and the log says when it
is lost and when it is back.

ZED
^^^

Install the ZED SDK on the machine, then its Python API into the environment: rerun setup with
``--with-zed`` (and ``--zed-sdk PATH`` for an SDK that is not in ``/usr/local/zed``). In an
environment of your own, the SDK's ``get_python_api.py`` downloads the wheel but installs it
with ``pip``, which a uv environment lacks, so from a directory outside this repository:

.. code-block:: bash

   uv pip install requests
   python /usr/local/zed/get_python_api.py
   uv pip install ./pyzed-*.whl

The ZED SDK is not part of Isaac Capture and has its own license; see
:ref:`televiz-external-materials`.

OAK-D
^^^^^

The machine needs the Luxonis udev rule; see :ref:`camera-streaming-oakd-usb`. depthai itself
comes with setup, unless it is run with ``--no-oakd``, and with the ``oakd`` extra in
:ref:`an environment of your own <televiz-setup-own-environment>`.

``oakd.yaml`` tracks the gray stereo pair and shows the colour camera's picture
(``mode: stereo_rgb``). That needs a model whose colour camera is frame-synced with the pair:
the OV9782 sensor, in the OAK-D models whose name ends in 97. With another colour sensor the
example stops and names it. ``mode: stereo`` shows the gray pair and runs on any OAK-D.

A recording
^^^^^^^^^^^

The recording is one video with the left and the right eye of each capture side by side, as
captured (unrectified). In ``replay.yaml``, set ``source.camera.path`` to it and
``source.calibration`` to its calibration file. A config whose recording is missing, or whose
calibration file is missing or incomplete, is refused when it is loaded.

:code-file:`configs/calibrations/calibration_params.yaml
<examples/televiz/configs/calibrations/calibration_params.yaml>` shows the calibration format:
``K1``, ``D1``, ``K2``, ``D2``, ``R`` and ``T`` in OpenCV's conventions, ``T`` in metres, and one
eye's ``image_width`` and ``image_height``. Its values are one camera pair's and serve as an
example only. Two frame-aligned recordings, one per eye, become one with:

.. code-block:: bash

   ffmpeg -i left.mp4 -i right.mp4 -filter_complex hstack sbs.mp4

When a looped recording starts over, tracking starts over with it and the picture returns to where
it was at the start.

The camera entry
^^^^^^^^^^^^^^^^

``source.camera`` is one entry of a ``cameras:`` list, passed on to the camera package as it is,
so the keys described under :ref:`camera-streaming-sources` work here. An entry that does not give both
eyes of one capture is refused: a single camera, a camera received over RTP, a single-view
recording. Those are shown from a camera list, which is next.

.. _televiz-camera-lists:

Camera lists, and cameras that are not tracked
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The example also runs a config in the second form: a ``cameras`` list with its
``display.placements``, as :ref:`televiz-list-configuration` describes it. This is the form
of the ``camera_viz`` example of earlier releases, whose configs run here unchanged, and of
every config in :code-dir:`examples/televiz/cameras/configs/ <examples/televiz/cameras/configs>`:

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/cameras/configs/multi_camera.yaml

A file is in one form or the other, never both: this example's ``source.camera`` and
``placement``, or the list. What runs a list is decided by its cameras:

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - The list holds
     - What you see
   * - One stereo camera that is opened here, stores its calibration and is shown on a flat plane:
       a ZED, an OAK-D in a stereo mode, the drawn room
     - Its picture, tracked and stabilized, as with this example's own form. Without cuVSLAM
       installed it is shown without tracking and the log says so, unless the file asks for
       tracking.
   * - Anything else: several cameras, a single-view camera, a camera received over RTP, a
       cylinder or a panorama
     - The cameras each on a plane of its own, as :ref:`televiz-untracked-view`
       describes: the placements, the controller layout and the status panel of that page.

The tracker's sections (``pose``, ``corrections``, ``viewpoint``, ``bindings``, ``controls``,
``pipeline``) may stand in a list file beside its own keys, and are checked as strictly there:

- ``pose.type: none`` shows the list without tracking, whatever its cameras. The other sections
  may stay in the file.
- Any other tracker section asks for tracking, except ``pipeline``, which is about the run. A
  list that cannot be tracked is then an error that says why, instead of a picture without
  tracking.
- ``pose.camera`` names the camera to track, which for now has to be the only one enabled.

A tracked camera of a list takes what its ``display.placements`` entry and ``display.controls``
give and this example knows (the placement keys of :ref:`televiz-placement` and the stick rates),
and this example's defaults for the rest: with no ``lock_mode`` it is ``gimbal``, and with no
``size`` the picture covers the camera's field of view. Its controllers get the layout of
:ref:`televiz-controls` unless the file has a ``bindings`` section or switches
``display.controls.enabled`` off. A ``controls`` section sets its keys over those of
``display.controls``. What only the viewer reads of ``display`` (``xr``,
``clear_color``, ``app_name``, the shape switch) is not used, and the log names it;
``--xr-wait`` sets the wait for the headset. The list's own keys are checked as the viewer
checks them: a compositor it does not know or a misspelt ``display.controls`` key is an error,
and a misspelt placement key a warning that names the nearest one.

``--check`` says which of the two runs a file, and why. For a list shown without tracking it
checks what the viewer checks before it opens a camera; each camera's own entry is checked when
the viewer opens it.

``--mode none`` and ``--stats`` belong to the tracked pipeline. A list shown without tracking
takes ``--mode xr`` or ``window``. ``--max-runtime``, or the list's ``pipeline.max_runtime_s``,
stops it as Ctrl-C would, counted from the start of the run, the wait for the headset included.
A tracked run counts from the start of its pipeline, once the headset has connected.

.. _camera-streaming-sources:

Every camera type
^^^^^^^^^^^^^^^^^

The source kind is selected by the ``type`` field of each entry in the YAML ``cameras`` list:

.. dropdown:: Every camera type: details

   .. list-table::
      :header-rows: 1
      :widths: 16 84

      * - ``type:``
        - Notes
      * - ``v4l2``
        - USB / UVC cameras — anything ``v4l2-ctl --list-formats-ext`` reports.
      * - ``oakd``
        - OAK-D RGB / LEFT / RIGHT; mono or ``stereo: true``. Stereo ships GRAY8 over USB to halve
          bandwidth and is broadcast to RGBA on the GPU; ``stereo_rgb`` keeps color. The two eyes of
          a capture are matched by device timestamp and published together.
      * - ``zed``
        - ZED 2 / Mini / X One; mono or ``stereo: true`` (per-eye SDK retrieve, zero-copy on the GPU).
      * - ``argus``
        - Jetson libargus cameras through CUDA EGLStream, including GMSL sensors exposed by
          ``nvargus-daemon``. Build setup with ``--with-argus`` first.
      * - ``video``
        - Recorded camera data — video-file replay (anything OpenCV's FFmpeg backend reads). Loops
          by default; ``stereo: true`` splits side-by-side recordings into eyes (viewer only). See
          :ref:`recorded-camera-streaming`.
      * - ``synthetic``
        - Debugging tool — GPU-generated test pattern, no camera or file required. ``stereo: true`` adds
          a ``disparity_px`` offset between the eyes; with it, ``scene: room`` shows a furnished room
          to a slowly turning pair of eyes instead, with real depth. The room is an MJCF scene file
          that ships with the example, drawn by the MuJoCo renderer in ``isaaccapture``. ``scene``
          also takes the path of a scene file of your own: the camera rests at its site named
          ``camera``, looking along the site's -z axis with +y up. Needs Linux and the NVIDIA
          driver's EGL (``libEGL.so.1``). Local only, like the stereo pattern: ``camera_streamer``
          does not send it.

.. _camera-streaming-live-camera:

Cameras for the untracked view
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Attach the camera to the machine that runs the viewer, keep ``source: local`` in the config, and
run with the matching config. First edit its device, resolution, and frame rate to match your
camera. In particular, ``v4l2.yaml`` defaults to a ZED Mini's 2560×720 UVC mode; a regular webcam
needs values it supports (inspect them with ``v4l2-ctl --list-formats-ext``).

``/dev/videoN`` numbering depends on what else is attached, and one camera can expose several
nodes (a RealSense has separate depth, infrared, and color nodes), so check the ``device:`` in
``v4l2.yaml`` or ``realsense.yaml`` before running. List the nodes each camera owns, then
pick the one that offers the configured resolution and frame rate:

.. code-block:: bash

   v4l2-ctl --list-devices
   v4l2-ctl --device=/dev/videoN --list-formats-ext   # repeat for each node of the camera

A node without that resolution fails to open, and the viewer logs
``requested 1920x1080, got 1280x720`` (or similar) every few seconds with ``0.0 submit/s``.
The viewer does not check the frame rate, so confirm it in the ``--list-formats-ext`` output.

.. code-block:: bash

   ./cameras.sh run configs/v4l2.yaml     # or oakd.yaml / zed.yaml / argus_shw5g.yaml

**ZED Mini: UVC or SDK stereo.** In the 2560×720 UVC mode used by ``v4l2.yaml``, the left
and right camera images are packed side by side. The example displays that entire image on one
plane, with the same packed image in both headset eyes. For per-eye stereo, install ZED support
with ``./cameras.sh setup --with-zed`` and use ``configs/zed.yaml`` (``type: zed``,
``stereo: true``), which retrieves a separate image for each eye through the ZED SDK. A list
of one such camera is tracked and stabilized once cuVSLAM is installed
(:ref:`televiz-camera-lists`); add ``pose: {type: none}`` to the file to place it without
tracking.

**You should see** the same startup lines as above with the camera's tag (``[v4l2]``,
``[oakd]``, ``[zed]``, ``[argus]``) and the live feed. Multiple entries in the ``cameras`` list
render as one plane each.

Jetson Argus / GMSL cameras
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Argus support is for Jetson-local capture with minimum camera-to-display latency. It bypasses
``nvarguscamerasrc`` and consumes Argus EGLStreams directly:

.. dropdown:: Jetson Argus / GMSL cameras: details

   .. code-block:: text

      nvargus-daemon -> libargus EGLStream -> CUDA YUV-to-RGBA -> televiz

   Install with the Argus backend enabled on the Jetson:

   .. code-block:: bash

      examples/televiz/cameras/cameras.sh setup --with-argus --jetson

   Use ``nvargus_nvraw`` to confirm the Argus sensor indices before editing the YAML:

   .. code-block:: bash

      /usr/sbin/nvargus_nvraw --lps

   The repository includes :code-file:`configs/argus_shw5g.yaml
   <examples/televiz/cameras/configs/argus_shw5g.yaml>` for a SENSING SHW5G stereo pair on Jetson AGX
   Thor. Its tested settings use independent Argus sessions for sensors ``0`` and ``1``,
   ``repeat_capture: true`` for lower request latency, ``pair_emit_mode: both`` to avoid duplicate
   stereo submits, and ``swap_uv: true`` for the observed SHW5G color layout. Some SENSING driver
   stacks also require running ``nvargus-daemon`` with ``enableCamInfiniteTimeout=1``.

   Other ready-to-edit configs include ``realsense.yaml``, ``synthetic.yaml``,
   ``synthetic_stereo.yaml``, ``synthetic_room.yaml``, ``synthetic_xr_3up.yaml``, and
   ``multi_camera.yaml`` in
   :code-dir:`configs/ <examples/televiz/cameras/configs>`.

.. _televiz-display-modes:

Display modes
-------------

``display.mode`` in the config, or ``--mode`` on the command line, selects where the view goes:

.. list-table::
   :header-rows: 1
   :widths: 12 44 44

   * - Mode
     - Tracked view
     - Untracked view
   * - ``xr``
     - The default. The plane is shown in the headset through the active OpenXR runtime; a
       stereo camera shows each eye its own image.
     - The default. Each camera is its own surface in the headset, and a stereo camera
       (``stereo: true``) shows each eye its own image.
   * - ``window``
     - A desktop window shows the plane from outside, with a floor grid and a marker where the
       headset would be. Left-drag orbits, right-drag pans, scroll zooms, and ``R`` or the
       middle button resets the view. No headset or runtime is needed.
     - A desktop window shows the cameras. No headset or runtime is needed; a stereo camera
       shows its left eye.
   * - ``none``
     - No display. The camera and the tracker run and print their rates.
     - Not available: without a tracker there is nothing to run but the display.

In ``xr`` mode, ``display.cloudxr`` sets variables of the CloudXR runtime that the example
starts, by name, as :ref:`the same key of a camera list <camera-cloudxr-runtime>` does: for example
``cloudxr: {NV_DEVICE_PROFILE: apple-vision-pro}`` under ``display``.
They are written to a file the runtime's launcher reads last, so a variable exported in the
shell cannot override them; ``--cloudxr-env-config`` on the command line still names a file of
its own. A config that has this key, an empty ``cloudxr: {}`` included, also gets
the two defaults of a camera list, no wait for a pose and foveation by the runtime, and so does a
tracked camera of a :ref:`camera list <televiz-camera-lists>`. Without the key the runtime
starts with the environment it is given.
With ``--no-launch-cloudxr-runtime`` nothing is started, and the key is not applied.

.. _televiz-placement:

Placement and lock modes
^^^^^^^^^^^^^^^^^^^^^^^^

Where a picture sits is set with the same keys in both views: in the ``placement`` section for
the tracked view, and per camera under ``display.placements.<name>`` in a camera list. Its
``lock_mode`` says how the picture follows you. In the tracked view the picture also turns with
the camera, in every mode but ``head``:

.. list-table::
   :header-rows: 1
   :widths: 12 44 44

   * - Mode
     - Tracked view
     - Untracked view
   * - ``gimbal``
     - The default. The picture follows your position: turn your head and it stays where it
       is, lean or walk and it comes with you.
     - Follows your position but not your rotation: the surface stays pointed where you first
       looked, walks with you, and turning your head looks around it. The natural mode for
       wide cylinder feeds (a "virtual gimbal").
   * - ``world``
     - The picture stays where it was seated. Lean or walk and you move against it.
     - Placed once in front of you and stays put.
   * - ``lazy``
     - As ``world``, and once the picture is no longer in front of you it glides back there,
       at the camera's tilt: after you look away or walk, and also after the camera turns and
       your head does not. It then sits in front of you and no longer where the camera looks,
       until the next recenter, and turns with the camera from there.
     - The default. World-locked, but re-snaps in front of you when you look away.
   * - ``head``
     - The picture stays in front of your eyes and nothing is stabilized.
     - Follows your head every frame. Head-locked content updates its pose at application
       rate, so it trails fast head motion by roughly a frame — expected for any head-locked
       OpenXR layer; prefer ``lazy`` unless you need a true HUD.

The knobs of ``lazy`` are the same keys in both: "no longer in front of you" is
``look_away_angle_deg`` from where you look, or ``reposition_distance`` from where the picture
would be seated now, for ``reposition_delay_s``; the glide takes ``transition_duration_s``. In
the tracked view, with the default half metre at 2 m, about 14° is enough.

The picture is ``distance`` metres away, 2 by default. With ``size`` left out it covers the
camera's field of view at any distance, so what it shows keeps its true angular size. With
``size: [width, height]`` in metres it is a screen of that size, which looks smaller from
farther away. A recenter seats the picture anew on the camera's axis.

The stabilization can be switched off while the example runs, with the controller input bound to
``stabilization`` (:ref:`televiz-controls`). The picture then no longer turns with the camera: it
is placed from your head alone, in the same four lock modes, as a camera list's is. The
tracker keeps running, and a frame is still shown once it has its pose. Switched back on, the
view recenters, so the picture is in front of you again.

.. _televiz-untracked-view:

Several cameras, and curved surfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A ``cameras`` list that is not tracked is shown one surface per camera, aspect-fit, each placed
in front of you. This is the view of several cameras at once, of single-view cameras, of
panoramas, and of cameras streamed from a robot.


Display surfaces
^^^^^^^^^^^^^^^^

By default each camera renders on a flat plane, which suits normal-FOV feeds. Wide-FOV and
panoramic sources look better on a curved surface: set ``shape`` per camera under
``display.placements.<name>``:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Shape
     - Behavior
   * - ``quad`` (default)
     - Flat plane. All lock modes apply.
   * - ``cylinder``
     - Curved arc facing the operator, so the image stays at a constant viewing distance edge
       to edge. ``cylinder_radius_m`` (default 2.0) sets that distance, ``cylinder_angle_deg``
       (default 90) the arc width. All lock modes apply (``head`` = gaze-tracking curved
       visor).
   * - ``equirect``
     - Full 360°×180° sphere around the operator, for equirectangular panorama / VR-video
       sources. The middle of the texture points along ``equirect_yaw_deg`` (0 = the
       direction the headset last recentered on, positive to the left), which is how a camera
       mounted facing another way gets aimed. Lock modes don't apply — the sphere is centred
       on the operator and follows them everywhere.

Curved shapes exist only in XR mode — the viewer exits with an error in window mode. Stereo
sources render per-eye textures on the same surface, and ``stereo_baseline_mm`` adds a per-eye
pose shift (no effect on the equirect sphere at its default infinite radius).

Surfaces are composited by the OpenXR runtime, which keeps them sharp under head motion and lets
CloudXR stream them efficiently (see
:ref:`OpenXR composition layers <openxr-composition-layers>`). For flat planes only,
``compositor: builtin`` opts a camera back into the visualization module's built-in compositor.
On Jetson Orin (CloudXR experimental runtime), set ``compositor: builtin`` so the plane is not
left black; see Troubleshooting below. On the module's own API the same switch is
``openxr_composition = False`` (see :ref:`Jetson Orin, XR <orin-openxr-composition>`). The
earlier value ``televiz`` is still accepted.

Aiming an equirect
~~~~~~~~~~~~~~~~~~

The middle of the texture maps to the sphere pose's **−z** direction and the middle row to
its horizon. With no rotation, that is the reference space's forward direction — where the
headset faced when it last recentered. Aim a camera mounted facing another way with:

.. dropdown:: Aiming an equirect: details

   .. code-block:: yaml

      display:
        placements:
          sky:
            shape: equirect
            equirect_yaw_deg: -90.0  # heading the middle of the feed points at

   Positive yaw turns left. The right stick pans live, its click centers the panorama on your
   view, and ``Y`` restores the YAML value. The status panel shows the heading in its ``shape``
   column (for example, ``equirect +35°``). The sphere follows the operator; ``lock_mode``,
   ``distance``, and ``size`` do not position it.

Stereo plane distance
^^^^^^^^^^^^^^^^^^^^^

A stereo layer draws each eye's image on its own plane. ``stereo_plane_distance_cm`` sets
the gap between them:

.. dropdown:: Stereo plane distance: details

   .. code-block:: yaml

      display:
        placements:
          zed:
            distance: 1.0                  # how far away the planes are, in meters
            stereo_plane_distance_cm: 5.0  # how far apart they are, in centimeters

   At zero both eyes share one plane, so the scene is packed into the space between you and
   ``distance``. Widening the gap pushes the scene back and lets it spread out. The value is
   passed to the layer's ``stereo_baseline_mm`` after multiplying by 10; the stick adjusts it in
   0.1 cm steps. This is separate from the camera's physical lens baseline, which is fixed in
   hardware and determines the scene's depth scale.

   The HUD suggests a value using the plane distance and the headset's measured IPD, shown
   alongside the current value (for example, ``5.0/5.2``). The suggestion is advisory; the stick
   sets the value. Its ceiling is bounded by the measured IPD as well as the configured limit
   to avoid **divergent parallax**: at a gap equal to your IPD the eyes' rays are parallel;
   beyond it they would have to splay outward. ``B`` sets the gap to zero in mono mode and
   restores it when switching back to stereo.

   The gap has no effect on the equirect sphere at its default infinite radius, so the right
   stick pans that shape instead. The visualization module also offers
   ``stereo_convergence_deg``, a rotation-based equivalent for curved layers that works at any
   radius. Live gap adjustment requires ``Layer.set_stereo_baseline_mm``; when using an older wheel
   without that method, the binding disables itself with a notice while ``A``, ``B``, ``X``, and
   ``Y`` remain available.

.. _televiz-controls:
.. _camera-streaming-controls:

Controller bindings
^^^^^^^^^^^^^^^^^^^

In the headset the controllers retune the view live, without editing the YAML and restarting.
Both views use one layout. The right hand changes how the picture reads; the left, its size and
shape. One button differs: ``X`` switches the stabilization in the tracked view and cycles the
shape in the untracked view.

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
   :widths: 16 42 42

   * - Input
     - Tracked view (binding)
     - Untracked view
   * - Right stick ←/→
     - ``stereo_gap``: the gap between the two eyes' planes
       (``placement.stereo_plane_distance_cm``). Widening it sets the whole scene farther
       back. Stereo pictures only.
     - The same gap (``placements.<cam>.stereo_plane_distance_cm``). Stereo cameras only; on
       ``equirect``, which has no gap to set, the same stick pans the panorama.
   * - Right stick click
     - ``recenter``: puts the picture back in front of you, and starts the tracker over
       (:ref:`televiz-recenter`).
     - Recenter on your view: an ``equirect`` yaws so the middle of the panorama lands dead
       ahead, and a placed surface re-snaps its anchor.
   * - ``A``
     - ``lock_mode``: cycles ``world`` → ``head`` → ``gimbal`` → ``lazy``, on from the YAML's.
       The shipped configs start at ``gimbal``, so the first press gives ``lazy``.
     - Cycles the lock mode in the same order.
   * - ``B``
     - ``mono_stereo``: shows both eyes the left image, or each eye its own again. Stereo
       pictures only.
     - The same. Stereo cameras only.
   * - ``X``
     - ``stabilization``: switches the stabilization off, and on again. Off, the picture is
       placed from your head alone and no longer turns with the camera. Back on, the view
       recenters.
     - Cycles the shape: ``quad`` → ``cylinder`` → ``equirect``.
   * - ``Y``
     - ``reset``: puts the view back to the YAML's values, with the stabilization on.
     - Resets everything to the YAML values.
   * - Left stick
     - ``size`` (←/→): the picture's size, with its aspect ratio kept. ``height`` (↑/↓): the
       picture's height (``placement.offset_y``).
     - Adjusts ``quad`` size (preserving aspect ratio) and height, ``cylinder`` arc width and
       height, and ``equirect`` horizontal and vertical span.

A change shows on a head-locked panel in the headset that hides again after about 2.5 seconds,
and in the log (tracked view) or on the terminal's :ref:`status panel <televiz-status-panel>`
(untracked view). Nothing is written back to the YAML.

**In the tracked view**, the runtime composites the panel, so with
``render.composition: builtin`` there is none and a change shows in the log only.

The bindings are the ``bindings`` section. Each line gives one function its input, and the word
``none`` takes it away:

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

A button is named by role: ``left_`` or ``right_`` followed by ``squeeze``, ``trigger``,
``primary``, ``secondary`` or ``thumbstick``, and ``left_menu``. ``primary`` is ``A`` on the right
and ``X`` on the left on most controllers; some print the letters the other way round. A stick
axis is ``left_`` or ``right_`` followed by ``thumbstick_x`` or ``thumbstick_y``. An input serves
one binding, and the ``hold`` input none.

.. note::

   Controllers worn for teleoperation already give their buttons and sticks a meaning. In a
   config for such a rig, leave the ``bindings`` section out, which binds nothing, or keep what
   you need behind a held input: with ``hold: left_squeeze`` every binding acts only while the
   left grip is held.

How fast a held stick changes its value, and whether the panel is shown, is the ``controls``
section; :ref:`televiz-configuration` lists its keys.

**In the untracked view**, changes apply to every camera at once. Neither toggle reallocates: ``B`` sends the left frame to both eyes, and
``X`` flips visibility between shapes built at startup. The two extra layers per camera cost
VRAM (reported at startup); ``shape_switching: false`` keeps only the configured shape.

Bindings, rates, and limits live under ``display.controls``:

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

Limits are ``plane_distance_min_cm``, ``plane_distance_max_cm``, ``size_range_m``,
``offset_y_range_m``, ``cylinder_angle_range_deg``, ``equirect_h_range_deg``, and
``equirect_v_half_range_deg``. Defaults stay within what the layers accept; see
:code-file:`configs/zed.yaml <examples/televiz/cameras/configs/zed.yaml>` for a commented example.

A quad's ``distance`` and a cylinder's ``cylinder_radius_m`` stay YAML-only. Apparent size is
``2 * atan((width / 2) / distance)`` and arc width is ``radius * angle`` (angle in radians),
so moving either surface farther away while enlarging it by the same factor preserves its
apparent size. The real distance to the surface still affects stereo depth.

.. _televiz-recenter:

Recenter
^^^^^^^^

Recentering puts the picture back in front of you. Two inputs do it:

- **Space**, in the terminal the example runs in or in the window of ``--mode window``.
- **The controller input** bound to ``recenter``: a click of the right stick in the shipped
  configs.

The view also recenters by itself onto the first tracked pose.

A recenter that you ask for also starts the tracker over: a new map, and with an IMU the up
direction measured again, over half a second instead of the two at start. That clears drift and a
tilted world. Keep the camera still for a moment while you recenter.

A recenter on the headset itself moves the headset's own origin, and the picture with it; recenter
the example afterwards. With ``viewpoint.auto_relatch: true`` the example does so by itself when
that origin jumps. It is off by default: a pose stream that stalls and catches up while you move
looks the same, and the recenter then moves a picture that its lock mode holds in place.

.. _televiz-status-panel:

Status panel
^^^^^^^^^^^^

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

``planes cm`` shows the current and suggested stereo gaps. ``-`` means a field does not
apply; equirect has no gap, and window mode has no XR controls. While the panel is live,
control messages and source lifecycle lines pass through it so they do not disrupt the
layout. When stderr is not a terminal (for example, piped output or a deployed systemd unit),
the viewer prints one line every five seconds with the same numbers.

.. _televiz-cuvslam:

cuVSLAM
-------

The command in :ref:`televiz-setup` installs cuVSLAM
`17.0.1 <https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1>`__.

Where that release has a wheel for your Python and system, the command downloads the wheel, checks
its SHA-256 and installs it. Today that is Python 3.12 on Ubuntu 24.04, on x86_64 or a Jetson
Thor.

Otherwise it downloads the release's C++ SDK archive for your system (x86_64, a Jetson Orin or a
Jetson Thor) and checks its SHA-256, clones `cuVSLAM`_ at
tag ``v17.0.1`` and checks the commit, then builds cuVSLAM's Python package against the SDK and
installs it. The build takes about 15 seconds and fetches its build tools, nanobind and
scikit-build-core, at pinned versions from your package index. ``--build`` does this where there
is a wheel too.

What it downloads is kept in ``~/cuvslam`` (``--prefix`` names another directory, outside this
checkout): the wheel, or the SDK with cuVSLAM's ``LICENSE`` file and the clone. It matches the CUDA
version of the installed CuPy (``--cuda 12`` or ``--cuda 13`` overrides that).

cuVSLAM is not part of Isaac Capture and is not distributed with it. It is licensed under the
`NVIDIA Community License <https://github.com/nvidia-isaac/cuVSLAM/blob/v17.0.1/LICENSE>`__, dated
February 25, 2026, which includes a restriction to NVIDIA Platforms; ``--accept-license`` accepts
it. This example's Apache-2.0 license does not apply to cuVSLAM. Read
:ref:`televiz-external-materials` before running the script.

.. _televiz-tracker-modes:

Tracker modes
^^^^^^^^^^^^^

``pose.mode`` chooses how cuVSLAM tracks the camera:

- ``slam``, the default, is visual odometry with loop closure, which keeps the orientation from
  drifting: with the drawn room it stays within a degree over 15 minutes. The example limits
  cuVSLAM's map to 40 keyframes and closes a loop every two seconds at most. cuVSLAM 17.0.1 holds
  a tracking call while it optimizes the map after a loop closure: a few milliseconds at this
  size, and more than a second at cuVSLAM's own limit of 300 keyframes.
- ``vo`` is visual odometry alone. The tracked orientation drifts, one to two degrees a minute
  with the drawn room, and a recenter puts the picture back in front of you.

.. _camera-streaming-web-client:

Web client for camera visualization
-----------------------------------

The default `Isaac Teleop Web Client`_ shows an in-XR control panel with connection information
and controls that are useful during development. To hide this panel for camera viewing, open
**Advanced settings → In-XR comfort** before connecting and set **Control panel when entering XR
(saved per teleop application)** to **Hide control panel**.

.. dropdown:: Web client for camera visualization: details

   This preference is saved for the selected teleop application and takes effect when entering XR.
   If already connected, leave and re-enter XR to apply it. Use the small **Show** control to reopen
   the panel and **Hide** to dismiss it while the camera stream continues.

   Follow the :ref:`headset connection steps <connect-quest-pico>` for the server address,
   certificate acceptance, and connection.

.. _camera-cloudxr-runtime:

CloudXR runtime flags
---------------------

In XR mode the viewer attaches to the running CloudXR runtime, or starts one if none is
serving. Useful flags:

.. dropdown:: CloudXR runtime flags: details

   - ``--accept-eula`` — accept the CloudXR EULA non-interactively (first run only).
   - ``--cloudxr-device-profile PROFILE`` — ``NV_DEVICE_PROFILE`` (default ``Quest3``).
   - ``--no-host-client`` — disable serving CloudXR.js at
     ``https://<host>:48322/client/``. Only applies when this run starts the
     service; stop and restart the service to change hosting.

   When the viewer starts a CloudXR service with hosting enabled (the default;
   ``--no-host-client`` disables it), it prints the local ``/client/`` URL. Open
   ``https://<host>:48322/client/`` on the headset, accept the self-signed certificate, and
   click **CONNECT**. If the service was started with ``--no-host-client``, use the GitHub Pages
   client URL reported by ``service status`` instead. To inspect or stop an already-running
   service, activate the example venv (or any environment with ``isaaccapture``) and run::

      python -m isaaccapture.cloudxr.service status
      python -m isaaccapture.cloudxr.service stop

   Run ``.venv/bin/python -m isaaccapture_examples.televiz --help`` for the rest (install dir,
   env-config file, WSS proxy toggle).

   Runtime settings themselves are declared in the config rather than exported. The viewer ships
   defaults (pose wait off, runtime foveation on), and ``display.cloudxr`` overrides them per
   deployment — list only what you want to change:

   .. code-block:: yaml

      display:
        cloudxr:
          NV_DEVICE_PROFILE: apple-vision-pro
          NV_ENABLE_POSE_WAIT: null   # null drops a viewer default

   The viewer writes these to a generated ``--cloudxr-env-config`` file, which outranks the process
   environment — so a value left in your shell (for example after sourcing
   ``~/.cloudxr/run/cloudxr.env``, as ``--no-launch-cloudxr-runtime`` suggests) cannot silently
   override the config, and neither can it override ``--cloudxr-device-profile``. Booleans are
   written in the lowercase spelling the runtime's parser recognises; the launcher-computed keys
   (``XR_RUNTIME_JSON``, ``NV_CXR_RUNTIME_DIR``, ``NV_CXR_OUTPUT_DIR``, ``XRT_NO_STDIN``) are
   rejected by name. Passing ``--cloudxr-env-config`` yourself takes precedence over the generated
   file.

   An unknown variable name warns with a suggestion before the runtime launches, and is passed
   through regardless — the runtime has more settings than the viewer lists. To confirm what the
   runtime resolved, read the settings dump at the top of the newest
   ``~/.cloudxr/logs/cxr_server.*.log``.

   Monado's ``DEBUG_GET_ONCE`` options, including ``NV_ENABLE_POSE_WAIT``, do not appear in that
   dump. Add ``XRT_PRINT_OPTIONS: true`` under ``display.cloudxr`` when starting the runtime to
   log each option as ``NAME=value (raw)``; ``(nil)`` means no value arrived.

   ``NV_DEVICE_PROFILE`` selects device matching, not just tuning. Non-Quest profiles use
   separate-frame packing and do not support the packed-frame path required by
   client-reconstructed streaming.

.. _split-mode:

Split mode — robot → workstation over RTP
-----------------------------------------

Split mode runs the capture side on the robot (the ``camera_streamer`` module) and ships RTP H.264 to
the viewer on the workstation (``source: rtp``).

.. warning::

   Split mode is **not recommended in most cases**. It exists for one situation: the cameras are
   on the robot, but Isaac Capture runs on a workstation, so the frames must be streamed to where
   Isaac Capture is running. That costs a full extra encode/decode hop — NVENC on the robot, UDP,
   NVDEC on the workstation — so whenever a camera can attach directly to the machine running
   Isaac Capture, run direct mode instead. Wired networks only: there is no retransmit or FEC — one lost packet corrupts one
   frame until the next IDR (default every 5 s).

In split mode every camera entry must pin ``width``, ``height``, and ``fps`` in the YAML — the
receiver sizes its decoder from the config, not from the wire.

The workstation needs the RTP dependencies, which ``setup`` does not install by default — re-run
it with ``--with-rtp`` if you provisioned for direct mode first. The robot side is handled by
``deploy``, which implies the flag.

Set ``source: rtp`` in the config, export the robot/streaming credentials once per shell, then
deploy the sender and run the viewer:

.. code-block:: bash

   export REMOTE_HOST=10.0.0.5 REMOTE_USER=nvidia
   read -s REMOTE_PASSWORD && export REMOTE_PASSWORD  # only if not using SSH keys (bash)
   export STREAMING_HOST=10.0.0.42                  # workstation IP

   ./cameras.sh deploy configs/v4l2.yaml         # full deploy + systemd unit on the robot
   ./cameras.sh run    configs/v4l2.yaml         # viewer on the workstation

Use SSH keys, or install ``sshpass`` locally and export ``REMOTE_PASSWORD`` as above. The
remote commands also accept ``--host`` and ``--user`` in place of ``REMOTE_HOST`` and
``REMOTE_USER``. ``--password`` overrides ``REMOTE_PASSWORD``, but reading the password
interactively keeps it out of shell history and the command line.

``deploy`` performs these steps:

1. Sync the example to ``~/televiz_cameras`` on the robot with ``rsync``.
2. Run ``scripts/_install_deps.sh --sender-only --jetson`` through ``ssh -t``. Add
   ``--with-argus`` to ``deploy`` to build the Argus source on the robot. Missing system packages
   or JetPack CUDA wiring prompt for approval on the robot.
3. Render ``~/.config/systemd/user/camera-streamer.service``. ``--streaming-host IP`` (or
   ``STREAMING_HOST``) injects ``--host IP`` into its ``ExecStart`` without changing the YAML.
4. Enable lingering once with ``sudo loginctl enable-linger``, then enable the user service and
   restart it, so a redeploy replaces a streamer that is already running.

``--no-service`` stops after source sync and dependency installation. In that case,
``--streaming-host`` does not configure a running sender; pass ``--host`` when starting
``python -m isaaccapture_examples.televiz_cameras.camera_streamer`` manually. The sender retries
across unplug, SDK errors, and network blips. Operate the installed unit with:

.. code-block:: bash

   ./cameras.sh service-status
   ./cameras.sh service-logs
   ./cameras.sh service-restart

Loopback
^^^^^^^^

Loopback is a testing / debugging aid, not a deployment mode: ``./cameras.sh loopback
configs/v4l2.yaml`` runs the sender and viewer together on ``127.0.0.1`` — the quickest way to
smoke-test the RTP path on one machine. It also works camera-free with a mono ``type: video``
entry: ``./cameras.sh loopback configs/replay.yaml`` runs as shipped.

.. dropdown:: Loopback: details

   Two things to know when running it:

   - Use the config that matches the attached camera. ``configs/v4l2.yaml`` is a ZED Mini template
     (``/dev/video0``, 2560x720); on any other camera it fails to open and the viewer reports
     ``submit/s 0.0``. For a RealSense, run ``configs/realsense.yaml`` with its ``device:`` set
     to the color node (see :ref:`camera-streaming-live-camera`).
   - ``loopback`` does not forward ``--mode``, so it opens in the YAML's ``display.mode`` (``xr`` by
     default). Set ``display.mode: window`` in the YAML for a desktop window.

.. _televiz-configuration:

Configuration
-------------

A single YAML drives the example. Every key is shown with its default; a section or key left out
keeps it. An unknown key is an error, so a typo fails at startup instead of being ignored, and a
relative path is resolved against the config file's directory. The keys of ``source.camera`` are
the exception: they are the camera package's, which ignores one it does not know.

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
   between the eyes. ``python -m isaaccapture_examples.televiz CONFIG --check`` prints the resolved
   values. See the :code-dir:`configs/ <examples/televiz/configs>` directory for a complete,
   commented YAML per camera.

.. _televiz-list-configuration:

A camera list's configuration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A single YAML drives both capture and visualization. Each entry in the ``cameras`` list becomes
its own plane (and, in split mode, its own RTP port). Abbreviated:

.. dropdown:: A camera list's configuration: details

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

   See the :code-dir:`configs/ <examples/televiz/cameras/configs>` directory for a complete, commented
   YAML per source kind.

.. _televiz-statistics:

Statistics
----------

With ``--stats S``, or ``pipeline.stats_interval_s`` in the config, the example prints one line
per stage every ``S`` seconds:

.. dropdown:: Statistics: details

   .. code-block:: text
      :class: code-100col

      --- pipeline stats @ monotonic 1205058.7s ---
      camera:synthetic   60.01 Hz  work   0.05 ms (p95   0.06)  wait   0.01 ms  age    0.0 ms (p95    0.1)  n=256
      pose:cuvslam       60.01 Hz  work   0.38 ms (p95   0.48)  wait  16.22 ms  age    0.5 ms (p95    0.6)  n=256

   .. list-table::
      :header-rows: 1
      :widths: 16 84

      * - Column
        - Meaning
      * - ``Hz``
        - Steps the stage completed per second.
      * - ``work``
        - Processing time of a step, from its input being in hand to its end: the mean, and the 95th
          percentile.
      * - ``wait``
        - The rest of the step, spent waiting on inputs or pacing.
      * - ``age``
        - How old the frame is when the stage is done with it: the latency accumulated up to and
          including this stage.
      * - ``n``
        - The number of steps the figures are taken over.

   With a display, a third line, ``render:quad``, gives the view; its ``age`` is the end-to-end
   latency. Lines that start with ``└`` add what a stage counts: captures that were replaced before
   being read, frames without a pose, the runtime's frame-request rate, or how many images were
   paired with a pose. The counts are totals since the start: one that stays the same from block to
   block is over, and one that climbs is happening now. A live camera's first frames can go without
   a pose while its exposure settles.

.. _televiz-troubleshooting:

Troubleshooting
---------------

- **"the camera is opened by the camera package, which is not in this environment"**, or
  **"the picture is placed by the camera package, which cannot be imported here"** —
  the example is installed without its cameras. Rerun step 1 of :ref:`televiz-setup`, or in an
  environment of your own step b of :ref:`televiz-setup-own-environment`.
- **"pose.type cuvslam needs the cuvslam Python package"**, or **"the installed cuvslam ... has a
  different Python API"** — run step 2 of :ref:`televiz-setup`, which installs the release
  this example uses.
- **"the wheel could not be installed; --build builds the Python package instead"** — rerun the
  command of step 2 with ``--build``.
- **CuPy cannot load its CUDA libraries on a CUDA 13 machine** — in an environment of your own,
  reinstalling the wheel, the camera package or ``televiz`` brings back CuPy for CUDA 12; repeat
  step c of :ref:`televiz-setup-own-environment`. Setup installs the one for your toolkit.
- **"ZedSource requires CuPy + pyzed"** — the ZED SDK's Python API is not in this environment.
  Install it as under ZED in :ref:`televiz-cameras`.
- **"No module named 'isaaccapture_examples'"** — the environment is not active, or the example
  is not installed in it. Activate the environment and repeat step 1.
- **The run waits at "waiting for the headset to connect"** — the runtime is up and no headset
  has connected yet; connect one as in :ref:`connect-xr-headset`. ``--xr-wait S`` gives up after
  ``S`` seconds, and ``--mode window`` needs no headset. For a session that fails to create, see
  the CloudXR logs named under :ref:`camera-streaming-troubleshooting`.
- **"the display is on CUDA device N and the camera stages on device M"** — on a machine with
  several GPUs, the camera stages must run on the GPU that drives the display. Set
  ``CUDA_VISIBLE_DEVICES`` to that GPU.
- **"camera ... delivered nothing within 15 s of starting"** — the camera did not open; its own
  messages are above the error. Check the cable and the port (USB 3 for an OAK-D), the udev rule
  for an OAK-D, and the SDK's Python API for a ZED.
- **"source.camera: no recording at ..."** — ``replay.yaml`` ships without a recording; name your
  own in the entry's ``path``, relative to the YAML's directory.
- **"this camera is shown as the picture of its one colour sensor, so render.stereo must be
  false"** — set ``render.stereo: false``, as ``oakd.yaml`` does.
- **"display.mode window needs a desktop session"** — ``--mode window`` needs a local display;
  run on the machine you are sitting at.
- **"tracking lost: the picture holds its last pose until tracking is back"**, and ``tracking
  lost`` in the headset once it has lasted half a second — the tracker lost the scene, for example
  with the lens covered or pointed at a blank wall. The picture stays live where it was and turns
  with the camera again when tracking is back. If the world is tilted afterwards, recenter.
- **The world is tilted** — recenter with the camera still: that measures gravity again. The log
  warns when the camera moved while it was measured. A camera without an IMU is taken to be
  level at start and at each recenter.
- **The plane is black in the headset** — a runtime that shows a native quad layer black needs
  ``render.composition: builtin``. The CloudXR runtime on a Jetson Orin is one; in a camera list
  the same switch is ``compositor: builtin`` in the camera's ``display.placements`` entry, as
  under :ref:`camera-streaming-troubleshooting`.
- **On a Jetson Orin, the plane is black, or the CloudXR runtime exits a few seconds after the
  headset connects** — set ``render.composition: builtin``, and select **H.264** as
  **Video Codec** in the CloudXR web client before you connect. The runtime on an Orin needs
  both; see :ref:`Jetson Orin, XR <orin-openxr-composition>`.
- **"[MuJoCo] OpenGL error 0x502 in or before mjr_makeContext"** — the drawn room can log this
  once at start. The room is still drawn; judge by the rates that follow.
- **The picture hitches every few seconds** — the config sets ``pose.sync: true``, which closes
  loops on the tracking thread and holds a tracking call for a few hundredths of a second. Set
  it to ``false``.
- **The picture is no longer where the camera looks** — with ``pose.mode: vo`` the orientation
  drifts; recenter, or see :ref:`televiz-tracker-modes`.
- **Not sure which stage is slow?** — run with ``--stats 5`` and read
  :ref:`televiz-statistics`.

.. _camera-streaming-troubleshooting:

Cameras, streaming and setup
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **The XR session fails to create** — check ``~/.cloudxr/logs/cxr_server.*.log`` and
  ``~/.cloudxr/logs/runtime_worker_stderr.log`` (``runtime_stderr.log`` with
  ``ISAACCAPTURE_LOGGING=off``) for the startup failure.
  ``XR_ERROR_FORM_FACTOR_UNAVAILABLE``
  (-35) means the runtime is up but no headset has clicked CONNECT yet; XR mode waits
  according to ``display.xr.system_wait_seconds`` (default ``-1`` to wait
  indefinitely; ``0`` fails fast; positive values wait that many seconds;
  override with ``--xr-wait``). Pass ``--mode window`` to
  render to a desktop window instead (no runtime involved).
- **No window appears over SSH** — ``--mode window`` needs a local display; run on the machine
  you're sitting at, or use a video-capable remote desktop.
- **"video source: no such file"** — relative ``path:`` values resolve against the YAML's
  directory (``configs/``), not the directory you launched from.
- **A source fails asking for CuPy / CUDA** — check the matching CUDA headers, NVRTC, and
  ``/usr/local/cuda`` target (:ref:`camera-streaming-jetson-cuda` on Jetson), then rerun setup.
  ``nvidia-smi`` checks driver support, not installed headers. To test GPU execution,
  run from ``examples/televiz/cameras`` and expect ``CuPy kernel check passed``:

  .. code-block:: bash

     .venv/bin/python scripts/check_cuda.py

- **Python cannot find dependencies** — use the example's ``.venv/bin/python``, or select an
  environment with :ref:`setup --venv <camera-streaming-external-venv>`.
  ``No module named 'isaaccapture_examples'`` means the example is not installed in that
  environment; rerun ``./cameras.sh setup`` (with the same ``--venv``, if you used one).
- **No video on Orin.** When the CloudXR runtime runs on Jetson Orin, set
  **Video Codec** to **H.264** in the CloudXR web client. See
  :ref:`connect-xr-headset`.
- **Black camera plane on Orin** — with the CloudXR experimental runtime on Orin, the default
  OpenXR compositor shows the camera plane but leaves its contents black. Under the camera's
  ``display.placements`` entry, set ``compositor: builtin`` (quads only). The same feed displays
  correctly with this workaround:

  .. code-block:: yaml

     display:
       placements:
         cam:
           compositor: builtin

- **``type: argus`` is unavailable** — rerun setup on the Jetson with ``--with-argus`` and confirm
  the Jetson Multimedia API Argus headers exist under ``/usr/src/jetson_multimedia_api/argus``.
- **Argus lists sensors but capture stalls** — confirm the selected ``sensor_id`` values with
  ``/usr/sbin/nvargus_nvraw --lps``. Some GMSL driver stacks need ``nvargus-daemon`` configured
  with ``enableCamInfiniteTimeout=1``.
- **Split mode renders nothing** — check the sender is up (``./cameras.sh service-status``),
  ``$STREAMING_HOST`` was the workstation's IP at deploy time, and UDP ports (default 5000+)
  aren't firewalled.
- **CUDA kernel errors** — rerun the setup check from ``examples/televiz/cameras``. It prints
  CUDA diagnostics on failure; a driver version from ``nvidia-smi`` does not identify
  the installed toolkit:

  .. code-block:: bash

     .venv/bin/python scripts/check_cuda.py

- **Thor: ``CUDA_ERROR_NO_BINARY_FOR_GPU``** — an older NVRTC compiler can produce kernels
  incompatible with Thor. Select your JetPack's CUDA 13.x toolkit and rerun setup. As a
  temporary workaround for CuPy kernels, try:

  .. code-block:: bash

     CUPY_COMPILE_WITH_PTX=1 ./cameras.sh run configs/synthetic.yaml

  This lets the driver compile the kernel for the GPU (`CuPy PTX option
  <https://docs.cupy.dev/en/stable/reference/environment.html#envvar-CUPY_COMPILE_WITH_PTX>`__).

- **Not sure which side is stuck?** — set ``verbose: true`` at the top of the YAML for periodic
  per-source breadcrumbs on both ends.

How it works
------------

.. dropdown:: How it works: details

   A run is a pipeline of stages, each on its own thread, that hand each other the newest result:

   .. code-block:: text

      camera  ->  tracker  ->  view

   .. code-block:: text
      :class: code-100col

      televiz/
      ├── configs/               — one YAML per camera, and an example calibration
      └── python/isaaccapture_examples/televiz/
          ├── app.py             — command line, CloudXR runtime, session, shutdown
          ├── fetch_cuvslam.py   — downloads, builds and installs cuVSLAM
          ├── pipeline/          — config, stage base, mailboxes, statistics, actions
          ├── sources/           — the camera stage and its rectification
          ├── stages/            — the tracker stage and the corrections to its pose
          └── render/            — the plane, its placement and controls, the viewpoint,
                                   recenter, the window

   - **The camera stage**
     (:code-file:`sources/stereo_camera.py <examples/televiz/python/isaaccapture_examples/televiz/sources/stereo_camera.py>`)
     hands ``source.camera`` to ``build_stereo_camera`` of the camera package, which opens the camera or
     says why the entry is not a stereo camera. Images that the camera does not rectify are
     rectified here, on the camera's GPU.
   - **The tracker stage**
     (:code-file:`stages/pose_cuvslam.py <examples/televiz/python/isaaccapture_examples/televiz/stages/pose_cuvslam.py>`)
     runs cuVSLAM on the rectified gray pair, downsampled to near VGA, which tracks more stably than
     full resolution. The picture keeps its resolution.
   - **Pose corrections**
     (:code-file:`stages/pose_corrections.py <examples/televiz/python/isaaccapture_examples/televiz/stages/pose_corrections.py>`)
     decide what is published from the tracker's output: the up direction at start, measured from
     the IMU when there is one, and nothing while tracking is lost.
   - **The view stage**
     (:code-file:`render/quad_stage.py <examples/televiz/python/isaaccapture_examples/televiz/render/quad_stage.py>`)
     joins each image to the pose of the same timestamp and places one flat plane where the lock
     mode of the ``placement`` section puts it
     (:code-file:`render/placement.py <examples/televiz/python/isaaccapture_examples/televiz/render/placement.py>`).
     In the headset the plane is a native OpenXR quad layer on a ``VizSession``; the desktop window
     draws the same plane itself.
   - **The viewpoint**
     (:code-file:`render/viewpoint.py <examples/televiz/python/isaaccapture_examples/televiz/render/viewpoint.py>`)
     owns the one transform between the tracker's map and the headset's world, which a recenter
     changes.

The camera package
^^^^^^^^^^^^^^^^^^

.. dropdown:: The camera package: details

   The camera package is organized so that capture, transport, and visualization are cleanly separated, with
   the visualization module as the compositor at the end of the chain:

   .. code-block:: text
      :class: code-100col

      examples/televiz/cameras/
      ├── cameras.sh             — CLI: setup / loopback / run / deploy / service-*
      ├── configs/               — one YAML per source kind
      ├── test_data/             — sample replay clip (Git LFS)
      ├── python/isaaccapture_examples/televiz_cameras/
      │   ├── viewer.py          — receiver / viewer (drives a VizSession)
      │   ├── camera_streamer.py — robot-side RTP sender (per-camera supervisor)
      │   ├── config.py          — YAML parsing and validation
      │   ├── display.py         — VizSession + one layer per surface
      │   ├── cloudxr_env.py     — display.cloudxr → runtime env file
      │   ├── cuda_env.py        — applies the CUDA_PATH setup records
      │   ├── dashboard.py       — terminal status panel
      │   ├── controls/          — XR controller bindings, shapes, stereo geometry, HUD
      │   ├── pipeline/          — source ABC + threaded runner
      │   ├── placements/        — XR lock-mode strategies (world / head / lazy / gimbal)
      │   ├── sources/           — V4L2 / OAK-D / ZED / Argus / video replay / synthetic / rtp_h264
      │   ├── transports/        — RTP sender + receiver (native + GStreamer)
      │   ├── argus/             — optional Jetson libargus / CUDA EGLStream pybind module
      │   └── codec/             — native NVENC / NVDEC pybind module
      └── scripts/
          ├── _install_deps.sh             — installer (setup + deploy)
          └── camera-streamer.service.in   — systemd unit template

   - **Sources** (:code-dir:`sources/ <examples/televiz/cameras/python/isaaccapture_examples/televiz_cameras/sources>`) implement a common source ABC and
     hand frames to a threaded runner in :code-dir:`pipeline/ <examples/televiz/cameras/python/isaaccapture_examples/televiz_cameras/pipeline>`. Each
     source produces GPU frames where possible — e.g. the ZED source uses ``retrieve_image(MEM.GPU)`` so
     BGRA8 stays in VRAM and a CUDA kernel channel-swaps into contiguous RGBA with no host round-trip.
     The optional Argus source consumes Jetson EGLStreams with CUDA and publishes RGBA buffers without a
     CPU readback.
   - **Stereo cameras for code that computes on the pair** — depth or visual tracking, say — come from
     ``build_stereo_camera(entry)`` in
     :code-file:`sources/__init__.py <examples/televiz/cameras/python/isaaccapture_examples/televiz_cameras/sources/__init__.py>`,
     which opens one ``cameras:`` entry. Every frame holds both eyes of one capture, in capture order
     and never twice, and stays intact until the reader asks for the next. ``calibration()`` and
     ``imu()`` give the stereo calibration and the IMU samples of a camera that has them, and
     ``check_stereo_camera(entry)`` says why an entry is not a stereo camera. The viewer keeps using
     ``build_local_camera``, which pairs the newest image of each eye.
   - **The viewer** (:code-file:`viewer.py <examples/televiz/cameras/python/isaaccapture_examples/televiz_cameras/viewer.py>`) creates a
     ``VizSession`` and adds one ``QuadLayer`` per enabled camera, then submits each frame to its layer
     and calls ``render()`` once per frame. Stereo cameras submit both eyes.
   - **Transport** (:code-dir:`transports/ <examples/televiz/cameras/python/isaaccapture_examples/televiz_cameras/transports>`) carries the split mode:
     an RTP H.264 sender on the robot and a receiver on the workstation, with a native NVENC/NVDEC codec
     module (:code-dir:`codec/ <examples/televiz/cameras/python/isaaccapture_examples/televiz_cameras/codec>`) or a GStreamer fallback.
   - **Placement** (:code-dir:`placements/ <examples/televiz/cameras/python/isaaccapture_examples/televiz_cameras/placements>`) holds the XR lock-mode
     strategies. Placement is application policy — the visualization module only renders a layer at whatever pose the app
     sets each frame.

Sharing the XR session with TeleopSession
-----------------------------------------

Only one OpenXR session is allowed per process, so when this example runs alongside teleoperation the
``VizSession`` owns the session and hands its handles to ``TeleopSession`` / ``DeviceIOSession``,
which then skip creating their own. The viewer builds the session with the trackers' required
extensions and forwards the handles through ``TeleopSessionConfig.oxr_handles``:

.. dropdown:: Sharing the XR session with TeleopSession: details

   .. code-block:: python

      cfg.required_extensions = DeviceIOSession.get_required_extensions(trackers)
      viz_session = viz.VizSession.create(cfg)

      config = TeleopSessionConfig(
          app_name="MyApp",
          pipeline=pipeline,
          oxr_handles=OpenXRSessionHandles(*viz_session.get_oxr_handles()),
      )

   See the *Sharing the XR session* section of :doc:`/development/visualization` for the full pattern
   (imports, frame loop, and how the two sessions' lifecycles relate), and
   :doc:`/teleop/teleop_session` for the ``TeleopSession`` side.

   ``viz_session.get_oxr_handles()`` returns ``(instance, session, space, proc_addr)`` as raw
   ``uint64`` values, or ``None`` outside ``isaaccapture.viz.DisplayMode.kXr``.

Tests
-----

.. dropdown:: Tests: details

   :code-dir:`tests/python/examples/televiz <tests/python/examples/televiz>` runs without a GPU, a
   camera, or a headset. After a source build:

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
