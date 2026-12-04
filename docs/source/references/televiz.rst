.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Televiz
========

Televiz is an example that shows a stereo camera in an XR headset so that the picture stays where
the camera is looking. It tracks the camera's orientation with `cuVSLAM`_ and shows the picture on a
flat plane that turns with the camera and moves with your head. When a robot turns its head, the
picture moves to where the robot now looks; when you turn your own head, it stays put.

Use it for a camera on something that moves on its own, such as a robot's head. For a feed that is
simply placed in front of you, use ``camera_viz`` (:doc:`/references/camera_streaming`).

The example lives at :code-dir:`examples/televiz/ <examples/televiz>`. It opens its camera with the
sources of ``camera_viz`` and draws with the :doc:`visualization module
</development/visualization>` (``isaaccapture.viz``). This page is the primary user guide for the
example: setup, a first run without a camera, real cameras, configuration, and troubleshooting.

.. figure:: ../_static/televiz_headset.gif
   :alt: Televiz in a headset: a camera's picture that turns as the camera turns
   :width: 420px
   :class: no-image-zoom

   ``televiz`` in a headset — the picture follows where the camera on a robot's head looks.

.. contents:: On this page
   :local:
   :depth: 2

Requirements
------------

- Ubuntu 22.04 or 24.04 on x86_64 with an NVIDIA GPU and the CUDA Toolkit 12 or 13; see the
  :doc:`system requirements </references/requirements>`.
- The tools for a source build of Isaac Capture: git, a C++ compiler, CMake 3.24 or newer, and
  make (``sudo apt install git build-essential cmake``; the ``cmake`` of Ubuntu 22.04 is too
  old), plus the prerequisites listed in :doc:`/development/build_from_source/index`. They
  include what the visualization module is built from, the Vulkan headers among them
  (``sudo apt install libvulkan-dev``).
- **Camera — optional:** a stereo camera from :ref:`televiz-cameras`.
  ``configs/synthetic.yaml`` draws one, so the first run needs none.
- For the headset view, an XR headset to connect as the CloudXR client — follow the
  :doc:`quick start </teleop/quick_start>` step :ref:`connect-xr-headset`. The example launches
  the CloudXR runtime itself. No headset handy? ``--mode window`` shows the view in a desktop
  window instead.
- **CloudXR setup:** see Quick Start for :ref:`first-launch requirements <run-cloudxr-server>`
  and :ref:`firewall configuration <whitelist-firewall-ports>`.

.. _televiz-setup:

Setup
-----

Run every command from the repository root.

1. **Isaac Capture.** Build it from source with the visualization module (``BUILD_VIZ``, on when
   Vulkan and the CUDA Toolkit are detected) and install its wheel into ``.venv``, following
   :doc:`/development/build_from_source/index` through
   :ref:`step 4 <build-from-source-install-package>`. The configure step prints
   ``-- BUILD_VIZ: ON`` when the module will be built, and the example needs it. If the line
   says ``OFF``, it also names which of Vulkan and the CUDA Toolkit was not found. Activate
   that environment in every terminal you install or run from:

   .. code-block:: bash

      source .venv/bin/activate

2. **The examples.** Run both commands, whatever your camera: every camera is opened by the
   code of ``camera_viz``. The ``oakd`` extra adds depthai for an OAK-D and does no harm
   without one. A ZED needs no extra here: its Python API comes from the ZED SDK, in step 6.
   ``--no-sources`` keeps the wheel installed
   (:ref:`why <build-from-source-editable-examples>`):

   .. code-block:: bash

      uv pip install -e "./examples/camera_viz[oakd]" --no-sources
      uv pip install -e ./examples/televiz --no-sources

3. **CuPy for CUDA 13.** Only on a machine with the CUDA 13 Toolkit: the steps above install CuPy
   for CUDA 12, so swap it, and again whenever you reinstall the wheel, ``camera_viz`` or
   ``televiz``:

   .. code-block:: bash

      uv pip uninstall cupy-cuda12x
      uv pip install --reinstall-package cupy-cuda13x cupy-cuda13x

4. **cuVSLAM.** It is not part of Isaac Capture. Read :ref:`televiz-cuvslam` first, which
   says what this command does and under which license:

   .. code-block:: bash

      python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license

5. **Check the install.** Run the :ref:`first run <televiz-first-run>` below, which needs
   no camera and no headset.

6. **Your camera.** A ZED needs its SDK's Python API and an OAK-D a udev rule; see
   :ref:`televiz-cameras`.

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

.. _televiz-first-run:

First run — a drawn room, no camera required
--------------------------------------------

:code-file:`configs/synthetic.yaml <examples/televiz/configs/synthetic.yaml>` names no hardware:
``camera_viz`` draws the camera, a pair of eyes that turns slowly in a furnished room (``scene:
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

First-session checklist
^^^^^^^^^^^^^^^^^^^^^^^

- **The plane follows the camera:** it swings left and right as the drawn camera turns.
- **Head movement:** turn your head; the plane stays where it is.
- **Leaning:** lean or step sideways; the plane follows you, with no parallax. The view is
  stabilized in orientation only.
- **Recenter:** press space in the terminal; the plane comes back in front of you. With
  controllers, hold the left grip and press ``X``, which ``synthetic.yaml`` binds.
- **Restart:** press ``Ctrl+C``, rerun, and reconnect if needed.

If a check fails, see :ref:`televiz-troubleshooting`.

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
so that the world is level whatever the camera's tilt at start. No picture is shown meanwhile: it
appears with the first tracked pose.

A camera that stops delivering ends the run with an error: three seconds without an image, or
fifteen at start. When the tracker loses tracking, the picture stays where it is and goes on
showing the camera's image; the log says so, and again when tracking is back.

ZED
^^^

Install the ZED SDK on the machine, then its Python API into the environment. The SDK's
``get_python_api.py`` downloads the wheel but installs it with ``pip``, which a uv environment
lacks, so from a directory outside this repository:

.. code-block:: bash

   uv pip install requests
   python /usr/local/zed/get_python_api.py
   uv pip install ./pyzed-*.whl

The ZED SDK is not part of Isaac Capture and has its own license; see
:ref:`televiz-external-materials`.

OAK-D
^^^^^

The machine needs the Luxonis udev rule; see :ref:`camera-streaming-oakd-usb`. depthai itself
comes with the ``oakd`` extra of step 2 in :ref:`televiz-setup`.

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

``source.camera`` is one entry of ``camera_viz``'s ``cameras:`` list, passed on as it is, so the
keys described under :ref:`camera-streaming-sources` work here. An entry that does not give both
eyes of one capture is refused: a single camera, a camera received over RTP, a single-view
recording. View those with ``camera_viz``. One camera is shown at a time.

.. _televiz-display-modes:

Display modes
-------------

``display.mode`` in the config, or ``--mode`` on the command line, selects where the view goes:

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Mode
     - Behavior
   * - ``xr``
     - The default. The plane is shown in the headset through the active OpenXR runtime; a stereo
       camera shows each eye its own image.
   * - ``window``
     - A desktop window shows the plane from outside, with a floor grid and a marker where the
       headset would be. Left-drag orbits, right-drag pans, scroll zooms, and ``R`` or the middle
       button resets the view. No headset or runtime is needed.
   * - ``none``
     - No display. The camera and the tracker run and print their rates.

The plane is ``render.distance_m`` in front of the viewer, 2 m by default.

.. _televiz-recenter:

Recenter
^^^^^^^^

Recentering puts the picture back in front of you. Two inputs do it:

- **Space**, in the terminal the example runs in or in the window of ``--mode window``.
- **A controller button**, when the config binds one. Nothing is bound by default, because
  controllers worn for teleoperation already give their buttons a meaning.

A bound action fires when its button is pressed while the ``hold`` input is held.
``configs/synthetic.yaml`` binds recenter to the left primary button (``X``) while the left grip
is held; copy its ``bindings`` section into your own config:

.. code-block:: yaml

   bindings:
     hold: left_squeeze
     recenter: left_primary    # hold the left grip and press X

Inputs are named by role: ``left_`` or ``right_`` followed by ``squeeze``, ``trigger``,
``primary``, ``secondary`` or ``thumbstick``, and ``left_menu``. The word ``none`` leaves an action
without a controller input.

The view also recenters by itself onto the first tracked pose.

A recenter that you ask for also starts the tracker over: a new map, and with an IMU the up
direction measured again, over half a second instead of the two at start. That clears drift and a
tilted world. Keep the camera still for a moment while you recenter.

A recenter on the headset itself moves the headset's own origin, and the picture with it; recenter
the example afterwards. With ``viewpoint.auto_relatch: true`` the example does so by itself when
that origin jumps. It is off by default: a pose stream that stalls and catches up while you move
looks the same.

.. _televiz-cuvslam:

cuVSLAM
-------

The command in :ref:`televiz-setup` installs cuVSLAM
`17.0.1 <https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1>`__.

Where that release has a wheel for your Python and system, the command downloads the wheel, checks
its SHA-256 and installs it. Today that is Python 3.12 on Ubuntu 24.04.

Otherwise it downloads the release's C++ SDK archive and checks its SHA-256, clones `cuVSLAM`_ at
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

Configuration
-------------

A single YAML drives the example. Every key is shown with its default; a section or key left out
keeps it. An unknown key is an error, so a typo fails at startup instead of being ignored, and a
relative path is resolved against the config file's directory. The keys of ``source.camera`` are
the exception: they are ``camera_viz``'s, which ignores one it does not know.

.. code-block:: yaml

   display:
     mode: xr                   # xr | window | none
     window_width: 1280         # window mode
     window_height: 720
     window_fov_deg: 70.0       # the window camera's vertical field of view

   source:
     camera: {...}              # one entry of camera_viz's cameras: list
     calibration: ""            # stereo calibration YAML, for a camera that
                                # stores none
     rectify_alpha: 0.0         # for images the example rectifies. 0: zoom in
                                # until valid pixels fill the frame; 1: keep
                                # every source pixel; -1: use the rectification
                                # stored in the calibration file

   pose:
     type: cuvslam              # cuvslam | none (none: display.mode none only)
     mode: slam                 # vo: odometry only, smooth but it drifts
                                # slam: odometry with loop closure
     downsample: 0              # of the pair the tracker reads; the picture
                                # keeps its resolution. 0: automatic, near
                                # VGA; 1: off; 2; 4
     sync: false                # slam: loop closure on the tracking thread

   corrections:
     gravity_align_s: 2.0       # hold the first pose this long and level the
                                # world from the camera's IMU; 0 skips it, as
                                # does a camera without an IMU

   render:
     distance_m: 2.0            # the plane's distance from the viewer
     stereo: true               # false: both eyes show the same image
     composition: openxr        # openxr: the runtime composites the plane
                                # builtin: the visualization module draws it,
                                # for a runtime that shows a native quad black
                                # (the CloudXR runtime on a Jetson Orin)

   viewpoint:
     recenter_on_first_pose: true
     lazy_enabled: false        # re-anchor the view once the head has drifted
                                # past a threshold below for lazy_delay_s
     lazy_angle_deg: 1.0
     lazy_translation_m: 0.10   # <= 0 ignores translation
     lazy_delay_s: 0.3
     lazy_transition_s: 0.1     # <= 0 snaps
     auto_relatch: false        # true: recenter when the headset's origin jumps
     auto_recenter_threshold_m: 0.0
                                # recenter when the head stays farther than
                                # this from the anchor; 0: off
     latch: gravity             # gravity: a recenter changes heading and
                                # position only, so it cannot tilt the world
                                # 6dof: match the full attitudes
     anchor_eye: left           # the eye placed at the camera's optical
                                # centre: left | right | midpoint

   bindings:
     hold: left_squeeze
     recenter: none
     lazy_toggle: none

   pipeline:
     stats_interval_s: null     # seconds between statistics; --stats replaces it
     max_runtime_s: null        # --max-runtime replaces it
     stop_timeout_s: 5.0        # time the stages get to stop

A camera that is shown as the picture of its one colour sensor, such as the OAK-D of
``oakd.yaml``, needs ``render.stereo: false``, and ``anchor_eye: midpoint`` puts that picture
between the eyes. ``python -m isaaccapture_examples.televiz CONFIG --check`` prints the resolved
values. See the :code-dir:`configs/ <examples/televiz/configs>` directory for a complete,
commented YAML per camera.

.. _televiz-statistics:

Statistics
----------

With ``--stats S``, or ``pipeline.stats_interval_s`` in the config, the example prints one line
per stage every ``S`` seconds:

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
being read, frames without a pose, or the runtime's frame-request rate.

.. _televiz-troubleshooting:

Troubleshooting
---------------

- **"the camera is opened by the camera_viz example, which is not in this environment"** —
  install ``camera_viz`` into the same environment: step 2 of :ref:`televiz-setup`.
- **"pose.type cuvslam needs the cuvslam Python package"**, or **"the installed cuvslam ... has a
  different Python API"** — run step 4 of :ref:`televiz-setup`, which installs the release
  this example uses.
- **"the wheel could not be installed; --build builds the Python package instead"** — rerun the
  command of step 4 with ``--build``.
- **CuPy cannot load its CUDA libraries on a CUDA 13 machine** — reinstalling the wheel,
  ``camera_viz`` or ``televiz`` brings back CuPy for CUDA 12; repeat step 3 of
  :ref:`televiz-setup`.
- **"ZedSource requires CuPy + pyzed"** — the ZED SDK's Python API is not in this environment.
  Install it as under ZED in :ref:`televiz-cameras`, with ``.venv`` active. The
  ``camera_viz.sh`` that the message names sets up an environment of its own.
- **"No module named 'isaaccapture_examples'"** — the environment is not active, or the example
  is not installed in it. Activate ``.venv`` and repeat step 2.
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
- **"tracking lost: the picture holds its last pose until tracking is back"** — the tracker lost
  the scene, for example with the lens covered or pointed at a blank wall. The picture stays
  live where it was and turns with the camera again when tracking is back. If the world is tilted
  afterwards, recenter.
- **The world is tilted** — recenter with the camera still: that measures gravity again. The log
  warns when the camera moved while it was measured. A camera without an IMU is taken to be
  level at start and at each recenter.
- **The plane is black in the headset** — a runtime that shows a native quad layer black needs
  ``render.composition: builtin``.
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

How it works
------------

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
       └── render/            — the plane, the viewpoint, recenter, the window

- **The camera stage**
  (:code-file:`sources/stereo_camera.py <examples/televiz/python/isaaccapture_examples/televiz/sources/stereo_camera.py>`)
  hands ``source.camera`` to ``build_stereo_camera`` of ``camera_viz``, which opens the camera or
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
  joins each image to the pose of the same timestamp and places one flat plane: its orientation
  follows the camera and its position follows the head. In the headset the plane is a native
  OpenXR quad layer on a ``VizSession``; the desktop window draws the same plane itself.
- **The viewpoint**
  (:code-file:`render/viewpoint.py <examples/televiz/python/isaaccapture_examples/televiz/render/viewpoint.py>`)
  owns the one transform between the tracker's map and the headset's world. Recenter and
  lazy-lock are the policies that change it.

Tests
-----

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

- :ref:`Connect a camera <televiz-cameras>` or replay your own stereo recording.
- :ref:`Bind a controller button <televiz-recenter>` to recenter.
- Place feeds that need no tracking, or several cameras at once, with ``camera_viz``:
  :doc:`/references/camera_streaming`.
- Read about the compositor underneath in :doc:`/development/visualization`.

.. _cuVSLAM: https://github.com/nvidia-isaac/cuVSLAM
