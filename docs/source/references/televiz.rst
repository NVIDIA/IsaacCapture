.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Televiz
========

Televiz is an example that shows a stereo camera in an XR headset so that the picture stays where
the camera is looking. It tracks the camera's orientation with `cuVSLAM`_ and shows the picture on a
flat plane that turns with the camera and moves with your head. When a robot turns its head, the
picture moves to where the robot now looks; when you turn your own head, it stays put.

For now the stabilization is rotation only: the picture follows the camera's turns, and a camera
that moves from one place to another without turning leaves it where it is. A flat picture can
show a turn exactly, because a turn moves every point of the scene to a new direction whatever
its distance. A move shifts near things more than far ones, and one image on a plane carries no
distances to do that with.

That is what it does with one stereo camera on something that moves on its own, such as a
robot's head. It also shows cameras without tracking them, each simply placed in front of you:
several at once, single-view cameras, recordings, and cameras streamed from a robot to a
workstation. :doc:`/references/televiz_cameras` is the guide to those, and to the cameras
themselves.

The example lives at :code-dir:`examples/televiz/ <examples/televiz>`, with its cameras, the
streaming and the setup script in the camera package inside it,
:code-dir:`examples/televiz/cameras/ <examples/televiz/cameras>`. It draws with the
:doc:`visualization module </development/visualization>` (``isaaccapture.viz``). This page is the
primary user guide for the example: setup, a first run without a camera, real cameras,
configuration, and troubleshooting.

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
  :doc:`system requirements </references/requirements>`. Or a Jetson: see
  :ref:`televiz-jetson`.
- Where setup builds Isaac Capture from this checkout, the tools for a source build: git, a C++
  compiler, CMake 3.24 or newer, and make (``sudo apt install git build-essential cmake``; the
  ``cmake`` of Ubuntu 22.04 is too old), plus the prerequisites listed in
  :doc:`/development/build_from_source/index`. They include what the visualization module is
  built from, the Vulkan headers among them (``sudo apt install libvulkan-dev``). Setup offers
  to install what is missing.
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

First-session checklist
^^^^^^^^^^^^^^^^^^^^^^^

- **The plane follows the camera:** it swings left and right as the drawn camera turns.
- **Head movement:** turn your head; the plane stays where it is.
- **Leaning:** lean or step sideways; the plane follows you, with no parallax. The
  stabilization is rotation only.
- **Recenter:** press space in the terminal, or click the right controller's stick; the plane
  comes back in front of you.
- **Controllers:** push the left stick to resize the plane; :ref:`televiz-controls` lists the
  rest.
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
``display.placements``, as :doc:`/references/televiz_cameras` describes it. This is the form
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
     - The cameras each on a plane of its own, as :doc:`/references/televiz_cameras`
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

Placement
^^^^^^^^^

Where the picture sits is the ``placement`` section, in the keys of the ``display.placements``
block of :doc:`a camera list <televiz_cameras>`. Its ``lock_mode`` says how the picture follows
you. In every mode but ``head`` the picture turns with the camera:

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - Mode
     - Behavior
   * - ``gimbal``
     - The default. The picture follows your position: turn your head and it stays where it is,
       lean or walk and it comes with you.
   * - ``world``
     - The picture stays where it was seated. Lean or walk and you move against it.
   * - ``lazy``
     - As ``world``, and once the picture is no longer in front of you it glides back there, at
       the camera's tilt: after you look away or walk, and also after the camera turns and your
       head does not. It then sits in front of you and no longer where the camera looks, until
       the next recenter, and turns with the camera from there. "No longer in front of you" is
       ``look_away_angle_deg`` from where you look, or ``reposition_distance`` from where it
       would be seated now, for ``reposition_delay_s``; the glide takes
       ``transition_duration_s``. With the default half metre at 2 m, about 14° is enough.
   * - ``head``
     - The picture stays in front of your eyes and nothing is stabilized, as in a camera list.

The picture is ``distance`` metres away, 2 by default. With ``size`` left out it covers the
camera's field of view at any distance, so what it shows keeps its true angular size. With
``size: [width, height]`` in metres it is a screen of that size, which looks smaller from
farther away. A recenter seats the picture anew on the camera's axis.

The stabilization can be switched off while the example runs, with the controller input bound to
``stabilization`` (:ref:`televiz-controls`). The picture then no longer turns with the camera: it
is placed from your head alone, in the same four lock modes, as a camera list's is. The
tracker keeps running, and a frame is still shown once it has its pose. Switched back on, the
view recenters, so the picture is in front of you again.

.. _televiz-controls:

Controller bindings
^^^^^^^^^^^^^^^^^^^

In the headset the controllers retune the view live, without editing the YAML and restarting.
The configs in :code-dir:`configs/ <examples/televiz/configs>` come with the layout of
:ref:`a camera list <camera-streaming-controls>` bound, with the stabilization on the
button that cycles the shape there. The right hand changes how the picture reads; the left, its
size and height:

.. figure:: ../_static/televiz-controls.png
   :alt: Televiz XR controller bindings: the left controller sets the picture's size and
         height, switches the stabilization and resets the view; the right controller sets
         depth, lock mode, mono or stereo, and recenters.
   :width: 100%

   Bindings at a glance. The table below is the same thing in words.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Input
     - Binding
     - Effect
   * - Right stick ←/→
     - ``stereo_gap``
     - The gap between the two eyes' planes (``placement.stereo_plane_distance_cm``). Widening
       it sets the whole scene farther back. Stereo pictures only.
   * - Right stick click
     - ``recenter``
     - Puts the picture back in front of you.
   * - ``A``
     - ``lock_mode``
     - Cycles the lock mode: ``world`` → ``head`` → ``gimbal`` → ``lazy``, on from the YAML's.
       The shipped configs start at ``gimbal``, so the first press gives ``lazy``.
   * - ``B``
     - ``mono_stereo``
     - Shows both eyes the left image, or each eye its own again. Stereo pictures only.
   * - ``X``
     - ``stabilization``
     - Switches the stabilization off, and on again. Off, the picture is placed from your head
       alone, as in a camera list, and no longer turns with the camera. Back on, the view
       recenters.
   * - ``Y``
     - ``reset``
     - Puts the view back to the YAML's values: lock mode, size, height, gap and stereo, with
       the stabilization on.
   * - Left stick ←/→
     - ``size``
     - The picture's size, with its aspect ratio kept.
   * - Left stick ↑/↓
     - ``height``
     - The picture's height (``placement.offset_y``).

A change shows in the log and on a head-locked panel in the headset that hides again after about
2.5 seconds. The runtime composites the panel, so with ``render.composition: builtin`` there is
none and a change shows in the log only. Nothing is written back to the YAML.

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

.. _televiz-configuration:

Configuration
-------------

A single YAML drives the example. Every key is shown with its default; a section or key left out
keeps it. An unknown key is an error, so a typo fails at startup instead of being ignored, and a
relative path is resolved against the config file's directory. The keys of ``source.camera`` are
the exception: they are the camera package's, which ignores one it does not know.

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
- :ref:`Change what the controllers do <televiz-controls>`, or bind nothing beside a teleop
  stack.
- Place feeds that need no tracking, show several cameras at once, or stream them from a robot:
  :doc:`/references/televiz_cameras`.
- Read about the compositor underneath in :doc:`/development/visualization`.

.. _cuVSLAM: https://github.com/nvidia-isaac/cuVSLAM
