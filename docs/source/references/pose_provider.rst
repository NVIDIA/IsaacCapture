.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Pose Provider
=============

Pose Provider is a plugin that tracks a stereo camera: it reads the camera's images and publishes
the camera's 6-DoF pose for each frame the engine tracks, for any Isaac Capture application to
read. The pose is estimated by an interchangeable pose estimation engine; this guide uses
`cuVSLAM`_, whose adapter is part of the plugin's source.

Use it for a camera on something that moves, such as a headset, a robot's head or a hand-held
rig, when you need to know where that camera was for each frame.

The plugin lives at :code-dir:`src/plugins/pose_provider/ <src/plugins/pose_provider>`. This page
is its user guide: setup, a first run without a camera, real cameras, reading the poses, the run
log, and troubleshooting. The engine interface, the camera input contract and how to add another
engine are in its :code-file:`README <src/plugins/pose_provider/README.md>`.

.. contents:: On this page
   :local:
   :depth: 2

How it fits together
--------------------

.. code-block:: text

   camera plugin               camera_oak or camera_synthetic
       |  stereo frames
       v
   pose_provider_plugin        the engine adapter: cuVSLAM
       |  poses                ---> run log: pose_metadata.mcap (optional)
       v
   se3_tracker collection      over OpenXR, through the CloudXR runtime
       |
       v
   Se3Tracker readers          your application, se3_printer, an MCAP recording

- A **camera plugin** owns the camera and serves its frames to several readers on the same
  machine. Pose Provider is one of those readers, so another application can show or record the
  same camera at the same time.
- **Pose Provider** prepares each stereo pair for the engine, runs the engine, and publishes each
  pose as an ``se3_tracker`` sample on a collection that you name.
- An application reads the poses with an ``Se3Tracker`` on that collection, like any other
  :doc:`spatial tracker </device/trackers/index>`.

One launch of the plugin is one **run**: it waits for the camera, starts the engine, tracks until
you stop it, and exits. Each run has its own map.

Requirements
------------

- Ubuntu 22.04 or 24.04 on x86_64 with an NVIDIA GPU and the CUDA Toolkit 12 or 13; see the
  :doc:`system requirements </references/requirements>`. The cuVSLAM SDK that setup downloads
  exists for those platforms only.
- The tools and prerequisites for a source build of Isaac Capture, listed in
  :doc:`/development/build_from_source/index`. The plugin is not part of the ``isaaccapture``
  wheel.
- **Camera — optional:** an OAK-D stereo camera, attached to the machine that runs Pose
  Provider; see :ref:`pose-provider-cameras`. The synthetic camera plugin stands
  in for one in the first run.
- An **OpenXR runtime** for the poses to go through. This guide uses the
  :doc:`CloudXR service </references/cloudxr>`. No headset is needed.

.. _pose-provider-setup:

Setup
-----

Run every command from the repository root.

1. **Isaac Capture.** Build it from source and install its wheel into ``.venv``, following
   :doc:`/development/build_from_source/index` through
   :ref:`step 4 <build-from-source-install-package>`. The wheel gives you the CloudXR service.

2. **cuVSLAM.** It is not part of Isaac Capture. Read :ref:`pose-provider-cuvslam` first, which
   says what this command downloads and under which license. ``--prefix`` names a directory
   outside this checkout; on a machine with the CUDA 12 Toolkit, add ``--cuda=12``:

   .. code-block:: bash

      src/plugins/pose_provider/engines/cuvslam/build_cuvslam.sh \
          --accept-license --prefix=$HOME/cuvslam

3. **The plugins.** Turn on Pose Provider with the cuVSLAM adapter, and the camera plugin for
   your camera, in the same build directory:

   .. code-block:: bash

      cmake -B build -DBUILD_PLUGIN_POSE_PROVIDER=ON \
          -DPOSE_ENGINE_CUVSLAM=ON -DCUVSLAM_ROOT=$HOME/cuvslam
      cmake --build build \
          --target pose_provider_plugin camera_synthetic_plugin se3_printer

   For an OAK-D, add ``-DBUILD_PLUGIN_CAMERA_OAK=ON`` and the target ``camera_oak_plugin``; it
   needs DepthAI 3 installed, which CMake finds through ``depthai_DIR`` or ``CMAKE_PREFIX_PATH``.
   Without it, the camera plugin is skipped with a warning at configuration.

4. **Check the setup.** Run the :ref:`first run <pose-provider-first-run>` below, which needs no
   camera.

The executables are in the build tree:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Executable
     - Path
   * - Pose Provider
     - ``build/src/plugins/pose_provider/pose_provider_plugin``
   * - Camera plugins
     - ``build/src/plugins/camera_synthetic/app/camera_synthetic_plugin``, and ``camera_oak``
       in the same layout
   * - Pose printer
     - ``build/examples/schemaio/se3_printer``

Command overview
----------------

.. code-block:: bash

   pose_provider_plugin --camera-source=SOURCE --output-collection=ID [OPTIONS]

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Option
     - Effect
   * - ``--camera-source=SOURCE``
     - Required. The camera to track; see :ref:`pose-provider-camera-source`.
   * - ``--output-collection=ID``
     - Required. The collection that receives the poses, 1 to 255 bytes. Use a new one for each
       run.
   * - ``--episode-dir=DIR``
     - Write the :ref:`run log <pose-provider-run-log>` into ``DIR``, an existing directory given
       as an absolute path. Use a new one for each run.
   * - ``--downscale=K``
     - ``1`` (default), ``2``, ``3`` or ``4``: the engine receives images ``K`` times smaller on
       each side; see :ref:`pose-provider-downscale`.
   * - ``--engine-settings=TEXT``
     - Settings passed to the engine adapter; see :ref:`pose-provider-engine-settings`.
   * - ``--startup-timeout=S``
     - Seconds allowed from launch until the run starts, camera included. Default 30.
   * - ``--drain-timeout=S``
     - Seconds allowed, after a stop request, for the engine to finish the frames it accepted.
       Default 5.
   * - ``--plugin-root-id=ID``
     - Set by the plugin launcher; see :ref:`pose-provider-launch`.

``--help`` prints them. ``Ctrl+C`` (SIGINT) or SIGTERM ends the run. The exit status is 0 when the
run finished, 1 when it failed, with the reason in the log, and 2 for a usage error.

.. _pose-provider-first-run:

First run — a synthetic camera, no hardware required
----------------------------------------------------

The synthetic camera plugin publishes stereo frames whose content is a fixed byte pattern. The
engine cannot track that, so this run checks the setup, the camera connection and the pose
output, not the tracking. Use three terminals, each with ``.venv`` active.

**Terminal 1 — the OpenXR runtime and the camera.** Start the CloudXR service, which keeps running
in the background (``--accept-eula`` is needed on the first start only), and load its environment:

.. code-block:: bash

   python -m isaaccapture.cloudxr.service start --accept-eula
   source ~/.cloudxr/run/cloudxr.env

The service's default device profile, ``Quest3``, gives the runtime an OpenXR system with no
headset connected, which is all Pose Provider needs. Then start a synthetic camera called
``head`` at 30 frames per second:

.. code-block:: bash

   ./build/src/plugins/camera_synthetic/app/camera_synthetic_plugin \
       --camera=head:fps=30

**You should see** ``camera_synthetic_plugin serves 1 of 1 camera(s) on '.../camera-synthetic.sock'``.

**Terminal 2 — Pose Provider.** Load the CloudXR environment and start the plugin on the
camera's group ``head``:

.. code-block:: bash

   source ~/.cloudxr/run/cloudxr.env
   ./build/src/plugins/pose_provider/pose_provider_plugin \
       --camera-source=head --output-collection=pose_demo

**You should see** the plugin subscribe to the camera, become ready and start running. The
``Ready`` line says how each image reaches the engine, here converted to gray and copied:

.. code-block:: text
   :class: code-100col

   Subscribed to camera group 'head', session ...: left eye 'head/left', right eye ...
   Ready: streams 'head/left' and 'head/right', session '...', Body left_optical; left eye
   'head/left' (GLOBAL shutter, capture moment EXPOSURE_END) as stream 0: BT.601 luma from BGRA8,
   copied, field of view 53.1 x 31.4 deg; ...
   Running

**Terminal 3 — the poses.** Read the collection:

.. code-block:: bash

   source ~/.cloudxr/run/cloudxr.env
   ./build/examples/schemaio/se3_printer pose_demo

**You should see** about 30 lines a second, one per check for the newest pose, each
``[tracking lost]``: a pose is valid only while the engine tracks, and the synthetic pattern gives
it nothing to track.

.. code-block:: text

   Sample 0 [tracking lost]
   Sample 1 [tracking lost]

Stop in this order with ``Ctrl+C``: the printer (it also stops by itself after 1000 lines), then
Pose Provider, then the camera plugin. **You should see** Pose Provider drain and exit with 0:

.. code-block:: text
   :class: code-100col

   Draining: up to 5000 ms for the camera input to end and the engine to drain
   Camera input ended; cutoff before capture number 390; 0 later frames released unread
   Finished; frames lost 0, frames dropped 0; ...

The CloudXR service keeps running for the next run; ``python -m isaaccapture.cloudxr.service stop``
stops it.

.. _pose-provider-cameras:

Running with a real camera
--------------------------

Pose Provider reads one stereo pair, the left and the right image of each capture, with the
calibration that the camera plugin publishes. Start the camera plugin first, then Pose Provider,
then your reader; stop them in the reverse order.

.. list-table::
   :header-rows: 1
   :widths: 22 34 44

   * - Camera
     - Camera plugin command
     - Notes
   * - OAK-D on USB 3
     - ``./build/src/plugins/camera_oak/app/camera_oak_plugin``
       ``--camera=head:width=1280,height=800,fps=30``
     - The mono stereo pair, global shutter. Pose Provider undistorts each image for cuVSLAM; a
       calibration in the fisheye lens model is not supported.
   * - None
     - ``./build/src/plugins/camera_synthetic/app/camera_synthetic_plugin``
       ``--camera=head:fps=30``
     - The :ref:`first run <pose-provider-first-run>`.

With the CloudXR environment loaded, as in the first run, name the camera plugin and track its
group ``head``, here with a run log:

.. code-block:: bash

   mkdir -p $HOME/pose_runs/run1
   ./build/src/plugins/pose_provider/pose_provider_plugin \
       --camera-source=head:instance=oak --output-collection=pose_run1 \
       --episode-dir=$HOME/pose_runs/run1

Aim the camera at a textured scene, hold it still for about a second while the engine starts,
then move it. **You should see** the plugin reach ``Running``; its ``Ready`` line says that each
image is undistorted for cuVSLAM:

.. code-block:: text
   :class: code-100col

   Ready: ... left eye 'head/left' (GLOBAL shutter, capture moment EXPOSURE_END) as stream 0:
   undistorted by factor ..., field of view ...

``se3_printer pose_run1`` prints ``[tracking lost]`` for the first samples, then positions in
meters once the engine tracks:

.. code-block:: text

   Sample 429 pos=[-0.001, -0.000, -0.001] quat(xyzw)=[0.001, -0.000, 0.001, 1.000]

Each camera plugin's README has its options, such as the size and the frame rate:
:code-file:`camera_oak <src/plugins/camera_oak/README.md>` and
:code-file:`camera_synthetic <src/plugins/camera_synthetic/README.md>`.

OAK-D
^^^^^

The machine needs the Luxonis udev rule, or DepthAI cannot open the device. Install it once, then
unplug and reconnect the camera:

.. code-block:: bash

   echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' \
       | sudo tee /etc/udev/rules.d/80-movidius.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger

The camera plugin warns when the device is not on USB 3, where it drops frames; use another port
or cable.

.. _pose-provider-camera-source:

Choosing the camera
^^^^^^^^^^^^^^^^^^^

.. code-block:: text

   --camera-source=GROUP[:OPTION,...]

``GROUP`` is the camera group, which the camera plugin names after the camera: ``head`` in the
commands above. The options come in any order:

- ``instance=NAME`` reads from the camera plugin of that instance name: ``oak`` or
  ``synthetic`` by default. ``endpoint=PATH`` names its socket instead. Without either, Pose
  Provider asks every camera plugin of this user for the group.
- ``left=STREAM`` and ``right=STREAM`` name the left and right streams, by default
  ``GROUP/left`` and ``GROUP/right``.

Either plugin may start first: Pose Provider waits for the camera plugin and its first frame set
within ``--startup-timeout``, and logs what it is waiting for. Once Pose Provider has subscribed, a
camera plugin that stops fails the run; from the first frame set on, so does a camera restart or
no frame for ten frame periods (at least 1 s). Stop Pose Provider before the camera plugin.

Pose Provider takes ``gray8``, ``rgba8`` and ``bgra8`` streams in host memory. It does not take
``nv12``, frames on a GPU, IMU samples, or more than one camera.

Reading the poses
-----------------

Pose Provider publishes one ``se3_tracker`` sample for each pose the engine returns on the
``--output-collection`` collection; a frame that the run skips or drops gets no sample. Read it
live with an ``Se3Tracker`` on the same collection ID, in C++ as
:code-file:`se3_printer <examples/schemaio/se3_printer.cpp>` does, or in Python:

.. code-block:: python

   import time

   from isaaccapture.deviceio_session import DeviceIOSession
   from isaaccapture.deviceio_trackers import Se3Tracker
   from isaaccapture.oxr import OpenXRSession

   tracker = Se3Tracker("pose_run1")
   extensions = DeviceIOSession.get_required_extensions([tracker])
   with OpenXRSession("PoseReader", extensions) as oxr_session:
       with DeviceIOSession.run([tracker], oxr_session.get_handles()) as session:
           while True:
               session.update()
               sample = tracker.get_data(session)
               if sample is not None and sample.is_valid:
                   position = sample.pose.position
                   print(position.x, position.y, position.z)
               time.sleep(1 / 30)

Each ``update()`` keeps only the newest sample, without its time, and ``get_data()`` returns it
until a newer one arrives. A live reader therefore sees the latest pose, some repeated and some
skipped, and cannot match a pose to its frame. A recording of the collection keeps every sample
with its time, so match poses to frames there; see :doc:`/references/mcap_record_replay`.

What a sample means:

- **The pose** is the camera's left optical frame (+X right, +Y down, +Z forward) in the run's
  map frame, in meters. It is not the OpenXR session space.
- **The map frame** is the left optical frame at the first tracked pose, so a run starts at the
  origin. It is not leveled with gravity: a camera that is tilted at that moment tilts the map.
- **Validity:** ``is_valid`` is true only while the engine reports that it tracks. Other samples
  carry an identity pose. A valid pose can still be wrong; see `Tracking`_.
- **Time:** a recorded sample's time is its left image's capture time as the camera gives it. The
  left stream's capture moment, in the ``Ready`` line and the run log, says which moment of the
  exposure that is, the end of exposure for the OAK-D and the synthetic camera; a camera may leave
  it unknown.

.. _pose-provider-launch:

Launching it from an application
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The build places :code-file:`plugin.yaml <src/plugins/pose_provider/plugin.yaml>` next to the
executable, so ``build/src/plugins`` works as a plugin search path. A ``TeleopSession`` starts it
like any other plugin:

.. code-block:: python

   from pathlib import Path

   from isaaccapture.teleop_session_manager import PluginConfig

   pose_provider = PluginConfig(
       plugin_name="pose_provider_plugin",
       plugin_root_id="camera_pose",
       search_paths=[Path("build/src/plugins").resolve()],
       plugin_args=[
           "--camera-source=head:instance=oak",
           "--output-collection=pose_run1",
       ],
   )

An ``--episode-dir`` passed this way must be an absolute path, because the launcher starts the
plugin in its own directory. The OpenXR runtime must have a system before the plugin starts, which
a ``TeleopSession`` ensures by creating its own session first.

A run ends once, and nothing restarts it. When it fails, the plugin exits with status 1 and
``session.step()`` raises ``PluginCrashException``. When it finishes, the plugin exits with 0 and
the session goes on without new poses. A ``TeleopSession`` does not show this plugin in
``get_status()``. To track again, start a new run on a new collection, read by a new
``Se3Tracker`` in a new session.

Tracking
--------

- **Start-up.** The engine reports that it is initializing, and the samples are not valid, until
  cuVSLAM has given a trustworthy pose for 15 image pairs in a row, about half a second at 30
  frames per second. Hold the camera still and aim it at a textured scene meanwhile.
- **Lost tracking ends the run.** Once tracking has started, the run fails when cuVSLAM reports
  lost tracking, or when a pose jumps faster than a camera moves (7 m/s or 1000 degrees per
  second). The plugin exits with status 1 and nothing restarts it; start a new run, which starts a
  new map.
- **Not every loss is reported.** After a gap of a fraction of a second in the frames, or on a
  dark, noisy image, cuVSLAM can keep returning a pose it reports as tracked. The run goes on, the
  samples stay valid, and the poses can stay off for the rest of the run. An application that must
  catch this needs its own check on the poses.
- **Drift.** cuVSLAM runs as visual odometry without loop closure, so the pose drifts with the
  distance traveled. Move steadily, and give the camera light: a blurred image tracks poorly.

.. _pose-provider-downscale:

Smaller images for the engine
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``--downscale=K`` averages each ``K`` x ``K`` block of pixels into one before the engine sees the
image, and scales the calibration to match. It saves engine time at the cost of detail. On a stream
that Pose Provider undistorts, such as an OAK-D's, it can also save preparation time, because the
undistortion runs on the smaller image; on a stream that it only copies, such as the synthetic
camera's, the averaging costs more than the copy. Other readers of the camera still get full-size
frames. The start-up check was measured at full size: with ``K`` above 1, a start with covered
lenses can be taken as tracking before they are uncovered.

.. _pose-provider-engine-settings:

Engine settings
^^^^^^^^^^^^^^^

``--engine-settings`` passes ``key=value`` pairs, separated by ``;``, to the engine adapter. The
cuVSLAM adapter takes:

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Key
     - Default
     - Meaning
   * - ``image_capacity``
     - 2
     - Image pairs the adapter holds: one being tracked and the rest waiting. A frame that finds
       them all in use is dropped and counted.
   * - ``pose_capacity``
     - 16
     - Poses the adapter holds until the plugin publishes them.

For example: ``--engine-settings='image_capacity=8;pose_capacity=32'``.

.. _pose-provider-run-log:

Run log
-------

With ``--episode-dir=DIR``, the run writes ``DIR/pose_metadata.mcap``: what the camera stated,
what the engine received, and what happened to each frame taken while running. It holds no
images and no poses; the
poses are on the collection. The directory must exist and must not hold a run log already.

The file is MCAP with one JSON message per record, on these topics:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Topic
     - Holds
   * - ``setup``
     - Once the run is ready: the camera source and the camera's description of each stream
       (size, format, frame rate, shutter, capture moment, calibration), and what the engine
       receives (prepared size and calibration, gray conversion, copy or undistortion), with the
       engine's identity, the downscale factor and the timeouts.
   * - ``frame``
     - Each frame taken while running: capture number, times, and the captures lost just before
       it.
   * - ``admission``
     - The engine's answer to each image pair.
   * - ``loss``
     - Each report of missing captures while running.
   * - ``estimate``
     - Each published pose: tracking state and times. It matches its pose on the collection by
       time.
   * - ``summary``
     - Once, at the end: finished or failed, with the reason; frame, loss and drop counts.

Any MCAP reader opens it, for example the ``mcap`` Python package:

.. code-block:: python

   import json

   from mcap.reader import make_reader

   with open("pose_metadata.mcap", "rb") as stream:
       reader = make_reader(stream)
       for _, _, message in reader.iter_messages(topics=["summary"]):
           print(json.loads(message.data))

A file without a ``summary`` comes from a run that did not end normally, such as one that was
killed. The run log holds the camera's calibration; treat it like the rest of your recordings.
The :code-file:`README <src/plugins/pose_provider/README.md>` describes every field.

.. _pose-provider-troubleshooting:

Troubleshooting
---------------

A failed run logs ``Run failed (COMPONENT): REASON`` and then ``Finished: failed``. The component
says where to look:

- **"Waiting for camera group 'head': no camera plugin ... publishes group 'head'"**, then
  **"Run failed (CameraInput): no camera source description within the startup timeout"** — start
  the camera plugin, and check that the group and ``instance=`` in ``--camera-source`` match it.
  The waiting line says what is missing: a camera plugin that is not running, or a group that no
  plugin publishes.
- **"Run failed (CameraInput): ... has stream 'head/left' outside host memory"** — the camera
  plugin publishes on the GPU. Give its camera ``memory=host``.
  A stream in a format Pose Provider does not take, or a stream name that the group lacks, fails
  the same way at start, and the message names it.
- **"Run failed (Output): ... Environment variable NV_CXR_RUNTIME_DIR is not set"** — load
  ``~/.cloudxr/run/cloudxr.env`` in the plugin's terminal.
- **"Run failed (Output): ... XR_ERROR_FORM_FACTOR_UNAVAILABLE"** — the runtime has no OpenXR
  system yet. Right after ``service start`` it may still be starting: run the plugin again. A
  device profile named ``auto-*`` has no system until a headset connects; use a fixed one, such as
  the default ``Quest3``.
- **"Run failed (Setup): the engine rejected the setup: cuVSLAM settings: ..."** — a key or value
  in ``--engine-settings`` is wrong; see :ref:`pose-provider-engine-settings`. It is checked only
  once the camera is up, not at launch.
- **"Run failed (Setup)"**, otherwise — the camera's description lacks something the engine needs,
  such as a stream's lens or pose: an OAK-D that was never calibrated publishes no lens.
  An OAK-D calibrated in the fisheye model fails the same way, with "... has OpenCV's fisheye lens
  model, which has no form here". The reason names the stream.
- **"Run failed (CameraInput)"** while running — the camera plugin stopped or restarted, or sent
  no usable frame set for a while. If frame sets kept coming, the reason says why none was usable:
  they had no capture time, or the camera SDK flagged them as suspect. Stop Pose Provider before
  the camera plugin; check the cable and, for an OAK-D, that it is on USB 3.
- **"Run failed (Engine): engine fatal error: cuVSLAM lost tracking at image group N"** — see
  `Tracking`_; start a new run.
- **"Run failed (Engine): engine fatal error: cuVSLAM's pose at image group N moved faster than a
  camera can"** — the engine's pose jumped. Start a new run with the camera still at start.
- **"Run failed (RunLog): run log '...' could not be created"** — ``--episode-dir`` does not
  exist or already holds a ``pose_metadata.mcap``; give each run a new directory.
- **"... must be an absolute path"** for ``--episode-dir`` — a usage error, exit status 2: give
  the full path.
- **The printer shows only "[tracking lost]"** — the engine has not started tracking: aim at a
  textured, well-lit scene and hold still. With the synthetic camera this is expected.
- **The printer prints nothing after its start-up lines** — its collection ID differs from
  ``--output-collection``, or Pose Provider is not running.
- **The printer stops with "Environment variable NV_CXR_RUNTIME_DIR is not set"** — load
  ``~/.cloudxr/run/cloudxr.env`` in its terminal.
- **camera_oak_plugin fails to start with "symbol lookup error: ... undefined symbol: ..."** — a
  ROS 2 setup sourced in that terminal puts a DepthAI installed with ROS on ``LD_LIBRARY_PATH``,
  ahead of the one the plugin was built with. Start the camera plugin in a terminal without ROS
  sourced.
- **"POSE_ENGINE_CUVSLAM is ON, but ... which libcuvslam.so names, is not in ..."** at
  configuration — CMake did not find a CUDA library that cuVSLAM needs. Point ``CUDAToolkit_ROOT``
  at a CUDA Toolkit that has it, or ``CUVSLAM_CUDA_LIBRARY_DIR`` at a directory holding it; see
  the :code-file:`README <src/plugins/pose_provider/README.md>`.

How it works
------------

A run goes through five states: **Preparing** (waiting for the camera, then setting up the
engine), **Ready**, **Running**, **Draining** (after a stop request, the engine finishes the frames
it accepted) and **Finished**. The plugin starts the run as soon as the engine is ready.

For each stereo pair while running, Pose Provider converts color to gray, downscales if asked,
copies or undistorts each image into the form the engine takes, and offers the pair to the engine.
When the engine is busy and its image slots are full, the pair is dropped and counted.

.. code-block:: text
   :class: code-100col

   src/plugins/pose_provider/
   ├── app/            — the plugin executable: command line, signals, the run loop
   ├── camera_input/   — the camera input interface
   ├── camera_reader/  — the camera input over the camera plugins' reader
   ├── core/           — one run: states, setup, input preparation, OpenXR output, run log
   ├── engine_api/     — the engine interface that every adapter implements
   ├── engines/
   │   ├── cuvslam/    — the cuVSLAM adapter and its tracking checks
   │   └── stub/       — an adapter with no engine, for tests and as a template
   └── undistort/      — undistortion to a pinhole for engines that take no lens model

To add another engine, follow "Write an adapter" in the
:code-file:`README <src/plugins/pose_provider/README.md>`.

Tests
-----

:code-dir:`tests/cpp/plugins/pose_provider <tests/cpp/plugins/pose_provider>` runs without a
camera. With the cuVSLAM adapter, ``pose_provider_cuvslam_tests`` adds cases that run cuVSLAM on
synthetic stereo images; they need a GPU, and ``-L gpu`` selects them. Leave that target out of a
build without the adapter:

.. code-block:: bash

   cmake --build build --target pose_provider_tests pose_provider_cuvslam_tests
   ctest --test-dir build -L pose_provider --output-on-failure

.. _pose-provider-cuvslam:

cuVSLAM
-------

The command in :ref:`pose-provider-setup` downloads the cuVSLAM
`17.0.1 <https://github.com/nvidia-isaac/cuVSLAM/releases/tag/v17.0.1>`__ C++ SDK release for the
selected CUDA major version (13 by default), checks its SHA-256 and unpacks it into ``--prefix``.

cuVSLAM is not part of Isaac Capture and is not distributed with it; the plugin links it from that
directory, and nothing installs or packages it. It is licensed under the
`NVIDIA Community License <https://github.com/nvidia-isaac/cuVSLAM/blob/v17.0.1/LICENSE>`__, dated
February 25, 2026, which includes a restriction to NVIDIA Platforms; ``--accept-license`` accepts
it. The Apache-2.0 license of Isaac Capture does not apply to cuVSLAM. Read
:ref:`pose-provider-external-materials` before running the script.

.. _pose-provider-external-materials:

External materials
------------------

The cuVSLAM script retrieves software from its own project, which keeps its own license; the
Apache-2.0 license of Isaac Capture does not apply to it.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses, or interacts with external
materials. These materials are not distributed with the software and are governed by their own
terms, conditions, and licenses. You are solely responsible for identifying, reviewing, and
complying with those requirements, and for verifying the security, integrity, and suitability of
the materials for your use case.

This software is provided "AS IS", without warranty of any kind. The author makes no
representations or warranties regarding external materials and assumes no liability for any
losses, damages, liabilities, or legal consequences arising from your use of, or inability to use,
the software or those materials. Use the software and external materials at your own risk.

.. _cuVSLAM: https://github.com/nvidia-isaac/cuVSLAM
