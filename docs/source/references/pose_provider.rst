.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Pose Provider
=============

Pose Provider is a plugin that tracks a stereo camera: it reads the camera's images and publishes
the camera's 6-DoF pose for each frame the engine tracks, for any Isaac Capture application to
read. The pose comes from a pose estimation engine, which Pose Provider runs through an adapter, so
any engine works once it has one. The supported engine is `cuVSLAM`_: its adapter comes with the
plugin, and this guide uses it.

Use it for a camera on something that moves, such as a headset, a robot's head or a hand-held
rig, when you need to know where that camera was for each frame.

This page shows how to set it up and try it with an OAK-D or a ZED Mini. The plugin lives at
:code-dir:`src/plugins/pose_provider/ <src/plugins/pose_provider>`; its
:code-file:`README <src/plugins/pose_provider/README.md>` covers run options, camera input,
pose output, run log fields, the engine interface and how to add another engine.

How it fits together
--------------------

.. figure:: /_static/pose-provider-flow.svg
   :alt: A camera plugin serves stereo frames to Pose Provider and to other readers. Pose Provider runs a pose engine through its adapter and publishes poses on an se3_tracker collection over OpenXR, optionally writing a run log. Applications, se3_printer and MCAP recordings read the poses.
   :width: 100%

- A **camera plugin** owns the camera and serves its frames to several readers on the same
  machine, so another application can show or record the camera while Pose Provider tracks it.
- **Pose Provider** prepares each stereo pair for the engine, runs the engine through its adapter,
  and publishes each pose as an ``se3_tracker`` sample on a collection that you name.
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
- An **OAK-D** stereo camera on USB 3 with DepthAI 3 installed as
  :ref:`the OAK camera page <oak-camera-oak>` describes, or a **ZED Mini** with the `ZED SDK`_
  installed, attached to the machine that runs Pose Provider.
- An **OpenXR runtime** for the poses to go through. This guide uses the
  :doc:`CloudXR service </references/cloudxr>`. No headset is needed.

Setup
-----

Run every command from the repository root.

1. **Isaac Capture.** Build it from source and install its wheel into ``.venv``, following
   :doc:`/development/build_from_source/index` through
   :ref:`step 4 <build-from-source-install-package>`. The wheel gives you the CloudXR service.

2. **The pose engine.** Install cuVSLAM, the engine whose adapter comes with Pose Provider. It is
   not part of Isaac Capture and is not distributed with it. This command downloads its C++ SDK
   release, checks its SHA-256 and unpacks it into ``--prefix``, a directory outside this checkout;
   on a machine with the CUDA 12 Toolkit, add ``--cuda=12``:

   .. code-block:: bash

      src/plugins/pose_provider/engines/cuvslam/build_cuvslam.sh \
          --accept-license --prefix=$HOME/cuvslam

   cuVSLAM is licensed under the
   `NVIDIA Community License <https://github.com/nvidia-isaac/cuVSLAM/blob/v17.0.1/LICENSE>`__,
   which ``--accept-license`` accepts; the Apache-2.0 license of Isaac Capture does not apply to
   it. Before running the script, read the notice and disclaimer under **External materials**
   in the :code-file:`Pose Provider README <src/plugins/pose_provider/README.md>`.

3. **The plugins.** Build Pose Provider with the cuVSLAM adapter, the OAK-D camera plugin and the
   pose printer:

   .. code-block:: bash

      cmake -B build -DBUILD_PLUGIN_POSE_PROVIDER=ON \
          -DPOSE_ENGINE_CUVSLAM=ON -DCUVSLAM_ROOT=$HOME/cuvslam \
          -DBUILD_PLUGIN_CAMERA_OAK=ON -DCMAKE_PREFIX_PATH=$HOME/depthai
      cmake --build build \
          --target pose_provider_plugin camera_oak_plugin se3_printer

   For a ZED Mini, use ``-DBUILD_PLUGIN_CAMERA_ZED=ON`` and the target ``camera_zed_plugin`` in
   place of the OAK-D's options and target, or add them to build both; CMake finds the ZED SDK
   under ``ZED_SDK_ROOT`` or in ``/usr/local/zed``, and skips the plugin with a warning without it.

4. **The OAK-D udev rule.** Without it, DepthAI cannot open the device. Install it once, then
   unplug and reconnect the camera:

   .. code-block:: bash

      echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' \
          | sudo tee /etc/udev/rules.d/80-movidius.rules
      sudo udevadm control --reload-rules && sudo udevadm trigger

Tracking an OAK-D
-----------------

Use three terminals, each with ``.venv`` active.

**Terminal 1 — the OpenXR runtime and the camera.** Start the CloudXR service, which keeps running
in the background (``--accept-eula`` is needed on the first start only), load its environment, and
start the camera plugin with a camera called ``head`` at 1280x800 and 30 frames a second:

.. code-block:: bash

   python -m isaaccapture.cloudxr.service start --accept-eula
   source ~/.cloudxr/run/cloudxr.env
   ./build/src/plugins/camera_oak/app/camera_oak_plugin \
       --camera=head:width=1280,height=800,fps=30

The service's default device profile, ``Quest3``, gives the runtime an OpenXR system with no
headset connected, which is all Pose Provider needs. The camera plugin warns when the OAK-D is not
on USB 3, where it drops frames.

**Terminal 2 — Pose Provider.** Load the CloudXR environment and track the camera group ``head``,
here from the ``oak`` camera plugin instance. Publish poses to ``pose_run1`` and write a run
log in ``$HOME/pose_runs/run1``:

.. code-block:: bash

   source ~/.cloudxr/run/cloudxr.env
   mkdir -p $HOME/pose_runs/run1
   ./build/src/plugins/pose_provider/pose_provider_plugin \
       --camera-source=head:instance=oak --output-collection=pose_run1 \
       --episode-dir=$HOME/pose_runs/run1

Aim the camera at a textured scene and hold it still for about a second while the engine starts.
**You should see** the plugin subscribe to the camera, become ready and start running:

.. code-block:: text
   :class: code-100col

   Subscribed to camera group 'head', session ...: left eye 'head/left', right eye ...
   Ready: ... left eye 'head/left' (GLOBAL shutter, capture moment EXPOSURE_END) as stream 0:
   undistorted by factor ..., field of view ...
   Running

**Terminal 3 — the poses.** Read the collection with the pose printer:

.. code-block:: bash

   source ~/.cloudxr/run/cloudxr.env
   ./build/examples/schemaio/se3_printer pose_run1

**You should see** about 30 lines a second, one per check for the newest pose, with positions in
meters once the engine tracks; a printer that starts before then shows ``[tracking lost]`` first.
Move the camera and watch them change:

.. code-block:: text

   Sample 429 pos=[-0.001, -0.000, -0.001] quat(xyzw)=[0.001, -0.000, 0.001, 1.000]

Stop in this order with ``Ctrl+C``: the printer (it also stops by itself after 1000 lines), then
Pose Provider, then the camera plugin. **You should see** Pose Provider drain and exit with 0,
ending with ``Finished; frames lost 0, frames dropped 0; ...``. A failed run logs
``Run failed (COMPONENT): REASON`` and exits with 1; see `Troubleshooting`_.

The CloudXR service keeps running for the next run; ``python -m isaaccapture.cloudxr.service stop``
stops it.

**No camera?** The synthetic camera plugin checks the setup without hardware. Build the target
``camera_synthetic_plugin``, start it in place of the OAK-D, and track ``--camera-source=head``:

.. code-block:: bash

   ./build/src/plugins/camera_synthetic/app/camera_synthetic_plugin --camera=head:fps=30

Its frames are a fixed pattern that the engine cannot track, so every sample shows
``[tracking lost]``.

Tracking a ZED Mini
-------------------

The steps are those of `Tracking an OAK-D`_, with the ZED camera plugin in place of the OAK-D's.

**Terminal 1.** Start the CloudXR service and load its environment as for the OAK-D, then start
the ZED camera plugin with a camera called ``head`` at 1280x720 and 60 frames a second:

.. code-block:: bash

   ./build/src/plugins/camera_zed/app/camera_zed_plugin \
       --camera=head:resolution=hd720,fps=60

The frames stay on the GPU, the plugin's default, and Pose Provider copies each one to host
memory, so it must see that GPU: give both plugins the same ``CUDA_VISIBLE_DEVICES``, or none.
Set it on the plugin commands only: the CloudXR service can fail to start with it set.

**Terminal 2.** Track the group ``head`` of the ``zed`` camera plugin:

.. code-block:: bash

   source ~/.cloudxr/run/cloudxr.env
   mkdir -p $HOME/pose_runs/zed1
   ./build/src/plugins/pose_provider/pose_provider_plugin \
       --camera-source=head:instance=zed \
       --output-collection=pose_zed1 --episode-dir=$HOME/pose_runs/zed1

**You should see** both eyes copied from the GPU, and the ZED Mini's rolling shutter with an
unknown capture moment:

.. code-block:: text
   :class: code-100col

   Subscribed to camera group 'head', session ...: left eye 'head/left' (on a GPU, copied to host
   memory for each frame), right eye ...
   Ready: ... left eye 'head/left' (ROLLING shutter, capture moment UNKNOWN) as stream 0:
   BT.601 luma from BGRA8, copied, field of view ...
   Running

**Terminal 3** and stopping are as for the OAK-D, with the collection ``pose_zed1``.

Options
-------

Use ``--camera-source`` to select the camera group and ``--output-collection`` to name
the collection that receives the poses. Both are required. Use ``instance=`` to select
one camera plugin, or Pose Provider asks every camera plugin of this user.

For a run log, give ``--episode-dir`` the absolute path of an existing directory.
Use a new collection and a new log directory for each run.

Either plugin may start first. Pose Provider waits for the camera for up to 30 s by default
and logs what it is waiting for. Stop Pose Provider first, because stopping or restarting
the camera plugin fails the run.

Run the plugin with ``--help`` to list its options. **Run** and **Camera input** in the
:code-file:`Pose Provider README <src/plugins/pose_provider/README.md>` cover the options,
camera and stream selection, supported formats and image preparation.

Reading the poses
-----------------

Poses are relative to the run's map, not the OpenXR session space. The run starts at the
origin, and a camera tilted at the first tracked pose tilts the map with it.

A skipped or dropped frame gets no sample. Live readers see only the newest pose without
its time, so they can repeat or skip poses. To match poses to frames, use a
:doc:`recording of the collection </references/mcap_record_replay>`, which keeps every sample
with its time.

**Reading the poses** in the :code-file:`Pose Provider README <src/plugins/pose_provider/README.md>`
links to the C++ reader, shows the Python reader and explains the coordinate frames,
validity and capture times.

Tracking
--------

How well a run tracks depends on the engine and on what the camera sees.

- **Start-up.** Until the engine reports that it tracks, samples are invalid and carry an
  identity pose. Hold the camera still and aim it at a textured, well-lit scene while it starts.
- **Lost tracking.** An engine error or anything the adapter treats as one ends the run.
  With cuVSLAM this includes losing tracking, a pose jump faster than a camera can move or
  even one frame with nothing to track, as with covered lenses, a blank surface or overexposure.
- **Missing frames.** cuVSLAM can miss a turn across a gap, so a capture more than 125 ms
  after the previous one ends the run. A camera at 8 frames per second or slower cannot
  be tracked with it.
- **Recovery.** Nothing restarts a failed run. Start a new run, which starts a new map.
- **A valid pose can still be wrong.** Even a shorter gap during a fast turn or a dark, noisy
  image can throw poses off for the rest of the run. Applications that must catch this need
  their own check.
- **Drift.** Move steadily because blurred images track poorly, and expect drift with
  distance unless the engine closes loops. With ``--engine-settings='mode=slam'``, cuVSLAM
  closes loops and moves the pose in one step at each closure, however large, without
  ending the run.

With ``--episode-dir``, the run log ``pose_metadata.mcap`` includes the camera's calibration
but no images or poses. **Run log** in the
:code-file:`Pose Provider README <src/plugins/pose_provider/README.md>` describes the camera
and engine setup, per-frame records and final summary. **cuVSLAM adapter** covers start-up,
lost tracking and loop closure.

Troubleshooting
---------------

A failed run logs ``Run failed (COMPONENT): REASON``; the reason says what to fix. The common ones:

- **"Waiting for camera group 'head': ..."**, then **"Run failed (CameraInput): no camera source
  description within the startup timeout"** — start the camera plugin, and check that the group
  and the plugin instance named by ``instance=`` in ``--camera-source`` match it.
- **"Environment variable NV_CXR_RUNTIME_DIR is not set"**, from Pose Provider or the printer —
  load ``~/.cloudxr/run/cloudxr.env`` in that terminal.
- **"Run failed (Output): ... XR_ERROR_FORM_FACTOR_UNAVAILABLE"** — the runtime has no OpenXR
  system yet. Right after ``service start`` it may still be starting: run the plugin again. A
  device profile named ``auto-*`` has no system until a headset connects; use a fixed one, such as
  the default ``Quest3``.
- **The printer shows only "[tracking lost]"**, or **"Run failed (Engine): ... lost tracking"** —
  see `Tracking`_: aim at a textured, well-lit scene, hold still at start, and start a new run. If
  the reason says an image group came too long after the previous one, frames were missing or the
  camera runs at 8 frames per second or slower. The ``Finished`` line that follows counts the
  frames lost and dropped, but not captures the camera skipped without numbering them. If the
  reason says the engine found no landmarks, the view had nothing to track: uncover the lenses, or
  aim away from a blank surface or a bright light.
- **"Run failed (Engine): ... jumped farther from the previous one than a camera can move in
  that time"** — this often happens when a lens is covered while the engine tracks. Uncover the
  lenses and start a new run.
- **camera_oak_plugin fails to start with "symbol lookup error: ... undefined symbol: ..."** — a
  ROS 2 setup sourced in that terminal puts a DepthAI installed with ROS on ``LD_LIBRARY_PATH``,
  ahead of the one the plugin was built with. Start the camera plugin in a terminal without ROS
  sourced.

.. _cuVSLAM: https://github.com/nvidia-isaac/cuVSLAM
.. _ZED SDK: https://www.stereolabs.com/developers/release
