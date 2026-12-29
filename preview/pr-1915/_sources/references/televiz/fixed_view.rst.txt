.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Fixed view
==========

The fixed view places any number of cameras in front of you, one surface per camera:
single-view cameras, recordings, panoramas, and cameras streamed from a robot to a
workstation. Nothing is tracked, so it needs no cuVSLAM: only the :doc:`setup <setup>`.

Its config is a **camera list**, in :code-dir:`examples/televiz/configs/fixed/
<examples/televiz/configs/fixed>`. A camera list is the form of the ``camera_viz`` example of
earlier releases; its configs run here unchanged (in a headset on a Jetson Orin each camera
needs ``compositor: builtin`` to use the visualization module's compositor):

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/multi_camera.yaml

.. _recorded-camera-streaming:

First run: a recording, no camera
---------------------------------

:code-file:`configs/fixed/replay.yaml <examples/televiz/configs/fixed/replay.yaml>` replays
a test clip through the same path a live camera uses. Fetch the clip with
Git LFS if your checkout holds only its pointer, then run:

.. code-block:: bash

   git lfs pull --include="examples/televiz/cameras/test_data/recording.mp4"
   python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/replay.yaml                 # XR headset (default)
   python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/replay.yaml --mode window   # desktop window instead

In XR mode, open the printed client URL in the headset's browser, accept the host's
certificate, and click **Connect** (:ref:`connect-xr-headset`). On a Jetson Orin see
:ref:`televiz-jetson` first.

**You should see** the source come up, a live status panel, and the clip looping on a plane::

   [video] opening...
   [video] connected
   [video] streaming
   televiz_cameras  xr · local · 1 camera

To play a file of your own, see `Your own recording`_.

.. _camera-streaming-first-session:

In the headset, check:

- **Playback:** one plane is visible and the clip loops, the same image in both eyes.
- **Lazy recentering:** look more than 45° away for about a second; the plane glides back in
  front of you.
- **Controllers:** right-stick click recenters, ``A`` changes the lock mode, ``Y`` restores
  the config.

Stay connected for two minutes: the picture keeps updating with no freezing, flicker or wrong
colors. If a check fails, see :ref:`televiz-troubleshooting`.

.. _camera-streaming-live-camera:

Live cameras
------------

Set the camera up first (:ref:`televiz-cameras`). Keep ``source: local`` to open it on
this machine. Edit the device, resolution and frame rate in the camera's config, then run it.

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/v4l2.yaml     # or oakd.yaml / zed.yaml / argus_shw5g.yaml

**You should see** the startup lines with the camera's tag (``[v4l2]``, ``[oakd]``, ``[zed]``,
``[argus]``) and the live feed, one plane per entry of the list. A node without the configured
resolution logs ``requested 1920x1080, got 1280x720`` with ``0.0 submit/s`` (no frames submitted).

``v4l2.yaml`` defaults to a ZED Mini's 2560×720 UVC mode, which shows the packed side-by-side
image on one plane. For per-eye stereo use ``zed.yaml``. It selects the ZED source
(``type: zed``) and sends each eye its own image (``stereo: true``).

Your own recording
------------------

In :code-file:`configs/fixed/replay.yaml
<examples/televiz/configs/fixed/replay.yaml>` point ``path`` at a file OpenCV's FFmpeg
backend reads (mp4, mkv or webm). Relative paths start at the YAML file's directory.
A missing or unreadable file fails at once. Run the replay command again.

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/replay.yaml

See **Your own recording** in the :code-file:`fixed view guide
<examples/televiz/cameras/fixed_view.md>` for looping or holding the last frame,
using the file's native rate and splitting a side-by-side recording into eyes.

To show cameras that are captured on another machine, see :doc:`/references/camera_streaming`.

.. _televiz-untracked-view:

Display surfaces
----------------

Each camera gets a flat plane by default. For wide or panoramic sources, use a curved
surface in XR. The :code-file:`fixed view guide <examples/televiz/cameras/fixed_view.md>`
describes the shapes, how to size the curved arc and which shapes support lock modes.

Aiming an equirect
^^^^^^^^^^^^^^^^^^

A panoramic sphere ignores lock modes. Click the right stick to center the
panorama on your view. ``Y`` restores the heading from the YAML.
The :code-file:`fixed view guide <examples/televiz/cameras/fixed_view.md>` explains
how to set the initial heading and pan live.

.. _televiz-fixed-placement:

Placement and lock modes
------------------------

By default the surface glides back in front of you when you look or move away.
The :code-file:`fixed view guide <examples/televiz/cameras/fixed_view.md>` describes
how each lock mode follows you and how to set the distance and size.

.. _camera-streaming-controls:

Controller bindings
-------------------

In the headset, changes apply to every camera at once. They leave the YAML unchanged,
and ``Y`` restores its values.

.. _id1:

The :code-file:`fixed view guide <examples/televiz/cameras/fixed_view.md>` shows the
controller layout, what each input changes and how to configure the controls and
in-headset readout.

Stereo plane distance
^^^^^^^^^^^^^^^^^^^^^

In the camera's entry under ``display.placements``, ``stereo_plane_distance_cm`` sets the
gap between the eyes' planes in centimetres. At zero, the default if you leave the key
out, both eyes share one plane.

Push the right stick left or right to adjust the gap. Widening it pushes the scene back.
The gap is separate from the camera's lens baseline and has no effect on a panoramic sphere.
The :code-file:`fixed view guide <examples/televiz/cameras/fixed_view.md>` explains
how to adjust the gap and read the suggested value.

Recenter
^^^^^^^^

Recentering puts the surfaces back in front of you: click the right stick. The fixed view
reads no keys; the space key recenters the :ref:`stabilized view <televiz-recenter>`.

.. _televiz-list-configuration:

Configuration
-------------

With cuVSLAM installed, a list with exactly one local stereo camera on a flat
plane can :ref:`run stabilized <televiz-stabilize-a-list>`. Add ``pose: {type: none}``
at the top level to keep it fixed. Use ``--check`` to see which view will run.

See **Configuration** in the :code-file:`fixed view guide
<examples/televiz/cameras/fixed_view.md>` for an abbreviated camera list with
source, streaming, display and placement settings.

.. _televiz-status-panel:

Status panel
------------

The terminal shows a live snapshot of the view and camera feeds. The
:code-file:`fixed view guide <examples/televiz/cameras/fixed_view.md>` shows a sample
panel and explains the stereo gaps, missing fields and output when stderr is not a terminal.
