.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Stabilized view
===============

The stabilized view shows one stereo camera so that the picture stays where the camera is
looking. Televiz tracks the camera's orientation with `cuVSLAM`_ and shows the picture on a flat
plane that turns with the camera and moves with your head. When a robot turns its head, the
picture moves to where the robot now looks; when you turn your own head, it stays put.

The stabilization is 3DoF rotation only for now: the picture follows the camera's turns, not its
moves from place to place, which one flat image cannot show.

It needs the :doc:`setup <setup>` with :ref:`cuVSLAM added <televiz-setup-stabilized>`.

.. _televiz-first-run:

First run: a drawn room, no camera
----------------------------------

:code-file:`configs/stabilized/synthetic.yaml <examples/televiz/configs/stabilized/synthetic.yaml>` names no hardware:
the camera package draws a pair of eyes that turns slowly in a furnished room, and the tracker
follows it. Start without a display (``--mode none``), which needs no headset and opens no window.
The command stops after 10 seconds (``--max-runtime 10``) and prints stage rates and
latency every five seconds (``--stats 5``).

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/stabilized/synthetic.yaml \
       --mode none --max-runtime 10 --stats 5

**You should see** the camera and tracker each running at about 60 Hz. See
**Statistics** in the :code-file:`stabilized view guide
<examples/televiz/stabilized_view.md>` for the startup messages and sample readings.

Then run it in the headset, the default mode. On a Jetson Orin, run
:code-file:`configs/stabilized/synthetic_orin.yaml
<examples/televiz/configs/stabilized/synthetic_orin.yaml>` in its place: it selects the built-in
compositor (:ref:`televiz-jetson`):

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/stabilized/synthetic.yaml

The example attaches to the running CloudXR runtime, or starts one (accept the EULA on first
launch, or pass ``--accept-eula`` to accept without a prompt), and waits for the headset.
Connect it as in :ref:`connect-xr-headset`.

**You should see** an image plane 2 m in front of you that starts to swing left and right after
two seconds, as the drawn camera turns.

In the headset, check:

- **The plane follows the camera:** it swings left and right as the drawn camera turns.
- **Head movement:** turn your head; the plane stays where it is.
- **Leaning:** lean or step sideways; the plane comes with you. The stabilization is rotation
  only.
- **Recenter:** press space in the terminal, or click the right stick; the plane comes back in
  front of you.

Stay connected for two minutes: the picture keeps updating with no freezing, flicker or wrong
colors. If a check fails, see :ref:`televiz-troubleshooting`.

.. _televiz-stabilized-cameras:

Running with a real camera
--------------------------

Set the camera up first (:ref:`televiz-cameras`), then start from its config in
:code-dir:`configs/stabilized/ <examples/televiz/configs/stabilized>`.

- For a stereo ZED on USB, use ``zed.yaml``. The ZED SDK supplies calibration and the IMU.
- For an OAK-D on USB 3, use ``oakd.yaml``. It tracks the gray pair and shows the
  colour picture, which needs a model ending in 97. To show the gray pair on any
  OAK-D, set ``mode: stereo``.

See **Cameras and recordings** in the :code-file:`stabilized view guide
<examples/televiz/stabilized_view.md>` for camera modes and recording requirements.

Check it without a display for 30 seconds, then run it in the headset.

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/stabilized/zed.yaml \
       --mode none --max-runtime 30 --stats 5
   python -m isaaccapture_examples.televiz examples/televiz/configs/stabilized/zed.yaml

**You should see** an image plane 2 m in front of you, locked to the camera: turn your head and
it stays put, rotate the camera and it turns with it. With an IMU, hold the camera still for
the first two seconds while gravity is measured. A camera that delivers nothing ends the run
after 15 seconds with an error. When tracking is lost the picture stays where it is, and the
headset says ``tracking lost`` until it is back.

.. _televiz-own-recording:

Your own recording
^^^^^^^^^^^^^^^^^^

A stereo recording is one video with the left and the right eye side by side,
unrectified. In :code-file:`configs/stabilized/replay.yaml <examples/televiz/configs/stabilized/replay.yaml>` set
``source.camera.path`` to it and ``source.calibration`` to its calibration file, in the format
of :code-file:`configs/stabilized/calibrations/calibration_params.yaml
<examples/televiz/configs/stabilized/calibrations/calibration_params.yaml>`.
Use the width and height of one eye. No stereo recording is shipped.

See **Cameras and recordings** in the :code-file:`stabilized view guide
<examples/televiz/stabilized_view.md>` for the OpenCV calibration fields.
If you have one file per eye, join them first.

.. code-block:: bash

   ffmpeg -i left.mp4 -i right.mp4 -filter_complex hstack sbs.mp4

Run the recording in the headset.

.. code-block:: bash

   python -m isaaccapture_examples.televiz examples/televiz/configs/stabilized/replay.yaml

.. _televiz-stabilize-a-list:

Stabilizing a fixed-view config
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A :doc:`fixed view <fixed_view>` config can run stabilized as it is, without rewriting it in
this view's form. The file must list exactly one camera, a stereo one (a ZED, an OAK-D in a
stereo mode, or the drawn room), shown on a flat plane. The camera must be opened on this
machine (``source: local``) because the tracker reads the stereo calibration from the
camera itself.

1. Install cuVSLAM (:ref:`televiz-cuvslam`).
2. Remove ``pose: {type: none}`` if present. It keeps the view fixed. The shipped
   ``configs/fixed/zed.yaml`` and ``synthetic_room.yaml`` have it.

``--check`` prints which view a file runs, and why.

.. _televiz-placement:
.. _televiz-controls:
.. _televiz-recenter:

Placement and controls
----------------------

To bring the picture back in front of you, click the right stick or press **space**
in the run terminal or window. Keep the camera still for a moment while the
tracker restarts to clear drift and tilt.

After recentering the headset, recenter the example too. By default a recenter
changes only heading and position, so it cannot tilt the world.

.. _id1:

``Y`` resets the view. In head lock mode nothing is stabilized. The :code-file:`stabilized
view guide <examples/televiz/stabilized_view.md>` covers picture size, lock modes, the
controller layout and how to change the bindings.

.. note::

   Controllers worn for teleoperation already give their buttons a meaning. In a config for
   such a rig, leave ``bindings`` out, which binds nothing, or set ``hold: left_squeeze`` so
   that every binding acts only while the left grip is held.

.. _televiz-configuration:

Configuration
-------------

Start with a commented YAML in :code-dir:`configs/stabilized/
<examples/televiz/configs/stabilized>`. Relative paths start at the config's directory.
Unknown keys are errors. Use ``--check`` to print the resolved values.

See **Configuration** in the :code-file:`stabilized view guide
<examples/televiz/stabilized_view.md>` for the YAML settings, including how to show
a single colour image between the eyes.

.. _televiz-tracker-modes:

Tracker modes
^^^^^^^^^^^^^

Tracking with loop closure limits drift. With visual odometry alone, recenter
manually if the picture drifts. The :code-file:`stabilized view guide
<examples/televiz/stabilized_view.md>` compares drift in the two tracker modes.

.. _televiz-statistics:

Statistics
----------

Use ``--stats S`` to print each stage's rate and latency every ``S`` seconds.
``Hz`` is the steps a stage completed per second, ``work`` the processing time of a step,
and ``wait`` the rest of the step.
With a display, the age of the frame when rendering finishes gives the end-to-end
latency. See **Statistics** in the :code-file:`stabilized view guide
<examples/televiz/stabilized_view.md>` for sample output and what each field measures.

.. _cuVSLAM: https://github.com/nvidia-isaac/cuVSLAM
