.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Televiz
=======

Televiz is an example that shows cameras in an XR headset. It has two views, and one setup
serves both.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Fixed view
      :link: televiz/fixed_view
      :link-type: doc

      .. figure:: ../_static/camera_viz_2d.gif
         :alt: Televiz with several camera feeds, one plane per camera
         :class: no-image-zoom

      Any number of cameras, each on its own surface placed in front of you: single-view
      cameras, recordings, panoramas, and cameras streamed from a robot.

   .. grid-item-card:: Stabilized view
      :link: televiz/stabilized_view
      :link-type: doc

      .. figure:: ../_static/televiz_headset.gif
         :alt: Televiz in a headset: a camera's picture that turns as the camera turns
         :class: no-image-zoom

      One stereo camera. The picture stays where the camera is looking: when a robot turns
      its head the picture moves with it, and when you turn your own head it stays put.

Start here
----------

1. :doc:`Set up <televiz/setup>` the example. One environment runs both views.
2. Run a view's first example, which needs no camera:
   :ref:`the fixed view <recorded-camera-streaming>` or
   :ref:`the stabilized view <televiz-first-run>`.
3. Set up :ref:`your camera <televiz-cameras>`, then run it from the view's page.

.. toctree::
   :maxdepth: 1
   :hidden:

   televiz/setup
   televiz/fixed_view
   televiz/stabilized_view

.. _televiz-camera-lists:

Which view a config runs
------------------------

One command runs both views, and the config file decides which:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - Fixed view
     - Stabilized view
   * - Config
     - A camera list, in :code-dir:`examples/televiz/cameras/configs/
       <examples/televiz/cameras/configs>`
     - :code-dir:`examples/televiz/configs/ <examples/televiz/configs>`
   * - Holds
     - Any number of cameras under ``cameras``
     - One stereo camera under ``source.camera``
   * - Needs cuVSLAM
     - No
     - Yes
   * - Guide
     - :doc:`televiz/fixed_view`
     - :doc:`televiz/stabilized_view`

``--check`` says which view a file runs, and why.

The example lives at :code-dir:`examples/televiz/ <examples/televiz>` and draws with the
:doc:`visualization module </development/visualization>`. It does not send robot commands or
record demonstrations; see `Next steps`_ for those.

.. note::

   **Coming from** ``camera_viz``? This example replaces it, and its fixed view is what
   ``camera_viz`` showed. The script ``examples/camera_viz/camera_viz.sh`` is now
   ``examples/televiz/televiz.sh``, the module ``isaaccapture_examples.camera_viz`` is now
   ``isaaccapture_examples.televiz``, and ``deploy`` copies the sender to ``~/televiz_cameras``
   on the robot, no longer ``~/camera_viz``. Your configs are read as before.

.. dropdown:: How it works

   A stabilized run is a pipeline of stages, each on its own thread, that hand each other the newest
   result: ``camera -> tracker -> view``. A camera list is run by the camera package's viewer.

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
              ├── viewer.py          — the viewer of a camera list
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

Next steps
----------

- :ref:`Stream cameras from a robot <split-mode>`.
- :ref:`Share the XR session with teleoperation <sharing-the-xr-session>` and map inputs with
  the :doc:`retargeting interface </references/retargeting/index>`.
- Control a physical SO-101 and record demonstrations with
  :doc:`LeRobot </integrations/lerobot/data_collection_real>`.
- Teleoperate a simulated SO-101 and record demonstrations with
  :doc:`Isaac Lab </integrations/lerobot/data_collection_sim>`.
- Read about the compositor underneath in :doc:`/development/visualization`.
