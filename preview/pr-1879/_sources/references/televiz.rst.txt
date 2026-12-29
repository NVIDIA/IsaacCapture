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

One command runs both views. Choose a camera list for the fixed view or a stereo
camera config for the stabilized view. With cuVSLAM installed to track the camera,
a list with one local stereo camera on a flat plane can also
:ref:`run stabilized <televiz-stabilize-a-list>`.

Use ``--check`` to see which view will run and why. The :code-file:`Televiz README
<examples/televiz/README.md>` compares the two config forms and shows how to keep
a stereo camera list fixed.

The example lives at :code-dir:`examples/televiz/ <examples/televiz>` and draws with the
:doc:`visualization module </development/visualization>`. It does not send robot commands or
record demonstrations; see `Next steps`_ for those.

.. note::

   **Coming from** ``camera_viz``? This example replaces it, and its fixed view is what
   ``camera_viz`` showed. The script ``examples/camera_viz/camera_viz.sh`` is now
   ``examples/televiz/televiz.sh``, the module ``isaaccapture_examples.camera_viz`` is now
   ``isaaccapture_examples.televiz``, and ``deploy`` copies the sender to ``~/televiz_cameras``
   on the robot, no longer ``~/camera_viz``. Your configs are read as before.

.. _televiz-how-it-works:

The fixed view shows one surface per camera. The stabilized view matches each
image to the camera's orientation at the same time. See **How it works** in the
:code-file:`Televiz README <examples/televiz/README.md>` for the source tree,
the camera, tracker and view stages, and the camera list viewer.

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

.. Links to sections of the former single-page guide: each goes on to the section's new page.

.. raw:: html

   <script>
   (function () {
     var moved =
       {"a-camera-list-s-configuration": "televiz/fixed_view.html#televiz-list-configuration",
       "aiming-an-equirect": "televiz/fixed_view.html#aiming-an-equirect",
       "camera-cloudxr-runtime": "televiz/setup.html#camera-cloudxr-runtime",
       "camera-streaming-controls": "televiz/fixed_view.html#camera-streaming-controls",
       "camera-streaming-external-venv": "televiz/setup.html#camera-streaming-external-venv",
       "camera-streaming-first-session": "televiz/fixed_view.html#camera-streaming-first-session",
       "camera-streaming-jetson-cuda": "televiz/setup.html#camera-streaming-jetson-cuda",
       "camera-streaming-live-camera": "televiz/fixed_view.html#camera-streaming-live-camera",
       "camera-streaming-oakd-usb": "televiz/setup.html#camera-streaming-oakd-usb",
       "camera-streaming-sources": "televiz/setup.html#camera-streaming-sources",
       "camera-streaming-troubleshooting": "televiz/setup.html#camera-streaming-troubleshooting",
       "camera-streaming-web-client": "televiz/setup.html#camera-streaming-web-client",
       "cloudxr-runtime-flags": "televiz/setup.html#camera-cloudxr-runtime", "command-overview":
       "televiz/setup.html#command-overview", "configuration":
       "televiz/stabilized_view.html#televiz-configuration", "controller-bindings":
       "televiz/fixed_view.html#camera-streaming-controls", "cuvslam":
       "televiz/setup.html#televiz-cuvslam", "display-modes":
       "televiz/setup.html#televiz-display-modes", "display-surfaces":
       "televiz/fixed_view.html#televiz-untracked-view",
       "first-run-a-drawn-room-no-camera-required":
       "televiz/stabilized_view.html#televiz-first-run", "first-run-without-tracking-a-recording":
       "televiz/fixed_view.html#recorded-camera-streaming", "how-it-works": "#televiz-how-it-works", "first-session-checklist":
       "televiz/fixed_view.html#camera-streaming-first-session", "jetson-argus-gmsl-cameras":
       "televiz/setup.html#jetson-argus-gmsl-cameras", "jetson-cuda-prerequisites":
       "televiz/setup.html#camera-streaming-jetson-cuda", "oak-d": "televiz/setup.html#oak-d",
       "oak-d-usb-permissions": "televiz/setup.html#camera-streaming-oakd-usb", "on-a-jetson":
       "televiz/setup.html#televiz-jetson", "placement-and-lock-modes":
       "televiz/fixed_view.html#televiz-fixed-placement", "recenter":
       "televiz/stabilized_view.html#televiz-recenter", "recorded-camera-streaming":
       "televiz/fixed_view.html#recorded-camera-streaming", "requirements":
       "televiz/setup.html#requirements", "running-with-a-real-camera":
       "televiz/stabilized_view.html#televiz-stabilized-cameras", "setup":
       "televiz/setup.html#televiz-setup", "setup-flags":
       "televiz/setup.html#televiz-cameras-setup", "statistics":
       "televiz/stabilized_view.html#televiz-statistics", "status-panel":
       "televiz/fixed_view.html#televiz-status-panel", "stereo-plane-distance":
       "televiz/fixed_view.html#stereo-plane-distance", "supported-sources":
       "televiz/setup.html#televiz-cameras", "televiz-cameras":
       "televiz/setup.html#televiz-cameras", "televiz-cameras-setup":
       "televiz/setup.html#televiz-cameras-setup", "televiz-configuration":
       "televiz/stabilized_view.html#televiz-configuration", "televiz-controls":
       "televiz/stabilized_view.html#televiz-controls", "televiz-cuvslam":
       "televiz/setup.html#televiz-cuvslam", "televiz-cuvslam-from-source":
       "televiz/setup.html#televiz-cuvslam-from-source", "televiz-display-modes":
       "televiz/setup.html#televiz-display-modes", "televiz-first-run":
       "televiz/stabilized_view.html#televiz-first-run", "televiz-headset-after-source-build":
       "televiz/setup.html#televiz-headset-after-source-build", "televiz-jetson":
       "televiz/setup.html#televiz-jetson", "televiz-list-configuration":
       "televiz/fixed_view.html#televiz-list-configuration", "televiz-own-recording":
       "televiz/stabilized_view.html#televiz-own-recording", "televiz-placement":
       "televiz/stabilized_view.html#televiz-placement", "televiz-recenter":
       "televiz/stabilized_view.html#televiz-recenter", "televiz-setup":
       "televiz/setup.html#televiz-setup", "televiz-setup-own-environment":
       "televiz/setup.html#televiz-setup-own-environment", "televiz-statistics":
       "televiz/stabilized_view.html#televiz-statistics", "televiz-status-panel":
       "televiz/fixed_view.html#televiz-status-panel", "televiz-tracker-modes":
       "televiz/stabilized_view.html#televiz-tracker-modes", "televiz-troubleshooting":
       "televiz/setup.html#televiz-troubleshooting", "televiz-untracked-view":
       "televiz/fixed_view.html#televiz-untracked-view",
       "tracked-or-untracked-which-one-a-config-runs": "#televiz-camera-lists", "tracker-modes":
       "televiz/stabilized_view.html#televiz-tracker-modes", "troubleshooting":
       "televiz/setup.html#televiz-troubleshooting", "untracked-usb-oak-d-zed-and-jetson-cameras":
       "televiz/fixed_view.html#camera-streaming-live-camera",
       "using-an-external-virtual-environment": "televiz/setup.html#televiz-setup-own-environment",
       "web-client-for-camera-visualization": "televiz/setup.html#camera-streaming-web-client",
       "your-own-recording": "televiz/stabilized_view.html#televiz-own-recording", "zed":
       "televiz/setup.html#zed", "sharing-the-xr-session-with-teleopsession":
       "../development/visualization.html#sharing-the-xr-session"};
     var section = window.location.hash.slice(1);
     if (Object.prototype.hasOwnProperty.call(moved, section)) {
       window.location.replace(moved[section]);
     }
   })();
   </script>
