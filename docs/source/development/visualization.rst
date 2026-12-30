.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Visualization Module
====================

``isaaccapture.viz`` is the shared visualization module for Isaac Capture. It composites what the
operator sees — camera and sensor feeds, plus 3D rendered content such as gsplat or nvblox — and
presents it in stereo to an XR headset over :doc:`CloudXR </references/cloudxr>`. Desktop-window and
offscreen output are also available, mainly for development and debugging.

This module was named Televiz in earlier releases.

The **compositor** consumes GPU frames and assembles them into a final image. Camera capture,
decode, and network transport live in the application (see :doc:`/references/televiz`).

The Python API exposes the C++ compositor through a pybind11 binding. See `C++ API`_.

.. contents:: On this page
   :local:
   :depth: 2

Installation
------------

The module ships inside the ``isaaccapture`` wheel — install it from PyPI:

.. code-block:: bash

   pip install isaaccapture

The quick start passes a CuPy array, and the plain wheel does not install CuPy. On Linux it
comes with the ``cloudxr`` extra:

.. code-block:: bash

   pip install "isaaccapture[cloudxr]"

The published wheels (Linux x86_64 / aarch64, CPython 3.11–3.13) bundle the compiled
``isaaccapture.viz`` module, so **no source build is required**. Verify with:

.. code-block:: python

   import isaaccapture.viz as viz

You only need to :doc:`build from source </development/build_from_source/index>` when
developing Isaac Capture itself — that build enables the module automatically when Vulkan and the
CUDA Toolkit are detected. ``glslangValidator`` is additionally required to compile the shaders:
if it is missing, configuration fails rather than quietly dropping the module — install it, or
pass ``-DBUILD_VIZ=OFF`` to disable the module.

Overview
--------

The central object is :code-file:`VizSession <src/viz/session/cpp/inc/viz/session/viz_session.hpp>`,
which owns the Vulkan context, the display target, the OpenXR session (in XR mode), and a registry
of **layers**. Content producers submit GPU buffers to layers; the session composites every layer
into one frame each time you call ``render()``.

A session holds any number of texture layers for camera feeds and panoramas, or one projection
layer for a rendered 3D scene. You cannot mix the two. See `Layers`_ to choose a surface.

Display modes
-------------

Choose one of the :code-file:`display modes in the session guide <src/viz/session/README.md>`.

* **XR** presents a stereo view to a headset and requires a running OpenXR runtime such as CloudXR.
* **Window** tiles layers in a desktop window, preserving their aspect ratios. Stereo layers show
  the left eye.
* **Offscreen** renders to an internal target for tests and headless rendering.

Quick start
-----------

Render one frame offscreen without a display or headset. The result is a 1024 × 1024 image
in host memory. All symbols are imported from the top-level module.

.. code-block:: python

   import cupy as cp
   import isaaccapture.viz as viz

   # Select offscreen output. The width and height set the window or offscreen render size.
   viz_cfg = viz.VizSessionConfig()
   viz_cfg.mode = viz.DisplayMode.kOffscreen
   viz_cfg.window_width = 1024
   viz_cfg.window_height = 1024

   # The factory validates the configuration and initializes Vulkan and the display backend.
   session = viz.VizSession.create(viz_cfg)

   # Name the flat camera layer and set the source texture size.
   layer_cfg = viz.QuadLayerConfig()
   layer_cfg.name = "cam"
   layer_cfg.resolution = viz.Resolution(1024, 1024)
   layer = session.add_quad_layer(layer_cfg)  # Register the layer with the session.

   # Submit an RGBA8 frame on the GPU at the layer's exact resolution.
   frame = cp.zeros((1024, 1024, 4), dtype=cp.uint8)
   layer.submit(frame)

   info = session.render()                # Wait, composite and present. Returns frame information.
   img = session.readback_to_host()       # HostImage with RGBA8 pixels. Read with numpy.asarray(img).

   session.destroy()                      # Release all session resources.

The session owns the layer. Don't keep the layer handle past the session's lifetime.

For a desktop window, set ``mode`` to ``DisplayMode.kWindow``. For a headset, use
``DisplayMode.kXr``. The XR runtime sets the per-eye resolution and ignores the window
dimensions. In both modes, use a `frame loop`_ and omit ``readback_to_host()``, which returns
pixels only in offscreen mode.

In XR, set the quad's `placement <quadlayer_>`_ (pose and size) before rendering the first
submitted frame. Adding the quad succeeds without placement, but rendering it raises an error.

.. _orin-openxr-composition:

.. note::

   **Jetson Orin, XR.** By default, ``openxr_composition = True`` lets the OpenXR runtime
   composite the quad, which shows a solid color or black in place of the submitted image.
   Until this is addressed in a future release, set ``openxr_composition = False`` so the
   module composites the quad itself:

   .. code-block:: python

      layer_cfg.openxr_composition = False

   Cylinder and equirect layers cannot opt out. In :doc:`/references/televiz` the
   same switch is YAML ``compositor: builtin`` (quads only).

Session configuration
---------------------

If no headset is available, XR session creation fails immediately by default. The
:code-file:`session guide <src/viz/session/README.md>` covers configuration fields and defaults
including the headset wait time, session creation and session states.

Layers
------

.. The numeric targets preserve the original local contents links for headings now in the table
   and the Python API summary.

.. list-table::
   :header-rows: 1
   :widths: 23 45 32

   * - Layer
     - Use
     - Guide
   * - .. _id11:
       .. _quadlayer:

       :code-file:`QuadLayer <src/viz/layers/cpp/inc/viz/layers/quad_layer.hpp>`
     - Flat mono or stereo camera feed. XR requires 3D placement.
     - :code-file:`Composition options and 3D placement <src/viz/layers/QuadLayer.md>`
   * - .. _id12:
       .. _cylinderlayer:

       :code-file:`CylinderLayer <src/viz/layers/cpp/inc/viz/layers/cylinder_layer.hpp>`
     - Wide-angle camera feed on a cylinder arc at a constant viewing distance (XR only).
     - :code-file:`Arc geometry and runtime support <src/viz/layers/CylinderLayer.md>`
   * - .. _id13:
       .. _equirectlayer:

       :code-file:`EquirectLayer <src/viz/layers/cpp/inc/viz/layers/equirect_layer.hpp>`
     - 360° or 180° panorama or VR video on the inside of a sphere (XR only).
     - :code-file:`Sphere geometry, runtime support and a panorama with a camera feed
       <src/viz/layers/EquirectLayer.md>`
   * - .. _id14:
       .. _projectionlayer:

       :code-file:`ProjectionLayer <src/viz/layers/cpp/inc/viz/layers/projection_layer.hpp>`
     - Full-view color and depth from an external 3D renderer using the current head pose.
     - :code-file:`Per-view buffers, resolution and rendering in the frame loop
       <src/viz/layers/ProjectionLayer.md>`

.. _openxr-composition-layers:

Composition model
^^^^^^^^^^^^^^^^^

OpenXR normally places and reprojects each texture layer. Runtime-composited layers have no
depth, so add backgrounds first. The :code-file:`layer guide <src/viz/layers/README.md>`
explains draw order, transparency, mipmaps and when the built-in compositor can draw a quad.

Shared configuration
^^^^^^^^^^^^^^^^^^^^

The :code-file:`shared configuration section <src/viz/layers/README.md>` covers texture size,
format, placement, stereo and transparency. For stereo, supply both eyes' buffers.

Submitting frames
^^^^^^^^^^^^^^^^^

Give each texture layer one producer and submit GPU-resident RGBA8 frames. Resize frames
before submission if their dimensions differ from the layer's resolution. The layer displays
the latest completed frame, dropping intervening frames if the producer is faster and repeating
the last frame if it is slower.

.. warning::

   Stereo submission copies both eyes on one CUDA stream. If either buffer was written on a
   different stream, synchronize that stream first or the eye can show torn or stale pixels
   without an error.

You can reuse the source buffer as soon as ``submit()`` returns because it waits for the copy
to finish. The :code-file:`frame submission section <src/viz/layers/README.md>` covers accepted
buffers, copying and how to synchronize streams.

Frame loop
----------

The :code-file:`frame loop guide <src/viz/session/FrameLoop.md>` shows how to render in one call
or read predicted view poses before submitting a frame.

If the renderer is slow, the XR runtime reprojects the last submitted frame at display rate.
In XR, if a visible projection layer skips a submission, it presents nothing for that frame so
stale color and depth do not appear under a new pose.

Performance and diagnostics
---------------------------

If the view stutters, call ``get_frame_timing_stats()`` to check the frame rate and missed
frames. Missed frames indicate GPU work over budget, while stale layers point to a capture
thread falling behind. The :code-file:`diagnostics section <src/viz/session/FrameLoop.md>`
explains the frame statistics and how to enable GPU timing, which otherwise reads zero.

Session state
-------------

When the XR runtime is stopping, the session submits empty frames. If starting or rendering a
frame raises an error because the session was lost, destroy and recreate it in the same process.

The :code-file:`session state section <src/viz/session/README.md>` describes state transitions
and how to check for a window-close request.

.. _sharing-the-xr-session:

Sharing the XR session
----------------------

Only one OpenXR session is allowed per process. When using ``TeleopSession`` with visualization,
let ``VizSession`` own that session so rendering and tracking share one CloudXR connection.
**If the shared session is lost, recreate both sessions.**

The :code-file:`XR session sharing guide <src/viz/session/SharingTheXRSession.md>` shows how
to request tracker extensions and pass the live OpenXR handles to Isaac Teleop in Python.

API reference
-------------

.. _id20:
.. _vizsession:
.. _id21:
.. _quadlayer-cylinderlayer-equirectlayer:
.. _id22:
.. _data-types:

The :code-file:`Python API reference <src/viz/python/README.md>` covers session methods,
texture layer controls, pixel buffers, poses and enums. In XR, ``head_pose_now()`` returns
the current head pose or ``None`` if tracking is lost.

C++ API
-------

The :code-file:`C++ API section <src/viz/README.md>` lists header paths and CMake targets
and explains how to add built-in and custom layers.

More information
----------------

- :doc:`/references/televiz` — the reference ``televiz``
  example built on this module
- :doc:`../teleop/teleop_session` — how ``TeleopSession`` works and how to share its OpenXR session
- :code-dir:`src/viz/ <src/viz>` — module source, organized as ``core`` / ``layers`` / ``session`` /
  ``xr`` / ``shaders`` / ``python`` sub-modules
