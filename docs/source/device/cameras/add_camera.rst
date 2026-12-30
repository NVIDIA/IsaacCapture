.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _camera-interface-add-camera:

Add a New Camera
================

For a camera whose SDK has no plugin yet, create a camera plugin (C++ level). The SDK may be
a vendor's, such as the ZED SDK, or a camera framework of the platform, such as Argus or
SIPL on a Jetson; this page says SDK for both.

A camera plugin combines its capture code, the **backend**, with the camera library, which handles
the command line, the configuration file, the shared buffers, the readers,
and opening a camera again that went away. Readers work with the new plugin as they are, so
nothing changes in an application. Existing plugins include ``camera_v4l2``, ``camera_zed``,
``camera_oak``, ``camera_argus`` and ``camera_sipl``; see :doc:`index`.

Use one plugin per vendor or SDK, with one backend and at most one external camera SDK.
``camera_v4l2`` uses the Linux kernel interface. The **synthetic camera plugin** generates
its own images. Neither needs an SDK. Follow these five steps using the synthetic plugin
as a hardware-free reference.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Component
     - Code Location
   * - Backend and camera source
     - :code-file:`src/plugins/camera_synthetic/core/synthetic_backend.cpp`
   * - Plugin executable
     - :code-file:`src/plugins/camera_synthetic/app/main.cpp`
   * - Plugin manifest
     - :code-file:`src/plugins/camera_synthetic/plugin.yaml`
   * - ``Backend``, ``CameraSource``, ``FrameOutput``
     - :code-file:`src/core/camera/cpp/inc/camera/camera_source.hpp`
   * - ``OptionReader``
     - :code-file:`src/core/camera/cpp/inc/camera/options.hpp`
   * - Tests
     - :code-dir:`tests/cpp/plugins/camera_synthetic`
   * - Rules for every camera plugin
     - "Publishing cameras" in :code-file:`src/core/camera/AGENTS.md`


Step 1: Create the plugin from the template
-------------------------------------------

Copy :code-dir:`src/plugins/camera_synthetic` to ``src/plugins/camera_<name>``, without
``tools/`` and its ``add_subdirectory(tools)`` line in the plugin's ``CMakeLists.txt``, and
without the block in ``app/CMakeLists.txt`` that bundles the plugin into the Python package. The plugin's ``main`` hands the backend to the library and does nothing
else, so the arguments, the configuration file and the exit codes are the same for every
camera plugin.

Reference: :code-file:`src/plugins/camera_synthetic/app/main.cpp`

.. code-block:: cpp
   :class: code-100col

   #include <camera/camera_plugin.hpp>
   #include <camera_synthetic/synthetic_backend.hpp>

   int main(int argc, char** argv)
   {
       return core::camera::run_camera_plugin(
           argc, argv, plugins::camera_synthetic::synthetic_backend());
   }

The manifest, after :code-file:`src/plugins/camera_synthetic/plugin.yaml`:

.. code-block:: yaml

   name: camera_<name>
   description: "<Name> cameras, served to readers in other processes"
   command: "./camera_<name>_plugin"
   version: "0.1.0"
   devices:
     - path: "/camera"
       type: "camera"
       description: "<Name> camera frames"

- **core/** — A static library ``camera_<name>_core`` that links ``camera::camera`` and the
  SDK. It is the only code that sees the SDK: no SDK type leaves this directory.
- **app/** — The executable ``camera_<name>_plugin``. ``app/CMakeLists.txt`` copies
  ``plugin.yaml`` next to it, so the plugin manager can start it from the build tree.
- **Build option** — A plugin that needs an SDK gets ``BUILD_PLUGIN_CAMERA_<NAME>``, off by
  default, in the top-level ``CMakeLists.txt``, and ``src/plugins/CMakeLists.txt`` adds the
  directory only when it is on. Skip the plugin with a warning where the SDK is not
  installed.

Step 2: Implement the backend
-----------------------------

Provide one function that returns a ``Backend``
(:code-file:`camera_source.hpp <src/core/camera/cpp/inc/camera/camera_source.hpp>`).

Reference: :code-file:`src/plugins/camera_synthetic/core/synthetic_backend.cpp`

.. code-block:: cpp
   :class: code-100col

   Backend synthetic_backend()
   {
       return { "synthetic", "frames with known content at a set rate; needs no hardware",
                [](std::span<const CameraConfig> cameras)
                {
                    // Synthetic cameras share nothing, so there is nothing to open once.
                    std::vector<OpenedCamera> opened;
                    for (const CameraConfig& camera : cameras)
                    {
                        opened.push_back({ std::make_unique<SyntheticSource>(camera), {} });
                    }
                    return opened;
                } };
   }

- **name** — What a camera's configuration says in ``backend:``, and the plugin's instance
  name: this plugin listens on ``camera-synthetic.sock``.
- **open** — Called with all of the plugin's cameras. It returns, for each, a
  ``CameraSource`` or the reason the camera is not there. Open the SDK once here and let
  the sources share it.
- **discover** — Optional: the cameras that are plugged in, for a plugin that is not told
  which to serve.

A source reads its camera's options through ``OptionReader`` and calls ``finish()``, so that
a misspelt option is refused. Read them before the SDK is touched: the tests of the options
then need no camera.

.. code-block:: cpp
   :class: code-100col

   OptionReader options(config);
   const std::uint32_t width = options.number("width", 1280, 16, 8192);
   const std::uint32_t fps = options.number("fps", 60, 1, 1000);
   const std::string format_name = options.text("format", "bgra8");
   options.finish();

.. important::

   **A camera that is not there is waited for.** ``open`` returns it without a source and
   with the reason, promptly and without logging: the plugin calls ``open`` again every two
   seconds for the cameras that are not running, and logs a reason once. Only what is wrong
   with the configuration as written throws, and stops the plugin.

Step 3: Implement the camera source
-----------------------------------

A ``CameraSource`` is one camera and publishes one group of streams.

- **describe()** — The camera's streams: for each, its id (``<camera>/left`` and
  ``<camera>/right`` for a pair), size, pixel format, rate, and where the frames are. Add
  ``intrinsics``, ``pose``, the shutter and the colour only where the SDK or the data sheet
  says them, and leave the rest empty. A camera without a lens of its own gets one from a
  calibration file, which the library reads for every plugin (:doc:`calibration`).
- **start(FrameOutput&)** — Begin capturing on a thread of the source's own. The
  ``FrameOutput`` is where the source gets a slot for an image and publishes a frame set.
- **stop()** — End that thread.
- **lost()** — True when the camera is gone. The source's thread ends, and the plugin lets
  go of the source and calls ``open`` again. A backend has no reconnect loop of its own.

The capture loop writes each image into a slot and publishes the frame set once all of it is
written. For a camera with one stream, condensed from the reference:

.. code-block:: cpp
   :class: code-100col

   for (std::uint64_t frame = 0; !stopping; ++frame)
   {
       FrameTimeline timeline;
       timeline.capture_ns = now_ns();           // on the host's monotonic clock
       const std::optional<WritableImage> image = output.acquire(0);
       if (!image)
       {
           continue;                             // no free slot: drop the frame
       }
       fill(image->data, frame);                 // the image is written into the slot
       ImageInfo info;
       info.slot = image->slot;
       info.device_frame_id = frame;             // every capture has a number
       timeline.sdk_ready_ns = now_ns();
       output.publish({ &info, 1 }, timeline);   // readers look at the slot from here
   }

A stream has a pool of slots, and a slot holds one image. How an image gets into a slot
depends on the SDK. Copy as little as it allows:

.. list-table::
   :header-rows: 1
   :widths: 30 46 24

   * - The SDK
     - The source
     - Example
   * - hands over an image in a buffer of its own
     - ``acquire()`` a slot, copy the image into it once, ``publish()``
     - ``camera_oak``
   * - writes an image into memory it is given
     - ``acquire()`` a slot, let the SDK write into it, ``publish()``
     - ``camera_zed``
   * - is given its buffers up front and says which one it filled
     - ``on_slot_free()`` names the free slots; hand the SDK each one (``slot_memory()``,
       ``slot_cuda_memory()`` or ``slot_dmabuf()``); ``claim()`` the one it filled, then
       ``publish()``. ``backend_reserve()`` says how many the SDK needs in hand.
     - ``camera_argus``
   * - fills only buffers it allocated itself
     - As the row above, and ``own_dmabufs()`` brings the SDK's buffers to the library as
       the pool
     - ``camera_sipl``

- **Publish only what is complete** — Readers are other processes and look at a slot from
  the moment of ``publish()``. For memory on a GPU, publish when the device has finished
  writing, not when the write was queued.
- **Drop a frame rather than wait** — When no slot is free, abandon the frame and carry
  on. Nothing on the capture path waits for a reader.
- **No exception leaves the camera's thread** — Catch it, log that the camera stopped, and
  report the camera lost.
- **A plugin does not encode** — It publishes pixels. Streaming and recording are readers.

Step 4: Test and measure
------------------------

Tests go in ``tests/cpp/plugins/camera_<name>``, under the same build option, with the tag
``camera_<name>`` so that ``ctest -L camera_<name>`` runs them.

- **unit** — Cases that need no camera: the options the backend refuses, and what it
  describes.
- **device** — Cases that need the camera. They start the plugin as a process, read it from
  the test's, and skip where the camera is not there, so a run without hardware leaves the
  label out. :code-dir:`tests/cpp/plugins/camera_support` starts and stops a plugin.

``camera_bench`` reads the camera from another process and prints where each frame set
spent its time. Put its numbers in the plugin's README.

.. code-block:: bash

   camera_bench --group=<id> --frames=600

The plugin is done when:

- it starts with no camera attached, and serves the camera once it is plugged in;
- unplugging the camera does not stop it, and its readers get frames again afterwards;
- ``camera_bench`` shows no skipped frame set at the camera's rate;
- an unknown option stops it with a message that names the option;
- ``clang-format`` and ``pre-commit`` are clean.

Step 5: Document the camera
---------------------------

- **README.md** — In the plugin's directory: how to build it, the camera's options, what a
  camera publishes, and what was measured.
- **AGENTS.md** — The rules that are this plugin's own. It points to "Publishing cameras"
  in :code-file:`src/core/camera/AGENTS.md` for the rules every camera plugin follows.
- **A page here** — Beside :doc:`zed` and :doc:`oak`, with a card on :doc:`index`.

Let an agent do it
------------------

The template, the interface and the rules are all in the repository, so a coding agent can
do most of this.

.. agent-prompt:: add a camera plugin to Isaac Capture

   First ask me which camera model it is. Then ask which SDK it uses, then where the SDK is
   installed. Skip what I have already told you.
   Work in an Isaac Capture checkout. Follow steps 1–5 of "Add a New Camera" in
   docs/source/device/cameras/add_camera.rst at the matching revision.
   Before writing code, read "Publishing cameras" in src/core/camera/AGENTS.md. Follow
   "Publishing cameras" and "Writing a camera plugin" in src/core/camera/README.md.
   Use src/plugins/camera_synthetic as the template. Also use the existing camera plugin
   under src/plugins/ closest to my SDK.
   Test option handling and stream descriptions without hardware. Check that an unknown
   option stops the plugin with an error that names it. Run the unit tests, clang-format
   and pre-commit. Confirm they pass before calling the work complete.
   Give me the documented commands for the tests that need the camera and for measuring
   600 frame sets with camera_bench. Help me check that the plugin starts without a
   camera and serves it when I plug it in. Check that the plugin stays up when I unplug
   it and readers get frames again when I reconnect it. Confirm that camera_bench shows
   zero skipped frame sets at the camera's rate. Record measured results in the plugin
   README. Mark any outstanding hardware checks as unverified.
