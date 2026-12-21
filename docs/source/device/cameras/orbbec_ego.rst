.. SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Orbbec EGO cameras
==================

The Orbbec EGO is a stereo colour camera with an inertial sensor. Start the
``camera_orbbec_ego`` plugin once and open the camera by name in each application.
Each ``CameraReader`` receives both eyes together in one frame set.

.. list-table::
   :widths: 28 72

   * - Backend name
     - ``orbbec_ego``
   * - Executable
     - ``camera_orbbec_ego_plugin``
   * - Images
     - Left and right, NV12 in host memory (default) or CUDA memory
   * - Inertial samples
     - Accelerometer and gyroscope, optional
   * - Needs
     - Linux and the `OrbbecSDK v2 EGO package <https://github.com/orbbec/OrbbecSDK_v2-EGO/releases>`__
   * - Source
     - :code-dir:`src/plugins/camera_orbbec_ego`

Set up the camera
-----------------

Extract the EGO SDK outside the checkout. Follow :doc:`/development/build_from_source/index`,
adding ``-DBUILD_PLUGIN_CAMERA_ORBBEC_EGO=ON`` and
``-DORBBEC_SDK_ROOT=/path/to/extracted/OrbbecSDK`` to the CMake configure command.
Keep the SDK in place after installation.

For the tested SDK release, USB access rules and a build of just the plugin, see
"Build and install" in the
:code-file:`plugin README <src/plugins/camera_orbbec_ego/README.md>`.

Configure and run
-----------------

Name the camera ``head`` and enable the IMU at 400 Hz. Omit ``imu`` for images alone.

.. code-block:: yaml

   # ~/.config/isaaccapture/cameras.yaml
   cameras:
     head:
       backend: orbbec_ego
       imu: 400

From the repository root, start the installed plugin. Leave it running while you
read the images.

.. code-block:: bash

   ./install/plugins/camera_orbbec_ego/camera_orbbec_ego_plugin

With several EGOs connected, set ``device`` under ``head`` to the serial number you want.
The plugin accepts ``fps`` from 1 to 30 per eye and defaults to 30. Both eyes must
offer an MJPEG profile matching the requested ``width``, ``height`` and ``fps``.
For the defaults, IMU rates and image controls, see "Camera options" in the
:code-file:`plugin README <src/plugins/camera_orbbec_ego/README.md>`.

For the default host output, install libyuv with JPEG support before configuring
to decode both eyes directly into shared memory. Builds without libyuv use the
SDK to decode each eye and copy the result into shared memory.

To publish both eyes on a GPU, set ``memory: gpu`` under ``head``. The optional
``gpu`` index defaults to 0 in the plugin process. Build the plugin and readers
with the CUDA Toolkit available and give them access to the same GPU. When the
build includes nvJPEG and NPP, the plugin decodes supported 4:2:2 MJPEG images
on the GPU and writes NV12 into the shared CUDA buffers. Otherwise it decodes
with the SDK and uploads each image once for all readers.

Read stereo images and IMU samples
----------------------------------

When the plugin reports two streams for ``head``, open a second terminal with the
:ref:`Isaac Capture Python package installed <build-from-source-install-package>`.
The first frame set a reader receives has no IMU samples. The next one carries the
samples that arrived between the two publications.

.. code-block:: python

   from isaaccapture.camera import CameraReader

   with CameraReader.open("head") as reader:
       next(reader)
       frames = next(reader)
       for eye in (0, 1):
           image = frames.image(eye)
           plane = image.cuda_plane if image.stream.on_gpu else image.plane
           print(image.stream.id, "Y and UV", plane(0).shape, plane(1).shape)
       print("IMU samples", len(frames.imu))

- **Images.** ``head/left`` comes first, then ``head/right``. For each eye, the Y plane
  has shape ``(height, width)`` and the UV plane ``(height // 2, width // 2, 2)``.
- **GPU access.** Both planes are read-only. Keep the frame set until the GPU
  finishes reading them. See :ref:`cameras-frames-on-a-gpu`.
- **Timing.** The plugin pairs the images by device time. The eyes have independent
  frame numbers. Use ``frames.sequence`` to identify the pair.
- **Motion.** ``frames.imu["acceleration"]`` and ``frames.imu["angular_velocity"]``
  give vectors in the IMU's frame, in m/s² and rad/s respectively.

Camera parameters and calibration
---------------------------------

Each stream in ``reader.group.streams`` has an ``intrinsics`` field for the eye's
fisheye lens. The right eye and IMU poses use the left optical frame as their
reference. Translations are in metres.

The plugin uses each eye's intrinsics for the selected SDK profile when available.
It fills missing intrinsics from the camera's stored calibration. For an EGO
calibrated at 1600 × 1300, setting ``height: 1200`` selects a centre crop. The plugin
accounts for the 50 rows removed from the top, so you can use this mode without a
separate calibration file.

To supply your own measurements, save the :doc:`calibration file <calibration>` as
``head.yaml`` beside ``cameras.yaml`` and add ``calibration: head.yaml`` under ``head``.
Name the streams ``left`` and ``right``. Keep the left eye as the reference when using
the IMU so that its device-supplied pose still applies.

Troubleshooting
---------------

.. dropdown:: CMake skipped the plugin

   Check that ``ORBBEC_SDK_ROOT`` contains ``lib/OrbbecSDKConfig.cmake`` and that you
   downloaded the EGO edition of the SDK.

.. dropdown:: The reader cannot open head

   Check the camera id in the plugin log. If the device is busy, close other
   applications using it. If access is denied, install the SDK's udev rules on
   the host and reconnect the camera. Open the reader once ``head`` appears.

.. dropdown:: The camera stopped delivering frames

   Leave the reader open and reconnect the same device. The reader can time out
   while the camera is away. When frames resume, ``frames.generation`` increases.

.. dropdown:: An eye has no intrinsics

   If ``stream.intrinsics`` is ``None``, the plugin could not obtain valid parameters
   for that eye at the selected image size. Images still arrive. Check the plugin
   log and, if you need intrinsics, supply measurements for the output size.

Reference
---------

See the :doc:`camera interface <index>` for reader options and the
:code-file:`plugin README <src/plugins/camera_orbbec_ego/README.md>` for control
examples, troubleshooting, measurements and tests.
