.. SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Orbbec EGO cameras
==================

Start the Orbbec EGO plugin once and open the camera by name in each application.
Each :doc:`CameraReader <index>` receives both colour images together in one frame set.

.. list-table::
   :widths: 28 72

   * - Backend name
     - ``orbbec_ego``
   * - Executable
     - ``camera_orbbec_ego_plugin``
   * - Output
     - Stereo NV12 images and optional accelerometer and gyroscope samples
   * - Supported SDK
     - Linux release of `OrbbecSDK v2.10.6 EGO (v2.10.6-EGO-20261019) <https://github.com/orbbec/OrbbecSDK_v2-EGO/releases/tag/v2.10.6-EGO-20261019>`__
   * - Source
     - :code-dir:`src/plugins/camera_orbbec_ego`

Set up the camera
-----------------

.. check-doc-refs treats section fragments in code-file targets as part of the filename.

Follow “Build and install” in the :code-file:`plugin README <src/plugins/camera_orbbec_ego/README.md>`,
which also covers measurements and tests. If USB access is denied, install the udev
rules from the extracted SDK (``ORBBEC_SDK_ROOT``) on the host and reconnect the camera.

.. code-block:: bash

   sudo "$ORBBEC_SDK_ROOT/shared/install_udev_rules.sh"

Configure and run
-----------------

Name the camera ``head`` and enable the IMU at 400 Hz. Omit ``imu`` for images alone.

.. code-block:: yaml

   # ~/.config/isaaccapture/cameras.yaml
   cameras:
     head:
       backend: orbbec_ego
       imu: 400

Start the installed plugin from the repository root and leave it running.

.. code-block:: bash

   ./install/plugins/camera_orbbec_ego/camera_orbbec_ego_plugin

To use another file, pass ``--config=/path/to/cameras.yaml``. To try the example
without a file, pass ``--camera=head:imu=400``. The plugin ignores the default
file when you use ``--camera``, so include all the settings you need.

Select a camera
^^^^^^^^^^^^^^^

For stable assignments, set ``device`` under each camera or pass one ``--camera``
argument per device. Replace ``SERIAL_A`` and ``SERIAL_B`` with the serial numbers.

.. code-block:: bash

   ./install/plugins/camera_orbbec_ego/camera_orbbec_ego_plugin \
       --camera=head:device=SERIAL_A,imu=400 --camera=wrist:device=SERIAL_B

Run with ``--auto`` alone to serve every EGO as ``ego-<serial>``, including devices
connected later. The plugin uses the USB UID when a serial number is missing.

Use GPU memory
^^^^^^^^^^^^^^

To share both eyes in CUDA memory and keep the IMU at 400 Hz, add ``memory: gpu``
under ``head`` in the example above or use ``--camera=head:memory=gpu,gpu=0,imu=400``.
The plugin and readers need CUDA support and access to the same NVIDIA GPU.

Camera options
--------------

Use these names as keys under the camera in ``cameras.yaml`` or as comma-separated
``key=value`` pairs after ``--camera=head:``.

Video and IMU
^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Option
     - Default
     - Accepted values
   * - ``device``
     - First available EGO
     - Serial number, or USB UID if the device has no serial number
   * - ``width``, ``height``
     - 1600, 1300
     - Even numbers from 2 to 8192 pixels per eye
   * - ``fps``
     - 30
     - 1 to 30 frames per second per eye
   * - ``memory``
     - ``host``
     - ``host`` for shared host memory or ``gpu`` for shared CUDA memory
   * - ``gpu``
     - 0
     - CUDA device index from 0 to 255, only with ``memory=gpu``
   * - ``imu``
     - 0
     - ``0`` to disable the IMU, ``400`` or ``1000`` for the sample rate in Hz

Both eyes must offer an MJPEG profile with the exact size and frame rate you
request. The EGO used for measurements offered 1600 × 1300 and 1600 × 1200
in MJPEG at 30 fps only. Its 60 fps profiles use H.264 or H.265 at 1600 × 1200,
which the plugin cannot decode.

Image controls
^^^^^^^^^^^^^^

The plugin writes only the requested controls and any required manual modes.
Use the range and step of the active video profile for numeric values.

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Option
     - Accepted values
   * - ``auto_exposure``, ``auto_white_balance``
     - ``true`` or ``false``
   * - ``exposure``, ``gain``
     - Non-negative integers in the SDK's units. Either selects manual exposure.
   * - ``white_balance``
     - Colour temperature in kelvin, as an integer. Selects manual white balance.
   * - ``brightness``, ``contrast``, ``saturation``, ``sharpness``
     - Non-negative integers
   * - ``power_frequency``
     - Anti-flicker mode. Use ``0`` for off, ``1`` for 50 Hz, ``2`` for 60 Hz or
       ``3`` for automatic detection.

- To lock exposure, gain and white balance, adapt
  ``--camera=head:imu=400,exposure=1000,gain=1200,white_balance=4500`` to your camera.
  Setting the corresponding automatic mode to ``true`` at the same time is an error.
- For 50 Hz lighting, ``--camera=head:brightness=11,power_frequency=1`` adjusts
  brightness and suppresses flicker without changing either automatic mode.

The plugin verifies each change. On shutdown or setup failure, it tries to
restore the original values and modes while the camera is connected.

Read stereo images and IMU samples
----------------------------------

The plugin-only build omits the Python bindings. For this example,
:ref:`install the Isaac Capture Python package <build-from-source-install-package>`
from a :doc:`full build </development/build_from_source/index>` with
``BUILD_PYTHON_BINDINGS=ON``.

When the plugin reports both streams for ``head``, run the example in a second
terminal. The first frame set has no IMU samples. Each subsequent one carries
the samples collected since the previous frame set for this reader was published.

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
- **Frame numbers.** Each eye has its own ``device_frame_id``. Use ``frames.sequence`` to
  identify a stereo pair within a session.
- **Motion.** ``frames.imu["acceleration"]`` and ``frames.imu["angular_velocity"]``
  give vectors in the IMU's frame, in m/s² and rad/s respectively.
  Each sample pairs readings with the same ``device_time_ns`` on the camera clock.
  ``time_ns`` gives the host receipt time.

Camera parameters and calibration
---------------------------------

Read each eye's fisheye ``intrinsics`` from ``reader.group.streams``. The right eye
and IMU poses use the left optical frame as their reference. Translations are in metres.

The plugin uses each eye's intrinsics for the selected SDK profile when available.
It fills missing intrinsics from the camera's stored calibration. For an EGO
calibrated at 1600 × 1300, ``height: 1200`` selects a
`centre crop <https://github.com/orbbec/OrbbecSDK_v2-EGO/blob/d49af1694a05f533502e4697c5c7a7861e408973/3rdparty/cameraparamsadaptive/src/configs/EGO-2/DCD111-311/DCD111-311_convert_config.json#L51-L66>`__
that removes 50 rows from the top and bottom. For stored intrinsics, the plugin
subtracts 50 pixels from ``cy`` and keeps the focal lengths, ``cx`` and distortion
coefficients unchanged. This crop needs no separate calibration file.

To supply your own measurements, save the :doc:`calibration file <calibration>` as
``head.yaml`` beside ``cameras.yaml`` and add ``calibration: head.yaml`` under ``head``.
Use the output image size and name the streams ``left`` and ``right``. The file
overrides only the intrinsics and poses you specify. Keep the left eye as the
reference for the device-supplied IMU pose.

Restart the plugin after recalibrating or editing the file. On reconnection,
even new readers receive the calibration from the first time the camera opened.

Troubleshooting
---------------

.. dropdown:: CMake skipped the plugin

   Check that ``ORBBEC_SDK_ROOT`` contains ``lib/OrbbecSDKConfig.cmake`` and that you
   downloaded the EGO edition of the SDK.

.. dropdown:: The reader cannot open head

   Check the camera id in the plugin log and run ``lsusb -d 2bc5:1201`` to check
   the USB connection. Close other applications using the EGO and check USB
   permissions. Try ``--camera=head`` to use the default profile.

.. dropdown:: The plugin rejects a control value

   Find the camera id, allowed range and step in the log. Correct the value
   for the selected profile and restart the plugin.

.. dropdown:: GPU output is unavailable or uses the CPU for decoding

   If the plugin rejects ``memory=gpu``, check CUDA support, the NVIDIA driver and
   the GPU index. Omit both ``memory`` and ``gpu`` for host output. If GPU output
   works, check each eye's log for nvJPEG or SDK decoding and upload. See
   “Host and GPU decoding” in the plugin README.

.. dropdown:: The camera stopped delivering frames

   Leave the reader open and reconnect the same device. The reader may time
   out while the camera is away. The plugin reapplies the requested controls
   and ``frames.generation`` increases when frames resume. If the camera stays
   offline, check its serial number or UID. A USB UID can change after unplugging.
   Update the configured UID if needed and restart the plugin.

.. dropdown:: Images or IMU samples are missing

   If an eye's frame number jumps while ``frames.skipped`` is zero, check the log
   for unpaired images or a full buffer pool. Only published pairs the reader
   missed count towards ``skipped``. If ``frames.imu`` contains fewer samples than
   ``frames.imu_count``, read it sooner, before the ring buffer overwrites them.

.. dropdown:: An eye has no intrinsics

   If ``stream.intrinsics`` is ``None``, images still arrive and the other eye's
   intrinsics and stereo baseline may still be available. Check the log and
   supply calibration for the output size if needed.
