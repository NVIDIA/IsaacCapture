.. SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Orbbec EGO Camera Plugin
========================

Orbbec EGO is a stereo camera module for egocentric data collection. The
``orbbec_ego_camera`` C++ plugin records its ``ColorLeft`` and ``ColorRight`` video
streams and publishes frame metadata, calibration, device diagnostics, and
optional accelerometer and gyroscope data through CloudXR. An Isaac Capture
host session records selected trackers into MCAP. Detailed configuration is in
:code-file:`src/plugins/orbbec_ego/README.md`.

.. contents:: On this page
   :local:
   :depth: 2

Supported data
--------------

Stereo recording requires one ``--add-stream`` entry for ``ColorLeft`` and one for
``ColorRight``. Each eye writes to its own MJPEG, H.264, or H.265 file.

Inspect the connected camera's capabilities before selecting a profile. The
requested left/right combination must be supported simultaneously; the plugin
does not substitute another profile. H.264/H.265 capture is limited to 30 FPS.
Depth and infrared capture are not supported.

Installation
------------

The plugin runs on Linux x86_64 and requires the EGO-specific Orbbec SDK.
See :doc:`/development/build_from_source/index` for the general prerequisites
and the "Install and Build" section of the
:code-file:`plugin README <src/plugins/orbbec_ego/README.md>` for setup steps.

Capture and verify
------------------

See "TeleopSession: one MCAP with other trackers" and "Output and Verification"
in the :code-file:`plugin README <src/plugins/orbbec_ego/README.md>` for capture
and verification steps.

Data flow and published collections
-----------------------------------

Capture requires a nonempty ``--collection-prefix``. The plugin publishes
structured data through OpenXR SchemaPusher. DeviceIO trackers read the
collections during host session updates, and the host records the trackers
selected in ``McapRecordingConfig``. Load the :ref:`CloudXR environment
<load-cloudxr-environment-variables>` before starting the session. The plugin
waits for the runtime's OpenXR system before opening the camera.
See :ref:`cloudxr-form-factor-unavailable` if the runtime is still waiting for a
system. Press Ctrl-C to cancel startup while the plugin is waiting.

With ``--collection-prefix=ego``, the collections and Python read APIs are:

.. list-table::
   :header-rows: 1
   :widths: 30 40 30

   * - Collection
     - Python tracker
     - Read method
   * - ``ego/ColorLeft``, ``ego/ColorRight``
     - ``OrbbecEgoFrameMetadataTracker``
     - ``get_data``
   * - ``ego/Accel``, ``ego/Gyro``
     - ``OrbbecEgoImuTracker``
     - ``get_data``
   * - ``ego/Calibration``
     - ``OrbbecEgoCalibrationTracker``
     - ``get_data``
   * - ``ego/DeviceState``
     - ``OrbbecEgoDeviceStateTracker``
     - ``get_data``

The plugin publishes frame metadata for both eyes.
The plugin creates the ``Accel`` and ``Gyro`` collections only with ``--enable-imu``. All reads return the schema payload
directly or ``None`` when unavailable.
Create one tracker per collection, for example
``OrbbecEgoImuTracker("ego/Accel")``. To record a tracker, name it
``orbbec_ego_metadata_<stream>`` or ``orbbec_ego_imu_<stream>`` in lowercase, such as
``orbbec_ego_metadata_colorleft``, and name the calibration and device-state trackers
``orbbec_ego_calibration`` and ``orbbec_ego_device``; the replay example expects these
names. See the :code-file:`plugin README <src/plugins/orbbec_ego/README.md>` for
the full tracker configuration example.

Availability and diagnostics
----------------------------

The plugin integrates with
:doc:`Isaac Capture device monitoring <../../references/device_provider_monitoring>`.
After ``session.step()``, query
``session.get_device_status(f"{plugin_root_id}/camera/ego")`` for current
availability, using the root ID configured for the plugin.
``OrbbecEgoDeviceStateTracker`` provides historical SDK reports, capture summaries,
recovery events, and device snapshots for diagnosis.

To omit diagnostic events from MCAP, leave ``orbbec_ego_device`` out of
``McapRecordingConfig`` and keep ``OrbbecEgoDeviceStateTracker`` out of pipeline
sources, which the session records automatically.

Multi-device sessions
---------------------

Add the EGO trackers to a
:doc:`TeleopSession <../../teleop/teleop_session>` configuration and its
``McapRecordingConfig``, alongside the hand, head, or
controller trackers; list ``OrbbecEgoCalibrationTracker`` there so the MCAP
carries calibration. Configure ``orbbec_ego_camera`` through ``PluginConfig`` with
``--collection-prefix=ego``. Its ``plugin.yaml`` gives the plugin 15 seconds to
close its video files when the session stops. Complete the full source build
and install its Python wheel before using the EGO tracker bindings.

The full configuration and clean-stop procedure are documented under
"TeleopSession: one MCAP with other trackers" in the
:code-file:`plugin README <src/plugins/orbbec_ego/README.md>`.

The test script :code-file:`tests/python/xr_runtime/test_orbbec_ego_camera.py` runs the
live flow with ``PluginManager`` and ``DeviceIOSession`` directly and checks that
every EGO collection keeps arriving. It loads the plugin from ``install/plugins``,
so it needs a full build and install with the EGO plugin enabled; for another
install prefix, pass ``--plugin-root <prefix>/plugins``. With
``isaaccapture`` installed in the active environment and the CloudXR environment
loaded, run from the repository root:

.. code-block:: bash

   python tests/python/xr_runtime/test_orbbec_ego_camera.py --duration 30

By default, the script writes video files and a host-recorded ``ego.mcap``
to a new ``recordings/ego_<time>/`` directory.

Replay and visualization
------------------------

With the built Python package installed, inspect structured EGO records using
the replay example. Pass the MCAP path from your host session, such as the
``ego.mcap`` produced by the test command above. Record both eyes and calibration. The example reads IMU data and device
diagnostics when their channels are present.

.. code-block:: bash

   uv pip install -e ./examples/orbbec_ego
   python -m isaaccapture_examples.orbbec_ego.replay /path/to/metadata.mcap

The example reads structured records without decoding video. To play video,
open the elementary stream files with FFmpeg.

To check framing and exposure while recording, configure the plugin with
``-DORBBEC_EGO_ENABLE_PREVIEW=ON`` and pass ``--preview``: the plugin shows the two
eyes side by side in a desktop window without changing the recording.

Troubleshooting
---------------

For USB access, capture failures, and session publishing issues, see
"Troubleshooting" in the
:code-file:`plugin README <src/plugins/orbbec_ego/README.md>`.
