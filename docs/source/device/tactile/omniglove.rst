.. SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
.. SPDX-License-Identifier: Apache-2.0

AgiLink OmniGlove tactile input
===============================

OmniGlove provides scalar contact values from 746 taxels on each USB glove.
The :doc:`hand-tracking plugin </device/hand_tracking/omniglove>` can publish
these as standard tactile forces alongside its existing OpenXR hands, using
the same SDK session and device association. Tactile output is opt-in.

Requirements and installation
-----------------------------

Use the Linux OmniGlove SDK release and host USB rules described in the
hand-tracking guide. Build with ``BUILD_PLUGIN_OMNIGLOVE=ON``; CMake uses
the same pinned SDK release as the hand plugin.
The SDK release must provide POSE_DATA tactile regions, stream timestamps,
device tokens and the BONE read API; header/runtime ABI must agree. The
plugin and its layout exporter install under ``install/plugins/omniglove``.
Python export additionally requires Isaac Capture and NumPy.

Live publication requires a compatible OpenXR runtime/headset and the original
plugin's optical or calibrated controller wrist setup. Offline layout export,
config validation and recording replay need no runtime.

Prepare a device layout
-----------------------

Prepare these inputs separately for each glove after calibrating it:

- **Layout JSON.** Obtain the hand-specific tactile geometry and calibration
  assets for your glove model from AgiLink, or use your own measured layout.
  The SDK's `tactile layout tables`_ give the channel order for each hand.
  Use that order in the external version-1 JSON, with 746 taxel bind poses,
  21 ordered OpenXR joint IDs and segment bind poses, ``joint_corrections``,
  and four linear blend skinning indices and weights per taxel. Use the
  OpenXR wrist frame. The fixture in
  :code-file:`tests/python/plugins/omniglove/test_export.py` shows the JSON
  fields and array shapes. Use real geometry and binding data for live operation.
- **Device identity and BONE.** Discover the calibrated glove using the
  `SDK C API`_. Pass its complete ``omniglove_device_opaque_token()`` value
  to ``--device-token``. Use ``omniglove_device_bone_read()`` on the same
  device and save the complete 547-byte BONE v4 payload to a binary file.
  Use your calibration revision as ``--calibration-id``.
- **Force scale.** Confirm the force per count for the current glove and SDK
  with the device supplier or by applying a known reference force. If one
  count represents one gram-force, use ``0.00980665`` N/LSB.

.. _tactile layout tables: https://github.com/AgibotTech/agilink_omniglove_sdk/blob/a2f899cd45c51ae01c9bbca9b893e4afba41c0d7/docs/en/TACTILE_LAYOUT_V1.md
.. _SDK C API: https://github.com/AgibotTech/agilink_omniglove_sdk/blob/a2f899cd45c51ae01c9bbca9b893e4afba41c0d7/docs/en/PUBLIC_C_API.md

.. code-block:: bash

   python src/plugins/omniglove/tools/prepare_tactile.py /path/to/layout.json \
     --output /path/to/left-config \
     --device-token 'EXACT_SDK_DISCOVERY_TOKEN' --calibration-id 'my-revision' \
     --newtons-per-lsb 0.00980665 --bone-file /path/to/raw-bone-v4.bin \
     --geometry-verified --axes-verified

The exporter rebases the segment axes onto this HandTracker's conversion
without changing taxel poses.
WRIST bind must be identity; segment indices address the ordered joint list.
The exporter writes ``joint_convention: omniglove-openxr-v2``, including the
handed thumb roll in PR #1445. Configurations exported with the earlier v1
convention must be regenerated from the original external layout.

Verification flags are operator assertions. Preliminary estimated layouts
require ``--allow-estimated-layout``. Without a matching complete raw BONE v4
snapshot, ``--allow-unverified-calibration`` must be explicit. With a snapshot,
startup and connection-generation changes compare its bytes against the
device. This checks bone geometry, not force calibration or the full IK/sensor
calibration. Re-export the layout and configuration after changing calibration.
See :ref:`omniglove-layout-changes` before applying the new files.

Run and consume
---------------

After starting the runtime and configuring the wrist source:

.. code-block:: bash

   ./install/plugins/omniglove/omniglove_plugin \
     --check-tactile-left=/path/to/left-config/config.json
   ./install/plugins/omniglove/omniglove_plugin \
     --left-tactile-config=/path/to/left-config/config.json

Use ``--right-tactile-config`` for the right glove. With ``TeleopSession``,
pass the same arguments in ``PluginConfig.plugin_args``. Omitting a side's
path disables tactile input for that side. The offline check validates the
files and schema. Live publication also checks the device identity.

Read forces with ``TactileTracker("/glove/omniglove_left")`` or
``TactileTracker("/glove/omniglove_right")`` after a successful session update.
Companion collections append ``/metadata`` and publish the standard
``metadata`` tensor. Forces have shape ``(746, 3)`` in N; by default
``Fz = -raw * newtons_per_lsb``, with unmeasured shear components set to zero.
Both hands use the same calibrated local sign convention.

The existing tactile printer records through the official consumer and MCAP
writer, and replays without a runtime:

.. code-block:: bash

   python -m isaaccapture_examples.tactile.printer \
     --collection-id /glove/omniglove_left --duration 30 --output /path/to/take.mcap
   python -m isaaccapture_examples.tactile.printer --replay /path/to/take.mcap

.. _omniglove-layout-changes:

Changing the tactile layout
---------------------------

Each ``TactileTracker`` binds to the first layout it accepts and rejects changes
to that layout within its session. If the exported ``metadata.bin`` changes,
stop the current recording and close the tracker session before starting the
plugin with the new configuration. Start a fresh tracker session and use a new
MCAP file for the updated layout. If ``TeleopSession`` launches the plugin, pass
the updated configuration paths when creating the new session.

Timing and troubleshooting
--------------------------

Metadata is published before forces, periodically during streaming, and again
on recovery. Invalid input or 200 ms of silence stops force publication and
triggers withdrawal of both collections. The producer rejects old and future
samples and logs malformed frames, queue drops
and sequence gaps. The plugin checks identity and any BONE snapshot before
the first publication in each SDK connection generation. After a brief data
gap in the same generation it uses the previous verification.

If OpenXR rejects a withdrawal, the plugin reports the tactile path as
``DEGRADED`` with ``DEVICE_ERROR`` and retries closing the collection before
recreating it. The tracker can retain its last sample while the runtime still
reports the collection as registered.
During shutdown, each worker checks up to three close attempts. If its retries
are exhausted, channel destruction checks one final attempt. If OpenXR rejects
them all, the plugin logs the failure. OpenXR session teardown is the final
cleanup path. Collection removal and ID reuse after that failure depend on
the runtime.

The common timestamp comes from SDK monotonic sample time. A valid SDK UTC
clock is preserved in raw nanoseconds; otherwise raw time falls back to common
time. These are not claims of physical multi-stream synchronization. Each
glove's tactile worker runs its own BONE read, which can delay recovery for
that glove.

An invalid config or absent glove leaves the affected side's tactile output
unavailable. If SDK tactile configuration or startup fails, that side's
worker retries after one second. The plugin continues with available hand
tracking and the other tactile stream. A BONE read failure
pauses that side's tactile output while the plugin retries. A device or BONE
mismatch, or an OpenXR collection creation or write error, suspends that
side's tactile output until it can revalidate and publish. Check the device
status and plugin log. If the layout belongs to another device or calibration,
rebuild the config for the current glove and follow :ref:`omniglove-layout-changes`.
Estimated force axes and nominal geometry remain experimental. Verify taxel
order, geometry, outward normals and tangents on the current glove. Use a
known reference load to assess force accuracy. See
:code-file:`src/plugins/omniglove/README.md` for plugin configuration.
