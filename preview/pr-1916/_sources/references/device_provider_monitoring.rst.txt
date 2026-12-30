.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Device provider monitoring
==========================

``TeleopSession`` exposes a read-only snapshot of the providers and devices in
the active session. A *provider* is the component that owns and reports a
device, such as the live OpenXR runtime or a configured plugin with device
monitoring support. Configured plugins without monitoring support continue to
launch as before but are not included in the monitoring inventory.

Providers and devices remain in the status inventory for the lifetime of the
session, including after provider failure or shutdown.

Reading status
--------------

1. Build the session configuration as in :doc:`/teleop/teleop_session`.
2. After each session step, call ``get_status()`` to read the current snapshot.
   Check the device's state for its condition, its reason for the cause and
   its error for optional detail.
3. To look up one provider or device by ID, use ``get_provider_status()`` or
   ``get_device_status()`` respectively. Both return ``None`` for an unknown ID.

The :code-file:`Reading status example <src/python/isaaccapture/teleop_session_manager/device_provider_monitoring.md>`
shows the Python loop, the cached values it reads and what the snapshot time means.

Identity and inventory
----------------------

- A monitored plugin provider ID is ``plugin/<plugin_root_id>``.
- A monitored plugin device ID is
  ``<plugin_root_id><manifest device path>``.

Plugin device descriptors come from ``PluginInfo.devices`` in ``plugin.yaml``.
Unknown paths in a status report never create devices.

The replay inventory includes neither live OpenXR nor configured plugin providers.
See :code-file:`Identity and inventory <src/python/isaaccapture/teleop_session_manager/device_provider_monitoring.md>`
for the IDs of the OpenXR provider and its devices.

Provider states
---------------

An available provider can still have disconnected devices. Provider failure
or shutdown makes all its devices unavailable, overriding earlier reports.
:code-file:`Provider states <src/python/isaaccapture/teleop_session_manager/device_provider_monitoring.md>`
distinguishes startup, operation, failure and intentional shutdown.

Device states
-------------

A degraded device is still connected and may be recovering. A device-specific
failure is nonrecoverable even if the provider remains available.
:code-file:`Device states <src/python/isaaccapture/teleop_session_manager/device_provider_monitoring.md>`
explains each condition and how to interpret its reason and error.

Plugin status transport
-----------------------

A missing, stale or invalid report leaves the status of every device declared
by that plugin unknown until a valid current snapshot arrives. Monitoring
must leave data publication, reconnection and tracker behavior unchanged.
:code-file:`Plugin status transport <src/python/isaaccapture/teleop_session_manager/device_provider_monitoring.md>`
covers report contents, timing, validation and the C++ publisher example.

OpenXR ownership
----------------

At startup, the runtime must make the session ready before Isaac Teleop
can begin it.

When an owned session stops, Isaac Teleop clears head, hand, controller and
body samples and pauses input queries and controller haptics. When the runtime
signals readiness again, the same session resumes and input can recover
without an application restart.

Sustained loss of head tracking disconnects the headset but leaves the runtime
available. Losing the runtime or session fails the provider.

With externally supplied handles, headset status stays unknown unless the
owner supplies health information. Native consumers must rebuild together.
See :code-file:`OpenXR ownership <src/python/isaaccapture/teleop_session_manager/device_provider_monitoring.md>`
for lifecycle events, external handles and shared lifecycle state.
