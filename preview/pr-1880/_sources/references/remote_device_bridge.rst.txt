.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Remote Device Bridge
====================

The **remote device bridge** lets a device plugin run on a different machine
than the Isaac Capture session. ``remote_device_bridge`` pushes the plugin's
data into the session on its behalf, so the session reads it as if the plugin
were local.

On this page the *Isaac Capture session* is the application that reads device
data, for example one built on :doc:`/teleop/teleop_session`, together with
the runtime it uses. The *workstation* runs the Isaac Capture session, and the
*device machine* is the machine the device is attached to.

.. figure:: /_static/remote-device-bridge-overview.svg
   :alt: Two device plugins started with --remote, each on its own device machine, each opening one connection to remote_device_bridge on the workstation, which runs one child process per plugin. Each child process pushes its plugin's data into the Isaac Capture session, as a plugin in local mode would.
   :width: 100%
   :target: ../_static/remote-device-bridge-overview.svg

   Each device plugin runs with ``--remote=<host>`` on its device machine and
   opens one connection to ``remote_device_bridge``, which you start on the
   workstation (``<host>``). Each connection carries hand joints and other
   device data (schema samples) to the bridge and, for a plugin that asks
   for them, wrist poses back. The dashed box shows local mode.

Architecture
------------

The bridge is a standalone executable, not a device plugin. Start it by hand
or from your own service before the plugins. See `Supported devices`_ for
plugins that offer ``--remote`` and :ref:`remote-device-bridge-add-remote`
to add the option to yours.

**Architecture** in the :code-file:`bridge README <src/plugins/remote_device_bridge/README.md>`
describes the roles on each machine, how device data travels and where the
transport can be replaced.

.. note::

   The bridge uses plain TCP for local networks and testing. It has no
   authentication or encryption, so use it only on a network you trust.

.. contents:: On this page
   :depth: 2

Build and install
-----------------

Build both machines from the same source, as both ends need the same protocol
version. The bridge and ``--remote`` are built on Linux only. The CMake option
``BUILD_PLUGIN_REMOTE_DEVICE_BRIDGE`` (default ``ON``) builds the bridge, the
library behind a plugin's ``--remote`` option, and
``remote_hand_sender_synthetic``, a stand-in for a hand plugin.
See :doc:`/development/build_from_source/index` for the prerequisites.

On the workstation, from the repository root:

.. code-block:: bash

   cmake -S . -B build
   cmake --build build --target remote_device_bridge remote_hand_sender_synthetic -j
   cmake --install build --component remote_device_bridge

The bridge lands in
``install/plugins/remote_device_bridge/``; ``remote_hand_sender_synthetic``
stays in ``build/bin/``.

On the device machine, build and install the plugin as its device page
describes. For MANUS, ``cmake --install build --component manus`` installs
``install/plugins/manus/manus_hand_plugin``. The default build includes
``--remote``.

Quick start
-----------

**Step 1 — Start the bridge on the workstation**

Start the runtime as described on the :ref:`CloudXR Service
<dedicated-cloudxr-runtime>` page, and source its ``cloudxr.env`` in the
bridge's shell as described in :ref:`load-cloudxr-environment-variables`. The
bridge reads no environment variables of its own, but the OpenXR session it
opens for each plugin needs the ones ``cloudxr.env`` sets. From the repository
root:

.. code-block:: bash

   ./install/plugins/remote_device_bridge/remote_device_bridge

The bridge listens on port 47500 on all IPv4 interfaces. Run
``remote_device_bridge --help`` for its options. **Options** in the
:code-file:`bridge README <src/plugins/remote_device_bridge/README.md>`
gives their defaults, limits and address format.

**Step 2 (optional) — Check the bridge without hardware**

``remote_hand_sender_synthetic`` connects to
``127.0.0.1:47500`` by default. Run it in a second terminal on the
workstation for 30 s while the bridge keeps running. No headset is needed:

.. code-block:: bash

   ./build/bin/remote_hand_sender_synthetic --duration-s=30

The status line appears in the bridge's terminal; see **What healthy looks
like**.

**Step 3 — Start the plugin on the device machine**

Give ``--remote`` the workstation's address (``192.0.2.10`` here):

.. code-block:: bash

   ./install/plugins/manus/manus_hand_plugin --remote=192.0.2.10:47500

Write ``--remote=<address>``. With a space instead of ``=`` the plugin
ignores the option and runs locally.

**What healthy looks like**

Every 5 s the bridge logs one status line per plugin. In the example with
two synthetic hands at 90 Hz and no headset, ``applied=900`` means the
bridge pushed 900 samples into the runtime and ``stale=0`` means none
exceeded the age limit.

Watch for repeated nonzero ``stale`` counts. If you left the clock mapping
option (``--clock-source``) at its default, ``clock=one-way`` also indicates
trouble. **Status output** in the
:code-file:`bridge README <src/plugins/remote_device_bridge/README.md>`
shows the full example and explains each field.

Supported devices
-----------------

The :doc:`MANUS plugin </device/hand_tracking/manus>` sends hand joints
and sensor samples. Wrist poses come from the headset or controllers on
the workstation. Without a wrist pose, MANUS marks the joints as not tracked.

Remote mode carries no haptic feedback. Only one plugin at a time can
supply each hand. If the bridge stops or the link fails, the plugin does
not reconnect. Start the bridge, then restart the plugin.

See **Architecture** and **Behavior and limits** in the
:code-file:`bridge README <src/plugins/remote_device_bridge/README.md>`
for the MANUS data path, hand ownership, connection failures and wrist poses.

.. _remote-device-bridge-add-remote:

Add ``--remote`` to a plugin
----------------------------

To let a plugin send device data to the bridge, follow the MANUS example
in the :code-file:`bridge README <src/plugins/remote_device_bridge/README.md>`.
The section on adding ``--remote`` covers the session factory, address
parsing and build changes. **Build limits** explains which plugins can
link the library. The remote session cannot read workstation trackers.

Troubleshooting
---------------

Quoted messages are the identifying part of each log line.

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Symptom
     - Resolution
   * - The plugin logs ``ignoring unknown argument '--remote'`` and
       ``ignoring unknown argument '192.0.2.10:47500'``; the bridge logs no
       connection.
     - ``--remote`` was given with a space. The plugin ignores it and runs in
       local mode. Use ``--remote=192.0.2.10:47500``.
   * - The application shows no hand movement, while the bridge's status
       line shows samples pushed into the runtime (``applied`` above 0).
     - The runtime has no wrist pose, so the MANUS plugin marks the joints as
       not tracked. Connect a headset or controllers to the runtime. **Wrist
       poses** in the :code-file:`bridge README <src/plugins/remote_device_bridge/README.md>`
       explains what happens when poses stop arriving.
   * - ``stale`` stays above 0 on every bridge status line.
     - Samples take longer to arrive or wait for a push than the age limit
       set by ``--max-sample-age-ms``. ``age_ms`` shows how long. Use a faster
       or less loaded link, or raise the limit.
   * - The plugin logs ``RemotePluginSession: the session with the bridge is lost: <reason>``
       and exits.
     - The bridge stopped or the link failed. The plugin does not reconnect:
       start the bridge, then restart the plugin.
   * - The plugin logs ``bridge rejected the session: plugin session creation failed: Environment variable NV_CXR_RUNTIME_DIR is not set``.
     - The bridge's shell did not source ``cloudxr.env``. Source it, restart
       the bridge, then restart the plugin.
   * - The plugin logs ``bridge rejected the session: plugin session creation failed: Failed to create OpenXR instance: -51``.
     - The runtime that ``cloudxr.env`` points to is not running. Start it
       as in Quick start, then restart the plugin.
   * - The plugin logs ``bridge rejected the session: bridge full``.
     - The number of connected plugins has reached the ``--max-clients``
       limit. Stop one or restart the bridge with a higher limit, then
       restart the refused plugin.
   * - The plugin logs ``TcpSocket::connect(192.0.2.10:47500) failed: connect timed out``.
     - A firewall on the workstation drops the bridge port, or the address
       reaches no machine. Allow ``47500/tcp``, or the ``--listen`` port, as in
       :ref:`whitelist-firewall-ports`, then restart the plugin.
   * - The plugin logs ``TcpSocket::connect(192.0.2.10:47500) failed: connect: Connection refused``.
     - No bridge listens on that address and port. Start the bridge, then
       restart the plugin with the port in the bridge's ``listening on``
       line.
   * - The plugin logs ``peer speaks protocol version``.
     - The plugin and the bridge come from different source versions. Rebuild
       both from the same source.
   * - The bridge logs ``channel <id> refused: schema '<id>' sample size <n> bytes exceeds bridge cap <cap> bytes; channel refused``.
     - The plugin's schema samples exceed the size limit set by
       ``--max-schema-bytes``. Reduce the plugin's maximum sample size.
       Samples above the default are not known to work.
   * - The plugin stops with ``ManusHandPlugin: --remote requires a build with BUILD_PLUGIN_REMOTE_DEVICE_BRIDGE=ON``.
     - The plugin was built without the bridge library. Configure with
       ``-DBUILD_PLUGIN_REMOTE_DEVICE_BRIDGE=ON`` on Linux and rebuild.
   * - The bridge logs ``channel <id> refused: hand <side> is already owned by``.
     - Another plugin, through the bridge or locally on the workstation,
       already pushes that hand. Stop it, then restart this plugin.
   * - The plugin stops with ``ManusHandPlugin: --remote cannot be combined with the 'haptic' data set; use --datasets=human,sensors``.
     - Leave out ``--datasets``, or select only hand joints and sensor
       samples with ``--datasets=human,sensors``.
   * - The bridge stops with ``TcpSocket::listen(0.0.0.0:47500) failed: bind: Address already in use``.
     - Another bridge or program holds the port. Stop it, or pick another
       port with ``--listen``.
