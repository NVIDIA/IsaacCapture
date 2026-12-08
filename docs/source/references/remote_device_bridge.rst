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
*device machine* is the machine the device is attached to. *Schema samples*
are the FlatBuffer samples a plugin pushes through its session's schema
channel; device data other than hand joints travels this way.

.. figure:: /_static/remote-device-bridge-overview.svg
   :alt: Two device plugins started with --remote, each on its own device machine, each opening one connection to remote_device_bridge on the workstation, which runs one child process per plugin. Each child process pushes its plugin's data into the Isaac Capture session, as a plugin in local mode would.
   :width: 100%
   :target: ../_static/remote-device-bridge-overview.svg

   Each device plugin runs with ``--remote=<host>`` on its device machine and
   opens one connection to ``remote_device_bridge``, which you start on the
   workstation (``<host>``). The bridge runs one child process per plugin; the
   child pushes that plugin's data into the Isaac Capture session, as the
   plugin would itself in local mode (dashed box). Each connection carries hand
   joints and schema samples to the bridge and, for a plugin that asks for
   them, wrist poses back.

Architecture
------------

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Role
     - Software
     - What it does
   * - **Device plugin** (device machine)
     - A plugin started with ``--remote``, such as ``manus_hand_plugin``
     - Reads the device, sends its samples to the bridge, and receives wrist
       poses back.
   * - **Bridge** (workstation)
     - ``remote_device_bridge``
     - Listens for plugins and starts one bridge child process per plugin.
   * - **Isaac Capture session** (workstation)
     - An OpenXR application, for example one built on
       :doc:`/teleop/teleop_session`, and the runtime it uses
     - Receives the pushed samples, provides the wrist poses, and reads the
       data as if the plugin were local.

The bridge is a standalone executable, not a device plugin: start it by hand,
or from your own service, before the plugins.

A plugin offers the bridge through its ``--remote`` option; see
`Supported devices`_ for the plugins that have it and
:ref:`remote-device-bridge-add-remote` to add it to yours.

.. note::

   The transport is plain TCP, meant for a local network and for testing; it
   has no authentication or encryption, so use it on a network you trust. The
   transport sits behind an interface in the code, so it can be replaced, on
   both the bridge and the plugin side, with one that meets a deployment's
   performance and security needs.

.. contents:: On this page
   :depth: 2

Build and install
-----------------

Build both machines from the same source, as both ends need the same protocol
version. The bridge and ``--remote`` are built on Linux only. The CMake option
``BUILD_PLUGIN_REMOTE_DEVICE_BRIDGE`` (default ``ON``) builds the bridge, the
library behind a plugin's ``--remote`` option, and
``remote_hand_sender_synthetic``. See :doc:`/development/build_from_source/index`
for the prerequisites.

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

The runtime comes from the ``isaaccapture`` package with the ``cloudxr`` extra.
From the repository root, install the version these docs describe and start the
:ref:`runtime <dedicated-cloudxr-runtime>` (for other ways to install, see
:ref:`install-isaaccapture-pip-package`):

.. parsed-literal::

   uv venv --python 3.11 --seed .venv  # skip if .venv already exists
   source .venv/bin/activate
   uv pip install 'isaaccapture[cloudxr]\ |pip_version_pin|\ ' \\
         --extra-index-url https://pypi.nvidia.com --prerelease=allow
   python -m isaaccapture.cloudxr.service start --accept-eula

Source ``cloudxr.env`` (:ref:`load-cloudxr-environment-variables`) in the same
shell, then start the bridge. The bridge reads no environment variables of its
own, but the OpenXR session it opens for each plugin needs the ones
``cloudxr.env`` sets:

.. code-block:: bash

   source ~/.cloudxr/run/cloudxr.env
   ./install/plugins/remote_device_bridge/remote_device_bridge

The bridge listens on port 47500 on all IPv4 interfaces. Run
``remote_device_bridge --help`` for its options;
:code-file:`src/plugins/remote_device_bridge/README.md` also gives their limits
and the address format.

**Step 2 (optional) — Check the bridge without hardware**

``remote_hand_sender_synthetic`` stands in for a hand plugin and connects to
``127.0.0.1:47500`` by default. Run it from the repository root in a second
terminal on the workstation while the bridge keeps running; no headset is
needed:

.. code-block:: bash

   ./build/bin/remote_hand_sender_synthetic --duration-s=30

The status line appears in the bridge's terminal; see **What healthy looks
like**.

**Step 3 — Start the plugin on the device machine**

Give ``--remote`` the workstation's address (``192.0.2.10`` here):

.. code-block:: bash

   ./install/plugins/manus/manus_hand_plugin --remote=192.0.2.10:47500

Write ``--remote=<address>``: a space-separated value is not recognized.

**What healthy looks like**

Every 5 s the bridge logs one status line per plugin. With
``remote_hand_sender_synthetic`` (two hands at 90 Hz, no headset) a line
reads as follows, without the usual prefix of time, level, logger and process
ID:

.. code-block:: text

   [bridge c1] 5s: rx hand=900 schema=0 | applied=900 coalesced=0 stale=0 queue_max=2 | tx wrist=900 | age_ms p50=0.1 p99=0.4 max=3.3 | rtt_ms min=0.0 last=0.0 | offset_ms=0.001 clock=two-way

Trouble shows as a ``stale`` count above 0 on line after line, or as
``clock=one-way`` while the bridge runs with the default ``--clock-source``.
:code-file:`src/plugins/remote_device_bridge/README.md` explains every field.

**Step 4 — Stop**

Press ``Ctrl+C`` in the sender's terminal, then in the bridge's (it exits
with status 0), and stop the runtime from the bridge's shell:

.. code-block:: bash

   python -m isaaccapture.cloudxr.service stop

Supported devices
-----------------

.. list-table::
   :header-rows: 1
   :widths: 18 20 30 32

   * - Device
     - Plugin
     - What is carried
     - Notes
   * - :doc:`/device/hand_tracking/manus`
     - ``manus_hand_plugin``
     - Hand joints and sensor (schema) samples
     - Wrist poses come from the headset or controllers on the workstation.

Known limitations:

- Remote mode carries no haptic feedback.
- A left or right hand is accepted from one plugin at a time.
- The plugin does not reconnect after the bridge stops; restart it.
- The bridge and ``--remote`` run on Linux only.

.. _remote-device-bridge-add-remote:

Add ``--remote`` to a plugin
----------------------------

This section is for plugin authors who want to give their own plugin a
``--remote`` option. These steps follow the MANUS plugin;
:code-file:`src/plugins/remote_device_bridge/README.md` lists the build
limits.

1. Create the plugin's session through a ``core::PluginSessionFactory``
   instead of constructing ``core::OpenXRSession`` directly, as
   :code-file:`src/plugins/manus/core/manus_hand_tracking_plugin.cpp` does.
2. In the executable's ``main.cpp`` (:code-file:`src/plugins/manus/app/main.cpp`),
   accept ``--remote=<host>[:<port>]``, parse it with
   ``remote_plugin_session::parse_remote`` before the plugin starts, and pass
   ``remote_plugin_session::make_remote_plugin_session_factory`` instead of the
   local factory.
3. In the executable's ``CMakeLists.txt``
   (:code-file:`src/plugins/manus/app/CMakeLists.txt`), link
   ``Teleop::remote_plugin_session`` and define a compile flag only when that
   target exists. Put the code of step 2 under that flag, and stop with an
   error when ``--remote`` is given without it.

The remote session carries hand-tracking pushes, schema pushes and wrist
poses. Its pull channel exposes no trackers, so a plugin that reads trackers of
the workstation cannot use them over the bridge.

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
       line shows ``applied`` above 0.
     - The runtime has no wrist pose, so the MANUS plugin marks the joints as
       not tracked (see Wrist poses in
       :code-file:`src/plugins/remote_device_bridge/README.md`). Connect a
       headset or controllers to the runtime.
   * - ``stale`` stays above 0 on every bridge status line.
     - Samples reach the bridge, or wait for a push, longer than
       ``--max-sample-age-ms``; ``age_ms`` shows how long. Use a faster or
       less loaded link, or raise ``--max-sample-age-ms``.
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
     - ``--max-clients`` plugins are already connected. Stop one, or restart
       the bridge with a larger ``--max-clients``; then restart the refused
       plugin.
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
     - The plugin's schema samples are larger than ``--max-schema-bytes``.
       Reduce the plugin's maximum sample size; samples above the default
       are not known to work.
   * - The plugin stops with ``ManusHandPlugin: --remote requires a build with BUILD_PLUGIN_REMOTE_DEVICE_BRIDGE=ON``.
     - The plugin was built without the bridge library. Configure with
       ``-DBUILD_PLUGIN_REMOTE_DEVICE_BRIDGE=ON`` on Linux and rebuild.
   * - The bridge logs ``channel <id> refused: hand <side> is already owned by``.
     - Another plugin, through the bridge or locally on the workstation,
       already pushes that hand. The refused plugin keeps running but pushes
       nothing for that hand; if every hand is refused, its ``[bridge cN]``
       line keeps ``applied`` at 0. Stop the other, then restart this one.
   * - The plugin stops with ``ManusHandPlugin: --remote cannot be combined with the 'haptic' data set; use --datasets=human,sensors``.
     - Leave out ``--datasets``, or use ``--datasets=human,sensors``.
   * - The bridge stops with ``TcpSocket::listen(0.0.0.0:47500) failed: bind: Address already in use``.
     - Another bridge or program holds the port. Stop it, or pick another
       port with ``--listen``.
