.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Quick Start
===========

This guide walks through running a teleoperation session with an XR headset using CloudXR. By the
end you will have the retargeting pipeline processing live hand/controller data and printing gripper
commands to the terminal.

No headset? See :doc:`synthetic_xr` for desktop controller inputs and examples.

.. contents:: Steps
   :local:
   :depth: 1
   :backlinks: none

.. _check-out-code-base:

1. Check out code base (for examples)
-------------------------------------

Clone the repository and enter the project directory:

.. code-block:: bash

   git clone https://github.com/NVIDIA/IsaacCapture.git
   cd IsaacCapture

As a quick start guide, we don't need to build the code base from source. However, we still need
to clone the repository for a couple quick samples to run.

.. _install-isaaccapture-pip-package:

2. Install the ``isaaccapture`` pip package
-------------------------------------------

.. note::

   Upgrading from 1.5 or earlier? The import package and the distribution were both
   renamed from ``isaacteleop`` in 1.6, and ``import isaacteleop`` stopped working in 1.9.
   See :doc:`/development/migration`.

Install the package into a virtual environment. Without one, ``pip install`` fails on Ubuntu 24.04
with ``externally-managed-environment`` and ``uv pip install`` with ``No virtual environment
found``. In a new terminal, from the repository root, create and activate one with
`uv <https://docs.astral.sh/uv/>`__, which downloads the requested Python if the system lacks it
(Python 3.11 to 3.13 are supported). If ``uv`` is missing, install it first as shown in
:ref:`one-time-setup`.

.. code-block:: bash

   # --seed adds pip, so plain pip install also works in this venv.
   uv venv --python 3.11 --seed .venv
   source .venv/bin/activate

To use an existing venv, or a conda environment other than ``base`` (``uv`` treats ``base`` as a
system Python), activate it and skip ``uv venv``. Activate the environment again in every new
terminal you use for the steps below.

Install the latest stable release from PyPI:

.. code-block:: bash

   uv pip install 'isaaccapture[cloudxr,retargeters]~=1.0'

Pre-release builds are published between stable releases. Picking one up takes the NVIDIA index
and an opt-in to pre-release versions:

.. code-block:: bash

   uv pip install 'isaaccapture[cloudxr,retargeters]~=1.0' \
         --extra-index-url https://pypi.nvidia.com --prerelease=allow

The two commands above track the newest 1.x release. To follow this version of the documentation
(|version|) exactly, pin to the series it describes instead:

.. parsed-literal::

   uv pip install 'isaaccapture[cloudxr,retargeters]\ |pip_version_pin|\ ' \\
         --extra-index-url https://pypi.nvidia.com --prerelease=allow

Instead of installing the package from PyPI, you can build from source and install the local wheel.
See :doc:`../development/build_from_source/index` for more details.

.. _run-cloudxr-server:

3. Configure CloudXR (optional)
-------------------------------

The teleop examples in this guide bring CloudXR up for you when they connect —
you do **not** need to start the runtime in a separate terminal or source any
environment file. If nothing is serving yet, the example starts a CloudXR
service in the background and prints how to stop it; that service outlives the
example, so the headset stays connected from one run to the next.
When an example starts the service for the first time, it fetches the prebuilt
web client assets (when hosting locally) and asks you to review and accept the
EULA on the terminal; answer the prompt once and the acceptance is remembered
for subsequent runs.

.. TODO: ``Quest3`` is the profile every WebXR client uses — Quest, PICO, and the
   desktop-browser IWER emulator — so the name reads as a hardware restriction it
   does not impose. Either rename the profile or add a generic alias (e.g.
   ``webxr``) in the runtime, then update the default and the values listed below.

The CloudXR runtime uses the ``Quest3`` device profile by default. The name is
narrower than the profile: ``Quest3`` serves every WebXR client — Quest, PICO,
and the desktop-browser IWER emulator — so PICO users should keep it. Apple
Vision Pro connects natively and needs ``auto-native`` instead; the default is
not derived from the connected headset, so set it yourself. The profile is set
on the *runtime*, so applications inherit whatever the runtime they connect to
was started with. To override it, or any other setting, write a ``KEY=value``
env file and start the service with it (``--accept-eula`` is required on the
first detached start):

.. code-block:: bash

   echo 'NV_DEVICE_PROFILE=auto-native' > custom.env
   python -m isaaccapture.cloudxr.service start --accept-eula --cloudxr-env-config ./custom.env

The same ``--cloudxr-env-config`` flag is available on the teleop examples under
``examples/teleop``, which register CloudXR's launcher arguments through
``CloudXRLauncher.add_launcher_arguments()`` — but it applies only when the
example is the one starting the runtime. With a service already running the
example attaches to it instead, and prints which settings it had to ignore (see
:doc:`/references/cloudxr`). (The ROS 2 example takes the equivalent
``cloudxr_env_config`` ROS parameter instead.)
To inspect the resolved settings after startup:

.. code-block:: bash

   cat ~/.cloudxr/run/cloudxr.env

.. note::

   To manage the service yourself — check what is running, stop it, or use
   launch modes like ``--host-client`` and ``--setup-oob`` — see
   :doc:`/references/cloudxr`.

.. list-table:: Environment variables
   :header-rows: 1
   :widths: 25 15 35 25

   * - Variable
     - Default
     - Description
     - Values
   * - ``NV_DEVICE_PROFILE``
     - ``Quest3``
     - Device profile
     - ``auto-webrtc``, ``auto-native``, ``Quest3``, ``AppleVisionPro``
   * - ``NV_CXR_ENABLE_PUSH_DEVICES``
     - ``true``
     - Push device overseer for hand tracking
     - ``true``, ``false``
   * - ``NV_CXR_FILE_LOGGING``
     - ``true``
     - File-based logging (disable to print to console)
     - ``true``, ``false``

On Jetson Orin the launcher selects the experimental CloudXR runtime and
main-thread join automatically. You normally do not need to set
``ISAAC_TELEOP_CLOUDXR_EXP`` or ``ISAAC_TELEOP_CLOUDXR_JOIN_MAIN``; those are
overrides for debugging or forcing the stable path. See
:doc:`/references/cloudxr`.

.. _whitelist-firewall-ports:

4. Whitelist ports for Firewall
---------------------------------

CloudXR requires certain network ports to be open. Depending on your firewall configuration, you
might need to whitelist them manually.

.. dropdown:: Meta Quest and Pico headsets
   :open:

   For **Quest and Pico headsets** (web client), at the minimum, you need to whitelist the ports
   for the CloudXR runtime and wss proxy:

   .. code-block:: bash

      sudo ufw allow 47998/udp
      sudo ufw allow 49100,48322/tcp

   If you are running the web client from source (dev server), open both
   ports:

   .. code-block:: bash

      sudo ufw allow 8080,8443/tcp

.. dropdown:: Vision Pro client

   For **Vision Pro client**, you need to whitelist the ports for the CloudXR runtime and wss proxy:

   .. code-block:: bash

      sudo ufw allow 48010,48322/tcp
      sudo ufw allow 47998:48000,48005,48008,48012/udp

If a device plugin runs on another machine through the :doc:`/references/remote_device_bridge`, also allow
the bridge's port (47500 unless ``--listen`` names another):

.. code-block:: bash

   sudo ufw allow 47500/tcp

Please see the `CloudXR network setup`_ for more details for other network configurations (such as
running the CloudXR runtime and wss proxy in containerized environment; or using Vision Pro client).

For :ref:`remote sessions <remote-sessions>`, allow the robot machine to
connect to the workstation on TCP port 47600. If you also enable the
WebSocket listener, allow its port (47601 by default) from the same address.
Replace ``ROBOT_IP`` with the address of the robot machine.

.. code-block:: bash

   sudo ufw allow from ROBOT_IP to any port 47600 proto tcp

.. _connect-xr-headset:

5. Connect an XR headset
------------------------

.. _connect-quest-pico:

.. dropdown:: Meta Quest, PICO headset, or desktop browser
   :open:

   No physical headset required for a quick test: open
   `nvidia.github.io/IsaacCapture/client`_
   in a **desktop browser** — IWER (Immersive Web Emulator Runtime) loads automatically and
   emulates a Meta Quest 3 headset.

   For a real headset, open the same URL in your **Meta Quest or PICO browser**.
   On PICO Space Pro, select **PICO Space Pro** under **Advanced settings → Device Profile**.

   .. note::

      The default client shows an in-XR control panel with connection information and controls
      useful during development. To hide it, open **Advanced settings → In-XR comfort** before
      connecting and set **Control panel when entering XR (saved per teleop application)** to
      **Hide control panel**. Use the small **Show** control to reopen it in XR. See
      :ref:`camera-streaming-web-client`.

   .. important::

      If using a physical headset, make sure it is updated to the latest firmware before connecting.
      Older firmware may ship an outdated WebXR runtime that fails to connect or streams with reduced
      functionality.

   .. note::

      The default streaming settings are 72 FPS and 25 Mbps for Quest headsets,
      72 FPS and 100 Mbps for PICO 4 Ultra, and 90 FPS and 100 Mbps for PICO Space Pro.
      You can adjust both under **Advanced settings** in the control panel.
      Higher bitrates can saturate a typical 5 GHz Wi-Fi link and cause reprojection judder.

      The client remembers your settings between sessions. A saved profile other than
      ``Custom`` picks up the current recommended values on the next load, so updated
      defaults reach you without clearing browser storage. Switch the profile to
      ``Custom`` if you want your manual values to stick.

   .. note::

      When a teleop example starts the CloudXR service, it hosts the matching web client at
      ``https://<your-ip>:48322/client/`` by default and prints that URL. The GitHub Pages URL above
      remains available; pass ``--no-host-client`` to disable local hosting. Port 48322 is already
      whitelisted in step :ref:`whitelist-firewall-ports`. See :doc:`/references/cloudxr` for service
      hosting and existing-service behavior.

   .. tab-set::
      .. tab-item:: CloudXR web client

         .. figure:: ../_static/cloudxr-web-client-howto.png
            :alt: CloudXR web client usage instruction
            :align: center

            **Figure:** CloudXR web client usage instruction

      .. tab-item:: Privacy warning

         .. figure:: ../_static/cloudxr_accept_cert_not_private.png
            :alt: Browser privacy warning for self-signed certificate

            **Figure:** Browser privacy warning for self-signed certificate

      .. tab-item:: Certificate accepted

         .. figure:: ../_static/cloudxr_accept_cert_accepted.png
            :alt: Certificate accepted page

            **Figure:** Certificate accepted page

   As illustrated in the figure above, there are 3 steps to connect to your headset:

   1. Enter the IP address of the workstation running CloudXR
   2. Accept the self-signed SSL certificate, which was created automatically during :ref:`run-cloudxr-server`:

      - Click the **Click https://<ip>:48322/ to accept cert** link that appears on the page.
      - In the new tab, you will see a **"Your connection is not private"** warning. Click **Advanced**, then **Proceed to <ip> (unsafe)**.
      - Once accepted, the page will show **Certificate Accepted**. Navigate back to the CloudXR.js client page.

   .. important::

      **Jetson Orin:** when the CloudXR runtime runs on Orin, set **Video Codec** to
      **H.264** in the CloudXR web client.

   3. Click **Connect** to begin teleoperation.

   .. note::
      On PICO 4 Ultra, the web client refreshes after session ends and connection
      failures by default, keeping the last error visible until a stream connects.
      See :ref:`web client refresh troubleshooting <cloudxr-web-client-refresh>`
      for refresh settings and retry behavior.

      For advanced usage and troubleshooting of CloudXR, see the `CloudXR documentation`_ for more
      details.

   .. dropdown:: Offline / air-gapped use

      On **first run**, the launcher syncs the published web client into
      ``~/.cloudxr/static-client/`` (override with ``TELEOP_WEB_CLIENT_STATIC_DIR``):
      ``index.html``, ``bundle.js``, and ``bundle.emulator.js``. Subsequent runs
      are offline once those files are cached.

      For a **true air-gapped machine**, copy the full ``build/`` output (or the
      matching directory from `nvidia.github.io/IsaacCapture/client`_) into
      ``~/.cloudxr/static-client/`` on the air-gapped host before the first run.

   The source code for the web client is in the :code-dir:`deps/cloudxr/webxr_client/` directory.
   To build the web client from source, see :doc:`../development/build_from_source/webxr`.

.. _connect-apple-vision-pro:

.. dropdown:: Apple Vision Pro

   For Apple Vision Pro, you will need to build and install the Isaac XR Teleop Sample Client. Follow
   the instructions in the `Isaac XR Teleop Sample Client for Apple Vision Pro`_ repository to build
   and install the sample client on your Apple Vision Pro.

   .. note::

      You will need v3.0.0 or newer of the `Isaac XR Teleop Sample Client for Apple Vision Pro`_
      to connect to Isaac Teleop.


.. _run-teleop-example:

6. Run a teleop example
------------------------

Install the teleop examples into the environment from step 2, then run the
simplified gripper retargeting example. This demonstrates the full
pipeline: reading XR controller input via CloudXR, retargeting it through the
``GripperRetargeter``, and printing the resulting gripper command values:

.. code-block:: bash

   uv pip install -e ./examples/teleop
   python -m isaaccapture_examples.teleop.gripper_retargeting_example_simple

Once running, squeeze the **right controller trigger** to control the gripper.
``GripperRetargeter`` emits binary commands: ``+1.00`` means open and ``-1.00``
means closed. With the default configuration, trigger values above ``0.5``
close the gripper; values at or below ``0.5`` open it. The analog trigger value
is thresholded by the retargeter, so intermediate output values are not expected.
You should see periodic status output:

.. code-block:: text

   ============================================================
   Gripper Retargeting - Squeeze triggers to control grippers
   ============================================================

   Gripper command: +1.00 = open, -1.00 = closed (trigger > 0.5).
   Running until Ctrl+C.
   [  0.5s] Right: 1.00
   [  1.0s] Right: -1.00
   [  1.5s] Right: 1.00
   ...

The example runs until you press **Ctrl+C**. To stop automatically after a
chosen duration, measured after session startup, pass ``--duration``:

.. code-block:: bash

   python -m isaaccapture_examples.teleop.gripper_retargeting_example_simple --duration 20

``--duration 0`` also runs until Ctrl+C. Both a timed run and Ctrl+C announce
that the session is closing, then print ``Session closed.`` after cleanup.
Stream or cleanup errors still propagate; a browser stream error is not the
expected completion message. For troubleshooting, retain the Python traceback,
CloudXR runtime logs, and browser error and stop-reason codes.

For proportional controller input, read ``ControllerInputIndex.TRIGGER_VALUE``
or use ``SO101GripperRetargeter`` for SO-101 jaw closedness in ``[0, 1]``
(``0`` open, ``1`` closed); see :doc:`../references/retargeting/so101`.

To try other examples, run another module of ``isaaccapture_examples.teleop``
the same way; :code-file:`examples/teleop/README.md` lists them all. For instance:

- ``se3_retargeting_example`` — maps hand or controller poses to
  end-effector poses (absolute or relative), with the same ``--duration`` and Ctrl+C behavior
- ``dex_bimanual_example`` — bimanual dexterous hand retargeting
- ``gripper_retargeting_example`` — full gripper example with more
  configuration options

Next steps
----------

.. grid:: 2
   :gutter: 3

   .. grid-item-card::

      .. image:: ../_static/isaaclab.jpg
         :alt: Isaac Lab

      ^^^^^^^^^^^^^

      **Teleoperation in Isaac Lab**

      Follow instructions in `Teleoperation and Imitation Learning with Isaac Lab Mimic`_ to know
      more about how to collect demonstrations with Isaac Lab and how to augment them with Isaac
      Lab Mimic and train imitation learning policies.

      If you are new to Isaac Lab, follow instructions in `Isaac Lab Quick Start`_ to get started.

   .. grid-item-card::

      .. image:: ../_static/isaacros.png
         :alt: Isaac ROS

      ^^^^^^^^^^^^^

      **Teleoperation with Isaac ROS**

      For a complete `Isaac ROS`_ pipeline, follow `Teleoperation with Isaac GR00T and Unitree G1`_
      — an end-to-end workflow that combines Isaac Teleop, CloudXR, and ROS 2 to teleoperate a
      Unitree G1 humanoid. You validate the setup in MuJoCo, then deploy on real hardware over a
      Jetson AGX Thor, as a precursor to data collection and imitation learning.

      .. rst-class:: trademark-notice

      *ROS is a trademark of Open Robotics.*

More Information
----------------

- :doc:`teleop_session` — learn how ``TeleopSession`` works and how to build
  custom retargeting pipelines
- :doc:`../development/visualization` — visualize robot camera and sensor feeds in an XR headset
  (and share a single XR session with your teleop pipeline)
- :doc:`../development/build_from_source/index` — build the C++ core, Python bindings, and plugins
  from source

..
   References
.. _`CloudXR documentation`: https://docs.nvidia.com/cloudxr-sdk/latest/index.html
.. _`Isaac XR Teleop Sample Client for Apple Vision Pro`: https://github.com/isaac-sim/isaac-xr-teleop-sample-client-apple
.. _`Isaac Lab Quick Start`: https://isaac-sim.github.io/IsaacLab/develop/source/isaaclab/quickstart.html
.. _`Teleoperation and Imitation Learning with Isaac Lab Mimic`: https://isaac-sim.github.io/IsaacLab/develop/source/features/imitation-learning/teleop_imitation.html
.. _`CloudXR network setup`: https://docs.nvidia.com/cloudxr-sdk/latest/requirement/network_setup.html#ports-and-firewalls
.. _`Isaac ROS`: https://nvidia-isaac-ros.github.io
.. _`Teleoperation with Isaac GR00T and Unitree G1`: https://docs.nvidia.com/learning/physical-ai/gr00t-e2e-workflow/latest/real-robot-workflow/real-teleop.html
