.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _dedicated-cloudxr-runtime:

CloudXR Service
===============

A host runs **one** CloudXR runtime, and the CloudXR service owns it, together
with the WSS proxy the headset connects through. Applications attach to
whichever runtime is serving rather than starting their own, so the runtime —
and the headset connection — outlives the application using it.

The teleop examples start a service themselves if none is running (see
:ref:`run-cloudxr-server` in the quick start), and print a notice when they do,
because that service keeps running after the example exits.

Start the service yourself to keep the headset connected across application
restarts during development, to use OpenXR applications without the built-in
CloudXR launcher, or to use the out-of-band (OOB) automation flags that only
the service exposes.

.. contents:: Sections
   :local:
   :depth: 1
   :backlinks: none

Start the service
-----------------

With the ``isaaccapture`` package installed (including the ``cloudxr`` extra,
see :ref:`install-isaaccapture-pip-package`), start the service. The first run
downloads the CloudXR Web Client SDK:

.. code-block:: bash

   python -m isaaccapture.cloudxr.service start --accept-eula

``start`` detaches the service from your terminal: it keeps running when the
shell that started it exits, so you can close the window, and every command in
the next section finds it again.

Review the licence before accepting it. A detached service has no terminal
to prompt on, so ``start`` requires ``--accept-eula`` to record acceptance in
``~/.cloudxr/run/eula_accepted`` once per install directory. If you omit the
flag before accepting, the error message links to the licence.

Use ``run`` in place of ``start`` to keep the service in the foreground.
It prompts for the EULA when it has a terminal, prints output there and
stops on ``Ctrl+C``.

You should see output similar to:

.. figure:: ../_static/cloudxr-run-output.png
   :alt: CloudXR service startup output
   :align: center

   **Figure:** CloudXR service startup output

.. note::

   ``python -m isaaccapture.cloudxr`` still works and is equivalent to
   ``python -m isaaccapture.cloudxr.service run``. It warns on startup and is
   removed in Isaac Capture 1.7.

Take note of the ``source ~/.cloudxr/run/cloudxr.env`` path in the output. You
will need it in :ref:`load-cloudxr-environment-variables`.

Manage the service
------------------

Every command below is a subcommand of
``python -m isaaccapture.cloudxr.service``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Command
     - What it does
   * - ``start``
     - Start a detached service. Refuses if a runtime is already serving,
       rather than dropping the live session.
   * - ``run``
     - Run in the foreground until ``Ctrl+C``.
   * - ``stop``
     - Stop the detached service and tear the runtime down with it. Exits
       cleanly when there is nothing to stop.
   * - ``status``
     - Report the running session — device profile, log files, client URL,
       and whether it is detached or in the foreground. Exits non-zero when
       no runtime is serving, so scripts can gate on it.
   * - ``logs``
     - Show the detached service's log. Use ``-n`` to choose how many lines
       to show and ``-f`` to follow new entries.

``status`` reports the session that is actually running, recovered from the
service's own command line — not the defaults of the command you just typed.

Optional launch modes
---------------------

With a plain start, open the GitHub Pages client URL on the headset over
WiFi, accept the certificate and click **CONNECT**.

“Optional launch modes” in the
:code-file:`service README <src/python/isaaccapture/cloudxr/service/README.md>`
compares the commands for hosting the client locally, automating the headset
browser over USB and routing all traffic over USB. It also explains where
the teleop examples host the client by default. See also
:doc:`/references/oob_teleop_control`.

USB-local startup checks
------------------------

If the service cannot confirm the headset is awake, it skips the transfer
and does not open the browser. A slow link or incomplete transfer produces
a warning and startup continues.

The :code-file:`USB-local startup guide <src/python/isaaccapture/cloudxr/usb_health.md>`
describes the checks, where to find the JSON report, how long reports are
kept and what the transfer measurements include.

Re-open the client on the headset
---------------------------------

If the headset browser is closed or navigated away, re-open the client from
another terminal without restarting the service:

.. code-block:: bash

   python -m isaaccapture.cloudxr.webclient

This uses ``adb`` over USB to open the versioned client with the host's IP
address (``serverIP``) and port (``port``) pre-filled. Pass a URL to override
the target. A URL containing
``oobEnable=`` opens unchanged, so you can restore an OOB or USB-local session
by passing the URL the service printed.

The command only opens the page. Accepting the certificate and clicking
**CONNECT** remain the responsibility of the CDP automation for ``--setup-oob``.
Use ``--print-only`` to resolve the URL without touching ``adb``, or ``--help``
for the full argument handling.

.. _load-cloudxr-environment-variables:

Load CloudXR environment variables
----------------------------------

Applications that embed ``CloudXRLauncher``, including the teleop examples,
load the environment themselves. For other OpenXR applications, point the
OpenXR loader at CloudXR by running this command in each new terminal, then
start the application in that same terminal.

.. code-block:: bash

   source ~/.cloudxr/run/cloudxr.env

“Load CloudXR environment variables” in the
:code-file:`configuration guide <src/python/isaaccapture/cloudxr/service/configuration.md>`
explains what the service writes on startup, what sourcing the file sets
and how to inspect the active settings.

Run teleop examples against the service
---------------------------------------

The examples under ``examples/teleop`` attach to the running service without
extra arguments. Install them once from the repository root, as in
:ref:`run-teleop-example`.

.. code-block:: bash

   uv pip install -e ./examples/teleop

Start the service if it is not already running.

.. code-block:: bash

   python -m isaaccapture.cloudxr.service start --accept-eula

Run the gripper retargeting example.

.. code-block:: bash

   python -m isaaccapture_examples.teleop.gripper_retargeting_example_simple

The example leaves the service running when it exits, so the headset stays
connected and the next run reattaches to the same session.

Use a system OpenXR runtime (no CloudXR attach)
-----------------------------------------------

If another runtime is already configured or only one runtime can run on the
host, see “Use a system OpenXR runtime” in the
:code-file:`service README <src/python/isaaccapture/cloudxr/service/README.md>`.
It shows how to run the example without starting or attaching to CloudXR
and how to skip the CloudXR environment checks.

Run the service in a container or CI
------------------------------------

Use ``run`` as the container entrypoint. With ``start``, the main process
would exit immediately and take the runtime with it.

“Run the service in a container or CI” in the
:code-file:`service README <src/python/isaaccapture/cloudxr/service/README.md>`
covers accepting the EULA without a terminal, embedding the runtime in the
application, attaching other containers and skipping the interactive pause.
If the application cannot start its own runtime because one is already
serving, stop that service or attach to it instead.

.. _cloudxr-deferred-oob-connect:

Connect the OOB headset after application startup
-------------------------------------------------

To delay OOB automation and WebSocket signaling, set ``defer_oob_connect=True``
on the service (``CloudXRService``) or its launcher (``CloudXRLauncher``).
The default, ``False``, connects immediately.

Enable OOB automation with ``setup_oob=True`` and set ``NV_DEVICE_PROFILE``
to a fixed device profile (not ``auto*``). With ``CloudXRLauncher``, also set
``run_embedded=True`` to run the service in the application process.
Call ``connect_headset()`` to start the connection after the OpenXR session
and renderer are ready.

Configuration
-------------

An application that attaches uses the running configuration. If it reports
ignored settings, you can press any key during the five-second pause to
abort. Restart the service to apply changes to settings or client hosting.

If the requested OOB or USB-local mode differs or cannot be verified,
attachment fails. Stop the service and restart it in the requested mode.

.. Preserve the former launcher overrides table's HTML anchor.

.. _id3:

The :code-file:`configuration guide <src/python/isaaccapture/cloudxr/service/configuration.md>`
covers runtime options, how the launcher handles mismatches when attaching,
and the launcher overrides for the runtime package and main-thread join on
Jetson Orin and other platforms.

Troubleshooting
---------------

.. _cloudxr-web-client-refresh:

PICO 4 Ultra keeps failing when retrying a connection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After a failed connection, refresh the PICO browser page before clicking
**Connect** again. Retrying without a refresh can keep failing.

In the web client's **Troubleshooting** settings, **Auto Refresh on Session End**
defaults to **Refresh on any session end (including errors)** for the **Pico 4
Ultra** profile. It reloads the page after a clean disconnect or failure once
automatic reconnect attempts are exhausted.

Other profiles default to **Never refresh**. Choose **Refresh on clean session
end** to reload only after a clean disconnect.

Changing the setting selects **Custom** and saves your choice. Selecting a
named profile restores its defaults, while selecting **Custom** preserves
the current settings.

With browser session storage available, the last error and any hexadecimal
CloudXR error code survive automatic and manual refreshes in the same tab
until a stream connects successfully. A restored error does not trigger
another refresh, so click **Connect** to retry.

.. _cloudxr-form-factor-unavailable:

``xrGetSystem`` fails with ``XR_ERROR_FORM_FACTOR_UNAVAILABLE`` (-35)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Error -35 means the runtime loaded successfully when ``xrCreateInstance``
created the OpenXR instance, but ``xrGetSystem`` cannot find a headset system
because no headset session is attached. A missing runtime gives -51
(``XR_ERROR_RUNTIME_UNAVAILABLE``). Check the following in order.

1. A client is connected. The headset must have loaded the web client and
   clicked CONNECT; until then there is no system to return.
2. The device profile matches the device. ``python -m isaaccapture.cloudxr.service
   status`` prints the profile the running service was started with.
3. The application is talking to the runtime you think it is. Applications that
   do not embed ``CloudXRLauncher`` need ``source ~/.cloudxr/run/cloudxr.env``
   first to point the OpenXR loader at CloudXR.

An application that appears to hang at startup is usually waiting for a
headset, so work through the checks above. You can start the application
before putting the headset on.

By default, ``OpenXRSession`` waits for a system (``wait_for_system=true``).
It logs
``OpenXR HMD form factor is unavailable; waiting for a system...`` once and
retries every second with no timeout.

In Python the binding holds the GIL during the wait, so ``Ctrl-C`` is only
delivered when a system appears. C++ callers can pass ``wait_for_system=false``
to get the error immediately, but Python does not expose this option.

For visualization, ``VizSessionConfig`` still fails immediately with
``xr_system_wait_seconds = 0`` (no wait for a system).
