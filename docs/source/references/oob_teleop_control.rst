.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Out-of-Band Teleop Control
==========================

The **OOB (out-of-band) teleop control hub** lets you coordinate Isaac Teleop
from outside the headset — read streaming metrics, inspect connected clients,
and push configuration changes — over the **same TLS port** as the CloudXR
proxy.

The default proxy port is **48322**. Use ``PROXY_PORT`` to change it.

Architecture
------------

.. list-table::
   :header-rows: 1
   :widths: 20 41 39

   * - Component
     - What it does
     - Reference
   * - **Streaming host**
     - Runs the CloudXR runtime, WSS proxy and OOB hub. Opens the teleop
       page and clicks CONNECT on the headset.
     - .. _environment-variables:

       :code-file:`Environment variables <src/python/isaaccapture/cloudxr/oob_teleop_env.md>`
       for ports, addresses, bookmarks, headset and browser selection,
       recordings and recovery timing.
   * - **XR headset**
     - Runs the Isaac Teleop web client in the browser, reports streaming
       metrics and receives configuration changes.
     - .. _web-client-integration:
       .. _url-query-parameter-overrides:

       :code-file:`Web client integration <deps/cloudxr/webxr_client/oob_teleop.md>`
       covers the connection URL, saved settings, profile and bookmark
       overrides, token handling and bundle requirements.
   * - **OOB hub**
     - Registers headsets over WebSocket and collects their metrics.
     - .. _websocket-protocol:
       .. _registration-first-message:
       .. _headset-hub-clientmetrics:
       .. _browser-health-exchange:
       .. _id1:

       :code-file:`WebSocket protocol <src/python/isaaccapture/cloudxr/oob_teleop_hub.md>`
       describes registration, metrics by cadence, XR tracking status and
       browser health messages.
   * - **Operator or scripts**
     - Read state and push configuration over HTTP using ``curl``, a browser
       or custom tooling.
     - .. _http-api:
       .. _get-api-oob-v1-state:
       .. _get-api-oob-v1-config:
       .. _get-api-oob-v1-connect:

       :code-file:`HTTP API <src/python/isaaccapture/cloudxr/oob_teleop_hub.md>`
       shows state and configuration requests and responses, supported
       keys, headset targeting and deferred setup.

Quick start
-----------

**Step 1 — Start the streaming host with OOB enabled**

For automatic setup with Wi-Fi streaming, put ``adb`` (Android SDK Platform
Tools) on ``PATH``. Connect the headset by USB with USB debugging enabled. The cable
carries ADB commands. The web page and stream use the same Wi-Fi network
as the streaming host.

On first use, we recommend running once without ``--setup-oob``. Check that
``adb devices`` lists the headset and manually accept the self-signed certificate in the
headset browser on both the web client page and ``https://<host>:48322``.

Add ``--setup-oob`` to start the hub and automate headset setup. Use
``--accept-eula`` on first run to accept the license agreement.

.. code-block:: bash

   python -m isaaccapture.cloudxr.service run --accept-eula --setup-oob

The host checks prerequisites and starts the WSS proxy and hub. It waits for
one ready headset, opens the teleop page via ``adb shell am start``, accepts
the certificate and clicks **CONNECT** via Chrome DevTools Protocol (CDP).

Look for the proxy and hub in the startup output.

.. code-block:: text

   CloudXR WSS proxy: running, log file: /home/<user>/.cloudxr/logs/wss.2026-04-13T202133Z.log
           oob:       enabled  (hub + USB adb automation — see OOB TELEOP block)

Startup confirms only that the host is listening. Headset setup continues
even if no headset is attached at startup.

.. _authentication:

**Authentication.** Every hub operation requires a token. For ``<CONTROL_TOKEN>``,
use the token you set with ``CONTROL_TOKEN`` or the random session token
printed in the startup banner on the command-line service's stdout. If you use
``service start`` to start the service, look for the banner in ``service.log``
in the logs directory.
An application that embeds ``CloudXRService(setup_oob=True)`` has no startup
banner. Read the token from ``service.control_token`` (``None`` without
``setup_oob``).
The :code-file:`hub guide <src/python/isaaccapture/cloudxr/oob_teleop_hub.md>`
explains how to pass tokens over HTTP and WebSocket and retrieve the token
in an embedded service.

**If the OpenXR application starts later**, add ``--defer-oob-connect`` to
delay headset setup until there is a stream. Once the application has its
OpenXR session, the ``curl`` request releases setup. In the commands
below, ``X-Control-Token`` supplies the session token and ``-k`` skips the
self-signed certificate check.

.. code-block:: bash

   python -m isaaccapture.cloudxr.service run --accept-eula --setup-oob --defer-oob-connect
   # once the application has its OpenXR session:
   curl -k -H "X-Control-Token: <CONTROL_TOKEN>" https://localhost:48322/api/oob/v1/connect

**To run without ADB** in a container, CI or a wireless-only environment,
set ``TELEOP_OOB_HUB_ONLY=1`` with ``--setup-oob``. This Wi-Fi-only mode
cannot be combined with ``--usb-local``, which routes streaming over USB.

.. code-block:: bash

   TELEOP_OOB_HUB_ONLY=1 python -m isaaccapture.cloudxr.service run --accept-eula --setup-oob

Hub-only mode does not launch the headset or deliver a bookmark. Build
the URL in step 2 and open it manually.

**Step 2 — (Manual fallback) Open the web client on the headset**

If ADB automation fails or you use hub-only mode, open this URL in the
headset browser.

.. parsed-literal::

   |web_client_url|\ ?oobEnable=1&serverIP=<HOST_IP>&port=48322#?controlToken=<CONTROL_TOKEN>

``oobEnable=1`` enables the control channel. Set ``serverIP`` to the streaming
host's LAN IP (``<HOST_IP>``) and ``port`` to the proxy port. All three are
required. Without the address or port, streaming still works but the client
silently skips hub registration and metrics.

On page load, URL parameters such as ``serverIP``, ``port``, ``codec`` and
``panelHiddenAtStart`` can override settings restored from ``localStorage``. The
client applies these values to the form without saving them. For the full list of
form overrides, see the entries with an ``elementId`` in
:code-file:`params.ts <deps/cloudxr/webxr_client/src/config/params.ts>`. The
client skips values rejected by a parameter's validator.

When no URL override is present, form fields restore from ``localStorage``, with one
exception: a saved device profile other than ``Custom`` is re-applied from the current
profile table at startup, so profile default updates (frame rate, bitrate, codec)
reach returning clients. Only ``Custom`` keeps manually edited values.

Put the session token in ``controlToken`` in the URL fragment, replacing
``<REDACTED>`` if you copied the banner's bookmark. Without the token the
hub rejects the headset and the client does not retry.

.. warning::

   Treat the bookmark as a secret. The fragment stays out of the browser
   request but is visible to the page, in ADB command arguments and to
   anyone who sees the URL.

   Putting the token in the query instead sends it in the request.

**Step 3 — Verify the headset registered with the hub**

From a PC on the same network, query the hub for connected headsets.

.. code-block:: bash

   curl -k -H "X-Control-Token: <CONTROL_TOKEN>" https://<HOST_IP>:48322/api/oob/v1/state

Look for your headset in ``"headsets"`` with ``"connected": true`` to confirm
registration. If the list is empty, check the address and port in the
headset URL and verify that the headset can reach the host.

**Step 4 — (Optional) Push config to the headset**

Before or after the stream connects, push the server address, proxy port
and video codec (``codec=av1`` in this example) to the headset.

.. code-block:: bash

   curl -k -H "X-Control-Token: <CONTROL_TOKEN>" "https://<HOST_IP>:48322/api/oob/v1/config?serverIP=<HOST_IP>&port=48322&codec=av1"

See the :code-file:`HTTP API in the hub guide <src/python/isaaccapture/cloudxr/oob_teleop_hub.md>`
for the supported configuration keys and how to target one headset.

**Step 5 — Stream and poll for metrics**

If automation did not click **CONNECT**, press it on the headset. Once
streaming begins, the headset reports metrics every 500 ms by default.
If you selected a recording before CONNECT, start replay yourself.
Poll the hub from a PC to collect metrics.

.. code-block:: bash

   # Poll every 2 seconds (adjust to taste)
   watch -n 2 'curl -sk -H "X-Control-Token: <CONTROL_TOKEN>" https://<HOST_IP>:48322/api/oob/v1/state | python3 -m json.tool'

Look in each headset's ``metricsByCadence`` for live metrics grouped by
how often the client reports them. Cached samples age even when reported
again, and metrics clear when the stream stops.

ADB automation
--------------

**Headset selection.** If more than one ADB device is visible, set
``ANDROID_SERIAL`` before startup to select the intended Meta Quest or PICO.
If selection is ambiguous, restart with that serial. If the selected headset
disconnects or loses authorization, the service waits for it and ignores
other devices.

**If setup stalls**, check the progress messages for ADB authorization,
missing Wi-Fi or USB problems. An absent, offline or unauthorized headset
or a failed browser recovery leaves the host running. It retries every
five seconds for 60 seconds, then checks every five seconds until a device,
network, rule or browser change starts another recovery attempt.

If the host has clicked **CONNECT** but is still waiting for a fresh browser
report, it keeps checking without clicking again. If automation fails,
use ``chrome://inspect/#devices`` on the PC or tap **CONNECT** on the headset.
To reopen the page without restarting the launcher, pass the step 2 bookmark
to ``python -m isaaccapture.cloudxr.webclient`` (see :doc:`/references/cloudxr`).

**Automatic presence recovery** needs authorized ADB access to the selected
headset in both Wi-Fi and USB-local mode. It preserves the browser page
and XR session, changes no headset settings and stops with the service.

- A sleeping PICO wakes automatically only when its supported proximity
  sensor detects you wearing it. Wake it manually if sensor data is missing
  or private, or the sensor reports that you are away.
- Recovery allows up to three attempts five seconds apart, even if the
  headset wakes briefly. If recovery fails, take the headset off and put
  it back on or press the power button.
- Quest gets one wake request before browser automation. Wake unknown
  devices manually. If the service reports the headset asleep, wear or
  unlock it or cover its proximity sensor.
- An awake headset may still lack tracking. Wait for fresh visible XR
  frames and head poses to confirm recovery after a session or visibility
  change resets tracking freshness.
- Missing controllers alone do not indicate a failure in head-only or
  hand-tracking modes.

**If the runtime stops** with ``OOB stopped``, an unexpected worker or proxy
exit has cleared readiness and streaming status. Check ``service status``
for the retained failure reason and the session's WSS log for details, even
in hub-only mode.

The :code-file:`setup and recovery guide <src/python/isaaccapture/cloudxr/oob_teleop_lifecycle.md>`
covers ADB and browser automation, wake attempts, progress messages,
readiness checks and fatal failures.

USB-local mode (``--setup-oob --usb-local``)
--------------------------------------------

Use ``--usb-local`` with ``--setup-oob`` to carry the web client, signalling
and WebRTC media over USB. Install the apt packages ``adb``
(``android-tools-adb``) for headset access and ``coturn`` for the media relay.
No Node.js or ``npm`` is required at runtime.

Keep the headset connected to Wi-Fi throughout the session so WebRTC can
find a network interface. The headset needs no internet access.

.. code-block:: bash

   python -m isaaccapture.cloudxr.service run --accept-eula --setup-oob --usb-local

After the selected headset is ready, the launcher creates ``adb reverse``
rules for 48322 (the WSS proxy and the web client), 49100 (the CloudXR
backend) and 3478 (TURN). ``USB_BACKEND_PORT`` names the CloudXR backend
port the headset reaches via ``adb reverse`` (default ``49100``).
``USB_TURN_PORT`` names the coturn TURN-server port for WebRTC ICE relay
(default ``3478``).

The launcher clears the teleop page's stored settings, cookies and cache
once per selected session so stale settings cannot override the URL. It
skips this step if the headset browser is not running yet.

After cable loss, reconnect the same headset. The host repairs the
connection and gives the client time to reconnect in the existing tab,
even if the client is not retrying.

Fresh stream metrics resume the session. A stable terminal event allows one
**CONNECT** click in that tab, and the host relaunches the browser only
if no usable tab survives.

The USB-local section of the
:code-file:`setup and recovery guide <src/python/isaaccapture/cloudxr/oob_teleop_lifecycle.md>`
describes startup, port forwarding, browser storage, network checks and
repairs after transport loss.

Troubleshooting
---------------

Teleop client error: "No local connection candidates" (0xC0F2220F)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

WebRTC needs a non-loopback interface with an IP address even in USB-local
mode. Associate the headset with any Wi-Fi network and retry. A phone
hotspot without a SIM or an open access point without login works.

Restoring Wi-Fi resumes recovery. A failed ADB check indicates cable or
transport loss. See the network checks in the
:code-file:`setup and recovery guide <src/python/isaaccapture/cloudxr/oob_teleop_lifecycle.md>`
for how the host distinguishes the two failures.

Web client UI has no text (OOB / ``--host-client``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``--host-client``, the proxy serves the web client. A missing or
outdated static cache, especially a truncated ``bundle.js``, can leave the
in-VR panel without text.

Check the static directory set by ``TELEOP_WEB_CLIENT_STATIC_DIR`` for
``index.html`` (the page), ``bundle.js`` (the app, panel and font) and
``bundle.emulator.js`` (desktop emulation). Run the launcher once with
network access, copy a full ``npm run build`` output or use the GitHub Pages
URL directly. See :doc:`../development/build_from_source/webxr`.

If startup rejects an older local bundle, run ``npm run build`` in
``deps/cloudxr/webxr_client`` and point ``TELEOP_WEB_CLIENT_STATIC_DIR`` at
its ``build`` directory before starting the service. The
:code-file:`web client guide <deps/cloudxr/webxr_client/oob_teleop.md>`
explains the browser health and bookmark token support required of the bundle.

CDP: startButton marked failed / not actionable
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A missing browser capability disables the CONNECT button (``startButton``)
and stops automation. The button reads ``CONNECT (capability check failed)``.

Open the teleop URL manually on the headset and read the error message
to identify the missing capability. Check whether WebLayer opened the
page instead of Meta Quest Browser or device policy disabled WebGL2.
The :code-file:`web client guide <deps/cloudxr/webxr_client/oob_teleop.md>`
lists the capability checks and explains the WebLayer fallback.

``coturn`` not found / TURN server failed to start
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``--usb-local`` requires coturn to relay WebRTC media between
the headset (TCP via adb reverse) and the CloudXR backend (UDP on
loopback).

Install the relay with ``sudo apt-get install -y coturn``. The launcher
starts its own ``turnserver`` process on 127.0.0.1:3478. No systemd service
is needed. Stop the system ``coturn.service`` if enabled to avoid a conflict.

Inspect ``/tmp/coturn-cloudxr-3478.log`` for bind errors or credential
mismatches. The launcher truncates this file on every start so only the
current session's output is present.

Tab not found within timeout
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The headset's default URL handler is something other than Meta
Quest Browser (e.g. WebLayer on Meta Quest) and did not open the teleop
URL in a browser with remote-debugging exposed.

Open ``chrome://inspect#devices`` on this PC, inspect the
headset tab manually, and click CONNECT. Or set a different default
browser on the headset.

WebXR static download fails (offline / proxy)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On first run, the launcher syncs the client page and both bundles into the
static directory. Behind a proxy or without internet access, this fails and
``--usb-local`` aborts.

Pre-stage the full client ``build/`` tree (or the published
``/client/<version>/`` directory) into the static dir, then re-run. The
launcher only downloads missing or empty files. Override the target directory
via ``TELEOP_WEB_CLIENT_STATIC_DIR``.
