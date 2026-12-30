.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Build WebXR Client
==================

.. tip::

   A prebuilt CloudXR web client is available at |web_client_url|.
   You only need to build from source if you want to customize the client.

The Isaac Teleop WebXR client streams VR/AR content from a CloudXR Runtime server
to the browser. See the `CloudXR.js documentation`_ for advanced SDK features.
The source is in :code-dir:`deps/cloudxr/webxr_client/`.

.. contents:: Steps
   :local:
   :depth: 1

Prerequisites
-------------

- Node.js (v20 or higher). Ubuntu's ``nodejs`` apt package is older (18.x on Ubuntu 24.04), so
  install a current release from `Node.js downloads <https://nodejs.org/en/download>`_ (for
  example with nvm) and check it with ``node --version``. ``npm`` ships with it.

1. Download CloudXR.js SDK
--------------------------

From the project root, set up the CloudXR environment and download the SDK:

.. code-block:: bash

   source scripts/setup_cloudxr_env.sh
   scripts/download_cloudxr_sdk.sh

The :code-file:`WebXR client README <deps/cloudxr/webxr_client/README.md>`
explains where the SDK is downloaded and how the client installs the local package.

2. Install dependencies
-----------------------

From the ``deps/cloudxr/webxr_client/`` directory:

.. code-block:: bash

   npm install

3. Build & Run
--------------

Production build
~~~~~~~~~~~~~~~~

From ``deps/cloudxr/webxr_client/``:

.. code-block:: bash

   npm run build

The :code-file:`WebXR client README <deps/cloudxr/webxr_client/README.md>`
lists the production and development output directories and identifies the
entry page, the main application and the bundle loaded only for desktop emulation.

Development build (one-shot)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Build once with source maps for debugging:

.. code-block:: bash

   npm run dev

Development server (with hot reload)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Starts a webpack dev server on ``http://localhost:8080`` with hot module replacement:

.. code-block:: bash

   npm run dev-server

For **HTTPS** (required by WebXR on most browsers):

.. code-block:: bash

   npm run dev-server:https

This starts the dev server with a self-signed certificate on ``https://localhost:8080``.  You can follow the same
instructions to use the WebXR client as documented in the :ref:`Quick Start Guide <connect-quest-pico>`.


..
   References
.. _`CloudXR.js documentation`: https://docs.nvidia.com/cloudxr-sdk/latest/usr_guide/cloudxr_js/index.html
