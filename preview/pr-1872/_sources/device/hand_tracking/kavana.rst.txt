.. SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
.. SPDX-License-Identifier: Apache-2.0

Kavana Hand (Mudra Ultimate)
============================

A Linux-only plugin that tracks the fingers from the forearm's muscle
activity. One Mudra Ultimate band per hand streams 8 channels of EMG at 2 kHz
over Bluetooth through the Kavana C SDK; the plugin turns each band's EMG into
20 joint angles with a model, the angles into the 26 OpenXR hand joints, and
injects them into the OpenXR hand-tracking layer at the headset's wrist pose.

.. contents:: On this page
   :local:
   :depth: 2

Data flow
---------

.. code-block:: text

   Mudra Ultimate band (BLE) ──► Kavana C SDK ──► kavana plugin ──────────────► CloudXR OpenXR runtime
                                                  (filters, model, FK,          (hand joints,
   Optical hand / controller ───────────────────►  wrist-pose fusion)           device status)

Per hand, every 0.1 s: the last 1.25 s of EMG, a 20 Hz high-pass and a 50 Hz
notch (zero phase), the last second z-scored per channel, the model (20 joint
angles in degrees), joint limits and a One Euro filter. Forward kinematics
turns the angles into the 26 joints relative to the wrist.

Outputs
-------

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Output
     - Contents
   * - OpenXR hand ``/hand/left``, ``/hand/right``
     - 26 joints relative to the wrist, placed at the wrist pose described below
   * - ``<id>/device_status``
     - ``/hand/left`` and ``/hand/right`` status, with ``--plugin-root-id=<id>``

Models
------

The plugin has a **toy model** built in: it maps the strength of each EMG
channel through fixed weights onto nominal joint ranges, so a hand appears and
moves a little when the wearer tenses the arm. It does not track fingers; it is
there so the plugin runs end to end with no model file.

Finger tracking needs a **trained model**: an ONNX file with input ``emg``
``[1, 8, 2000]`` and output ``angles_deg`` ``[1, 20]``, with its ``.json``
sidecar next to it (sample rate, window, channel order, normalisation, filters,
joint limits, smoothing and optionally the hand geometry). Set
``KAVANA_MODEL_LEFT`` / ``KAVANA_MODEL_RIGHT`` to the ``.onnx`` path. The log
says at start whether a hand runs the toy or a trained model. For trained models, contact
`Kavana <https://www.kavana.tech/>`_.

Prerequisites
-------------

- **Linux** — x86_64, with BlueZ.
- **Source-build prerequisites** — the toolchain and system packages in
  :doc:`/development/build_from_source/index`.
- **Kavana C SDK 0.1** — ``include/kavana.h``, ``lib/libkavana.so`` and
  ``kavana-cli``. The `Kavana SDK <https://github.com/kavana-tech/Kavana-SDK>`_
  repository does not have this package yet; until it does, the package comes
  from `Kavana <https://www.kavana.tech/>`_ and the build takes it with
  ``-DKAVANA_SDK_ROOT``. At run time it needs BlueZ, ``libsystemd`` and
  ``libcurl``.
- **Mudra Ultimate bands**, one per hand, paired with the host, and a Mudra
  account with a PLUS or PRO licence (2 kHz EMG). Sign in once with
  ``kavana-cli signin <email>``; the plugin resumes that session.
- **CloudXR runtime** running on the plugin host.

Installation
------------

.. code-block:: bash

   cmake -B build -DBUILD_PLUGIN_KAVANA=ON -DKAVANA_SDK_ROOT=<kavana-c-sdk>
   cmake --build build --target kavana_plugin
   cmake --install build --component kavana

The configure also downloads Microsoft's ONNX Runtime release that the plugin's
CMake pins and checks its SHA-256 (``-DKAVANA_ONNXRUNTIME_ROOT=<dir>`` uses an
unpacked one instead). The installed plugin finds ``libkavana.so`` and the ONNX
Runtime library next to itself.

Running the Plugin
------------------

.. code-block:: bash

   python -m isaaccapture.cloudxr.service start   # runs in the background
   source ~/.cloudxr/run/cloudxr.env
   KAVANA_BAND_LEFT=<band> ./install/plugins/kavana/kavana_plugin

Applications can also launch it through its ``plugin.yaml`` using
``TeleopSession``.

.. list-table::
   :widths: 40 40 20
   :header-rows: 1

   * - Variable
     - Meaning
     - Default
   * - ``KAVANA_BAND_LEFT``, ``KAVANA_BAND_RIGHT``
     - The band's name, as it advertises over Bluetooth, or its address; unset turns that hand off
     - at least one
   * - ``KAVANA_MODEL_LEFT``, ``KAVANA_MODEL_RIGHT``
     - A trained ``.onnx``, its ``.json`` sidecar next to it
     - the toy model
   * - ``KAVANA_BLUETOOTH_ADAPTER``
     - e.g. ``hci1``
     - BlueZ's default
   * - ``KAVANA_WRIST_SOURCE``
     - ``auto``, ``hand_tracking`` or ``controller``
     - ``auto``
   * - ``KAVANA_AIM_TO_WRIST_LEFT``, ``KAVANA_AIM_TO_WRIST_RIGHT``
     - Controller aim → wrist, ``px,py,pz,qx,qy,qz,qw``
     - identity

``--band-check`` runs the bands and models without OpenXR and logs one line per
hand per second: samples per second, gaps, model time, the hold state and the
angles. In OpenXR mode the log gives each hand's state, samples per second and lost
samples every 10 s; it holds no band address, account or model label (those are
at debug level).

Holds
-----

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Case
     - Behaviour
   * - Start-up
     - From when the band's EMG starts until the first angles, for at most 5 s,
       the hand is injected with no valid joints (the first second of EMG fills
       the model's window)
   * - No new EMG
     - The last shape is kept on the live wrist for up to 1 s, then the hand is
       injected with no valid joints until angles come again
   * - EMG samples lost
     - A gap of up to 50 ms is filled with a straight line per channel. A longer
       one starts a new window, so the hand holds as for no new EMG until the
       window is full again
   * - Hand held by another producer
     - OpenXR refuses that hand: it is asked for again every 3 s, its status is
       degraded, and the other hand goes on
   * - Band lost
     - The SDK does not reconnect: the plugin closes the band and opens it
       again every few seconds
   * - Licence too low
     - The EMG start is refused; the log says what the band's tier allows, and
       the plugin retries

Wrist pose
----------

The band gives finger angles but no absolute wrist pose. The plugin places the
hand at a wrist pose from ``WristPoseSource``: optical hand tracking, or a
controller aim pose with a rigid per-hand offset. Without a tracked wrist the
hand is injected without tracking flags at the last valid wrist pose (or the
space origin), and its status is degraded. The CloudXR runtime does not set
tracking flags on the optical wrist, so there a live hand is valid but never
tracked.

Troubleshooting
---------------

.. list-table::
   :widths: 40 60
   :header-rows: 1

   * - Symptom
     - Fix
   * - Band check shows gaps and samples lost, EMG age over 200 ms
     - Other Bluetooth devices (a keyboard, a mouse) share the band's adapter.
       Turn them off, or give the bands their own adapter with
       ``KAVANA_BLUETOOTH_ADAPTER``.
   * - ``open failed: KAVANA_E_TIMEOUT``
     - The band is asleep, out of charge or connected to another device (a
       phone). Wake it and disconnect it there; the plugin keeps retrying.
   * - EMG start refused with ``KAVANA_E_LICENSE``
     - The account or band licence allows less than 2 kHz. Sign in with
       ``kavana-cli signin <email>`` to an account with PLUS or PRO.
   * - The hand moves a little but does not follow the fingers
     - That is the toy model. Set ``KAVANA_MODEL_LEFT`` / ``_RIGHT`` to a
       trained model.
