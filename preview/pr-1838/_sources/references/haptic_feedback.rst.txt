.. SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Haptic Feedback
===============

Drive a haptic actuator from a simulator signal through the existing Isaac Teleop
retargeting pipeline. Motion-controller vibration (Quest, Vive Index, Pico, …) is
the first integration. Haptic gloves and force-feedback devices fit the same
vendor-neutral contract.

.. contents:: On this page
   :local:
   :depth: 2

Architecture
------------

An input source feeds device data into the retargeting graph. A retargeter
maps a tactile signal to a device command, and a haptic **sink** sends the
result to the device through its adapter after the graph runs.

The :code-file:`haptic device architecture <src/python/isaaccapture/haptic_devices/README.md>`
shows the signal path, device schemas, retargeters and how to register a sink.

Example
-------

In ``controller_haptic_example``, pulling a trigger sends a vibration pulse to
that same controller. To rumble on simulated contact, replace the trigger
signal with tactile data from the simulator.

Use the same controller tracker for input and vibration to avoid OpenXR
action-set contention. The :code-file:`controller example <src/python/isaaccapture/haptic_devices/README.md>`
shows how to share the tracker and convert trigger or contact data into a pulse.

Running
-------

The example connects through the CloudXR / OpenXR runtime, which it starts
itself if nothing is serving (see :ref:`dedicated-cloudxr-runtime` to manage
that service yourself). From the repository root, set up a venv and install
``isaaccapture`` into it as in :ref:`step 4 of Build from source <build-from-source-install-package>`.
Then install the example and run it without arguments.

.. code-block:: bash

   uv pip install -e ./examples/haptic_feedback
   python -m isaaccapture_examples.haptic_feedback.controller_haptic_example

Pull either trigger to rumble that controller. Press Ctrl+C to exit.
If the runtime lacks ``xrApplyHapticFeedback``, the OpenXR call that drives
vibration, the controller silently skips the pulse and the session continues.

Adding a new haptic device
---------------------------

:code-file:`Adding a new haptic device <src/python/isaaccapture/haptic_devices/README.md>`
covers the adapter interface, naming actuators, connecting a sink and
exchanging data with a plugin in a separate process.

See also
--------

- :code-dir:`Haptic feedback examples <examples/haptic_feedback>`
- :code-file:`Device tests <tests/python/core/retargeting_engine/test_haptic_devices.py>`
  and :code-file:`sink tests <tests/python/core/retargeting_engine/test_haptic_sink.py>`
