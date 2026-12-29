.. SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

RealHand L6 / O6 / L20 Hands
============================

Use this example to produce left and right finger joint targets for RealHand
L6, O6 or L20 hands from OpenXR hand tracking or controller triggers.
No particular arm or glove is required.

Install
-------

Follow :ref:`build-from-source-install-package` to install the built Isaac
Capture package, then install the example:

.. code-block:: console

   $ uv pip install -e ./examples/devices/realhand_hands

In-tree installation and tests are opt-in with
``-DBUILD_EXAMPLE_REALHAND_HANDS=ON``.

Run
---

.. code-block:: console

   $ python -m isaaccapture_examples.realhand_hands.hand_example --hand-model l6
   $ python -m isaaccapture_examples.realhand_hands.hand_example --hand-model o6
   $ python -m isaaccapture_examples.realhand_hands.hand_example --hand-model l20

The default ``--input-mode handtracking`` reads optical tracking or a
compatible device plugin. Start and calibrate a glove plugin using its own
device instructions. The example does not open glove ports or fit calibration.
With ``--input-mode controller``, each trigger scales that hand's posture
linearly toward closed.

The CLI launches CloudXR and prints targets without starting a simulator or
commanding hardware. Use ``--dry-run`` to validate the graph without OpenXR.

.. _robot-data-and-outputs:

In controller mode, check ``group.is_none`` before reading each hand's output.
It is absent until the first valid trigger sample after startup or reset.
Later missing or non-finite samples hold that hand's last emitted posture.

The host handles self-collision, physics and actuator control.

The :code-file:`RealHand hands README <examples/devices/realhand_hands/README.md>`
covers installation, input modes, packaged robot models, joint order and
limits, rate limiting and optional simulation assets.
