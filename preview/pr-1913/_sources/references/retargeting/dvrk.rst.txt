.. SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

dVRK PSM retargeters
====================

Use XR controllers to operate one or two simulated da Vinci Research Kit (dVRK)
Patient Side Manipulators (PSMs). The retargeters produce absolute tool poses
and paired jaw targets for tasks such as passing a needle between instruments.
The simulator solves inverse kinematics for each arm.

.. figure:: ../../_static/dvrk-needle-pass.gif
   :alt: Real dVRK PSM teleoperation passing a surgical needle in Isaac Lab
   :width: 720px
   :align: center
   :class: no-image-zoom

   A real bimanual teleoperation run of the Isaac Lab needle-passing task using
   the same dVRK tool-pose and jaw-target contract.

.. Keep shared headings like "At a glance" as headings. Explicit labels
   before sections are global across Sphinx pages and collide.

At a glance
-----------

``DVRKPSMClutchRetargeter`` steers the tool from the tracked controller handle.
``DVRKPSMGripperRetargeter`` maps index trigger movement to two mirrored jaw
targets.

Controller mapping
------------------

Squeeze the side grip button past the threshold (default ``0.5``) to engage
both retargeters. At or below the threshold both targets hold, even at zero
squeeze with a zero threshold.

The index trigger position at engagement is neutral. Press at least ``0.05``
past neutral to start closing immediately, or release at least ``0.05`` below
the reference for ``0.1`` seconds to start opening, then release further to
keep opening.

Releasing the grip button, losing tracking or stopping the session cancels
any pending opening and holds both targets. A missing, invalid or non-finite
pose clears the controller origin and holds the last safe tool target.
The next valid sample with squeeze above threshold captures a fresh origin
without moving the tool.

Jaw travel stops at the configured endpoints. If your simulated PSM uses
different endpoints from the defaults, supply its measured open and grip
targets.

``initial_closedness`` sets the jaw reset target (``0`` open, ``1`` closed).
It does not check contact or attach an object.

Reference frames
^^^^^^^^^^^^^^^^

Keep the home pose inside the workspace so the first engagement stays at the
reset pose. Use the same frame for the home, workspace and controller input.
For two arms, use one world frame and convert each target to its own arm's
base frame just before solving inverse kinematics.

A rotation offset remaps only the rotation axes. It cannot convert between
tracking and robot frames.

.. rubric:: Setup and reference

The :code-file:`clutch guide <src/python/isaaccapture/retargeters/DVRK/DVRKPSMClutchRetargeter.md>`
covers tool motion, tracking loss, reference frames and rotation offsets.
The :code-file:`gripper guide <src/python/isaaccapture/retargeters/DVRK/DVRKPSMGripperRetargeter.md>`
covers trigger travel, opening delay, physical jaw endpoints and reset.

.. _use-the-retargeters-from-python:

The :code-file:`dVRK README <src/python/isaaccapture/retargeters/DVRK/README.md>`
covers the research platform, controller mapping, per-arm inverse kinematics,
the Python pipeline and validation.

Validate
--------

Run the retargeter tests without Isaac Sim.

.. code-block:: console

   $ ctest --test-dir build -R retargeting_test_dvrk_psm_retargeters --output-on-failure
