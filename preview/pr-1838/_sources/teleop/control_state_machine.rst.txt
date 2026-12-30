.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Teleop Control State Machine
============================

Use the teleop control state machine to stop, pause, run or reset teleoperation
with controller buttons.

Overview
--------

Isaac Teleop provides ``DefaultTeleopStateManager`` to turn button signals into
an execution state and a reset pulse. The teleop session makes both available
to retargeters and application logic. You can supply your own state machine
if it provides the same outputs.

Default State Machine Behavior
------------------------------

- **Kill** (``kill_button``) forces ``STOPPED`` while held and sends one reset
  pulse when pressed.
- **Run toggle** (``run_toggle_button``) moves from ``STOPPED`` to ``PAUSED``
  when pressed. Further presses switch between ``PAUSED`` and ``RUNNING``.
- **Reset** (``reset_button``) sends a reset pulse when pressed without
  changing the state.

**Input loss.** The button signals are optional booleans, but the manager
requires both kill and run toggle to operate. If either is unavailable, the
manager forces ``STOPPED`` in the same frame and sends one reset pulse on the
first frame of loss, whether or not the reset button is available.

A controller disconnect, tracking loss or an unavailable selector output can
trigger this fail-safe. The selector passes missing input through as ``None``.

Connecting Inputs
-----------------

The :code-file:`control state machine guide <src/python/isaaccapture/teleop_session_manager/DefaultTeleopStateManager.md>`
describes the state and reset outputs and shows how to connect one selector
per button, configure debounce and handle unavailable inputs.

To run the full example, install ``isaaccapture`` in the active environment
from your source build as in :doc:`step 4 of Build from source </development/build_from_source/index>`
or from the package index as in the :doc:`Quick Start <quick_start>`.
From the project root, install and run the example.

.. code-block:: bash

   uv pip install -e ./examples/teleop_session_manager
   python -m isaaccapture_examples.teleop_session_manager.teleop_controls_simple_example

Using Context in High-Level App Logic
-------------------------------------

The application example in the
:code-file:`control state machine guide <src/python/isaaccapture/teleop_session_manager/DefaultTeleopStateManager.md>`
shows how to read the state and handle reset pulses after each step.
The example treats the robot as enabled in both ``PAUSED`` and ``RUNNING``.
