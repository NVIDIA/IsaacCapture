.. SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Teleop Session
==============

Use ``TeleopSession`` to run a teleop pipeline from a Python configuration.
It manages the session from tracker setup through cleanup.

Overview
--------

``TeleopSession`` manages the underlying DeviceIO session and
:doc:`device trackers <../device/trackers/index>` for you. It configures head,
hand and controller trackers, sets up OpenXR with the required extensions,
manages plugins and runs the retargeting pipeline.

Quick Start
-----------

The simplified gripper example demonstrates automatic input source creation.
Install ``isaaccapture`` in the active environment from your
source build as in :doc:`step 4 of Build from source </development/build_from_source/index>`
or from the package index as in the :doc:`Quick Start <quick_start>`.
From the project root, install and run the example.

.. code-block:: bash

   uv pip install -e ./examples/teleop
   python -m isaaccapture_examples.teleop.gripper_retargeting_example_simple

The **Quick Start** in the
:code-file:`package README <src/python/isaaccapture/teleop_session_manager/README.md>`
shows how to connect controller inputs to two grippers and configure the
session with that pipeline. Call ``session.step()`` from one application loop
thread to update the trackers and return the gripper commands.

Configuration Classes
---------------------

.. _teleopsessionconfig:
.. _tracker-vendor-selection:
.. _pluginconfig:

The :code-file:`session configuration guide <src/python/isaaccapture/teleop_session_manager/TeleopSessionConfig.md>`
covers live recording and replay, sharing an OpenXR session, selecting tracker
vendors, and configuring and monitoring plugins.

.. _retargeting-execution:
.. _deadline-pacing-tuning:

The :code-file:`retargeting execution guide <src/python/isaaccapture/teleop_session_manager/RetargetingExecutionConfig.md>`
covers synchronous and pipelined execution, frame age and timing, input and
output snapshots, and how to tune deadline pacing.

By default, each step returns the current frame. In pipelined mode it returns
the latest completed frame, which can be older, and ``session.last_context``
describes that returned frame.

**Pipelined resets.** A reset from replaced work or an earlier frame stays
pending until a successful step delivers it through ``session.last_context``.
Repeated pending resets count as one, and neither reading the worker result
nor a failed output snapshot clears it.

API Reference
-------------

.. _teleopsession:
.. _methods:
.. _properties:
.. _helper-functions:

The :code-file:`session API reference <src/python/isaaccapture/teleop_session_manager/TeleopSession.md>`
covers methods and properties, overriding graph time and execution events,
cleanup, and helpers for OpenXR extensions and standard inputs.
Supplying execution events explicitly bypasses the control pipeline for that step.

**Cleanup and recovery.** If cleanup fails during setup rollback or exit,
``cleanup_failed`` becomes true. Hosts that lend OpenXR handles must keep
their renderer and session alive while this flag is set.

If stopping the retarget worker fails or is interrupted, call ``__exit__``
again to retry the stop before releasing resources. A successful retry clears
the flag.

If unwinding the resource stack fails, subsequent entry, stepping and exit
raise the stored error. After a setup failure, you can reuse the session if
rollback succeeds, and the original setup error remains primary either way.

Examples
--------

.. _complete-examples:
.. _before-vs-after:
.. _benefits:

The :code-file:`package README <src/python/isaaccapture/teleop_session_manager/README.md>`
shows a minimal two-gripper pipeline, links to the complete gripper example
and compares manual setup with session configuration and its benefits.

Advanced Features
-----------------

.. _custom-update-logic:

See **Custom Update Logic** in the
:code-file:`package README <src/python/isaaccapture/teleop_session_manager/README.md>`
for an example of checking the left gripper command and reporting frame timing
in the application loop.
