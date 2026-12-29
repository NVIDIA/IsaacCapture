.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Retargeter: Joint-Space Device
==============================

Use ``JointStateRetargeter`` with a leader arm, exoskeleton or other
:doc:`joint-encoder device </device/joint_space/index>`. It maps named
joint positions to an Isaac Lab action.

At a glance
-----------

The source must list joint names in the same order the retargeter reads them.

.. _joint-mode:

Use ``--mode joint`` in the SO-101 example to mirror joints when the leader
and follower share the same kinematics. This needs no extra dependencies.

.. _ee-pose-mode:

Use ``--mode ee`` for a robot with different kinematics. The example generates
and prints end-effector targets and gripper commands. This mode computes the
pose from joint positions and a URDF, ignoring any pose supplied by the device.

The optional clutch rebases position around an origin captured on the first
running frame with a joint sample. If that frame also carries the robot's live
end-effector transform, position starts from the robot's current end-effector
without a jump. Otherwise the clutch leaves the computed position unchanged,
so it can jump. Orientation is not rebased. It always comes from the computed
pose and can jump on engagement in either case.

Run the example
---------------

Run :code-file:`joint_space_device_example.py <examples/teleop/python/isaaccapture_examples/teleop/joint_space_device_example.py>`
from the repository root. For end-effector mode, pass the URDF path with
``--urdf``; installing the example also installs Pinocchio, which this mode needs.
The file ``Simulation/SO101/so101_new_calib.urdf`` comes from
`TheRobotStudio/SO-ARM100 <https://github.com/TheRobotStudio/SO-ARM100>`_
and is not shipped here.

.. code-block:: console

   $ uv pip install -e ./examples/teleop

   # --launch-plugin starts so101_leader_plugin before the example connects to
   # CloudXR, so start the service and load its environment first:
   $ python -m isaaccapture.cloudxr.service start --accept-eula
   $ source ~/.cloudxr/run/cloudxr.env

   # Read eight frames from the SO-101 leader plugin over OpenXR,
   # or run in end-effector mode with the device URDF.
   $ python -m isaaccapture_examples.teleop.joint_space_device_example --launch-plugin --mode joint --frames 8
   $ python -m isaaccapture_examples.teleop.joint_space_device_example --launch-plugin --mode ee --urdf /path/to/so101_new_calib.urdf

.. rubric:: Setup and reference

.. _use-it-from-python:
.. _validate:

The :code-file:`joint-space guide <src/python/isaaccapture/retargeters/joint_space/JointStateRetargeter.md>`
covers input ordering, joint remapping and scaling, forward kinematics,
gripper commands, clutch engagement, the SO-101 Python pipeline and validation.

.. seealso::

   :doc:`/device/joint_space/index` -- the schema, joint tracking and input,
   the SO-101 plugin, and MCAP record/replay.

   :doc:`index` -- the broader retargeting interface and pipeline-builder pattern.
