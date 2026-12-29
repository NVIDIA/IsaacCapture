.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Retargeting Interface
=====================

Isaac Capture provides the graph-based retargeting pipeline used by Isaac Teleop. Data flows from **source nodes** through
**retargeters** and is combined into a single action tensor.

Source Nodes
------------

* ``HeadSource`` -- provides head pose.
* ``HandsSource`` -- provides hand tracking data (left/right, 26 joints each).
* ``ControllersSource`` -- provides motion controller data (grip pose, trigger, thumbstick, etc.).
* ``Generic3AxisPedalSource`` -- provides 3-axis foot pedal data (left/right pedals, rudder).
* ``JointStateSource`` -- provides name-keyed joint positions from a generic joint-space device
  (leader arm, exoskeleton, ...). See :doc:`joint_space`.
* ``FullBodySource`` -- provides full-body pose (e.g. Pico tracking).
* ``SomaBodySource`` -- polls either a typed ``SomaBodyJointRotations`` or
  ``SomaBodyJointPoses`` payload from a configured publisher collection. It
  runs upstream FK for rotations or directly maps evaluated poses, then emits
  an optional ``SomaBodyInput`` containing the 77 global SOMA joint poses.
  See :doc:`/device/trackers/index` and :code-file:`examples/deviceio_live_view/README.md`.

Available Retargeters
---------------------

.. list-table::
   :header-rows: 1
   :widths: 32 28 40

   * - Retargeter
     - Use
     - In the linked file
   * - :code-file:`Se3AbsRetargeter <src/python/isaaccapture/retargeters/Se3AbsRetargeter.md>`
     - Map hand or controller tracking to an absolute end-effector pose.
     - Absolute pose and live tuning with ``ParameterState``.
   * - :code-file:`Se3RelRetargeter <src/python/isaaccapture/retargeters/Se3RelRetargeter.md>`
     - Map hand or controller motion to end-effector pose changes.
     - Delta pose and configuration with ``delta_pos_scale_factor``, ``delta_rot_scale_factor``,
       ``alpha_pos`` and ``alpha_rot``.
   * - :code-file:`GripperRetargeter <src/python/isaaccapture/retargeters/GripperRetargeter.md>`
     - Open or close a gripper with a trigger or pinch.
     - Output and configuration with ``hand_side``, ``gripper_close_meters``,
       ``gripper_open_meters`` and ``controller_threshold``.
   * - :code-file:`WujiHandRetargeter <src/python/isaaccapture/retargeters/WujiHandRetargeter.md>`
     - Drive a Wuji Hand or Wuji Hand 2 from OpenXR hand tracking.
     - Joint mapping, output validity, tracking loss, Python setup and validation.
   * - :code-file:`SharpaHandRetargeter <src/python/isaaccapture/retargeters/SharpaHandRetargeter.md>`
     - Map OpenXR hand poses to Sharpa finger angles.
     - Joint mapping, inverse kinematics, Python setup, validation, CI and V2D updates.
   * - :code-file:`SharpaBiManualRetargeter <src/python/isaaccapture/retargeters/SharpaBiManualRetargeter.md>`
     - Combine left and right Sharpa finger angles into one vector.
     - Wrapping two hand retargeters to produce the target joint order.
   * - :code-file:`SO101ClutchRetargeter <src/python/isaaccapture/retargeters/SO101/SO101ClutchRetargeter.md>`
     - Move the SO-101 arm without a jump on engagement.
     - Why a clutch, frames, engaging, the home, latch permission and reset. Covers
       ``position_scale``, ``squeeze_threshold`` and ``home_base_T_ee``.
   * - :code-file:`SO101GripperRetargeter <src/python/isaaccapture/retargeters/SO101/SO101GripperRetargeter.md>`
     - Control the SO-101 jaw proportionally with the trigger.
     - Gripper closedness ``c`` and joint mapping with ``offset`` and ``scale``.
   * - :code-file:`DVRKPSMClutchRetargeter <src/python/isaaccapture/retargeters/DVRK/DVRKPSMClutchRetargeter.md>`
     - Steer a simulated dVRK tool with the controller grip.
     - Tool motion, tracking loss, reference frames and rotation offsets.
   * - :code-file:`DVRKPSMGripperRetargeter <src/python/isaaccapture/retargeters/DVRK/DVRKPSMGripperRetargeter.md>`
     - Control the simulated dVRK jaws with the trigger.
     - Mirrored jaw targets, trigger travel, opening delay, endpoints and reset.
   * - :code-file:`JointStateRetargeter <src/python/isaaccapture/retargeters/joint_space/JointStateRetargeter.md>`
     - Map a leader arm or exoskeleton to a robot action.
     - Joint mapping, forward kinematics, clutch engagement, the SO-101 pipeline and validation.
   * - :code-file:`DexHandRetargeter <src/python/isaaccapture/retargeters/DexHandRetargeter.md>`
     - Map tracked hand joints to robot finger angles.
     - Features, requirements, Python and YAML configuration, and coordinate frame. Covers
       ``hand_joint_names``, ``hand_urdf``, ``hand_retargeting_config``, ``hand_side`` and
       ``handtracking_to_baselink_frame_transform``.
   * - :code-file:`DexBiManualRetargeter <src/python/isaaccapture/retargeters/DexBiManualRetargeter.md>`
     - Combine left and right hand outputs into one joint vector.
     - Combining two hands with ``left_joint_names``, ``right_joint_names`` and
       ``target_joint_names``.
   * - :code-file:`TriHandMotionControllerRetargeter <src/python/isaaccapture/retargeters/G1/TriHandMotionControllerRetargeter.md>`
     - Drive one G1 TriHand with a VR controller.
     - Input mapping, configuration with ``hand_joint_names`` and ``controller_side``, and output
       DOF mapping.
   * - :code-file:`TriHandBiManualMotionControllerRetargeter <src/python/isaaccapture/retargeters/G1/TriHandBiManualMotionControllerRetargeter.md>`
     - Drive both G1 TriHands with two VR controllers.
     - Bimanual control and a link to hand examples.
   * - :code-file:`LocomotionRootCmdRetargeter <src/python/isaaccapture/retargeters/LocomotionRootCmdRetargeter.md>`
     - Control locomotion and hip height with thumbsticks.
     - Thumbstick mapping and configuration with ``initial_hip_height``, ``movement_scale``,
       ``rotation_scale`` and ``dt``.
   * - :code-file:`LocomotionFixedRootCmdRetargeter <src/python/isaaccapture/retargeters/LocomotionFixedRootCmdRetargeter.md>`
     - Supply a standing command without controller input.
     - Fixed command and ``hip_height`` configuration.
   * - :code-file:`FootPedalRootCmdRetargeter <src/python/isaaccapture/retargeters/FootPedalRootCmdRetargeter.md>`
     - Control locomotion with three-axis foot pedals.
     - Pedal modes and configuration with ``FootPedalRootCmdRetargeterConfig.mode``.
   * - :code-file:`TensorReorderer <src/python/isaaccapture/retargeters/TensorReorderer.md>`
     - Flatten and reorder outputs into one action tensor.
     - Action tensor order with ``output_order``.

The :code-file:`retargeters README <src/python/isaaccapture/retargeters/README.md>` covers
SE3 configuration (``input_device``, ``target_offset_roll``, ``target_offset_pitch``,
``target_offset_yaw``, ``target_offset_x``, ``target_offset_y``, ``target_offset_z``,
``zero_out_xy_rotation``, ``use_wrist_rotation`` and ``use_wrist_position``) and hand
retargeting examples (``--left-urdf``, ``--right-urdf``, ``--left-config`` and ``--right-config``).

See :doc:`so101` for how the clutch and gripper work together. The
:code-file:`dVRK README <src/python/isaaccapture/retargeters/DVRK/README.md>`
covers controller mapping, per-arm inverse kinematics, the Python pipeline and validation.


.. _isaac-teleop-pipeline-builder:

Build a Retargeting Pipeline
----------------------------

A pipeline builder is a callable that constructs the retargeting graph and returns an
``OutputCombiner`` with a single ``"action"`` key. Here is a complete example for a Franka
manipulator, adapted from ``_build_franka_stack_pipeline()`` in Isaac Lab's
`stack_ik_abs_env_cfg.py <https://github.com/isaac-sim/IsaacLab/blob/develop/source/isaaclab_tasks/isaaclab_tasks/contrib/stack/config/franka/stack_ik_abs_env_cfg.py>`__.
``Se3AbsRetargeter`` needs ``scipy``, so install
the ``retargeters-lite`` extra (or the full ``retargeters`` extra) to run it:

.. code-block:: python
   :class: code-100col

   from isaaccapture.retargeting_engine.deviceio_source_nodes import ControllersSource, HandsSource
   from isaaccapture.retargeting_engine.interface import OutputCombiner, ValueInput
   from isaaccapture.retargeters import (
       GripperRetargeter, GripperRetargeterConfig,
       Se3AbsRetargeter, Se3RetargeterConfig,
       TensorReorderer,
   )
   from isaaccapture.retargeting_engine.tensor_types import TransformMatrix

   def build_franka_stack_pipeline():

       # 1. Create input sources
       controllers = ControllersSource(name="controllers")
       hands = HandsSource(name="hands")

       # 2. Apply coordinate-frame transform (world_T_anchor provided by IsaacTeleopDevice)
       transform_input = ValueInput("world_T_anchor", TransformMatrix())
       transformed_controllers = controllers.transformed(
           transform_input.output(ValueInput.VALUE)
       )

       # 3. Create and connect retargeters
       se3_cfg = Se3RetargeterConfig(
           input_device=ControllersSource.RIGHT,
           target_offset_roll=90.0,
       )
       se3 = Se3AbsRetargeter(se3_cfg, name="ee_pose")
       connected_se3 = se3.connect({
           ControllersSource.RIGHT: transformed_controllers.output(ControllersSource.RIGHT),
       })

       gripper_cfg = GripperRetargeterConfig(hand_side="right")
       gripper = GripperRetargeter(gripper_cfg, name="gripper")
       connected_gripper = gripper.connect({
           ControllersSource.RIGHT: transformed_controllers.output(ControllersSource.RIGHT),
           HandsSource.RIGHT: hands.output(HandsSource.RIGHT),
       })

       # 4. Flatten into a single action tensor with TensorReorderer
       ee_elements = ["pos_x", "pos_y", "pos_z", "quat_x", "quat_y", "quat_z", "quat_w"]
       reorderer = TensorReorderer(
           input_config={
               "ee_pose": ee_elements,
               "gripper_command": ["gripper_value"],
           },
           output_order=ee_elements + ["gripper_value"],
           name="action_reorderer",
           input_types={"ee_pose": "array", "gripper_command": "scalar"},
       )
       connected_reorderer = reorderer.connect({
           "ee_pose": connected_se3.output("ee_pose"),
           "gripper_command": connected_gripper.output("gripper_command"),
       })

       # 5. Return OutputCombiner with "action" key
       return OutputCombiner({"action": connected_reorderer.output("output")})

.. tip::

   The ``output_order`` of the ``TensorReorderer`` must match the action space of your environment.
   Mismatches will cause silent control errors.

.. _isaac-teleop-new-retargeter:

Add a New Retargeter
--------------------

If the built-in retargeters do not cover your use case, you can implement a custom one in the
`Isaac Capture repository <https://github.com/NVIDIA/IsaacCapture>`_:

#. Inherit from ``BaseRetargeter`` and implement ``input_spec()``, ``output_spec()``, and
   ``_compute_fn()``. (``compute()`` is concrete on the base class — it fills optional inputs
   and syncs parameters, then calls your ``_compute_fn()``.)
#. Optionally add a ``ParameterState`` for parameters that should be live-tunable via the
   retargeter tuning UI.
#. Connect to existing source nodes (``HandsSource``, ``ControllersSource``) or create a new
   ``IDeviceIOSource`` subclass for custom input devices.

See the :doc:`Contributing Guide <../../development/contributing>` for details.

.. toctree::
   :maxdepth: 1
   :caption: Retargeter setup guides

   sharpa
   so101
   dvrk
   joint_space
   p7
   wuji
   realhand
