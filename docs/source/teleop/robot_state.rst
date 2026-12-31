.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _robot-state:

Robot State
===========

Isaac Capture keeps the latest measurements reported by a robot, including
joint positions, gripper openings, status readings, and faults. A robot
state reader uses ``isaaccapture.robot_state`` to look up measurements by
name and check how old they are.

In an Isaac Teleop session, the robot application publishes measurements
through ``TeleopSession``. The session mode determines where to run the
reader.

.. list-table::
   :header-rows: 1
   :widths: 28 37 35

   * - Session mode
     - Where to run the reader
     - How measurements reach the reader
   * - ``SessionMode.REMOTE``
     - On the workstation, as the user running the Teleop Session Server
     - The robot application sends measurements over the existing session
       connection. The server makes them available through a local socket.
   * - ``SessionMode.LIVE`` or ``SessionMode.REPLAY``
     - On the robot machine, as the user running the robot application
     - The robot application serves the local socket directly.

Use the same Isaac Capture version on both machines. To use
``RobotState.connect()``, run the reader on a system with Unix domain
sockets and a Python environment with ``isaaccapture`` installed.
For remote session requirements and network configuration, see
:ref:`remote-sessions`.

To add robot state to an existing pipeline, set ``robot_description`` and
:ref:`publish readings <robot-state-publish>` in the robot application.
In the reader process, :ref:`connect to the local socket <robot-state-reader>`
and look up each series by name.

Run the Example
---------------

Try a remote session on one Linux workstation with a simulated robot.
The :code-dir:`robot state example <examples/robot_state>` runs the Teleop
Session Server with ``--no-headset``, starts a robot application, and prints
what the robot state reader receives. It requires no robot hardware,
headset, CloudXR, or OpenXR runtime.

From the Isaac Capture repository root, activate the Python environment
where you installed Isaac Capture and run the following commands.

.. code-block:: bash

   uv pip install -e ./examples/robot_state --no-sources
   python -m isaaccapture_examples.robot_state --duration-s 10
   python -m isaaccapture_examples.robot_state --description two_arm_robot --duration-s 10

The first run prints joint positions, the gripper opening, and status for
``rebot_b601``. The second run uses a different description for a robot
with two arms and two wrist sensors. Each run uses an available loopback
port and a temporary reader socket. Omit ``--duration-s`` to run until
Ctrl+C. Use ``--period-s`` to change the default one-second interval
between printouts.

Describe the Robot
------------------

A robot description is a `TOML <https://toml.io>`_ file. Each **series** has
a name and a **shape** that specifies the fields in one reading. For example,
:code-file:`six_joint_arm.toml <examples/robot_state/python/isaaccapture_examples/robot_state/descriptions/six_joint_arm.toml>`
defines two series. A reading of ``arm`` contains six joint angles and a
gripper position. A reading of ``status`` contains two values and any faults
present at the time of the reading.

.. code-block:: toml

   robot = "rebot_b601"

   [series.arm]
   shape = "joints"
   rate_hz = 20.0
   joints = [
     { name = "joint1",  kind = "revolute", min = -2.8,  max = 2.8 },
     { name = "joint2",  kind = "revolute", min = -0.05, max = 3.14 },
     { name = "joint3",  kind = "revolute", min = -0.05, max = 3.14 },
     { name = "joint4",  kind = "revolute", min = -1.69, max = 1.79 },
     { name = "joint5",  kind = "revolute", min = -1.57, max = 1.57 },
     { name = "joint6",  kind = "revolute", min = -3.14, max = 3.14 },
     { name = "gripper", kind = "gripper",  min = 0.0,   max = 1.0 },
   ]

   [series.status]
   shape = "status"
   readings = ["motors_on", "fault"]

Use ``load_robot_description()`` to validate a file before starting the
robot application. Run the following from the Isaac Capture repository root
in a Python environment with ``isaaccapture`` installed.

.. code-block:: python

   from pathlib import Path

   from isaaccapture.robot_state import load_robot_description

   directory = Path(
       "examples/robot_state/python/isaaccapture_examples/robot_state/descriptions"
   )
   description = load_robot_description(directory / "six_joint_arm.toml")
   print(description.robot)                    # rebot_b601
   print(description.series["arm"].joint_names)

To load TOML from a string, use ``parse_robot_description(text)`` from the
same module. Invalid TOML and invalid descriptions raise
``RobotDescriptionError``, a subclass of ``ValueError``. An unreadable file
raises ``OSError``.

Series and Shapes
^^^^^^^^^^^^^^^^^

The built-in shapes are ``joints`` and ``status``. For other measurements,
define a shape once and reuse it across series. For example,
:code-file:`two_arm_robot.toml <examples/robot_state/python/isaaccapture_examples/robot_state/descriptions/two_arm_robot.toml>`
describes a single robot with two arms, a waist, and a force sensor on
each wrist. Both sensors use the same six fields.

.. code-block:: toml

   [shapes.force]
   fields = [
     { name = "fx", unit = "N" },
     { name = "fy", unit = "N" },
     { name = "fz", unit = "N" },
     { name = "tx", unit = "N*m" },
     { name = "ty", unit = "N*m" },
     { name = "tz", unit = "N*m" },
   ]

   [series.left_wrist_force]
   shape = "force"
   rate_hz = 50.0
   attributes = { at = "l_wrist" }

   [series.right_wrist_force]
   shape = "force"
   rate_hz = 50.0
   attributes = { at = "r_wrist" }

The order of joints, readings, or fields in each series determines the order
of values in a record. Use the following keys in the description.

.. list-table::
   :header-rows: 1
   :widths: 23 24 53

   * - Table
     - Key
     - Description
   * - Top level
     - ``robot``
     - Required. A name of 1 to 64 ASCII letters, digits, underscores,
       periods, or hyphens. Start with a letter or digit.
   * - Top level or ``[series.NAME]``
     - ``attributes``
     - Optional table of string values. Each value can contain up to
       256 characters.
   * - ``[series.NAME]``
     - ``shape``
     - Required. Use ``"joints"``, ``"status"``, or a shape declared under
       ``[shapes]``.
   * - ``[series.NAME]``
     - ``rate_hz``
     - Optional positive number of readings per second. This describes
       the expected rate. The robot application schedules the readings.
   * - ``[series.NAME]``
     - ``stale_after_s``
     - Maximum age in seconds for a fresh reading. Defaults to 0.5.
       Set to 0 to disable the age limit. A positive limit must round
       to at least one nanosecond and fit in a signed 64-bit integer.
   * - A ``joints`` series
     - ``joints``
     - Required list of joint definitions. Each specifies a ``name``,
       a ``kind`` (default ``"revolute"``), and any applicable limits.
   * - A ``joints`` series
     - ``has_velocity``, ``has_effort``
     - Set either flag to ``true`` to require that value for every joint
       in each record. Both default to ``false``.
   * - A ``status`` series
     - ``readings``
     - Required list of names or tables with ``name``, optional ``kind``,
       and optional ``unit``. The kinds are ``any`` (default), ``number``,
       ``flag``, and ``text``.
   * - ``[shapes.NAME]``
     - ``fields``
     - Required list of names or tables with ``name``, optional ``kind``,
       and optional ``unit``. The kinds are ``number`` (default), ``flag``,
       ``text``, ``numbers`` (an array of numbers), and ``any``.
   * - ``[grippers.NAME]``
     - ``series``, ``joints``, ``open``, ``closed``
     - All required. List the joint names in one ``joints`` series.
       The first joint measures the opening.

Declare 1 to 64 series. Each list of joints, readings, or fields must
contain 1 to 256 entries. Names of series, shapes, joints, readings,
fields, and grippers start with an ASCII letter and contain up to 64 ASCII
letters, digits, or underscores. The series name ``robot_description``
and the shape names ``joints`` and ``status`` are reserved.

In a custom shape, an ``any`` field accepts JSON values, including objects
and mixed arrays. NumPy Boolean, integer and floating-point scalars and
arrays up to 64 bits per element become JSON values. Numbers must be
finite. If a ``Decimal`` cannot be represented exactly as a Python
``float``, pass a string to preserve all digits or convert it to a
``float`` to accept rounding.

Joints and Grippers
^^^^^^^^^^^^^^^^^^^

- Use ``revolute`` or ``continuous`` for angles in radians and
  ``prismatic`` for positions in meters. Set ``unit`` to specify another
  unit. Joint names must be unique within a series.
- Set ``min`` and ``max`` for ``revolute``, ``prismatic``, and
  ``gripper`` joints, with ``min`` less than ``max``. Omit both limits
  for ``continuous`` joints. The optional ``max_velocity`` and
  ``max_effort`` must be positive.
- A joint of kind ``gripper`` defines a gripper with the same name.
  Specify ``unit`` if the position has a physical unit. By default
  ``closed`` equals ``min`` and ``open`` equals ``max``. Override these
  positions if needed, for example when the reading decreases as the
  gripper opens.
- Use ``[grippers.NAME]`` for a gripper with multiple joints. Gripper
  names must be unique across the robot. The ``open`` and ``closed``
  positions must differ.

.. _robot-state-publish:

Publish Robot State
-------------------

Set ``robot_description`` in ``TeleopSessionConfig`` to a TOML file path
or a loaded ``RobotDescription``. Relative paths resolve from the robot
application's working directory. The session loads the description before
opening a local OpenXR session or recording, or connecting to the Teleop
Session Server. Omitting ``robot_description`` disables publishing.

The following function uses the six-joint description above. Supply the
robot application's pipeline and an iterable of measurements. Each
measurement contains a monotonic timestamp in nanoseconds, seven positions
in description order, a motor status flag, and a fault string. Pass the
workstation's endpoint, such as ``tcp://workstation:47600``, for a remote
session. Omit it for a local live session.

.. code-block:: python

   from isaaccapture.teleop_session_manager import (
       SessionMode,
       TeleopSession,
       TeleopSessionConfig,
   )

   def publish_measurements(pipeline, description, measurements, endpoint=None):
       config = TeleopSessionConfig(
           app_name="MyRobot",
           pipeline=pipeline,
           mode=SessionMode.REMOTE if endpoint is not None else SessionMode.LIVE,
           remote_endpoint=endpoint,
           robot_description=description,
           wait_for_headset=False,
       )
       with TeleopSession(config) as session:
           for sample_ns, positions, motors_on, fault in measurements:
               session.step()
               session.publish_robot_state("arm", positions, time_ns=sample_ns)
               session.publish_robot_state(
                   "status", [motors_on, fault], time_ns=sample_ns
               )

This example publishes measurements only. For the effect of
``wait_for_headset=False`` on tracker input and local startup, see
:ref:`robot-state-startup`. To publish during replay, use
``SessionMode.REPLAY`` with a ``McapReplayConfig`` as described in
:doc:`teleop_session`. The robot application still supplies the
measurements. Recording and replaying robot state in MCAP are unsupported.

Publish a Reading
^^^^^^^^^^^^^^^^^

Call ``session.publish_robot_state(series, values, *, velocities=None,
efforts=None, valid=None, faults=None, time_ns=None)`` once for each
reading. Pass values in description order or as a mapping keyed by name.
A series with a single scalar field also accepts a single value.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Shape
     - Arguments
   * - ``joints``
     - Supply one position per joint. Pass ``velocities`` and ``efforts``
       only when the description declares them. Each declared array is
       required and must have one entry per joint. For ``valid``, pass one
       Boolean per joint in description order. Set the entry to ``False``
       for a failed measurement.
   * - ``status``
     - Supply a Boolean, number, string, or ``None`` for each reading.
       Use ``None`` for an unavailable value. Include the current faults
       in ``faults``. Omit a cleared fault from the next record.
   * - Custom
     - Supply the fields declared in ``[shapes.NAME]``. You can also use
       ``session.publish_robot_record(series, record, *, time_ns=None)``
       with a dictionary or a sequence of values.

Each fault is a ``Fault`` or a tuple of strings. Supply ``(code, text)``,
``(code, text, source)``, or ``(code, text, source, severity)``. The
default source is an empty string. The severity can be ``"warning"``,
``"error"`` (default), or ``"fatal"``.

For example, a session configured with ``two_arm_robot.toml`` can publish
a joint reading with efforts, a status update, and a custom force record.

.. code-block:: python

   session.publish_robot_state(
       "left_arm",
       [0.0, 0.1, 0.2, 0.0, 0.04],
       efforts=[0.0, 1.0, 2.0, 0.0, 0.0],
   )
   session.publish_robot_state(
       "status",
       [True, "overtemperature", 47.9],
       faults=[("overtemperature", "Motor is hot", "l_elbow", "warning")],
   )
   session.publish_robot_record(
       "left_wrist_force",
       {"fx": 0.1, "fy": -0.3, "fz": 9.6, "tx": 0.0, "ty": 0.02, "tz": 0.0},
   )

Both publish methods accept ``time_ns`` from ``time.monotonic_ns()`` on
the robot machine at the time of measurement. Omit it to use the time of
the publish call. Wall-clock timestamps give incorrect ages.

Publishing and Delivery
^^^^^^^^^^^^^^^^^^^^^^^

You can publish from any thread after entering the session. A publish
call hands off the reading immediately, independently of ``step()``.
Call ``step()`` from the application loop to process tracker updates
and detect session errors.

- A return value of ``True`` means the local store or remote link
  accepted the reading. It does not confirm that a reader received it.
- In a local session, ``session.robot_state_active`` is ``True`` while
  the robot application serves the socket. Keep publishing if it becomes
  ``False`` to trigger a retry. See :ref:`robot-state-socket`.
- In a remote session, ``robot_state_active`` becomes ``True`` when the
  server agrees to receive robot state and the local link queues the
  series declarations. It can stay ``True`` after the link fails. A publish
  call returns ``False`` if the link refuses the reading. On link failure,
  ``step()`` raises ``RuntimeError``. If the server does not support robot
  state, the application logs a warning, publish calls return ``False``,
  and tracker data remains available.
- Publishing outside an active session or without ``robot_description``
  raises ``RuntimeError``. Invalid series names, missing or unexpected
  fields, and invalid values raise ``ValueError``. Joint limits describe
  the robot. The robot application enforces motion limits.

The remote link sends the description reliably and keeps only the latest
pending reading of each series. Under load, newer readings can replace
unsent readings. Each series schema and each encoded record can contain
up to 1 MiB of data. The pending readings and their headers must fit in
one 16 MiB message. If merging a reading would exceed this limit, the
publish call raises ``ValueError`` and the previous readings stay queued.
The server also limits the text and schema data in the schema cache and
expanded series declarations to 32 MiB, counting each copy of a shared
schema.

Once a message starts sending, the link allows 3 seconds to send it in full.
Exceeding that timeout closes the link.

.. _robot-state-startup:

Start a Session Without Waiting for a Headset
---------------------------------------------

By default, entering a remote session waits for the Teleop Session Server
to report ``READY``. The server sends this message after the headset has
been tracked for about a second. The robot description can be available
to readers during the wait. The robot application can publish measurements
once it enters the session.

Set ``wait_for_headset=False`` on the robot machine to start publishing
before a headset connects in a remote session. In a local session, this
option changes how long Isaac Capture waits for an OpenXR system.

.. list-table::
   :header-rows: 1
   :widths: 33 67

   * - Configuration
     - Behavior with ``wait_for_headset=False``
   * - ``SessionMode.REMOTE``
     - Session entry returns as soon as the server accepts the robot
       application. The connection and the server's response are still
       subject to ``remote_connect_timeout_s`` (60 s by default).
   * - ``SessionMode.LIVE`` with a session created by Isaac Capture
     - The OpenXR runtime must have seen a headset since it started.
       Otherwise, session entry raises ``RuntimeError`` immediately. Wake
       the headset once or use a remote session over loopback.
   * - ``SessionMode.REPLAY``, or ``LIVE`` with ``oxr_handles``,
       ``oxr_session_factory``, or ``joint_publisher``
     - The option has no effect. With ``joint_publisher``, the robot
       twin follows its ``twin_render`` configuration.

On a server configured for headset input, tracker data becomes available
in the same session when the headset connects and the trackers start.
Before the first server tick, ``session.last_step_info.remote_tick_age_s``
is ``None``. The server can send ticks before it reports ``READY``.
Check each source for input even after the headset connects.

Run the Server Without a Headset
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If the session never needs tracker data, start the Teleop Session Server
on the workstation with ``--no-headset``. This command restricts access to
the same machine.

.. code-block:: bash

   python -m isaaccapture.teleop_session_server \
       --no-headset --listen tcp://127.0.0.1:47600

Use ``remote_endpoint="127.0.0.1:47600"`` and ``wait_for_headset=False``
in the robot application. For a separate robot machine, bind the server
to a workstation address reachable from the robot machine and use that
address in ``remote_endpoint``. Follow the
:ref:`network precautions <robot-state-security>`.

With ``--no-headset``, the server skips CloudXR and OpenXR entirely.
It never sends ``READY`` or tracker data, including plugin samples.
With the default ``wait_for_headset=True``, session entry raises
``TimeoutError`` after ``remote_connect_timeout_s`` or waits indefinitely
if the timeout is ``None``. If an operator may connect a headset later,
start the server without ``--no-headset`` and keep
``wait_for_headset=False`` in the robot application.

.. _robot-state-no-tracker-data:

Pipeline Output Without Tracker Data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. important::

   ``session.step()`` runs the pipeline even when tracker input is
   missing. A retargeter can produce a valid pose at the origin or an
   open gripper command. Before sending teleoperation commands, check the
   source data, the age of the result, and the operator's action.

Install Isaac Capture with the ``retargeters-lite`` extra for this example.
Include the controller source in the pipeline outputs to distinguish
missing input from a released grip. This example tests the right
controller's grip pose validity and squeeze value. The trigger and the grip
are separate inputs.

.. code-block:: python

   from isaaccapture.retargeters import (
       GripperRetargeter,
       GripperRetargeterConfig,
       Se3AbsRetargeter,
       Se3RetargeterConfig,
   )
   from isaaccapture.retargeting_engine.deviceio_source_nodes import ControllersSource
   from isaaccapture.retargeting_engine.interface import OutputCombiner
   from isaaccapture.retargeting_engine.tensor_types import ControllerInputIndex

   controllers = ControllersSource(name="controllers")
   right = controllers.output(ControllersSource.RIGHT)
   ee_pose = Se3AbsRetargeter(
       Se3RetargeterConfig(input_device=ControllersSource.RIGHT), name="ee_pose"
   ).connect({ControllersSource.RIGHT: right})
   gripper = GripperRetargeter(
       GripperRetargeterConfig(hand_side="right"), name="gripper"
   ).connect({ControllersSource.RIGHT: right})
   pipeline = OutputCombiner(
       {
           "ee_pose": ee_pose.output("ee_pose"),
           "gripper": gripper.output("gripper_command"),
           "operator": right,
       }
   )

   def operator_holds_grip(command):
       operator = command["operator"]
       if operator.is_none or not bool(operator[ControllerInputIndex.GRIP_IS_VALID]):
           return False
       return float(operator[ControllerInputIndex.SQUEEZE_VALUE]) > 0.5

Call ``operator_holds_grip(command)`` with the result of ``session.step()``.
With pipelined execution the result can be from an earlier frame. Check
``session.last_step_info`` for timing. If you use a
``teleop_control_pipeline``, also check the execution state in
``session.last_context`` as described in :doc:`control_state_machine`.
A stopped state does not suppress every retargeter output.

The following table summarizes how common retargeters behave when input
is absent. A downstream node receives whatever its upstream node wrote.
For example, a rate limiter after ``Se3AbsRetargeter`` can receive the
pose at the origin on its first step.

.. list-table::
   :header-rows: 1
   :widths: 43 57

   * - Retargeter
     - Output with missing input
   * - ``Se3AbsRetargeter``
     - The last pose, initially the origin with identity rotation.
       A reset restores the initial pose.
   * - ``JointStateRetargeter``
     - The last values. Initially all zeros in joint mode or the pose
       at the origin and a gripper value of 0 in ``ee_pose`` mode.
   * - ``SO101ClutchRetargeter``
     - The configured home pose before engagement, then the last target.
   * - ``TriHandMotionControllerRetargeter``, ``DexHandRetargeter``,
       ``SharpaHandRetargeter``, and ``WujiHandRetargeter``
     - Zero joint values for the affected hand. ``WujiHandRetargeter``
       also reports ``hand_valid`` as 0.
   * - ``GripperRetargeter``
     - 1.0 (open) when both hand and controller inputs are missing,
       including after a closed command.
   * - ``SO101GripperRetargeter``
     - The last value. A reset restores the initial value of 0.0 (open).
   * - ``KeyboardGripperRetargeter``, ``SpaceMouseGripperRetargeter``,
       and ``GamepadGripperRetargeter``
     - The last toggled state, initially 1.0 (open).
   * - ``Se3RelRetargeter`` and keyboard, gamepad, or SpaceMouse
       relative pose and base retargeters
     - Zero pose change or zero base command.
   * - ``LocomotionRootCmdRetargeter``
     - Zero velocity at the last hip height, initially ``initial_hip_height``.
   * - ``FootPedalRootCmdRetargeter``
     - Zero velocity at ``max_squat_pos``.
   * - ``LocomotionFixedRootCmdRetargeter``
     - A fixed command on every step. It requires no input.
   * - ``ControllerPoseSource``
     - No pose.
   * - ``EePoseJumpGuard``
     - No pose until it accepts one, then the last accepted pose
       while teleoperation is running.
   * - ``EePoseRateLimiter`` and ``JointRateLimiter``
     - Reading the output raises ``ValueError`` until a first value is
       available. After that they retain the last value.
   * - ``TensorReorderer``
     - The combined upstream outputs. Expose the source separately
       to check ``is_none``.

.. _robot-state-reader:

Read Robot State
----------------

Run the robot state reader on the machine that hosts the
:ref:`reader socket <robot-state-socket>`, under the same user account as
the process that serves it. The reader can start before the robot
application. This example reads one snapshot for the six-joint arm.

.. code-block:: python

   from isaaccapture.robot_state import RobotState

   with RobotState.connect(robot="rebot_b601") as robot:
       current = robot.description()
       if current is not None:
           print(current.robot, list(current.series))
           print(current.series["arm"].limits["joint2"])

       arm = robot.joints("arm")
       if arm is not None and arm["joint2"].valid:
           print(arm["joint2"].position, arm.age_s)

       gripper = robot.gripper("gripper")
       if gripper is not None and gripper.valid:
           print(gripper.opening)

       status = robot.status()
       if status is not None:
           print(status["fault"], status.faults)

``RobotState.connect(socket_path=None, *, robot=None, timeout_s=1.0,
auto_refresh=False)`` creates a reader and attempts an initial refresh. If
no process answers, the reader remains available. The next refresh tries
again. Use a context manager or call ``robot.close()`` to close the socket.

By default, all reads use the same snapshot until you call ``robot.refresh()``.
In a loop, refresh once per iteration before checking ``robot.connected`` or
reading any series. This loop reads the arm and gripper from each snapshot.

.. code-block:: python

   import time

   from isaaccapture.robot_state import RobotState

   with RobotState.connect(robot="rebot_b601") as robot:
       for _ in range(10):
           time.sleep(0.1)
           if not robot.refresh() or not robot.connected:
               continue
           arm = robot.joints("arm")
           gripper = robot.gripper("gripper")
           if arm is not None and gripper is not None and gripper.valid:
               print(arm.sample_time_ns, gripper.opening)

Records in a snapshot can have different sample times. The reader
evaluates age and freshness when you read each record.

- Set ``robot`` to the name in the description to select the expected robot.
  If the name differs, ``server_reachable`` can be ``True`` while
  ``connected`` is ``False``. The reader returns no description or readings,
  even with ``allow_stale=True``. Omit ``robot`` to read any robot served
  at that path.
- Set ``auto_refresh=True`` to request a snapshot on every read, including
  checks of ``server_reachable`` and ``connected``.
- ``timeout_s`` sets the socket timeout in seconds. A failed refresh
  returns ``False`` and clears the previous snapshot.

If you share a reader across threads, a refresh in any thread updates the
snapshot for all of them.

Reader API
^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Call or property
     - Result
   * - ``robot.refresh()``
     - Requests a new snapshot. Returns ``True`` if the service supplied one,
       even if no robot application is connected.
   * - ``robot.server_reachable``
     - Whether the service answered the last refresh.
   * - ``robot.connected``
     - Whether the robot application was connected at the last refresh.
       If you specified ``robot``, the reader also requires a matching description.
   * - ``robot.description()``
     - A ``RobotDescription`` with ``robot``, ``series``, ``grippers``,
       and ``attributes``, or ``None`` if unavailable.
   * - ``robot.series()``
     - A dictionary of ``SeriesDescription`` objects keyed by name in
       description order. Empty until a description is available.
   * - ``robot.joints(series)``
     - A mapping from joint names to readings with ``position``,
       ``velocity``, ``effort``, and ``valid``. The result also provides
       ``names`` and ``positions`` in description order. Undeclared
       velocities and efforts are ``None``.
   * - ``robot.gripper(name)``
     - A gripper's ``position``, ``valid``, and ``opening``. The opening
       ranges from 0 (closed) to 1 (open).
   * - ``robot.status(series="status")``
     - A mapping from reading names to values, plus a ``faults`` tuple
       of ``Fault(code, text, source, severity)`` objects. An unavailable
       status value is ``None``.
   * - ``robot.record(series)``
     - The same reading as ``joints()`` or ``status()`` for those shapes.
       For custom shapes, ``values`` contains the decoded JSON fields
       or ``None`` if decoding fails. The raw bytes are in ``data``.

``joints()``, ``gripper()``, ``status()``, and ``record()`` return ``None``
when there is no fresh reading or the snapshot shows a disconnected robot.
Pass ``allow_stale=True`` to inspect the last available reading. Check
``fresh`` and ``age_s`` before using it. A fresh record can contain invalid
joints. Check ``valid`` on each joint or gripper before using its values.
Invalid measurements are ``NaN``.

Once the description is available, an unknown series or gripper name
raises ``KeyError``. Requesting a series with the wrong shape, such as
``robot.joints("status")``, raises ``ValueError``.

Discover Series
^^^^^^^^^^^^^^^

Each series has a ``shape`` of ``"joints"``, ``"status"``, or ``"custom"``.
For a custom shape, ``shape_name`` gives the name from the TOML file, such
as ``"force"``. Use ``joints``, ``joint_names``, ``limits``, ``has_velocity``,
and ``has_effort`` to inspect joint definitions. Use ``values`` and
``value_names`` for status and custom fields. All series expose ``rate_hz``,
``stale_after_s``, and ``attributes``.

A reader can list the valid joints of any robot without hard-coding names.

.. code-block:: python

   from isaaccapture.robot_state import RobotState

   with RobotState.connect() as robot:
       for name, series in robot.series().items():
           if series.shape == "joints":
               arm = robot.joints(name)
               if arm is not None:
                   for joint in arm.values():
                       if joint.valid:
                           print(name, joint.name, joint.position)

Timestamps and Freshness
^^^^^^^^^^^^^^^^^^^^^^^^

Each reading includes its ``series`` name and a ``sequence`` number that
counts records accepted by the store for that series in this session.
The three timestamps use monotonic clocks.

- ``sample_time_ns`` is the time of the measurement on the robot machine.
- ``publish_time_ns`` is the time the robot application published the
  measurement, on the same clock.
- ``receive_time_ns`` is the time the store received the measurement, on
  the reader's machine.

Avoid comparing timestamps from different machines directly. Use ``age_s``
to estimate the number of seconds since the measurement. ``receive_age_s``
measures the time since receipt and excludes network delay. The estimated
age is at least ``receive_age_s``. If the record has no clock estimate,
``age_s`` is ``None`` and the store uses ``receive_age_s`` for freshness.

A reading is ``fresh`` if the snapshot shows a connected robot application
and the age is within the series' ``stale_after_s`` limit. A zero limit
disables expiry by age. Refresh the snapshot to detect a disconnection.

In a remote session, Isaac Capture estimates the offset between the robot
machine and workstation clocks. The initial one-way estimate can make the
reading appear older by the network delay. ``clock_two_way`` becomes
``True`` when a two-way estimate is available. In a local session,
``clock_two_way`` is ``True`` from the first reading.

.. _robot-state-socket:

Reader Socket
-------------

``RobotState.connect()`` uses a Unix domain socket on the reader's machine.
Call ``isaaccapture.robot_state.default_socket_path()`` to check the path.

- If ``XDG_RUNTIME_DIR`` points to an existing directory, the default is
  ``$XDG_RUNTIME_DIR/isaaccapture/robot_state.sock``.
- Otherwise the default is ``/tmp/isaaccapture-<uid>/robot_state.sock``.

The path can be up to 103 bytes long. The socket directory must belong to
the user running the service and have no group or other permissions.
Only one process can serve a given path. A lock file named
``<socket path>.lock`` can remain after the process exits. Leave it in
place while the service runs.

A service accepts up to 16 simultaneous reader connections. Additional
readers can retry after a connection closes.

Each snapshot sent over the socket must fit in 32 MiB. Count the latest
record of every series, the snapshot headers and any declarations and
schemas included in the reply. A new reader needs all declarations.
Individual records can fit the 1 MiB record limit and still exceed the
snapshot limit together.

If the snapshot is too large, the service logs a warning and closes that
reader's connection. ``refresh()`` returns ``False`` and clears the reader's
snapshot. The store remains available to in-process readers. Call
``refresh()`` again after reducing the snapshot size.

For large sensor data such as camera frames or point clouds, use a
separate stream. Include a frame identifier or timestamp in robot state
to match a reading to the corresponding frame.

Use the same Isaac Capture version for all processes. The socket protocol
is private and can change between versions.

In a local session, the robot application opens the socket during session
entry and closes it on exit. In a remote session, the Teleop Session Server
opens the socket when it first accepts a robot application with robot
state enabled. It keeps the socket open between robot applications, until
the server stops. The server accepts one robot application at a time,
including when no headset is connected.

To use another path on the workstation, pass ``--robot-state-socket PATH``
to the server and ``socket_path=PATH`` to ``RobotState.connect()``. For a
local session, give the robot application and the reader the same
``XDG_RUNTIME_DIR``. Processes started as services can have a different
environment from processes started in a terminal.

Socket Ownership and Retries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If another program already serves the path, entering a session with
``robot_description`` raises ``RuntimeError``. In a remote session, the
server rejects the connection before waiting for a headset. In a local
session, the robot application detects the conflict before opening
OpenXR, starting plugins, or opening a recording. Stop the process that
owns the path or use a separate path, then enter the session again. A
session without ``robot_description`` does not claim the reader socket.

For other socket errors, such as incorrect directory permissions or an
overlong path, the session can start. The serving process logs a warning
and retries.

- **Local session.** A publish call requests a retry at most once every
  2 s. A separate thread opens the socket. Publish calls return
  ``False`` until the socket opens. Without publish calls, the robot
  application makes no further attempts.
- **Remote session.** The server retries once per second. The robot
  application can still send measurements. Code running in the Teleop
  Session Server process can read them through
  ``isaaccapture.teleop_session_server.hosted_robot_state()``. That
  function returns ``None`` outside a running server.

If another program takes the socket path between attempts, the existing
session keeps running and retries. New sessions requesting that path
still fail to start.

Read from a Store
-----------------

For a reader in the same process as a ``RobotStateStore``, use
``RobotState.from_store()``. The following example fills a separate store
without starting a teleop session. It uses the six-joint ``description``
from `Describe the Robot`_.

.. code-block:: python

   import time
   from dataclasses import asdict

   from isaaccapture.robot_state import RobotState, RobotStateStore, records

   store = RobotStateStore()
   store.begin_session()
   for series in records.declarations(description):
       store.declare_series(**asdict(series))

   now = time.monotonic_ns()
   store.put_record(
       records.DESCRIPTION_TOPIC, records.encode_description(description, now), now
   )
   positions = [0.0, 1.2, 0.4, 0.0, 0.0, 0.0, 0.75]
   sample = records.encode_reading(description, "arm", positions, time_ns=now)
   store.put_record("arm", sample, now)

   reader = RobotState.from_store(store)
   arm = reader.joints("arm")
   if arm is not None and arm["joint2"].valid:
       print(arm["joint2"].position)

``RobotState.from_store()`` reads the live store on every call. Call
``store.end_session()`` when the robot application stops publishing.
The store retains the last records until the next ``begin_session()``.
A store populated without a clock estimate, as in this example, uses the
time since receipt to determine freshness.

Use ``records.encode_reading()`` with values in description order or
a mapping by name. An unknown series or incorrectly shaped reading
raises ``ValueError``. A record can contain up to 1 MiB of encoded data.

To make the same store available to other programs, create a
``RobotStateLocalService(store)`` from ``isaaccapture.robot_state``.
Call ``start()`` before serving readers and ``close()`` when finished.
The service runs in a separate thread. An unavailable socket raises
``OSError`` at startup. See :ref:`robot-state-socket`.

.. _robot-state-failures:

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Symptom
     - What to check
   * - ``server_reachable`` is ``False``
     - Look for ``Serving robot state to reader programs at <path>`` in
       the server or robot application log. Verify the user, path, Isaac
       Capture version, and reader count. A running server can have no
       socket yet. See :ref:`robot-state-socket`.
   * - ``server_reachable`` is ``True`` and ``connected`` is ``False``
     - Check whether the robot application is still connected and whether
       the requested robot name matches its description.
   * - The description is available but a reading is ``None``
     - Verify that the application has entered the session and published
       the series. Check ``stale_after_s`` and inspect the last reading
       with ``allow_stale=True``.
   * - The remote link closes
     - ``step()`` raises an error. The robot application must enter a new
       session to reconnect. While the server still runs, the reader can
       inspect the last description and stale readings until a new robot
       state session replaces them.
   * - The server stops or the robot application leaves a local session
     - The socket closes. The next failed refresh clears the description
       and readings, including stale readings. A reader can refresh again
       when the socket is available.
   * - The headset disconnects
     - Publishing can continue while the session is active. Check tracker
       input separately from robot state.
   * - The robot application reports a tracker schema mismatch
     - Check that both machines use the same Isaac Capture version. With
       ``wait_for_headset=False``, a later ``step()`` can raise this error
       when the first tracker data arrives. Enter a new session after
       correcting the mismatch.
   * - CloudXR stops or the server loses its OpenXR session or trackers
     - The server normally keeps the robot application connected and
       continues to receive robot state. Check the workstation log.
       Restart CloudXR if it stopped. The server checks for CloudXR once
       per second and retries OpenXR and tracker failures after 5 s,
       doubling the delay up to 60 s for repeated failures. If the server
       cannot stop the trackers, it closes the connection.
   * - CloudXR stops responding
     - A blocked OpenXR call can stall the server and interrupt robot
       state. For sessions that never need tracker input, use
       ``--no-headset``.

.. _robot-state-security:

Security
--------

On Linux, the service and the reader check the user ID of the process
at the other end of the socket. On systems without ``SO_PEERCRED``, the
reader checks the socket directory before each connection. Use a private
directory that you own and specify the directory directly, without a
symbolic link.

Any program running as the same user can read the socket or serve the path
first. The ``robot`` argument filters by name only. Give simulated and
physical robots different names. Keep authorization and motion control in
the robot application.

The remote connection has no authentication or encryption. Anyone who
can connect to the Teleop Session Server can submit a robot description
and measurements. Use a trusted network or VPN and restrict access to
the server ports to the robot machine.

Robot state flows from the robot application to the workstation. The
reader socket supports reads only. Commands, stop handling, and transfer
of control between operators and agents remain the responsibility of
the application. Camera frames use separate interfaces. See the
:code-file:`camera API <src/core/camera/README.md>` and
:code-file:`media bridge plugins <src/plugins/media_bridge/README.md>`.
