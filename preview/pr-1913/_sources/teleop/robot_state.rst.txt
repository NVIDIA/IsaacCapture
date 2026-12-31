.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _robot-state:

Robot State
===========

Isaac Capture keeps the latest measurements reported by a robot, including
joint positions, gripper openings, status readings, and faults. A robot
state reader uses ``isaaccapture.robot_state`` to look up measurements by
name and check how old they are.

Use a ``RobotStateStore`` in the robot application to keep the latest record
of each series. A reader in the same process can read the store directly.
To share the store with other processes on the same machine, use
``RobotStateLocalService`` and a local Unix socket. The examples below
work without a robot, a headset, or an OpenXR runtime.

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

Read from a Store
-----------------

To try the reader in one process, use the ``description`` loaded above.
Declare the series, write the description, and add one sample for the arm.
The last value is the gripper position.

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

The ``clock_two_way`` flag indicates whether a two-way clock estimate was
available for the reading.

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

To use another path, pass ``socket_path=path`` to both
``RobotStateLocalService`` and ``RobotState.connect()``.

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
