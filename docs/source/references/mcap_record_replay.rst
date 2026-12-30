.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

MCAP Recording & Replay
========================

Isaac Capture supports recording live tracking data to `MCAP <https://mcap.dev/>`_
files and replaying them offline through the same retargeting pipeline — no
headset or OpenXR runtime required during replay.

Recording a Live Session
-------------------------

Keep the default live mode. To enable recording, set the session's
``mcap_config`` to ``McapRecordingConfig`` with the output filename.
In the default synchronous mode, each call to ``session.step()`` records tracker
state. In pipelined mode, a newer request can replace one that has not started,
so some calls record nothing. Leaving the session context finalizes and closes
the file.

The :code-file:`live recording example <src/python/isaaccapture/teleop_session_manager/mcap_record_replay.md>`
shows how to configure the output file and run the recording loop.

Auto-population and appending of tracker names
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``TeleopSession`` discovers trackers from the pipeline and uses the source
names for MCAP channels. Extra trackers are appended to that list for both
recording and replay. See :code-file:`Tracker names <src/python/isaaccapture/teleop_session_manager/mcap_record_replay.md>`
for examples of naming channels and including trackers outside the pipeline.

Replaying a Recording
---------------------

Set ``mode=SessionMode.REPLAY`` to read from a file. Set ``mcap_config`` to
``McapReplayConfig`` with the path to the recording. Omitting ``mcap_config``
in replay mode raises ``ValueError``.
The :code-file:`replay example <src/python/isaaccapture/teleop_session_manager/mcap_record_replay.md>`
shows how to open the file and read replayed actions in the session loop.

Schema compatibility
^^^^^^^^^^^^^^^^^^^^

Replay checks compatibility before the first frame. A readable schema change
is reported on stderr and replay continues. If the build would misread
the data, replay raises ``RuntimeError`` and there is no override.

If recording was interrupted, replay scans for schemas when the file summary
is missing. It refuses the file if neither source yields the schema list.
See :code-file:`MCAP schema compatibility <src/core/mcap/README.md>` for
the checks, examples of compatible changes and the link to the schema
evolution rules.

Runnable Example
----------------

The Python examples record hands, controllers or full-body tracking and replay
them in a browser with `viser <https://viser.studio/>`_. The
:code-file:`Pipelines and channels section <examples/api/mcap_record_replay/README.md>`
lists what each script records and displays, how to add sources and how the
C++ recorder works with Python replay.

For a live browser view of **all** human DeviceIO trackers at once (hands,
head, controllers and full body), follow the :code-file:`DeviceIO Live View
setup and browser instructions <examples/deviceio_live_view/README.md>`.
From the repo root, in a venv set up as in
:ref:`step 4 of Build from source <build-from-source-install-package>`,
install and start the viewer. Use ``--accept-eula`` to accept the CloudXR EULA.

.. code-block:: bash

   uv pip install -e ./examples/deviceio_live_view --no-sources
   python -m isaaccapture_examples.deviceio_live_view --accept-eula

The C++ full-body recorder does not start CloudXR. Start the runtime and
source its environment first. With no output argument it writes to the current
directory. Pass ``recordings/`` so the full-body replay script finds the take.
After ``cmake --install`` and the example installation in `Live preview`_,
run these commands from the repo root to record five seconds and replay them.

.. code-block:: bash

   python -m isaaccapture.cloudxr.service start --accept-eula
   source ~/.cloudxr/run/cloudxr.env
   ./install/examples/api/mcap_record_replay/cpp/record_full_body 5 recordings/
   python -m isaaccapture_examples.mcap_record_replay.replay_full_body

Live preview
^^^^^^^^^^^^

From the repo root, in a venv set up as in
:ref:`step 4 of Build from source <build-from-source-install-package>`,
install the example and preview the live full-body skeleton. Use the last
command to choose a different viewer port with ``--port``.

.. code-block:: bash

   uv pip install -e ./examples/api/mcap_record_replay --no-sources
   python -m isaaccapture_examples.mcap_record_replay.live_full_body --accept-eula
   python -m isaaccapture_examples.mcap_record_replay.live_full_body --port 8090 --accept-eula

Open the printed URL (default ``http://localhost:8080``) in a browser.
The viewers run where the headset is and bind every interface so you can
open them from another machine. Pass ``--host 127.0.0.1`` to keep a viewer local.

Recording
^^^^^^^^^

Connect an active OpenXR runtime and headset for live recording. Recording
also needs the CloudXR runtime natives. A from-source build bundles them
only when the CloudXR SDK tarball is available. CMake fetches it automatically
and warns if the fetch fails. Replay needs neither the headset nor the runtime.

From the repo root, record hand tracking in the same venv.

.. code-block:: bash

   uv pip install -e ./examples/api/mcap_record_replay --no-sources
   R="python -m isaaccapture_examples.mcap_record_replay.record_hand"
   $R              # 5 s → ./recordings/hands_<timestamp>.mcap
   $R 10           # record for 10 seconds
   $R 10 out.mcap  # custom output path

Recordings are written to ``./recordings/`` relative to where you run the
command.

``--no-sources`` keeps the ``isaaccapture`` wheel installed in step 4 in place.
After a rebuild, rerun that install (see
:ref:`step 4 of Build from source <build-from-source-editable-examples>`).
Running from ``install/examples/api/mcap_record_replay`` after ``cmake --install``
picks up the wheel you just built (see :doc:`/development/build_from_source/index`).

Replaying
^^^^^^^^^

Replay repeats until Ctrl+C. With no path, the replay script looks in
``./recordings/`` for the newest matching file.

.. code-block:: bash

   R="python -m isaaccapture_examples.mcap_record_replay.replay_hand"
   $R                    # newest hands_*.mcap under ./recordings/
   $R path/to/file.mcap  # explicit file
   $R --port 8090        # change viser port

Open the printed URL (default ``http://localhost:8080``) in a browser to see the
left (green) and right (blue) hand skeletons update each frame.

- To record controllers or full-body tracking, use ``record_controller`` or
  ``record_full_body`` with the same duration, output path and CloudXR launcher
  flags as ``record_hand``.
- To replay them, use ``replay_controller`` or ``replay_full_body``. Like
  ``replay_hand``, they accept an MCAP path, a bind address (``--host``) and a
  viewer port (``--port``). They default to the newest ``controllers_*.mcap``
  or ``full_body_*.mcap`` under ``./recordings/``.
- For a live full-body preview, ``live_full_body`` accepts the same address
  and port options and the CloudXR launcher flags.

SOMA body workflows
^^^^^^^^^^^^^^^^^^^

Use ``--body-schema full-body-pose`` (the default) or ``--body-schema soma``
to select the body stream. The SOMA viewer shows the native 77-joint body,
including available fingers, and hides unavailable joints and connecting bones.
See :doc:`/device/soma` for the transport contract.

FullBodyPose includes controllers by default. Pass ``--no-controllers`` to
exclude them. SOMA records the body alone unless you add ``--controllers``
to record controllers too. Use the hand commands for standalone hands.
These examples do not extract them from the body or fuse them with it.

Install the example and demo publisher in a configured development checkout.

.. code-block:: bash

   uv pip install -e ./examples/api/mcap_record_replay
   uv pip install -e ./examples/soma_body_publisher

Start the live viewer and connect a CloudXR client. Live preview does not read
or write an MCAP file. These commands use joint rotations.

.. code-block:: bash

   uv run --no-sync python -m isaaccapture_examples.mcap_record_replay.live_full_body \
     --accept-eula --body-schema soma --soma-body-representation joint-rotations

Once the runtime is running, start the publisher in a second terminal.
Use ``--loop`` to repeat playback.

.. code-block:: bash

   source ~/.cloudxr/run/cloudxr.env
   uv run --no-sync python -m isaaccapture_examples.soma_body_publisher \
     --body-representation joint-rotations --loop

Record in another terminal, then stop the live viewer and publisher before
replaying on the same Viser port.

.. code-block:: bash

   uv run --no-sync python -m isaaccapture_examples.mcap_record_replay.record_full_body \
     10 recordings/soma_body_joint-rotations_demo.mcap \
     --accept-eula --body-schema soma --soma-body-representation joint-rotations

   uv run --no-sync python -m isaaccapture_examples.mcap_record_replay.replay_full_body \
     recordings/soma_body_joint-rotations_demo.mcap \
     --body-schema soma --soma-body-representation joint-rotations

For evaluated poses, use ``--soma-body-representation joint-poses`` on the
viewer, recorder, and replay commands, and ``--body-representation joint-poses``
on the publisher. Use a separate output file. Replay works without OpenXR.

``--rate`` overrides the selected channel's average capture rate for replay
(0 is unpaced). Replay does not resample or synchronize streams.
See :code-file:`SOMA body <examples/api/mcap_record_replay/README.md>`
for how the viewer handles rotations and poses, collection and channel names,
file selection and playback timing.

SOMA hand workflows
^^^^^^^^^^^^^^^^^^^

Use ``--hand-schema openxr-hand-pose`` (the default) or ``--hand-schema soma``
to select hand tracking. The SOMA viewer shows each hand's 25-joint wrist
and finger skeleton separately from the body. It hides unavailable joints
and bones.

Install the MCAP example and the existing hand publisher.

.. code-block:: bash

   uv pip install -e ./examples/api/mcap_record_replay
   uv pip install -e ./examples/soma_hand_publisher

Start the viewer with joint rotations and connect a CloudXR client.

.. code-block:: bash

   uv run --no-sync python -m isaaccapture_examples.mcap_record_replay.live_hand \
     --accept-eula --hand-schema soma --soma-hand-representation joint-rotations

Once the runtime is running, start the publisher in a second terminal.

.. code-block:: bash

   source ~/.cloudxr/run/cloudxr.env
   uv run --no-sync python -m isaaccapture_examples.soma_hand_publisher \
     --hand-representation joint-rotations --loop

Record in another terminal, then stop the viewer and publisher before
replaying on the same Viser port.

.. code-block:: bash

   uv run --no-sync python -m isaaccapture_examples.mcap_record_replay.record_hand \
     10 recordings/soma_hand_joint-rotations_demo.mcap \
     --accept-eula --hand-schema soma --soma-hand-representation joint-rotations

   uv run --no-sync python -m isaaccapture_examples.mcap_record_replay.replay_hand \
     recordings/soma_hand_joint-rotations_demo.mcap \
     --hand-schema soma --soma-hand-representation joint-rotations

For evaluated poses, use ``--soma-hand-representation joint-poses`` on the
viewer, recorder, and replay commands, and ``--hand-representation joint-poses``
on the publisher. Use a separate output file. Live preview does not read or
write MCAP. Replay does not require OpenXR.

The viewer shows the left hand in green and the right in blue. Replay
hides missing or exhausted hands and repeats after the longer channel finishes.

Playback defaults to the busier hand's average capture rate. Use ``--rate``
to override it. The hands replay independently without timestamp
synchronization or resampling.

See :code-file:`SOMA hands <examples/api/mcap_record_replay/README.md>`
for how the viewer handles rotations and poses, left and right collections,
tracked channels, file selection and replay timing.

API Reference
-------------

The session guide covers the mode choices, configuration fields and Python
examples for recording and replay.

.. list-table::
   :header-rows: 1

   * - Session setting
     - Use
   * - .. _sessionmode:

       :code-file:`SessionMode <src/python/isaaccapture/teleop_session_manager/mcap_record_replay.md>`
     - Choose a live OpenXR session or offline replay.
   * - .. _mcaprecordingconfig:

       :code-file:`McapRecordingConfig <src/python/isaaccapture/teleop_session_manager/mcap_record_replay.md>`
     - Set the output file and optional extra trackers for live recording.
   * - .. _mcapreplayconfig:

       :code-file:`McapReplayConfig <src/python/isaaccapture/teleop_session_manager/mcap_record_replay.md>`
     - Select the input file and optional extra trackers for replay.
