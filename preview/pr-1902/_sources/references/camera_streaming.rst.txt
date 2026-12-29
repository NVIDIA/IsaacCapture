.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Camera Streaming
================

The :doc:`Televiz example </references/televiz>` can show cameras that are captured on another
machine: a sender on the robot streams each camera as RTP H.264, and Televiz on the workstation
shows the streams in the fixed view. This page is about that split mode.

Setup, the cameras, the view, configuration and troubleshooting are in the
:doc:`Televiz guide </references/televiz>`, which also holds what this page described when the
example was ``camera_viz``. Coming from it: ``camera_viz.sh`` is now ``examples/televiz/televiz.sh``, the module
``isaaccapture_examples.camera_viz`` is now ``isaaccapture_examples.televiz_cameras`` for the
sender and ``isaaccapture_examples.televiz`` for the viewer, and the robot's copy is
``~/televiz_cameras``.

.. agent-prompt:: stream camera video to Televiz

   First ask me which mode to use: split mode, from a robot to my workstation, or loopback,
   to test the stream on one machine.

.. contents:: On this page
   :local:
   :depth: 2

.. _split-mode:

Split mode — robot → workstation over RTP
-----------------------------------------

Split mode runs the capture side on the robot (the ``camera_streamer`` module) and ships RTP H.264 to
the viewer on the workstation (``source: rtp``).

.. warning::

   Split mode is **not recommended in most cases**. It exists for one situation: the cameras are
   on the robot, but Isaac Capture runs on a workstation, so the frames must be streamed to where
   Isaac Capture is running. That costs a full extra encode/decode hop — NVENC on the robot, UDP,
   NVDEC on the workstation — so whenever a camera can attach directly to the machine running
   Isaac Capture, run direct mode instead. Wired networks only: there is no retransmit or FEC — one lost packet corrupts one
   frame until the next IDR (default every 5 s).

In split mode every camera entry must pin ``width``, ``height``, and ``fps`` in the YAML — the
receiver sizes its decoder from the config, not from the wire.

Each stream is UDP to the camera's ``rtp.port`` on the workstation, and to ``rtp.port_right``
for the right eye of a stereo camera. Open those ports in the workstation's firewall (with
``ufw``: ``sudo ufw allow 5000:5001/udp``). A stream to a closed port shows no picture, and
the sender reports no error.

The workstation needs the RTP dependencies, which ``setup`` does not install by default — re-run
it with ``--with-rtp`` if you provisioned for direct mode first, together with the flags of
that first setup (``--python`` and ``--wheel``, or ``--build-from-source``). The robot side is
handled by ``deploy``, which implies the flag.

Set ``source: rtp`` in the config, export the robot/streaming credentials once per shell, then
deploy the sender and run the viewer:

.. code-block:: bash

   export REMOTE_HOST=10.0.0.5 REMOTE_USER=nvidia
   read -s REMOTE_PASSWORD && export REMOTE_PASSWORD  # only if not using SSH keys (bash)
   export STREAMING_HOST=10.0.0.42                  # workstation IP

   examples/televiz/televiz.sh deploy examples/televiz/configs/fixed/v4l2.yaml   # full deploy + systemd unit on the robot
   python -m isaaccapture_examples.televiz examples/televiz/configs/fixed/v4l2.yaml   # viewer on the workstation

Use SSH keys, or install ``sshpass`` locally and export ``REMOTE_PASSWORD`` as above. The
remote commands also accept ``--host`` and ``--user`` in place of ``REMOTE_HOST`` and
``REMOTE_USER``. ``--password`` overrides ``REMOTE_PASSWORD``, but reading the password
interactively keeps it out of shell history and the command line.

``deploy`` performs these steps:

1. Sync the camera package to ``~/televiz_cameras`` on the robot with ``rsync``, and the camera
   lists to ``~/televiz_cameras/configs/fixed``; lists an earlier deploy left in
   ``~/televiz_cameras/configs`` itself are removed once the service is installed (step 3).
   The config you name must be one of those
   lists. A robot deployed
   from ``camera_viz`` still has ``~/camera_viz`` with its environment; the service no longer
   uses it after this deploy, so remove it there (``rm -rf ~/camera_viz``).
2. Run ``scripts/_install_deps.sh --sender-only --jetson`` through ``ssh -t``. Add
   ``--with-argus`` to ``deploy`` to build the Argus source on the robot. Missing system packages
   or JetPack CUDA wiring prompt for approval on the robot.
3. Render ``~/.config/systemd/user/camera-streamer.service``. ``--streaming-host IP`` (or
   ``STREAMING_HOST``) injects ``--host IP`` into its ``ExecStart`` without changing the YAML.
4. Enable lingering once with ``sudo loginctl enable-linger``, then enable the user service and
   restart it, so a redeploy replaces a streamer that is already running.

``--no-service`` stops after source sync and dependency installation. In that case,
``--streaming-host`` does not configure a running sender; pass ``--host`` when starting
``python -m isaaccapture_examples.televiz_cameras.camera_streamer`` manually. The sender retries
across unplug, SDK errors, and network blips. Operate the installed unit with:

.. code-block:: bash

   examples/televiz/televiz.sh service-status
   examples/televiz/televiz.sh service-logs
   examples/televiz/televiz.sh service-restart

By hand on the robot
^^^^^^^^^^^^^^^^^^^^

Without ``deploy``, install and start the sender yourself, from the camera package's directory
(``~/televiz_cameras``, the copy ``deploy`` makes, or ``examples/televiz/cameras`` in a
checkout):

.. code-block:: bash

   scripts/_install_deps.sh --sender-only --jetson       # the sender's environment, .venv
   .venv/bin/python -m isaaccapture_examples.televiz_cameras.camera_streamer \
       configs/fixed/v4l2.yaml --host 10.0.0.42          # the workstation's address
   # In a checkout the camera lists are one folder up: ../configs/fixed/v4l2.yaml

The sender reads the ``cameras`` list and each camera's ``rtp`` keys. ``source:`` is the
viewer's key: the sender streams a config whether it says ``local`` or ``rtp``. On a Jetson
the sender encodes with GStreamer's hardware encoder; the native codec is for a workstation.

Loopback
^^^^^^^^

Loopback is a testing / debugging aid, not a deployment mode: ``examples/televiz/televiz.sh loopback
examples/televiz/configs/fixed/v4l2.yaml`` runs the sender and viewer together on ``127.0.0.1`` — the quickest way to
smoke-test the RTP path on one machine. It also works camera-free with a mono ``type: video``
entry: ``examples/televiz/televiz.sh loopback examples/televiz/configs/fixed/replay.yaml`` runs as shipped.
Run it on a workstation: a Jetson can send but not decode the stream, so the viewer there
shows no picture.

Two things to know when running it:

- Use the config that matches the attached camera. ``configs/fixed/v4l2.yaml`` is a ZED Mini template
  (``/dev/video0``, 2560x720); on any other camera it fails to open and the viewer reports
  ``submit/s 0.0``. For a RealSense, run ``configs/fixed/realsense.yaml`` with its ``device:`` set
  to the color node (see :ref:`camera-streaming-live-camera`).
- ``loopback`` does not forward ``--mode``, so it opens in the YAML's ``display.mode`` (``xr`` by
  default). Set ``display.mode: window`` in the YAML for a desktop window.
