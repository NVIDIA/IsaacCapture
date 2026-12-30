.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Replay cameras
==============

``camera_replay`` is the camera plugin that plays recorded video files as cameras, so a
viewer, a tracker or a recorder can be developed and tested without the camera. A recording
is a raw H.264 or HEVC file. A camera plays one recording, or the left and the right
recording of a stereo pair as one frame set. The frames are decoded on the GPU and stay
there.

.. list-table::
   :widths: 28 72

   * - Backend name
     - ``replay``
   * - Executable, socket
     - ``camera_replay_plugin``, ``camera-replay.sock``
   * - Needs
     - CUDA Toolkit to build, and an NVIDIA GPU with a hardware video decoder at run time.
       Tested on x86_64; the Jetson decoder is untested.
   * - Source
     - :code-dir:`src/plugins/camera_replay`

Build
-----

.. code-block:: bash

   cmake -B build -DBUILD_PLUGIN_CAMERA_REPLAY=ON
   cmake --build build --target camera_replay_plugin --parallel

The configure step downloads the headers of the NVIDIA Video Codec SDK, unless
``MEDIA_CODEC_SDK_ROOT`` names a directory that has them. Without the CUDA Toolkit the
plugin is skipped with a warning. It is not part of the Python package.

Make a recording
----------------

A recording is the video alone, as a raw stream: an MP4 or another container is not
played. The video is H.264 or HEVC, 8-bit 4:2:0, progressive, without B-frames, and its
first frame is a keyframe. FFmpeg writes such a file from any video it reads: ``-bf 0``
leaves B-frames out, and ``-g 30`` makes every thirtieth frame a keyframe.

.. tab-set::

   .. tab-item:: One stream

      .. code-block:: bash

         # H.264
         ffmpeg -i input.mp4 -an -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p -f h264 head.h264

         # HEVC
         ffmpeg -i input.mp4 -an -c:v libx265 -x265-params bframes=0:keyint=30 \
             -pix_fmt yuv420p -f hevc head.h265

   .. tab-item:: A stereo pair

      A stereo video with the two eyes side by side, cut into its left and its right half:

      .. code-block:: bash

         ffmpeg -i stereo.mp4 -an -vf "crop=iw/2:ih:0:0" \
             -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p -f h264 left.h264
         ffmpeg -i stereo.mp4 -an -vf "crop=iw/2:ih:iw/2:0" \
             -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p -f h264 right.h264

   .. tab-item:: A test pattern

      Ten seconds of a pattern with a frame counter, for a first try without a video:

      .. code-block:: bash

         ffmpeg -f lavfi -i testsrc2=size=1280x720:rate=30 -t 10 \
             -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p -f h264 head.h264

The file's name says what it is: ``.h264`` or ``.264`` for H.264, and ``.h265``, ``.hevc``
or ``.265`` for HEVC. Do not overwrite a recording while it plays: write the new one beside
it and start the plugin again.

Configure
---------

.. code-block:: yaml

   # ~/.config/isaaccapture/cameras.yaml
   cameras:
     head:
       backend: replay
       left: /data/recordings/left.h264     # the pair: head/left and head/right
       right: /data/recordings/right.h264
       fps: 30
     wrist:
       backend: replay
       file: /data/recordings/wrist.h265    # one recording: wrist/0
       fps: 60
       loop: off

.. list-table::
   :header-rows: 1
   :widths: 18 14 68

   * - Option
     - Default
     - Takes
   * - ``file``
     - none
     - One recording, for a camera of one stream
   * - ``left``, ``right``
     - none
     - The two recordings of a pair, with the same number of frames. The two go together,
       and replace ``file``.
   * - ``fps``
     - 30
     - 1 to 1000, a whole number. A raw stream carries no times, so give the rate the video
       was recorded at.
   * - ``loop``
     - ``on``
     - What follows the last frame. ``on``: the recording starts again, and readers see
       ``generation`` go up, as for a camera that was plugged in again; a recording of one
       frame does not restart. ``seamless``: it starts again as if the first frame followed
       the last, for a recording that ends where it starts. ``off``: the camera ends.

An option the plugin does not know is an error. Name recordings by absolute paths: a
relative path is taken from the plugin's working directory, which for a plugin the plugin
manager starts is the folder of its ``plugin.yaml``.

Run
---

.. tab-set::

   .. tab-item:: Configuration file

      .. code-block:: bash

         ./build/src/plugins/camera_replay/app/camera_replay_plugin

   .. tab-item:: Command line

      .. code-block:: bash

         ./build/src/plugins/camera_replay/app/camera_replay_plugin \
             --camera=head:left=/data/recordings/left.h264,right=/data/recordings/right.h264,fps=30 \
             --camera=wrist:file=/data/recordings/wrist.h265,fps=60,loop=off

The plugin does not look for recordings: with ``--auto`` it finds no camera and stops.
Playback starts with the plugin, not when a reader connects. The decoder uses the first GPU
the plugin's process sees; set ``CUDA_VISIBLE_DEVICES`` to choose another.

What a camera publishes
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Options
     - Streams
     - Pixels
   * - ``file``
     - ``head/0``
     - ``nv12``
   * - ``left``, ``right``
     - ``head/left`` and ``head/right``
     - ``nv12``

- **Memory.** The frames are on the GPU, and a reader gets them on the device: see
  :ref:`Frames on a GPU <cameras-frames-on-a-gpu>`. There is no option for host memory.
- **Size.** A stream has the size of its recording. ``frame_rate`` is ``fps``.
- **Frame number.** ``device_frame_id`` counts the frames the camera played since it was
  opened, across loops.
- **Times.** ``capture_ns`` is the time the frame was due: frames are played on a fixed
  schedule, so the rate does not drift. ``sdk_ready_ns`` is when the frame was decoded.
  ``device_time_ns`` is the frame's time in the recording, and starts from 0 again at
  every loop, except with ``loop: seamless``.
- **Parameters.** A recording says nothing of its lens, so a stream has no intrinsics and
  no pose, and its ``shutter`` and ``capture_moment`` are unknown. A calibration file,
  named by the camera's ``calibration`` setting, gives it its lens and pose: see
  :doc:`calibration`. Its streams are ``left`` and ``right`` for a pair and ``0`` for one
  recording, measured at the recording's size.
- **Colour.** A stream's ``color_range`` and ``color_matrix`` are what the recording says,
  and limited range and BT.601 when it says nothing.

.. dropdown:: When a recording ends

   With ``loop: off`` the camera ends after the last frame. Readers stay connected and get
   no further frame set. The plugin logs ``played its recording to the end`` and then
   ``is not served: its recording has played to the end``, and keeps running with its other
   cameras. To play the recording again, start the plugin again.

Troubleshooting
---------------

A recording the plugin cannot play stops the plugin when it starts, with the file's name
and the reason.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - What the plugin says
     - What to do
   * - ``is not named as a raw H.264 stream ...``
     - Name the file ``.h264`` or ``.h265``, and make sure it is a raw stream, not an MP4.
   * - ``does not begin with an Annex-B start code``
     - The file is a container under a raw stream's name. Write it again with ``-f h264``
       or ``-f hevc``.
   * - ``does not begin with a keyframe``
     - The stream was cut in the middle. Encode it again.
   * - ``is layered ..., which is not played``
     - The video has more than one layer or view, as spatial video has. Encode the view
       you want as a stream of its own.
   * - ``has N frame(s) and '...' has M``
     - The two recordings of a pair differ in length. Make both from the same video.
   * - ``cannot be decoded: ...``
     - The video has B-frames, is 10-bit or interlaced, or has a size the GPU does not
       decode. Encode it again as `Make a recording`_ shows.
   * - ``is not served: the hardware video decoder ...``
     - The plugin's process has no usable GPU or decoder, or the GPU is out of memory or
       decoder sessions. Check the driver and ``CUDA_VISIBLE_DEVICES``. The plugin looks
       again every two seconds.
   * - ``stopped delivering frames: frame N of ...``
     - The decoder failed at that frame, most often because of B-frames or a size that
       changes. Encode the recording again.
   * - ``fell more than 1 s behind its N fps``
     - The GPU decodes slower than ``fps``. Lower ``fps``, or use a smaller video.

Reference
---------

Every detail and the tests are in :code-file:`src/plugins/camera_replay/README.md`, and the
plugin's rules in :code-file:`src/plugins/camera_replay/AGENTS.md`.
