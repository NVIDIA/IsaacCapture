.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Replay cameras
==============

``camera_replay`` is the camera plugin that plays recorded video files as cameras. A reader
gets their frames as it gets any camera's, so a viewer, a tracker or a recorder can be
developed and tested without the camera, and gets the same frames in the same order, from
wherever in the recording it joins. A recording
is a raw H.264 or HEVC stream. A camera plays one recording, or the left and the right
recording of a stereo pair, whose frames of the same index are published as one frame set.

.. list-table::
   :widths: 28 72

   * - Backend name
     - ``replay``
   * - Executable, socket
     - ``camera_replay_plugin``, ``camera-replay.sock``
   * - Needs
     - CUDA Toolkit to build. At run time the NVIDIA driver and a GPU with a hardware video
       decoder, and the CUDA runtime library (``libcudart``) where the build links it in. Tested on x86_64 with NVDEC; the Jetson decoder path is untested.
   * - Source
     - :code-dir:`src/plugins/camera_replay`

How it works
------------

The plugin maps each recording when its camera is opened and splits it into access units,
one coded picture each. It decodes the first one to learn the image's size. From then on it
hands the hardware video decoder one access unit per frame period. The decoder copies each
picture, in ``nv12``, from its own surface into a buffer of the camera's pool on the GPU,
and readers look at that buffer in place. Nothing passes through host memory, the plugin
converts nothing, and no reader is told that the frames come from a file. Playback starts
when the camera is opened, with the plugin, not when a reader connects.

Build
-----

The plugin has its own build option, which also turns on the hardware video decoder of the
repository. Without the CUDA Toolkit the plugin is skipped with a warning. It is not part
of the Python package. ``camera_bench``, the reader used below, is a target of its own.

.. code-block:: bash

   cmake -B build -DBUILD_PLUGIN_CAMERA_REPLAY=ON
   cmake --build build --target camera_replay_plugin camera_bench --parallel

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Machine
     - What the build and the plugin need
   * - Workstation
     - The CUDA Toolkit, and the headers of the NVIDIA Video Codec SDK, which the configure
       step downloads unless ``MEDIA_CODEC_SDK_ROOT`` names a directory that has them. At
       run time, the NVIDIA driver and a GPU that decodes the recording's format (NVDEC).
   * - Jetson
     - NVDEC where the board's driver has it, and otherwise the board's V4L2 decoder, built
       from the Jetson Multimedia API (``JETSON_MMAPI_ROOT``). This path is untested.

There is no software decoder, and no option for frames in host memory: the decoder writes
CUDA memory. The executable links the NVIDIA driver's CUDA library (``libcuda.so.1``) and
does not start without it. The decoder library also asks for the CUDA runtime library
(``libcudart``): a linker that drops libraries nothing refers to, as Ubuntu's does, leaves
it out, and with another the plugin needs it at run time too.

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
     - The two recordings of a pair. They are given together, and instead of ``file``.
   * - ``fps``
     - 30
     - 1 to 1000: the frames played each second. A raw stream carries no times, so give the
       rate the video was recorded at, as a whole number.
   * - ``loop``
     - ``on``
     - What follows the last frame. ``on``: the recording starts again, and readers are
       told the camera restarted. ``seamless``: it starts again as if the first frame
       followed the last. ``off``: the camera ends. See `Loops and the end`_.

An option the plugin does not know is an error. A recording's name says what it is, in
either case: ``.h264`` or ``.264`` for H.264, and ``.h265``, ``.hevc`` or ``.265`` for HEVC.

.. important::

   **Name recordings by absolute paths.** A relative path is taken from the plugin's
   working directory. When an application starts the plugin through the plugin manager,
   that is the folder of the plugin's ``plugin.yaml``, not the application's. A camera's
   ``calibration`` in the same file is different: it is looked for beside the
   configuration file.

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

The other arguments are those of every camera plugin: see
:doc:`Run a camera plugin <index>`. The plugin does not look for recordings: with ``--auto``
it finds no camera and stops with an error. A path with a comma in it is named in the
configuration file, because a comma ends an option of ``--camera``.

The decoder works on the first GPU the plugin's process sees, and the frames are on that
GPU. To use another, set ``CUDA_VISIBLE_DEVICES`` for the plugin.

To check what is played, read the camera with ``camera_bench``, which prints the streams and
the rate it reads them at:

.. code-block:: bash

   ./build/src/plugins/camera_synthetic/tools/camera_bench --group=head --frames=300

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
     - ``nv12``, on the GPU
   * - ``left``, ``right``
     - ``head/left`` and ``head/right``
     - ``nv12``, on the GPU

- **Memory.** The frames are on the GPU, in the memory of a CUDA device, and a reader gets
  them on the device: see :ref:`Frames on a GPU <cameras-frames-on-a-gpu>`. There is no
  option for frames in host memory.
- **Size.** A stream has the size of its recording, which the plugin learns from the first
  frame. ``frame_rate`` is ``fps``.
- **A pair.** Frame ``n`` of ``left`` and frame ``n`` of ``right`` are one frame set, so a
  reader has both images of a frame or neither. The two recordings have the same number of
  frames.
- **Frame number.** ``device_frame_id`` counts the frames the camera played since it was
  opened, across loops. A frame that was not published, because a stream's pool had no free
  slot, leaves a gap.
- **Times.** Frame ``n`` of a camera is due ``n`` frame periods after its first frame, on
  the host's monotonic clock. ``capture_ns`` is that time, so the rate does not drift
  however long the camera plays. ``sdk_ready_ns`` is when the frame set's images were
  decoded. ``device_time_ns`` is the recording's own clock: the frame's index in the
  recording times the frame period, and 0 again at every loop. With ``loop: seamless`` it
  goes on counting.
- **Parameters.** A recording says nothing of its lens, so a stream has no intrinsics and no
  pose, and its ``shutter`` and ``capture_moment`` are unknown. A calibration file gives
  the camera its lens and pose: see `Add a calibration`_.
- **Color.** A stream's ``color_range`` and ``color_matrix`` are what the recording's video
  signal information says, and the limited range and BT.601 for a recording that has none.

Loops and the end
-----------------

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - ``loop``
     - After the last frame
     - What a reader sees
   * - ``on``
     - The recording starts again, as a restart of the camera
     - Frame sets go on in the next ``generation``, as after a camera was unplugged and
       came back, and ``device_time_ns`` is 0 again. A reader that follows what moves from
       one frame to the next, such as a tracker, starts again there and is not shown a
       jump. A recording of one frame is a still picture and does not restart.
   * - ``seamless``
     - The recording starts again as if its first frame followed its last
     - Nothing: the generation stays and ``device_time_ns`` goes on. For a recording that
       ends where it starts, such as a rendered scene whose camera moves in a closed path;
       a reader such as a tracker then sees continuous motion. A recording that does not
       end where it starts shows such a reader a jump.
   * - ``off``
     - The camera ends
     - No further frame set: ``next`` returns nothing, also for a reader that opens the
       camera afterwards. Readers stay connected.

With ``loop: off`` the plugin logs ``played its recording to the end`` and lets go of the
camera as it does of one that was unplugged, which shows as two warnings, ``is gone`` and
``is not served: its recording has played to the end``. Nothing else says that playback
finished: the plugin keeps running, with its other cameras, until it is stopped. To play
the recording again, start the plugin again.

A reader that needs a recording from its first frame to its last opens the camera in order,
with ``loop: on``, and takes the frames of one generation that begins with
``device_time_ns`` 0. That is a complete pass only for a reader that keeps up: one that
falls behind its window skips frame sets, which ``skipped`` counts.

Make a recording
----------------

A recording is the video alone, as a raw Annex-B stream. An MP4 or another container is not
played. What the decoder takes:

- H.264 or HEVC, 8 bits, 4:2:0, progressive, with an even width and height.
- No B-frames: every frame is stored in the order it is shown.
- One layer and one view. Layered video, such as MV-HEVC spatial video, is refused.
- A keyframe as the first frame. Keyframes at regular intervals after it keep a damaged
  frame from showing for long.

FFmpeg writes such a stream from any video it reads. ``-bf 0`` leaves B-frames out, and
``-g 30`` makes every thirtieth frame a keyframe.

.. tab-set::

   .. tab-item:: One stream

      .. code-block:: bash

         # H.264
         ffmpeg -i input.mp4 -an -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p -f h264 head.h264

         # HEVC
         ffmpeg -i input.mp4 -an -c:v libx265 -x265-params bframes=0:keyint=30 \
             -pix_fmt yuv420p -f hevc head.h265

   .. tab-item:: A stereo pair

      A stereo video with the two eyes side by side is cut into the two recordings of a
      pair with ``crop``, the left half and the right half:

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

A recording is mapped, not copied into the plugin's memory. Do not shorten or overwrite one
while it plays: when the plugin reaches a part of the file that is no longer there, the
kernel ends the whole process with ``SIGBUS``, and every camera of the plugin with it.
Write the new recording beside the old one and start the plugin again.

Add a calibration
-----------------

A camera of this plugin has no lens parameters of its own. Name a calibration file in the
camera's configuration, and readers get the intrinsics and the poses it holds, as for any
camera: :doc:`calibration` describes the file. Its streams are ``left`` and ``right`` for a
pair and ``0`` for one recording, and ``width`` and ``height`` are the recording's size.

.. code-block:: yaml

   # ~/.config/isaaccapture/cameras.yaml
   cameras:
     head:
       backend: replay
       left: /data/recordings/left.h264
       right: /data/recordings/right.h264
       calibration: head.yaml

.. code-block:: yaml

   # ~/.config/isaaccapture/head.yaml
   streams:
     left:
       width: 1280
       height: 720
       intrinsics:
         fx: 701.5
         fy: 702.25
         cx: 640.5
         cy: 361.25
         distortion_model: opencv
         distortion: [-0.041, 0.012, 0.0003, -0.0002, 0.0]
       pose:
         position: [0.0, 0.0, 0.0]
         orientation: [0.0, 0.0, 0.0, 1.0]
     right:
       width: 1280
       height: 720
       intrinsics:
         fx: 699.75
         fy: 700.5
         cx: 638.25
         cy: 359.5
         distortion_model: opencv
         distortion: [-0.039, 0.010, 0.0001, -0.0004, 0.0]
       pose:
         position: [0.12, 0.0, 0.0]
         orientation: [0.0, 0.0, 0.0, 1.0]

On the command line the file is ``calibration=FILE`` among the camera's options.

Troubleshooting
---------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - What the plugin says
     - What to do
   * - ``recording '...' is not named as a raw H.264 stream ...``
     - The plugin plays ``.h264``, ``.264``, ``.h265``, ``.hevc`` and ``.265`` files. Write
       the video as a raw stream: see `Make a recording`_.
   * - ``recording '...' does not begin with an Annex-B start code``
     - The file is a container or another format under a raw stream's name. Write it again
       with ``-f h264`` or ``-f hevc``.
   * - ``recording '...' does not begin with a keyframe``
     - The first picture is not an IDR picture (H.264) or an IRAP picture (HEVC): the
       stream was cut in the middle, or it starts at a recovery point, as an open-GOP
       stream can. Encode it again, or cut it at an IDR picture.
   * - ``recording '...' is layered HEVC, which is not played`` (or ``layered H.264``)
     - The stream has more than one layer or view, as spatial video has. Encode the view
       you want as a stream of its own.
   * - ``recording '...' has N frame(s) and '...' has M``
     - The two recordings of a pair differ in length. Make both from the same video, or
       stop both at the same frame with ``-frames:v``.
   * - ``cannot be decoded: its first frame gave no image, as in a stream with B-frames``
     - Encode again with ``-bf 0``.
   * - ``cannot be decoded:`` with another reason
     - The decoder does not take the video: 10-bit, interlaced, or a size or format the
       GPU does not decode. The reason is the decoder's. Encode again as
       `Make a recording`_ says.
   * - ``camera '...' is not served: the hardware video decoder cannot be started``
     - No usable GPU or decoder in the plugin's process; check ``CUDA_VISIBLE_DEVICES``
       and the driver. The plugin runs on and looks again every two seconds.
   * - ``camera '...' is not served: the hardware video decoder failed on the first frame``
     - The driver answered with a CUDA error, which the message names: most often a GPU
       without free memory or without a free decoder session. The plugin looks again
       every two seconds and serves the camera when the GPU has room. A video the GPU
       cannot decode at all can end here too, with an error that never goes away, such as
       ``CUDA_ERROR_NOT_SUPPORTED``: the plugin cannot tell the two apart. Check the video
       against `Make a recording`_.
   * - ``camera '...' stopped delivering frames: frame N of '...'``
     - The decoder refused that frame or gave no image for it, or the video changes its
       size there. The camera stops at that frame. Encode the recording again.
   * - ``... frame N of '...': the decoder gave the image of another frame`` (or
       ``Expected one decoded image per access unit``)
     - The stream stores frames in another order than they are shown: it has B-frames,
       and its first frame happened to decode. Encode again with ``-bf 0``.
   * - ``camera '...' fell more than 1 s behind its N fps``
     - Decoding takes longer than a frame period, or the plugin's process was stopped for a
       while. The schedule starts again from that moment. Lower ``fps``, or use a smaller
       video.
   * - ``its recording has played to the end; with loop=off that ends the camera``
     - Nothing: this is how a camera with ``loop: off`` ends.

What is wrong with the configuration as written stops the plugin when it starts: an option
it does not know, a recording that is missing or that it does not play, a pair of different
lengths, a recording whose first frame the decoder does not take. Only a decoder that cannot
be started leaves a camera out, with the reason in the log.

Reference
---------

Every detail, measurements and the tests are in
:code-file:`src/plugins/camera_replay/README.md`, and the plugin's rules in
:code-file:`src/plugins/camera_replay/AGENTS.md`.
