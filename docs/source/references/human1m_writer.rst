.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Human-1M shard writer
=====================

.. toctree::
   :maxdepth: 1
   :hidden:

   Recording guide <human1m_user_guide>
   Validation <human1m_validation>

``data_quality_toolkit.human1m`` writes Human-1M v1.7.1 shards on LeRobot v3.0. The application encodes each
camera's MP4 at a path the writer reserves and submits observations frame by frame. The writer builds the
Parquet tables, verifies the closed videos against the observations and publishes the shard with an atomic
rename. Install the optional dependencies with ``uv sync --extra human1m`` in ``data_quality_toolkit``. ``ffprobe`` must be on ``PATH``: without it every video is reported as ``video.interval`` and the shard is not published.

Call sequence
-------------

#. :func:`~data_quality_toolkit.human1m.writer.begin_shard` reserves the destination.
#. :meth:`~data_quality_toolkit.human1m.writer.ShardWriter.begin_episode` opens one take.
#. For each camera, :meth:`~data_quality_toolkit.human1m.writer.EpisodeWriter.reserve_video_path`,
   encode and close the MP4 at the returned path, then
   :meth:`~data_quality_toolkit.human1m.writer.EpisodeWriter.submit_video_file`.
#. For each observation, :meth:`~data_quality_toolkit.human1m.writer.EpisodeWriter.begin_frame`,
   :meth:`~data_quality_toolkit.human1m.writer.FrameWriter.write` for every field, then
   :meth:`~data_quality_toolkit.human1m.writer.FrameWriter.end`.
#. :meth:`~data_quality_toolkit.human1m.writer.EpisodeWriter.end_episode`, then
   :meth:`~data_quality_toolkit.human1m.writer.ShardWriter.end_shard`. Use
   :meth:`~data_quality_toolkit.human1m.writer.ShardWriter.discard` to abandon an unpublished shard.

Every call returns immediately, except that ``discard`` waits and ``end_shard`` waits unless ``on_complete`` is
given. :meth:`~data_quality_toolkit.human1m.writer.FrameWriter.end`, ``end_episode`` and ``end_shard`` accept
``wait_for_validation=True`` to wait until their checks have run and every finding raised so far was
delivered. ``end_shard(on_complete=callback)`` does not wait: it closes admission, returns at
once and calls ``callback`` once on a background thread after the shard is published or failed and every
finding has been delivered. Validation callbacks run on a writer-owned thread, never on the capture thread. A full observation buffer raises ``BlockingIOError`` from
``begin_frame`` and consumes nothing.

Invalid API configuration, arguments or call order raise
:class:`~data_quality_toolkit.human1m.writer.UsageError`; recording-data and health validation reports
:class:`~data_quality_toolkit.human1m.types.ValidationFinding` values to the callback, and the return value of
each call reports the immediate checks. A call that refuses its data consumes nothing and returns ``False``
(``None`` where it returns a handle), ``publication_blocked`` findings stop the shard from being published, and
``continues`` findings are advisories. See :doc:`human1m_validation` for which cases raise and which report.

Reference
---------

.. autofunction:: data_quality_toolkit.human1m.writer.begin_shard

.. autoclass:: data_quality_toolkit.human1m.writer.ShardWriter
   :members: begin_episode, end_shard, discard

.. autoclass:: data_quality_toolkit.human1m.writer.EpisodeWriter
   :members: reserve_video_path, submit_video_file, write_subtask, begin_frame, end_episode

.. autoclass:: data_quality_toolkit.human1m.writer.FrameWriter
   :members: write, end, discard

.. autoclass:: data_quality_toolkit.human1m.types.ShardConfig

.. autoclass:: data_quality_toolkit.human1m.types.Measured

.. autoclass:: data_quality_toolkit.human1m.types.Interpolated

.. autoclass:: data_quality_toolkit.human1m.types.ClockSegment

.. autoclass:: data_quality_toolkit.human1m.types.VideoTiming

.. autoclass:: data_quality_toolkit.human1m.writer.validator.CapturePolicy
   :no-index:

.. autoclass:: data_quality_toolkit.human1m.types.ValidationFinding

.. autoexception:: data_quality_toolkit.human1m.writer.WriterError

.. autoexception:: data_quality_toolkit.human1m.writer.UsageError
