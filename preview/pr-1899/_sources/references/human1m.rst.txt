.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Human-1M
========

Human-1M is a dataset format for egocentric human recordings: what a person sees and does, captured from
their point of view. A dataset is stored as one or more **shards**. A shard is a folder that holds a set of
episodes (one continuous recording each), with the observations (camera and hand poses, hand confidence and so
on) in Parquet tables and one MP4 video per camera. The layout is Human-1M v1.7.1 on LeRobot v3.0.

The ``data_quality_toolkit.human1m`` package writes shards from your own recording application and reads them
back. The format itself is described on the `Human-1M page
<https://nvidia-physicalai-human-1m-explorer.static.hf.space/index.html>`__.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Page
     - Use it to
   * - :doc:`Reader <human1m_reader>`
     - Open a shard, list its episodes and fields, and read observations with NumPy and Arrow.
   * - :doc:`Writer <human1m_writer>`
     - Record a shard from your own application: the recording guide, the API reference and
       :doc:`validation <human1m_validation>` of what you submit.

.. toctree::
   :maxdepth: 1
   :hidden:

   Reader <human1m_reader>
   Writer <human1m_writer>
