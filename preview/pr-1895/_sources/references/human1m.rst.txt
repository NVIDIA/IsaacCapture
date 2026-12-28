.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Human-1M
========

Human-1M is a shard format for egocentric human recordings: Human-1M v1.7.1 on LeRobot v3.0, with
observations in Parquet tables and one MP4 per camera. ``data_quality_toolkit.human1m`` writes and reads
shards, and ``egocap-to-human1m`` converts native EgoCap recordings into them.

The format itself is described on the `public Human-1M page
<https://nvidia-physicalai-human-1m-explorer.static.hf.space/index.html>`__.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Page
     - Use it to
   * - :doc:`Reader <human1m_reader>`
     - Open shards, list episodes and fields, and read observations with NumPy and Arrow.
   * - :doc:`Writer <human1m_writer>`
     - Record a shard from your own application: the recording guide, the API reference and
       :doc:`validation <human1m_validation>` of what you submit.
   * - :doc:`Converter <human1m_converter>`
     - Convert finalized native EgoCap takes to a Human-1M delivery.

.. toctree::
   :maxdepth: 1
   :hidden:

   Reader <human1m_reader>
   Writer <human1m_writer>
   Converter <human1m_converter>
