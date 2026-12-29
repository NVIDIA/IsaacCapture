.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Human-1M reader
===============

.. include:: ../../../data_quality_toolkit/human1m/reader/README.md
   :parser: myst_parser.sphinx_

Reference
---------

.. autofunction:: data_quality_toolkit.human1m.reader.open_shard

.. autofunction:: data_quality_toolkit.human1m.reader.discover_shards

.. autofunction:: data_quality_toolkit.human1m.reader.discover_episodes

.. autoclass:: data_quality_toolkit.human1m.reader.Shard
   :members:

.. autoclass:: data_quality_toolkit.human1m.reader.Episode
   :members:

.. autoclass:: data_quality_toolkit.human1m.reader.EpisodeRef

.. autoclass:: data_quality_toolkit.human1m.reader.Field

.. autoclass:: data_quality_toolkit.human1m.reader.VideoRef

.. autoexception:: data_quality_toolkit.human1m.reader.ReaderError
