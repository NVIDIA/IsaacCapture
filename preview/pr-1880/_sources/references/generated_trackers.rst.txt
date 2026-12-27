.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Generated Tracker Code
======================

Use a schema-based tracker when its live implementation only moves a FlatBuffer between
a plugin and the host. Declare the tracker in a TOML manifest and Isaac Capture generates
the C++ and Python glue when you configure the build.

How it works
------------

Adding a tracker takes a FlatBuffer schema (``.fbs``) and roughly ten lines of TOML.
Add one entry to :code-file:`src/core/deviceio_trackers/trackers.toml`, giving only the
values that differ from :code-file:`src/core/deviceio_trackers/defaults.toml`.
Follow :ref:`Schema-based trackers (manifest) <schema-based-tracker-manifest>` for the steps.

The **How it works** section of the :code-file:`generator README <src/core/codegen/README.md>`
explains how the generator resolves defaults, fills templates and reruns when inputs change.

What each entry produces
------------------------

Configure the build before searching for or debugging a generated class. Its sources are in
the build tree. **What each entry produces** in the
:code-file:`generator README <src/core/codegen/README.md>` lists the files and explains how
trackers are registered and exposed to Python.

For each manifest entry, the public header on disk is
``deviceio_trackers/inc/deviceio_trackers/<header>.hpp`` under
``${CMAKE_BINARY_DIR}/generated/trackers/``. Source files include
``deviceio_trackers/<header>.hpp``.

``header`` defaults from ``name`` (``<name>_tracker``, or ``name`` when it already ends in
``_tracker``). Override it when the public ``#include`` stem must keep a historical path.

.. _tracker-metadata:

Trackers with metadata
----------------------

Use metadata for a description that stays the same across frames, such as a tactile glove's
taxel layout. The producer sends it at startup and periodically so late readers receive it.

The session keeps the first description and publishes and records data only while that
description is confirmed. If the metadata collection disappears, data from a restarted
producer waits until it sends the same description again.

Invalid or different metadata causes the session update to throw an error.
Replay publishes data only if the recording includes the metadata.

:code-file:`Trackers with metadata <src/core/codegen/tracker_metadata.md>` gives the tactile
manifest example, schema and Python binding requirements, and the rules for producers,
live readers and replay.

Generated today
---------------

The **Generated today** table in :code-file:`Tracker coverage <src/core/codegen/tracker_coverage.md>`
pairs manifest entries with their classes and gives examples of overrides.

Still hand-written
------------------

See **Still hand-written** in :code-file:`Tracker coverage <src/core/codegen/tracker_coverage.md>`
for the trackers that need custom implementations and why.

Future work
-----------

If a new tracker would make the templates hard to follow, leave it hand-written.
**Future work** in :code-file:`Tracker coverage <src/core/codegen/tracker_coverage.md>`
discusses multi-endpoint readers, vendor implementations, schema bindings and Python method names.
