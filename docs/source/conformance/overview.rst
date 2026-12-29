.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _cts-overview:

Test Conformance
================

For devices that provide hand or full-body poses. You record one scripted take, and a checker reads
the recording and tells you whether the data is correct.

What you need
-------------

.. list-table::
   :widths: 15 85

   * - **Plugin**
     - Built and installed, with your pull request open and the commit you test pushed to it. To
       test a headset's own tracking you need neither.
   * - **Hardware**
     - Your device, and an XR headset connected through CloudXR even when your device produces the
       data. A table and chair (hand), or clear space to raise both arms overhead, squat and march
       (full body). A second person at the screen helps.
   * - **System**
     - A Linux workstation that meets the :doc:`CloudXR requirements </references/requirements>`.
       Checking a take also works on macOS.
   * - **Software**
     - A source clone with Git LFS, built for Python 3.12; ``uv``, ``curl`` and ``unzip``.
       ``aplay`` for the spoken cues, which are optional.

.. _cts-setup:
.. _cts-setup-headset:

Set up
------

.. agent-prompt:: prepare this workstation for the conformance test

   Work in my Isaac Capture checkout and follow "Set up" in
   src/python/isaaccapture/cts/README.md.
   First ask me which suite I need: hand, full body or both. Then ask which device, so
   that you build its plugin too.
   Then check without changing anything. List what is ready, missing or the wrong
   version, and install and build what I approve.
   I will accept the CloudXR licence and connect the headset myself: tell me when, and
   never pass --accept-eula. Stop before recording.

To do it by hand, follow :code-file:`the same guide <src/python/isaaccapture/cts/README.md>`.

.. _cts-overview-suites:

Record a take
-------------

Pick the suite for the data your device provides. A device that provides both runs both.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Hand :bdg-warning:`Preview`
      :link: hand
      :link-type: doc

      Gloves, or a headset's own hand tracking. 11 gestures at a table, about 2 minutes.

   .. grid-item-card:: Full body
      :link: full_body
      :link-type: doc

      Mocap suits, or headset body tracking. 10 poses and motions, standing.

.. toctree::
   :hidden:
   :maxdepth: 1
   :titlesonly:

   hand
   full_body

.. raw:: html

   <script>
   (function () {
     var moved = {
       "verdicts": "submit.html#cts-overview-verdicts",
       "cts-overview-verdicts": "submit.html#cts-overview-verdicts",
       "what-the-checker-looks-at": "#cts-overview-suites",
       "how-it-works": "#cts-overview",
       "pick-your-suite": "#cts-overview-suites"
     };
     var section = window.location.hash.slice(1);
     if (Object.prototype.hasOwnProperty.call(moved, section)) {
       window.location.replace(moved[section]);
     }
   })();
   </script>
