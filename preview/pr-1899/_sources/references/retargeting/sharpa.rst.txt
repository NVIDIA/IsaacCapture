.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Retargeter: Manus to Sharpa
===========================

``SharpaHandRetargeter`` maps live poses from a `Manus glove
<https://www.manus-meta.com/>`_ or any other OpenXR hand-tracking source
to Sharpa finger joint angles.

At a glance
-----------

For two hands, ``SharpaBiManualRetargeter`` interleaves the left and right
angles in your target joint order.

An absent hand produces zeros. If any of the 21 joints the retargeter uses is
invalid, the frame zeros the output and clears the previous frame's solution
used to start the next solve.

.. _public-v2d-source-and-the-grounding-extra:

Installation
------------

Install the ``grounding`` extra for the inverse kinematics runtime.

.. code-block:: console

   $ pip install "isaaccapture[grounding]"

For an editable install, CMake fetches and stages the public Video to Data
(V2D) source automatically. No separate V2D wheel or authentication is needed.

.. code-block:: console

   $ pip install -e ".[grounding]"

Run the example
---------------

Install the bimanual demo from the repository root, in a venv set up as in
:ref:`step 4 of Build from source <build-from-source-install-package>`.
Include ``grounding`` in the extras that step installs.

.. code-block:: console

   $ uv pip install -e ./examples/retargeting

   # Synthetic curl animation (no headset, no GUI required):
   $ python -m isaaccapture_examples.retargeting.sharpa_hand_retargeter_demo --synthetic

   # Live bimanual from a connected Quest headset:
   $ python -m isaaccapture_examples.retargeting.sharpa_hand_retargeter_demo

   # Custom MJCFs (e.g. the mesh-bearing variants):
   $ python -m isaaccapture_examples.retargeting.sharpa_hand_retargeter_demo \
       --left-mjcf  /path/to/left_sharpawave.xml \
       --right-mjcf /path/to/right_sharpawave.xml

In the synthetic smoke test, a successful install animates a curl trajectory
and prints non-zero finger joint positions each frame.

.. rubric:: Setup and reference

.. _use-it-from-python:
.. _validate:
.. _ci:
.. _bumping-public-v2d:

The :code-file:`Sharpa hand guide <src/python/isaaccapture/retargeters/SharpaHandRetargeter.md>`
covers hand joint mapping, inverse kinematics, Python configuration, validation,
CI and updating the bundled V2D source.
The :code-file:`bimanual guide <src/python/isaaccapture/retargeters/SharpaBiManualRetargeter.md>`
explains how to combine two hand retargeters in the target joint order.

.. seealso::

   :doc:`/device/hand_tracking/manus` -- installing the Manus plugin so its tracking
   shows up on the OpenXR hand layer that this retargeter consumes.

   :doc:`index` -- the broader retargeting interface and pipeline-builder
   pattern.
