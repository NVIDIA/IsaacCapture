.. SPDX-FileCopyrightText: Copyright (c) 2026 Wuji Technology. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Retargeter: Wuji Glove to Wuji Hand
====================================

``WujiHandRetargeter`` maps hand tracking from any OpenXR
``XR_EXT_hand_tracking`` source to joint commands for a Wuji Hand or Wuji Hand 2.
It uses ``wuji_sdk`` for retargeting and does not require the Wuji glove plugin.

At a glance
-----------

The output contains 20 joint angles in firmware order and indicates whether
the input frame was valid. Invalid input resets the retargeting session.
The hardware demo holds the last valid command instead of forwarding the
invalid output.

Installation
------------

Install the Wuji retargeting extra:

.. code-block:: console

   $ pip install 'isaaccapture[wuji]'

Run the example
---------------

Install the example from the repository root, in a venv set up as in
:ref:`step 4 of Build from source <build-from-source-install-package>`, with
``wuji`` added to the extras that step installs:

.. code-block:: console

   $ uv pip install -e ./examples/retargeting

   # Device-free smoke test with a synthetic pose
   $ python -m isaaccapture_examples.retargeting.wuji_hand_retargeter_demo \
       --mode synthetic --model wuji_hand_2 --hand right

   # Replay MediaPipe-format keypoints
   $ python -m isaaccapture_examples.retargeting.wuji_hand_retargeter_demo \
       --mode replay --replay my_take.pkl --model wuji_hand_2 --hand right

   # Drive real hardware and let TeleopSession launch the Wuji glove plugin
   $ ./src/plugins/wuji_glove/install.sh
   $ python -m isaaccapture.cloudxr.service start --accept-eula
   $ source ~/.cloudxr/run/cloudxr.env
   $ python -m isaaccapture_examples.retargeting.wuji_hand_retargeter_demo \
       --mode drive --hand right --plugin-path build/src/plugins

Drive mode needs a running CloudXR runtime, an OpenXR hand-tracking source, and
a reachable Wuji hand. ``install.sh`` builds the glove plugin and stages its
``plugin.yaml`` under ``build/src/plugins``, where ``--plugin-path`` finds it;
see :doc:`/device/hand_tracking/wuji_glove`. The demo does not start CloudXR
itself, so load the service environment in the same shell.

In drive mode, omit ``--model`` to detect the connected model. A conflicting
model is an error. If the connected hand reports a different side from the
one selected with ``--hand``, the demo warns that motion will be mirrored.
Without ``--plugin-path``, the OpenXR hand source must already be running.

.. rubric:: Setup and reference

.. _use-it-from-python:
.. _validate:

The :code-file:`Wuji hand guide <src/python/isaaccapture/retargeters/WujiHandRetargeter.md>`
covers joint mapping, output order and validity, tracking loss, Python
configuration for each model and side, and validation with and without the SDK.

.. seealso::

   :doc:`/device/hand_tracking/wuji_glove` -- install and run the Wuji glove input plugin.

   :ref:`isaac-teleop-pipeline-builder` -- connect the hand source and retargeter
   into a complete pipeline.
