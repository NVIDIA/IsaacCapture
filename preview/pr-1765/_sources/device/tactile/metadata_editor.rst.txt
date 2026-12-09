.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Tactile Metadata Editor
=======================

Use the editor to place taxels on a glove model, bind them to OpenXR hand joints,
and check how they move before publishing a ``TactileMetadata`` layout. You can
edit a layout offline and use live hand poses and forces to check it on hardware.

Launch the editor
-----------------

Activate a Python 3.11 or newer environment. From the Isaac Capture checkout,
run the following commands.

.. code-block:: bash

   cd scripts/tactile_metadata
   python -m pip install -r ../../src/core/python/requirements-ui.txt
   python -m tactile_metadata_editor.cli

Open ``http://127.0.0.1:8080``. You can pass ``--port`` to change the port,
``--metadata`` to open an existing layout, ``--side left`` or ``--side right``
to select the hand, and ``--urdf`` to load a model on startup.

Create and bind a layout
------------------------

1. Under **General**, choose **Hand Side** and select **New** to start with
   neutral hand-joint poses for that side. To edit an existing layout, enter
   its JSON file in **Metadata Path** and select **Load**.
2. In **Edit**, use the **URDF** tab to load a model and **URDF Alignment** to
   line it up with the hand. In **Segments**, use **All Segments** to adjust
   each joint's bind position and rotation.
3. In **Taxels**, set the grid dimensions and pose and select **Add Taxels**.
   With a model loaded, **Capture URDF Surface Pose** can set the grid pose
   by clicking the surface. Create taxels in the order the device will
   publish its force vectors.
4. Select **Start Binding to Segments**, select the taxels in the viewport,
   then select **Select Segments** and pick up to four joints. Select
   **Complete** and adjust the weights in **All Taxels** as needed. Each
   taxel's weights must sum to one.

Check the taxel locations and orientations against the glove. In the
:doc:`tactile data contract <index>`, each taxel's local +Z is the outward
normal and +X is the calibrated tangent.

Preview the bindings
--------------------

Switch to **Preview** and use the controls under **Static** to move hand
segments. Check that the taxels follow the intended joints as the hand bends.
**Reset Values** restores the preview from the current editing poses.

To preview live data, use an environment with the Isaac Capture SDK, a
compatible OpenXR runtime and an available HMD system. Start the hand and
tactile streams, choose the matching **Hand Side**, enter the producer's
**Tactile Collection ID**, and select **Connect Live**. Under **Binding Metadata
Source**, choose **Editor** to test the layout you are editing, or **Live** to
inspect the producer's layout once its metadata arrives.

.. figure:: /_static/tactile-metadata-editor.jpg
   :alt: An operator touches a finger on a physical tactile hand beside the editor's
         live preview, which shows the hand skeleton and rows of taxels.
   :width: 100%

   Live preview places each taxel on the tracked hand using the selected bindings.

Save the layout
---------------

Enter an output JSON path in **Metadata Path** and select **Save**. Resolve
validation errors in **Info** before using the layout in a producer. The saved
JSON contains the schema fields, including wrist-relative bind poses, ordered
taxels, indices and weights. URDF paths, alignments, and preview settings last
for the current session.

Use the saved layout to serialize the ``TactileMetadata`` table in your
producer. Publish it on the companion metadata collection described in
:doc:`index`. For detailed editor controls and file behavior, see the
:code-file:`editor README <scripts/tactile_metadata/README.md>`.
