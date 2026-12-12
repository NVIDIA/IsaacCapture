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
   python -m pip install 'viser>=1.1.1' 'numpy>=1.23.0' yourdfpy trimesh rtree
   python -m tactile_metadata_editor.cli

Open ``http://127.0.0.1:8080``. You can pass ``--port`` to change the port,
``--metadata`` to open an existing layout, and ``--urdf`` to load a model on
startup. ``--side left`` or ``--side right`` sets the initial **Hand Side**
for new layouts and live tracking. Changing the side leaves the loaded layout
as authored.

Create and bind a layout
------------------------

1. Under **General**, choose **Hand Side** and select **New** to start with
   neutral hand-joint poses for that side. To edit an existing layout, enter
   its JSON file in **Metadata Path** and select **Load**.
2. In **Edit** mode, open **URDF**, enter the model's path in **URDF Path**,
   and select **Load URDF**. Use **URDF Alignment** to line up the model with the
   skeleton. In **Segments**, use **All Segments** to adjust the joint bind
   poses to match the glove's calibrated bind configuration.
3. In **Taxels**, set the grid dimensions and pose. With a model loaded,
   select **Capture URDF Surface Pose** and click the surface to set the grid
   center and orient its local +Z along the mesh normal. Select **Add Taxels**
   to append the grid in row-major order. The final taxel order must match
   the device's force array.
4. Select **Start Binding to Segments**, select the taxels in the viewport,
   then select **Select Segments** and pick one to four joints. Hold Shift
   to select multiple taxels or joints. **Complete** assigns weight one to
   the selected joint with the lowest segment index and zero to the others.
   Use **All Taxels** to adjust weights. Each taxel's weights must be
   nonnegative and sum to one.

Check the layout against the glove and the :doc:`tactile data contract <index>`.
In the saved wrist frame, the ``WRIST`` bind pose must be identity if it is
included. Each taxel's local +Z must point outward and its local +X must match
the calibrated tangent. Verify both axes after capturing a mesh surface.

Preview the bindings
--------------------

For an offline check, switch to **Preview** and select **Reset Values** under
**Static** to copy the current editing segment poses and URDF joint values to
the preview. Use the **Static** segment controls to move or rotate individual
segments and check that the taxels follow the intended joints.

To preview live data, use an environment with the Isaac Capture SDK, a
compatible OpenXR runtime and an available HMD system. Start the hand and
tactile streams, choose the matching **Hand Side**, enter the producer's
**Tactile Collection ID**, and select **Connect Live**. Under **Binding Metadata
Source**, choose **Editor** to test the layout you are editing, or **Live** to
inspect the producer's layout once its metadata arrives. Both options use the
same tracked hand poses. To compare an edited layout with live forces, match
the stream's taxel count and order. Select **Disconnect Live** before returning
to manual preview controls.

.. figure:: /_static/tactile-metadata-editor.jpg
   :alt: An operator touches a finger on a physical tactile hand beside the editor's
         live preview, which shows the hand skeleton and rows of taxels.
   :width: 100%

   Live preview uses the selected bindings to place taxels on the tracked hand.

Save the layout
---------------

Enter an output JSON path in **Metadata Path** and select **Save**. If the
editor prompts you to save an invalid layout, select **Cancel** and check
**Info** in **Edit** mode for validation errors. Resolve them before saving
for publication. The saved JSON contains the schema fields, including
wrist-relative bind poses, ordered taxels, indices and weights. URDF paths,
alignments, and preview settings last for the current session.

Serialize the saved JSON to a ``TactileMetadata`` FlatBuffer and publish it on
the companion metadata collection described in :doc:`index`. For detailed
editor controls and file behavior, see the
:code-file:`editor README <scripts/tactile_metadata/README.md>`.
