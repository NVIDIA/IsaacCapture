.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Tactile Metadata Editor
=======================

Use the editor to bind ordered taxels to OpenXR hand joints or a SOMA hand
mesh. Both modes save the layout only. Live connections, selections and
preview frames last for the current session.

Launch the editor
-----------------

Activate an environment with the Isaac Capture SDK from this checkout.
Use Python 3.11 on Linux x86-64 for the prebuilt ImGui wheel. From the
repository root, install the shared dependencies once for both modes.

.. code-block:: bash

   cd scripts/tactile_metadata
   python -m pip install -r ../../src/core/python/requirements-ui.txt

Run ``python -m tactile_metadata_editor.cli`` to start with a SOMA mesh by default.
Add ``--hand-skeleton`` to start in hand-skeleton mode.

Open the HTTP URL that Viser prints in the terminal. The default port is
``8080``. Use ``--port`` to request a different port. If the requested port is
in use, Viser tries the next port.

In either mode, start the producer and its runtime before selecting
**Preview** → **Connect Live**. The receiver uses an explicit OpenXR
configuration if present. Otherwise it reads the running CloudXR service's
environment from ``~/.cloudxr/run/cloudxr.env`` by default. The editor
leaves the service running when you disconnect.

In **General**, choose **Binding Type** and **Hand Side**, then **New**.
Save current work first. **Load** detects the binding from the JSON fields
or a ``.tlay`` file. Both bindings share **Edit**, **Preview**, **Selected
Object**, the **URDF** reference and the paginated **Taxels** list.
In **All Taxels**, **Select** replaces the current selection and **Add to
Selection** extends it across pages. Use **Show Saved Binding Poses** to
compare with the last load or save.

SOMA mesh layouts
-----------------

Run ``python -m tactile_metadata_editor.cli --side right`` to create a
right-hand layout. SOMA-X fetches v0.3.1 into the Hugging Face cache on
first use. For a local installation, pass ``--soma-assets /path/to/assets``
or set ``SOMA_ASSETS``. The command-line directory takes precedence.

For offline use the directory must contain ``SOMAHand.npz``,
``SOMA_neutral.npz``, ``SOMA_template_rig.usda`` and
``SOMA_procedural_transforms.json`` from that release. The editor verifies
the mesh before displaying it. New layouts use MID. Saved layouts select
MID, LOW or XLO. The editor uses a hand scale of 1.12 for display and
fitting. A loaded URDF is a visual reference.

Use **Edit** → **SOMA** to select the version (v0.3.1) and LOD. The editor
transfers taxels between reference meshes and updates the displayed hand.
Switching back without editing restores the original bindings. The read-only
**Geometry SHA-256** identifies the same ``SOMAHand.npz`` for all three LODs.

The 26 gray OpenXR joint markers start in the default hand-skeleton pose.
They remain visible through the triangle faces and cannot be selected.
Use **Hand closure (%)** to move from fully open (0) to a fist (100).
**Edit** and **Preview** share the pose.

Author a grid or a single taxel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

#. In **Edit** → **Taxels**, choose **Add one taxel to SOMA Surface** and
   click the hand. **Width, height (mm)** under **Batch Add Taxels** sets
   the footprint size for single taxels and grids.
#. For a grid, select **Capture SOMA Surface Pose** and click the hand.
   Set the row and column counts and the grid dimensions in meters. Select
   **Add Taxels** to project all centers onto the connected surface in
   row-major order. A boundary, fold or projection over 10 mm rejects the
   operation as a whole. Reduce the area or capture another center.
#. Click a rectangle, then Shift-click or Shift-drag to extend the selection.
   **All Taxels** shows 25 channels per page.
   Click empty space to clear.
#. Drag the arrows in the 3D view to move the selection along the surface.
   A single taxel stops at the mesh edge. A group stops together when one
   taxel reaches a projection limit. Release to keep the displayed poses.
   Use **Move on SOMA Surface** to place one taxel on another patch.
   In **Selected Object**, rotate a group about its center or scale its spacing.
#. In **Surface Taxel** or **All Taxels**, drag the **Rotation (deg)** slider
   or type an angle from −180° to 180°. The angle sets the width axis relative
   to the triangle's first edge. The force frame turns with the rectangle.
   For a group, **Rotate tangents by (deg)** turns each taxel about its own
   surface normal from its initial direction. Width, height and rotation
   edits apply immediately and change only the edited field.
#. Keep the taxel order identical to the force stream. Enter **Metadata Path**
   and choose **Save** to write a JSON draft. Placing or moving a taxel
   updates its triangle index and barycentric coordinates.

Open a layout with ``--metadata right.json`` or ``--metadata right.tlay``.
After opening ``right.tlay``, **Save** writes ``right.json`` and leaves the
binary file unchanged. The open asset determines
the tracked hand. **Hand Side** selects the side for the next **New**.

Preview SOMA motion and import bindings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In **Preview**, set **Tactile Collection ID** and choose **Connect Live**
with a compatible OpenXR runtime and HMD. The shared optimizer uses ten
iterations per pose for static and live hands. Live tracking disables both
sliders and updates the joint markers and mesh from the same frame.
**Edit** and **Preview** share the last valid hand pose between frames and
after disconnection. Switching views or changing LOD preserves the joint poses.
When tracking expires or disconnects, move **Hand closure (%)** in either view
to set a new pose, or choose **Reset Values** in Preview to restore the previous
slider pose. A new valid fit resumes motion.

**Metadata Source** starts on **Editor**. Select **Live** once
the received layout passes validation and matches the open hand side and
LOD. You can start with an empty layout and select the matching LOD
under **Edit** → **SOMA**. Force colors require
matching ordered bindings and one force per taxel. Colors clear after
0.5 seconds without new force data or immediately on disconnection.

**Apply Taxels** copies reference bindings into **Edit**. **Apply URDF**
copies preview joint values. **Apply ALL** does both. Disconnecting
preserves the verified layout for review until the next connection.
Save the Edit layout to keep the bindings. Fitted hand poses
remain local to the session.

Create and bind a hand-skeleton layout
--------------------------------------

To open a hand-skeleton layout at startup, use ``--hand-skeleton --metadata glove.json``.
Use ``--urdf`` to load a model. Set the hand side with
``--side left`` or ``--side right``. Hand-skeleton JSON omits the side.

Under **General**, choose **Hand Side** and select **New** to create one
segment per OpenXR hand joint in a neutral pose. To edit an existing layout,
enter its JSON path in **Metadata Path** and select **Load**.

Changing **Hand Side** disconnects live tracking and clears the cached live
metadata. It does not mirror or otherwise change the current layout.

Switch to **Edit** mode. If you have a glove model, open **URDF**, enter
the **URDF Path**, and select **Load URDF**. Use **URDF Alignment** to line
up the model with the skeleton. **Segments Alignment** moves the skeleton
and all taxels together in the viewport. It preserves their wrist-relative
bind poses.

Edit segment bind poses
~~~~~~~~~~~~~~~~~~~~~~~

Each cube in the 3D viewport represents a segment. Adjust the segments to
match the joint positions and orientations used to calibrate the glove.

* **Edit one segment.** Click its cube and drag an axis arrow to move it
  along that local axis. In the **Selected Object** panel, enter an exact
  **Position** or use the **Rotation** sliders. You can also edit the same
  values under **Segments** → **All Segments**.
* **Edit a group.** Click one cube first, then Shift-click more cubes or
  Shift-drag a rectangle around them. The arrows now follow the scene axes
  and move the group together. In **Selected Object**, **Rotation** rotates
  the group about its center and **Scale** adjusts the spacing between
  segments. Click empty space to clear the selection.
* **Rename or remove segments.** Select one cube to change **Name** under
  **Segment Editor**, or select one or more cubes and choose **Delete**.
  Taxels refer to joints by name. Rebind any taxels that still reference a
  missing joint.

Add a missing segment
~~~~~~~~~~~~~~~~~~~~~

Each joint name must be unique. If the joint already appears in **All
Segments**, edit its existing cube. Otherwise, open **Segments** → **Add
Segment**, choose the joint under **Name**, and place it in either of two ways.

* Enter the XYZ **Position** in meters and select **Add with Input**.
* With a model loaded, select **Add to URDF Surface** and click the mesh
  in the viewport. A click that misses the mesh cancels placement.

Both methods select the new segment with zero rotation in the scene.
The surface click supplies only a position. Use **Selected Object** to
move the cube to the joint pivot and set its calibrated orientation.

Place and bind taxels
~~~~~~~~~~~~~~~~~~~~~

To place one taxel, load a URDF, choose **Add one taxel to URDF Surface**
and click the mesh. The editor aligns +Z with the surface normal and copies
the **Binding** settings from **Batch Add Taxels**. If the fields are empty,
use **Start Binding to Segments** to bind the selected taxel.

For a grid, set the dimensions in **Taxels** → **Batch Add Taxels**.
Enter **Center Position** and **Rotation** directly or capture a starting
pose. Capturing a pose leaves the binding fields unchanged.

* **Capture Segment Pose** copies the position and orientation of the cube
  you click. A finger joint's local +Z typically runs along the bone. Move
  the grid center to the sensing surface and adjust **Rotation** so the
  taxels' local +Z points outward, perpendicular to the surface.
* **Capture URDF Surface Pose** sets the grid center at the point you click
  on the mesh and aligns local +Z with the mesh normal.

Check that +Z points outward and +X follows the calibrated tangent. The
editor cannot verify these directions against the physical glove.

Choose one of the following ways to bind the grid.

* **Bind when creating the grid.** Under **Binding**, set up to four
  **Segment** and **Weight** pairs. For a rigid attachment, select one
  segment with weight 1. Select **Add Taxels** to copy the same bindings
  and weights to every new taxel. Skip **Start Binding to Segments** to
  keep these weights.
* **Bind in the 3D viewport.** Leave the **Segment** fields at ``None`` and
  select **Add Taxels**, then **Start Binding to Segments**. The new grid
  is already selected. To bind a different set, click a taxel and Shift-click
  others. Choose **Select Segments** and click one to four cubes, holding
  Shift to add each additional cube. **Complete** replaces the selected
  taxels' existing bindings and weights. It assigns weight 1 to the segment
  with the lowest selected index and 0 to the others. Adjust the weights
  in **All Taxels**.

Each taxel's weights must be nonnegative and sum to one. **Add Taxels**
appends the grid in row-major order. The final taxel order must match the
device's force array.

Edit or delete taxels in the 3D viewport
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In **Edit** mode, click a taxel square in the viewport. Shift-click more
squares or Shift-drag a rectangle to add taxels to the selection. Click
empty space to clear it. Taxels in **Preview** mode cannot be selected.

* **Edit one taxel.** Drag an axis arrow to move the taxel along its local
  axis, or adjust **Position** and **Rotation** in **Selected Object**.
  With exactly one taxel selected, open **Taxel Editor** in that panel to
  change its segment bindings and weights.
* **Edit a group.** Drag an arrow to move all selected taxels along a scene
  axis. In **Selected Object**, use **Rotation** to rotate the group about
  its center or **Scale** to change the spacing between taxels.
* **Delete one or more taxels.** Check the selected taxel indices and
  **Count** in **Selected Object**, then click **Delete**. Later taxels
  shift to lower indices. Verify that the remaining count and order match
  the device's force array.

Preview the bindings
--------------------

For an offline check, switch to **Preview** and select **Reset Values** under
**Static** to copy the current editing segment poses and URDF joint values to
the preview. Use the **Static** segment controls to move or rotate individual
segments and check that the taxels follow the intended joints.
**Show Binding Poses** overlays the reference poses from the selected source.

To preview live data, use an environment with the Isaac Capture SDK, a
compatible OpenXR runtime and an available HMD system. Start the hand and
tactile streams, choose the matching **Hand Side**, enter the producer's
**Tactile Collection ID**, and select **Connect Live**. Under **Metadata Source**,
choose **Editor** to test the layout you are editing, or **Live** to
inspect the producer's layout once its metadata arrives. Both options use the
same tracked hand poses. To compare an edited layout with live forces, match
the stream's taxel count and order.

Select **Disconnect Live** before returning to manual preview controls.
If **Live** was selected, the preview continues to use the last metadata
received from the producer. To preview your own bindings again, select
**Editor** under **Metadata Source**.

.. figure:: /_static/tactile-metadata-editor.jpg
   :alt: An operator touches a finger on a physical tactile hand beside the editor's
         live preview, which shows the hand skeleton and rows of taxels.
   :width: 100%

   Live preview uses the selected bindings to place taxels on the tracked hand.

Save the layout
---------------

**Save** writes only the **Edit** layout. To keep changes made in
**Preview**, apply them to **Edit** before saving.

* **Apply Segments** replaces the segment list and bind poses with the
  current preview segments.
* **Apply Taxels** replaces the taxels using their preview poses and the
  bindings from the selected metadata source.
* **Apply ALL** replaces both segments and taxels together. It also copies
  the preview URDF joint values into **Edit** for the current session only.

Enter an output JSON path in **Metadata Path** and select **Save**. If the
layout includes ``WRIST``, it must coincide with Segments Alignment in the
viewport, so that its saved bind pose is identity. Use **Segments Alignment**
to move the whole layout.

If the editor reports errors, select **Cancel** and check **Info** in
**Edit** mode. **Continue** saves an invalid draft. Resolve all errors and
check the layout against the :doc:`tactile data contract <index>` before
publishing.

The saved JSON contains the schema fields, including
wrist-relative bind poses, ordered taxels, indices and weights. URDF paths,
alignments, and preview settings only last for the current session and will
not carry over to future sessions.

Serialize the saved JSON to a ``TactileMetadata`` FlatBuffer and publish it on
the companion metadata collection described in :doc:`index`. For more information,
see the :code-file:`editor README <scripts/tactile_metadata/README.md>`.
