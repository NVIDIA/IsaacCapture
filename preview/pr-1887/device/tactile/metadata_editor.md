<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

<a id="tactile-metadata-editor"></a>

# Tactile Metadata Editor

Use the editor to place taxels on a glove model, bind them to OpenXR hand joints,
and check how they move before publishing a `TactileMetadata` layout. You can
edit a layout offline and use live hand poses and forces to check it with hardware.

<a id="launch-the-editor"></a>

## Launch the editor

Activate a Python 3.11 or newer environment. From the Isaac Capture checkout,
run the following commands.

```bash
cd scripts/tactile_metadata
python -m pip install -r ../../src/core/python/requirements-ui.txt
python -m tactile_metadata_editor.cli
```

Open the HTTP URL that Viser prints in the terminal. The default port is
`8080`. Use `--port` to request a different port. If the requested port is
in use, Viser tries the next port.

Use `--metadata` to open an existing layout and `--urdf` to load a model
on startup. `--side left` or `--side right` sets the initial **Hand Side**
for new layouts and live tracking.

<a id="create-and-bind-a-layout"></a>

## Create and bind a layout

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

<a id="edit-segment-bind-poses"></a>

### Edit segment bind poses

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

<a id="add-a-missing-segment"></a>

### Add a missing segment

Each joint name must be unique. If the joint already appears in **All
Segments**, edit its existing cube. Otherwise, open **Segments** → **Add
Segment**, choose the joint under **Name**, and place it in either of two ways.

* Enter the XYZ **Position** in meters and select **Add with Input**.
* With a model loaded, select **Add to URDF Surface** and click the mesh
  in the viewport. A click that misses the mesh cancels placement.

Both methods select the new segment with zero rotation in the scene.
The surface click supplies only a position. Use **Selected Object** to
move the cube to the joint pivot and set its calibrated orientation.

<a id="place-and-bind-taxels"></a>

### Place and bind taxels

In **Taxels** → **Add Taxels**, set the grid dimensions. Enter **Center
Position** and **Rotation** directly or capture a starting pose. Capturing
a pose leaves the binding fields unchanged.

* **Capture Segment Pose** copies the position and orientation of the cube
  you click. A finger joint’s local +Z typically runs along the bone. Move
  the grid center to the sensing surface and adjust **Rotation** so the
  taxels’ local +Z points outward, perpendicular to the surface.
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
* **Bind in the 3D viewport.** Leave the **Segment** fields at `None` and
  select **Add Taxels**, then **Start Binding to Segments**. The new grid
  is already selected. To bind a different set, click a taxel and Shift-click
  others. Choose **Select Segments** and click one to four cubes, holding
  Shift to add each additional cube. **Complete** replaces the selected
  taxels’ existing bindings and weights. It assigns weight 1 to the segment
  with the lowest selected index and 0 to the others. Adjust the weights
  in **All Taxels**.

Each taxel’s weights must be nonnegative and sum to one. **Add Taxels**
appends the grid in row-major order. The final taxel order must match the
device’s force array.

<a id="edit-or-delete-taxels-in-the-3d-viewport"></a>

### Edit or delete taxels in the 3D viewport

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
  the device’s force array.

<a id="preview-the-bindings"></a>

## Preview the bindings

For an offline check, switch to **Preview** and select **Reset Values** under
**Static** to copy the current editing segment poses and URDF joint values to
the preview. Use the **Static** segment controls to move or rotate individual
segments and check that the taxels follow the intended joints.

To preview live data, use an environment with the Isaac Capture SDK, a
compatible OpenXR runtime and an available HMD system. Start the hand and
tactile streams, choose the matching **Hand Side**, enter the producer’s
**Tactile Collection ID**, and select **Connect Live**. Under **Binding Metadata
Source**, choose **Editor** to test the layout you are editing, or **Live** to
inspect the producer’s layout once its metadata arrives. Both options use the
same tracked hand poses. To compare an edited layout with live forces, match
the stream’s taxel count and order.

Select **Disconnect Live** before returning to manual preview controls.
If **Live** was selected, the preview continues to use the last metadata
received from the producer. To preview your own bindings again, select
**Editor** under **Binding Metadata Source**.

![An operator touches a finger on a physical tactile hand beside the editor's
live preview, which shows the hand skeleton and rows of taxels.](../../_images/tactile-metadata-editor.jpg)

Live preview uses the selected bindings to place taxels on the tracked hand.

<a id="save-the-layout"></a>

## Save the layout

**Save** writes only the **Edit** layout. To keep changes made in
**Preview**, apply them to **Edit** before saving.

* **Apply Segments** replaces the segment list and bind poses with the
  current preview segments.
* **Apply Taxels** replaces the taxels using their preview poses and the
  bindings from the selected metadata source.
* **Apply ALL** replaces both segments and taxels together. It also copies
  the preview URDF joint values into **Edit** for the current session only.

Enter an output JSON path in **Metadata Path** and select **Save**. If the
layout includes `WRIST`, it must coincide with Segments Alignment in the
viewport, so that its saved bind pose is identity. Use **Segments Alignment**
to move the whole layout.

If the editor reports errors, select **Cancel** and check **Info** in
**Edit** mode. **Continue** saves an invalid draft. Resolve all errors and
check the layout against the [tactile data contract](index.md) before
publishing.

The saved JSON contains the schema fields, including
wrist-relative bind poses, ordered taxels, indices and weights. URDF paths,
alignments, and preview settings only last for the current session and will
not carry over to future sessions.

Serialize the saved JSON to a `TactileMetadata` FlatBuffer and publish it on
the companion metadata collection described in [Tactile devices](index.md). For more information,
see the [editor README](https://github.com/NVIDIA/IsaacCapture/blob/main/scripts/tactile_metadata/README.md).
