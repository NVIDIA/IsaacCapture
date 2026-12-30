<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Tactile Metadata Editor

Tactile Metadata Editor is a local Viser application for creating, editing, and
previewing glove tactile metadata. One editor supports hand-skeleton
[`TactileMetadata`](../../src/core/schema/fbs/tactile_metadata.fbs) and SOMA
[`TactileLayoutMetadata`](../../src/core/schema/fbs/tactile_layout_metadata.fbs).
Live connections only receive Isaac Capture data.

> [!WARNING]
> Save the Edit layout before using **New** or **Load**. Apply preview changes
> you want to keep before saving. Both formats omit the URDF path, alignment,
> joint values, selection, live settings and preview frames. Hand-skeleton JSON
> also omits the hand side. SOMA stores the side and asset reference. The
> local directory remains a launch setting.

## Set up and launch

Start in the repository root with the Isaac Capture SDK from this checkout.
Use Python 3.11 on Linux x86-64 for the prebuilt ImGui wheel. Install the
shared UI dependencies once for both editor modes.

```bash
cd scripts/tactile_metadata
python -m pip install -r ../../src/core/python/requirements-ui.txt
```

Choose one launch command.

```bash
# SOMA mesh (default)
python -m tactile_metadata_editor.cli

# Hand skeleton
python -m tactile_metadata_editor.cli --hand-skeleton
```

Open the URL printed by Viser (default [http://127.0.0.1:8080](http://127.0.0.1:8080)).
Add `--port 8090` to either command to request a different port.

For live data, start the producer and its OpenXR runtime before clicking
**Preview → Connect Live**. The editor can already be open. Unless you
configured OpenXR explicitly, the receiver checks the running CloudXR
service and reads its `cloudxr.env` from `~/.cloudxr/run` by default.
The editor never starts or stops CloudXR. If the service is unavailable,
start it and click **Connect Live** again.

Use `--metadata` to open a layout at startup. SOMA JSON and TLAY files use
the default mode. Hand-skeleton JSON requires `--hand-skeleton`. Both modes
accept `--side` and `--urdf`.

```bash
python -m tactile_metadata_editor.cli --metadata right.tlay
python -m tactile_metadata_editor.cli --hand-skeleton --metadata glove.json --side right --urdf glove.urdf
```

New documents default to the left hand. Paths beginning with `~` are expanded.
Live reception requires a compatible OpenXR runtime and an available HMD.
Editing and static preview work offline with local assets.

To try Live without a glove, run the [tactile feeder](../../examples/tactile/README.md#preview-in-the-editor)
with the same binding mode, hand side and collection ID. Choose **Preview → Connect Live**
and then **Metadata Source → Live**. The feeder defaults to the right hand.

## Shared editor controls

- **General → Binding Type** and **Hand Side** choose what **New** creates.
  The **Editing** label identifies the open document. **Load** detects the
  binding from the JSON fields or a `.tlay` file. A failed load preserves the
  open layout and its saved snapshot.
- **Edit** changes the reference layout. **Preview** displays a posed hand.
  **Show Saved Binding Poses** overlays the last load or save.
- Use **URDF** for an optional aligned visual reference in either mode. A
  SOMA layout binds to the hand mesh even when a URDF is visible.
- Click a taxel to select it. Shift-click or Shift-drag adds to the selection.
  Click empty space to clear it. In **All Taxels**, **Select** replaces the
  selection and **Add to Selection** extends it across pages. Each page
  shows 25 rows with global zero-based channel IDs.
  The order must match `TactileDataArray.taxel_forces`.

## SOMA mesh

On first use, SOMA-X downloads the [v0.3.1 assets](https://huggingface.co/nvidia/SOMA-X/tree/v0.3.1)
to the Hugging Face cache if needed. The editor verifies the files before
loading the hand mesh. New layouts use MID. Opening a saved layout selects
its MID, LOW or XLO mesh. The editor prepares the hand at scale 1.12 for
both display and fitting. The scale does not change the stored asset identity.

For an offline installation, pass `--soma-assets /path/to/assets` or set
`SOMA_ASSETS` before launching the editor. The command-line path takes
precedence. The directory must contain `SOMAHand.npz`, `SOMA_neutral.npz`,
`SOMA_template_rig.usda` and `SOMA_procedural_transforms.json` from v0.3.1.
Missing or invalid files in an explicit directory cause an error.

### Choose the mesh and hand pose

In **Edit → SOMA**, select **Version** (v0.3.1) and **LOD** (MID, LOW or XLO).
The mesh updates immediately. **Geometry SHA-256** identifies `SOMAHand.npz`.
All three LODs use the same file, so the read-only digest stays the same.
The editor transfers taxels between the open reference meshes. To avoid
switching fingers, it picks the nearest point within 10 mm whose normal
points into the same hemisphere and whose joint weights overlap by at least 25%.
At a shared edge or vertex it prefers the face with the closest normal.
If any taxel has no match, the editor keeps the old LOD. Switching back
without editing the layout restores the original bindings.

The 26 gray cubes show the OpenXR joints through the triangular surface.
They start in the same pose as a new hand skeleton and cannot be selected.
Use **Hand closure (%)** to move from an open hand (0) to a fist (100).
**Edit → SOMA** and **Preview** share the manual slider value. The editor
fits each slider pose from neutral in ten iterations. The pose stays local
to the session.

### Place and edit taxels

1. Open **Taxels**, choose **Add one taxel to SOMA Surface** and click the
   hand. **Width, height (mm)** under **Batch Add Taxels** sets the rectangle
   size for both single taxels and grids.
2. For a grid, choose **Capture SOMA Surface Pose** and click near the center
   of the patch. Capture only fills the grid pose. Set **Columns**, **Rows**
   and the area dimensions in meters, then choose **Add Taxels**. The default
   grid spans 16 mm per axis. The editor appends rows in row-major order.
3. Drag either tangent arrow on a single taxel to slide it along the skin.
   The rectangle and force axes turn with the surface. The taxel stops at
   mesh boundaries. When dragging a group, all taxels stop together as soon
   as one reaches a projection limit. Release to keep the displayed positions
   and orientations. To move to a different patch, choose **Move on SOMA
   Surface** and click the new location. The width axis turns with the
   surface normal.
   Use **Selected Object** for group transforms.
   **Rotation** turns a group about its center and **Scale** changes spacing
   without resizing rectangles. Grids and numeric group transforms require every
   center to project onto connected faces within 10 mm. A boundary or fold
   can prevent the whole operation.
4. In **Surface Taxel** or **All Taxels**, drag **Rotation (deg)** or type
   an angle from −180° to 180°. The rectangle and force frame rotate together
   around the surface normal. The angle is measured from the triangle's first
   edge to the taxel's +X axis. Width, height and rotation update immediately.
   For a group, each edited dimension applies to all selected taxels.
   **Rotate tangents by (deg)** turns each taxel from its initial direction. Changing
   5° to 15° gives a total rotation of 15°. **All Taxels** edits one row
   at a time. Moving a taxel on the skin
   updates the triangle and barycentric coordinates of each binding.
5. Enter **Metadata Path** and choose **Save**. The editor writes a JSON
   draft with the asset reference, hand side and ordered taxels. Each taxel
   stores its triangle index, barycentric coordinates, tangent coefficients
   and rectangle dimensions in meters.

You can open JSON or an existing `.tlay` file. Saving after opening
`right.tlay` writes `right.json` and leaves `right.tlay` unchanged.
An explicit conflicting `--side` is rejected.
Changing **Hand Side** in the UI sets the side for **New**. The open SOMA
asset determines which hand the editor tracks.

### Preview and import a live layout

1. Switch to **Preview**. Adjust **Hand closure (%)** or keep the Edit pose.
   **Reset Values** restores the Edit URDF values and releases a held hand pose.
2. For live fitting, set **Tactile Collection ID** and choose **Connect Live**.
   The editor runs ten optimization steps per accepted frame with the
   [shared hand fitter](../../src/python/soma_hand_fitting) included in this
   checkout. Live joints and the fitted mesh update together in both views.
   While tracking, both sliders are disabled. **Edit** and **Preview** share the
   last valid hand pose between frames, on tracking loss and after **Disconnect
   Live**. Switching views or changing LOD preserves the joint poses. When
   tracking expires or disconnects, move **Hand closure (%)** in either view
   to set a new pose, or choose **Reset Values** in Preview to restore the
   previous slider pose. A fresh fit resumes motion.
3. **Metadata Source → Editor** uses the open layout. **Live** becomes
   available when the received layout is valid and matches the open hand
   side and LOD. An empty document works at any LOD. Select the matching
   LOD under **Edit → SOMA**. Colors require matching
   ordered metadata, one force per channel and a fresh fit. Colors clear after
   0.5 seconds without a new force sample, even while the hand moves.
4. **Apply Taxels** copies the source's reference bindings into Edit.
   **Apply URDF** copies only joint values. **Apply ALL** does both.
   Fitted vertices never replace the bindings. Disconnecting clears force
   colors but keeps the verified layout available for inspection.
   Reconnecting clears the previous source. Switch to **Edit** to modify the
   layout, then choose **Save**.

## Hand-skeleton data and coordinates

The editor maintains one metadata document and file path. **Hand Side** selects
the default poses used by **New** and the hand stream used by **Connect Live**.
Changing it disconnects Live and clears received metadata without switching,
mirroring, or replacing the current document or its Saved and Preview datasets.
General uses a separate right-docked menu above the Editor/Preview menu. The
Selected Object panel is always present as a floating window on the left.
The **Mode** section uses bold, mutually exclusive **Edit** and **Preview**
checkbox labels; one mode is always selected.
Focused numeric fields preserve partial decimal input such as `1.` until the
next digit is entered or the field loses focus.

Three pose datasets are displayed:

- **Editing** contains editable segment and taxel binding poses plus Edit-mode
  URDF joint values.
- **Saved** is the last loaded or saved metadata snapshot. Enable **Show Saved
  Binding Poses** to render it at opacity 0.3.
- **Preview** contains current segment poses and Preview-mode URDF joint values.
  Preview taxel poses are derived from the selected binding metadata.

All UI values and scene interactions use visualization-space coordinates.
**Segments Alignment** maps metadata wrist coordinates into visualization space.
Loading applies that transform; saving applies its inverse. Changing the
alignment transforms the visible editor values without changing the underlying
metadata coordinates.

A three-axis indicator in the top-right shows visualization space relative to
the camera.

## Edit hand-skeleton metadata

The **Edit** mode contains three tabs.

### URDF

1. Enter an absolute **URDF Path** and select **Load URDF**.
2. Use **URDF Alignment** to translate, rotate, and scale the model.
3. Expand **URDF Joints** to adjust each movable joint.

URDF joints are direct sliders. Segment and Taxel lists start collapsed, and
their displayed indices start at 0.

URDF configuration is session-only and is not saved in tactile metadata. The
model renders at opacity 0.2.

### Segments

- Use **Segments Alignment** to align all metadata poses.
- Add a segment from a HandJoint and XYZ position, or select **Add to URDF
  Surface** and click the model.
- Segments are flat-shaded cubes with side length 0.004 m. Smooth color
  gradients and cast/received shadows are disabled.
- Expand **All Segments** to edit HandJoint, position, and XYZ rotation.

HandJoint values must be unique. Taxel bindings use HandJoint names internally,
so removing or renaming a referenced segment leaves the affected taxel field
invalid and outlined in red.

### Taxels

To place one taxel, load a URDF, choose **Add one taxel to URDF Surface**
and click the mesh. The taxel's +Z follows the surface normal. The editor
copies the current **Binding** settings from **Batch Add Taxels**. If no
segment is set, use **Start Binding to Segments** to bind the new taxel.

For a grid, open **Batch Add Taxels** and set Rows, Columns, Area Width,
Area Height, Center Position, and Rotation.
**Capture URDF Surface Pose** copies a clicked surface position and orientation
into those fields without creating taxels. **Capture Segment Pose** copies the
pose of a clicked Editing segment. A finger joint's +Z usually runs along the
bone. Move the grid to the sensing surface and adjust **Rotation** so +Z points
outward along the surface normal and +X follows the calibrated tangent.
Neither capture action changes the bindings.

To bind the whole grid at creation, set the **Segment** and **Weight** fields
under **Binding**. **Add Taxels** copies those values into every new taxel in
row-major order. Taxels are squares with side length
0.0015 m. A taxel with any validation error uses `ERROR_COLOR`;
`SELECTED_COLOR` overrides it while that taxel is selected.

To bind unassigned taxels or replace existing bindings in the viewport, follow
these steps.

1. Select **Start Binding to Segments** and select taxels in the scene.
2. Select **Select Segments** and choose one to four segments.
3. Select **Complete** to overwrite the selected taxels' bindings and weights.
   The segment with the lowest selected index receives weight 1 and the others
   receive weight 0.

At most one binding-step button is enabled at a time.

Expand **All Taxels** to edit 25 rows at a time. Page status shows the visible
global Taxel range. Use **Jump to page**, **Last Page** (previous page), or
**Next Page** from the controls above or below the rows. The unlabeled input and
Jump button share one line; Last/Next share the following line. Each visible row
contains pose, four segment slots, and four weights. `None` is an editor-only
inactive slot with weight zero. Selecting the first active segment sets its
weight to one; later segment selections start at zero. Editing a weight changes
only that slot. Page changes reuse the same 25 row controls instead of rebuilding
the menu. Validation reports rows whose weights do not sum to one.

## Hand-skeleton scene selection

- Click an object to select it.
- Shift-click adds objects of the same type.
- Shift-drag selects a screen rectangle and temporarily disables camera dragging.
- A selection cannot contain both segments and taxels. If an initial rectangle
  contains both, taxels take priority.
- Clicking empty scene space clears the selection.

Selected objects keep `SELECTED_COLOR`. Related objects use the separate
`SIDE_HIGHLIGHT_COLOR`: selecting segments highlights taxels with positive
weights to those HandJoints, while selecting taxels highlights their
positive-weight segments. Zero-weight slots are ignored.

The **Selected Object** panel edits position and rotation, deletes selected
objects, and scales multi-selection positions about their center. Edit mode
changes Editing data; Preview mode changes Preview segments. Preview taxels are
derived and cannot be selected. With no selection, the panel remains visible,
shows Type `None` and Count `0`, and disables its input fields.
Exactly one selected Segment reveals its HandJoint editor; exactly one selected
Taxel reveals its four Segment/Weight binding slots. These editors reuse one
control set rather than creating controls for every Taxel.

The selected-object 3-axis control supports axis-only translation. Dragging an
axis moves every selected object by the same delta. Single selections use the
object orientation; multi-selections use visualization-space axes. Rotation,
plane-translation, and scale handles are disabled.

Action and validation errors appear in the fixed **Info** area at the bottom of
the 3D viewport. It cannot be moved.

## Save and load hand-skeleton layouts

Enter **Metadata Path**, then use **Load** or **Save**. Saving validates the
current document. If present, the `WRIST` bind pose must be identity in the
saved wrist frame. Its viewport pose must therefore match **Segments Alignment**.
Check **Info** in **Edit** mode for errors. **Continue** saves an invalid draft.

**New** resets the document and initializes all OpenXR HandJoint segments in the
neutral pose for **Hand Side**. The left-hand defaults are mirrored before
conversion to visualization space.

The JSON contains only schema fields:

- `geometry_mapping_type` and `geometry_mapping`
- `segment_source_type` and `segment_source`

Editor HandJoint references are converted to `taxel_segment_indices` when
saving and restored when loading. Pose orientations are XYZW quaternions, and
taxel array order is the tactile force order. URDF paths, alignments, joint
values, selections, and live settings are not persisted.

## Hand-skeleton preview and live data

Use **Reset Values** to restore Preview segment poses and URDF joint values from
Editing. **Show Binding Poses** overlays the reference poses from the
selected source. Choose one option under **Metadata Source**:

- **Editor** uses the current editor bindings and is selected by default.
- **Live** is disabled until metadata is received from the tactile stream.

The Preview Static section lists Segments before URDF Joints.

Preview provides four independent apply operations:

- **Apply Segments** replaces HandJoint/segment poses.
- **Apply Taxels** replaces Editing taxels with the derived Preview taxels;
  invalid rows retain their original binding poses.
- **Apply URDF** replaces URDF joint values.
- **Apply ALL** applies Segments and URDF plus the same taxels used by Apply
  Taxels.

Each Preview taxel is evaluated independently. Invalid rows are reported and
omitted from the scene while valid taxels continue to render. Live force rows
remain matched by their original taxel indices. Invalid taxels are reported in
Info. Apply Taxels and Apply ALL preserve all source rows in their original
order to match the forces; no Apply button is disabled.

For live reception:

1. Set **Tactile Collection ID**.
2. Optionally enable **Use JointState to Drive URDF**, set its collection ID,
   and provide mappings:

   ```json
   {"source_joint": ["urdf_joint", 1.0, 0.0]}
   ```

3. Select **Connect Live**.

HandPose replaces Preview segments with only its valid joints, retained in
HandJoint order, and is the sole source of Live Preview segment identities and
poses. Invalid joints are absent. If the hand is missing or WRIST is invalid,
Preview retains the last valid skeleton, which can still be applied to Editing,
and the status displays **Data Invalid** until a valid hand arrives. Selected
binding metadata affects only taxel deformation; it never seeds Preview
segments. Enabled JointState mappings update Preview URDF joints. Live frames
overwrite manual Static values while connected.
Tactile force magnitude maps from blue at 0 N to red at 30 N, with values above
30 N clamped. Missing or inactive force data uses the default taxel color.

## Verify changes

From `scripts/tactile_metadata`, run the checks below. Set `SOMA_ASSETS` to
a local v0.3.1 directory to include real-model tests. These tests skip
without the variable to avoid network access during testing.

```bash
ruff format --check tactile_metadata_editor
ruff check tactile_metadata_editor
python -m compileall -q tactile_metadata_editor
python -m pytest -q
```
