<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Tactile Metadata Editor

Tactile Metadata Editor is a local Viser application for creating, editing, and
previewing glove tactile metadata. It supports hand-skeleton
[`TactileMetadata`](../../src/core/schema/fbs/tactile_metadata.fbs) with an optional
URDF and SOMA [`TactileLayoutMetadata`](../../src/core/schema/fbs/tactile_layout_metadata.fbs).
All edits remain local; live connections only receive Isaac Capture data.

> [!WARNING]
> Both modes save only the layout. Selections, live connection settings and
> preview frames are session-only. Hand-skeleton JSON also omits the hand side,
> URDF path, alignments and joint values. SOMA JSON and TLAY retain the hand
> side, asset reference, ordered bindings and rectangle sizes. The local asset
> directory is a launch setting.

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
# Hand skeleton
python -m tactile_metadata_editor.cli

# SOMA mesh
python -m tactile_metadata_editor.cli --soma --side right
```

Open the URL printed by Viser (default [http://127.0.0.1:8080](http://127.0.0.1:8080)).
Add `--port 8090` to either command to request a different port.

In hand-skeleton mode, metadata, side, and URDF inputs are optional.

```bash
python -m tactile_metadata_editor.cli \
  --metadata <path-to-metadata-json> \
  --side <left/right> \
  --urdf <path-to-urdf>
```

`--side` defaults to `left` and initializes **Hand Side**. Paths beginning with
`~` are expanded.

Live reception in either mode requires a compatible OpenXR runtime and an
available HMD system.

## SOMA mesh

On first use, SOMA-X downloads the [v0.3.1 assets](https://huggingface.co/nvidia/SOMA-X/tree/v0.3.1)
to the Hugging Face cache if needed. The editor verifies the files before
loading the MID hand mesh.

For an offline installation, pass `--soma-assets /path/to/assets` or set
`SOMA_ASSETS` before launching with `--soma`. The command-line path takes
precedence. The directory must contain `SOMAHand.npz`, `SOMA_neutral.npz`,
`SOMA_template_rig.usda` and `SOMA_procedural_transforms.json` from v0.3.1.
Missing or invalid files in an explicit directory cause an error.

1. Click the reference hand to add taxels in device force order. Use **Surface
   click** to move or select a taxel. **Channel** is zero-based. Reordering
   moves the binding and rectangle together.
2. Set width and height in millimeters and rotate the local X axis from the
   triangle's first edge. **Apply size and rotation** stores dimensions in
   meters and the tangent shared by the rectangle and force frame.
3. Enter a local path and choose **Save JSON** for a draft or **Export TLAY**
   for validated plugin metadata. The button determines the filename extension.
4. Set **Tactile collection** and choose **Connect Live**. Hand fitting starts
   automatically. Force colors require the same ordered layout and one force
   per taxel. After half a second without a new force sample, the colors clear
   even if the hand keeps moving. Tracking loss or a stale fit restores the
   reference hand. Disconnect to resume editing.

Reopen either format using the saved hand side. An explicit conflicting
`--side` is rejected. Run one command at a time.

```bash
python -m tactile_metadata_editor.cli --soma --metadata right.json
python -m tactile_metadata_editor.cli --metadata right.tlay
```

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

## Edit metadata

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

Set Rows, Columns, Area Width, Area Height, Center Position, and Rotation.
**Capture URDF Surface Pose** copies a clicked surface position and orientation
into those fields without creating taxels. **Capture Segment Pose** copies the
pose of a clicked Editing segment. A finger joint's +Z usually runs along the
bone. Move the grid to the sensing surface and adjust **Rotation** so +Z points
outward along the surface normal and +X follows the calibrated tangent.
Neither capture action changes the bindings.

To bind the whole grid at creation, set the **Segment** and **Weight** fields
under **Binding**. **Add Taxels** copies those values into every new taxel in
row-major order. Taxels are squares with side length
0.002 m. A taxel with any validation error uses `ERROR_COLOR`;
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

## Scene selection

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

Binary export is available only for SOMA layouts.

## Hand-skeleton preview and live data

Use **Reset Values** to restore Preview segment poses and URDF joint values from
Editing.
Choose the mutually exclusive checkbox in **Binding Metadata Source**:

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
