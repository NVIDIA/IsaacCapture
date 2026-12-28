# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import html
import json
import logging
import math
import queue
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import trimesh
import viser
from trimesh import transformations as tf
from viser import _messages

from . import geometry as geo, sdk, storage
from .document import (
    Document,
    IDENTITY_POSE,
    JOINTS,
    MeshDocument,
    State,
    Taxel,
)

LOG = logging.getLogger("isaaccapture.tactile_metadata.editor")

SEGMENT_CUBE_SIDE_M = 0.004
TAXEL_SIDE_M = 0.0015
URDF_OPACITY = 0.2
SEGMENT_FLAT_SHADING = True
VISUALIZER_CAST_SHADOW = False
VISUALIZER_RECEIVE_SHADOW = False
SEGMENT_COLOR = (200, 120, 0)
TAXEL_COLOR = (200, 120, 0)
SELECTED_COLOR = (0, 255, 0)
SIDE_HIGHLIGHT_COLOR = (0, 180, 255)
INACTIVE_COLOR = (200, 200, 200)
ERROR_COLOR = (255, 0, 0)
FORCE_MIN_COLOR = (0, 0, 255)
FORCE_MAX_COLOR = (255, 0, 0)
FORCE_MAX_N = 30.0
SELECTION_GIZMO_SCALE_M = 0.01
SELECTION_GIZMO_LINE_WIDTH = 2.5
ACTIVE_DATASET_OPACITY = 1.0
BINDING_OVERLAY_OPACITY = 0.4
SAVED_BINDING_OPACITY = 0.3
TAXEL_PAGE_SIZE = 25
SKELETON = "Hand Skeleton"
SOMA = "SOMA Mesh"
PICK_LABELS = {
    "segment": "Add to URDF Surface",
    "taxel_pose": "Capture URDF Surface Pose",
    "segment_pose": "Capture Segment Pose",
    "mesh_add": "Add one taxel to SOMA Surface",
    "urdf_add": "Add one taxel to URDF Surface",
    "mesh_pose": "Capture SOMA Surface Pose",
    "mesh_move": "Move on SOMA Surface",
}


def force_colors(forces, count: int):
    array = np.asarray(forces, dtype=float) if forces is not None else None
    if array is not None and array.shape == (count, 3) and np.isfinite(array).all():
        fraction = np.clip(np.linalg.norm(array, axis=1) / FORCE_MAX_N, 0.0, 1.0)
        low, high = np.asarray(FORCE_MIN_COLOR), np.asarray(FORCE_MAX_COLOR)
        colors = (low + fraction[:, None] * (high - low)).astype(int)
        return list(map(tuple, colors.tolist()))
    return [TAXEL_COLOR] * count


class Editor:
    surface = preview = None
    CAMERA_POSITION = (0.3, 0.3, -0.4)
    CAMERA_LOOK_AT = (0.0, 0.08, 0.0)

    def __init__(self, state: State, args):
        self.state = state
        self.asset_root = getattr(args, "soma_assets", None)
        self.resolver = None
        if isinstance(self.document, MeshDocument):
            self.static_hand = self._resolve_hand(self.document, args.side)
            self.surface = self.static_hand.surface
            self.CAMERA_POSITION = (0.0, 0.08, 0.36)
        else:
            self.document.alignment = geo.pose(geo.VISUALIZATION_FROM_HAND)
        self.preview_document = self._preview_from(self.document)
        self.live_document: Document | MeshDocument | None = None
        self.live_metadata_key = ""
        self.receiver: sdk.Receiver | None = None
        self._live_active = False
        self.model: geo.Model | None = None
        self.urdf_alignment = geo.VISUALIZATION_FROM_URDF.copy()
        self.urdf_scale = 1.0
        self.scene_handles: dict[str, object] = {}
        self.edit_joint_folder = self.preview_joint_folder = None
        self.selection_folder = self.preview_segment_controls = None
        self.new_taxel_binding = Taxel()
        self.selected_kind, self.selected_rows = None, []
        self.binding_phase: str | None = None
        self.binding_taxels: list[int] = []
        self.binding_segments: list[int] = []
        self.pick_mode: str | None = None
        self.selection_gizmo_dragging = False
        self.selection_gizmo_last_position: np.ndarray | None = None
        self._drag_positions: dict[str, np.ndarray] = {}
        self.events: queue.SimpleQueue = queue.SimpleQueue()
        self.redraw = True
        self.server = viser.ViserServer(host="0.0.0.0", port=args.port)
        self.server.scene.set_up_direction("+y")
        self.server.initial_camera.position = self.CAMERA_POSITION
        self.server.initial_camera.look_at = self.CAMERA_LOOK_AT
        self.server.gui.configure_theme(control_width="medium", show_share_button=False)
        self.main_panel = self.server.gui.main_panel
        self.main_panel.dock_right()

        for script in ("editor_interactions.js", "viewport_axes.js"):
            source = Path(__file__).with_name(script).read_text()
            self.server._websock_server.queue_message(
                _messages.RunJavascriptMessage(source=source)
            )
        self._build_gui(
            self.surface.model.hand_side if self.surface else args.side or "left"
        )
        self._register_scene_events()
        self.selection_gizmo = self.server.scene.add_transform_controls(
            "/selection/translation",
            scale=SELECTION_GIZMO_SCALE_M,
            line_width=SELECTION_GIZMO_LINE_WIDTH,
            disable_sliders=True,
            disable_rotations=True,
            depth_test=False,
            visible=False,
        )
        self.selection_gizmo.on_update(self._selection_gizmo_event)
        self._sync_document()
        if self.state.path:
            self.info.value = "Metadata loaded."
        if args.urdf:
            self.urdf_path.value = str(Path(args.urdf).expanduser().resolve())
            self._load_urdf()

    @property
    def document(self) -> Document | MeshDocument:
        return self.state.document

    @staticmethod
    def _preview_from(document: Document | MeshDocument) -> Document | MeshDocument:
        preview = document.clone()
        preview.taxels = []
        return preview

    def _choices(self, labels, changed):
        widgets = []
        for i, label in enumerate(labels):
            widget = self.server.gui.add_checkbox(label, i == 0)
            self._watch(widget, partial(changed, label))
            widgets.append(widget)
        return widgets

    def _build_gui(self, hand_side: str) -> None:
        gui = self.server.gui
        self.general_panel = gui.add_panel()
        self.general_tab = self.general_panel.add_tab("General")
        with self.general_tab:
            self.binding_type = gui.add_dropdown(
                "Binding Type",
                (SKELETON, SOMA),
                initial_value=SOMA if self.surface else SKELETON,
            )
            self._watch(self.binding_type, self._binding_type_changed)
            self.hand_side = gui.add_dropdown(
                "Hand Side", ("left", "right"), initial_value=hand_side
            )
            self._watch(self.hand_side, self._hand_side_changed)
            self.metadata_path = gui.add_text("Metadata Path", "")
            self._action_button("New", self._new)
            self._action_button("Save", self._save)
            self._action_button("Load", self._load)
            self.export_button = self._action_button("Export TLAY", self._export_mesh)
            self.active_binding = gui.add_markdown("")
            with gui.add_folder("Mode"):
                self.mode_edit, self.mode_preview = self._choices(
                    ("Edit", "Preview"), self._set_mode
                )
            self._action_button("Reset Camera", self._reset_camera)
            self.show_saved = gui.add_checkbox("Show Saved Binding Poses", False)
            self._watch(self.show_saved, self._request_draw)
        self.general_panel.dock_above(self.main_panel)

        self.edit_tabs = gui.add_tab_group()
        self.urdf_tab = self.edit_tabs.add_tab("URDF")
        with self.urdf_tab:
            self.urdf_path = gui.add_text("URDF Path", "")
            self._action_button("Load URDF", self._load_urdf)
            with gui.add_folder("URDF Alignment"):
                self.urdf_position, self.urdf_rotation = self._alignment_widgets(
                    self._update_urdf_alignment
                )
                self.urdf_scale_widget = gui.add_number(
                    "Scale", 1.0, min=1e-6, step=0.01
                )
                self._watch(
                    self.urdf_scale_widget, lambda _: self._update_urdf_alignment()
                )
        self._build_binding_tabs()

        self.preview_panel = gui.add_folder("Preview", visible=False)
        with self.preview_panel:
            with gui.add_folder("Metadata Source"):
                self.binding_source_editor, self.binding_source_live = self._choices(
                    ("Editor", "Live"), self._set_binding_source
                )
            self.show_binding = gui.add_checkbox("Show Binding Poses", False)
            self.collection = gui.add_text("Tactile Collection ID", "tactile")
            self.apply_segments = self._action_button(
                "Apply Segments", self._apply_preview_segments
            )
            self._action_button("Apply Taxels", self._apply_preview_taxels)
            self._action_button("Apply URDF", self._apply_preview_urdf)
            self._action_button("Apply ALL", self._apply_preview_all)
            self.apply_note = gui.add_markdown("")
            self._watch(self.show_binding, self._request_draw)
            with gui.add_folder("Live"):
                self.live_status = gui.add_markdown("Current Status: Disconnected")
                self.joint_enabled = gui.add_checkbox(
                    "Use JointState to Drive URDF", False
                )
                self.joint_collection = gui.add_text(
                    "JointState Collection ID", "", disabled=True
                )
                self.joint_mapping = gui.add_text(
                    "Joint Mappings JSON", "{}", multiline=True, disabled=True
                )
                gui.add_markdown(
                    'Format: `{"source_joint": ["urdf_joint", scale, shift]}`; '
                    "`value = raw * scale + shift`."
                )
                self._watch(self.joint_enabled, self._joint_enabled)
                self.connect_button = self._action_button("Connect Live", self._connect)
                gui.add_markdown("Live input overrides values in the Static section.")
            self.static_folder = gui.add_folder("Static")
            with self.static_folder:
                self._action_button("Reset Values", self._restore_preview)
                self.static_note = gui.add_markdown(
                    "The following values affect Preview only."
                )
        self.info = gui.add_text("__Tactile Info", "")
        # A persistent warning must survive transient action messages in both views.
        self.live_warning = gui.add_text("__Tactile Warning", "", disabled=True)
        self.preview_error = self.info

        self.selection_panel = gui.add_panel()
        self.selection_tab = self.selection_panel.add_tab("Selected Object")
        self.selection_panel.float(x=10, y=140, width=320, height=520)

    def _build_binding_tabs(self):
        gui = self.server.gui
        self.new_taxel_binding_widgets = []
        self.taxel_page_container = None
        self.segment_row_folder = None
        self.segments_tab = self.edit_tabs.add_tab(
            "SOMA" if self.surface else "Segments"
        )
        with self.segments_tab:
            if self.surface:
                from isaaccapture.soma import SOMA_VERSION

                self.soma_version = gui.add_dropdown("Version", (SOMA_VERSION,))
                self.soma_lod = gui.add_dropdown("LOD", ("MID", "LOW", "XLO"))
                self.geometry_hash = gui.add_text(
                    "Geometry SHA-256", "", disabled=True, multiline=True
                )
                self._watch(self.soma_version, lambda _: self._change_soma_asset())
                self._watch(self.soma_lod, lambda _: self._change_soma_asset())
                self.edit_closure = self._closure_slider()
            else:
                self._build_segments()
        self.taxels_tab = self.edit_tabs.add_tab("Taxels")
        with self.taxels_tab:
            self.add_taxel_button = self._pick_button(
                "mesh_add" if self.surface else "urdf_add"
            )
            with gui.add_folder("Batch Add Taxels"):
                self.grid_columns = gui.add_number("Columns", 4, min=1, step=1)
                self.grid_rows = gui.add_number("Rows", 4, min=1, step=1)
                default_span = 0.016 if self.surface else 0.03
                self.grid_width = gui.add_number(
                    "Area Width (m)", default_span, min=0.0, step=0.001
                )
                self.grid_height = gui.add_number(
                    "Area Height (m)", default_span, min=0.0, step=0.001
                )
                self.grid_center = self._numbers(
                    "Center Position", (0.0, 0.0, 0.0), 0.001
                )
                self.grid_rotation = self._sliders("Rotation", (0.0, 0.0, 0.0))
                if self.surface:
                    self.grid_size = gui.add_vector2(
                        "Width, height (mm)", (4.0, 2.0), step=0.1
                    )
                    self.mesh_capture = self._pick_button("mesh_pose")
                else:
                    self._build_segment_binding()
                self._action_button("Add Taxels", self._add_taxels_input)
            if self.surface:
                self.mesh_move = self._pick_button("mesh_move")
            else:
                self._build_binding_steps()
            self.taxel_row_folder = gui.add_folder(
                "All Taxels", expand_by_default=False
            )

    def _build_segments(self):
        gui = self.server.gui
        with gui.add_folder("Segments Alignment"):
            self.segment_position, self.segment_rotation = self._alignment_widgets(
                self._update_segment_alignment
            )
        with gui.add_folder("Add Segment"):
            self.new_segment_joint = gui.add_dropdown("Name", tuple(JOINTS))
            self.new_segment_position = self._numbers(
                "Position", (0.0, 0.0, 0.0), 0.001
            )
            self._action_button("Add with Input", self._add_segment_input)
            self.segment_click_button = self._pick_button("segment")

    def _build_segment_binding(self):
        self.new_taxel_binding_widgets = self._binding_widgets(
            "add", self._set_new_taxel_segment, self._set_new_taxel_weight
        )
        self.taxel_capture_button = self._pick_button("taxel_pose")
        self.segment_capture_button = self._pick_button("segment_pose")

    def _build_binding_steps(self):
        gui = self.server.gui
        with gui.add_folder("Bind Taxels to Segments"):
            arrow = (
                '<div style="text-align:center;font-size:1.4em;line-height:1">↓</div>'
            )
            self.binding_start = self._action_button(
                "Start Binding to Segments", self._start_binding
            )
            gui.add_html(arrow)
            self.binding_next = self._action_button(
                "Select Segments", self._select_binding_segments, disabled=True
            )
            gui.add_html(arrow)
            self.binding_complete = self._action_button(
                "Complete", self._complete_binding, disabled=True
            )
            self.binding_info = gui.add_markdown("")

    def _alignment_widgets(self, update):
        positions = self._numbers("Position", np.zeros(3), 0.001)
        rotations = self._sliders("Rotation", np.zeros(3))
        for widget in (*positions, *rotations):
            self._watch(widget, lambda _: update())
        return positions, rotations

    def _numbers(self, prefix: str, values, step: float):
        return tuple(
            self.server.gui.add_number(f"{prefix} {axis}", float(value), step=step)
            for axis, value in zip("XYZ", values)
        )

    def _sliders(self, prefix: str, values):
        sliders = tuple(
            self.server.gui.add_slider(
                f"{prefix} {axis} (deg)", -180.0, 180.0, 1.0, float(value)
            )
            for axis, value in zip("XYZ", values)
        )
        # Viser otherwise limits typed angles to integers for sliders created at zero.
        for slider in sliders:
            slider.precision = max(slider.precision, 6)
        return sliders

    def _watch_rotation(self, widgets, callback) -> None:
        # Snapshot all three fields together. Decomposing the previous quaternion
        # between axis edits can switch Euler branches and change untouched axes.
        async def updated(event):
            if event.client is not None:
                angles = tuple(widget.value for widget in widgets)
                self.events.put(lambda: self._run_action(callback, angles))

        for widget in widgets:
            widget.on_update(updated)

    def _watch(self, widget, callback) -> None:
        async def updated(event):
            if event.client is not None:
                value = copy.deepcopy(event.target.value)
                self.events.put(lambda: self._run_action(callback, value))

        if isinstance(widget, viser.GuiButtonGroupHandle):
            widget.on_click(updated)
        else:
            widget.on_update(updated)

    def _button(self, widget, callback) -> None:
        async def clicked(_):
            self.events.put(lambda: self._run_action(callback))

        widget.on_click(clicked)

    def _action_button(self, label: str, callback, **options):
        button = self.server.gui.add_button(label, **options)
        self._button(button, callback)
        return button

    def _update_interruption_listener(self) -> None:
        if self.binding_phase is not None:
            allowed = (self.binding_start, self.binding_next, self.binding_complete)
        elif self.pick_mode is not None:
            allowed = (self._pick_buttons()[self.pick_mode],)
        else:
            allowed = ()
        # Viser shares this list for accepted clicks and value changes. Replace
        # it to preserve in-flight dispatches; prepend to queue interruption first.
        for widget in self.server.gui._gui_input_handle_from_uuid.values():
            callbacks = [
                callback
                for callback in widget._impl.update_cb
                if callback != self._procedure_interaction
            ]
            if allowed and all(widget is not button for button in allowed):
                callbacks.insert(0, self._procedure_interaction)
            widget._impl.update_cb = callbacks

    async def _procedure_interaction(self, event) -> None:
        if event.client is not None and not event.target.disabled:
            self.events.put(self._interrupt_procedure)

    def _interrupt_procedure(self) -> None:
        if self.binding_phase is not None:
            self._cancel_binding(report=True)
        elif self.pick_mode is not None:
            self._toggle_pick_mode(self.pick_mode)
        else:
            return
        self.redraw = True

    def _run_action(self, callback, value=None) -> None:
        self.info.value = ""
        try:
            callback() if value is None else callback(value)
        except Exception as exc:
            LOG.exception("Editor action failed")
            self.info.value = (
                f'<span style="color:#d32f2f">Error: {html.escape(str(exc))}</span>'
            )
        else:
            message = self.info.value
            if self.mode_value == "Preview":
                self._update_preview_error()
                errors = self.info.value
            elif self.surface:
                errors = ""
            else:
                issues = self.document.validate()
                self._sync_segment_validation_widgets(issues)
                errors = self._document_error_html(issues)
            if message and message != errors:
                self.info.value = f"{message}<br>{errors}" if errors else message
            elif errors:
                self.info.value = errors
        self.redraw = True

    def _request_draw(self, _) -> None:
        self.redraw = True

    @property
    def mode_value(self) -> str:
        return "Edit" if self.mode_edit.value else "Preview"

    @staticmethod
    def _choose_one(first, second, is_first, checked):
        selected, other = (first, second) if is_first else (second, first)
        if checked:
            other.value = False
        elif not other.value:
            selected.value = True
        return checked

    def _set_mode(self, mode: str, checked: bool) -> None:
        if not self._choose_one(
            self.mode_edit, self.mode_preview, mode == "Edit", checked
        ):
            return
        self.edit_tabs.visible = mode == "Edit"
        self.preview_panel.visible = mode == "Preview"
        self._set_pick_mode(None)
        self.selected_kind, self.selected_rows = None, []
        if self.surface and mode == "Edit":
            self._sync_taxel_page()
        self._cancel_binding()
        self._sync_selection()
        if mode == "Preview":
            self._update_preview_error()

    def _binding_type_changed(self, value):
        current = SOMA if self.surface else SKELETON
        if value != current:
            self.info.value = f"New will create a {value} document. The current {current} layout is unchanged."

    def _hand_side_changed(self, _: str) -> None:
        if self.surface:
            self.info.value = (
                "Hand Side applies to New. The open mesh keeps its saved side."
            )
            return
        self._reset_live_metadata()
        self._disconnect()

    def _reset_live_metadata(self) -> None:
        self.live_document, self.live_metadata_key = None, ""
        self.live_layout = None
        if self.surface:
            self.live_warning.value = ""
        self.binding_source_editor.value = True
        self.binding_source_live.value = False
        self.binding_source_live.disabled = True

    def _sync_document(self) -> None:
        self._reset_live_metadata()
        self._set_pick_mode(None)
        self.metadata_path.value = self.state.path
        self.taxel_page = 0
        self.binding_type.value = SOMA if self.surface else SKELETON
        self.export_button.visible = self.surface is not None
        self.show_binding.visible = self.surface is None
        self.apply_segments.visible = self.surface is None
        self.apply_note.content = (
            "Apply ALL copies reference bindings and URDF joints. Fitted poses are never saved."
            if self.surface
            else "Apply ALL fully overrides the editor's segments, taxels, bindings, and URDF joint values."
        )
        if self.surface:
            from .mesh_editing import Layout

            self.hand_side.value = self.surface.model.hand_side
            self.active_binding.content = (
                f"Editing **SOMA Mesh · {self.hand_side.value}**"
            )
            self._sync_soma_asset()
            self.saved_layout = (
                Layout(self.surface, self.state.saved) if self.state.saved else None
            )
        else:
            self.saved_layout = self.layout = self._lod_source = None
            self.selection_base = self.tangent_base = None
            self.active_binding.content = "Editing **Hand Skeleton**"
            self._show_pose(
                self.segment_position,
                self.segment_rotation,
                geo.matrix(self.document.alignment),
            )
        self._show_pose(self.urdf_position, self.urdf_rotation, self.urdf_alignment)
        self.urdf_scale_widget.value = self.urdf_scale
        self.selected_kind, self.selected_rows = None, []
        self._cancel_binding()
        self._rebuild_edit_lists()
        self._rebuild_joint_controls()
        self._rebuild_preview_segments()
        self.redraw = True

    @staticmethod
    def _set_values(widgets, values) -> None:
        for widget, value in zip(widgets, values):
            widget.value = float(value)

    def _show_pose(self, positions, rotations, matrix):
        xyz, angles = geo.components(matrix)
        self._set_values(positions, xyz)
        self._set_values(rotations, angles)

    def _resolve_hand(self, document, side=None, closure=0.0):
        from isaaccapture.tactile import MeshAssetResolver
        from .soma_preview import StaticHand

        if self.resolver is None:
            self.resolver = MeshAssetResolver(self.asset_root, global_scale=1.12)
        return StaticHand(storage.resolve_mesh(document, self.resolver, side), closure)

    def _sync_soma_asset(self):
        asset = self.document.asset
        self.soma_version.value = asset.version
        self.soma_lod.value = asset.lod.name
        self.geometry_hash.value = asset.geometry_sha256.hex()

    def _change_soma_asset(self):
        from isaaccapture.schema import SomaLod
        from isaaccapture.tactile import soma_hand_asset_ref
        from .mesh_editing import Layout, transfer_layout
        from .soma_preview import SomaPreview

        if not self.surface:
            return
        try:
            old = self.surface.model
            asset = soma_hand_asset_ref(
                old.hand_side, lod=SomaLod.__members__[self.soma_lod.value]
            )
            if self.soma_version.value != asset.version:
                raise ValueError("Unsupported SOMA version")
            if self.document.asset.lod == asset.lod:
                return
            hand = self._resolve_hand(
                MeshDocument(asset), closure=self.static_hand.closure
            )
            surface = hand.surface
            if self.surface is not self.static_hand.surface:
                surface = hand.fit_surface(self.surface.landmarks, self.surface.joints)

            def transfer(source):
                if source.asset.lod == asset.lod:
                    return source.clone()
                return transfer_layout(
                    source, self.resolver.resolve(source.asset), hand.model, asset
                )

            draft = transfer(self._lod_source)
            layout = Layout(surface, draft)
            saved_layout = (
                Layout(surface, transfer(self.state.saved))
                if self.state.saved
                else None
            )
            # Commit after every row has transferred, leaving the saved snapshot intact.
            # URDF sliders write to the open document, so update it in place.
            self.document.asset, self.document.taxels = asset, draft.taxels
            self.preview_document.asset = asset
            self.static_hand, self.surface = hand, surface
            self.saved_layout, self.layout = saved_layout, layout
            if self.preview:
                self.preview.close()
                self.preview = SomaPreview(hand.model)
            self._reset_live_metadata()
            self._sync_closure()
            self._clear_scene()
            self._sync_taxel_page()
            self._sync_selection()
            self.redraw = True
        finally:
            self._sync_soma_asset()

    def _clear_scene(self):
        for handle in self.scene_handles.values():
            handle.remove()
        self.scene_handles.clear()

    def _replace_document(self, document, path=None):
        # Resolve and validate before touching the open document or its connection.
        hand = (
            self._resolve_hand(document) if isinstance(document, MeshDocument) else None
        )
        surface = hand.surface if hand else None
        changed = bool(surface) != bool(self.surface)
        if self.surface or surface:
            self._disconnect()
        if path is None:
            self.state.document, self.state.saved, self.state.path = document, None, ""
        else:
            self.state.replace(document, path)
        self.preview_document = self._preview_from(document)
        self.static_hand = hand
        self.surface = surface
        if changed:
            self.segments_tab.remove()
            self.taxels_tab.remove()
            self.selection_folder.remove()
            self.selection_folder = None
            self._build_binding_tabs()
            self.CAMERA_POSITION = (
                (0.0, 0.08, 0.36) if surface else Editor.CAMERA_POSITION
            )
            self.server.initial_camera.position = self.CAMERA_POSITION
            self._reset_camera()
        if self.surface or changed:
            self._clear_scene()
        self._sync_document()

    def _new(self) -> None:
        if self.binding_type.value == SOMA:
            from isaaccapture.tactile import soma_hand_asset_ref

            document = MeshDocument(soma_hand_asset_ref(self.hand_side.value))
        else:
            document = Document()
            document.alignment = geo.pose(geo.VISUALIZATION_FROM_HAND)
            document.segments = geo.default_segments(self.hand_side.value)
        self._replace_document(document)
        self.info.value = "New metadata created."

    def _load(self) -> None:
        path = self.metadata_path.value.strip()
        if not path:
            raise ValueError("Enter Metadata Path")
        alignment = None if self.surface else self.document.alignment
        self._replace_document(storage.load(path, alignment), path)
        self.info.value = "Metadata loaded."
        LOG.info("Metadata loaded from %s", path)

    def _export_mesh(self):
        self._write_mesh(".tlay")

    def _write_mesh(self, suffix):
        raw = self.metadata_path.value.strip()
        if not raw:
            raise ValueError("Enter Metadata Path")
        path = Path(raw).expanduser().resolve().with_suffix(suffix)
        if suffix == ".tlay":
            storage.export_mesh(
                path, self.document, self.resolver, self.surface.model.hand_side
            )
        else:
            storage.save_mesh(path, self.document)
        self.state.replace(self.document, str(path))
        self.saved_layout = self.layout
        self.metadata_path.value = str(path)
        self.info.value = f"Saved {html.escape(str(path))}"

    def _save(self) -> None:
        if self.surface:
            self._write_mesh(".json")
            return
        path = self.metadata_path.value.strip()
        if path.lower().endswith(".tlay"):
            raise ValueError("Use a JSON path for hand-skeleton metadata")
        if not path:
            raise ValueError("Enter Metadata Path")
        issues = self.document.validate()
        if not issues:
            self._write_save(path)
            return
        gui = self.server.gui
        modal = gui.add_modal("Save Metadata")

        def finish(save):
            if save:
                self._write_save(path)
            else:
                self.info.value = "Save canceled."
            modal.close()

        with modal:
            gui.add_markdown(
                f"Found {len(issues)} validation error(s). Save as a draft?"
            )
            gui.add_html(self._document_error_html(issues[:1]))
            self._action_button("Continue", partial(finish, True))
            self._action_button("Cancel", partial(finish, False))

    def _write_save(self, path: str) -> None:
        storage.save(self.state, path)
        self.metadata_path.value = self.state.path
        self.info.value = "Metadata saved."
        self.redraw = True

    def _reset_camera(self) -> None:
        for client in self.server.get_clients().values():
            client.camera.position = self.CAMERA_POSITION
            client.camera.look_at = self.CAMERA_LOOK_AT

    def _load_urdf(self) -> None:
        path = self.urdf_path.value.strip()
        if not path:
            raise ValueError("Enter URDF Path")
        if self.model is not None:
            self.model.remove()
        self.model = geo.Model(path)
        self._rebuild_joint_controls()
        self.info.value = (
            f"{self.info.value}<br>URDF loaded." if self.info.value else "URDF loaded."
        )

    def _update_urdf_alignment(self) -> None:
        self.urdf_alignment = geo.transform(
            [widget.value for widget in self.urdf_position],
            [widget.value for widget in self.urdf_rotation],
        )
        self.urdf_scale = float(self.urdf_scale_widget.value)
        if not math.isfinite(self.urdf_scale) or self.urdf_scale <= 0:
            raise ValueError("URDF Scale must be positive")
        self.redraw = True

    def _update_segment_alignment(self) -> None:
        alignment = geo.transform(
            [widget.value for widget in self.segment_position],
            [widget.value for widget in self.segment_rotation],
        )
        for document in (
            self.document,
            self.state.saved,
            self.preview_document,
            self.live_document,
        ):
            if document is not None:
                geo.realign(document, alignment)
        for segment, (_, positions, rotations) in zip(
            self.document.segments, self.segment_widgets
        ):
            self._show_pose(positions, rotations, geo.matrix(segment.pose))
        for row, (positions, rotations, _) in self.taxel_widgets.items():
            taxel = self.document.taxels[row]
            self._show_pose(positions, rotations, geo.matrix(taxel.pose))
        self._sync_preview_values()
        if self.selected_rows:
            self._sync_selection()
        self._update_preview_error()
        self.redraw = True

    def _rebuild_joint_controls(self) -> None:
        def rebuild(parent, previous, document):
            if previous is not None:
                previous.remove()
            with parent:
                folder = self.server.gui.add_folder(
                    "URDF Joints", expand_by_default=False
                )
            widgets = {}
            with folder:
                self._add_joint_sliders(document, widgets)
            return folder, widgets

        self.edit_joint_folder, self.edit_joint_widgets = rebuild(
            self.urdf_tab, self.edit_joint_folder, self.document
        )
        self.preview_joint_folder, self.preview_joint_widgets = rebuild(
            self.static_folder, self.preview_joint_folder, self.preview_document
        )

    def _add_joint_sliders(self, document: Document, output: dict) -> None:
        if self.model is None:
            self.server.gui.add_markdown("Load a URDF to edit joints.")
            return
        for index, joint in enumerate(self.model.joints):
            lower = getattr(joint.limit, "lower", None)
            upper = getattr(joint.limit, "upper", None)
            lower = -math.pi if lower is None else float(lower)
            upper = math.pi if upper is None else float(upper)
            name = joint.name
            value = float(np.clip(document.q.get(name, 0.0), lower, upper))
            document.q[name] = value
            widget = self.server.gui.add_slider(
                f"{index}: {name}", lower, upper, 0.001, value
            )
            # Reset Values replaces q without recreating all URDF sliders.
            self._watch(
                widget, lambda value, name=name: document.q.update({name: float(value)})
            )
            output[joint.name] = widget

    @staticmethod
    def _sync_joint_widget_values(document: Document, widgets: dict) -> None:
        for name, widget in widgets.items():
            value = float(document.q.get(name, 0.0))
            widget.value = min(float(widget.max), max(float(widget.min), value))

    def _add_segment_input(self) -> None:
        self._add_segment([float(widget.value) for widget in self.new_segment_position])

    def _add_segment(self, position):
        pose = IDENTITY_POSE.copy()
        pose[:3] = position
        row = self.document.add_segment(self.new_segment_joint.value, pose)
        self.selected_kind, self.selected_rows = "segments", [row]
        self._rebuild_edit_lists()
        self.info.value = "Segment added."

    def _pick_button(self, mode):
        return self._action_button(
            PICK_LABELS[mode], partial(self._toggle_pick_mode, mode)
        )

    def _toggle_pick_mode(self, mode: str) -> None:
        if mode == "urdf_add" and self.model is None:
            self.info.value = "Load a URDF in the URDF tab before placing a taxel."
            return
        if self.pick_mode == mode:
            self._set_pick_mode(None)
            label = "Add Segment" if mode == "segment" else PICK_LABELS[mode]
            self.info.value = f"{label} canceled."
            LOG.warning("%s", self.info.value)
            return
        self._set_pick_mode(mode)

    def _pick_buttons(self):
        if self.surface:
            return {
                "mesh_pose": self.mesh_capture,
                "mesh_add": self.add_taxel_button,
                "mesh_move": self.mesh_move,
            }
        return {
            "segment": self.segment_click_button,
            "urdf_add": self.add_taxel_button,
            "taxel_pose": self.taxel_capture_button,
            "segment_pose": self.segment_capture_button,
        }

    def _set_pick_mode(self, mode: str | None) -> None:
        self.pick_mode = None if self.pick_mode == mode else mode
        for name, button in self._pick_buttons().items():
            button.label = ("● " if self.pick_mode == name else "") + PICK_LABELS[name]
        if self.pick_mode is not None and not self.surface:
            self.selected_kind, self.selected_rows = None, []
            self._sync_selection()
        self._update_interruption_listener()

    def _grid_values(self):
        center = [float(widget.value) for widget in self.grid_center]
        return (
            center,
            float(self.grid_width.value),
            float(self.grid_height.value),
            int(self.grid_rows.value),
            int(self.grid_columns.value),
            geo.transform(center, [widget.value for widget in self.grid_rotation]),
        )

    def _sync_new_taxel_binding_widgets(self) -> None:
        options = self._taxel_segment_options()
        taxel = self.new_taxel_binding
        for slot, joint in enumerate(taxel.segments):
            if joint not in options:
                taxel.set_segment(slot, None)
                taxel.weights[slot] = 0.0
        self._sync_binding(taxel, self.new_taxel_binding_widgets, options)

    def _set_new_taxel_segment(self, slot: int, value: str) -> None:
        self._choose_segment(self.new_taxel_binding, slot, value)
        self._sync_new_taxel_binding_widgets()

    def _set_new_taxel_weight(self, slot: int, value) -> None:
        try:
            Document.set_taxel_weight(self.new_taxel_binding, slot, float(value))
        finally:
            self._sync_new_taxel_binding_widgets()

    def _add_taxels_input(self) -> None:
        center, width, height, rows, columns, frame = self._grid_values()
        poses = geo.grid_poses(center, width, height, rows, columns, frame)
        if self.surface:
            from .mesh_editing import rectangle

            taxels = self.surface.grid(frame, poses, rectangle(self.grid_size.value))
            self._append_mesh_taxels(taxels)
            return
        self._append_skeleton_taxels(poses)

    def _append_skeleton_taxels(self, poses):
        selected = self.document.add_taxels(poses)
        for row in selected:
            self.document.taxels[row].segments = self.new_taxel_binding.segments.copy()
            self.document.taxels[row].weights = self.new_taxel_binding.weights.copy()
        self._select_added(selected)

    def _append_mesh_taxels(self, taxels):
        start = len(self.document.taxels)
        self.document.taxels.extend(taxels)
        self._select_added(list(range(start, start + len(taxels))))

    def _select_added(self, selected):
        self.selected_kind, self.selected_rows = "taxels", selected
        if selected:
            self.taxel_page = selected[0] // TAXEL_PAGE_SIZE
        self._rebuild_edit_lists()
        noun = "taxel" if len(selected) == 1 else "taxels"
        self.info.value = f"{len(selected)} {noun} added."

    def _rebuild_edit_lists(self) -> None:
        if self.surface:
            self._refresh_layout()
        else:
            self._rebuild_segment_list()
            self._sync_new_taxel_binding_widgets()
        self._sync_taxel_page()
        self._sync_selection()
        self._update_preview_error()
        self.redraw = True

    def _pose_widgets(self, position_changed, rotation_changed, pose=IDENTITY_POSE):
        xyz, angles = geo.components(geo.matrix(pose))
        positions = self._numbers("Position", xyz, 0.001)
        rotations = self._sliders("Rotation", angles)
        for axis, widget in enumerate(positions):
            self._watch(widget, partial(position_changed, axis))
        self._watch_rotation(rotations, rotation_changed)
        return positions, rotations

    def _binding_widgets(self, name, segment_changed, weight_changed):
        gui = self.server.gui
        gui.add_html(f'<span data-tactile-binding-title="{name}">Binding</span>')
        options = self._taxel_segment_options()
        # The browser groups the four dropdowns above their matching weights.
        segments = [gui.add_dropdown(f"Segment {i}", options) for i in range(4)]
        slots = []
        for i, segment in enumerate(segments):
            weight = gui.add_number(
                f"Weight {i}", 0.0, min=0.0, max=1.0, step=0.01, disabled=True
            )
            self._watch(segment, partial(segment_changed, i))
            self._watch(weight, partial(weight_changed, i))
            slots.append((segment, weight))
        return slots

    def _segment_rows(self, parent, document, *, preview):
        gui = self.server.gui
        with parent:
            for row, segment in enumerate(document.segments):
                folder = gui.add_folder(
                    f"{row}: {segment.joint}", expand_by_default=False
                )
                with folder:
                    if preview:
                        gui.add_markdown(f"HandJoint: `{segment.joint}`")
                    else:
                        joint = gui.add_dropdown(
                            "Name", tuple(JOINTS), initial_value=segment.joint
                        )
                        self._watch(joint, partial(self._set_segment_joint, row))
                    pose = self._pose_widgets(
                        partial(
                            self._set_pose_component, "segments", row, preview=preview
                        ),
                        partial(
                            self._set_pose_rotation, "segments", row, preview=preview
                        ),
                        segment.pose,
                    )
                    if preview:
                        self.preview_segment_widgets.append(pose)
                    else:
                        self.segment_item_folders.append(folder)
                        self.segment_error_widgets.append(
                            gui.add_html("", visible=False)
                        )
                        self.segment_widgets.append((joint, *pose))

    def _rebuild_segment_list(self) -> None:
        if self.segment_row_folder is not None:
            self.segment_row_folder.remove()
        self.segment_widgets, self.segment_item_folders, self.segment_error_widgets = (
            [],
            [],
            [],
        )
        with self.segments_tab:
            self.segment_row_folder = self.server.gui.add_folder(
                "All Segments", expand_by_default=False
            )
        self._segment_rows(self.segment_row_folder, self.document, preview=False)
        self._sync_segment_validation_widgets(self.document.validate())

    def _taxel_segment_options(self) -> tuple[str, ...]:
        if self.surface:
            return ("None",)
        # Dropdown values must stay unique even when the draft contains duplicate joints.
        return (
            "None",
            *dict.fromkeys(segment.joint for segment in self.document.segments),
        )

    def _taxel_page_count(self) -> int:
        return max(1, math.ceil(len(self.document.taxels) / TAXEL_PAGE_SIZE))

    def _change_taxel_page(self, delta: int) -> None:
        self._jump_taxel_page(self.taxel_page + 1 + delta)

    def _jump_taxel_page(self, value) -> None:
        page = min(self._taxel_page_count() - 1, max(0, int(value) - 1))
        if page != self.taxel_page:
            self.taxel_page = page
            self._sync_taxel_page()

    def _add_taxel_page_controls(self, page_count: int, location: str):
        jump_page = self.server.gui.add_number(
            f"__Taxel Page Jump {location}",
            self.taxel_page + 1,
            min=1,
            max=page_count,
            step=1,
        )
        self._action_button("Jump", lambda: self._jump_taxel_page(jump_page.value))
        previous = self._action_button("Last Page", lambda: self._change_taxel_page(-1))
        next_page = self._action_button("Next Page", lambda: self._change_taxel_page(1))
        return jump_page, previous, next_page

    def _build_taxel_page(self) -> None:
        # Allocate the visible slots once. _sync_taxel_page fills them on every page.
        gui = self.server.gui
        self.taxel_page_rows = []
        count = self._taxel_page_count()
        with self.taxel_row_folder:
            self.taxel_page_container = gui.add_folder(None)
        with self.taxel_page_container:
            self.taxel_page_info = gui.add_markdown("")
            top = self._add_taxel_page_controls(count, "top")
            build = self._mesh_row if self.surface else self._skeleton_row
            for slot in range(TAXEL_PAGE_SIZE):
                folder = gui.add_folder(f"Taxel {slot}", expand_by_default=False)
                with folder:
                    actions = gui.add_button_group(
                        "Selection", ("Select", "Add to Selection")
                    )
                    self._watch(actions, partial(self._select_taxel_row, slot))
                    self.taxel_page_rows.append((folder, *build(slot)))
            self.page_controls = top, self._add_taxel_page_controls(count, "bottom")

    def _skeleton_row(self, slot):
        def edit(callback):
            def changed(*args):
                row = self._paged_taxel_row(slot)
                if row is not None:
                    callback(row, *args)

            return changed

        pose = self._pose_widgets(
            edit(partial(self._set_pose_component, "taxels")),
            partial(self._set_paged_taxel_pose_rotation, slot),
        )
        binding = self._binding_widgets(
            "taxel", edit(self._set_taxel_segment), edit(self._set_taxel_weight)
        )
        return *pose, binding, self.server.gui.add_html("", visible=False)

    def _paged_taxel_row(self, page_slot: int) -> int | None:
        row = self.taxel_page * TAXEL_PAGE_SIZE + page_slot
        return row if 0 <= row < len(self.document.taxels) else None

    def _select_taxel_row(self, slot, action="Select"):
        row = self._paged_taxel_row(slot)
        if row is None:
            return
        extend = action == "Add to Selection" and self.selected_kind == "taxels"
        self.selected_kind = "taxels"
        self.selected_rows = (
            sorted(set(self.selected_rows) | {row}) if extend else [row]
        )
        self._sync_selection()

    def _set_paged_taxel_pose_rotation(self, page_slot: int, angles) -> None:
        row = self._paged_taxel_row(page_slot)
        if row is not None:
            self._set_pose_rotation("taxels", row, angles)

    def _sync_taxel_page(self) -> None:
        page_count = self._taxel_page_count()
        self.taxel_page = min(self.taxel_page, page_count - 1)
        if self.taxel_page_container is None:
            self._build_taxel_page()
        first = self.taxel_page * TAXEL_PAGE_SIZE
        last = min(first + TAXEL_PAGE_SIZE, len(self.document.taxels))
        shown = f"{first}-{last - 1}" if last > first else "None"
        self.taxel_page_info.content = (
            f"Page **{self.taxel_page + 1} / {page_count}**"
            f"&emsp;&emsp;**{TAXEL_PAGE_SIZE} per Page**  \n"
            f"Taxels: **{shown}** of **{len(self.document.taxels)}**"
        )
        for jump, previous, following in self.page_controls:
            jump.max = page_count
            jump.value = self.taxel_page + 1
            previous.disabled = self.taxel_page == 0
            following.disabled = self.taxel_page >= page_count - 1
        self.taxel_widgets = {}
        self.taxel_error_widgets = {}
        for row, (folder, *fields) in enumerate(self.taxel_page_rows, start=first):
            folder.visible = row < last
            if not folder.visible:
                continue
            folder.label = f"Taxel {row}"
            if self.surface:
                summary, size, angle = fields
                angle.visible = bool(self.layout.reference.valid[row])
                self._show_mesh_fields([row], summary, size, angle)
            else:
                positions, rotations, slots, error = fields
                self._show_pose(
                    positions, rotations, geo.matrix(self.document.taxels[row].pose)
                )
                self.taxel_widgets[row] = (positions, rotations, slots)
                self.taxel_error_widgets[row] = error
        if not self.surface:
            self._sync_taxel_binding_widgets(range(first, last))

    @staticmethod
    def _set_error_widget(widget, messages) -> None:
        widget.content = (
            '<div style="color:#d32f2f;border:1px solid #d32f2f;padding:4px">'
            + "<br>".join(map(html.escape, dict.fromkeys(messages)))
            + "</div>"
        )
        widget.visible = bool(messages)

    @staticmethod
    def _row_issues(issues, kind):
        by_row: dict[int, list[dict]] = {}
        for issue in issues:
            if issue["kind"] == kind:
                by_row.setdefault(issue["row"], []).append(issue)
        return by_row

    def _sync_segment_validation_widgets(self, issues: list[dict]) -> None:
        by_row = self._row_issues(issues, "segments")
        for row, widget in enumerate(self.segment_error_widgets):
            row_issues = by_row.get(row, [])
            if not row_issues and not widget.visible:
                continue
            self.segment_widgets[row][0].label = (
                "⚠ Name"
                if any(issue["field"] == "joint" for issue in row_issues)
                else "Name"
            )
            self._set_error_widget(
                widget,
                [issue["message"] for issue in row_issues],
            )

    @staticmethod
    def _sync_binding(taxel, widgets, options, issues=()):
        fields = {issue["field"] for issue in issues}
        for i, (segment, weight) in enumerate(widgets):
            joint = taxel.segments[i]
            segment.options = options
            segment.value = joint if joint in options else "None"
            invalid = f"segment{i}" in fields or "binding" in fields
            segment.label = f"⚠ Segment {i}" if invalid else f"Segment {i}"
            raw = taxel.weights[i]
            value = (
                float(raw) if type(raw) in (int, float) and math.isfinite(raw) else 0.0
            )
            # A draft may contain an invalid weight. Allow it to be displayed and corrected.
            weight.min, weight.max = (0.0, 1.0) if 0 <= value <= 1 else (None, None)
            weight.value = value
            weight.disabled = segment.value == "None"
            invalid = f"weight{i}" in fields or "weights" in fields
            weight.label = f"⚠ Weight {i}" if invalid else f"Weight {i}"

    def _sync_taxel_binding_widgets(self, rows) -> None:
        issues = self._row_issues(self.document.validate(), "taxels")
        options = self._taxel_segment_options()
        for row in self.taxel_widgets.keys() & rows:
            errors = issues.get(row, [])
            slots = self.taxel_widgets[row][2]
            self._sync_binding(self.document.taxels[row], slots, options, errors)
            self._set_error_widget(
                self.taxel_error_widgets[row], [i["message"] for i in errors]
            )
        if self.mode_value == "Preview":
            self._update_preview_error()
        self.redraw = True

    def _set_segment_joint(self, row: int, value: str) -> None:
        self.document.segments[row].joint = value
        self.segment_item_folders[row].label = f"{row}: {value}"
        self._sync_taxel_binding_widgets(range(len(self.document.taxels)))
        self._sync_new_taxel_binding_widgets()
        self._sync_selection()

    def _values(self, kind: str):
        return self.document.segments if kind == "segments" else self.document.taxels

    def _set_pose_component(
        self, kind: str, row: int, axis: int, value, *, preview: bool = False
    ) -> None:
        values = self.preview_document.segments if preview else self._values(kind)
        values[row].pose[axis] = float(value)
        self._list_pose_changed(kind, row, preview)

    def _set_pose_rotation(
        self, kind: str, row: int, angles, *, preview: bool = False
    ) -> None:
        values = self.preview_document.segments if preview else self._values(kind)
        values[row].pose = geo.pose(geo.transform(values[row].pose[:3], angles))
        self._list_pose_changed(kind, row, preview)

    def _list_pose_changed(self, kind: str, row: int, preview: bool) -> None:
        if (
            self.mode_value == ("Preview" if preview else "Edit")
            and self.selected_kind == kind
            and row in self.selected_rows
        ):
            self._sync_selection()
        if preview:
            self._update_preview_error()
        self.redraw = True

    @staticmethod
    def _choose_segment(taxel, slot, value):
        first = value != "None" and not any(taxel.segments)
        taxel.set_segment(slot, None if value == "None" else value)
        if taxel.segments[slot] is None:
            taxel.weights[slot] = 0.0
        elif first:
            taxel.weights[slot] = 1.0

    def _set_taxel_segment(self, row: int, slot: int, value: str) -> None:
        self._choose_segment(self.document.taxels[row], slot, value)
        self._sync_taxel_binding_widgets([row])
        self._sync_selection()

    def _set_taxel_weight(self, row: int, slot: int, value) -> None:
        try:
            self.document.set_weight(row, slot, float(value))
        finally:
            self._sync_taxel_binding_widgets([row])
            self._sync_selection()

    def _start_binding(self) -> None:
        self._set_pick_mode(None)
        self.binding_phase = "taxels"
        self.binding_taxels = (
            self.selected_rows.copy() if self.selected_kind == "taxels" else []
        )
        self.binding_segments = []
        self.selected_kind, self.selected_rows = None, []
        self._sync_selection()
        self._set_binding_button("next" if self.binding_taxels else None)
        self.binding_info.content = (
            "Select taxel(s) to bind in 3D scene. Hold Shift to multi-select. "
            'Click "Select Segments" after selecting taxels. Click another area to cancel.'
        )
        self.info.value = "Binding started."
        self._update_interruption_listener()

    def _select_binding_segments(self) -> None:
        if not self.binding_taxels:
            raise ValueError("Select at least one taxel")
        self.binding_phase = "segments"
        self._set_binding_button(None)
        self.binding_info.content = (
            'Select 1-4 segment(s). Hold Shift to multi-select. Click "Complete" '
            "after selecting segments. Click another area to cancel."
        )
        self.info.value = "Taxels selected. Select segments."

    def _complete_binding(self) -> None:
        if not 1 <= len(self.binding_segments) <= 4:
            self._cancel_binding()
            self.info.value = (
                '<span style="color:#d32f2f">Too many segments selected. '
                'Select 1-4 segments and click "Start Binding to Segments" '
                "to start over.</span>"
            )
            return
        rows = list(self.binding_taxels)
        self.document.assign(rows, self.binding_segments)
        self._cancel_binding()
        self.selected_kind, self.selected_rows = "taxels", rows
        self._sync_taxel_binding_widgets(rows)
        self._sync_selection()
        noun = "taxel" if len(rows) == 1 else "taxels"
        self.info.value = f"Binding completed for {len(rows)} {noun}."

    def _set_binding_button(self, active: str | None) -> None:
        self.binding_start.disabled = active != "start"
        self.binding_next.disabled = active != "next"
        self.binding_complete.disabled = active != "complete"

    def _cancel_binding(self, report: bool = False) -> None:
        self.binding_phase = None
        self.binding_taxels, self.binding_segments = [], []
        if not self.surface and hasattr(self, "binding_next"):
            self._set_binding_button("start")
            self.binding_info.content = ""
        if report:
            self.info.value = "Binding canceled."
            LOG.warning("Binding canceled.")
        self._update_interruption_listener()

    def _joint_enabled(self, enabled: bool) -> None:
        self.joint_collection.disabled = not enabled
        self.joint_mapping.disabled = not enabled

    def _connect(self) -> None:
        if self.receiver is not None:
            self._disconnect(report=True)
            return
        config = {
            "side": self.hand_side.value,
            "collection": self.collection.value,
            "joint_state": self.joint_collection.value
            if self.joint_enabled.value
            else "",
        }
        if self.surface:
            config.update(soma=True, side=self.surface.model.hand_side)
        self.receiver = sdk.Receiver(config)
        if self.surface:
            from .soma_preview import SomaPreview

            self.preview = SomaPreview(self.surface.model)
        self._reset_live_metadata()
        self.redraw = True
        self.connect_button.label = "Disconnect Live"
        self.live_status.content = "Current Status: Connecting"
        self.info.value = "Connecting Live."

    def _disconnect(self, report: bool = False) -> None:
        if self.receiver is not None:
            self.receiver.close()
            self.receiver = None
        if self.preview:
            self.preview.close()
            self.preview = None
            self._sync_closure()
        if self.surface:
            self.live_warning.value = ""
        self._live_active = False
        self.connect_button.label = "Connect Live"
        self.live_status.content = "Current Status: Disconnected"
        self._update_preview_error()
        if report:
            self.info.value = "Live disconnected."
        self.redraw = True

    @property
    def binding_source_value(self) -> str:
        return "Live" if self.binding_source_live.value else "Editor"

    def _set_binding_source(self, source: str, checked: bool) -> None:
        if not self._choose_one(
            self.binding_source_editor,
            self.binding_source_live,
            source == "Editor",
            checked,
        ):
            return
        if self.preview:
            self.preview.forces = None
        self._update_preview_error()
        self.redraw = True

    def _binding_document(self) -> Document | MeshDocument:
        if self.binding_source_value == "Live":
            if self.live_document is None:
                raise ValueError("Live metadata is unavailable")
            return self.live_document
        return self.document

    def _preview_taxels(self) -> tuple[list[Taxel | None], list[str]]:
        return geo.deform(self._binding_document(), self.preview_document.segments)

    def _rendered_preview_taxels(
        self,
    ) -> tuple[list[tuple[int, Taxel]], list[str], int]:
        try:
            rows, errors = self._preview_taxels()
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            return [], [f"Binding error: {exc}"], 0
        return (
            [(row, taxel) for row, taxel in enumerate(rows) if taxel is not None],
            errors,
            len(rows),
        )

    def _update_preview_error(self) -> None:
        if self.surface:
            self.preview_error.value = ""
            return
        _, errors, _ = self._rendered_preview_taxels()
        self.preview_error.value = (
            '<span style="color:#d32f2f">'
            + "<br>".join(map(html.escape, errors))
            + "</span>"
            if errors
            else ""
        )

    @staticmethod
    def _document_error_html(issues: list[dict]) -> str:
        messages = []
        labels = {"segments": "Segment", "taxels": "Taxel"}
        for issue in issues:
            label = labels.get(issue["kind"], issue["kind"].title())
            location = f"{label} {issue['row']}" if issue["row"] is not None else label
            messages.append(html.escape(f"{location}: {issue['message']}"))
        return (
            '<span style="color:#d32f2f">' + "<br>".join(messages) + "</span>"
            if messages
            else ""
        )

    def _apply_preview_segments(self) -> None:
        self.document.segments = copy.deepcopy(self.preview_document.segments)
        self._rebuild_edit_lists()
        self.info.value = "Preview segments applied to Edit data."

    def _applied_preview_taxels(self):
        if self.surface:
            return self._binding_document().taxels.copy()
        # Invalid rows keep their binding metadata so row order still matches forces.
        rows, _ = self._preview_taxels()
        sources = self._binding_document().taxels
        return copy.deepcopy(
            [
                source if row is None else replace(source, pose=row.pose)
                for source, row in zip(sources, rows)
            ]
        )

    def _apply_preview_taxels(self) -> None:
        self.document.taxels = self._applied_preview_taxels()
        self._rebuild_edit_lists()
        self.info.value = "Preview taxels applied to Edit data."

    def _apply_preview_urdf(self) -> None:
        self.document.q = copy.deepcopy(self.preview_document.q)
        self._sync_joint_widget_values(self.document, self.edit_joint_widgets)
        self.info.value = "Preview URDF joints applied to Edit data."

    def _apply_preview_all(self) -> None:
        document = self.document
        taxels = self._applied_preview_taxels()
        if not self.surface:
            document.segments = copy.deepcopy(self.preview_document.segments)
        document.taxels = taxels
        document.q = copy.deepcopy(self.preview_document.q)
        self._rebuild_edit_lists()
        self._sync_joint_widget_values(document, self.edit_joint_widgets)
        self.info.value = "Preview data applied to Edit data."

    def _restore_preview(self) -> None:
        preview = self.preview_document
        replacement = self._preview_from(self.document)
        if self.surface:
            preview.q = replacement.q
            self._sync_preview_values()
            if self._holding_hand_pose:
                self._show_surface(self.static_hand.surface)
                self.info.value = "Preview hand and URDF joints reset."
            else:
                self.info.value = "Preview URDF joints reset."
            return
        preview.alignment = replacement.alignment
        preview.q = replacement.q
        self._replace_preview_segments(replacement.segments, reset=True)
        self._sync_preview_values()
        self._update_preview_error()
        self.info.value = "Preview data reset from Edit data."

    def _replace_preview_segments(self, segments, *, reset=False):
        preview = self.preview_document
        old = [s.joint for s in preview.segments]
        preview.segments = segments
        changed = old != [s.joint for s in segments]
        if changed:
            self._rebuild_preview_segments()
        if self.mode_value == "Preview" and (changed or reset):
            if changed:
                self.selected_kind, self.selected_rows = None, []
            self._sync_selection()

    def _closure_slider(self, *, order=None):
        slider = self.server.gui.add_slider(
            "Hand closure (%)",
            0,
            100,
            1,
            round(self.static_hand.closure * 100),
            order=order,
            hint="0 is fully open. 100 is a fist. The slider shows the last manual value. Move it to replace the held pose.",
        )

        # Coalesce slider events without dropping a new value received mid-fit.
        async def changed(event):
            if event.client is not None:
                value = self._requested_closure = event.target.value

                def apply():
                    if (
                        self._requested_closure == value
                        and self.surface
                        and slider in (self.edit_closure, self.preview_closure)
                    ):
                        self._run_action(self._set_closure, value)

                self.events.put(apply)

        slider.on_update(changed)
        return slider

    @property
    def _tracking_hand(self):
        return self.preview is not None and self.preview.fit is not None

    @property
    def _holding_hand_pose(self):
        return not self._tracking_hand and self.surface is not self.static_hand.surface

    def _sync_closure(self):
        for slider in (self.edit_closure, self.preview_closure):
            slider.value = round(self.static_hand.closure * 100)
            slider.disabled = self._tracking_hand
        note = (
            "Showing the last tracked hand. Move Hand closure (%) or select Reset Values to use the slider pose."
            if self._holding_hand_pose
            else "Hand closure is shared with Edit. URDF joints affect Preview only."
        )
        if self.static_note.content != note:
            self.static_note.content = note

    def _set_closure(self, percent):
        if not self.surface:
            return
        try:
            self.static_hand.set_closure(percent / 100)
            if not self._tracking_hand:
                self._show_surface(self.static_hand.surface)
        finally:
            self._sync_closure()

    def _show_surface(self, surface):
        if self.surface is surface:
            return
        self.surface = surface
        # Pose updates change geometry, not the baselines of relative group edits.
        for layout in {
            self.layout,
            self.live_layout,
            self.saved_layout,
            self.selection_base,
            self.tangent_base,
        }:
            if layout:
                layout.set_surface(surface)
        if self.mode_value == "Edit" and self.layout.rows:
            self._sync_taxel_page()
            rows = self.selected_rows
            if rows and any(
                not layout.reference.valid[rows].all()
                for layout in (self.layout, self.selection_base)
            ):
                self._sync_selection()
            elif len(rows) == 1 and not self.selection_gizmo_dragging:
                self._sync_mesh_inspector(rows)
        self._sync_closure()
        self.redraw = True

    def _rebuild_preview_segments(self) -> None:
        if self.preview_segment_controls is not None:
            self.preview_segment_controls.remove()
        self.preview_segment_widgets = []
        if self.surface:
            with self.preview_panel:
                self.preview_closure = self._closure_slider(order=-1)
            self.preview_segment_controls = self.preview_closure
            self._sync_closure()
            return
        self.static_note.content = "The following values affect Preview only."
        with self.static_folder:
            self.preview_segment_controls = self.server.gui.add_folder(
                "Segments", expand_by_default=False
            )
        self._segment_rows(
            self.preview_segment_controls, self.preview_document, preview=True
        )

    def _update_live_joints(self, frame):
        if self.joint_enabled.value:
            mapping = json.loads(self.joint_mapping.value or "{}")
            if not isinstance(mapping, dict):
                raise ValueError("Joint Mappings JSON must be an object")
            for source, rule in mapping.items():
                raw, valid = frame.get("joints", {}).get(source, (None, False))
                if valid and isinstance(rule, list) and len(rule) == 3:
                    target, scale, offset = rule
                    self.preview_document.q[target] = raw * scale + offset

    def _receive_layout(self, frame):
        from isaaccapture.schema import TactileLayoutMetadata
        from .mesh_editing import Layout

        key = frame.get("metadata")
        if not key or key == self.live_metadata_key or not frame.get("layout"):
            return
        self._reset_live_metadata()
        self.preview.forces = None
        self.live_metadata_key = key
        try:
            mesh = TactileLayoutMetadata.from_bytes(frame["layout"]).mesh
            if mesh.asset.lod != self.document.asset.lod:
                raise ValueError(
                    f"Live LOD is {mesh.asset.lod.name}, but the editor uses {self.document.asset.lod.name}. "
                    f"Select {mesh.asset.lod.name} under Edit → SOMA → LOD."
                )
            self.resolver.resolve_layout(
                mesh, expected_side=self.surface.model.hand_side
            )
            document = MeshDocument(mesh.asset, mesh.taxels)
            layout = Layout(self.surface, document)
            if layout.key != key:
                raise ValueError("Live metadata does not match its layout key")
        except (ValueError, TypeError, RuntimeError, OSError) as exc:
            self.live_warning.value = f"Cannot apply live SOMA metadata. {exc}"
        else:
            self.live_document = document
            self.live_layout = layout
            self.binding_source_live.disabled = False
        self._update_preview_error()
        self.redraw = True

    def _preview_layout(self):
        return self.live_layout if self.binding_source_value == "Live" else self.layout

    def _update_live_mesh(self):
        preview = self.preview
        previous, forces = preview.fit, preview.forces
        frame = self.receiver.latest if self.receiver.active else None
        if frame:
            self._receive_layout(frame)
        layout = self._preview_layout()
        preview.update(frame, layout.key, len(layout.rows))
        if preview.fit is not previous:
            if preview.fit is not None:
                self._show_surface(preview.surface(self.surface))
            else:
                # Keep the last fitted surface until a new pose arrives.
                self._sync_closure()
        self.redraw |= preview.forces is not forces
        status = preview.status if frame else self.receiver.status
        if self.live_layout:
            if not layout.rows:
                status += ". Select Live to preview the received layout."
            self.live_warning.value = (
                "Live forces hidden because the taxel layouts differ. "
                "Select Metadata Source → Live to use the received layout."
                if self.mode_value == "Preview"
                and layout.rows
                and layout.key != self.live_layout.key
                else ""
            )
        self.live_status.content = "Current Status: " + status
        return frame

    def _update_live(self) -> None:
        if self.receiver is None:
            return
        if not self.receiver.is_alive():
            status = self.receiver.status
            self._disconnect()
            self.live_status.content = "Current Status: " + status
            # The SDK may reject a metadata packet before it reaches _receive_layout.
            if self.surface and status != "Disconnected":
                self.live_warning.value = f"Live stopped. {status}"
            return
        try:
            if self.surface:
                frame = self._update_live_mesh()
                if not frame or not self.joint_enabled.value:
                    return
            else:
                self.live_status.content = "Current Status: " + self.receiver.status
                if not self.receiver.active:
                    self.redraw |= self._live_active
                    self._live_active = False
                    return
                self._live_active = True
                frame = self.receiver.latest
                self._update_live_segments(frame)
            self._update_live_joints(frame)
            self._sync_preview_values()
            self._update_preview_error()
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            self.preview_error.value = f'<span style="color:#d32f2f">Live error: {html.escape(str(exc))}</span>'
        self.redraw = True

    def _update_live_segments(self, frame):
        raw_metadata = frame.get("metadata")
        if raw_metadata is not None:
            key = json.dumps(raw_metadata, sort_keys=True)
            if key != self.live_metadata_key:
                self.live_document = storage.parse(
                    raw_metadata, self.document.alignment
                )
                self.live_metadata_key = key
                self.binding_source_live.disabled = False
        hand = frame.get("hand")
        updated = (
            geo.hand_segments(hand, geo.matrix(self.document.alignment))
            if hand is not None
            else []
        )
        if updated:
            self._replace_preview_segments(updated)
        else:
            self.live_status.content = "Current Status: Data Invalid"

    def _sync_preview_values(self) -> None:
        for name, widget in self.preview_joint_widgets.items():
            widget.value = self.preview_document.q.get(name, 0.0)
        if self.surface:
            return
        segments = self.preview_document.segments
        for row, (segment, widgets) in enumerate(
            zip(segments, self.preview_segment_widgets)
        ):
            self._show_pose(*widgets, geo.matrix(segment.pose))
            if self.mode_value == "Preview" and self.selected_rows == [row]:
                self._set_values(self.selection_position_widgets, segment.pose[:3])
                self.selection_rotation = np.array([w.value for w in widgets[1]])
                self._set_values(
                    self.selection_rotation_widgets, self.selection_rotation
                )

    async def _selection_gizmo_event(self, event) -> None:
        if event.client is None:
            return
        phase = event.phase
        position = np.array(event.target.position, dtype=float)
        # Only coalesce moves within one gesture. A second drag may arrive
        # before the main loop processes the first release.
        if phase == "start":
            self._drag_positions = {}
        gesture = self._drag_positions
        gesture[phase] = position

        def apply():
            if self.surface and phase == "update" and position is not gesture[phase]:
                return
            self._apply_selection_gizmo_event(phase, position)

        if phase == "end":
            self.events.put(lambda: self._run_action(apply))
        else:
            self.events.put(apply)

    def _apply_selection_gizmo_event(self, phase: str, position: np.ndarray) -> None:
        values = self._selection_values()
        rows = [row for row in self.selected_rows if 0 <= row < len(values)]
        if not rows:
            self.selection_gizmo_dragging = False
            self.selection_gizmo_last_position = None
            return
        if phase == "start":
            self.selection_gizmo_dragging = True
            self.selection_gizmo_last_position = position
            if self.surface:
                self.selection_base = self.layout
            return
        if self.selection_gizmo_last_position is None:
            return
        delta = position - self.selection_gizmo_last_position
        if self.surface:
            if phase == "end":
                # The displayed binding is already committed, even at a boundary.
                self._sync_selection()
                self.redraw = True
                return
            try:
                self._commit_mesh_transform(rows, self.selection_base.drag(rows, delta))
            except ValueError as exc:
                self.info.value = html.escape(str(exc))
        elif np.any(delta):
            transform = np.eye(4)
            transform[:3, 3] = delta
            geo.apply_delta(values, rows, transform)
            center = np.asarray([values[row].pose[:3] for row in rows]).mean(axis=0)
            self._set_values(self.selection_position_widgets, center)
            self._sync_selected_list_values()
            self.selection_gizmo_last_position = position
        if phase == "end":
            self.selection_gizmo_dragging = False
            self.selection_gizmo_last_position = None
        self.redraw = True

    def _register_scene_events(self) -> None:
        self.server.scene.on_click()(self._scene_click)
        self.server.scene.on_click(modifier="shift")(self._scene_click)
        self.server.scene.on_rect_select(modifier="shift")(self._scene_box)

    async def _scene_click(self, event) -> None:
        self.events.put(
            lambda: self._run_action(lambda: self._handle_scene_event(event, False))
        )

    async def _scene_box(self, event) -> None:
        self.events.put(
            lambda: self._run_action(lambda: self._handle_scene_event(event, True))
        )

    def _display_values(self):
        if self.surface:
            return [], self.layout.markers if self.mode_value == "Edit" else []
        if self.mode_value == "Preview":
            return self.preview_document.segments, []
        return self.document.segments, self.document.taxels

    def _handle_scene_event(self, event, box: bool) -> None:
        if self.pick_mode is not None:
            # Captures consume clicks; rectangles must not select editable objects.
            if not box:
                self._handle_pick(event)
            return
        chosen = {}
        for kind, values in zip(("segments", "taxels"), self._display_values()):
            if not values or self.binding_phase not in (None, kind):
                continue
            indexed = [(r, v) for r, v in enumerate(values) if v is not None]
            rows = (
                self._box_rows(event, indexed)
                if box
                else self._ray_rows(event, kind, indexed)
            )
            if rows:
                chosen[kind] = rows
        if not chosen:
            if self.binding_phase is not None:
                self._cancel_binding(report=True)
            else:
                self.selected_kind, self.selected_rows = None, []
                self._sync_selection()
            self.redraw = True
            return
        kind = self.selected_kind
        if kind not in chosen:
            kind = "taxels" if "taxels" in chosen else "segments"
        rows = chosen[kind]

        def merged(previous):
            return (
                sorted(set(previous).union(rows)) if event.modifier == "shift" else rows
            )

        if self.binding_phase == "taxels":
            self.binding_taxels = merged(self.binding_taxels)
            self._set_binding_button("next")
        elif self.binding_phase == "segments":
            self.binding_segments = merged(self.binding_segments)
            self._set_binding_button("complete")
        elif event.modifier != "shift" or self.selected_kind in (None, kind):
            selection = merged(self.selected_rows)
            if self.selected_kind != kind or self.selected_rows != selection:
                self.selected_kind, self.selected_rows = kind, selection
                self._sync_selection()
        self.redraw = True

    def _ray_rows(self, event, kind: str, values) -> list[int]:
        origin = np.asarray(event.ray_origin)
        direction = np.asarray(event.ray_direction)
        front = math.inf
        if self.surface and values:
            skin = self.surface.pick(origin, direction)
            if skin:
                front = (
                    (self.surface.point(skin) - origin)
                    @ direction
                    / (direction @ direction)
                )
        hits = []
        for row, value in values:
            inverse = np.linalg.inv(geo.matrix(value.pose))
            local_origin = (inverse @ np.r_[origin, 1.0])[:3]
            local_direction = inverse[:3, :3] @ direction
            if kind == "segments":
                distance = Editor._ray_box_distance(
                    local_origin, local_direction, SEGMENT_CUBE_SIDE_M / 2
                )
                if distance is not None:
                    hits.append((distance, row))
                continue
            if abs(local_direction[2]) < 1e-10:
                continue
            distance = -local_origin[2] / local_direction[2]
            local_hit = local_origin + distance * local_direction
            half_size = value.size_m / 2 if self.surface else TAXEL_SIDE_M / 2
            if 0 < distance <= front and np.all(np.abs(local_hit[:2]) <= half_size):
                hits.append((distance, row))
        return [min(hits)[1]] if hits else []

    @staticmethod
    def _ray_box_distance(origin, direction, half_extent: float) -> float | None:
        near, far = -math.inf, math.inf
        for axis in range(3):
            if abs(direction[axis]) < 1e-10:
                if abs(origin[axis]) > half_extent:
                    return None
                continue
            first = (-half_extent - origin[axis]) / direction[axis]
            second = (half_extent - origin[axis]) / direction[axis]
            near = max(near, min(first, second))
            far = min(far, max(first, second))
            if near > far:
                return None
        if far <= 0:
            return None
        return near if near > 0 else far

    @staticmethod
    def _box_rows(event, values) -> list[int]:
        camera = event.client.camera
        rotation = tf.quaternion_matrix(camera.wxyz)[:3, :3]
        origin = np.asarray(camera.position)
        rows = []
        for row, value in values:
            point = np.asarray(value.pose[:3])
            local = rotation.T @ (point - origin)
            if local[2] <= 0:
                continue
            uv = (
                0.5
                + local[0] / local[2] / (2 * np.tan(camera.fov / 2) * camera.aspect),
                0.5 + local[1] / local[2] / (2 * np.tan(camera.fov / 2)),
            )
            if all(
                lower <= value <= upper
                for lower, value, upper in zip(event.screen_min, uv, event.screen_max)
            ):
                rows.append(row)
        return rows

    def _handle_pick(self, event) -> None:
        mode = self.pick_mode
        self._set_pick_mode(None)
        if self.surface:
            self._handle_mesh_pick(mode, event)
            return
        if mode == "segment_pose":
            rows = self._ray_rows(
                event, "segments", list(enumerate(self.document.segments))
            )
            if not rows:
                self.info.value = "Capture Segment Pose canceled."
                return
            self._show_pose(
                self.grid_center,
                self.grid_rotation,
                geo.matrix(self.document.segments[rows[0]].pose),
            )
            self.info.value = "Segment pose captured."
            return
        if self.model is None:
            raise ValueError("Load a URDF before using URDF Click")
        hit = self.model.hit(
            np.asarray(event.ray_origin),
            np.asarray(event.ray_direction),
            self.document.q,
            self.urdf_alignment,
            self.urdf_scale,
        )
        if hit is None:
            label = "Add Segment" if mode == "segment" else PICK_LABELS[mode]
            self.info.value = f"{label} canceled."
            return
        if mode == "segment":
            self._add_segment(hit[1].tolist())
            return
        frame = geo.surface_frame(hit[1], hit[2])
        if mode == "urdf_add":
            self._append_skeleton_taxels([geo.pose(frame)])
        else:
            self._show_pose(self.grid_center, self.grid_rotation, frame)
            self.info.value = "URDF surface pose captured."

    def _handle_mesh_pick(self, mode, event):
        from .mesh_editing import rectangle

        hit = self.surface.pick(
            np.asarray(event.ray_origin), np.asarray(event.ray_direction)
        )
        if hit is None:
            self.info.value = "No SOMA surface hit. No changes made."
            return
        frame = self.surface.frame(hit)
        if mode == "mesh_pose":
            self._show_pose(self.grid_center, self.grid_rotation, frame)
            self.info.value = (
                "SOMA surface pose captured. Choose Add Taxels to project the grid."
            )
        elif mode == "mesh_add":
            taxel = self.surface.taxel(
                hit, frame[:3, 0], rectangle(self.grid_size.value)
            )
            self._append_mesh_taxels([taxel])
        elif mode == "mesh_move":
            (row,) = self.selected_rows
            self._commit_mesh_rows([row], [self.layout.moved(row, hit)])
            self._sync_selection()

    def _selection_values(self):
        if self.selected_kind is None:
            return []
        segments, taxels = self._display_values()
        return segments if self.selected_kind == "segments" else taxels

    def _selected_row_widgets(self, row: int):
        if self.mode_value == "Preview":
            return self.preview_segment_widgets[row]
        if self.selected_kind == "segments":
            return self.segment_widgets[row][1:]
        widgets = self.taxel_widgets.get(row)
        return widgets[:2] if widgets is not None else None

    def _build_selection(self):
        gui = self.server.gui
        with self.selection_tab:
            self.selection_folder = gui.add_folder("Selection")
        with self.selection_folder:
            self.selection_summary = gui.add_markdown("")
            self.selection_names = gui.add_text(
                "__Selected Object Names", "", multiline=True, disabled=True
            )
            if self.surface:
                self.selection_rotation_widgets = self._sliders("Rotation", np.zeros(3))
                self._watch_rotation(
                    self.selection_rotation_widgets, self._set_selection_rotation
                )
                self._build_mesh_inspector()
            else:
                self._build_skeleton_inspector()
            self.selection_scale_widget = gui.add_number(
                "Scale", 1.0, min=1e-6, step=0.01
            )
            self._watch(self.selection_scale_widget, self._set_selection_scale)
            self.selection_delete = self._action_button(
                "Delete", self._delete_selection
            )

    def _build_skeleton_inspector(self):
        gui = self.server.gui
        self.selection_position_widgets, self.selection_rotation_widgets = (
            self._pose_widgets(
                self._set_selection_position, self._set_selection_rotation
            )
        )
        self.selection_segment_editor = gui.add_folder("Segment Editor", visible=False)
        with self.selection_segment_editor:
            self.selection_segment_joint = gui.add_dropdown("Name", tuple(JOINTS))
            self._watch(
                self.selection_segment_joint,
                self._set_selected_segment_joint,
            )
        self.selection_taxel_editor = gui.add_folder("Taxel Editor", visible=False)
        with self.selection_taxel_editor:
            self.selection_taxel_binding_widgets = self._binding_widgets(
                "selected",
                self._set_selected_taxel_segment,
                self._set_selected_taxel_weight,
            )

    def _sync_selection(self, *, tangent_offset=0.0) -> None:
        self.selection_gizmo_dragging = False
        self.selection_gizmo_last_position = None
        values = self._selection_values()
        rows = [
            row
            for row in self.selected_rows
            if 0 <= row < len(values) and values[row] is not None
        ]
        self.selected_rows = rows
        if self.selection_folder is None:
            self._build_selection()
        self.selection_summary.content = (
            f"Type: **{self.selected_kind if rows else 'None'}**  \n"
            f"Count: **{len(rows)}**"
        )
        names = [
            values[row].joint if self.selected_kind == "segments" else f"Taxel {row}"
            for row in rows
        ]
        self.selection_names.value = "\n".join(names)
        if self.surface:
            rotation = np.zeros(3)
            self.selection_mesh_editor.visible = bool(rows)
            self.mesh_move.disabled = len(rows) != 1
            self._sync_mesh_inspector(rows, tangent_offset)
            self.selection_base = self.layout
        else:
            rotation = self._sync_skeleton_inspector(values, rows)
        self._set_values(self.selection_rotation_widgets, rotation)
        self.selection_rotation = np.asarray(rotation, dtype=float)
        for widget in self.selection_rotation_widgets:
            widget.visible = not self.surface or len(rows) > 1
            widget.disabled = not rows
        self.selection_scale = 1.0
        self.selection_scale_widget.value = 1.0
        self.selection_scale_widget.disabled = len(rows) < 2
        self.selection_delete.disabled = not rows

    def _sync_skeleton_inspector(self, values, rows):
        center = (
            np.asarray([values[row].pose[:3] for row in rows]).mean(axis=0)
            if rows
            else np.zeros(3)
        )
        rotation = np.zeros(3)
        if len(rows) == 1:
            # Mirror the list's Euler angles, including noncanonical input. A
            # selected taxel on another page has no visible row to copy.
            widgets = self._selected_row_widgets(rows[0])
            rotation = (
                [widget.value for widget in widgets[1]]
                if widgets is not None
                else geo.components(geo.matrix(values[rows[0]].pose))[1]
            )
        self._set_values(self.selection_position_widgets, center)
        for widget in self.selection_position_widgets:
            widget.disabled = not rows
        single_segment = self.selected_kind == "segments" and len(rows) == 1
        single_taxel = self.selected_kind == "taxels" and len(rows) == 1
        self.selection_segment_editor.visible = single_segment
        self.selection_taxel_editor.visible = single_taxel
        if single_segment:
            self.selection_segment_joint.value = values[rows[0]].joint
        if single_taxel:
            self._sync_binding(
                values[rows[0]],
                self.selection_taxel_binding_widgets,
                self._taxel_segment_options(),
            )
        return rotation

    def _refresh_layout(self, layout=None):
        from .mesh_editing import Layout

        self.layout = layout or Layout(self.surface, self.document)
        # Always transfer from the last edit. Reprojecting a coarser approximation
        # each time would drift even when the user only browses LODs.
        self._lod_source = self.document.clone()
        if self.preview and self.binding_source_value == "Editor":
            self.preview.forces = None

    def _commit_mesh_rows(self, rows, replacements):
        from .mesh_editing import Layout

        draft = self.document.clone()
        for row, replacement in zip(rows, replacements, strict=True):
            draft.taxels[row] = replacement
        layout = Layout(self.surface, draft)
        self.document.taxels = draft.taxels
        self._refresh_layout(layout)
        self._sync_taxel_page()
        self.redraw = True

    def _transform_mesh_selection(self, angles, scale):
        rows = self.selected_rows
        rotation = geo.transform(np.zeros(3), angles)[:3, :3]
        try:
            replacements = self.selection_base.transform(
                rows,
                rotation=rotation,
                scale=scale,
            )
        except ValueError:
            self._set_values(self.selection_rotation_widgets, self.selection_rotation)
            self.selection_scale_widget.value = self.selection_scale
            raise
        self.selection_rotation = np.asarray(angles)
        self.selection_scale = scale
        self._commit_mesh_transform(rows, replacements)

    def _commit_mesh_transform(self, rows, replacements):
        self._commit_mesh_rows(rows, replacements)
        self._sync_mesh_inspector(rows)

    def _mesh_fields(self, slot=None):
        gui = self.server.gui
        size = gui.add_vector2("Width, height (mm)", (4.0, 2.0), step=0.1)
        angle = gui.add_number("X from first edge (deg)", 0.0, step=0.1)
        self._watch(size, partial(self._edit_mesh_fields, slot, "size"))
        self._watch(angle, partial(self._edit_mesh_fields, slot, "angle"))
        return size, angle

    def _build_mesh_inspector(self):
        gui = self.server.gui
        self.selection_mesh_editor = gui.add_folder("Surface Taxel", visible=False)
        with self.selection_mesh_editor:
            self.mesh_summary = gui.add_markdown("")
            self.mesh_size, self.mesh_angle = self._mesh_fields()

    def _show_mesh_fields(self, rows, summary, size, angle):
        first = rows[0]
        # Echoing float32 round-off to the active input interrupts decimal typing.
        dimensions = self.layout.arrays.sizes_m[first].astype(float) * 1000
        if not np.allclose(size.value, dimensions, rtol=1e-7, atol=0):
            size.value = tuple(dimensions)
        if len(rows) == 1:
            binding = self.document.taxels[first].binding
            u, v = binding.barycentric_uv
            summary.content = (
                f"Face **{binding.triangle_index}** · UV ({u:.5f}, {v:.5f})"
            )
            if not self.layout.reference.valid[first]:
                summary.content += " · Pose unavailable on a collapsed triangle."
                return
            angle.label = "X from first edge (deg)"
            angle.value = round(self.layout.angle(first), angle.precision)
        else:
            summary.content = f"Showing Taxel {first}'s size. Only edited dimensions change across the selection."
            angle.label = "Rotate tangents by (deg)"
            angle.value = self.tangent_offset

    def _sync_mesh_inspector(self, rows, tangent_offset=0.0):
        if not tangent_offset:
            self.tangent_base = self.layout if len(rows) > 1 else None
        self.tangent_offset = tangent_offset
        if rows:
            self._show_mesh_fields(
                rows, self.mesh_summary, self.mesh_size, self.mesh_angle
            )

    def _mesh_row(self, slot):
        summary = self.server.gui.add_markdown("")
        return summary, *self._mesh_fields(slot)

    def _edit_mesh_fields(self, slot, field, value):
        rows = self.selected_rows if slot is None else [self._paged_taxel_row(slot)]
        if not rows or rows[0] is None:
            return
        if field == "angle" and not self.layout.reference.valid[rows].all():
            return
        offset = 0.0
        try:
            if field == "size":
                replacements = self.layout.resized(rows, value)
                offset = self.tangent_offset
            elif len(rows) == 1:
                replacements = self.layout.rotated(
                    rows, value - self.layout.angle(rows[0])
                )
            else:
                replacements = self.layout.rotated(rows, value, base=self.tangent_base)
                offset = value
            self._commit_mesh_rows(rows, replacements)
        except ValueError:
            if slot is None:
                self._sync_mesh_inspector(rows, self.tangent_offset)
            else:
                self._sync_taxel_page()
            raise
        self._sync_selection(tangent_offset=offset)

    def _set_selected_segment_joint(self, value: str) -> None:
        if self.selected_kind != "segments" or len(self.selected_rows) != 1:
            return
        row = self.selected_rows[0]
        if self.mode_value == "Edit":
            self._set_segment_joint(row, value)
            return
        self.preview_document.segments[row].joint = value
        self._rebuild_preview_segments()
        self._sync_selection()

    def _set_selected_taxel_segment(self, slot: int, value: str) -> None:
        if self.selected_kind != "taxels" or len(self.selected_rows) != 1:
            return
        self._set_taxel_segment(self.selected_rows[0], slot, value)

    def _set_selected_taxel_weight(self, slot: int, value) -> None:
        if self.selected_kind != "taxels" or len(self.selected_rows) != 1:
            return
        self._set_taxel_weight(self.selected_rows[0], slot, value)

    def _set_selection_position(self, axis: int, value: float) -> None:
        values = self._selection_values()
        center = np.asarray([values[row].pose[:3] for row in self.selected_rows]).mean(
            axis=0
        )
        delta = np.eye(4)
        delta[axis, 3] = float(value) - center[axis]
        geo.apply_delta(values, self.selected_rows, delta)
        self._sync_selected_list_values()

    def _set_selection_rotation(self, angles) -> None:
        if self.surface:
            self._transform_mesh_selection(angles, self.selection_scale)
            return
        values = self._selection_values()
        if len(self.selected_rows) == 1:
            row = self.selected_rows[0]
            values[row].pose = geo.pose(geo.transform(values[row].pose[:3], angles))
        else:
            points = np.asarray([values[row].pose[:3] for row in self.selected_rows])
            center = points.mean(axis=0)
            # Replace the previous group rotation about the current center.
            previous = geo.transform(center, self.selection_rotation)
            delta = geo.transform(center, angles) @ np.linalg.inv(previous)
            geo.apply_delta(values, self.selected_rows, delta)
        self.selection_rotation = np.asarray(angles, dtype=float)
        self._sync_selected_list_values(rotation_changed=True)

    def _set_selection_scale(self, value: float) -> None:
        if self.surface:
            self._transform_mesh_selection(self.selection_rotation, float(value))
            return
        values = self._selection_values()
        factor = float(value) / self.selection_scale
        geo.scale_positions(values, self.selected_rows, factor)
        self.selection_scale = float(value)
        self._sync_selected_list_values()

    def _sync_selected_list_values(self, *, rotation_changed: bool = False) -> None:
        values = self._selection_values()
        for row in self.selected_rows:
            widgets = self._selected_row_widgets(row)
            if widgets is None:
                continue
            positions, rotations = widgets
            self._set_values(positions, values[row].pose[:3])
            if rotation_changed:
                angles = (
                    self.selection_rotation
                    if len(self.selected_rows) == 1
                    else geo.components(geo.matrix(values[row].pose))[1]
                )
                self._set_values(rotations, angles)
        self.redraw = True

    def _delete_selection(self) -> None:
        if self.mode_value == "Preview":
            for row in sorted(self.selected_rows, reverse=True):
                self.preview_document.segments.pop(row)
            self._rebuild_preview_segments()
            self._update_preview_error()
        else:
            if self.surface:
                for row in reversed(self.selected_rows):
                    self.document.taxels.pop(row)
            else:
                self.document.delete(self.selected_kind, self.selected_rows)
            self.selected_kind, self.selected_rows = None, []
            self._rebuild_edit_lists()
            return
        self.selected_kind, self.selected_rows = None, []
        self._sync_selection()

    def _draw_instances(self, name, kind, values, colors, opacity):
        if not values:
            self._hide_prefix(name)
            return
        poses = np.asarray([value.pose for value in values], dtype=float)
        rotations = poses[:, [6, 3, 4, 5]]
        lengths = np.linalg.norm(rotations, axis=1, keepdims=True)
        if not np.isfinite(poses).all() or np.any(abs(lengths**2 - 1.0) > 1e-4):
            raise ValueError("Invalid XYZ/XYZW pose")
        side = SEGMENT_CUBE_SIDE_M if kind == "segments" else TAXEL_SIDE_M
        scales = np.full(len(values), side)
        self._draw_batch(
            name, kind, rotations / lengths, poses[:, :3], scales, colors, opacity
        )

    def _draw_batch(self, name, kind, rotations, positions, scales, colors, opacity):
        colors = np.asarray(colors, dtype=np.uint8)
        if name not in self.scene_handles:
            if kind == "segments":
                box = trimesh.creation.box()
                vertices, faces = box.vertices, box.faces
            else:
                vertices = (
                    np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * 0.5
                )
                faces = np.array([[0, 1, 2], [0, 2, 3]])
            self.scene_handles[name] = self.server.scene.add_batched_meshes_simple(
                name,
                vertices,
                faces,
                rotations,
                positions,
                batched_scales=scales,
                lod="off",
                batched_colors=colors,
                opacity=opacity,
                flat_shading=SEGMENT_FLAT_SHADING if kind == "segments" else False,
                side="double",
                cast_shadow=VISUALIZER_CAST_SHADOW,
                receive_shadow=VISUALIZER_RECEIVE_SHADOW,
            )
            return
        handle = self.scene_handles[name]
        handle.visible = True
        handle.batched_positions = positions
        handle.batched_wxyzs = rotations
        handle.batched_scales = scales
        handle.batched_colors = colors
        handle.opacity = opacity

    def _hide_prefix(self, prefix: str) -> None:
        for name, handle in self.scene_handles.items():
            if name.startswith(prefix):
                handle.visible = False

    def _draw_dataset(self, prefix, segments, taxels, opacity, active, forces=None):
        segment_colors = [SEGMENT_COLOR if active else INACTIVE_COLOR] * len(segments)
        taxel_colors = force_colors(forces, len(taxels))

        def paint(colors, rows, color):
            for row in rows:
                if row is not None and 0 <= row < len(colors):
                    colors[row] = color

        if active and self.selected_rows:
            selected = set(self.selected_rows)
            if self.selected_kind == "segments":
                joints = {s.joint for i, s in enumerate(segments) if i in selected}
                bound = (
                    i
                    for i, t in enumerate(taxels)
                    if any(j in joints for j, _ in t.active_bindings())
                )
                paint(taxel_colors, bound, SIDE_HIGHLIGHT_COLOR)
                paint(segment_colors, selected, SELECTED_COLOR)
            else:
                joints = {
                    j
                    for i, t in enumerate(taxels)
                    if i in selected
                    for j, _ in t.active_bindings()
                }
                bound = (i for i, s in enumerate(segments) if s.joint in joints)
                paint(segment_colors, bound, SIDE_HIGHLIGHT_COLOR)
        if self.binding_phase == "segments":
            paint(segment_colors, self.binding_segments, SELECTED_COLOR)
        if active:
            if self.binding_phase == "taxels" or self.pick_mode not in (
                None,
                "segment_pose",
            ):
                segment_colors = [INACTIVE_COLOR] * len(segments)
            if self.binding_phase == "segments" or self.pick_mode is not None:
                taxel_colors = [INACTIVE_COLOR] * len(taxels)
        if prefix == "/edit":
            binding = self.document if active else self._binding_document()
            invalid = (i["row"] for i in binding.validate() if i["kind"] == "taxels")
            paint(taxel_colors, invalid, ERROR_COLOR)
        # Selection takes precedence even for invalid taxels.
        if active and self.pick_mode is None:
            if self.selected_kind == "taxels":
                paint(taxel_colors, self.selected_rows, SELECTED_COLOR)
            if self.binding_phase == "taxels":
                paint(taxel_colors, self.binding_taxels, SELECTED_COLOR)
        self._draw_instances(
            prefix + "/segments", "segments", segments, segment_colors, opacity
        )
        self._draw_instances(
            prefix + "/taxels", "taxels", taxels, taxel_colors, opacity
        )

    def _draw_selection_gizmo(self) -> None:
        values = self._selection_values()
        rows = [row for row in self.selected_rows if 0 <= row < len(values)]
        if not rows:
            self.selection_gizmo.visible = False
            self.selection_gizmo_dragging = False
            self.selection_gizmo_last_position = None
            return
        self.selection_gizmo.visible = True
        if self.selection_gizmo_dragging:
            return
        self.selection_gizmo.active_axes = (
            True,
            True,
            self.surface is None or len(rows) > 1,
        )
        centers = (
            self.layout.reference.centers_m[rows]
            if self.surface
            else np.asarray([values[row].pose[:3] for row in rows])
        )
        self.selection_gizmo.position = centers.mean(axis=0)
        self.selection_gizmo.wxyz = (
            tf.quaternion_from_matrix(geo.matrix(values[rows[0]].pose))
            if len(rows) == 1
            else np.array([1.0, 0.0, 0.0, 0.0])
        )

    def _draw_mesh_rows(self, name, layout, opacity, *, forces=None, selected=False):
        from scipy.spatial.transform import Rotation

        if not layout or not layout.rows:
            self._hide_prefix(name)
            return
        frames = layout.reference
        valid = frames.valid
        if not valid.any():
            self._hide_prefix(name)
            return
        axes = frames.basis[valid]
        rotations = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
        positions = layout.marker_centers_m[valid]
        sizes = np.column_stack((layout.arrays.sizes_m[valid], np.ones(valid.sum())))
        colors = np.asarray(force_colors(forces, len(valid)), dtype=np.uint8)
        if selected:
            colors[self.selected_rows] = SELECTED_COLOR
        self._draw_batch(
            name, "taxels", rotations, positions, sizes, colors[valid], opacity
        )

    def _draw_mesh(self):
        editing = self.mode_value == "Edit"
        vertices = self.surface.vertices
        for name, edges in (("/hand", False), ("/hand_edges", True)):
            if name not in self.scene_handles:
                self.scene_handles[name] = self.server.scene.add_mesh_simple(
                    name,
                    vertices,
                    self.surface.model.faces,
                    color=(69, 89, 119) if edges else (181, 190, 203),
                    wireframe=edges,
                    opacity=0.3,
                    flat_shading=not edges,
                    cast_shadow=False,
                    receive_shadow=False,
                )
            else:
                self.scene_handles[name].vertices = vertices
        self._draw_instances(
            "/openxr_joints",
            "segments",
            self.surface.joints,
            [(75, 75, 75)] * len(self.surface.joints),
            0.5,
        )
        if editing:
            self._draw_mesh_rows(
                "/edit/taxels", self.layout, ACTIVE_DATASET_OPACITY, selected=True
            )
        else:
            layout = self._preview_layout()
            forces = self.preview.forces if self.preview else None
            self._draw_mesh_rows(
                "/preview/taxels",
                layout,
                ACTIVE_DATASET_OPACITY,
                forces=forces,
            )
            self._hide_prefix("/edit")
        self._draw_mesh_rows(
            "/saved/taxels",
            self.saved_layout if self.show_saved.value else None,
            SAVED_BINDING_OPACITY,
        )
        self._draw_selection_gizmo()

    def _draw_overlay(self, name, document, opacity):
        if document is None:
            self._hide_prefix(name)
        else:
            self._draw_dataset(name, document.segments, document.taxels, opacity, False)

    def _draw(self) -> None:
        editing = self.mode_value == "Edit"
        current = self.document if editing else self.preview_document
        opacity = ACTIVE_DATASET_OPACITY
        if self.model is not None:
            self.model.draw(
                self.server.scene,
                current.q,
                self.urdf_alignment,
                self.urdf_scale,
                highlighted=self.pick_mode in ("segment", "taxel_pose"),
                opacity=URDF_OPACITY * opacity,
            )
        if editing:
            self._hide_prefix("/preview")
        if self.surface:
            self._draw_mesh()
            return
        if editing:
            self._draw_dataset("/edit", current.segments, current.taxels, opacity, True)
        else:
            valid_rows, _, source_count = self._rendered_preview_taxels()
            preview_taxels = [taxel for _, taxel in valid_rows]
            frame = (
                self.receiver.latest if self.receiver and self.receiver.active else {}
            )
            raw_forces = (
                frame.get("forces")
                if time.monotonic() - frame.get("force_time", float("-inf"))
                < sdk.MAX_AGE_S
                else None
            )
            forces = (
                [raw_forces[row] for row, _ in valid_rows]
                if raw_forces is not None and len(raw_forces) == source_count
                else None
            )
            self._draw_dataset(
                "/preview",
                current.segments,
                preview_taxels,
                opacity,
                True,
                forces,
            )
            self._draw_overlay(
                "/edit",
                self._binding_document() if self.show_binding.value else None,
                BINDING_OVERLAY_OPACITY,
            )
        saved = self.state.saved if self.show_saved.value else None
        self._draw_overlay("/saved", saved, SAVED_BINDING_OPACITY)
        self._draw_selection_gizmo()

    def run(self) -> None:
        try:
            while True:
                try:
                    while True:
                        self.events.get_nowait()()
                except queue.Empty:
                    pass
                self._update_live()
                if self.redraw:
                    self._draw()
                    self.redraw = False
                time.sleep(1 / 30)
        except KeyboardInterrupt:
            pass
        finally:
            self._disconnect()
            self.server.stop()
