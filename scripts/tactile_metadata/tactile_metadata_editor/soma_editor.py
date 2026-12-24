# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Author ordered mesh taxels on a reference hand and preview a fitted hand."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from isaaccapture import schema as s
from isaaccapture.tactile import (
    MeshAssetResolver,
    mesh_binding as mb,
    soma_hand_asset_ref,
)

from . import geometry as geo, sdk, storage
from .document import MeshDocument, State
from .soma_preview import SomaPreview
from .ui import EditorWindow, LOG, SELECTED_COLOR, force_colors


class SomaEditor(EditorWindow):
    CAMERA_POSITION = (0.0, 0.08, 0.36)
    CAMERA_LOOK_AT = (0.0, 0.08, 0.0)

    def __init__(self, state: State, args, asset_root: str | Path | None = None):
        self.state = state
        self.resolver = MeshAssetResolver(asset_root)
        self.receiver = self.preview = None
        self.surface = self.markers = None
        self._open(args.metadata, args.side)
        super().__init__(args.port)
        gui = self.server.gui
        self.info = gui.add_markdown("Click the reference surface to place a taxel.")
        with gui.add_folder("SOMA layout"):
            self.path = gui.add_text("Metadata path", self.state.path)
            self._action_button(
                "Load", lambda: self._open(self._path(), self.model.hand_side)
            )
            self._action_button("Save JSON", lambda: self._save(".json"))
            self._action_button("Export TLAY", lambda: self._save(".tlay"))
            self._action_button("New left hand", lambda: self._open(None, "left"))
            self._action_button("New right hand", lambda: self._open(None, "right"))
            self._action_button("Reset camera", self._reset_camera)
        with gui.add_folder("Taxels in force order"):
            self.summary = gui.add_markdown("")
            self.action = gui.add_dropdown("Surface click", ("Add", "Move", "Select"))
            self.channel = gui.add_number("Channel", 0, min=0, step=1)
            self._watch(self.channel, self._select)
            self.size = gui.add_vector2("Width, height (mm)", (4.0, 2.0), step=0.1)
            self.angle = gui.add_number("X from first edge (°)", 0.0, step=1.0)
            self._action_button("Apply size and rotation", self._apply)
            self._action_button("Clone", lambda: self._edit_rows("clone"))
            self._action_button("Delete", lambda: self._edit_rows("delete"))
            self._action_button("Move earlier", lambda: self._edit_rows("earlier"))
            self._action_button("Move later", lambda: self._edit_rows("later"))
        with gui.add_folder("Live preview"):
            self.collection = gui.add_text("Tactile collection", "tactile")
            self.connect_button = self._action_button("Connect Live", self._connect)
            self.status = gui.add_markdown("Disconnected")
        self.server.scene.on_click()(self._scene_click)
        self._select(0)

    @property
    def document(self) -> MeshDocument:
        return self.state.document

    def _run_action(self, callback, value=None):
        try:
            self.info.content = ""
            callback() if value is None else callback(value)
        except Exception as exc:
            LOG.exception("SOMA editor action failed")
            self.info.content = f"Error: {exc}"
        self.redraw = True

    def _path(self):
        path = self.path.value.strip()
        if not path:
            raise ValueError("Enter a metadata path")
        return Path(path).expanduser().resolve()

    def _open(self, path, side):
        doc = (
            storage.load_mesh(path, self.resolver, side)
            if path
            else MeshDocument(soma_hand_asset_ref(side or "left"))
        )
        model = self.resolver.resolve(doc.asset, expected_side=side)
        if self.receiver is not None and self.model is not model:
            self._disconnect()
        self.model = model
        sign = 1 if model.hand_side == "left" else -1
        self.view = np.array([[0, -1, 0], [sign, 0, 0], [0, 0, sign]])
        self.state.replace(doc, str(path or ""))
        self._refresh()
        if hasattr(self, "path"):
            self.path.value = self.state.path
            self._select(0)
            if self.surface is not None:
                self.surface.remove()
                self.surface = None

    def _save(self, suffix):
        path = self._path().with_suffix(suffix)
        if suffix == ".json":
            storage.save_mesh(path, self.document)
        else:
            storage.export_mesh(
                path, self.document, self.resolver, self.model.hand_side
            )
        self.state.replace(self.document, str(path))
        self.path.value = str(path)
        self.info.content = f"Saved {path}"

    def _refresh(self):
        self.bindings = self.key = self.reference = None
        if self.document.taxels:
            layout = s.MeshTactileLayout(self.document.asset, self.document.taxels)
            self.bindings = mb.prepare_bindings(layout)
            self.reference = self._frames(self.model.reference_vertices_m)
            self.key = sdk.layout_key(layout)
        if self.preview:
            self.preview.reset()

    def _select(self, index):
        rows = self.document.taxels
        self.index = max(0, min(int(index), len(rows) - 1))
        self.channel.value = self.index
        text = f"**{self.model.hand_side.title()} hand · {len(rows)} taxels**"
        if rows:
            row = rows[self.index]
            self.size.value = tuple(self.bindings.sizes_m[self.index] * 1000)
            b = row.binding
            x, y = self._axes(b.triangle_index)
            axis = self.reference.basis[self.index, :, 0]
            self.angle.value = float(np.rad2deg(np.arctan2(axis @ y, axis @ x)))
            u, v = b.barycentric_uv
            text += f"  \nFace {b.triangle_index} · UV ({u:.4f}, {v:.4f})"
        self.summary.content = text

    def _triangle(self, face):
        return self.model.reference_vertices_m[self.model.faces[face]].astype(float)

    def _axes(self, face):
        a, b, c = self._triangle(face)
        x = geo.unit(b - a)
        return x, np.cross(geo.unit(np.cross(x, c - a)), x)

    def _taxel(self, face, uv):
        x, y = self._axes(face)
        angle = np.deg2rad(self.angle.value)
        axis = np.cos(angle) * x + np.sin(angle) * y
        coeffs = mb.encode_tangent(self._triangle(face), axis)
        with np.errstate(over="ignore"):
            size = (np.asarray(self.size.value) / 1000).astype(np.float32)
        if not np.isfinite(size).all() or (size <= 0).any():
            raise ValueError("Footprint dimensions must be positive")
        return s.MeshTaxel(
            s.BarycentricBinding(face, uv, coeffs), s.RectangleFootprint(*size)
        )

    def _editable(self):
        if self.receiver:
            raise ValueError("Disconnect Live before editing the reference hand")
        if not self.document.taxels:
            raise ValueError("Place a taxel first")
        return self.document.taxels

    def _apply(self):
        rows = self._editable()
        b = rows[self.index].binding
        rows[self.index] = self._taxel(b.triangle_index, b.barycentric_uv)
        self._refresh()
        self._select(self.index)

    def _edit_rows(self, action):
        rows = self._editable()
        index = self.index
        if action == "clone":
            rows.insert(index + 1, rows[index])
            index += 1
        elif action == "delete":
            rows.pop(index)
        else:
            target = index + (1 if action == "later" else -1)
            if not 0 <= target < len(rows):
                return
            rows.insert(target, rows.pop(index))
            index = target
        self._refresh()
        self._select(index)

    async def _scene_click(self, event):
        self.events.put(lambda: self._run_action(self._handle_pick, event))

    def _handle_pick(self, event):
        if self.receiver:
            return
        ray = (
            np.asarray(event.ray_origin) @ self.view,
            np.asarray(event.ray_direction) @ self.view,
        )
        hit = geo.pick_mesh(ray, self.model)
        if hit is None:
            return
        if self.action.value == "Select":
            self._editable()
            centers = self.reference.centers_m
            tri = self._triangle(hit.triangle_index)
            point = tri[0] + hit.barycentric_uv @ (tri[1:] - tri[0])
            self._select(np.argmin(np.linalg.norm(centers - point, axis=1)))
            return
        if self.action.value == "Move":
            rows = self._editable()
            old = rows[self.index]
            # Preserve the width direction across faces with different first edges.
            axis = self.reference.basis[self.index, :, 0]
            coeffs = mb.encode_tangent(self._triangle(hit.triangle_index), axis)
            rows[self.index] = s.MeshTaxel(
                s.BarycentricBinding(*hit, coeffs), old.footprint
            )
        else:
            taxel = self._taxel(*hit)
            self.index = len(self.document.taxels)
            self.document.taxels.append(taxel)
        self._refresh()
        self._select(self.index)

    def _connect(self):
        if self.receiver:
            self._disconnect()
            return
        self.receiver = sdk.Receiver(
            {
                "soma": True,
                "side": self.model.hand_side,
                "collection": self.collection.value,
            }
        )
        self.preview = SomaPreview(self.model)
        self.connect_button.label = "Disconnect Live"

    def _disconnect(self):
        if self.receiver:
            self.receiver.close()
            self.preview.close()
            self.receiver = self.preview = None
            self.connect_button.label = "Connect Live"
            self.status.content = "Disconnected"

    def _update_live(self):
        if self.receiver:
            previous, forces = self.preview.fit, self.preview.forces
            self.preview.update(
                self.receiver.latest if self.receiver.active else None,
                self.key,
                len(self.document.taxels),
            )
            self.redraw |= (
                self.preview.fit is not previous or self.preview.forces is not forces
            )
            self.status.content = (
                self.preview.status if self.receiver.active else self.receiver.status
            )

    def _frames(self, vertices):
        b = self.bindings
        return mb.reconstruct(vertices, self.model.faces, b.rows, b.uv, b.tangents)

    def _draw(self):
        fit = self.preview.fit if self.preview else None
        vertices = fit.vertices_m if fit else self.model.reference_vertices_m
        view = geo.VISUALIZATION_FROM_HAND[:3, :3] if fit else self.view
        displayed = vertices @ view.T
        scene = self.server.scene
        if self.surface is None:
            self.surface = scene.add_mesh_simple(
                "/hand",
                displayed,
                self.model.faces,
                color=(181, 190, 203),
                cast_shadow=False,
                receive_shadow=False,
            )
        else:
            self.surface.vertices = displayed
        frames = self._frames(vertices) if fit and self.bindings else self.reference
        if frames is None or not frames.valid.any():
            if self.markers is not None:
                self.markers.visible = False
            return
        valid = frames.valid
        forces = self.preview.forces if fit else None
        colors = np.asarray(force_colors(forces, len(valid)), dtype=np.uint8)
        if not self.receiver:
            colors[self.index] = SELECTED_COLOR
        axes = view @ frames.basis[valid]
        rotations = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
        # Offset only the displayed quads to avoid z-fighting with the skin.
        positions = frames.centers_m[valid] @ view.T + 0.0001 * axes[:, :, 2]
        scales = np.column_stack((self.bindings.sizes_m[valid], np.ones(valid.sum())))
        if self.markers is None:
            self.markers = scene.add_batched_meshes_simple(
                "/taxels",
                np.array(
                    [[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]]
                ),
                np.array([[0, 1, 2], [0, 2, 3]]),
                rotations,
                positions,
                batched_scales=scales,
                batched_colors=colors[valid],
                side="double",
                lod="off",
                cast_shadow=False,
                receive_shadow=False,
            )
        else:
            self.markers.batched_positions = positions
            self.markers.batched_wxyzs = rotations
            self.markers.batched_scales = scales
            self.markers.batched_colors = colors[valid]
            self.markers.visible = True
