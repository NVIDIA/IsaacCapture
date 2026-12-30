# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SOMA editor round trips, live input and preview."""

import asyncio
import json
import os
import time
from contextlib import closing, contextmanager
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from trimesh import transformations as tf
from viser import GuiSliderHandle

from tactile_metadata_editor import cli, geometry as geo, sdk, storage
from tactile_metadata_editor.document import (
    DEFAULT_OPENXR_SEGMENT_POSES,
    Document,
    MeshDocument,
    State,
)

s = pytest.importorskip("isaaccapture.schema")
from isaaccapture.soma.fitting import FrameFit, FrameFitter  # noqa: E402
from isaaccapture.tactile import soma_hand_asset_ref  # noqa: E402
from tactile_metadata_editor.ui import Editor  # noqa: E402
from tactile_metadata_editor.soma_preview import SomaPreview  # noqa: E402


@pytest.mark.parametrize("suffix", ["", ".json", ".tlay"])
def test_cli_opens_soma_and_resolves_asset_directory(
    suffix, tmp_path, monkeypatch, taxel
):
    monkeypatch.delenv("SOMA_ASSETS", raising=False)
    argv = []
    if suffix:
        path = tmp_path / ("right" + suffix)
        asset = soma_hand_asset_ref("right")
        if suffix == ".json":
            storage.write(path, storage.metadata(MeshDocument(asset, [taxel])))
        else:
            mesh = s.MeshTactileLayout(asset, [taxel])
            path.write_bytes(s.TactileLayoutMetadata(mesh).to_bytes())
        argv = ["--metadata", str(path)]
    override = tmp_path / "override"
    with patch("tactile_metadata_editor.ui.Editor") as editor:
        for extra, environment, assets in (
            ([], None, None),
            ([], str(tmp_path), str(tmp_path)),
            (["--soma", "--soma-assets", str(override)], str(tmp_path), override),
        ):
            if environment:
                monkeypatch.setenv("SOMA_ASSETS", environment)
            monkeypatch.setattr("sys.argv", ["editor", *argv, *extra])
            assert cli.main() == 0
            state, args = editor.call_args.args
            assert isinstance(state.document, MeshDocument)
            assert args.soma_assets == assets


def test_cli_requires_explicit_hand_skeleton(tmp_path, monkeypatch, capsys):
    path = tmp_path / "hand.json"
    storage.save(State(), path)
    monkeypatch.setenv("SOMA_ASSETS", str(tmp_path))
    with patch("tactile_metadata_editor.ui.Editor") as editor:
        monkeypatch.setattr("sys.argv", ["editor", "--metadata", str(path)])
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 2
        assert "Use --hand-skeleton" in capsys.readouterr().err
        editor.assert_not_called()
        for args in ([], ["--metadata", str(path)]):
            monkeypatch.setattr("sys.argv", ["editor", "--hand-skeleton", *args])
            assert cli.main() == 0
            assert isinstance(editor.call_args.args[0].document, Document)


def poll(i, key=None, *, at=1.0):
    joints = np.array(DEFAULT_OPENXR_SEGMENT_POSES)
    hand = dict(
        positions=joints[:, :3], orientations=joints[:, 3:], is_valid=np.ones(26, bool)
    )
    return dict(
        poll_id=i,
        read_time=at,
        force_time=at,
        hand=hand,
        metadata=key,
        forces=np.zeros((2, 3)),
    )


@pytest.fixture
def clock():
    with patch("tactile_metadata_editor.soma_preview.time") as clock:
        clock.monotonic.return_value = 1.0
        yield clock


def test_pick_nearest_forward_hit_and_shared_edge():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, -1]])
    triangles = vertices[[[0, 1, 4], [0, 1, 2], [3, 2, 1]]]
    assert geo.pick_mesh(([0.5, 0.5, 1], [0, 0, -1]), triangles) == (1, (0.5, 0.5))
    assert geo.pick_mesh(([0.2, 0.3, 1], [0, 0, -2]), triangles) == (1, (0.2, 0.3))
    assert geo.pick_mesh(([0.2, 0.3, 1], [0, 0, 1]), triangles) is None


@pytest.fixture
def taxel():
    return s.MeshTaxel(
        s.BarycentricBinding(42, (0.2, 0.3), (1, 0)), s.RectangleFootprint(0.004, 0.002)
    )


def saved_layout_key(path):
    doc = storage.load(path)
    return sdk.layout_key(s.MeshTactileLayout(doc.asset, doc.taxels))


def test_mesh_json_rejects_unknown_footprint(tmp_path, taxel):
    path = tmp_path / "layout.json"
    obj = storage.metadata(MeshDocument(soma_hand_asset_ref("right"), [taxel]))
    obj["mesh"]["taxels"][0]["footprint_type"] = "Circle"
    storage.write(path, obj)
    with pytest.raises(ValueError, match="Rectangle"):
        storage.load(path)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("binding", "triangle_index", False),
        ("binding", "barycentric_uv", [True, False]),
        ("binding", "tangent_coefficients", [False, True]),
        ("footprint", "width_m", True),
    ],
)
def test_mesh_json_rejects_booleans(tmp_path, taxel, section, field, value):
    path = tmp_path / "layout.json"
    obj = storage.metadata(MeshDocument(soma_hand_asset_ref("right"), [taxel]))
    obj["mesh"]["taxels"][0][section][field] = value
    storage.write(path, obj)
    with pytest.raises(ValueError, match="numeric"):
        storage.load(path)


def test_receiver_sends_the_layout_once_and_refreshes_each_poll(taxel):
    # The layout fits the metadata limit, but its frame exceeds the tracker default.
    count = 1400
    mesh = s.MeshTactileLayout(soma_hand_asset_ref("right"), [taxel] * count)
    snapshot = s.TactileLayoutMetadata(mesh)
    assert len(snapshot.to_bytes()) <= s.TRACKER_METADATA_MAX_SIZE
    values = np.tile(np.array([1, 2, 3], np.float32), (count, 1))
    first, second = s.TactileDataArray(values), s.TactileDataArray(values)
    connection = Mock()
    with (
        patch("tactile_metadata_editor.sdk._configure_openxr"),
        patch("isaaccapture.deviceio_session.DeviceIOSession") as sessions,
        patch("isaaccapture.oxr.OpenXRSession"),
        patch("isaaccapture.deviceio_trackers.HandTracker") as hand,
        patch("isaaccapture.deviceio_trackers.TactileLayoutTracker") as tracker,
        patch("tactile_metadata_editor.sdk.time") as clock,
    ):
        clock.monotonic.side_effect = [1.0, 2.0, 3.0]
        session = sessions.run.return_value.__enter__.return_value
        session.update.side_effect = [None, None, None, RuntimeError("end of stream")]
        hand.return_value.get_right_hand.return_value.joints = s.HandJoints()
        tracker.return_value.get_metadata.return_value = snapshot
        # The tracker repeats its last sample until a new one arrives.
        tracker.return_value.get_data.side_effect = [first, first, second]
        sdk.live(connection, dict(soma=True, side="right", collection="glove"))
    assert len(first.to_bytes()) <= tracker.call_args.kwargs["max_flatbuffer_size"]
    messages = [call.args[0] for call in connection.send_bytes.call_args_list]
    frames = [json.loads(message)["frame"] for message in messages[:3]]
    assert [f["force_time"] for f in frames] == [1.0, 1.0, 3.0]
    assert ["layout" in f for f in frames] == [True, False, False]
    assert "end of stream" in json.loads(messages[3])["status"]

    receiver = sdk.Receiver.__new__(sdk.Receiver)
    receiver.connection = Mock()
    receiver.connection.recv_bytes.side_effect = [*messages, EOFError()]
    receiver._receive()
    latest = receiver.latest
    assert latest["poll_id"] == 3 and len(latest["hand"]["positions"]) == 26
    assert latest["layout"] == snapshot.to_bytes()
    assert latest["metadata"] == sdk.layout_key(mesh)
    assert latest["forces"] == values.tolist()


def wait_for_fit(poll_once, preview, frame_id):
    """Drive the UI loop until the worker's result for this poll is published."""
    deadline = time.monotonic() + 10
    while True:
        poll_once()
        if preview.fit is not None and preview.fit.frame_id == frame_id:
            return
        assert time.monotonic() < deadline, preview.status
        time.sleep(0.005)


def test_slow_fit_skips_to_the_latest_poll_and_reset_clears_it(clock):
    release, fitted = Event(), []
    model = SimpleNamespace(hand_side="right")

    def fit(points, weights, side, frame_id):
        fitted.append(frame_id)
        release.wait(5)
        return FrameFit(side, frame_id)

    with (
        patch.object(FrameFitter, "from_model", return_value=Mock(fit=fit)) as build,
        closing(SomaPreview(model)) as preview,
    ):
        for i in (1, 2, 3):
            preview.update(poll(i), "key", 2)
        release.set()
        wait_for_fit(lambda: preview.update(poll(3), "key", 2), preview, 3)
        build.assert_called_once_with(model, steps=10)
        assert fitted == [1, 3]
        preview.reset()
        assert preview.fit is None and preview.forces is None


@pytest.fixture
def window(request):
    side = getattr(request, "param", "right")
    if not os.getenv("SOMA_ASSETS"):
        pytest.skip("requires pinned SOMA-X assets")
    args = SimpleNamespace(
        side=side, port=0, urdf=None, soma_assets=os.environ["SOMA_ASSETS"]
    )
    state = State()
    state.document = MeshDocument(soma_hand_asset_ref(side))
    editor = Editor(state, args)
    try:
        yield editor
    finally:
        editor._disconnect()
        editor.server.stop()


def face_event(surface, face, modifier=None):
    normal = surface.normals[face]
    return SimpleNamespace(
        # Start in front of the raised taxel as well as the underlying face.
        ray_origin=surface.triangles[face].mean(0) + normal * 2e-4,
        ray_direction=-normal,
        modifier=modifier,
    )


@pytest.fixture
def editor(window):
    window._toggle_pick_mode("mesh_add")
    window._handle_scene_event(face_event(window.surface, 42), False)
    return window


def change_field(editor, widget, value):
    widget.value = value
    event = SimpleNamespace(client=object(), target=widget)
    for callback in widget._impl.update_cb:
        asyncio.run(callback(event))
    while not editor.events.empty():
        editor.events.get_nowait()()


def connect(editor):
    with patch.object(sdk, "Receiver"):
        editor._connect()
    editor.receiver.active = True


def show_frame(editor, frame):
    editor.receiver.latest = frame
    wait_for_fit(editor._update_live, editor.preview, frame["poll_id"])
    editor._draw()


def rendered(editor, name="/hand"):
    editor._draw()
    handle = editor.scene_handles[name]
    return np.array(handle.vertices if name == "/hand" else handle.batched_positions)


@pytest.mark.parametrize(
    "lod,vertex_count", [(s.SomaLod.LOW, 718), (s.SomaLod.XLO, 134)]
)
def test_live_layout_requires_the_same_lod(
    editor, taxel, lod, vertex_count, tmp_path, clock
):
    mesh = s.MeshTactileLayout(soma_hand_asset_ref("right", lod=lod), [taxel])
    packet = s.TactileLayoutMetadata(mesh).to_bytes()
    frame = dict(poll(1, sdk.layout_key(mesh)), layout=packet)
    change_field(editor, editor.mode_preview, True)
    connect(editor)
    show_frame(editor, frame)
    warning = editor.live_warning.value
    assert lod.name in warning and "MID" in warning and "Edit" in warning
    assert editor.live_document is None and editor.binding_source_live.disabled
    assert editor.preview.forces is None
    change_field(editor, editor.mode_edit, True)
    editor._update_live()
    assert editor.live_warning.value == warning
    change_field(editor, editor.soma_lod, lod.name)
    editor._update_live()
    assert not editor.live_warning.value and not editor.binding_source_live.disabled

    path = tmp_path / "hand.tlay"
    path.write_bytes(packet)
    editor.metadata_path.value = str(path)
    editor._load()
    editor._save()
    assert editor.metadata_path.value == str(path.with_suffix(".json"))
    assert saved_layout_key(editor.state.path) == sdk.layout_key(mesh)
    assert path.read_bytes() == packet
    connect(editor)
    show_frame(editor, frame)
    assert editor.live_document.asset.lod == lod
    assert not editor.live_warning.value
    assert editor.preview.fit.vertices_m.shape == (vertex_count, 3)


def position_labels(folder):
    return [
        child.label
        for child in folder._children.values()
        if getattr(child, "label", "").startswith("Position ")
    ]


def test_edit_save_and_reopen(tmp_path, editor):
    editor._handle_mesh_pick("mesh_add", face_event(editor.surface, 7))
    assert not position_labels(editor.selection_folder)
    assert not position_labels(editor.taxel_page_rows[1][0])
    row_angle = editor.taxel_page_rows[1][3]
    for slider in (row_angle, editor.mesh_angle):
        assert isinstance(slider, GuiSliderHandle)
        assert (slider.min, slider.max, slider.step) == (-180, 180, 1)
        assert slider.precision >= 6
    for degrees in (180.0, -180.0, -42.25):
        change_field(editor, editor.mesh_angle, degrees)
        assert editor.mesh_angle.value == row_angle.value == degrees
    change_field(editor, row_angle, 35.125)
    assert editor.mesh_angle.value == row_angle.value == 35.125
    change_field(editor, editor.mesh_size, (5.0, 2.0))
    np.testing.assert_allclose(editor.taxel_page_rows[1][2].value, [5, 2])
    key = editor.layout.key
    change_field(editor, editor.mesh_size, (1e-60, 2.0))
    assert "dimensions" in editor.info.value and editor.layout.key == key
    np.testing.assert_allclose(editor.mesh_size.value, [5, 2])
    editor.metadata_path.value = str(tmp_path / "hand.json")
    editor._save()
    editor._load()
    editor._select_taxel_row(1)
    assert editor.mesh_angle.value == pytest.approx(35.125)
    assert editor.layout.key == key and list(editor.layout.arrays.rows) == [42, 7]
    np.testing.assert_allclose(editor.layout.arrays.sizes_m[1], [0.005, 0.002])


def test_live_hand_and_forces_expire_and_resume(editor, clock):
    editor._handle_mesh_pick("mesh_add", face_event(editor.surface, 7))
    key = editor.layout.key
    editor._set_mode("Preview", True)
    connect(editor)
    show_frame(editor, poll(1, key))
    joints, taxels = (
        rendered(editor, "/openxr_joints"),
        rendered(editor, "/preview/taxels"),
    )

    bent = poll(2, key, at=1.2)
    clock.monotonic.return_value = 1.2
    bent["hand"]["positions"][9:11, 1] -= 0.035
    bent["forces"][1, 2] = 30
    show_frame(editor, bent)
    moved = np.linalg.norm(rendered(editor, "/openxr_joints") - joints, axis=1)
    np.testing.assert_allclose(moved[[8, 9, 10]], [0, 0.035, 0.035], atol=1e-6)
    assert np.linalg.norm(rendered(editor, "/preview/taxels") - taxels) > 1e-6
    colors = editor.scene_handles["/preview/taxels"].batched_colors
    assert not np.array_equal(colors[0], colors[1])

    clock.monotonic.return_value = 1.75
    editor._update_live()
    editor._draw()
    assert editor.preview.fit is editor.preview.forces is None
    colors = editor.scene_handles["/preview/taxels"].batched_colors
    np.testing.assert_array_equal(colors[0], colors[1])
    assert not editor.preview_closure.disabled

    show_frame(editor, poll(3, "different", at=1.75))
    assert editor.preview.forces is None
    assert "matching tactile metadata" in editor.preview.status
    for i, missing, reason in [(4, 1, "Wrist"), (5, slice(6, None), "Insufficient")]:
        lost = poll(i, key, at=1.75)
        lost["hand"]["is_valid"][missing] = False
        editor.receiver.latest = lost
        editor._update_live()
        assert reason in editor.preview.status
        assert editor.preview.fit is editor.preview.forces is None
    show_frame(editor, poll(6, key, at=1.75))
    assert editor.preview.forces.shape == (2, 3) and editor.preview_closure.disabled


def test_surface_walk_follows_edges_and_rejects_other_sheets():
    from tactile_metadata_editor.mesh_editing import Surface

    # Two squares are separated by a gap smaller than a typical grid spacing.
    square = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.01, 0.01, 0], [0, 0.01, 0]])
    surface = Surface(
        SimpleNamespace(
            faces=np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]),
        ),
        np.vstack((square, square + [0.011, 0, 0])),
        [],
    )
    start = np.array([0.007, 0.003, 0])
    target = np.array([0.002, 0.008, 0])
    anchor = surface.project(0, start, target)
    assert anchor.triangle_index == 1
    np.testing.assert_allclose(surface.point(anchor), target)
    across_gap = np.array([0.012, 0.005, 0])
    with pytest.raises(ValueError, match="connected"):
        surface.project(0, start, across_gap)
    stopped, _ = surface.walk(0, start, across_gap, np.array([1.0, 0, 0]))
    np.testing.assert_allclose(surface.point(stopped), [0.01, 0.0042, 0])
    with pytest.raises(ValueError, match="10 mm"):
        surface.project(0, start, target + [0, 0, 0.011])


def test_mesh_click_selection_move_and_delete(editor):
    editor._toggle_pick_mode("mesh_add")
    editor._handle_scene_event(face_event(editor.surface, 7), False)
    assert editor.selected_rows == [1]
    editor._handle_scene_event(face_event(editor.surface, 42, "shift"), False)
    assert editor.selected_rows == [0, 1]
    editor._select_taxel_row(0)
    editor._toggle_pick_mode("mesh_move")
    editor._handle_scene_event(face_event(editor.surface, 8), False)
    assert list(editor.layout.arrays.rows) == [8, 7]
    editor._delete_selection()
    assert list(editor.layout.arrays.rows) == [7]


@pytest.mark.parametrize("window", ["left", "right"], indirect=True)
def test_grid_box_selection_paging_and_atomic_transforms(window):
    e = window
    e.grid_columns.value, e.grid_rows.value = 6, 5
    e.grid_width.value = e.grid_height.value = 0.016
    e._toggle_pick_mode("mesh_pose")
    e._handle_scene_event(
        SimpleNamespace(ray_origin=[0.0, 0.06, 0.36], ray_direction=[0.0, 0.0, -1.0]),
        False,
    )
    assert not e.document.taxels
    e._add_taxels_input()
    assert e.selected_rows == list(range(30))
    frames = e.layout.reference
    np.testing.assert_allclose(
        frames.basis[:, :, 2], e.surface.normals[e.layout.arrays.rows], atol=1e-6
    )
    e._select_taxel_row(0)
    e._change_taxel_page(1)
    e._select_taxel_row(4, "Add to Selection")
    assert e.selected_rows == [0, 29]
    change_field(e, e.taxel_page_rows[4][2], (4.5, 1.8))
    np.testing.assert_allclose(e.layout.arrays.sizes_m[29], [0.0045, 0.0018])
    assert e.layout.arrays.sizes_m[0, 0] == pytest.approx(0.004)
    camera = SimpleNamespace(
        position=(0, 0, 0.36), wxyz=(0, 1, 0, 0), fov=1.0, aspect=1.0
    )
    e._handle_scene_event(
        SimpleNamespace(
            client=SimpleNamespace(camera=camera),
            screen_min=(0.0, 0.0),
            screen_max=(1.0, 1.0),
            modifier="shift",
        ),
        True,
    )
    assert e.selected_rows == list(range(30))
    assert e.taxel_page == 1
    heights = e.layout.arrays.sizes_m[:, 1].copy()
    tangents = e.layout.arrays.tangents
    change_field(e, e.mesh_angle, 1.0)
    change_field(e, e.mesh_size, (3.0, 2.0))
    np.testing.assert_allclose(e.layout.arrays.sizes_m[:, 0], 0.003)
    np.testing.assert_array_equal(e.layout.arrays.sizes_m[:, 1], heights)
    change_field(e, e.mesh_angle, 15.0)
    assert e.mesh_angle.value == 15.0
    np.testing.assert_allclose(
        (frames.basis[:, :, 0] * e.layout.reference.basis[:, :, 0]).sum(1),
        np.cos(np.deg2rad(15)),
        atol=1e-6,
    )
    dimensions = e.layout.arrays.sizes_m.copy()
    change_field(e, e.mesh_angle, 0.0)
    np.testing.assert_array_equal(e.layout.arrays.tangents, tangents)
    e._set_selection_scale(0.9)
    e._set_selection_rotation((0.0, 0.0, 5.0))
    assert not position_labels(e.selection_folder)
    np.testing.assert_array_equal(e.layout.arrays.sizes_m, dimensions)
    assert np.linalg.norm(frames.centers_m - e.layout.reference.centers_m) > 1e-4
    before = e.layout.key
    start = e.layout.reference.centers_m.mean(0)
    e._apply_selection_gizmo_event("start", start)
    e._apply_selection_gizmo_event("update", start + [0, 0.0005, 0])
    displayed = e.layout.key
    assert displayed != before
    e._apply_selection_gizmo_event("end", start + [0.5, 0, 0])
    assert e.layout.key == displayed
    with pytest.raises(ValueError, match="Taxel"):
        e._set_selection_scale(100)
    e.grid_width.value = 1.0
    with pytest.raises(ValueError, match="Grid taxel"):
        e._add_taxels_input()
    assert len(e.document.taxels) == 30 and e.layout.key == displayed
    e._delete_selection()
    assert not e.document.taxels and e.taxel_page == 0


def test_new_and_load_switch_binding_only_after_validation(editor, tmp_path):
    from tactile_metadata_editor.ui import SKELETON, SOMA

    path = tmp_path / "right.json"
    editor.metadata_path.value = str(path)
    editor._save()
    key = editor.layout.key
    editor.binding_type.value = SKELETON
    editor._binding_type_changed(SKELETON)
    assert editor.layout.key == key
    editor._new()
    assert isinstance(editor.document, Document)
    assert editor.show_binding.visible
    editor.show_binding.value = True
    assert len(editor.document.segments) == 26
    assert position_labels(editor.selection_folder) == [
        "Position X",
        "Position Y",
        "Position Z",
    ]
    skeleton = editor.document
    editor.metadata_path.value = str(tmp_path / "skeleton.json")
    editor._save()
    invalid = json.loads(path.read_bytes())
    invalid["mesh"]["taxels"][0]["binding"]["triangle_index"] = 999999
    bad = tmp_path / "invalid.json"
    storage.write(bad, invalid)
    editor.metadata_path.value = str(bad)
    with pytest.raises(ValueError, match="outside"):
        editor._load()
    assert editor.document is skeleton
    assert editor.state.path == str(tmp_path / "skeleton.json")
    editor.metadata_path.value = str(path)
    editor._load()
    assert editor.binding_type.value == SOMA and editor.layout.key == key
    assert not position_labels(editor.selection_folder)
    assert not editor.show_binding.visible
    assert editor.hand_side.value == "right"
    editor.metadata_path.value = str(tmp_path / "skeleton.json")
    editor._load()
    assert editor.binding_type.value == SKELETON
    assert editor.show_binding.visible and editor.show_binding.value
    for actual, expected in zip(
        editor.document.segments, skeleton.segments, strict=True
    ):
        assert actual.joint == expected.joint
        np.testing.assert_allclose(
            geo.matrix(actual.pose), geo.matrix(expected.pose), atol=1e-12
        )
    editor._draw()


def test_live_layout_from_blank_and_apply_static_bindings(
    window, taxel, clock, tmp_path
):
    editor = window
    editor.metadata_path.value = str(tmp_path / "empty.json")
    editor._save()
    editor._set_mode("Preview", True)
    editor.preview_document.q = {"hinge": 0.25}
    connect(editor)
    assert editor.binding_source_live.disabled
    mesh = s.MeshTactileLayout(soma_hand_asset_ref("right"), [taxel] * 2)
    packet = s.TactileLayoutMetadata(mesh).to_bytes()
    key = sdk.layout_key(mesh)
    show_frame(editor, dict(poll(1, key), layout=packet))
    assert not editor.binding_source_live.disabled
    assert not editor.document.taxels
    editor.binding_source_live.value = True
    editor._set_binding_source("Live", True)
    show_frame(editor, poll(2, key))
    assert editor.preview.forces.shape == (2, 3)
    assert editor.scene_handles["/preview/taxels"].visible
    editor._apply_preview_taxels()
    assert editor.layout.key == key and editor.document.q == {}
    assert not editor.state.saved.taxels
    editor._apply_preview_all()
    assert editor.document.q == {"hinge": 0.25}

    # The received layout stays on the last hand pose until the next connection.
    taxels = rendered(editor, "/preview/taxels")
    editor._disconnect()
    assert editor.live_layout.key == key and editor.binding_source_value == "Live"
    np.testing.assert_allclose(rendered(editor, "/preview/taxels"), taxels)
    editor._save()
    assert saved_layout_key(editor.state.path) == key
    connect(editor)
    assert editor.binding_source_live.disabled
    assert editor.live_layout is None and editor.binding_source_value == "Editor"
    left = s.MeshTactileLayout(soma_hand_asset_ref("left"), [taxel])
    editor.receiver.latest = dict(
        poll(3, sdk.layout_key(left)), layout=s.TactileLayoutMetadata(left).to_bytes()
    )
    editor._update_live()
    assert editor.binding_source_live.disabled and editor.live_layout is None
    assert "hand side" in editor.live_warning.value and editor.layout.key == key
    editor._run_action(editor._disconnect)
    assert not editor.live_warning.value

    # A valid layout with different rows can still be used by selecting Live.
    connect(editor)
    other = s.MeshTactileLayout(mesh.asset, [taxel])
    editor.receiver.latest = dict(
        poll(4, sdk.layout_key(other)),
        layout=s.TactileLayoutMetadata(other).to_bytes(),
        forces=np.zeros((1, 3)),
    )
    editor._update_live()
    assert "Metadata Source → Live" in editor.live_warning.value
    change_field(editor, editor.binding_source_live, True)
    editor._update_live()
    assert not editor.live_warning.value and editor.layout.key == key
    editor.receiver.status = "RuntimeError: invalid TactileLayoutMetadata"
    editor.receiver.is_alive.return_value = False
    editor._update_live()
    assert (
        editor.live_warning.value
        == "Live stopped. RuntimeError: invalid TactileLayoutMetadata"
    )


@contextmanager
def offline_editor(vertices, faces, urdf=None, later_poses=()):
    """Open a stand-in mesh. Each later closure shows the next pose."""
    from isaaccapture.soma import SomaHandLoader

    model = SimpleNamespace(
        hand_side="left", reference_vertices_m=vertices, faces=np.array(faces)
    )
    args = SimpleNamespace(port=0, urdf=urdf, side="left", soma_assets=None)
    state = State()
    state.document = MeshDocument(soma_hand_asset_ref("left"))
    fits = [
        FrameFit("left", 0, vertices_m=pose @ geo.VISUALIZATION_FROM_HAND[:3, :3])
        for pose in (vertices, *later_poses)
    ]
    with (
        patch.object(SomaHandLoader, "load", return_value=model),
        patch.object(FrameFitter, "from_model") as build,
    ):
        build.return_value.fit.side_effect = [*fits, fits[-1]]
        editor = Editor(state, args)
        try:
            build.assert_called_once_with(model, steps=10)
            yield editor
        finally:
            editor.server.stop()


def test_oblique_click_uses_the_displayed_rectangle():
    vertices = np.array([[-50, -50, 0], [50, -50, 0], [0, 50, 0]]) / 1000
    with offline_editor(vertices, [[0, 1, 2]]) as e:
        e.grid_size.value = (1.0, 1.0)
        e._handle_mesh_pick("mesh_add", face_event(e.surface, 0))
        center = rendered(e, "/edit/taxels")[0]
        direction = geo.unit([6.0, 0.0, -1.0])
        for dx, rows in [(0.0, [0]), (-0.0006, [])]:
            event = SimpleNamespace(
                ray_origin=center + [dx, 0, 0] - 0.15 * direction,
                ray_direction=direction,
                modifier=None,
            )
            e._handle_scene_event(event, False)
            assert e.selected_rows == rows


def test_group_edits_stay_relative_across_hand_poses():
    vertices = np.array([[-30, -30, 0], [30, -30, 0], [0, 30, 0]]) / 1000
    moved = vertices + [0.003, 0.0, 0.002]
    with offline_editor(vertices, [[0, 1, 2]], later_poses=(moved, vertices)) as e:
        for x in (-0.005, 0.005):
            e._handle_mesh_pick(
                "mesh_add",
                SimpleNamespace(ray_origin=(x, 0, 0.1), ray_direction=(0, 0, -1)),
            )
        e._select_taxel_row(0, "Add to Selection")
        original = e.layout.key
        change_field(e, e.mesh_angle, 5.0)
        e._set_closure(50)
        assert e.mesh_angle.value == 5.0
        change_field(e, e.mesh_angle, 15.0)
        assert e.layout.angle(0) == pytest.approx(15.0)
        change_field(e, e.mesh_angle, 0.0)
        assert e.layout.key == original
        change_field(e, e.selection_scale_widget, 0.8)
        change_field(e, e.selection_rotation_widgets[2], 10.0)
        e._set_closure(0)
        assert e.selection_scale_widget.value == 0.8
        assert e.selection_rotation_widgets[2].value == 10.0
        change_field(e, e.selection_rotation_widgets[2], 0.0)
        np.testing.assert_allclose(
            e.layout.reference.centers_m[:, 0], [-0.004, 0.004], atol=1e-8
        )
        change_field(e, e.selection_scale_widget, 1.0)
        assert e.layout.key == original


def test_group_drag_stops_together_at_mesh_edge_and_restarts_there(tmp_path):
    vertices = np.array([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0]]) / 1000
    with offline_editor(vertices, [[0, 1, 2], [0, 2, 3]]) as e:
        for x in (0.004, 0.012):
            e._handle_mesh_pick(
                "mesh_add",
                SimpleNamespace(ray_origin=(x, 0.008, 0.1), ray_direction=(0, 0, -1)),
            )
        e._select_taxel_row(0, "Add to Selection")
        e._draw()
        for dx, expected in [(0.04, [0.012, 0.020]), (-0.002, [0.010, 0.018])]:
            start = e.selection_gizmo.position.copy()
            target = start + [dx, 0, 0]
            e._apply_selection_gizmo_event("start", start)
            e._apply_selection_gizmo_event("update", target)
            displayed = e.layout.key
            np.testing.assert_allclose(
                e.layout.reference.centers_m[:, 0], expected, atol=1e-6
            )
            e._apply_selection_gizmo_event("end", target)
            e._draw()
            assert e.layout.key == displayed
            np.testing.assert_allclose(
                e.selection_gizmo.position, e.layout.reference.centers_m.mean(0)
            )
        e.metadata_path.value = str(tmp_path / "edge.json")
        e._save()
        assert saved_layout_key(e.state.path) == displayed


def test_move_to_perpendicular_face_turns_the_tangent_with_the_normal():
    vertices = np.array([[-20, 0, 0], [0, 0, 0], [0, 20, 0], [0, 0, -20]]) / 1000
    with (
        offline_editor(vertices, [[0, 1, 2], [2, 1, 3]]) as e,
        np.errstate(invalid="raise"),
    ):
        e._handle_mesh_pick("mesh_add", face_event(e.surface, 0))
        e._handle_mesh_pick("mesh_move", face_event(e.surface, 1))
        assert e.layout.arrays.rows.tolist() == [1]
        np.testing.assert_allclose(
            e.layout.reference.basis[0, :, 0], [0, 0, -1], atol=1e-7
        )
        e._handle_mesh_pick("mesh_move", face_event(e.surface, 0))
        np.testing.assert_allclose(e.layout.reference.basis[0], np.eye(3), atol=1e-7)


def test_drag_across_fold_keeps_binding_and_rotates_gizmo_on_release(tmp_path):
    # The second face turns 90 degrees. Projecting along the first normal misses it.
    vertices = np.array([[-20, 0, 0], [0, 0, 0], [0, 20, 0], [0, 0, -20]]) / 1000
    with offline_editor(vertices, [[0, 1, 2], [2, 1, 3]]) as e:
        e._handle_mesh_pick(
            "mesh_add",
            SimpleNamespace(
                ray_origin=(0.007, 0.004, 0.1), ray_direction=(-0.1, 0, -1)
            ),
        )
        e._draw()
        for distance, depth in [(0.008, 0.005), (0.020, 0.016), (-0.002, 0.014)]:
            start = e.selection_gizmo.position.copy()
            end = start + distance * e.layout.reference.basis[0, :, 0]
            e._apply_selection_gizmo_event("start", start)
            e._apply_selection_gizmo_event("update", start + 0.25 * (end - start))
            e._apply_selection_gizmo_event("update", end)
            key = e.layout.key
            e._apply_selection_gizmo_event("end", end)
            e._draw()
            assert e.layout.key == key and e.layout.arrays.rows[0] == 1
            np.testing.assert_allclose(
                e.selection_gizmo.position, [0, 0.004, -depth], atol=1e-8
            )
            basis = e.layout.reference.basis[0]
            np.testing.assert_allclose(
                basis, [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], atol=1e-7
            )
            np.testing.assert_allclose(
                tf.quaternion_matrix(e.selection_gizmo.wxyz)[:3, :3], basis, atol=1e-7
            )
        e.metadata_path.value = str(tmp_path / "drag.json")
        e._save()
        assert saved_layout_key(e.state.path) == key


def test_collapsed_taxel_is_skipped_until_its_triangle_reopens():
    vertices = np.array([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0]]) / 1000
    collapsed = vertices[[0, 0, 2, 3]]
    with offline_editor(
        vertices, [[0, 1, 2], [0, 2, 3]], later_poses=(collapsed, vertices)
    ) as e:

        def click(x, y, **event):
            return SimpleNamespace(
                ray_origin=(x, y, 0.1), ray_direction=(0, 0, -1), **event
            )

        for x, y in [(0.015, 0.005), (0.005, 0.015), (0.004, 0.012)]:
            e._handle_mesh_pick("mesh_add", click(x, y))
        e._select_taxel_row(0)
        e._set_closure(50)
        assert len(rendered(e, "/edit/taxels")) == 2
        assert not e.selected_rows and not e.selection_gizmo.visible
        _, summary, _, angle = e.taxel_page_rows[0]
        assert "unavailable" in summary.content.lower()
        assert not angle.visible
        e._handle_scene_event(click(0.005, 0.015, modifier=None), False)
        assert e.selected_rows == [1]
        e._delete_selection()
        assert list(e.layout.arrays.rows) == [0, 1] and len(e.document.taxels) == 2
        e._set_closure(0)
        assert angle.visible
        assert len(rendered(e, "/edit/taxels")) == 2
        e._select_taxel_row(0)
        assert e.selected_rows == [0]


def test_shared_menu_capture_and_urdf_without_download(tmp_path):
    urdf = tmp_path / "glove.urdf"
    urdf.write_text("""<robot name="glove">
        <link name="hand"/>
        <link name="pad"><visual><geometry><box size=".01 .01 .01"/></geometry></visual></link>
        <joint type="revolute" name="hinge">
            <parent link="hand"/><child link="pad"/><axis xyz="0 0 1"/>
            <limit lower="-1" upper="1" velocity="1" effort="1"/>
        </joint>
    </robot>""")
    # First edge along +Y in the viewport.
    vertices = np.array([[0.1, -0.1, 0], [0.1, 0.1, 0], [-0.1, 0, 0]])
    with offline_editor(vertices, [[0, 1, 2]], str(urdf)) as e:
        assert e.edit_tabs.visible and not e.preview_panel.visible
        assert e.selection_delete.disabled and e.mesh_move.disabled
        assert (
            e.edit_joint_widgets.keys() == e.preview_joint_widgets.keys() == {"hinge"}
        )
        e.soma_lod.value = "LOW"
        e._change_soma_asset()
        change_field(e, e.edit_joint_widgets["hinge"], 0.25)
        assert e.document.asset.lod == s.SomaLod.LOW and e.document.q["hinge"] == 0.25
        e._toggle_pick_mode("mesh_add")
        event = SimpleNamespace(
            ray_origin=(0.0, 0.0, 0.1), ray_direction=(0.0, 0.0, -1.0), modifier=None
        )
        asyncio.run(e._scene_click(event))
        e.events.get_nowait()()
        assert not e.selection_delete.disabled and not e.mesh_move.disabled
        assert e.selected_rows == [0]
        e._draw()
        assert e.model.handles and e.scene_handles["/hand"].visible
        # The long edge is along +Y in this view. A click outside the short edge
        # must deselect even though the ray still hits the hand.
        event.ray_origin = (0.0, 0.0018, 0.1)
        e._handle_scene_event(event, False)
        assert e.selected_rows == [0]
        event.ray_origin = (0.0018, 0.0, 0.1)
        e._handle_scene_event(event, False)
        assert not e.selected_rows and len(e.document.taxels) == 1
        e._select_taxel_row(0)
        start = e.layout.reference.centers_m[0]
        # Both gestures can finish before the editor drains its event queue.
        for phase, dx in [
            ("start", 0),
            ("update", 0.001),
            ("update", 0.002),
            ("end", 0.003),
            ("start", 0.002),
            ("update", 0.004),
            ("end", 0.004),
        ]:
            target = SimpleNamespace(position=start + [dx, 0, 0])
            asyncio.run(
                e._selection_gizmo_event(
                    SimpleNamespace(client=object(), phase=phase, target=target)
                )
            )
        while not e.events.empty():
            e.events.get_nowait()()
        np.testing.assert_allclose(
            e.layout.reference.centers_m[0], start + [0.004, 0, 0], atol=1e-7
        )
        e._toggle_pick_mode("mesh_pose")
        e._interrupt_procedure()
        assert e.pick_mode is None
        e._set_mode("Preview", True)
        assert not e.edit_tabs.visible and e.preview_panel.visible
        e.joint_enabled.value = True
        e.joint_mapping.value = '{"motor": ["hinge", 2.0, 0.1]}'
        e._update_live_joints({"joints": {"motor": [0.2, True]}})
        e._apply_preview_urdf()
        assert e.document.q["hinge"] == pytest.approx(0.5)
        e._draw()
        path = tmp_path / "mesh.json"
        e.metadata_path.value = str(path)
        e._save()
        assert not e.state.saved.q and not storage.load(path).q


@pytest.mark.parametrize("window", ["left", "right"], indirect=True)
def test_closure_slider_drives_the_same_hand_in_edit_and_preview(window):
    e = window
    opened, joints = rendered(e), rendered(e, "/openxr_joints")
    e._set_closure(100)
    closed = rendered(e)
    assert np.linalg.norm(closed - opened, axis=1).max() > 0.08
    moved = np.linalg.norm(rendered(e, "/openxr_joints") - joints, axis=1)
    assert (moved[5::5] > 0.03).all()
    e._set_mode("Preview", True)
    assert e.preview_closure.value == 100
    np.testing.assert_array_equal(rendered(e), closed)
    # A slider pose does not depend on the poses before it.
    e._set_closure(70)
    e._set_closure(100)
    np.testing.assert_allclose(rendered(e), closed, atol=1e-7)
    e._set_closure(0)
    e._set_mode("Edit", True)
    assert e.edit_closure.value == 0
    np.testing.assert_allclose(rendered(e), opened, atol=1e-7)


def test_lod_transfer_checks_skinning_and_preserves_the_normal_at_an_edge():
    from tactile_metadata_editor.mesh_editing import transfer_layout

    vertices = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]])
    faces = np.array([[0, 1, 2]])
    weights = np.tile([1.0, 0], (3, 1))
    source = SimpleNamespace(
        reference_vertices_m=vertices, faces=faces, skinning_weights=weights
    )
    target = SimpleNamespace(
        reference_vertices_m=vertices, faces=faces, skinning_weights=weights[:, ::-1]
    )
    binding = s.BarycentricBinding(0, (0.2, 0), (1, 0))
    doc = MeshDocument(
        soma_hand_asset_ref("right"),
        [s.MeshTaxel(binding, s.RectangleFootprint(0.002, 0.002))],
    )
    asset = soma_hand_asset_ref("right", lod=s.SomaLod.LOW)
    with pytest.raises(ValueError, match="no compatible surface"):
        transfer_layout(doc, source, target, asset)
    target.faces, target.skinning_weights = faces[:, ::-1], weights
    with pytest.raises(ValueError, match="no compatible surface"):
        transfer_layout(doc, source, target, asset)
    target.reference_vertices_m = np.vstack((vertices, [0, 0.01, 0.01]))
    target.faces = np.array([[0, 1, 3], [0, 1, 2]])
    target.skinning_weights = np.tile([1.0, 0], (4, 1))
    result = transfer_layout(doc, source, target, asset)
    assert result.taxels[0].binding.triangle_index == 1


@pytest.mark.parametrize("window", ["left", "right"], indirect=True)
def test_lod_transfer_stays_on_middle_finger(window):
    e = window
    # At this MID face the nearest XLO point belongs to the ring finger.
    binding = s.BarycentricBinding(3535, (1 / 3, 1 / 3), (1, 0))
    e._append_mesh_taxels([s.MeshTaxel(binding, s.RectangleFootprint(0.002, 0.002))])
    original_hand, original = e.static_hand, e.layout
    e.soma_lod.value = "XLO"
    e._change_soma_asset()
    assert e.document.asset.lod == s.SomaLod.XLO
    for closure in (0, 100):
        original_hand.set_closure(closure / 100)
        e._set_closure(closure)
        before = original.frames(original_hand.surface.vertices)
        after = e.layout.reference
        assert np.linalg.norm(after.centers_m - before.centers_m) < 0.005
        assert before.basis[0, :, 2] @ after.basis[0, :, 2] > np.cos(np.pi / 4)


def test_lod_change_preserves_channels_and_can_be_undone(editor, tmp_path):
    from isaaccapture.soma import SomaHandLoader

    e = editor
    e._set_closure(100)
    e._toggle_pick_mode("mesh_add")
    e._handle_scene_event(face_event(e.surface, 7), False)
    change_field(e, e.mesh_size, (5.0, 2.0))
    e.metadata_path.value = str(tmp_path / "mid.json")
    e._save()
    key, sizes = e.layout.key, e.layout.arrays.sizes_m.copy()
    centers = e.layout.reference.centers_m.copy()
    for lod, vertices in [("LOW", 718), ("XLO", 134), ("MID", 2859)]:
        e.soma_lod.value = lod
        e._change_soma_asset()
        assert e.state.saved.asset.lod == s.SomaLod.MID
        assert e.document.asset.lod.name == lod and e.edit_closure.value == 100
        assert rendered(e).shape == (vertices, 3)
        np.testing.assert_array_equal(e.layout.arrays.sizes_m, sizes)
        assert (
            np.linalg.norm(e.layout.reference.centers_m - centers, axis=1).max() < 0.01
        )
        path = tmp_path / (lod + ".json")
        storage.write(path, storage.metadata(e.document))
        assert saved_layout_key(path) == e.layout.key
    assert e.layout.key == key
    e.soma_lod.value = "LOW"
    with (
        patch.object(SomaHandLoader, "load", side_effect=ValueError("bad asset")),
        pytest.raises(ValueError, match="bad asset"),
    ):
        e._change_soma_asset()
    assert e.soma_lod.value == "MID" and e.layout.key == key


def test_live_surface_and_joint_markers_follow_the_same_poll(editor, clock):
    e = editor
    e._set_closure(50)
    static = e.surface
    connect(e)
    frame = poll(1)
    frame["hand"]["positions"][10, 1] -= 0.025
    frame["hand"]["is_valid"][[0, 15]] = False
    frame["hand"]["positions"][20, 0] = np.nan
    show_frame(e, frame)
    joints = e.scene_handles["/openxr_joints"]
    assert (
        len(joints.batched_positions) == 26
        and e.edit_closure.disabled
        and e.preview_closure.disabled
    )
    np.testing.assert_allclose(
        joints.batched_positions[[0, 15, 20]],
        [static.joints[i].pose[:3] for i in (0, 15, 20)],
        atol=1e-7,
    )
    np.testing.assert_allclose(
        joints.batched_positions[10],
        geo.VISUALIZATION_FROM_HAND[:3, :3] @ frame["hand"]["positions"][10],
        atol=1e-7,
    )
    np.testing.assert_allclose(
        e.surface.vertices,
        e.preview.fit.vertices_m @ geo.VISUALIZATION_FROM_HAND[:3, :3].T,
    )
    e._select_taxel_row(0)
    start = e.layout.reference.centers_m[0].copy()
    e._apply_selection_gizmo_event("start", start)
    show_frame(e, poll(2))
    assert e.selection_gizmo_dragging
    e._apply_selection_gizmo_event("end", start)
    frame["poll_id"] = 3
    show_frame(e, frame)
    live = e.surface
    change_field(e, e.mode_preview, True)
    assert e.surface is live
    e.receiver.active = False
    e.receiver.status = "Disconnected"
    e._update_live_mesh()
    assert e.surface is live and e.preview.fit is None
    assert not e.edit_closure.disabled and not e.preview_closure.disabled
    e.receiver.is_alive.return_value = False
    e._update_live()
    assert e.preview is None and e.surface is live
    change_field(e, e.mode_edit, True)
    assert e.surface is e.layout.surface is live
    change_field(e, e.soma_lod, "LOW")
    assert e.surface.vertices.shape == (718, 3)
    assert e.surface.joints == live.joints
    _, weights = e.surface.landmarks
    assert np.count_nonzero(weights) == 19
    assert not np.allclose(e.surface.vertices, e.static_hand.surface.vertices)
    change_field(e, e.edit_closure, 25)
    assert e.surface is e.static_hand.surface and e.preview_closure.value == 25


def test_preview_holds_last_pose_between_polls_and_after_disconnect(editor, clock):
    change_field(editor, editor.mode_preview, True)
    editor._set_closure(65)
    manual = rendered(editor)
    connect(editor)
    show_frame(editor, poll(1))
    live = rendered(editor)
    assert np.linalg.norm(live - manual, axis=1).max() > 0.01
    assert editor.preview_closure.disabled
    clock.monotonic.return_value += 1
    editor._update_live()
    np.testing.assert_array_equal(rendered(editor), live)
    assert "last tracked hand" in editor.static_note.content
    editor._disconnect()
    for mode in (editor.mode_edit, editor.mode_preview):
        change_field(editor, mode, True)
        np.testing.assert_array_equal(rendered(editor), live)
    assert not editor.preview_closure.disabled
    editor._restore_preview()
    np.testing.assert_array_equal(rendered(editor), manual)
    change_field(editor, editor.preview_closure, 35)
    assert editor.edit_closure.value == 35
    assert np.linalg.norm(rendered(editor) - manual, axis=1).max() > 0.01
    assert "last tracked hand" not in editor.static_note.content
