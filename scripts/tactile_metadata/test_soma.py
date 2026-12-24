# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SOMA editor round trips, OpenXR conventions and live preview scheduling."""

import json
import os
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from tactile_metadata_editor import cli, geometry as geo, sdk, storage
from tactile_metadata_editor.document import (
    DEFAULT_OPENXR_SEGMENT_POSES,
    MeshDocument,
    State,
)

s = pytest.importorskip("isaaccapture.schema")
from isaaccapture.soma.fitting import FrameFit, FrameFitter  # noqa: E402
from isaaccapture.tactile import soma_hand_asset_ref  # noqa: E402
from tactile_metadata_editor.soma_editor import SomaEditor  # noqa: E402
from tactile_metadata_editor.soma_preview import SomaPreview  # noqa: E402


@pytest.mark.parametrize("new_layout", [True, False])
def test_cli_uses_default_soma_assets(new_layout, tmp_path, monkeypatch):
    monkeypatch.delenv("SOMA_ASSETS", raising=False)
    argv = ["--soma"] if new_layout else ["--metadata", str(tmp_path / "right.tlay")]
    monkeypatch.setattr("sys.argv", ["editor", *argv])
    with patch("tactile_metadata_editor.soma_editor.SomaEditor") as editor:
        assert cli.main() == 0
    assert editor.call_args.args[2] is None
    editor.return_value.run.assert_called_once()


def test_cli_local_assets_only_apply_in_soma_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("SOMA_ASSETS", str(tmp_path))
    with (
        patch("tactile_metadata_editor.soma_editor.SomaEditor") as soma,
        patch("tactile_metadata_editor.ui.Editor") as skeleton,
    ):
        monkeypatch.setattr("sys.argv", ["editor"])
        assert cli.main() == 0
        skeleton.return_value.run.assert_called_once()
        soma.assert_not_called()
        monkeypatch.setattr("sys.argv", ["editor", "--soma"])
        assert cli.main() == 0
        assert soma.call_args.args[2] == str(tmp_path)
        override = tmp_path / "override"
        monkeypatch.setattr("sys.argv", ["editor", "--soma-assets", str(override)])
        assert cli.main() == 0
        assert soma.call_args.args[2] == override


def poll(i, key=None):
    joints = np.array(DEFAULT_OPENXR_SEGMENT_POSES)
    hand = dict(
        positions=joints[:, :3], orientations=joints[:, 3:], is_valid=np.ones(26, bool)
    )
    return dict(
        poll_id=i,
        read_time=1.0,
        force_time=1.0,
        hand=hand,
        metadata=key,
        forces=np.zeros((18, 3)),
    )


@pytest.fixture
def clock():
    with patch("tactile_metadata_editor.soma_preview.time") as clock:
        clock.monotonic.return_value = 1.0
        yield clock


def test_pick_nearest_forward_hit_and_shared_edge():
    model = SimpleNamespace(
        reference_vertices_m=np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, -1]]
        ),
        faces=np.array([[0, 1, 4], [0, 1, 2], [3, 2, 1]]),
    )
    assert geo.pick_mesh(([0.5, 0.5, 1], [0, 0, -1]), model) == (1, (0.5, 0.5))
    assert geo.pick_mesh(([0.2, 0.3, 1], [0, 0, -2]), model) == (1, (0.2, 0.3))
    assert geo.pick_mesh(([0.2, 0.3, 1], [0, 0, 1]), model) is None


def test_landmarks_are_wrist_local_and_in_finger_order():
    hand = poll(0)["hand"]
    positions = np.tile([1.0, 2.0, 3.0], (26, 1))
    positions[:, 0] += np.arange(26) - 1
    hand["orientations"][1] = [0, 0, 2**-0.5, 2**-0.5]
    hand["is_valid"][7] = False
    positions[7] = np.nan
    points, weights, wrist = sdk.to_landmarks(
        positions, hand["orientations"], hand["is_valid"]
    )
    assert points.shape == (21, 3) and weights.shape == (21,)
    np.testing.assert_allclose(points[[0, 1, 4, 5, 6, 20], 1], [0, -1, -4, 0, -7, -24])
    np.testing.assert_allclose(wrist[:3, 3], [1, 2, 3])
    assert weights[5] == 0 and weights.sum() == 20
    hand["is_valid"][1] = False
    with pytest.raises(ValueError, match="Wrist"):
        sdk.to_landmarks(positions, hand["orientations"], hand["is_valid"])


@pytest.fixture
def taxel():
    return s.MeshTaxel(
        s.BarycentricBinding(42, (0.2, 0.3), (1, 0)), s.RectangleFootprint(0.004, 0.002)
    )


def test_bad_json_and_failed_export_preserve_existing_file(
    tmp_path, monkeypatch, taxel
):
    doc = MeshDocument(soma_hand_asset_ref("right"), [taxel])
    path = tmp_path / "layout.json"
    storage.save_mesh(path, doc)
    obj = json.loads(path.read_bytes())
    obj["mesh"]["taxels"][0]["footprint_type"] = "Circle"
    path.write_text(json.dumps(obj))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Rectangle"):
        storage.load_mesh(path, Mock(), "right")
    monkeypatch.setattr(s, "TRACKER_METADATA_MAX_SIZE", 1)
    with pytest.raises(ValueError, match="exceeds"):
        storage.export_mesh(path, doc, Mock(), "right")
    assert path.read_bytes() == before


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
    storage.save_mesh(path, MeshDocument(soma_hand_asset_ref("right"), [taxel]))
    obj = json.loads(path.read_bytes())
    obj["mesh"]["taxels"][0][section][field] = value
    with pytest.raises(ValueError, match="numeric"):
        storage._parse_mesh(obj)


def test_live_polls_reuse_the_snapshot_and_refresh_data(taxel):
    # The layout fits the metadata limit, but its frame exceeds the tracker default.
    count = 1400
    mesh = s.MeshTactileLayout(soma_hand_asset_ref("right"), [taxel] * count)
    snapshot = s.TactileLayoutMetadata(mesh)
    assert len(snapshot.to_bytes()) <= s.TRACKER_METADATA_MAX_SIZE
    connection = Mock()
    with (
        patch("isaaccapture.deviceio_session.DeviceIOSession") as sessions,
        patch("isaaccapture.oxr.OpenXRSession"),
        patch("isaaccapture.deviceio_trackers.HandTracker") as hand,
        patch("isaaccapture.deviceio_trackers.TactileLayoutTracker") as tracker,
        patch("tactile_metadata_editor.sdk.time") as clock,
    ):
        clock.monotonic.side_effect = [1.0, 2.0, 3.0]
        session = sessions.run.return_value.__enter__.return_value
        session.update.side_effect = [None, None, None, RuntimeError("end of stream")]
        hand.return_value.get_right_hand.return_value = SimpleNamespace(
            joints=s.HandJoints()
        )
        tracker.return_value.get_metadata.return_value = snapshot
        values = np.tile(np.array([1, 2, 3], np.float32), (count, 1))
        first = s.TactileDataArray(values)
        tracker.return_value.get_data.side_effect = [
            first,
            first,
            s.TactileDataArray(values),
        ]
        sdk.live(connection, dict(soma=True, side="right", collection="glove"))
    assert tracker.call_args.args == ("glove",)
    capacity = tracker.call_args.kwargs["max_flatbuffer_size"]
    assert len(first.to_bytes()) <= capacity
    tracker.return_value.get_metadata.assert_called_once_with(session)
    assert hand.return_value.get_right_hand.call_count == 3
    assert tracker.return_value.get_data.call_count == 3
    frames = [
        json.loads(call.args[0])["frame"]
        for call in connection.send_bytes.call_args_list[:3]
    ]
    assert [f["force_time"] for f in frames] == [1.0, 1.0, 3.0]
    frame = frames[1]
    assert frame["poll_id"] == 2 and len(frame["hand"]["positions"]) == 26
    assert frame["metadata"] == sdk.layout_key(mesh)
    assert frame["forces"] == values.tolist()
    connection.close.assert_called_once()


def test_only_latest_pending_poll_runs_and_old_results_are_discarded(clock):
    model = SimpleNamespace(hand_side="right")
    with (
        closing(SomaPreview(model)) as preview,
        patch.object(FrameFitter, "from_model") as build,
    ):
        fit = build.return_value.fit
        fit.side_effect = lambda p, w, side, i: FrameFit(side, i)
        preview.update(poll(1), "key", 18)
        preview._running.result(timeout=5)
        with patch.object(preview._running, "done", return_value=False):
            preview.update(poll(2), "key", 18)
            preview.update(poll(3), "key", 18)
        preview.update(poll(3), "key", 18)
        assert preview.fit.frame_id == 1 and preview.forces is None
        preview._running.result(timeout=5)
        preview.reset()
        preview.update(poll(3), "key", 18)
        assert preview.fit is None
        assert [call.args[3] for call in fit.call_args_list] == [1, 3]
        build.assert_called_once_with(model)


@pytest.fixture
def editor():
    if not os.getenv("SOMA_ASSETS"):
        pytest.skip("requires pinned SOMA-X assets")
    args = SimpleNamespace(side="right", port=0, metadata=None)
    window = SomaEditor(State(), args, os.environ["SOMA_ASSETS"])
    try:
        tri = window._triangle(42)
        normal = geo.unit(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
        event = SimpleNamespace(
            ray_origin=window.view @ (tri.mean(0) + normal * 1e-5),
            ray_direction=window.view @ -normal,
        )
        window._handle_pick(event)
        yield window
    finally:
        window._disconnect()
        window.server.stop()


def test_move_projects_width_axis_onto_destination_face(editor):
    editor.action.value = "Move"
    axis = editor.reference.basis[0, :, 0]
    event = SimpleNamespace(ray_origin=np.zeros(3), ray_direction=np.ones(3))
    with patch.object(geo, "pick_mesh", return_value=geo.MeshAnchor(7, (0.3, 0.3))):
        editor._handle_pick(event)
    normal = editor.reference.basis[0, :, 2]
    expected = geo.unit(axis - normal * (normal @ axis))
    np.testing.assert_allclose(editor.reference.basis[0, :, 0], expected, atol=1e-6)
    editor._edit_rows("delete")
    assert not editor.document.taxels


def test_live_edit_export_and_reopen(tmp_path, editor, clock):
    for _ in range(17):
        editor._edit_rows("clone")
    editor.angle.value = 35.0
    editor.size.value = (5.0, 2.0)
    editor._apply()
    editor.size.value = (1e-60, 2.0)
    with pytest.raises(ValueError, match="dimensions"):
        editor._apply()
    editor._edit_rows("earlier")
    assert editor.index == 16
    editor._edit_rows("later")
    key, model = editor.key, editor.model
    editor.path.value = str(tmp_path / "hand.json")
    for ext in (".json", ".tlay"):
        editor._save(ext)
        editor._open(editor.path.value, "right")
        editor._select(17)
        assert editor.angle.value == pytest.approx(35)
        assert editor.key == key and editor.bindings.rows[17] == 42
        np.testing.assert_allclose(editor.bindings.sizes_m[17], [0.005, 0.002])
        with pytest.raises(ValueError, match="hand side"):
            editor._open(editor.path.value, "left")
        assert editor.model is model and editor.key == key
    editor._draw()
    with patch.object(sdk, "Receiver"):
        editor._connect()
    editor.receiver.active = True

    def update(frame):
        editor.receiver.latest = frame
        editor._update_live()
        editor.preview._running.result(timeout=10)
        editor._update_live()
        editor._draw()
        return editor.preview.fit

    bent = poll(2, key)
    bent["read_time"] = 1.2
    clock.monotonic.return_value = 1.2
    bent["hand"]["positions"][9:11, 1] -= 0.035
    bent["forces"][17, 2] = 30
    with patch.object(
        FrameFitter, "fit", autospec=True, side_effect=FrameFitter.fit
    ) as fit:
        first = update(poll(1, key))
        second = update(bent)
    assert [call.args[-1] for call in fit.call_args_list] == [1, 2]
    assert all(call.args[1].shape == (21, 3) for call in fit.call_args_list)
    assert (first.frame_id, second.frame_id) == (1, 2)
    assert first.vertices_m.shape == second.vertices_m.shape == (2859, 3)
    assert first.joints_m.shape == second.joints_m.shape == (25, 3)
    assert model.faces.shape == (5692, 3) and first.faces is second.faces is model.faces
    centers = [editor._frames(f.vertices_m).centers_m[17] for f in (first, second)]
    assert np.linalg.norm(centers[1] - centers[0]) > 1e-6
    colors = editor.markers.batched_colors
    np.testing.assert_array_equal(colors[17], [255, 0, 0])
    assert (colors[:17, 2] == 255).all()
    editor.redraw = False
    editor._update_live()
    assert not editor.redraw
    clock.monotonic.return_value = 1.5
    editor._update_live()
    assert editor.redraw and editor.preview.fit is second
    assert editor.preview.forces is None
    mismatch = poll(3, "different")
    mismatch["read_time"] = mismatch["force_time"] = 1.5
    assert update(mismatch) and editor.preview.forces is None
    assert "matching tactile metadata" in editor.preview.status
    clock.monotonic.return_value = 2.1
    editor._update_live()
    assert editor.preview.fit is editor.preview.forces is None
    lost = poll(4, key)
    lost["read_time"] = 2.1
    lost["hand"]["is_valid"][1] = False
    editor.receiver.latest = lost
    editor._update_live()
    assert "Wrist" in editor.preview.status
