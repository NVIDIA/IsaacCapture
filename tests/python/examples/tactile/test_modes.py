# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check fingertip placement and the paired hand and force samples without a headset."""

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from isaaccapture.deviceio_trackers import TactileLayoutTracker, TactileTracker
from isaaccapture.schema import (
    TRACKER_METADATA_MAX_SIZE,
    HandJoint,
    MeshTactileLayout,
    SomaHandSide,
    SomaLod,
    TactileDataArray,
    TactileLayoutMetadata,
)
from isaaccapture.soma import SOMA_HAND_SHA256, SOMA_VERSION, SomaHandLoader
from isaaccapture.tactile import mesh_binding
from isaaccapture_examples.tactile import feeder, hand_model, printer


def test_implicit_hand_skeleton_matches_explicit_mode():
    args, encoded = feeder.parse_args([])
    assert args.mode == "hand-skeleton"
    assert args.tracker_type is TactileTracker
    assert printer.parse_args([]).tracker_type is TactileTracker
    assert encoded == feeder.parse_args(["hand-skeleton"])[1]
    assert printer.parse_args(["hand-skeleton"]).tracker_type is TactileTracker


@pytest.mark.parametrize("side", ["left", "right"])
def test_lbs_pads_are_rigidly_bound_to_the_five_tips(side):
    meta = feeder.mock_hand_metadata(side)
    lbs = meta.geometry_mapping
    ids = meta.segment_source.joint_ids
    assert len(ids) == 26
    assert lbs.taxel_bind_poses.shape == (20, 7)
    for i, row in enumerate(lbs.taxel_segment_indices):
        tip = row[0]
        assert ids[tip] == HandJoint(5 + 5 * (i // 4))
        np.testing.assert_array_equal(lbs.taxel_segment_weights[i], [1, 0, 0, 0])
        joint, taxel = lbs.segment_bind_poses[tip], lbs.taxel_bind_poses[i]
        offset = taxel[:3] - joint[:3]
        local = hand_model.quat_rotate(hand_model.quat_conj(joint[3:]), offset)
        expected_mm = (-2 + 4 * (i % 2), -8, 8 + 4 * ((i // 2) % 2))
        np.testing.assert_allclose(np.asarray(local) * 1000, expected_mm, atol=1e-4)
        # Each pad faces away from the nail, along the tip's -Y axis.
        palmar = hand_model.quat_rotate(joint[3:], (0, -1, 0))
        normal = hand_model.quat_rotate(taxel[3:], (0, 0, 1))
        np.testing.assert_allclose(normal, palmar, atol=1e-6)


@pytest.mark.parametrize("side", ["left", "right"])
def test_soma_pads_need_no_asset_or_metadata_file(side):
    args, encoded = feeder.parse_args(["soma", "--side", side])
    assert args.tracker_type is TactileLayoutTracker
    assert printer.parse_args(["soma"]).tracker_type is TactileLayoutTracker
    layout = TactileLayoutMetadata.from_bytes(encoded).mesh
    assert layout.asset.version == SOMA_VERSION == "v0.3.1"
    assert layout.asset.geometry_sha256 == SOMA_HAND_SHA256
    assert layout.asset.lod == SomaLod.MID
    assert layout.asset.hand_side == getattr(SomaHandSide, side.upper())
    assert len(layout.taxels) == 20
    np.testing.assert_allclose(mesh_binding.prepare_bindings(layout).sizes_m, 0.003)


@pytest.mark.parametrize("side", ["left", "right"])
def test_soma_fingers_and_pads_follow_the_feeder(side):
    assets = os.getenv("SOMA_ASSETS")
    if not assets:
        pytest.skip("Set SOMA_ASSETS to check the v0.3.1 MID fingertip placements")
    from isaaccapture.soma.fitting import FrameFitter, to_landmarks
    from scipy.spatial.transform import Rotation

    model = SomaHandLoader(assets).load(side, global_scale=1.12)
    fitter = FrameFitter.from_model(model, steps=10)
    pads = mesh_binding.prepare_bindings(feeder.mock_soma_metadata(side).mesh)

    def directions(chains):
        bones = np.diff(chains, axis=1)
        return bones / np.linalg.norm(bones, axis=2, keepdims=True)

    # Start in a fist and jump to an open hand before closing it again.
    for i, phase in enumerate([0.5, 0, 0.25, 0.5]):
        hand, _ = feeder.mock_frame(side, phase)
        points, weights, _ = to_landmarks(
            hand.positions, hand.orientations, hand.is_valid
        )
        fit = fitter.fit(points, weights, side, i)
        assert fit.error is None
        target = directions(points[5:].reshape(4, 4, 3))
        # SOMA also has a metacarpal at the start of each long finger.
        fitted = directions(fit.joints_m[5:].reshape(4, 5, 3)[:, 1:])
        assert ((target * fitted).sum(axis=2) > np.cos(np.deg2rad(7))).all()
        frames = mesh_binding.reconstruct(
            fit.vertices_m, fit.faces, pads.rows, pads.uv, pads.tangents
        )
        assert frames.valid.all()
        centers = frames.centers_m.reshape(5, 4, 3)
        offsets = centers - fit.joints_m[4::5, None]
        assert np.linalg.norm(offsets, axis=2).max() < 0.020
        if phase == 0:
            # Four 3 mm pads with 4 mm pitch on each open fingertip.
            edges = centers[:, [1, 3, 3, 2]] - centers[:, [0, 1, 2, 0]]
            np.testing.assert_allclose(
                np.linalg.norm(edges, axis=2), 0.004, atol=0.0003
            )
            np.testing.assert_allclose(
                (edges[:, 0] * edges[:, 3]).sum(axis=1), 0, atol=2e-6
            )
            palmar = -Rotation.from_quat(hand.orientations[5::5]).as_matrix()[:, :, 1]
            normals = frames.basis[:, :, 2].reshape(5, 4, 3)
            assert ((normals * palmar[:, None]).sum(axis=2) > 0.7).all()


@pytest.mark.parametrize("side", ["left", "right"])
def test_open_close_cycle_and_all_normal_forces(side):
    for phase, expected in [(0, 0), (0.25, 10), (0.5, 20), (0.75, 10), (1, 0)]:
        joints, data = feeder.mock_frame(side, phase)
        assert joints.positions.shape == (26, 3)
        assert joints.is_valid.all() and (joints.radii > 0).all()
        np.testing.assert_allclose(
            np.linalg.norm(joints.orientations, axis=1), 1, atol=1e-6
        )
        assert data.taxel_forces.shape == (20, 3)
        np.testing.assert_array_equal(data.taxel_forces[:, :2], 0)
        np.testing.assert_allclose(data.taxel_forces[:, 2], expected)
        wrist = joints.positions[HandJoint.WRIST]
        reach = np.linalg.norm(joints.positions[10::5] - wrist, axis=1)
        if phase == 0:
            open_reach = reach
        elif phase == 0.5:
            assert (reach < open_reach - 0.03).all()


@pytest.mark.parametrize("mode", ["hand-skeleton", "soma"])
def test_feeder_publishes_hand_and_forces_on_the_same_tick(mode):
    events = []

    def tracker(collection, identifier, capacity):
        mock = MagicMock()
        mock.push.side_effect = lambda session, data: events.append((collection, data))
        return mock

    with (
        patch.object(feeder, "time") as clock,
        patch.object(feeder, "TensorPushTracker", side_effect=tracker),
        patch.object(feeder, "CloudXRLauncher"),
        patch.object(feeder, "DeviceIOSession") as sessions,
        patch.object(feeder, "OpenXRSession") as xr,
    ):
        now = 0.0

        def advance(seconds):
            nonlocal now
            now += seconds

        clock.monotonic.side_effect = lambda: now
        clock.sleep.side_effect = advance
        sessions.get_required_extensions.return_value = ["tensor", "clock"]
        xr.get_hand_push_extensions.return_value = ["hand", "clock"]
        xr.return_value.__enter__.return_value.push_hand.side_effect = (
            lambda side, hand: events.append((side, hand))
        )
        args = [
            mode,
            "--side",
            "left",
            "--rate",
            "4",
            "--period",
            "1",
            "--duration",
            "1.25",
            "--collection-id",
            "glove",
        ]
        assert feeder.main(["feeder", *args]) == 0
        assert sorted(xr.call_args.args[1]) == ["clock", "hand", "tensor"]
    assert [key for key, _ in events] == ["left", "glove/metadata", "glove"] + [
        "left",
        "glove",
    ] * 3 + ["left", "glove/metadata", "glove"]
    metadata = feeder.parse_args(args)[1]
    assert events[1][1] == events[-2][1] == metadata
    hands = [item for key, item in events if key == "left"]
    forces = [item for key, item in events if key == "glove"]
    for i, (hand, data) in enumerate(zip(hands, forces, strict=True)):
        expected, sample = feeder.mock_frame("left", i / 4)
        np.testing.assert_array_equal(hand.positions, expected.positions)
        assert data == sample.to_bytes()


def test_printer_accepts_large_soma_force_frames(tmp_path):
    mesh = feeder.mock_soma_metadata("right").mesh
    layout = TactileLayoutMetadata(MeshTactileLayout(mesh.asset, mesh.taxels * 70))
    frame = TactileDataArray(np.zeros((layout.taxel_count, 3), np.float32))
    assert len(layout.to_bytes()) <= TRACKER_METADATA_MAX_SIZE
    with (
        patch(
            "isaaccapture_examples.tactile.common.TactileLayoutTracker",
            wraps=TactileLayoutTracker,
        ) as tracker,
        patch.object(
            printer.CloudXRLauncher, "launch_context", side_effect=KeyboardInterrupt
        ),
    ):
        printer.main(["printer", "soma", "--output", str(tmp_path / "large.mcap")])
    assert (
        TactileLayoutTracker.DEFAULT_MAX_FLATBUFFER_SIZE
        < len(frame.to_bytes())
        <= tracker.call_args.kwargs["max_flatbuffer_size"]
    )


def test_printer_reports_uniform_normal_force_and_keeps_generic_vectors(capsys):
    _, data = feeder.mock_frame("right", 0.5)
    printer.print_frame(0.5, 1, data.taxel_forces)
    assert "20 taxels, each Fz = 20.00 N" in capsys.readouterr().out
    printer.print_frame(None, 2, np.array([[1, 2, 3], [4, 5, 6]]))
    assert "(1.00, 2.00, 3.00) ... (4.00, 5.00, 6.00)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "command",
    [
        "soma --joints 8",
        "hand-skeleton --taxels 10",
        "soma --triangles 42",
        "soma --period 0",
        "--period nan",
        "--duration -1",
        "--rate inf",
        "soma --rate 1 --period 0.5",
        "hand-skeleton --metadata-interval 0",
    ],
)
def test_bad_arguments_fail_before_starting_runtime(command):
    with pytest.raises(SystemExit) as error:
        feeder.parse_args(command.split())
    assert error.value.code == 2
