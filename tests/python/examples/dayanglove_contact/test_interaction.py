# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import socket
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dayanglove import receiver
from dayanglove.hand_interaction.controller import HandInteractionController, Workspace
from dayanglove.hand_interaction.layout import (
    NO_SENSOR_CHANNELS,
    PALM_CHANNELS,
    link_channels,
    sensor_layout,
)
from dayanglove.hand_interaction.pressure import ContactAreas, ContactPressureMap
from dayanglove.hand_interaction.mano_skin import ManoSkinDeformer, vertex_normals
from dayanglove.hand_interaction.retarget import (
    HandTargets,
    JointAngleRetargeter,
    TargetFilter,
)
from dayanglove.hand_interaction.stream import RightHandStream


def rotation_matrix():
    axis = np.array([0.3, 0.8, 0.5])
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(1.2) * cross + (1 - math.cos(1.2)) * (cross @ cross)


def test_retarget_recovers_finger_bends_and_ignores_rigid_pose_and_size(hand_joints):
    angles = np.array(
        [
            [0.2, 0.4, 0.3],
            [0.4, 0.8, 0.5],
            [0.7, 0.9, 0.6],
            [0.3, 0.6, 0.4],
            [0.5, 1.1, 0.8],
        ]
    )
    joints = hand_joints(angles)
    retargeter = JointAngleRetargeter()
    original = retargeter.retarget(joints)
    np.testing.assert_allclose(original.flexion, angles, atol=1e-7)
    np.testing.assert_allclose(original.spread, 0, atol=1e-7)
    for scale in (0.3, 3.4):
        transformed = joints @ rotation_matrix().T * scale + np.array([0.2, -0.4, 1.1])
        actual = retargeter.retarget(transformed)
        np.testing.assert_allclose(actual.flexion, original.flexion, atol=1e-7)
        np.testing.assert_allclose(actual.spread, original.spread, atol=1e-7)


def test_ninety_degree_middle_mcp_does_not_introduce_spread(hand_joints):
    angles = np.zeros((5, 3))
    angles[2, 0] = math.pi / 2
    joints = hand_joints(angles)
    for points in (joints, joints @ rotation_matrix().T + 0.5):
        target = JointAngleRetargeter().retarget(points)
        np.testing.assert_allclose(target.flexion[2], [math.pi / 2, 0, 0], atol=1e-7)
        assert target.spread[2] == pytest.approx(0, abs=1e-7)


def test_hyperextension_does_not_command_inward_flexion(hand_joints):
    joints = hand_joints(np.full((5, 3), -0.2))
    for points in (joints, joints @ rotation_matrix().T + 0.5):
        target = JointAngleRetargeter().retarget(points)
        np.testing.assert_allclose(target.flexion, 0, atol=1e-7)


def test_reference_rest_pose_commands_zero_joint_delta(hand_joints):
    neutral = hand_joints(np.full((5, 3), 0.15))
    retargeter = JointAngleRetargeter(reference_joints=neutral)
    result = retargeter.retarget(neutral)
    np.testing.assert_allclose(result.flexion, 0, atol=1e-7)
    np.testing.assert_allclose(result.spread, 0, atol=1e-7)


def test_thumb_opposition_increases_toward_palm_and_is_rotation_invariant(hand_joints):
    neutral = hand_joints()
    retargeter = JointAngleRetargeter(thumb_opposition=True, reference_joints=neutral)
    values = []
    for angle in (0, 0.25, 0.6):
        bends = np.zeros((5, 3))
        bends[0, 0] = angle
        joints = hand_joints(bends)
        result = retargeter.retarget(joints)
        rotated = retargeter.retarget(joints @ rotation_matrix().T + 0.5)
        assert rotated.spread[0] == pytest.approx(result.spread[0])
        values.append(result.spread[0])
    assert values[0] == pytest.approx(0)
    assert values[0] < values[1] < values[2] <= 1.2


def test_mano_skin_uses_measured_body_delta_and_preserves_bind_geometry():
    vertices = np.array([[0, 0, 0], [0.2, 0.1, 0], [0.3, 0.1, 0]])
    weights = np.zeros((3, 16))
    weights[0, 0], weights[1, 1] = 1, 1
    weights[2, 0], weights[2, 1] = 0.5, 0.5
    centers = np.zeros((5, 3, 3))
    centers[1, 0] = (0.1, 0, 0)
    model = SimpleNamespace(
        vertices_scene_m=vertices,
        weights=weights,
        bone_frames=np.tile(np.eye(3), (5, 3, 1, 1)),
        bone_centers_m=centers,
    )
    deformer = ManoSkinDeformer(model)
    quaternions = np.zeros((5, 3, 4))
    quaternions[..., 0] = 1
    state = dict(
        phalanx_centers_m=centers.copy(),
        phalanx_orientations_wxyz=quaternions,
        palm_center_m=np.zeros(3),
        palm_orientation_wxyz=[1, 0, 0, 0],
    )
    np.testing.assert_allclose(deformer.deform(state), vertices, atol=1e-12)
    theta = math.pi / 2
    quaternions[1, 0] = (math.cos(theta / 2), 0, 0, math.sin(theta / 2))
    rotated = deformer.deform(state)
    np.testing.assert_allclose(rotated[0], vertices[0], atol=1e-12)
    np.testing.assert_allclose(rotated[1], [0, 0.1, 0], atol=1e-12)
    np.testing.assert_allclose(rotated[2], [0.15, 0.15, 0], atol=1e-12)
    state["targets_rad"] = np.full((5, 3), 100.0)
    np.testing.assert_allclose(deformer.deform(state), rotated, atol=1e-12)


def test_mano_smooth_normals_are_finite_and_follow_winding():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    normals = vertex_normals(vertices, np.array([[0, 1, 2]]))
    np.testing.assert_allclose(normals, np.tile([0, 0, 1], (3, 1)))


@pytest.mark.parametrize("corruption", ["shape", "nan", "zero_bone", "collapsed_palm"])
def test_malformed_or_degenerate_joints_are_rejected(hand_joints, corruption):
    points = hand_joints()
    if corruption == "shape":
        points = points[:20]
    elif corruption == "nan":
        points[8, 0] = np.nan
    elif corruption == "zero_bone":
        points[8] = points[7]
    else:
        points[5] = points[17]
    with pytest.raises(ValueError):
        JointAngleRetargeter().retarget(points)


def test_filter_time_constant_is_independent_of_update_rate():
    target = HandTargets(np.full((5, 3), 0.9), np.full(5, 0.1))
    fast, slow = TargetFilter(), TargetFilter()
    for _ in range(100):
        fast.advance(target, 0.001)
    for _ in range(10):
        slow.advance(target, 0.01)
    np.testing.assert_allclose(fast.value.flexion, slow.value.flexion, atol=1e-12)
    np.testing.assert_allclose(fast.value.spread, slow.value.spread, atol=1e-12)


def test_channel_atlas_covers_only_supplied_sensor_sites():
    channels = [site.channel for site in sensor_layout()]
    assert len(channels) == len(set(channels))
    assert set(channels) == set(range(210)) - set(NO_SENSOR_CHANNELS)
    assert link_channels()[4, 0] == (2,)
    assert {13, 27, 41} <= set(link_channels()[4, 2])
    assert {171, 185, 199} <= set(link_channels()[0, 0])
    assert set(PALM_CHANNELS).isdisjoint(
        channel for values in link_channels().values() for channel in values
    )


def test_force_area_pressure_conversion_and_force_conservation():
    pressure_map = ContactPressureMap()
    forces = np.zeros((5, 3))
    forces[1, 2] = 12.0
    pressure = pressure_map.project(forces, palm_force_n=3.6)
    np.testing.assert_allclose(pressure[list(link_channels()[1, 2])], 100.0)
    np.testing.assert_allclose(pressure[list(PALM_CHANNELS)], 3.0)
    np.testing.assert_array_equal(pressure[list(NO_SENSOR_CHANNELS)], 0)
    all_forces = np.arange(15).reshape(5, 3) * 0.4
    pressure = pressure_map.project(all_forces, palm_force_n=5.7)
    represented_force = float(np.dot(pressure, pressure_map.channel_area_m2)) * 1000
    assert represented_force == pytest.approx(all_forces.sum() + 5.7)
    for (finger, segment), channels in link_channels().items():
        represented = (
            pressure[list(channels)]
            @ pressure_map.channel_area_m2[list(channels)]
            * 1000
        )
        assert represented == pytest.approx(all_forces[finger, segment])


@pytest.mark.parametrize("value", [0, -1, math.inf, math.nan])
def test_contact_area_must_be_positive_and_finite(value):
    with pytest.raises(ValueError):
        ContactAreas(phalanx_m2=value)


@pytest.mark.parametrize(
    "forces,palm",
    [
        (np.full((5, 3), -1), 0),
        (np.zeros((5, 3)), -1),
        (np.zeros((5, 2)), 0),
        (np.full((5, 3), np.nan), 0),
    ],
)
def test_invalid_contact_forces_are_rejected(forces, palm):
    with pytest.raises(ValueError):
        ContactPressureMap().project(forces, palm)


def deliver(stream, sender, frame):
    before = stream.summary()["counts"].get("datagrams", 0)
    payload = frame if isinstance(frame, bytes) else frame.SerializeToString()
    sender.sendto(payload, stream.address)
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        sample = stream.poll()
        if stream.summary()["counts"].get("datagrams", 0) > before:
            return sample
        time.sleep(0.001)
    pytest.fail("Loopback UDP datagram was not consumed")


def test_udp_stream_selects_right_hand_and_preserves_adc_and_protocol_guards(
    make_frame,
):
    with (
        RightHandStream(port=0) as stream,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender,
    ):
        assert deliver(stream, sender, make_frame(hand=1)) is None
        valid = deliver(stream, sender, make_frame(sequence=2))
        assert valid.glove_id == "R-TEST"
        assert valid.sequence == 2 and valid.simulation
        assert valid.joints21.shape == (21, 3)
        assert valid.mano_pose45.shape == (15, 3)
        np.testing.assert_array_equal(valid.raw_adc, np.arange(210))
        assert deliver(stream, sender, make_frame(sequence=1)).sequence == 2
        assert deliver(stream, sender, b"invalid protobuf").sequence == 2
        assert (
            deliver(
                stream, sender, make_frame(sequence=3, session_id="other-sender")
            ).sequence
            == 2
        )
        counts = stream.summary()["counts"]
        assert counts["out_of_order_or_duplicate"] == 1
        assert counts["invalid"] == 1
        assert counts["other_stream"] == 1


def test_udp_stream_rejects_unselected_right_glove(make_frame):
    with (
        RightHandStream(port=0, glove_id="EXPECTED") as stream,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender,
    ):
        assert deliver(stream, sender, make_frame()) is None
        assert deliver(stream, sender, make_frame(hand=1)) is None
        selected = deliver(
            stream,
            sender,
            make_frame(glove_id="EXPECTED", session_id="selected-session"),
        )
        assert selected.glove_id == "EXPECTED"
        assert stream.summary()["counts"]["filtered"] == 2


def test_udp_preserves_sender_and_local_receiver_clock_metadata(make_frame):
    with (
        RightHandStream(port=0) as stream,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender,
    ):
        before = time.monotonic_ns()
        sample = deliver(
            stream,
            sender,
            make_frame(
                frame_number=123,
                monotonic_ns=456789,
                received_unix_ns=1796000000000000000,
            ),
        )
        assert sample.frame_number == 123
        assert sample.source_monotonic_ns == 456789
        assert sample.source_received_unix_ns == 1796000000000000000
        assert before <= sample.received_ns <= time.monotonic_ns()


def test_demo_arms_only_after_observing_an_open_valid_hand(hand_joints):
    import importlib.util
    from repo_paths import repo_root

    spec = importlib.util.spec_from_file_location(
        "_contact_demo_lifecycle", repo_root() / "examples/dayanglove_contact/run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    demo = module.BottleDemo.__new__(module.BottleDemo)
    demo.controller = SimpleNamespace(retargeter=JointAngleRetargeter())
    assert demo.is_open_sample(SimpleNamespace(joints21=hand_joints()))
    assert not demo.is_open_sample(
        SimpleNamespace(joints21=hand_joints(np.full((5, 3), 0.6)))
    )
    assert not demo.is_open_sample(SimpleNamespace(joints21=np.zeros((21, 3))))
    assert not demo.is_open_sample(SimpleNamespace(joints21=None))
    assert not demo.is_open_sample(None)


def test_tactile_only_packet_clears_old_pose_and_stale_packet_opens_controller(
    make_frame, monkeypatch
):
    clock_ns = [1_000_000_000]
    monkeypatch.setattr(receiver.time, "monotonic_ns", lambda: clock_ns[0])

    class Backend:
        def set_targets(self, flexion, wrist, *, spread_5):
            self.flexion = flexion.copy()
            self.wrist = wrist.copy()

    backend = Backend()
    controller = HandInteractionController(backend, [0, 0, 1])
    with (
        RightHandStream(port=0, stale_after=0.35) as stream,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender,
    ):
        sample = deliver(stream, sender, make_frame())
        controller.command(sample, 0.1)
        assert controller.signal_valid
        invalid = make_frame(
            sequence=2, pose_valid=False, mano_pose45=[], joints21_xyz_m=[]
        )
        tactile_only = deliver(stream, sender, invalid)
        assert tactile_only.joints21 is None and tactile_only.mano_pose45 is None
        np.testing.assert_array_equal(tactile_only.raw_adc, np.arange(210))
        controller.command(tactile_only, 0.1)
        assert not controller.signal_valid
        controller.filter.value = HandTargets(np.ones((5, 3)), np.zeros(5))
        clock_ns[0] += 400_000_000
        assert stream.poll() is None
        opened = controller.command(None, 1.0)
        assert np.max(opened.flexion) < 1e-8
        assert "stale" in controller.status.lower()
        np.testing.assert_array_equal(
            controller.pressure({"contact_forces_n": np.ones((5, 3))}), 0
        )


def test_controller_limits_translation_and_rejects_invalid_geometry(hand_joints):
    calls = []
    backend = SimpleNamespace(
        set_targets=lambda flexion, wrist, **kw: calls.append(
            (flexion.copy(), wrist.copy())
        )
    )
    controller = HandInteractionController(
        backend, [0, 0, 1], workspace=Workspace((-0.2, -0.1, 0.8), (0.2, 0.1, 1.4))
    )
    sample = SimpleNamespace(
        joints21=hand_joints(), simulation=False, glove_id="R-TEST", pose_source="model"
    )
    controller.command(sample, 0.1, velocity=(20, -20, 20))
    np.testing.assert_allclose(calls[-1][1], [0.2, -0.1, 1.4])
    assert controller.signal_valid
    sample.joints21 = np.zeros((21, 3))
    controller.command(sample, 0.1)
    assert not controller.signal_valid and controller.rejected_poses == 1
    np.testing.assert_array_equal(
        controller.pressure({"contact_forces_n": np.ones((5, 3))}), 0
    )
