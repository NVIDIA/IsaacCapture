# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The ten Human-1M observation fields, computed from hand-built brackets with known transforms."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

from recording_service import NumericSample, PixelFormat, VideoSample
from recording_service.human1m_align import Bracket, Row
from recording_service.human1m_fields import (
    HAND_LABEL_FIELDS,
    JOINT_SLOTS,
    MANUS,
    PICO,
    SIDES,
    HandEvidence,
    Human1MError,
    Human1MInputs,
    interpolate,
    source_gaps,
)
from recording_service.human1m_recorder import Human1MDataRecorder

QUALIFIED_ORDER = [
    "head_camera_extrinsics",
    "controller_to_glove_offsets",
    "joint_basis",
    "hand_visibility_and_confidence",
]


def rigid(translation=(0.0, 0.0, 0.0), rotvec=(0.0, 0.0, 0.0)) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    out[:3, 3] = translation
    return out


#: A pose that is exactly the identity, which is a valid pose like any other.
TRACKED = np.eye(4)


class StandInFrame:
    """Records the writes the recorder makes to one frame."""

    def __init__(self) -> None:
        self.fields: dict = {}
        self.discarded = False

    def write(self, name, value) -> bool:
        self.fields[name] = np.array(value, dtype=np.float64)
        return True

    def end(self) -> bool:
        return True

    def discard(self) -> None:
        self.discarded = True


def driven(row, inputs, frame=None, findings=None):
    """Run the recorder's own ``_deliver`` for ``row`` against stand-ins; ``(frame, findings)``."""
    frame = StandInFrame() if frame is None else frame
    findings = [] if findings is None else findings
    recorder = object.__new__(Human1MDataRecorder)
    recorder.__dict__.update(
        _inputs=inputs,
        _reference=inputs.reference_view,
        _rows=0,
        _head_T_camera=None if inputs.head_T_camera is None else np.asarray(inputs.head_T_camera, np.float64),
        _glove={s: np.asarray(m, np.float64) for s, m in (inputs.controller_T_glove or {}).items()},
        _basis=None if inputs.joint_basis is None else np.asarray(inputs.joint_basis, np.float64),
        _shard=SimpleNamespace(emit=lambda code, message, **where: findings.append((code, message, where))),
        _episode=None,
        _begin_frame=lambda _row: frame,
        _write_image=lambda name, image: None,
    )
    recorder._deliver(row)
    return frame, findings


def observation_fields(row, inputs) -> dict:
    """The values the recorder writes for ``row``, by field name."""
    return driven(row, inputs)[0].fields


def sample(source: str, t: float, fields: dict, seq: int | None = None) -> NumericSample:
    return NumericSample(source, t, t, fields, source_sequence=seq)


def joint_poses() -> np.ndarray:
    """25 distinct glove joint transforms: translation (slot, 2*slot, 3*slot) / 100."""
    poses = np.stack([np.eye(4)] * 25)
    for slot in range(25):
        poses[slot, :3, 3] = np.array([1.0, 2.0, 3.0]) * slot / 100.0
    return poses


def pico_fields(head=None, left=None, right=None) -> dict:
    return {
        "head_pose": TRACKED if head is None else head,
        "left_pose": TRACKED if left is None else left,
        "right_pose": TRACKED if right is None else right,
    }


def glove_fields(poses=None, valid=None) -> dict:
    poses = joint_poses() if poses is None else poses
    valid = np.ones(25, bool) if valid is None else valid
    out = {}
    for side in SIDES:
        out[f"{side}_hand_pose"] = poses
        out[f"{side}_hand_joint_valid"] = valid
    return out


def exposure(continuity=("clock_mapping", 1), seq: int | None = 0) -> VideoSample:
    return VideoSample(
        "head",
        np.zeros((2, 2, 3), np.uint8),
        PixelFormat.RGB8,
        0.0,
        0.0,
        continuity=continuity,
        source_sequence=seq,
    )


def row(pico: Bracket | None, glove: Bracket | None, reference: VideoSample | None = None) -> Row:
    numeric = {}
    if pico is not None:
        numeric[PICO] = pico
    if glove is not None:
        numeric[MANUS] = glove
    return Row(0, 0.0, reference or exposure(), {}, numeric)


def exact(source: str, fields: dict) -> Bracket:
    return Bracket(sample(source, 0.0, fields), None, 0.0)


def evidence(mask=1, confidence=0.75):
    label = HandEvidence({s: mask for s in SIDES}, {s: confidence for s in SIDES})
    return lambda view, continuity, seq: label


def make_inputs(**overrides) -> Human1MInputs:
    kwargs = dict(
        head_T_camera=np.eye(4),
        controller_T_glove={s: np.eye(4) for s in SIDES},
        joint_basis=np.stack([np.eye(4)] * 21),
        hand_evidence=evidence(),
    )
    kwargs.update(overrides)
    return Human1MInputs(**kwargs)


def row_with(reference: VideoSample) -> Row:
    return row(exact(PICO, pico_fields()), exact(MANUS, glove_fields()), reference)


def default_row(**glove_kwargs) -> Row:
    return row(exact(PICO, pico_fields()), exact(MANUS, glove_fields(**glove_kwargs)))


# --- Human1MInputs.missing -------------------------------------------------------------------------------------


def test_missing_empty_when_everything_supplied():
    assert make_inputs().missing() == []


def test_missing_lists_everything_in_stable_order_on_bare_inputs():
    assert Human1MInputs().missing() == QUALIFIED_ORDER


@pytest.mark.parametrize(
    ("override", "name"),
    [
        ({"head_T_camera": None}, "head_camera_extrinsics"),
        ({"controller_T_glove": None}, "controller_to_glove_offsets"),
        ({"controller_T_glove": {"left": np.eye(4)}}, "controller_to_glove_offsets"),
        ({"joint_basis": None}, "joint_basis"),
        ({"hand_evidence": None}, "hand_visibility_and_confidence"),
    ],
)
def test_missing_reports_each_absent_input(override, name):
    assert make_inputs(**override).missing() == [name]


def test_missing_preserves_order_for_a_subset():
    inputs = make_inputs(hand_evidence=None, joint_basis=None, head_T_camera=None)
    assert inputs.missing() == ["head_camera_extrinsics", "joint_basis", "hand_visibility_and_confidence"]


def test_no_label_raises_and_receives_view_and_sequence():
    seen = []

    def source(view, continuity, seq):
        seen.append((view, continuity, seq))
        return None

    with pytest.raises(Human1MError, match="42"):
        driven(row_with(exposure(("clock_mapping", 3), 42)), make_inputs(hand_evidence=source))
    assert seen == [("head", ("clock_mapping", 3), 42)]


def test_same_sequence_with_different_continuity_gets_different_labels():
    labels = {
        ("clock_mapping", 1): HandEvidence({s: 1 for s in SIDES}, {s: 0.25 for s in SIDES}),
        ("clock_mapping", 2): HandEvidence({s: 0 for s in SIDES}, {s: 0.75 for s in SIDES}),
    }
    inputs = make_inputs(hand_evidence=lambda view, continuity, seq: labels.get(continuity))
    first = observation_fields(row_with(exposure(("clock_mapping", 1), 5)), inputs)
    second = observation_fields(row_with(exposure(("clock_mapping", 2), 5)), inputs)
    assert (first["left_hand_mask"], first["left_hand_confidence"]) == (1, np.float32(0.25))
    assert (second["left_hand_mask"], second["left_hand_confidence"]) == (0, np.float32(0.75))
    with pytest.raises(Human1MError):
        observation_fields(row_with(exposure(("clock_mapping", 9), 5)), inputs)


def test_view_ids_default_empty_and_hold_overrides():
    assert make_inputs().view_ids == {}
    assert make_inputs(view_ids={"head": "main"}).view_ids == {"head": "main"}


def test_label_missing_a_side_raises():
    label = HandEvidence({"left": 1}, {"left": 1.0, "right": 1.0})
    with pytest.raises(Human1MError):
        observation_fields(default_row(), make_inputs(hand_evidence=lambda v, c, s: label))
    label = HandEvidence({"left": 1, "right": 1}, {"left": 1.0})
    with pytest.raises(Human1MError):
        observation_fields(default_row(), make_inputs(hand_evidence=lambda v, c, s: label))


@pytest.mark.parametrize(("mask", "confidence"), [(0, 0.0), (1, 1.0), (0, 1.0)])
def test_label_range_boundaries_accepted(mask, confidence):
    out = observation_fields(default_row(), make_inputs(hand_evidence=evidence(mask, confidence)))
    assert out["left_hand_mask"] == mask
    assert out["right_hand_confidence"] == np.float32(confidence)


# --- identity chain ---


def test_identity_chain_shapes_and_dtypes():
    out = observation_fields(default_row(), make_inputs())
    expected = {
        "observation.state.camera_position": (3,),
        "observation.state.camera_rotation": (4,),
        "observation.state.hand_left_cam": (21, 3),
        "observation.state.hand_right_cam": (21, 3),
        "observation.state.hand_left_cam_rotation": (21, 4),
        "observation.state.hand_right_cam_rotation": (21, 4),
        "left_hand_mask": (),
        "right_hand_mask": (),
        "left_hand_confidence": (),
        "right_hand_confidence": (),
    }
    assert set(out) == set(expected)
    for key, shape in expected.items():
        assert np.asarray(out[key]).shape == shape, key


def test_identity_camera_equals_head_pose():
    head = rigid((1.0, 2.0, 3.0), (0.0, 0.0, 0.5))
    r = row(exact(PICO, pico_fields(head=head)), exact(MANUS, glove_fields()))
    out = observation_fields(r, make_inputs())
    np.testing.assert_allclose(out["observation.state.camera_position"], [1, 2, 3], atol=1e-6)
    expected_quat = Rotation.from_rotvec((0, 0, 0.5)).as_quat()
    np.testing.assert_allclose(out["observation.state.camera_rotation"], expected_quat, atol=1e-6)


def test_identity_joints_equal_chosen_slots():
    out = observation_fields(default_row(), make_inputs(hand_evidence=evidence(1, 0.6)))
    poses = joint_poses()
    expected = np.stack([poses[s, :3, 3] for s in JOINT_SLOTS])
    for side in SIDES:
        np.testing.assert_allclose(out[f"observation.state.hand_{side}_cam"], expected, atol=1e-6)
        rot = out[f"observation.state.hand_{side}_cam_rotation"]
        np.testing.assert_allclose(rot, np.tile([0, 0, 0, 1], (21, 1)), atol=1e-6)
        assert out[f"{side}_hand_mask"] == 1
        assert out[f"{side}_hand_confidence"] == pytest.approx(0.6, abs=1e-6)


def test_joint_slots_are_the_21_delivered_joints():
    assert len(JOINT_SLOTS) == 21
    assert len(set(JOINT_SLOTS)) == 21
    assert max(JOINT_SLOTS) < 25
    assert JOINT_SLOTS[0] == 0


def test_joint_basis_applied_per_delivered_joint():
    basis = np.stack([rigid((0.0, 0.0, n / 1000.0)) for n in range(21)])
    out = observation_fields(default_row(), make_inputs(joint_basis=basis))
    poses = joint_poses()
    got = out["observation.state.hand_left_cam"]
    for n, slot in enumerate(JOINT_SLOTS):
        np.testing.assert_allclose(got[n], poses[slot, :3, 3] + [0, 0, n / 1000.0], atol=1e-6)


# --- known translation chain ---


def test_known_translation_chain():
    # camera = head(world translation (10,0,0)) x head_T_camera((0,1,0)) -> camera at (10,1,0), no rotation.
    head = rigid((10.0, 0.0, 0.0))
    controller = rigid((10.0, 5.0, 0.0))  # left controller in world
    r = row(exact(PICO, pico_fields(head=head, left=controller)), exact(MANUS, glove_fields()))
    out = observation_fields(r, make_inputs(head_T_camera=rigid((0.0, 1.0, 0.0))))
    np.testing.assert_allclose(out["observation.state.camera_position"], [10, 1, 0], atol=1e-6)
    # joint slot 0 sits at the glove origin: controller in camera frame = (10,5,0) - (10,1,0) = (0,4,0).
    # slot 1 adds (0.01, 0.02, 0.03).
    left = out["observation.state.hand_left_cam"]
    np.testing.assert_allclose(left[0], [0, 4, 0], atol=1e-6)
    np.testing.assert_allclose(left[1], [0.01, 4.02, 0.03], atol=1e-6)
    # right controller is still at the world origin: (0,0,0) - (10,1,0) = (-10,-1,0).
    right = out["observation.state.hand_right_cam"]
    np.testing.assert_allclose(right[0], [-10, -1, 0], atol=1e-6)


def test_controller_to_glove_offset_applied():
    offsets = {"left": rigid((0.0, 0.0, 2.0)), "right": np.eye(4)}
    out = observation_fields(default_row(), make_inputs(controller_T_glove=offsets))
    left = out["observation.state.hand_left_cam"]
    right = out["observation.state.hand_right_cam"]
    np.testing.assert_allclose(left[0], [0, 0, 2], atol=1e-6)
    np.testing.assert_allclose(right[0], [0, 0, 0], atol=1e-6)


def test_camera_rotation_inverts_into_hand_positions():
    # Camera rotated 90 deg about Z: a world point at (1,0,0) is at (0,-1,0) in the camera frame.
    head = rigid(rotvec=(0.0, 0.0, np.pi / 2))
    controller = rigid((1.0, 0.0, 0.0))
    r = row(exact(PICO, pico_fields(head=head, left=controller)), exact(MANUS, glove_fields()))
    out = observation_fields(r, make_inputs())
    left = out["observation.state.hand_left_cam"]
    np.testing.assert_allclose(left[0], [0, -1, 0], atol=1e-6)


# --- invalid hands ---


def test_wholly_invalid_hand_is_zero_with_zero_confidence():
    valid = np.zeros(25, bool)
    out = observation_fields(default_row(valid=valid), make_inputs(hand_evidence=evidence(1, 0.9)))
    for side in SIDES:
        assert not out[f"observation.state.hand_{side}_cam"].any()
        assert not out[f"observation.state.hand_{side}_cam_rotation"].any()
        assert out[f"{side}_hand_confidence"] == 0.0
        assert out[f"{side}_hand_mask"] == 1


def test_one_invalid_side_does_not_affect_the_other():
    fields = glove_fields()
    fields["left_hand_joint_valid"] = np.zeros(25, bool)
    r = row(exact(PICO, pico_fields()), exact(MANUS, fields))
    out = observation_fields(r, make_inputs(hand_evidence=evidence(1, 0.9)))
    assert out["left_hand_confidence"] == 0.0
    assert out["right_hand_confidence"] == pytest.approx(0.9, abs=1e-6)
    assert out["observation.state.hand_right_cam"].any()


def test_visible_hand_with_zero_confidence_is_zero_geometry_even_with_valid_joints():
    labels = HandEvidence({"left": 1, "right": 1}, {"left": 0.0, "right": 0.8})
    out = observation_fields(default_row(), make_inputs(hand_evidence=lambda view, continuity, seq: labels))
    assert not out["observation.state.hand_left_cam"].any()
    assert not out["observation.state.hand_left_cam_rotation"].any()
    assert out["left_hand_mask"] == 1
    assert out["left_hand_confidence"] == 0.0
    assert out["observation.state.hand_right_cam"].any()
    assert out["right_hand_confidence"] == pytest.approx(0.8, abs=1e-6)


def test_zero_confidence_with_invalid_joints_does_not_raise():
    fields = glove_fields()
    partial = np.ones(25, bool)
    partial[JOINT_SLOTS[3]] = False
    fields["left_hand_joint_valid"] = partial
    r = row(exact(PICO, pico_fields()), exact(MANUS, fields))
    out = observation_fields(r, make_inputs(hand_evidence=evidence(1, 0.0)))
    assert not out["observation.state.hand_left_cam"].any()
    assert out["left_hand_mask"] == 1 and out["left_hand_confidence"] == 0.0


def test_partial_invalid_selected_joint_raises():
    valid = np.ones(25, bool)
    valid[JOINT_SLOTS[5]] = False
    with pytest.raises(Human1MError, match="not valid"):
        driven(default_row(valid=valid), make_inputs())


def test_invalid_unselected_slot_is_ignored():
    unselected = sorted(set(range(25)) - set(JOINT_SLOTS))
    assert unselected
    valid = np.ones(25, bool)
    valid[unselected] = False
    out = observation_fields(default_row(valid=valid), make_inputs())
    assert out["observation.state.hand_left_cam"].any()


# --- interpolate ---


def test_interpolate_endpoints():
    a = rigid((1, 2, 3), (0.1, 0.2, 0.3))
    b = rigid((-4, 5, 6), (0.5, -0.4, 0.2))
    np.testing.assert_allclose(interpolate(a, b, 0.0), a, atol=1e-9)
    np.testing.assert_allclose(interpolate(a, b, 1.0), b, atol=1e-9)


def test_interpolate_midpoint_translation_and_rotation():
    a = rigid((0, 0, 0))
    b = rigid((2, 4, 6), (0, 0, np.pi / 2))
    mid = interpolate(a, b, 0.5)
    np.testing.assert_allclose(mid[:3, 3], [1, 2, 3], atol=1e-9)
    np.testing.assert_allclose(Rotation.from_matrix(mid[:3, :3]).as_rotvec(), [0, 0, np.pi / 4], atol=1e-9)
    np.testing.assert_allclose(mid[3], [0, 0, 0, 1])


def test_interpolate_takes_the_shortest_arc():
    # Rotations of +10 deg and -10 deg about Z as quaternions q and -q-equivalent paths must meet at identity.
    a = rigid(rotvec=(0, 0, np.radians(170)))
    b = rigid(rotvec=(0, 0, np.radians(-170)))
    mid = interpolate(a, b, 0.5)
    # Shortest arc passes through 180 deg, not through 0.
    angle = abs(Rotation.from_matrix(mid[:3, :3]).as_rotvec()[2])
    assert angle == pytest.approx(np.pi, abs=1e-9)


def test_interpolate_q_and_minus_q_agree():
    """The same rotation reached via q or -q (both of which a matrix cannot distinguish) gives one result."""
    a = rigid(rotvec=(0.2, 0.0, 0.0))
    b = rigid(rotvec=(0.0, 0.6, 0.0))
    forward = interpolate(a, b, 0.3)
    q = Rotation.from_matrix(b[:3, :3]).as_quat()
    flipped = np.eye(4)
    flipped[:3, :3] = Rotation.from_quat(-q).as_matrix()
    np.testing.assert_allclose(interpolate(a, flipped, 0.3), forward, atol=1e-12)


# --- bracket handling ---


def test_bracket_without_after_uses_before_only():
    head = rigid((1, 1, 1))
    pico = Bracket(sample(PICO, 0.0, pico_fields(head=head)), None, 0.9)
    out = observation_fields(row(pico, exact(MANUS, glove_fields())), make_inputs())
    np.testing.assert_allclose(out["observation.state.camera_position"], [1, 1, 1], atol=1e-6)


def test_bracket_interpolates_head_and_controller():
    before = pico_fields(head=TRACKED, left=TRACKED)
    after = pico_fields(head=rigid((4, 0, 0)), left=rigid((4, 8, 0)))
    pico = Bracket(sample(PICO, 0.0, before), sample(PICO, 1.0, after), 0.25)
    out = observation_fields(row(pico, exact(MANUS, glove_fields())), make_inputs())
    # head at (1,0,0), left controller at (1,2,0): glove origin in camera frame is (0,2,0).
    np.testing.assert_allclose(out["observation.state.camera_position"], [1, 0, 0], atol=1e-6)
    left = out["observation.state.hand_left_cam"]
    np.testing.assert_allclose(left[0], [0, 2, 0], atol=1e-6)


def test_bracket_interpolates_glove_joints():
    shifted = joint_poses()
    shifted[:, 0, 3] += 1.0
    glove = Bracket(sample(MANUS, 0.0, glove_fields()), sample(MANUS, 1.0, glove_fields(shifted)), 0.5)
    out = observation_fields(row(exact(PICO, pico_fields()), glove), make_inputs())
    expected = np.stack([joint_poses()[s, :3, 3] for s in JOINT_SLOTS]) + [0.5, 0, 0]
    np.testing.assert_allclose(out["observation.state.hand_left_cam"], expected, atol=1e-6)


def test_joint_valid_only_if_valid_at_both_ends():
    only_before = np.ones(25, bool)
    only_before[JOINT_SLOTS[3]] = False
    glove = Bracket(
        sample(MANUS, 0.0, glove_fields(valid=np.ones(25, bool))),
        sample(MANUS, 1.0, glove_fields(valid=only_before)),
        0.5,
    )
    with pytest.raises(Human1MError):
        observation_fields(row(exact(PICO, pico_fields()), glove), make_inputs())
    # Invalid at the before end only is equally unusable.
    glove = Bracket(
        sample(MANUS, 0.0, glove_fields(valid=only_before)),
        sample(MANUS, 1.0, glove_fields(valid=np.ones(25, bool))),
        0.5,
    )
    with pytest.raises(Human1MError):
        observation_fields(row(exact(PICO, pico_fields()), glove), make_inputs())


def test_invalid_at_either_end_of_whole_hand_gives_sentinel():
    glove = Bracket(
        sample(MANUS, 0.0, glove_fields(valid=np.ones(25, bool))),
        sample(MANUS, 1.0, glove_fields(valid=np.zeros(25, bool))),
        0.5,
    )
    out = observation_fields(row(exact(PICO, pico_fields()), glove), make_inputs())
    assert not out["observation.state.hand_left_cam"].any()
    assert out["left_hand_confidence"] == 0.0


# --- batched interpolation against an independent per-joint reference ---


def _random_rigid(rng, max_angle=np.pi) -> np.ndarray:
    axis = rng.normal(size=3)
    angle = rng.uniform(0.0, max_angle)
    return rigid(rng.uniform(-1, 1, 3), axis / np.linalg.norm(axis) * angle)


def _slerp_pose(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    out = np.eye(4)
    out[:3, 3] = (1 - weight) * a[:3, 3] + weight * b[:3, 3]
    pair = Rotation.from_matrix(np.stack([a[:3, :3], b[:3, :3]]))
    out[:3, :3] = Slerp([0.0, 1.0], pair)([weight]).as_matrix()[0]
    return out


def _quat_of(m: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(m[:3, :3]).as_quat()
    return q / np.linalg.norm(q)


@pytest.mark.parametrize("seed", range(4))
def test_non_exact_bracket_matches_per_joint_slerp_reference(seed):
    rng = np.random.default_rng(seed)
    weight = float(rng.uniform(0.05, 0.95))
    a_pico = pico_fields(*(_random_rigid(rng) for _ in range(3)))
    b_pico = pico_fields(*(_random_rigid(rng) for _ in range(3)))
    poses_a = np.stack([_random_rigid(rng) for _ in range(25)])
    poses_b = np.stack([_random_rigid(rng) for _ in range(25)])
    # Some joints rotate by almost half a turn between the samples, where q and -q describe the same pose.
    for slot in (JOINT_SLOTS[1], JOINT_SLOTS[7], JOINT_SLOTS[20]):
        flip = Rotation.from_rotvec([0.0, 0.0, np.radians(175)]).as_matrix()
        poses_b[slot, :3, :3] = poses_a[slot, :3, :3] @ flip
    head_T_camera = _random_rigid(rng)
    offsets = {side: _random_rigid(rng) for side in SIDES}
    basis = np.stack([_random_rigid(rng) for _ in range(21)])

    pico = Bracket(sample(PICO, 0.0, a_pico), sample(PICO, 1.0, b_pico), weight)
    glove = Bracket(sample(MANUS, 0.0, glove_fields(poses_a)), sample(MANUS, 1.0, glove_fields(poses_b)), weight)
    inputs = make_inputs(head_T_camera=head_T_camera, controller_T_glove=offsets, joint_basis=basis)
    out = observation_fields(row(pico, glove), inputs)

    camera = _slerp_pose(a_pico["head_pose"], b_pico["head_pose"], weight) @ head_T_camera
    np.testing.assert_allclose(out["observation.state.camera_position"], camera[:3, 3], atol=1e-6)
    got_q = out["observation.state.camera_rotation"]
    want_q = _quat_of(camera)
    assert min(np.abs(got_q - want_q).max(), np.abs(got_q + want_q).max()) < 1e-6

    for side in SIDES:
        controller = _slerp_pose(a_pico[f"{side}_pose"], b_pico[f"{side}_pose"], weight)
        chain = np.linalg.inv(camera) @ controller @ offsets[side]
        positions = out[f"observation.state.hand_{side}_cam"]
        rotations = out[f"observation.state.hand_{side}_cam_rotation"]
        for n, slot in enumerate(JOINT_SLOTS):
            joint = _slerp_pose(poses_a[slot], poses_b[slot], weight)
            transform = chain @ joint @ basis[n]
            np.testing.assert_allclose(positions[n], transform[:3, 3], atol=1e-6)
            want = _quat_of(transform)
            assert min(np.abs(rotations[n] - want).max(), np.abs(rotations[n] + want).max()) < 1e-6, (side, n)


# --- an identity pose is a pose ---


def test_an_exact_identity_pose_is_a_valid_pose():
    pico = exact(PICO, {**pico_fields(), "head_pose": np.eye(4), "left_pose": np.eye(4)})
    out = observation_fields(row(pico, exact(MANUS, glove_fields())), make_inputs())
    np.testing.assert_allclose(out["observation.state.camera_position"], [0, 0, 0], atol=1e-9)
    assert out["observation.state.hand_left_cam"].any()


def test_a_source_that_cannot_supply_the_row_is_reported_through_the_writer_and_stops_the_take():
    valid = np.ones(25, bool)
    valid[JOINT_SLOTS[5]] = False
    frame, findings = StandInFrame(), []
    with pytest.raises(Human1MError):
        driven(default_row(valid=valid), make_inputs(), frame, findings)
    ((code, _, where),) = findings
    assert code == "observation.tracking"
    assert (where["effect"], where["source_id"], where["frame_index"]) == ("publication_blocked", MANUS, 0)
    assert frame.discarded


def test_disjoint_partial_validity_at_the_two_ends_is_refused():
    first, second = np.zeros(25, bool), np.zeros(25, bool)
    first[list(JOINT_SLOTS[:10])], second[list(JOINT_SLOTS[10:])] = True, True
    glove = Bracket(
        sample(MANUS, 0.0, glove_fields(valid=first)), sample(MANUS, 1.0, glove_fields(valid=second)), 0.5
    )
    with pytest.raises(Human1MError, match="not valid"):
        observation_fields(row(exact(PICO, pico_fields()), glove), make_inputs())


# --- hand labels declared unavailable ----------------------------------------------------------------------------


def unlabeled_inputs(**overrides) -> Human1MInputs:
    """Inputs with every label field declared unavailable and no label source."""
    return make_inputs(**{"unavailable_fields": HAND_LABEL_FIELDS, "hand_evidence": None, **overrides})


def test_hand_label_fields_are_the_mask_and_confidence_of_each_side():
    assert HAND_LABEL_FIELDS == {
        "left_hand_mask",
        "left_hand_confidence",
        "right_hand_mask",
        "right_hand_confidence",
    }


def test_labels_unavailable_only_when_every_label_field_is_declared():
    assert not Human1MInputs().labels_unavailable
    assert Human1MInputs(unavailable_fields=HAND_LABEL_FIELDS).labels_unavailable
    assert Human1MInputs(unavailable_fields=HAND_LABEL_FIELDS | {"other"}).labels_unavailable
    for left_out in HAND_LABEL_FIELDS:
        assert not Human1MInputs(unavailable_fields=HAND_LABEL_FIELDS - {left_out}).labels_unavailable


def test_missing_does_not_require_hand_evidence_when_all_label_fields_are_declared():
    assert unlabeled_inputs().missing() == []
    assert Human1MInputs(unavailable_fields=HAND_LABEL_FIELDS).missing() == QUALIFIED_ORDER[:-1]


PARTIAL_LABELS_REFUSAL = "hand_label_fields (declare all four unavailable or none)"


@pytest.mark.parametrize("declared", [{"left_hand_mask"}, {"left_hand_mask", "left_hand_confidence"}])
@pytest.mark.parametrize("evidence_given", [True, False])
def test_missing_rejects_a_partial_label_declaration_even_with_evidence_supplied(declared, evidence_given):
    inputs = make_inputs(
        unavailable_fields=frozenset(declared), **({} if evidence_given else {"hand_evidence": None})
    )
    assert inputs.missing() == [PARTIAL_LABELS_REFUSAL]


def test_a_partial_label_declaration_is_reported_after_the_other_gaps():
    inputs = make_inputs(unavailable_fields=frozenset({"right_hand_mask"}), joint_basis=None)
    assert inputs.missing() == ["joint_basis", PARTIAL_LABELS_REFUSAL]


def test_unrelated_unavailable_fields_do_not_trip_the_label_rule():
    assert make_inputs(unavailable_fields=frozenset({"other"})).missing() == []


def test_a_take_with_unavailable_labels_delivers_geometry_and_no_label_fields():
    out = observation_fields(default_row(), unlabeled_inputs())
    assert not HAND_LABEL_FIELDS & set(out)
    assert len(out) == 6
    for side in SIDES:
        assert out[f"observation.state.hand_{side}_cam"].any()
        assert np.linalg.norm(out[f"observation.state.hand_{side}_cam_rotation"], axis=1).min() > 0.99


def test_unavailable_labels_do_not_consult_a_label_source():
    def source(*args):
        raise AssertionError("the label source must not be asked")

    out = observation_fields(default_row(), unlabeled_inputs(hand_evidence=source))
    assert "left_hand_mask" not in out


def test_a_wholly_failed_hand_stops_the_take_without_a_confidence_to_carry_it():
    frame, findings = StandInFrame(), []
    with pytest.raises(
        Human1MError, match="_hand_joints: tracking failed and no confidence is recorded to carry it"
    ):
        driven(default_row(valid=np.zeros(25, bool)), unlabeled_inputs(), frame, findings)
    ((code, message, where),) = findings
    assert code == "observation.tracking"
    assert message.endswith("tracking failed and no confidence is recorded to carry it")
    assert (where["effect"], where["source_id"]) == ("publication_blocked", MANUS)
    assert frame.discarded


def test_a_half_tracked_hand_is_refused_with_or_without_labels():
    valid = np.zeros(25, bool)
    valid[JOINT_SLOTS[0]] = True
    for inputs in (unlabeled_inputs(), make_inputs()):
        with pytest.raises(Human1MError, match="some selected joints are not valid"):
            observation_fields(default_row(valid=valid), inputs)


def test_source_gaps_is_empty_for_complete_sources_and_takes_any_iterables():
    assert source_gaps(iter([PICO, MANUS]), iter(["head", "side"]), "side") == []
    assert source_gaps([PICO], ["head"], "side") == [
        "manus_glove source",
        "reference camera 'side'",
    ]
