# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reading an episode, target conventions, the DLS solver and artifact caching."""

from __future__ import annotations

import copy
import gc
import math

import numpy as np
import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.conversion import artifact as artifact_module
from data_quality_toolkit.sdk.conversion import build_artifacts
from data_quality_toolkit.sdk.conversion.episode import read_take
from data_quality_toolkit.sdk.conversion.kinematics import forward
from data_quality_toolkit.sdk.conversion.robot import load_robot_profile
from data_quality_toolkit.sdk.conversion.solvers import DlsSolver, make_solver
from data_quality_toolkit.sdk.conversion.targets import (
    compute_targets,
    euler_xyz_pose,
    invert,
    openxr_to_flu,
    pose_9d,
)
from joint_world import (
    NEUTRAL_ARM,
    SIDES,
    arm_names,
    flu_to_openxr,
    joint_settings,
    open_hand,
    write_calibration,
    write_world,
)

# ---- read_take ------------------------------------------------------------------------------------


def test_read_take_shapes(world):
    """A clean episode reads into aligned arrays with the saved calibration."""
    _, episode = world
    take = read_take(episode)
    assert take.times.shape == (90,) and take.head.shape == (90, 4, 4)
    assert take.skeleton["left"].shape == (90, 25, 4, 4)
    assert take.tracked["left"].all() and take.skeleton_valid["right"].all()
    assert set(take.calibration_ids) == {"head_camera_extrinsics.json", "wrist_calibration_offsets.json"}


def test_missing_stream_is_unavailable_naming_it(tmp_path):
    """A missing stream names itself."""
    ep = write_world(tmp_path, drop=("pico_controller/left_pose_interp",))
    with pytest.raises(sdk.EvidenceUnavailable, match="pico_controller/left_pose_interp"):
        read_take(ep)


def test_wrong_stream_shape_is_unavailable(tmp_path):
    """A stream with the wrong trailing shape is rejected."""

    def mutate(streams):
        """Replace the head poses with 3x3 matrices."""
        streams["pico_controller/head_pose_interp"] = np.zeros((90, 3, 3))

    with pytest.raises(sdk.EvidenceUnavailable, match="head_pose_interp"):
        read_take(write_world(tmp_path, mutate=mutate))


def test_row_count_mismatch_is_unavailable(tmp_path):
    """Streams of different lengths are not aligned."""

    def mutate(streams):
        """Shorten one stream."""
        streams["pico_controller/right_pose_interp"] = streams["pico_controller/right_pose_interp"][:80]

    with pytest.raises(sdk.EvidenceUnavailable, match="common row count"):
        read_take(write_world(tmp_path, mutate=mutate))


def test_missing_group_and_missing_episode(tmp_path):
    """No stream group, or no episode at all, is missing evidence."""
    import zarr

    root = zarr.open_group(str(tmp_path / "bare"), mode="w", zarr_format=3)
    root.create_group("pico_controller")
    with pytest.raises(sdk.EvidenceUnavailable, match="manus_glove"):
        read_take(tmp_path / "bare")
    with pytest.raises(sdk.EvidenceUnavailable, match="cannot be read"):
        read_take(tmp_path / "nothing")


def test_wrong_pose_source_is_unavailable(tmp_path):
    """A calibration made with another pose source is an unsupported variant."""
    ep = write_world(tmp_path, pose_source="steamvr")
    with pytest.raises(sdk.EvidenceUnavailable, match="unsupported calibration variant"):
        read_take(ep)


def test_missing_or_malformed_calibration(tmp_path):
    """A missing file, a non-object and a missing key all name the calibration."""
    ep = write_world(tmp_path)
    (tmp_path / "wrist_calibration_offsets.json").write_text("[1]")
    with pytest.raises(sdk.EvidenceUnavailable, match="not a JSON object"):
        read_take(ep)
    (tmp_path / "wrist_calibration_offsets.json").write_text("{ nope")
    with pytest.raises(sdk.EvidenceUnavailable, match="cannot be read"):
        read_take(ep)
    (tmp_path / "wrist_calibration_offsets.json").write_text('{"pose_source": "openxr"}')
    with pytest.raises(sdk.EvidenceUnavailable, match="missing or malformed"):
        read_take(ep)
    (tmp_path / "head_camera_extrinsics.json").unlink()
    write_calibration(tmp_path)
    (tmp_path / "head_camera_extrinsics.json").unlink()
    with pytest.raises(sdk.EvidenceUnavailable, match="head_camera_extrinsics.json"):
        read_take(ep)


# ---- targets --------------------------------------------------------------------------------------


def test_openxr_axes():
    """OpenXR forward (-Z) is +X, right (+X) is -Y, up (+Y) is +Z; the inverse helper round-trips."""
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[0, :3, 3], poses[1, :3, 3], poses[2, :3, 3] = (0, 0, -1), (1, 0, 0), (0, 1, 0)
    flu = openxr_to_flu(poses)
    assert flu[:, :3, 3] == pytest.approx(np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]]))
    assert flu_to_openxr(flu) == pytest.approx(poses)


def test_invert_euler_and_pose_9d():
    """invert gives the identity product; Euler is Rz@Ry@Rx; pose_9d is XYZ then two rotation rows."""
    pose = euler_xyz_pose((10.0, 20.0, 30.0))
    pose[:3, 3] = (1, 2, 3)
    assert invert(pose) @ pose == pytest.approx(np.eye(4), abs=1e-12)
    assert euler_xyz_pose((0, 0, 90))[:3, :3] @ [1, 0, 0] == pytest.approx([0, 1, 0], abs=1e-12)
    assert pose_9d(pose) == pytest.approx([1, 2, 3, *pose[0, :3], *pose[1, :3]])


def targets_for(
    tmp_path, *, controller=None, head=None, robot_overrides=None, corr=(0, 0, 0), translation=(0, 0, 0)
):
    """Targets of a two-row world with identity extrinsics and the chosen OpenXR poses on every row."""

    def mutate(streams):
        """Install the chosen poses on both rows."""
        if head is not None:
            streams["pico_controller/head_pose_interp"][:] = head
        if controller is not None:
            for side in SIDES:
                streams[f"pico_controller/{side}_pose_interp"][:] = (
                    controller[side] if isinstance(controller, dict) else controller
                )

    arm = {s: np.tile(NEUTRAL_ARM, (2, 1)) for s in SIDES}
    ep = write_world(
        tmp_path, n=2, arm=arm, mutate=mutate, robot_overrides=robot_overrides, corr=corr, translation=translation
    )
    robot = load_robot_profile(tmp_path / "robot.yaml")
    return compute_targets(read_take(ep), robot), robot


def pose(xyz, rot=None):
    """A 4x4 pose."""
    p = np.eye(4)
    p[:3, 3] = xyz
    if rot is not None:
        p[:3, :3] = rot
    return p


def test_identity_calibration_target_is_the_flu_controller_pose(tmp_path):
    """Identity head, extrinsics and offsets: the target is the controller pose in forward-left-up axes."""
    targets, _ = targets_for(tmp_path, controller=pose((0.5, 0.25, -1.0)))
    for side in SIDES:
        assert targets.wrist[side][0] == pytest.approx(pose((1.0, -0.5, 0.25)))
    assert targets.head_relative[0] == pytest.approx([0, 0, 0, 1, 0, 0, 0, 1, 0])
    assert targets.valid["left"].all() and targets.landmark_names[0] == "thumb_cmc"


def test_targets_are_relative_to_the_first_head_pose(tmp_path):
    """A head 1 m up at row 0 moves a controller 1 m forward and 1 m up to 1 m forward at the head's height."""
    targets, _ = targets_for(tmp_path, head=pose((0, 1, 0)), controller=pose((0, 1, -1)))
    assert targets.wrist["left"][0][:3, 3] == pytest.approx([1, 0, 0])
    assert targets.head_relative[1] == pytest.approx([0, 0, 0, 1, 0, 0, 0, 1, 0])


def test_measured_gravity_levels_a_tilted_start_and_the_base_offset_is_added(tmp_path):
    """A head rolled 30 degrees at the first frame is undone: level wrists stay level in the base frame."""
    roll = math.radians(30)
    rot = np.array([[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]])
    controllers = {"left": pose((-0.5, 0, -1)), "right": pose((0.5, 0, -1))}
    head = pose((0, 0, 0), rot)
    over = {"base_offset_m": [0.0, 0.0, 0.1]}
    level, _ = targets_for(tmp_path / "a", head=head, controller=controllers, robot_overrides=over)
    z = {s: level.wrist[s][0][2, 3] for s in SIDES}
    assert z["left"] == pytest.approx(z["right"], abs=1e-9)
    assert z["left"] + 0.0 > 0.0  # lifted by the base offset about the centroid at zero height
    raw, _ = targets_for(
        tmp_path / "b", head=head, controller=controllers, robot_overrides={**over, "align_gravity": False}
    )
    assert abs(raw.wrist["left"][0][2, 3] - raw.wrist["right"][0][2, 3]) == pytest.approx(math.sin(roll), abs=1e-9)


def test_saved_wrist_correction_finishes_the_wrist_frame(tmp_path):
    """The file's ``corr_<side>_deg`` turns the offset controller frame into the recorder's wrist frame."""
    targets, _ = targets_for(tmp_path, controller=pose((0, 0, 0)), corr=(0, -90, 0))
    expected = euler_xyz_pose((0, -90, 0))[:3, :3]
    for side in SIDES:
        assert targets.wrist[side][0][:3, :3] == pytest.approx(expected, abs=1e-12)
    assert expected != pytest.approx(np.eye(3))


def test_a_file_without_a_stated_correction_is_read_with_the_recorders_standard_one(tmp_path):
    """Older calibration files carry no ``corr_*_deg``; they were made with the recorder's (0, -90, 0)."""
    import json

    ep = write_world(tmp_path, n=2)
    path = tmp_path / "wrist_calibration_offsets.json"
    record = json.loads(path.read_text())
    record.pop("corr_left_deg"), record.pop("corr_right_deg")
    path.write_text(json.dumps(record))
    take = read_take(ep)
    assert take.wrist_correction_deg["left"].tolist() == [0.0, -90.0, 0.0]


def test_wrist_offset_translation_is_undone_in_the_controller_frame(tmp_path):
    """The target is controller @ inverse(offset) @ correction; a zero correction adds no rotation."""
    targets, _ = targets_for(tmp_path, controller=pose((0, 0, -1)), translation=(0.1, 0, 0))
    wrist = targets.wrist["left"][0]
    assert wrist[:3, 3] == pytest.approx([0.9, 0.0, 0.0], abs=1e-12)
    assert wrist[:3, :3] == pytest.approx(np.eye(3), abs=1e-12)


def test_zero_controller_is_untracked(tmp_path):
    """An all-zero controller pose is not a tracked pose."""
    targets, _ = targets_for(tmp_path, controller=np.zeros((4, 4)))
    assert not targets.valid["left"].any() and not targets.valid["right"].any()


def test_missing_first_headset_pose_is_unavailable(tmp_path):
    """The first headset pose is the reference for the whole take: a zero one rejects the take, not just row 0."""
    take = read_take(write_world(tmp_path, n=2))
    robot = load_robot_profile(tmp_path / "robot.yaml")
    take.head[0] = 0.0
    with pytest.raises(sdk.EvidenceUnavailable, match="first headset pose"):
        compute_targets(take, robot)


def test_invalid_rows_and_palm_local_landmarks(tmp_path):
    """Untracked or non-finite controllers and invalid landmark nodes make a row invalid; landmarks are read."""

    def edit(streams):
        """Break row 1 of the left controller, row 2 of the right, and a landmark node of the left hand."""
        streams["pico_controller/left_pose_interp"][1] = 0.0
        streams["pico_controller/right_pose_interp"][2, 0, 3] = np.nan
        streams["manus_glove/left_hand_pose_interp"][3, 9] = 0.0

    ep = write_world(tmp_path, n=7, mutate=edit)
    targets = compute_targets(read_take(ep), load_robot_profile(tmp_path / "robot.yaml"))
    assert targets.valid["left"].tolist() == [True, False, True, True, True, True, True]
    assert targets.hand_valid["left"].tolist() == [True, True, True, False, True, True, True]
    assert targets.valid["right"].tolist() == [True, True, False, True, True, True, True]
    assert targets.landmarks["left"].shape == (7, 20, 3)  # rows first, not nodes first
    # The wrist is the palm origin, so the root-to-knuckle distances are unchanged.
    assert np.linalg.norm(targets.landmarks["left"][0, 0]) == pytest.approx(np.linalg.norm(open_hand()[1]))


def test_palm_landmarks_follow_the_reference_convention_on_asymmetric_hands(tmp_path):
    """Each hand's mean knuckle lies on the palm x axis, at its true root distance, whatever the hand's pose."""
    turn = math.radians(70)
    rot = np.array([[math.cos(turn), 0, math.sin(turn)], [0, 1, 0], [-math.sin(turn), 0, math.cos(turn)]])

    def edit(streams):
        """Left: the open hand. Right: a rotated, wider-spread, shorter-fingered hand."""
        right = open_hand() * np.array([0.8, 1.4, 1.0])
        streams["manus_glove/right_hand_pose_interp"][:, :, :3, 3] = right @ rot.T

    ep = write_world(tmp_path, n=3, mutate=edit)
    targets = compute_targets(read_take(ep), load_robot_profile(tmp_path / "robot.yaml"))
    index = {name: i for i, name in enumerate(targets.landmark_names)}
    knuckles = [index[n] for n in ("index_finger_mcp", "middle_finger_mcp", "ring_finger_mcp", "pinky_mcp")]
    hands = {"left": open_hand(), "right": open_hand() * np.array([0.8, 1.4, 1.0])}
    for side, hand in hands.items():
        mean_knuckle = targets.landmarks[side][0, knuckles].mean(axis=0)
        distance = np.linalg.norm(hand[[6, 11, 16, 21]].mean(axis=0))
        assert mean_knuckle == pytest.approx([distance, 0, 0], abs=1e-9)
        for i, node in zip(knuckles, (6, 11, 16, 21), strict=True):
            assert np.linalg.norm(targets.landmarks[side][0, i]) == pytest.approx(np.linalg.norm(hand[node]))
    assert targets.hand_valid["left"].all() and targets.hand_valid["right"].all()


def test_degenerate_or_nonfinite_skeleton_rejects_the_hand_not_the_wrist(tmp_path):
    """A collapsed or NaN skeleton has no palm frame: the hand is invalid while the wrist stays valid."""

    def edit(streams):
        """Collapse the left skeleton at row 1 and poison the right one at row 2."""
        streams["manus_glove/left_hand_pose_interp"][1, :, :3, 3] = 0.0
        streams["manus_glove/right_hand_pose_interp"][2, 6, 0, 3] = np.nan

    ep = write_world(tmp_path, n=4, mutate=edit)
    targets = compute_targets(read_take(ep), load_robot_profile(tmp_path / "robot.yaml"))
    assert targets.hand_valid["left"].tolist() == [True, False, True, True]
    assert targets.hand_valid["right"].tolist() == [True, True, False, True]
    assert targets.valid["left"].all() and targets.valid["right"].all()


# ---- solvers --------------------------------------------------------------------------------------


def test_dls_reaches_reachable_targets(clean_art):
    """Every row of a reachable trajectory is solved and the model reaches the target within a millimetre."""
    art = clean_art
    chain = art.robot.urdf.chain("base", "right_tool")
    for side in SIDES:
        assert (art.status[side] == "solved").all()
    q = art.angles[:, [art.robot.joint_names().index(j) for j in art.robot.arm_joints["right"]]]
    for row in (0, 45, 89):
        reached = forward(chain, dict(zip(arm_names("right"), q[row], strict=True)))
        assert np.linalg.norm(reached[:3, 3] - art.targets.wrist["right"][row][:3, 3]) < 1e-3
    assert art.hands_solved is False and art.hand_model is None
    assert art.provenance["backend"] == "dls" and art.provenance["hold_counts"] == {"left": 0, "right": 0}


def test_angles_stay_within_limits(clean_art):
    """Solutions are clipped to the model's limits."""
    lows = np.array([lo for lo, _ in clean_art.robot.limits().values()])
    highs = np.array([hi for _, hi in clean_art.robot.limits().values()])
    assert (clean_art.angles >= lows - 1e-9).all() and (clean_art.angles <= highs + 1e-9).all()


def test_invalid_rows_hold_the_previous_solution(clean_art):
    """Rows with an invalid source keep the last solution and say why; leading ones stay invalid."""
    art = clean_art
    targets = copy.deepcopy(art.targets)
    targets.valid["left"][[0, 1]] = False
    targets.valid["left"][30:40] = False
    result = DlsSolver().solve(targets, art.robot)
    status = result.status["left"]
    assert status[:2].tolist() == ["invalid", "invalid"] and (status[30:40] == "held").all()
    assert (status[[2, 29, 40]] == "solved").all()
    cols = [art.robot.joint_names().index(j) for j in art.robot.arm_joints["left"]]
    assert (result.angles[30:40, cols] == result.angles[29, cols]).all()
    assert (result.angles[:2, cols] == np.array(NEUTRAL_ARM)).all()
    assert (30, "source invalid") in result.hold_reasons["left"] and len(result.hold_reasons["left"]) == 12
    assert (result.status["right"] == "solved").all() and result.hands_solved is False


def test_a_wrist_dropout_does_not_freeze_a_tracked_hand(clean_art):
    """Rows whose controller is lost still solve the hand while the glove tracks it; the arm holds."""
    targets = copy.deepcopy(clean_art.targets)
    targets.valid["left"][30:40] = False
    targets.hand_valid["left"][:] = True

    def hand(landmarks, side):
        """A pose that differs per call, so a frozen hand is visible."""
        hand.calls += 1
        return np.full(22, hand.calls / 1000.0)

    hand.calls = 0
    result = DlsSolver(hand_solver=hand).solve(targets, clean_art.robot)
    col = clean_art.robot.joint_names().index("left_hand_3")
    assert (result.status["left"][30:40] == "held").all()
    assert len(set(result.angles[30:40, col])) == 10


def test_unreachable_row_is_held(clean_art):
    """A target 5 m away does not converge: the row is held and the reason names the IK."""
    art = clean_art
    targets = copy.deepcopy(art.targets)
    targets.wrist["right"][50][:3, 3] += 5.0
    result = DlsSolver().solve(targets, art.robot)
    assert result.status["right"][50] == "held"
    assert (50, "arm IK did not converge") in result.hold_reasons["right"]
    assert result.status["right"][51] == "solved"


def test_no_valid_row_is_unavailable(clean_art):
    """A side that never has a valid row cannot be solved."""
    targets = copy.deepcopy(clean_art.targets)
    targets.valid["right"][:] = False
    with pytest.raises(sdk.EvidenceUnavailable, match="right: no row had a valid initial solution"):
        DlsSolver().solve(targets, clean_art.robot)


def test_unconverged_first_rows_are_invalid_not_held(clean_art):
    """Before any solution exists an unconverged row is ``invalid``."""
    targets = copy.deepcopy(clean_art.targets)
    targets.wrist["left"][0][:3, 3] += 5.0
    status = DlsSolver().solve(targets, clean_art.robot).status["left"]
    assert status[0] == "invalid" and status[1] == "solved"


def test_hand_solver_fills_the_hand_columns(clean_art):
    """A hand callable sets the hand angles per row and marks the hands as solved."""
    seen = []

    def hand(landmarks, side):
        """Record the call and return a constant pose."""
        seen.append((landmarks.shape, side))
        return np.full(22, 0.25)

    result = DlsSolver(hand_solver=hand).solve(clean_art.targets, clean_art.robot)
    assert result.hands_solved and ((20, 3), "left") in seen
    names = clean_art.robot.joint_names()
    assert (result.angles[:, names.index("left_hand_3")] == 0.25).all()


def test_make_solver_and_ic(tmp_path):
    """Unknown names are rejected; ``ic`` builds, or reports its missing dependency."""
    assert make_solver("dls").name == "dls"
    with pytest.raises(sdk.ValidationError, match="unknown solver"):
        make_solver("nope")
    try:
        assert make_solver("ic").name == "ic"
    except sdk.EvidenceUnavailable as exc:  # the optional hand dependency is not installed
        assert "isaaccapture[grounding]" in str(exc)


# ---- artifacts ------------------------------------------------------------------------------------


def test_artifacts_cache_by_key(world):
    """The same episode, revision and settings convert once; a changed setting converts again."""
    session, episode = world
    artifact_module._CACHE.clear()
    settings = joint_settings(session)
    first = artifact_module.artifacts_for(episode, "rev1", settings)
    assert artifact_module.artifacts_for(episode, "rev1", settings) is first
    assert artifact_module.artifacts_for(episode, "rev2", settings) is not first
    assert artifact_module.artifacts_for(episode, "rev1", {**settings, "extra": 1}) is not first


def test_artifacts_need_settings(world):
    """Missing settings are missing evidence, not a crash."""
    _, episode = world
    with pytest.raises(sdk.EvidenceUnavailable, match="robot_profile"):
        artifact_module.artifacts_for(episode, "r", None)


def test_build_artifacts_unknown_solver(world):
    """An unknown solver name is rejected before any solving."""
    session, episode = world
    with pytest.raises(sdk.ValidationError, match="unknown solver"):
        build_artifacts(episode, session / "robot.yaml", "nope")


def test_math_sanity_of_flu_helper():
    """``flu_to_openxr`` of a pure rotation about FLU Z (yaw) is a rotation about OpenXR Y."""
    flu = np.eye(4)
    flu[:3, :3] = euler_xyz_pose((0, 0, 90))[:3, :3]
    oxr = flu_to_openxr(flu)
    assert oxr[:3, :3] @ [0, 1.0, 0] == pytest.approx([0, 1.0, 0], abs=1e-12)
    assert math.isclose(abs(oxr[0, 2]), 1.0)


def test_concurrent_callers_of_one_key_convert_once(tmp_path, monkeypatch):
    """Threads asking for the same artifacts together share one conversion."""
    import threading

    ep = write_world(tmp_path)
    calls = []
    real = artifact_module.build_artifacts

    def counting(*args, **kwargs):
        """Count real conversions."""
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(artifact_module, "build_artifacts", counting)
    artifact_module._CACHE.clear()
    settings = joint_settings(tmp_path)
    out = []
    threads = [
        threading.Thread(target=lambda: out.append(artifact_module.artifacts_for(ep, "rev", settings)))
        for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 4 and len(calls) == 1 and all(o is out[0] for o in out)


def test_failed_builds_leave_no_lock_behind(tmp_path):
    """Many distinct failing episodes do not accumulate per-key locks."""
    write_world(tmp_path)
    artifact_module._CACHE.clear()
    settings = joint_settings(tmp_path)
    for i in range(5):
        with pytest.raises(sdk.EvidenceUnavailable):
            artifact_module.artifacts_for(tmp_path / f"missing_{i}", f"rev{i}", settings)
    gc.collect()  # a traceback keeps the failed call's frame alive until collected
    assert len(artifact_module._BUILD_LOCKS) == 0
