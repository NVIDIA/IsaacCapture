# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import math
import socket
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from repo_paths import repo_root

from dayanglove import receiver
from dayanglove.hand_interaction.retarget import HandTargets
from dayanglove.hand_interaction.controller import Workspace
from dayanglove.hand_interaction.hud import MovementInput
from dayanglove.hand_interaction.isaac_backend import ContactRotationConstraint
from dayanglove.hand_interaction.pressure import ContactPressureMap
from dayanglove.hand_interaction.stream import RightHandStream
from dayanglove.hand_interaction.upright import ContactUprightMotion


DEMO_PATH = repo_root() / "examples/dayanglove_contact/run.py"


def tilted(degrees):
    angle = math.radians(degrees)
    return np.array((math.cos(angle / 2), 0, math.sin(angle / 2), 0))


class TeleportTrap:
    def __getattr__(self, name):
        raise AssertionError(
            f"Upright lifecycle attempted a direct physics operation: {name}"
        )


class FakeHand:
    def __init__(self):
        self.state = dict(
            palm_center_m=np.array((0.18, -0.04, 1.04)),
            palm_orientation_wxyz=np.array((1.0, 0, 0, 0)),
            contact_count=1,
        )
        self.orientations = []
        self._mount_view = TeleportTrap()

    def read_state(self, dt):
        return self.state

    def set_wrist_orientation(self, value):
        self.orientations.append(np.asarray(value).copy())

    def set_joint_positions(self, *args, **kwargs):
        raise AssertionError("Uprighting must not teleport the physical finger joints")

    def reset(self):
        raise AssertionError("Only an explicit scene reset may reset the hand")


class FakeScene:
    def __init__(self):
        self.state = dict(
            bottle_position_m=np.array((0.08, 0.02, 1.0)),
            bottle_orientation_wxyz=tilted(40),
        )
        self.config = SimpleNamespace(bottle_height_m=0.22, bottle_radius_m=0.022)
        self.bottle_view = TeleportTrap()

    def read_state(self):
        return self.state

    def reset(self):
        raise AssertionError("Uprighting must not reset the bottle")


class FakeRetargeter:
    def retarget(self, joints):
        if not np.isfinite(joints).all():
            raise ValueError("Malformed glove geometry")
        return HandTargets(np.full((5, 3), float(joints[0, 0])), np.zeros(5))


class FakeConstraint:
    def __init__(self):
        self.active = False
        self.begin_calls = self.end_calls = self.close_calls = 0
        self.begin_result = True
        self.begin_exception = None

    def begin(self, dt):
        self.begin_calls += 1
        if self.begin_exception:
            self.active = True
            raise self.begin_exception
        self.active = bool(self.begin_result)
        return self.begin_result

    def end(self):
        self.end_calls += 1
        self.active = False

    def close(self):
        self.close_calls += 1
        self.active = False


def glove_sample(closure=0.7):
    return SimpleNamespace(joints21=np.full((21, 3), closure), pose_generation=0)


@pytest.fixture
def demo():
    spec = importlib.util.spec_from_file_location(
        "_dayanglove_upright_lifecycle", DEMO_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.BottleDemo.__new__(module.BottleDemo)
    result.dt = 0.05
    result.hand, result.scene = FakeHand(), FakeScene()
    result.controller = SimpleNamespace(
        retargeter=FakeRetargeter(),
        wrist_position=result.hand.state["palm_center_m"].copy(),
        workspace=Workspace(),
    )
    result.upright = ContactUprightMotion()
    result.rotation_constraint = FakeConstraint()
    result.motion = module.RecordedLiftMotion()
    result.movement = MovementInput(bind_keyboard=False)
    result.waiting_for_open = False
    result.upright_started = result.upright_completed = 0
    result.upright_contact_loss_s = result.upright_settle_s = 0.0
    result.upright_peak_closure = result.upright_progress = 0.0
    result.upright_message = ""
    return result


def test_no_contact_and_already_upright_never_create_constraint(demo):
    demo.hand.state["contact_count"] = 0
    demo.start_upright(glove_sample())
    assert demo.rotation_constraint.begin_calls == 0
    assert not demo.upright.active and demo.upright_started == 0
    assert "touch" in demo.upright_message.lower()
    demo.hand.state["contact_count"] = 1
    demo.scene.state["bottle_orientation_wxyz"] = tilted(0)
    demo.start_upright(glove_sample())
    assert demo.rotation_constraint.begin_calls == 0
    assert not demo.upright.active and demo.upright_started == 0
    assert "already upright" in demo.upright_message.lower()


@pytest.mark.parametrize(
    "sample", [None, SimpleNamespace(joints21=None), glove_sample(math.nan)]
)
def test_missing_or_invalid_initial_pose_never_creates_constraint(demo, sample):
    demo.start_upright(sample)
    assert demo.rotation_constraint.begin_calls == 0
    assert not demo.upright.active and demo.upright_started == 0


def test_waiting_for_initial_open_hand_prevents_upright_start(demo):
    demo.waiting_for_open = True
    demo.start_upright(glove_sample())
    assert demo.rotation_constraint.begin_calls == 0 and not demo.upright.active


def test_constraint_begin_false_cancels_unattached_motion(demo):
    demo.rotation_constraint.begin_result = False
    demo.start_upright(glove_sample())
    assert demo.rotation_constraint.begin_calls == 1
    assert not demo.rotation_constraint.active and not demo.upright.active
    assert demo.upright_started == 0


def test_partially_created_constraint_is_cleaned_up_after_begin_exception(demo):
    demo.rotation_constraint.begin_exception = RuntimeError("subscription failed")
    demo.start_upright(glove_sample())
    assert demo.rotation_constraint.begin_calls == 1
    assert not demo.rotation_constraint.active and not demo.upright.active
    assert demo.rotation_constraint.end_calls == 1
    assert demo.upright_started == 0 and "subscription failed" in demo.upright_message


@pytest.mark.parametrize(
    "sample,reason",
    [
        (None, "Signal lost"),
        (SimpleNamespace(joints21=None), "Signal lost"),
        (glove_sample(math.nan), "Invalid pose"),
        (glove_sample(0.1), "Hand opened"),
    ],
)
def test_bad_or_open_glove_sample_cancels_motion_and_releases_constraint(
    demo, sample, reason
):
    demo.start_upright(glove_sample())
    assert demo.rotation_constraint.active and demo.upright.active
    demo.advance_upright(sample)
    assert not demo.rotation_constraint.active and not demo.upright.active
    assert demo.rotation_constraint.end_calls == 1
    assert demo.upright_progress == 0 and reason in demo.upright_message
    assert demo.hand.orientations == []


def test_contact_loss_has_short_grace_and_recovery_resets_timer(demo):
    sample = glove_sample()
    demo.start_upright(sample)
    demo.hand.state["contact_count"] = 0
    for _ in range(3):
        demo.advance_upright(sample)
    assert demo.rotation_constraint.active
    demo.hand.state["contact_count"] = 1
    demo.advance_upright(sample)
    assert demo.upright_contact_loss_s == 0
    demo.hand.state["contact_count"] = 0
    for _ in range(6):
        demo.advance_upright(sample)
    assert not demo.rotation_constraint.active and not demo.upright.active
    assert "Contact lost" in demo.upright_message


@pytest.mark.parametrize("session_id", ["session-a", "restarted"])
def test_upright_releases_on_pose_gap_even_when_poll_returns_a_fresh_pose(
    demo, make_frame, monkeypatch, session_id
):
    now_ns = 1_000_000_000
    monkeypatch.setattr(receiver.time, "monotonic_ns", lambda: now_ns)
    with (
        RightHandStream(port=0, stale_after=0.35) as stream,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender,
    ):

        def send_pose(sequence, session="session-a"):
            frame = make_frame(
                sequence=sequence, session_id=session, joints21_xyz_m=[0.7] * 63
            )
            sender.sendto(frame.SerializeToString(), stream.address)
            return stream.poll()

        demo.start_upright(send_pose(1))
        assert demo.rotation_constraint.active
        now_ns += 100_000_000
        assert demo._check_upright_pose(send_pose(2))

        now_ns += 350_000_000
        resumed = send_pose(3, session_id)
        assert resumed.joints21 is not None
        assert resumed.session_id == session_id
        demo.advance_upright(resumed)
        assert not demo.rotation_constraint.active and not demo.upright.active
        assert demo.rotation_constraint.end_calls == 1
        assert demo.hand.orientations == []
        assert "Signal lost" in demo.upright_message

        demo.start_upright(resumed)
        demo.advance_upright(resumed)
        assert demo.rotation_constraint.active and demo.hand.orientations


def test_partially_closed_start_still_releases_when_user_opens(demo):
    demo.start_upright(glove_sample(0.1))
    assert demo.rotation_constraint.active
    demo.advance_upright(glove_sample(0.02))
    assert not demo.rotation_constraint.active and not demo.upright.active
    assert "Hand opened" in demo.upright_message


def test_upright_releases_after_closing_and_reopening_from_open_start(demo):
    demo.start_upright(glove_sample(0.03))
    demo.advance_upright(glove_sample(0.4))
    assert demo.rotation_constraint.active
    demo.advance_upright(glove_sample(0.03))
    assert not demo.rotation_constraint.active
    assert "Hand opened" in demo.upright_message


@pytest.mark.parametrize("sample", [None, glove_sample()])
def test_paused_timeline_cancels_upright_only_if_input_is_lost(demo, sample):
    demo.start_upright(glove_sample())
    demo.app = SimpleNamespace(is_running=iter((True, False)).__next__)
    demo.world = SimpleNamespace(
        is_playing=lambda: False, is_stopped=lambda: False, render=lambda: None
    )
    demo.stream = SimpleNamespace(
        address=("127.0.0.1", 0), poll=lambda: sample, summary=dict
    )
    demo.args = SimpleNamespace(steps=None, seconds=None, summary=None)
    demo.metrics = SimpleNamespace(summary=dict)
    demo.controller.pressure_map = ContactPressureMap()
    demo.controller.rejected_poses = demo.reset_count = 0
    demo.stop_requested = False
    demo.model = None
    demo.run()
    assert demo.rotation_constraint.active is (sample is not None)
    assert demo.hand.orientations == []


def test_disarmed_control_preserves_recorded_lift_allowance(demo):
    fist = SimpleNamespace(pose_id="fist")
    demo.waiting_for_open = True
    demo.movement.set_key("W", True)
    for _ in range(100):
        np.testing.assert_array_equal(demo._movement_velocity(fist), 0)
    assert "W" not in demo.movement.pressed
    assert demo.motion.closed_seconds == demo.motion.lifted_m == 0
    demo.waiting_for_open = False
    for _ in range(20):
        velocity = demo._movement_velocity(fist)
    assert velocity[2] > 0


def test_upright_contact_requires_force_on_the_selected_body():
    constraint = ContactRotationConstraint.__new__(ContactRotationConstraint)
    constraint.bottle_path = "/Bottle"
    force = np.array([[5.0], [0.0], [0.0]])
    separations = np.array([[0.0], [0.0005], [0.005]])
    counts, starts = np.array([[1, 2]]), np.array([[0, 1]])

    def force_data(*, dt):
        assert dt == 0.01
        return force, None, None, separations, counts, starts

    constraint.hand = SimpleNamespace(
        contact_object_paths=["/Other", "/Bottle"],
        config=SimpleNamespace(contact_offset_m=0.0007),
        contact_view=SimpleNamespace(get_contact_force_data=force_data),
    )
    assert not constraint._has_contact(0.01)
    force[2] = 5.0
    assert not constraint._has_contact(0.01)
    force[1] = 1.0
    assert constraint._has_contact(0.01)


def test_assist_joint_cannot_be_adopted_until_owner_closes(monkeypatch):
    enabled = False

    def set_enabled(value):
        nonlocal enabled
        enabled = value

    joint = SimpleNamespace(
        GetBody0Rel=lambda: SimpleNamespace(GetTargets=lambda: ["/Hand/Palm"]),
        GetBody1Rel=lambda: SimpleNamespace(GetTargets=lambda: ["/Bottle"]),
        GetJointEnabledAttr=lambda: SimpleNamespace(Get=lambda: enabled),
        CreateJointEnabledAttr=set_enabled,
    )
    usd = SimpleNamespace(FixedJoint=lambda prim: prim, RigidBodyAPI=object())
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(UsdPhysics=usd))
    prims = {"/Bottle": SimpleNamespace(HasAPI=lambda api: api == usd.RigidBodyAPI)}
    stage = SimpleNamespace(GetPrimAtPath=prims.get)
    hand = SimpleNamespace(
        root_path="/Hand", palm_path="/Hand/Palm", contact_object_paths=["/Bottle"]
    )
    first = ContactRotationConstraint(stage, hand, "/Bottle")
    prims[first.joint_path] = joint
    first._owns_joint = True
    first.end()
    with pytest.raises(ValueError, match="already has a live owner"):
        ContactRotationConstraint(stage, hand, "/Bottle")
    first.close()
    second = ContactRotationConstraint(stage, hand, "/Bottle")
    assert second._owns_joint
    set_enabled(True)
    first.close()
    assert enabled
    second.close()
    assert not enabled


def test_progress_moves_only_hand_targets_and_keeps_bottle_state_untouched(demo):
    sample = glove_sample()
    original_bottle = {key: value.copy() for key, value in demo.scene.state.items()}
    initial_hand = demo.controller.wrist_position.copy()
    demo.start_upright(sample)
    for _ in range(8):
        demo.advance_upright(sample)
    assert demo.upright_started == 1 and demo.rotation_constraint.begin_calls == 1
    assert 0 < demo.upright_progress < 1
    assert np.linalg.norm(demo.controller.wrist_position - initial_hand) > 0
    assert len(demo.hand.orientations) == 8
    for value in demo.hand.orientations:
        assert np.linalg.norm(value) == pytest.approx(1)
    for key, original in original_bottle.items():
        np.testing.assert_array_equal(demo.scene.state[key], original)


def test_leaving_workspace_cancels_before_applying_out_of_range_target(demo):
    sample = glove_sample()
    initial = demo.controller.wrist_position.copy()
    demo.controller.workspace = Workspace(
        (initial[0] - 1e-9, -0.2, 0.8), (initial[0] + 1e-9, 0.2, 1.5)
    )
    demo.start_upright(sample)
    demo.advance_upright(sample)
    assert not demo.rotation_constraint.active and not demo.upright.active
    assert demo.hand.orientations == []
    np.testing.assert_array_equal(demo.controller.wrist_position, initial)
    assert "workspace" in demo.upright_message.lower()


def test_complete_motion_holds_final_target_until_upright_settle_then_releases_once(
    demo,
):
    sample = glove_sample()
    demo.start_upright(sample)
    while demo.upright.active:
        demo.advance_upright(sample)
    assert demo.rotation_constraint.active and demo.upright.status == "complete"
    demo.scene.state["bottle_orientation_wxyz"] = tilted(0)
    demo.finish_upright_step(demo.scene.read_state())
    assert demo.rotation_constraint.active and demo.upright_completed == 0
    final_target = demo.controller.wrist_position.copy()
    for _ in range(10):
        if not demo.rotation_constraint.active:
            break
        demo.advance_upright(sample)
        np.testing.assert_allclose(
            demo.controller.wrist_position, final_target, atol=1e-12
        )
        demo.finish_upright_step(demo.scene.read_state())
    assert not demo.rotation_constraint.active and demo.upright.status == "cancelled"
    assert demo.rotation_constraint.end_calls == 1 and demo.upright_completed == 1
    assert "upright complete" in demo.upright_message
    demo.finish_upright_step(demo.scene.read_state())
    assert demo.rotation_constraint.end_calls == 1 and demo.upright_completed == 1


def test_settle_timeout_releases_assistance_without_claiming_upright_success(demo):
    demo.start_upright(glove_sample())
    demo.upright.advance(demo.upright.duration_s)
    demo.upright_settle_s = 0.61
    demo.finish_upright_step(demo.scene.read_state())
    assert not demo.rotation_constraint.active and not demo.upright.active
    assert demo.upright_completed == 0 and "assist ended" in demo.upright_message


def test_shutdown_closes_rotation_constraint_before_runtime_resources(demo):
    order = []
    demo.rotation_constraint.close = lambda: order.append("constraint")
    demo.telemetry = demo.hud = demo.skin = None
    demo.movement = SimpleNamespace(close=lambda: order.append("input"))
    demo.stream = SimpleNamespace(close=lambda: order.append("stream"))
    demo.world = SimpleNamespace(stop=lambda: order.append("world"))
    demo.close()
    assert order == ["constraint", "input", "stream", "world"]
