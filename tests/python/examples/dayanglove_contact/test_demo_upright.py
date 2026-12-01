# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import math
from types import SimpleNamespace

import numpy as np
import pytest
from repo_paths import repo_root

from dayanglove.hand_interaction.retarget import HandTargets
from dayanglove.hand_interaction.controller import Workspace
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
        self.config = SimpleNamespace(bottle_height_m=0.22)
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

    def begin(self):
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
    return SimpleNamespace(joints21=np.full((21, 3), closure))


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
    result.waiting_for_open = False
    result.upright_started = result.upright_completed = 0
    result.upright_contact_loss_s = result.upright_settle_s = 0.0
    result.upright_start_closure = result.upright_progress = 0.0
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


def test_partially_closed_start_still_releases_when_user_opens(demo):
    demo.start_upright(glove_sample(0.1))
    assert demo.rotation_constraint.active
    demo.advance_upright(glove_sample(0.02))
    assert not demo.rotation_constraint.active and not demo.upright.active
    assert "Hand opened" in demo.upright_message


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
