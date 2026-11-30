# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The rig files in examples/agentic_remote/configs: robot_app_rebot.yaml,
agent_rebot.yaml and link_service_rebot.yaml.

A rig file holds the rig's own values, as opposed to the shipped demo values.
The tests marked "apai" hold robot_app_rebot.yaml against APAI's rebot_rs arm
profile as the experiment's launcher runs it on the Thor, and run the robot
app with it on a stand-in motor SDK.

A person on the rig files. The gripper tip stops 0.5 cm over the table plane
and moves freely above it; the joints follow at up to 1.6 rad/s and the tip
at up to 50 cm a second; the tip box is 10 to 55 cm forward, 50 cm to each
side and up to 70 cm; a hand out of reach is followed as far as the arm can
go. The agent and a return to rest keep the profile's limits.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import re
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import yaml
from isaaccapture_examples.agentic_remote.agent import config as agent_config
from isaaccapture_examples.agentic_remote.human import logic as human_logic
from isaaccapture_examples.agentic_remote.human.ik import Solver
from isaaccapture_examples.agentic_remote.link_service import __main__ as service_main
from isaaccapture_examples.agentic_remote.link_service import config as service_config
from isaaccapture_examples.agentic_remote.protocol.messages import (
    GraspRegion,
    HumanSetpoint,
)
from isaaccapture_examples.agentic_remote.robot_app.app import (
    LOW_TIP,
    OUTSIDE_HUMAN_LIMITS,
    TAKEN_OVER,
    TAKEOVER_OPEN,
)
from isaaccapture_examples.agentic_remote.robot_app.clock import FakeClock
from isaaccapture_examples.agentic_remote.robot_app.config import (
    ConfigError,
    RobotAppConfig,
    load_config,
)
from isaaccapture_examples.agentic_remote.robot_app.human import SPEED_MARGIN
from isaaccapture_examples.agentic_remote.robot_app.interfaces import (
    MotionState,
    Owner,
    Refusal,
    StopLevel,
)
from isaaccapture_examples.agentic_remote.robot_app.rest import (
    planned_duration_s,
    setpoint_count,
)
from isaaccapture_examples.agentic_remote.robot_app.sim import SimArm
from repo_paths import repo_root

import test_apai_backend as rs
from conftest import AppHarness, basic_checkers, import_experiment
from test_takeover import (
    MOTION_WORKER,
    ask_takeover,
    drives,
    feed,
    final,
    human_facts,
    keep_human_fed,
    setpoint,
    state_now,
    take_over,
)

CONFIGS = repo_root() / "examples" / "agentic_remote" / "configs"
ROBOT_RIG = CONFIGS / "robot_app_rebot.yaml"
AGENT_RIG = CONFIGS / "agent_rebot.yaml"
SERVICE_RIG = CONFIGS / "link_service_rebot.yaml"
RIG_FILES = (ROBOT_RIG, AGENT_RIG, SERVICE_RIG)
CALIBRATION_ID = "stereo-c50bf5b2b899+mount-30af31b3a8f2"
PROFILE_ID = "rebot-b601-rs-thor"
# The owner's values, rad/s: of 2026-11-16 for the agent's moves and the return
# to rest, of 2026-11-18 for the bound on a person's motion.
OWNER_SPEED = 0.2
HUMAN_SPEED = 1.6
# The farthest a human target may lie from the arm at a squeeze, and from the
# last joint target sent after it, rad: limits.human.max_step_rad of the rig's
# robot file. Below it, the farthest the human program lets its own joint
# target run ahead: ik.max_ahead_rad of configs/human_rebot.yaml.
HUMAN_STEP = 0.10
HUMAN_AHEAD = 0.09
# The joint limits of APAI's arm model of the rebot_rs profile, rad.
MODEL_LOW = (-2.8, 0.0, 0.0, -1.69, -1.57, -3.14)
MODEL_HIGH = (2.8, 3.14, 3.14, 1.79, 1.57, 3.14)
# The rig file's joint boxes: the second and third joint begin below their stop.
BOX_LOW = (-2.8, -0.05, -0.05, -1.69, -1.57, -3.14)
# The agent's working box: 120 degrees around 0, cut to the joint box.
ENVELOPE_LOW = (-2.0944, -0.05, -0.05, -1.69, -1.57, -2.0944)
ENVELOPE_HIGH = (2.0944, 2.0944, 2.0944, 1.79, 1.57, 2.0944)
# How far inside the recovery region (rest.region_*, the start poses a return
# to rest is taken from) each bound of the human joint box lies, rad. A bound
# is one side of one joint: (joint index, "min" or "max").
HUMAN_BOX_MARGIN_RAD = 0.02
# The two bounds without the margin: the second and third joint lie on their
# stops at rest, and their lower bound is the region's.
ON_STOPS = ((1, "min"), (2, "min"))
HUMAN_LOW = (-2.0744, -0.05, -0.05, -1.67, -1.55, -2.0744)
HUMAN_HIGH = (2.0744, 2.0744, 2.0744, 1.77, 1.55, 2.0744)
# The box the rig file holds a person's gripper tip in, m along the arm's base
# axes, and the profile's own, which the agent and a return to rest keep.
RIG_TIP_BOX = ([0.1, -0.5, -0.01], [0.55, 0.5, 0.7])
PROFILE_TIP_BOX = ([0.1, -0.3, -0.01], [0.5, 0.3, 0.55])
# The table clearance of a person in the rig file, m over the table plane at
# 0: the height WELCOME names as human_tip_floor. The human program stops the
# tip TIP_STOP_M over the table plane.
RIG_TIP_FLOOR = 0.0
TIP_STOP_M = 0.005
# The table clearance of the agent and of a return to rest: APAI's
# safety.table_clearance and rest.table_clearance_m of the rig file.
REST_CLEARANCE_M = 0.02

apai = pytest.mark.apai


@pytest.fixture(scope="module")
def robot_rig() -> RobotAppConfig:
    return load_config(ROBOT_RIG)


def rig_profile(folder: Path) -> Any:
    """The rig's arm profile as the robot app loads it on the Thor.

    Laid out in `folder` as the experiment's files are there
    (rs.thor_arm_profile): APAI's rebot_rs profile, run by the experiment's
    launcher, whose joint speed is the profile's speed cap.
    """
    return rs.apai_backend.load_apai_profile(rs.thor_arm_profile(folder))


@pytest.fixture
def path_variables(monkeypatch, tmp_path) -> dict[str, str]:
    """The three variables the rig's agent file names in its paths."""
    folders = {
        name: str(tmp_path / name.lower()) for name in agent_config.PATH_VARIABLES
    }
    for name, folder in folders.items():
        monkeypatch.setenv(name, folder)
    return folders


def shipped(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


# robot_app_rebot.yaml


def test_the_rig_robot_file_holds_the_rigs_values(robot_rig):
    assert (robot_rig.robot_id, robot_rig.profile_id) == ("rebot-thor-can4", PROFILE_ID)
    assert robot_rig.n_joints == 6
    assert robot_rig.joint_names == tuple(f"joint{i}" for i in range(1, 7))
    limits = robot_rig.limits
    # The owner's speeds. test_motion_conform.py holds the agent's and the
    # recovery speed against the experiment launcher's, which bounds them.
    assert limits.human.max_joint_speed == HUMAN_SPEED
    for limit_set in (limits.agent, limits.recovery):
        assert limit_set.max_joint_speed == OWNER_SPEED
        assert limit_set.version == "rebot-p4-1"
        assert (limit_set.joint_min, limit_set.joint_max) == (BOX_LOW, MODEL_HIGH)
    # The human joint box lies inside the recovery region, which is the agent's
    # working box: by HUMAN_BOX_MARGIN_RAD on every bound but the two ON_STOPS.
    assert limits.human.version == "rebot-p3-1"
    assert (limits.human.joint_min, limits.human.joint_max) == (
        HUMAN_LOW,
        HUMAN_HIGH,
    )
    assert limits.human.max_step_rad == HUMAN_STEP
    # A person's own table clearance and tip box, the owner's values of
    # 2026-11-18. The agent and a return to rest name neither: they keep the
    # arm profile's, and rest.table_clearance_m.
    assert limits.human.table_clearance_m == RIG_TIP_FLOOR == 0.0
    assert (limits.human.workspace_min, limits.human.workspace_max) == (
        tuple(RIG_TIP_BOX[0]),
        tuple(RIG_TIP_BOX[1]),
    )
    for limit_set in (limits.agent, limits.recovery):
        assert limit_set.table_clearance_m is None
        assert limit_set.workspace_min is None and limit_set.workspace_max is None
    assert robot_rig.rest.table_clearance_m == REST_CLEARANCE_M
    assert (limits.agent.envelope_min, limits.agent.envelope_max) == (
        ENVELOPE_LOW,
        ENVELOPE_HIGH,
    )
    rest = robot_rig.rest
    assert rest.rest_q == (0.0,) * 6
    assert (rest.rest_tol_rad, rest.start_rest_tol_rad) == (0.05, 0.05)
    assert rest.recovery_speed == OWNER_SPEED
    # The recovery region is the agent's working box; no timed return.
    assert (rest.region_min, rest.region_max) == (ENVELOPE_LOW, ENVELOPE_HIGH)
    assert rest.auto_return is False
    assert robot_rig.camera_calibration_id == CALIBRATION_ID


def test_the_rig_robot_file_keeps_the_shipped_values_elsewhere(robot_rig):
    default = RobotAppConfig.default()
    # The settle tolerance of APAI's reBot driver, which --arm apai reads from
    # the driver itself (apai_backend.config_for_profile).
    assert robot_rig.executor == dataclasses.replace(
        default.executor, settle_tol_rad=0.05
    )
    for block in (
        "permits",
        "waits",
        "gripper",
        "grasp",
        "connection",
    ):
        assert getattr(robot_rig, block) == getattr(default, block), block
    # The human block is the shipped default's: human driving off, and the
    # live view required.
    assert robot_rig.human == default.human
    # An idle joint is read as often as the experiment reads it.
    assert robot_rig.state == dataclasses.replace(
        default.state, idle_read_period_s=0.01
    )
    rig, demo = shipped("robot_app_rebot.yaml"), shipped("robot_app.yaml")
    assert set(rig) == set(demo)
    assert {
        name: set(block) for name, block in rig.items() if isinstance(block, dict)
    } == {name: set(block) for name, block in demo.items() if isinstance(block, dict)}
    changed = {"auto_return", "region_min", "region_max", "recovery_speed"}
    for key, value in demo["rest"].items():
        assert (rig["rest"][key] == value) == (key not in changed), key


def test_the_owners_speeds_are_marked_as_the_owners_in_the_rig_file():
    text = ROBOT_RIG.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines()]
    marked = [
        line
        for line in lines
        if "the owner's value of" in line and not line.startswith("#")
    ]
    assert marked == [
        f"max_joint_speed: {OWNER_SPEED}  # the owner's value of 2026-11-16",
        f"max_joint_speed: {HUMAN_SPEED}  # the owner's value of 2026-11-18",
        f"max_joint_speed: {OWNER_SPEED}  # the owner's value of 2026-11-16",
        f"recovery_speed: {OWNER_SPEED}  # the owner's value of 2026-11-16",
    ]
    # A person's table clearance and tip box are marked in the comment above.
    comment = " ".join(text.replace("#", " ").split())
    assert "The table for a person, the owner's value of 2026-11-18: " in comment
    assert "a person's gripper tip in, the owner's value of 2026-11-18: " in comment


@pytest.mark.experiment
def test_the_rig_reads_an_idle_joint_as_often_as_the_functional_sampler(robot_rig):
    sampler = import_experiment("thor_self_mask").IdleJointSampler
    assert robot_rig.state.idle_read_period_s == sampler.PERIOD_S
    # One ROBOT_STATE carries the readings of several such reads.
    assert robot_rig.state.publish_period_s >= 2 * sampler.PERIOD_S


def test_what_scales_with_the_speeds_still_holds_at_the_owners(robot_rig):
    rest, executor = robot_rig.rest, robot_rig.executor
    # The longest leg of a return to rest, from the far end of the recovery
    # region, fits a move: the loader checks it, and it is the count the
    # file's comment names.
    travel = max(
        max(abs(low - q), abs(high - q))
        for low, high, q in zip(rest.region_min, rest.region_max, rest.rest_q)
    )
    duration = planned_duration_s(travel, rest.recovery_speed, rest.min_duration_s)
    count = setpoint_count(duration, executor.period_s)
    assert count == 1091 <= executor.max_setpoints
    assert f"{count} setpoints for {travel:g} rad at {OWNER_SPEED} rad/s" in " ".join(
        ROBOT_RIG.read_text(encoding="utf-8").replace("#", " ").split()
    )
    assert rest.recovery_speed <= robot_rig.limits.recovery.max_joint_speed
    # A person: the Thor clamps one step of a human drive inside the farthest
    # a human target may lie from the last joint target sent, so the clamp is
    # met before a target is refused for its distance. The farthest target
    # that is taken is reached with the fourth setpoint, after 0.08 s.
    human = robot_rig.limits.human
    step = SPEED_MARGIN * human.max_joint_speed * executor.period_s
    assert step == pytest.approx(0.03136)
    assert 3 * step < human.max_step_rad < 4 * step
    # The human program moves the joint target it sends at 0.9 of that step,
    # whatever the hand does, so the Thor's own joint target is never left
    # behind and the step limit is not met while the arm follows: a target
    # lies one such step from the Thor's last one, and three of them fit
    # inside the limit, which is what a pause of the Thor's loop may cost.
    own = JOINT_SHARE * step
    assert own == pytest.approx(0.028224) and 3 * own < human.max_step_rad
    # That is the 1.41 rad/s both rig files name for the joint target.
    assert own / executor.period_s == pytest.approx(1.41, abs=0.005)
    for name in ("robot_app_rebot.yaml", "human_rebot.yaml"):
        said = " ".join((CONFIGS / name).read_text().replace("#", " ").split())
        assert "1.41 rad/s" in said, name
    # The bounds of the tip's target in the rig's human file, the owner's
    # values of 2026-11-18: 1 cm and 0.04 rad a pass. test_human_ik.py holds
    # on the arm model that 1 cm of the tip asks a joint for more than one
    # step of the joint target, so the joints set the arm's pace there.
    retarget = shipped("human_rebot.yaml")["retarget"]
    assert (retarget["max_linear_velocity"], retarget["max_angular_velocity"]) == (
        TIP_SPEED,
        TIP_TURN,
    )
    assert TIP_SPEED * executor.period_s == pytest.approx(0.01)
    assert TIP_TURN * executor.period_s == pytest.approx(0.04)
    # The speeds at which a hand is not followed at all stay what they were.
    assert retarget["reject_linear_velocity"] == 2.0
    assert retarget["reject_angular_velocity"] == 10.0


def test_the_human_settings_ship_in_the_safe_position(robot_rig):
    # Human driving off on the rig, as in the shipped default.
    assert robot_rig.human.enabled is False
    for name in ("robot_app.yaml", "robot_app_rebot.yaml"):
        assert shipped(name)["human"]["enabled"] is False, name
        text = (CONFIGS / name).read_text(encoding="utf-8")
        assert "\nhuman:\n  enabled: false" in text, name


def test_the_rig_files_ask_for_the_live_view_as_the_shipped_default_does(robot_rig):
    # The live view is the viewer's page with its live picture: the rig's robot
    # file and the file of the headset checks before power require it, and say
    # in one line what it is.
    said = (
        "  # The live view is the viewer's page with its live picture "
        "(run_viewer.sh).\n  require_live_view: true\n"
    )
    assert robot_rig.human.require_live_view is True
    for name in ("robot_app_rebot.yaml", "robot_app_human_check.yaml"):
        assert shipped(name)["human"]["require_live_view"] is True, name
        text = (CONFIGS / name).read_text(encoding="utf-8")
        assert said in text, name
        # Neither says any more that the person needs no live view, nor names
        # the option that started the page of before.
        for gone in (
            "sees it",
            "see the arm",
            "--live-view",
            "require_live_view: false",
        ):
            assert gone not in text, (name, gone)
    assert shipped("robot_app_human_check.yaml")["human"]["enabled"] is True
    assert robot_rig.human.view_age_limit_s == 0.5
    # As the shipped default.
    assert shipped("robot_app.yaml")["human"]["require_live_view"] is True
    assert RobotAppConfig.default().human.require_live_view is True
    # No robot file says any more that false needs a simulated driver.
    for path in sorted(CONFIGS.glob("robot_app*.yaml")):
        text = path.read_text(encoding="utf-8").lower()
        assert "only with a simulated" not in text, path.name


def test_the_rig_file_keeps_a_person_inside_the_recovery_region(robot_rig):
    human, rest = robot_rig.limits.human, robot_rig.rest
    # A joint driven to the edge of the human joint box can read a few
    # thousandths of a rad outside it. The margin keeps such a reading inside
    # the region, where a typed rest is taken.
    for joint in range(robot_rig.n_joints):
        if (joint, "min") in ON_STOPS:
            # A joint cannot be driven below the stop it lies on at rest.
            assert human.joint_min[joint] == rest.region_min[joint] == -0.05
        else:
            below = human.joint_min[joint] - rest.region_min[joint]
            assert below == pytest.approx(HUMAN_BOX_MARGIN_RAD, abs=1e-9), joint
        above = rest.region_max[joint] - human.joint_max[joint]
        assert above == pytest.approx(HUMAN_BOX_MARGIN_RAD, abs=1e-9), joint
    # So the rig file passes the check that human.enabled brings.
    on = dataclasses.replace(robot_rig.human, enabled=True)
    assert dataclasses.replace(robot_rig, human=on).human.enabled
    # With the arm model's full joint box for the person it would not.
    wide = dataclasses.replace(human, joint_min=BOX_LOW, joint_max=MODEL_HIGH)
    limits = dataclasses.replace(robot_rig.limits, human=wide)
    full_box = dataclasses.replace(robot_rig, limits=limits)
    with pytest.raises(
        ConfigError,
        match=r"human\.enabled needs limits\.human inside rest\.region_\*: joint "
        r"index 0 has human -2\.8\.\.2\.8 and region -2\.0944\.\.2\.0944",
    ):
        dataclasses.replace(full_box, human=on)
    # The recovery joint box still contains the human one.
    recovery = robot_rig.limits.recovery
    for joint in range(robot_rig.n_joints):
        assert recovery.joint_min[joint] <= human.joint_min[joint]
        assert recovery.joint_max[joint] >= human.joint_max[joint]


def test_the_typed_jaw_reference_ships_off_in_every_robot_file(robot_rig):
    assert robot_rig.jaws.allow_reference is False
    assert load_config(CONFIGS / "robot_app.yaml").jaws.allow_reference is False
    for name in ("robot_app.yaml", "robot_app_rebot.yaml"):
        assert shipped(name)["jaws"] == {"allow_reference": False}
        text = (CONFIGS / name).read_text(encoding="utf-8")
        assert "jaws:\n  allow_reference: false\n" in text


def test_the_rig_files_name_no_machines_own_path():
    for path in RIG_FILES:
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text and "~" not in text, path.name
        assert "SPDX-License-Identifier: Apache-2.0" in text
        named = set(re.findall(r"\$\{([^}]*)\}", text))
        assert named <= set(agent_config.PATH_VARIABLES), path.name
    agent = AGENT_RIG.read_text(encoding="utf-8")
    assert set(re.findall(r"\$\{([^}]*)\}", agent)) == set(agent_config.PATH_VARIABLES)


@apai
def test_the_rig_file_loads_and_fits_the_rebot_profile(
    robot_rig, monkeypatch, tmp_path
):
    backend = rs.apai_backend
    monkeypatch.setattr(rs.sys, "path", list(rs.sys.path))  # the driver's SDK path
    clock = FakeClock()
    # The rig's profile as the robot app loads it on the Thor: capped at the
    # experiment launcher's speed.
    profile = rig_profile(tmp_path)
    config = backend.config_for_profile(robot_rig, profile)
    # At rest at start: the profile's rest check tolerance; a release keeps 0.05.
    assert (config.rest.start_rest_tol_rad, config.rest.rest_tol_rad) == (0.12, 0.05)
    assert config.gripper.target_tol == pytest.approx(0.1 / 6.2)
    checkers = backend.build_apai_checkers(config, profile, clock)
    assert [checker.name for checker in checkers.all()] == [
        "agent",
        "human",
        "recovery",
    ]
    arm = backend.build_apai_arm(config, profile, clock)
    assert type(arm.backend).__name__ == "RebotRSArm"
    assert not arm.torque_on()
    # Each owner's checker has its own speed of the file, whatever the cap.
    speeds = [checker.harness.limits.max_joint_vel for checker in checkers.all()]
    assert speeds == [OWNER_SPEED, HUMAN_SPEED, OWNER_SPEED]
    # On the Thor the launcher's speed bounds the agent and the return to
    # rest, and the robot app's own cap for a person bounds a person.
    assert backend.speed_cap(profile) == rs.LAUNCHER_SPEED >= OWNER_SPEED
    assert backend.human_speed_cap(profile) == backend.HUMAN_SPEED_CAP == 2.0
    assert HUMAN_SPEED <= backend.HUMAN_SPEED_CAP
    # A person faster than that cap is refused at the start.
    fast = dataclasses.replace(robot_rig.limits.human, max_joint_speed=2.1)
    faster = dataclasses.replace(
        robot_rig, limits=dataclasses.replace(robot_rig.limits, human=fast)
    )
    with pytest.raises(
        ValueError,
        match=r"limits\.human\.max_joint_speed 2\.1 rad/s is above the robot app's "
        r"speed cap for a person of 2 rad/s \(apai_backend\.HUMAN_SPEED_CAP\)",
    ):
        backend.build_apai_checkers(faster, profile, clock)
    # APAI's own rebot_rs profile, which no launcher runs, binds a person by
    # its own cap, 0.8 rad/s: the rig file is refused on it.
    stock = backend.load_apai_profile("rebot_rs")
    with pytest.raises(
        ValueError,
        match=r"limits\.human\.max_joint_speed 1\.6 rad/s is above the APAI "
        r"profile's speed cap of 0\.8 rad/s \(safety\.max_joint_vel\)",
    ):
        backend.build_apai_checkers(robot_rig, stock, clock)
    # A launcher at the owner's speed takes the file, a slower one refuses it:
    # the Thor's copy of the launcher's file cannot be below the file's speeds.
    same = backend.load_apai_profile(rs.thor_arm_profile(tmp_path / "a", OWNER_SPEED))
    backend.build_apai_checkers(robot_rig, same, clock)
    slow = backend.load_apai_profile(rs.thor_arm_profile(tmp_path / "b", 0.1))
    with pytest.raises(
        ValueError,
        match=r"limits\.agent\.max_joint_speed 0\.2 rad/s is above the APAI "
        r"profile's speed cap of 0\.1 rad/s",
    ):
        backend.build_apai_checkers(robot_rig, slow, clock)
    # A profile no launcher runs binds a person by its own cap: the rig's own
    # fallback cap, 0.2, is below the file's human speed.
    capped = backend.load_apai_profile("rebot_rs", {"safety": {"max_joint_vel": 0.2}})
    with pytest.raises(ValueError, match=r"limits\.human\.max_joint_speed 1\.6"):
        backend.build_apai_checkers(robot_rig, capped, clock)
    # The shipped demo file does not fit that profile either: its human limit
    # set is too fast for it.
    demo = load_config(CONFIGS / "robot_app.yaml")
    with pytest.raises(ValueError, match=r"limits\.human\.max_joint_speed 1\.5 rad/s"):
        backend.build_apai_checkers(demo, stock, clock)
    assert list(profile.arm_cfg.park_q) == list(robot_rig.rest.rest_q)


@apai
def test_the_rig_joint_boxes_lie_in_the_arm_model_and_hold_the_rest_readings(
    robot_rig,
):
    profile = rs.apai_backend.load_apai_profile("rebot_rs")
    low, high = (
        tuple(float(v) for v in side) for side in profile.kinematics.joint_limits
    )
    assert (low, high) == (MODEL_LOW, MODEL_HIGH)
    limits, rest = robot_rig.limits, robot_rig.rest
    boxes = {
        "agent": (limits.agent.joint_min, limits.agent.joint_max),
        "human": (limits.human.joint_min, limits.human.joint_max),
        "recovery": (limits.recovery.joint_min, limits.recovery.joint_max),
        "envelope": (limits.agent.envelope_min, limits.agent.envelope_max),
        "region": (rest.region_min, rest.region_max),
    }
    for name, (box_low, box_high) in boxes.items():
        for joint in range(6):
            # Only the two joints that rest on their stops reach below the model.
            below = 0.05 if joint in (1, 2) else 0.0
            assert box_low[joint] >= low[joint] - below, (name, joint)
            assert box_high[joint] <= high[joint], (name, joint)
            assert box_low[joint] >= limits.recovery.joint_min[joint], (name, joint)
            assert box_high[joint] <= limits.recovery.joint_max[joint], (name, joint)
        for reading in rs.RIG_REST_READINGS:
            inside = [lo < q < hi for q, lo, hi in zip(reading, box_low, box_high)]
            assert all(inside), (name, reading)
    # The second and third joint of every rest reading lie below the model's 0.
    assert all(reading[1] < 0.0 for reading in rs.RIG_REST_READINGS)
    assert boxes["envelope"][0][1] == boxes["envelope"][0][2] == -0.05


@apai
@pytest.mark.parametrize("reading", rs.RIG_REST_READINGS)
def test_a_typed_rest_from_each_rig_reading_is_accepted_with_the_rig_file(
    robot_rig, clock, monkeypatch, reading, tmp_path
):
    backend = rs.apai_backend
    profile = rig_profile(tmp_path)
    config = backend.config_for_profile(robot_rig, profile)
    arm, sdk = rs.rs_arm(config, profile, clock, monkeypatch)
    for motor, value in zip(sdk.arm.joint_names, reading):
        sdk.arm._mm[motor].value = value
    checkers = backend.build_apai_checkers(config, profile, clock)
    # As the robot app's program builds it: with a new arm port for the motors
    # to be switched on again, a typed rest ends with the motors off.
    built: list[tuple[Any, rs.MotorSdk]] = []

    def rebuild_arm() -> Any:
        built.append(rs.rs_arm(config, profile, clock, monkeypatch))
        return built[-1][0]

    options = {"rebuild_arm": rebuild_arm}
    h = AppHarness(config, arm, checkers, clock, app_options=options)
    try:
        h.start()
        state = h.client.state
        assert state.gripper.referenced and state.gripper.load == "empty"
        assert (state.motion, state.torque_on) == ("hold", True)
        assert sdk.arm.sent == []  # no joint was commanded by the start
        refused = h.client.wait_result(h.client.release(), timeout_s=5.0)
        assert refused.status == "refused" and sdk.disconnects == 0
        thor = h.thor_terminal()
        # Only the typed phrase confirms the return.
        assert "rest: refused" in thor.ask("rest", "yes", answer="rest: ")
        assert sdk.arm.sent == []
        jaw_mark = len(sdk.gripper.sent)
        assert thor.ask("rest", "path is clear", answer="rest: ") == "rest: completed"
        # It ends as the functional rest: at rest, the jaws closed with the
        # driver's close, the motors off.
        assert h.app.motion_state is MotionState.REST_UNPOWERED
        assert sdk.arm.sent[-1][0] == [0.0] * 6
        # The return moved no joint farther than the reading lay from rest.
        travel = max(abs(value) for value in reading)
        assert all(
            max(abs(q) for q in sent) <= travel + 1e-9 for sent, _ in sdk.arm.sent
        )
        closes = sdk.gripper.sent[jaw_mark:]
        assert closes and all(q == [0.0] for q, _ in closes)
        assert sdk.disconnects == 1 and not arm.torque_on()
        # The wanted motors-off brings no fault-stop.
        h.advance(1.0, step_s=0.02)
        assert h.heard("fault") == []
        assert h.app.snapshot().stop_level is StopLevel.NONE
        again = h.client.wait_result(h.client.release(), timeout_s=5.0)
        assert (again.status, again.reason) == ("refused", "the motors are already off")
        # A typed on switches them on again, on a new arm port, at measured rest.
        assert built == []
        assert thor.ask("on", "yes", answer="on: ") == "on: completed"
        assert h.app.motion_state is MotionState.REST_HOLD
        (new_arm, new_sdk) = built[0]
        assert new_arm.torque_on() and new_sdk.disconnects == 0
        assert new_sdk.arm.sent == [] and sdk.disconnects == 1
    finally:
        h.close()


@apai
@pytest.mark.parametrize("reading", rs.RIG_REST_READINGS)
def test_a_new_task_starts_from_each_rig_reading_with_the_rig_file(
    robot_rig, clock, monkeypatch, reading, tmp_path
):
    backend = rs.apai_backend
    profile = rig_profile(tmp_path)
    config = backend.config_for_profile(robot_rig, profile)
    arm, sdk = rs.rs_arm(config, profile, clock, monkeypatch)
    for motor, value in zip(sdk.arm.joint_names, reading):
        sdk.arm._mm[motor].value = value
    checkers = backend.build_apai_checkers(config, profile, clock)
    h = AppHarness(config, arm, checkers, clock)
    try:
        h.start()
        h.new_task()
        # Off the two joint stops, at half the agent's speed limit.
        raised = [reading[0], 0.1, 0.1, *reading[3:]]
        travel = max(abs(to - at) for at, to in zip(reading, raised))
        per_step = config.limits.agent.max_joint_speed * config.executor.period_s
        assert per_step == pytest.approx(OWNER_SPEED * 0.02)
        slow = math.ceil(travel / (0.5 * per_step))
        moved = rs.rs_move(h, rs.straight(reading, raised, slow), reading)
        assert moved.status == "completed", moved.reason
        assert sdk.arm.sent[-1][0] == pytest.approx(raised)
        # A move at twice the agent's speed limit is refused whole: the
        # launcher's speed, twice the owner's, does not reach the arm.
        sent = len(sdk.arm.sent)
        fast = int(travel / (2.0 * per_step))
        back = rs.rs_move(h, rs.straight(raised, list(reading), fast), raised)
        assert back.status == "refused" and "velocity" in back.reason, back.reason
        assert f"exceeds {OWNER_SPEED:.2f}" in back.reason
        assert len(sdk.arm.sent) == sent
        assert sdk.disconnects == 0 and arm.torque_on()
    finally:
        h.close()


# A person on the rig file. A takeover makes a person the control owner; the
# hand-back ends it at rest. A human drive is one stretch of human motion: the
# arm follows the joint targets of HUMAN_SETPOINT link messages. The human
# program makes them on the workstation by inverse kinematics (IK): from a
# pose of the gripper tip to joint values.

# The hand of the tests below is the human program itself: its retargeting
# graph, its solver and its logic on configs/human_rebot.yaml, run pass by
# pass on a script of the synthetic controller and on the ROBOT_STATE the
# robot app would send at that moment. The tests are skipped without Isaac
# Capture, whose nodes the graph is made of.

# m/s: a hand faster than the joints let the arm follow it from rest.
HAND_SPEED = 0.4
LIFT_M = 0.20  # straight up
# The bounds of the tip's target and the farthest the hand may be ahead in
# configs/human_rebot.yaml; a test below holds them to the file.
TIP_SPEED, TIP_TURN, HAND_AHEAD_M = 0.5, 2.0, 0.5
# The share of the Thor's speed clamp at which the human program moves the
# joint target it sends (human/logic.py, JOINT_SPEED_SHARE).
JOINT_SHARE = 0.9
# Hand moves in the stage space, as unit vectors: the gripper tip then moves
# along +z, -x and +y of the robot's base axes.
HAND_UP, HAND_BACK, HAND_LEFT = (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)
HAND_AT = (0.0, 1.2, -0.3)  # where the hand is at the squeeze, m


def hand_rows(
    way: Sequence[float], metres: float, speed: float, hold_s: float | None = None
) -> list[dict[str, Any]]:
    """A script: a squeeze, the hand moves metres at speed, a release hold_s later.

    The hand moves from the pass after the squeeze on. hold_s None: no release.
    """
    period = 0.02
    goal = [at + metres * step for at, step in zip(HAND_AT, way)]
    rows: list[dict[str, Any]] = [
        {"t": 0.0, "pos": list(HAND_AT), "quat": [0, 0, 0, 1]},
        {"t": 2 * period, "squeeze": 1.0},
        {"t": 2 * period + metres / speed, "pos": goal},
    ]
    if hold_s is not None:
        rows.append({"t": 2 * period + metres / speed + hold_s, "squeeze": 0.0})
    return rows


class ProgramHand:
    """The human program's graph, solver and logic: keep_human_fed's setpoint.

    Each call is one pass on the app's clock. Before the squeeze run() makes
    the passes, one period apart; from the squeeze on the hand is asked after
    every setpoint the arm is sent, in step with the human drive. A paced
    hand makes one pass in every period of a human drive instead, also while
    the drive sends nothing, and its script is run with passes().
    """

    def __init__(
        self, h: AppHarness, rows: Sequence[dict[str, Any]], paced: bool = False
    ) -> None:
        pytest.importorskip("isaaccapture.retargeters")
        from isaaccapture_examples.agentic_remote.human import __main__ as program
        from isaaccapture_examples.agentic_remote.human.feed import ScriptFeed
        from isaaccapture_examples.agentic_remote.human.logic import HumanLogic
        from isaaccapture_examples.agentic_remote.human.retarget import HumanGraph

        self.h, self._as_sent = h, program.as_sent
        self.settings = program.load_human_settings(CONFIGS / "human_rebot.yaml")
        ik = self.settings.ik
        self.solver = Solver.from_apai(
            ik.apai_arm,
            max_iter=ik.max_iter,
            tol=ik.tol,
            max_jump_rad=ik.max_jump_rad,
            reach=ik.reach,
        )
        self.graph = HumanGraph(self.settings.retarget)
        self.feed = ScriptFeed(self.graph, rows)
        # The headset path's word: a real arm takes no synthetic controller.
        self.logic = HumanLogic(self.graph, self.solver, self.settings, "teleop")
        self.sent: list[HumanSetpoint] = []  # the HUMAN_SETPOINTs it made
        self.on_pass: Callable[[], None] | None = None  # called before each pass
        if paced:
            self._pace()
        else:
            keep_human_fed(h, self)

    def __call__(self) -> HumanSetpoint | None:
        """One pass: its HUMAN_SETPOINT; None on a pass that makes none."""
        if self.on_pass is not None:
            self.on_pass()
        h, logic, graph = self.h, self.logic, self.graph
        now = h.clock.monotonic()
        events = graph.events(stopped=not logic.armed)
        fed = self.feed.step(graph.external_inputs(logic.armed), events, now)
        state = h.app._publisher.build(now)
        period = h.config.executor.period_s
        messages = logic.step(now, fed, h.client.welcome, state, period, ())
        logic.log_pass()
        made = None
        for message in messages:
            if isinstance(message, HumanSetpoint):
                made = self._as_sent(message, now, now, now)
                self.sent.append(made)
            else:
                h.client.send(message)  # right B's STOP, ahead of the setpoint
        return made

    def _pace(self) -> None:
        """One pass whenever the motion worker has slept through a drive's period."""
        h, sleep = self.h, self.h.clock.sleep

        def paced(seconds: float) -> None:
            sleep(seconds)
            worker = threading.current_thread().name == MOTION_WORKER
            if worker and h.app._human_drive.progress() is not None:
                made = self()
                if made is not None:
                    feed(h, made)

        h.clock.sleep = paced

    def passes(self, seconds: float) -> None:
        """A paced hand's script for this long; each human drive runs to its end."""
        h = self.h
        end = h.clock.monotonic() + seconds
        while h.clock.monotonic() < end:
            h.clock.advance(h.config.executor.period_s)
            made = self()
            if made is not None:
                feed(h, made)
            if made is not None and made.engaged:
                h.idle()

    def notes(self) -> list[str]:
        """Each note it sent, once per stretch of passes that said it."""
        said: list[str] = []
        for made in self.sent:
            if not said or said[-1] != made.note:
                said.append(made.note)
        return said

    def _pass(self) -> None:
        """One pass a period after the last; the app has taken what it made."""
        self.h.clock.advance(self.h.config.executor.period_s)
        made = self()
        if made is not None:
            feed(self.h, made)
        self.h.step()

    def run(self, after: int = 3) -> None:
        """The script up to the end of the human drive its squeeze starts.

        Then `after` more passes, on the ROBOT_STATEs that show the drive's end.
        """
        for _ in range(200):
            self._pass()
            if self.sent[-1].engaged:
                break
        assert self.sent[-1].engaged, self.sent[-1].note
        self.h.idle()
        for _ in range(after):
            self._pass()

    def targets(self) -> np.ndarray:
        """The joint targets the program sent, in their order."""
        return np.array([sent.q for sent in self.sent if sent.engaged])

    def ended(self) -> dict[str, int]:
        """How many engagements the human program itself ended, by cause."""
        counts = self.logic.counts()
        own = ("no_solution", "jump", "solution_ahead", "hand_ahead", "limiter")
        return {key: counts[key] for key in own if counts[key]}


@apai
@pytest.mark.parametrize("reading", rs.RIG_REST_READINGS)
def test_a_takeover_and_a_lift_run_from_each_rig_reading_with_the_rig_file(
    robot_rig, clock, monkeypatch, reading, tmp_path
):
    backend = rs.apai_backend
    # Human driving ships switched off in the rig file: on here, in memory only.
    on = dataclasses.replace(robot_rig.human, enabled=True)
    profile = rig_profile(tmp_path)
    config = backend.config_for_profile(
        dataclasses.replace(robot_rig, human=on), profile
    )
    arm, sdk = rs.rs_arm(config, profile, clock, monkeypatch)
    for motor, value in zip(sdk.arm.joint_names, reading):
        sdk.arm._mm[motor].value = value
    checkers = backend.build_apai_checkers(config, profile, clock)
    # As on the rig: the robot app declares the real driver, and the rig file
    # requires the live view. A live VIEW_STATUS, the viewer's word that its
    # page shows the live picture, goes with every HUMAN_SETPOINT below.
    assert config.human.require_live_view is True
    h = AppHarness(config, arm, checkers, clock, app_options={"driver": "real"})
    solver = Solver(profile.kinematics)
    try:
        h.start()
        assert h.client.welcome.driver == "real"
        # The takeover at measured rest sends the motors nothing.
        feed(h)  # fresh controller data, the grip released, and a live view
        assert human_facts(h)["takeover"] == ""
        taken = ask_takeover(h)
        assert taken.status == "completed", taken.reason
        h.client.wait_state(lambda s: s.owner_number == taken.detail["owner_number"])
        assert h.app.snapshot().owner is Owner.HUMAN
        assert sdk.arm.sent == []

        # A squeeze with the hand rising 20 cm at 40 cm a second from the
        # squeeze on, ended by the released grip: the human program's own
        # joint targets, as it makes them on the rig's human file.
        ended = drives(h)
        hand = ProgramHand(h, hand_rows(HAND_UP, LIFT_M, HAND_SPEED, hold_s=1.5))
        hand.run()
        assert hand.ended() == {} and hand.logic.counts()["engagements"] == 1
        assert hand.logic.counts()["needs_release"] == 0
        assert h.heard("human") == []
        assert state_now(h).view_age_s is not None
        sent = [q for q, _ in sdk.arm.sent]
        assert [(end.status, end.sent) for end in ended] == [("released", len(sent))]
        # APAI's human checker of the rig's profile approved every setpoint.
        assert checkers.human.harness.approved_commands == len(sent)
        # No step is above the Thor's speed clamp.
        human, period = config.limits.human, config.executor.period_s
        clamp = SPEED_MARGIN * human.max_joint_speed * period
        steps = np.abs(np.diff(np.array([reading, *sent]), axis=0)).max(axis=1)
        assert steps.max() <= clamp + 1e-12
        # The squeeze begins inside the IK's joint margin, off the two joint
        # stops the arm rests on: the arm takes that distance in two
        # setpoints, the first at the clamp, while the human program's
        # target stands. From there the fastest joint runs at 0.9 of the
        # clamp, the human program's own bound: 1.41 rad/s, for more than
        # half a second, until the arm is where the hand stopped.
        first = np.array(solver.inside(reading))
        off_the_stops = np.abs(first - np.array(reading)).max()
        catch_up = math.ceil(off_the_stops / clamp)
        assert catch_up == 2
        assert steps[: catch_up - 1] == pytest.approx(clamp, abs=1e-12)
        own = JOINT_SHARE * clamp
        assert own / period == pytest.approx(0.9 * 0.98 * HUMAN_SPEED)
        at_the_clamp = int(np.sum(steps > own + 1e-9))
        assert at_the_clamp == catch_up - 1
        assert state_now(h).health["clamped"] == at_the_clamp
        assert int(np.sum(np.abs(steps - own) < 1e-9)) > 25
        # The squeeze's first target is the farthest of all from what the arm
        # was sent: about 0.03 rad, on the second joint. It lies inside what
        # the human program lets a joint target lie from the arm
        # (ik.max_ahead_rad of configs/human_rebot.yaml), and that inside the
        # Thor's step limit. No later target left the Thor's own behind.
        assert 0.031 < off_the_stops < 0.033 < HUMAN_AHEAD < human.max_step_rad
        targets = hand.targets()
        np.testing.assert_allclose(targets[0], first, atol=1e-12)
        assert np.abs(np.diff(targets, axis=0)).max() <= own + 1e-9
        # The arm stands where the hand stopped: 20 cm up, less what the hand
        # had risen when the squeeze was read.
        start_tip = solver.fk(solver.inside(reading))[:3, 3]
        rise = solver.fk(sent[-1])[:3, 3] - start_tip
        assert rise[:2] == pytest.approx([0.0, 0.0], abs=1e-3)
        assert LIFT_M - 2 * HAND_SPEED * period <= rise[2] <= LIFT_M + 1e-3
        np.testing.assert_allclose(sent[-1], targets[-1], atol=1e-12)
        assert sdk.disconnects == 0 and arm.torque_on()

        # The typed rest, then the hand-back.
        rest = h.client.wait_result(h.client.rest(), timeout_s=5.0)
        assert rest.status == "completed", rest.reason
        assert h.app.motion_state is MotionState.REST_HOLD
        assert sdk.arm.sent[-1][0] == [0.0] * 6
        count = len(sdk.arm.sent), len(sdk.gripper.sent)
        handback = h.client.request_owner("handback", reason="right A held 1.0 s")
        back = h.client.wait_result(handback, timeout_s=5.0)
        assert back.status == "completed", back.reason
        assert not h.app.takeover_open
        # The hand-back sends the motors nothing, the jaw motor included.
        assert (len(sdk.arm.sent), len(sdk.gripper.sent)) == count
        assert sdk.disconnects == 0 and arm.torque_on()
    finally:
        h.close()


@apai
def test_the_same_takeover_is_refused_on_the_rig_without_the_viewers_live_picture(
    robot_rig, clock, monkeypatch, tmp_path
):
    # The rig file as it ships, with human driving switched on, on APAI's
    # driver: without a VIEW_STATUS of the viewer no takeover is taken.
    backend = rs.apai_backend
    on = dataclasses.replace(robot_rig.human, enabled=True)
    profile = rig_profile(tmp_path)
    config = backend.config_for_profile(
        dataclasses.replace(robot_rig, human=on), profile
    )
    arm, sdk = rs.rs_arm(config, profile, clock, monkeypatch)
    checkers = backend.build_apai_checkers(config, profile, clock)
    h = AppHarness(config, arm, checkers, clock, app_options={"driver": "real"})
    try:
        h.start()
        before = h.app.snapshot()
        feed(h, view=False)
        none = (
            "the live view is not fresh: no VIEW_STATUS has arrived; show the "
            "viewer's live picture in a visible browser tab"
        )
        assert human_facts(h)["takeover"] == none
        refused = ask_takeover(h)
        assert (refused.status, refused.reason) == ("refused", none)
        assert h.app.snapshot() == before and not h.app.takeover_open
        assert sdk.arm.sent == [] and sdk.disconnects == 0 and arm.torque_on()
        # With a fresh VIEW_STATUS the same request is taken.
        assert take_over(h).status == "completed"
        assert sdk.arm.sent == []
    finally:
        h.close()


def test_the_rig_human_file_names_the_bounds_the_tests_of_a_person_drive_with():
    # The hands of this file run on the rig's human file itself; these are
    # the values the tests name beside it.
    rig = shipped("human_rebot.yaml")
    assert rig["retarget"]["max_linear_velocity"] == TIP_SPEED > HAND_SPEED
    assert rig["retarget"]["max_angular_velocity"] == TIP_TURN
    assert rig["ik"]["max_jump_rad"] == 0.10  # a solution farther off is a jump
    assert rig["ik"]["max_ahead_m"] == HAND_AHEAD_M
    assert rig["ik"]["max_ahead_rad"] == HUMAN_AHEAD
    # The share of the Thor's clamp is the human program's own.
    assert human_logic.JOINT_SPEED_SHARE == JOINT_SHARE
    assert human_logic.THOR_SPEED_MARGIN == SPEED_MARGIN
    # A squeeze's first target the Thor would refuse ends the engagement in
    # the human program first: its limit lies below the Thor's, in the rig's
    # robot file and in the file of the headset checks before power, which
    # runs with the same human file.
    for name in ("robot_app_rebot.yaml", "robot_app_human_check.yaml"):
        step = shipped(name)["limits"]["human"]["max_step_rad"]
        assert HUMAN_AHEAD < step == HUMAN_STEP, name
    # The one-machine demos keep their own pair.
    demo = shipped("robot_app.yaml")["limits"]["human"]["max_step_rad"]
    assert shipped("human.yaml")["ik"]["max_ahead_rad"] == 0.08 < demo == 0.1


# The edge of the rig file's human joint box. A STOP makes nobody the control
# owner and leaves the takeover open. A new takeover is refused where the
# human checker refuses the measured pose, and a typed rest, the operator's
# return to rest confirmed with "path is clear", is taken only from inside
# rest.region_*. The outer band is the part of the region outside the box.

OVER_RAD = 0.005  # a joint driven to a bound reads this far outside it
BAND_RAD = 0.01  # how far outside the box the pose in the outer band lies

# Per bound that has the margin, a pose there; the bound's own joint is filled
# in by beside(). With that joint 0.01 rad inside its bound APAI's human
# checker of the rebot_rs profile takes the pose, and with it up to BAND_RAD
# outside, APAI's recovery checker takes every setpoint of the return to rest.
BESIDE = {
    (0, "min"): (0.0, 0.3, 0.3, 1.5, -1.0, 0.0),
    (0, "max"): (0.0, 0.3, 0.3, 1.5, 1.0, 0.0),
    (1, "max"): (0.0, 0.0, 0.3, 1.5, 0.0, 0.0),
    (2, "max"): (0.0, 0.9, 0.0, -1.5, 0.0, 0.0),
    (3, "min"): (0.0, 0.6, 1.2, 0.0, 0.0, 0.0),
    (3, "max"): (0.0, 0.6, 0.1, 0.0, 0.0, 0.0),
    (4, "min"): (0.0, 0.3, 0.3, 0.0, 0.0, 0.0),
    (4, "max"): (0.0, 0.3, 0.3, 0.0, 0.0, 0.0),
    (5, "min"): (0.0, 0.3, 0.3, 0.5, 1.0, 0.0),
    (5, "max"): (0.0, 0.3, 0.3, 0.5, -1.0, 0.0),
}
REST_REFUSED = "rest: refused: joint index {} at {:.4f} rad is outside the tested "


def named(bound: tuple[int, str]) -> str:
    return f"joint{bound[0]}_{bound[1]}"


def beside(config: RobotAppConfig, bound: tuple[int, str], off: float) -> list[float]:
    """A pose whose joint lies `off` rad outside this bound of the human joint box.

    A negative `off` lies inside the box. The other joints are BESIDE's, or 0.
    """
    joint, side = bound
    human = config.limits.human
    pose = list(BESIDE.get(bound, (0.0,) * config.n_joints))
    if side == "min":
        pose[joint] = human.joint_min[joint] - off
    else:
        pose[joint] = human.joint_max[joint] + off
    return pose


class PersonRig(NamedTuple):
    """The rig file's robot app with human driving switched on, and its arm."""

    h: AppHarness
    place: Callable[[Sequence[float]], None]  # the arm reads this pose and holds
    sent: Callable[[], list[list[float]]]  # every joint target the motors got


@pytest.fixture(params=["sim", pytest.param("apai", marks=apai)])
def person_rig(request, robot_rig, clock, monkeypatch, tmp_path) -> Iterator[PersonRig]:
    """The rig file's robot app at rest, started, with human driving switched on.

    Once on the simulated arm with its checkers, which read exactly what was
    sent and know no kinematics, and once on APAI's driver of the rebot_rs
    profile over the stand-in motor SDK, with APAI's checkers. The app is
    built without a new arm port for "motors on again", so a typed rest ends
    at rest with the motors on, as it does on the rig while a takeover is
    open; with nobody owning the arm the rig's typed rest also closes the
    jaws and switches the motors off.
    """
    # Human driving ships switched off in the rig file: on here, in memory only.
    on = dataclasses.replace(robot_rig.human, enabled=True)
    config = dataclasses.replace(robot_rig, human=on)
    yield from person_rig_on(request.param, config, clock, monkeypatch, tmp_path)


def person_rig_on(
    kind: str, config: RobotAppConfig, clock: FakeClock, monkeypatch, tmp_path
) -> Iterator[PersonRig]:
    """person_rig with this configuration: "sim" or "apai", as its two params."""
    if kind == "sim":
        rest_q = list(config.rest.rest_q)
        arm = SimArm(n_joints=config.n_joints, clock=clock, q0=rest_q)
        h = AppHarness(config, arm, basic_checkers(config, clock), clock)
        place, sent = h.hold_at, h.sent
    else:
        backend = rs.apai_backend
        profile = rig_profile(tmp_path)
        config = backend.config_for_profile(config, profile)
        arm, sdk = rs.rs_arm(config, profile, clock, monkeypatch)
        checkers = backend.build_apai_checkers(config, profile, clock)
        h = AppHarness(config, arm, checkers, clock)
        # APAI's driver refuses a full read that lies farther from its last
        # good one than the arm can travel in the time between, which it takes
        # from the machine's clock. A return to rest of 40 s on the fake clock
        # lasts a fraction of a second there: the driver reads the app's clock.
        driver = arm.backend
        app_time = types.SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep)
        monkeypatch.setattr(sys.modules[type(driver).__module__], "time", app_time)

        def place(pose: Sequence[float]) -> None:
            for motor, value in zip(sdk.arm.joint_names, pose):
                sdk.arm._mm[motor].value = value
            # The arm is here without having travelled: the driver's last good
            # full read is this pose.
            driver._last_q = driver._read_positions()
            driver._last_q_t = clock.monotonic()
            h.app._motion.set(MotionState.HOLD)

        def sent() -> list[list[float]]:
            return [q for q, _ in sdk.arm.sent]

    try:
        h.start()
        yield PersonRig(h, place, sent)
    finally:
        h.close()


def refused_for_the_human_joint_box(h: AppHarness) -> None:
    """A takeover asked now is refused by the human joint box; it names the rest."""
    before = h.app.snapshot()
    feed(h)  # fresh controller data and a live view: neither is the reason
    refused = ask_takeover(h)
    assert refused.status == "refused"
    assert refused.reason.startswith(OUTSIDE_HUMAN_LIMITS), refused.reason
    assert "is outside the human joint limits" in refused.reason
    assert refused.reason.endswith("; type rest")
    assert h.app.snapshot() == before


def typed_rest(h: AppHarness) -> str:
    """Type rest and "path is clear" at the Thor terminal; the terminal's answer."""
    return h.thor_terminal().ask("rest", "path is clear", answer="rest: ")


def at_rest_after_the_return(rig: PersonRig) -> None:
    """The return to rest ran to its end, and a takeover is taken there."""
    h = rig.h
    assert h.app.motion_state is MotionState.REST_HOLD
    assert rig.sent()[-1] == list(h.config.rest.rest_q)
    assert h.arm.torque_on()
    assert take_over(h).status == "completed"


@pytest.mark.parametrize("bound", list(BESIDE), ids=named)
def test_a_typed_rest_is_taken_after_a_stop_just_outside_the_rig_human_box(
    person_rig, bound
):
    h, place, sent = person_rig
    # A person owns the arm, one joint 0.01 rad inside a bound of the box.
    place(beside(h.config, bound, -0.01))
    take_over(h)
    assert h.app.snapshot().owner is Owner.HUMAN
    # The joint then reads a few thousandths of a rad outside, and a STOP comes.
    place(beside(h.config, bound, OVER_RAD))
    h.client.stop(reason="right B", sender="controller")
    h.client.wait_state(lambda s: s.owner == "nobody" and s.stop_number == 1)
    assert h.app.takeover_open
    # No squeeze brings the joint back: a new takeover is refused there, and
    # the agent gets no task while the takeover is open.
    refused_for_the_human_joint_box(h)
    assert final(h, h.client.request_owner("agent")).reason == TAKEOVER_OPEN
    assert sent() == []
    # The reading lies inside rest.region_*: the typed rest is the way out.
    assert typed_rest(h) == "rest: completed"
    at_rest_after_the_return(person_rig)


@pytest.mark.parametrize("bound", list(BESIDE), ids=named)
def test_the_outer_band_of_the_rig_file_refuses_a_takeover_and_takes_a_typed_rest(
    person_rig, bound
):
    h, place, sent = person_rig
    joint, _ = bound
    # What the margin costs. The arm holds where an agent's move may end:
    # inside the region, outside the human joint box. Nobody owns it.
    band = beside(h.config, bound, BAND_RAD)
    rest = h.config.rest
    assert rest.region_min[joint] < band[joint] < rest.region_max[joint]
    place(band)
    assert h.app.snapshot().owner is Owner.NOBODY
    refused_for_the_human_joint_box(h)
    assert not h.app.takeover_open and sent() == []
    assert typed_rest(h) == "rest: completed"
    at_rest_after_the_return(person_rig)


@pytest.mark.parametrize("bound", ON_STOPS, ids=named)
def test_below_the_two_bounds_without_the_margin_a_typed_rest_is_refused(
    person_rig, bound
):
    # A known limit, left as it is. The second and third joint lie on their
    # stops at rest, and a joint target cannot drive a joint below its stop:
    # a reading below the region's -0.05 there is no tracking error. A margin
    # at these two bounds would take its width from a takeover at rest.
    h, place, sent = person_rig
    joint, _ = bound
    place(beside(h.config, bound, -0.01))
    take_over(h)
    under = beside(h.config, bound, OVER_RAD)
    place(under)
    h.client.stop(reason="right B", sender="controller")
    h.client.wait_state(lambda s: s.owner == "nobody" and s.stop_number == 1)
    refused_for_the_human_joint_box(h)
    refused = typed_rest(h)
    assert refused.startswith(REST_REFUSED.format(joint, under[joint])), refused
    assert refused.endswith("recovery region -0.0500..2.0944")
    assert sent() == [] and h.arm.torque_on()


# The table on the rig file. A checker's table clearance is the height over
# the table plane under which it takes only a step that rises. A person's
# checker has its own, limits.human.table_clearance_m: 0.0, the table plane.
# The agent's checker keeps APAI's safety.table_clearance, and a return to
# rest starts only above rest.table_clearance_m: 2 cm each. A tip under a
# checker's clearance is low for it.

# Poses of the rebot_rs arm model inside the rig's human joint box: the gripper
# tip 1.1 cm over the table, 0.7 cm over it, 0.4 cm under the table plane, and
# 3.3 cm over the table.
TIP_LOW = [0.0, 1.68, 0.7, 0.0, 0.5, 0.0]
TIP_LOWER = [0.0, 1.69, 0.7, 0.0, 0.5, 0.0]
TIP_UNDER = [0.0, 1.72, 0.7, 0.0, 0.5, 0.0]
TIP_CLEAR = [0.0, 1.62, 0.7, 0.0, 0.5, 0.0]
# rad a hand's target runs ahead of the last joint target sent: inside the
# Thor's step limit.
STRIDE = 0.08
# What a typed rest is refused with while the tip is under 2 cm.
REST_UNDER_2_CM = "the gripper tip is at z={z:.3f} m, below the table clearance 0.020 m"


def swung(pose: Sequence[float], by: float) -> list[float]:
    """pose with the first joint turned on by `by` rad: the tip at the same height."""
    return [pose[0] + by, *pose[1:]]


class JointHand:
    """A hand that squeezes toward a pose: keep_human_fed's setpoint.

    Its target runs at most `stride` per joint ahead of the last joint target
    the motors got. The grip is released once they got the goal.
    """

    def __init__(self, rig: PersonRig, stride: float = STRIDE) -> None:
        self.rig = rig
        self.stride = stride
        self.goal: list[float] | None = None  # None: the grip is released
        keep_human_fed(rig.h, self)

    def __call__(self) -> HumanSetpoint:
        if self.goal is None:
            return setpoint(self.rig.h)
        last = self.rig.sent()[-1]
        if max(abs(to - at) for at, to in zip(last, self.goal)) < 1e-9:
            self.goal = None
            return setpoint(self.rig.h)
        return setpoint(self.rig.h, self.ahead(last))

    def ahead(self, last: Sequence[float]) -> list[float]:
        """The target that leads `last` toward the goal."""
        stride = self.stride
        return [
            at + max(-stride, min(stride, to - at)) for at, to in zip(last, self.goal)
        ]

    def squeeze(self, measured: Sequence[float], goal: Sequence[float]) -> None:
        """Squeeze at the measured pose toward goal; the human drive has ended."""
        h = self.rig.h
        self.goal = None
        feed(h)  # fresh controller data: the grip is released
        self.goal = [float(value) for value in goal]
        feed(h, setpoint(h, self.ahead(measured)))
        h.idle()


@pytest.mark.parametrize(
    "person_rig", [pytest.param("apai", marks=apai)], indirect=True
)
def test_a_person_moves_the_gripper_tip_freely_over_the_table_with_the_rig_file(
    person_rig,
):
    # Only APAI's checkers know a table: the simulated arm's have no such rule.
    h, place, sent = person_rig
    human, recovery = h.checkers.human, h.checkers.recovery
    assert h.config.limits.human.table_clearance_m == RIG_TIP_FLOOR
    assert h.config.rest.table_clearance_m == REST_CLEARANCE_M
    place(TIP_LOW)
    at = human.tip_state(TIP_LOW, None)
    # 1.1 cm over the table: the human checker takes the pose and the tip is
    # not low for a person. It is low for a return to rest.
    assert RIG_TIP_FLOOR < at.z < REST_CLEARANCE_M and at.low is None
    human.check_pose(TIP_LOW)
    under_2_cm = REST_UNDER_2_CM.format(z=at.z)
    assert recovery.tip_blocked(TIP_LOW, None) == under_2_cm
    assert typed_rest(h) == f"rest: refused: {under_2_cm}"
    # A takeover is granted, with no word about a low tip.
    number = take_over(h).detail["owner_number"]
    assert h.heard("owner")[-1][1] == TAKEN_OVER.format(number=number)
    assert h.app.snapshot().owner is Owner.HUMAN and sent() == []
    ended = drives(h)
    hand = JointHand(person_rig)

    def heights(count: int) -> list[float]:
        """The tip's height at each of the last `count` joint targets sent."""
        return [human.tip_state(q, None).z for q in sent()[-count:]]

    # Down: every setpoint lowers the tip, to 0.7 cm over the table.
    hand.squeeze(TIP_LOW, TIP_LOWER)
    assert [(end.status, end.sent) for end in ended] == [("released", 1)]
    assert sent()[-1] == pytest.approx(TIP_LOWER, abs=1e-9)
    assert heights(1)[0] == pytest.approx(0.0072, abs=1e-4)
    # Sideways at that height: the first joint turns 0.4 rad at the Thor's
    # clamp, 0.98 of the owner's 1.6 rad/s, and the tip neither rises nor falls.
    side = swung(TIP_LOWER, 0.4)
    hand.squeeze(TIP_LOWER, side)
    slide = sent()[1:]
    assert [(end.status, end.sent) for end in ended[1:]] == [("released", len(slide))]
    assert slide[-1] == pytest.approx(side, abs=1e-9) and len(slide) == 13
    steps = np.abs(np.diff(np.array([TIP_LOWER, *slide]), axis=0)).max(axis=1)
    clamp = SPEED_MARGIN * HUMAN_SPEED * h.config.executor.period_s
    assert steps[:-1] == pytest.approx(clamp, abs=1e-12)
    assert heights(len(slide)) == pytest.approx([0.0072] * len(slide), abs=1e-4)
    tips = [human.harness.kin.fk(np.array(q))[:3, 3] for q in (TIP_LOWER, side)]
    assert np.linalg.norm(tips[1] - tips[0]) > 0.14
    # A target whose tip is under the table plane: APAI's human checker
    # refuses the step, nothing is sent and the arm holds.
    before = len(sent())
    hand.squeeze(side, swung(TIP_UNDER, 0.4))
    assert [(end.status, end.sent) for end in ended[2:]] == [("refused", 0)]
    under = "TCP z=-0.004 below table clearance 0.000 outside the grasp exemption zone"
    assert under in ended[2].reason and human.harness.violations == [under]
    assert len(sent()) == before and h.arm.torque_on()
    assert h.app.snapshot().owner is Owner.HUMAN
    # Up to 3.3 cm over the table, above the clearance of a return to rest.
    clear = swung(TIP_CLEAR, 0.4)
    hand.squeeze(side, clear)
    assert [(end.status, end.sent) for end in ended[3:]] == [("released", 3)]
    assert sent()[-1] == pytest.approx(clear, abs=1e-9)
    assert heights(1)[0] > REST_CLEARANCE_M
    assert recovery.tip_blocked(clear, None) is None
    assert len(h.heard("human")) == 1  # the refused squeeze's, none since
    assert human.harness.violations == [under]
    # With the tip above 2 cm the typed rest is taken; the takeover stays open.
    assert typed_rest(h) == "rest: completed"
    assert h.app.motion_state is MotionState.REST_HOLD
    assert sent()[-1] == list(h.config.rest.rest_q)
    assert h.arm.torque_on() and h.app.takeover_open


@pytest.mark.parametrize(
    "person_rig", [pytest.param("apai", marks=apai)], indirect=True
)
def test_a_gripper_tip_under_the_table_plane_is_taken_over_and_lifted_out(person_rig):
    # The arm holds with the gripper tip 4 mm under the table plane, as the
    # arm model has it: under a person's own clearance. There the human
    # checker takes only a step that rises.
    h, place, sent = person_rig
    human = h.checkers.human
    place(TIP_UNDER)
    low = human.tip_state(TIP_UNDER, None)
    assert low.z == pytest.approx(-0.004, abs=5e-4) and low.low is not None
    # The human checker refuses the pose, and for the low tip alone.
    with pytest.raises(Refusal, match=r"^TCP z=-0\.004 below table clearance 0\.000"):
        human.check_pose(TIP_UNDER)
    human.check_low_pose(TIP_UNDER)
    # A takeover is granted all the same, and it says what a person can do.
    number = take_over(h).detail["owner_number"]
    assert h.heard("owner")[-1][1] == TAKEN_OVER.format(number=number) + LOW_TIP
    assert h.app.snapshot().owner is Owner.HUMAN and sent() == []
    ended = drives(h)
    # A level hand, 5 cm to the left in a second. The human program first
    # takes the tip straight up, out from under the height the Thor names;
    # then on to its stop 0.5 cm over the table plane and to the left.
    rows = hand_rows(HAND_LEFT, 0.05, 0.05, hold_s=3.0)
    hand = ProgramHand(h, rows)
    hand.run()
    targets = np.array(sent())
    assert [(end.status, end.sent) for end in ended] == [("released", len(targets))]
    assert hand.ended() == {} and h.heard("human") == []
    assert human.harness.violations == []
    first = tip_of(hand.solver.inside(TIP_UNDER))
    tips = np.array([tip_of(q) for q in targets])
    slack = hand.settings.ik.tol
    under = tips[:, 2] < RIG_TIP_FLOOR
    assert under.any() and not under[-1]
    assert np.abs(tips[under][:, :2] - first[:2]).max() <= slack
    assert np.diff(tips[:, 2]).min() > -slack
    went = tips[-1] - first
    np.testing.assert_allclose(went, [0.0, 0.05, TIP_STOP_M - first[2]], atol=2e-3)
    assert tips[-1][2] == pytest.approx(TIP_STOP_M, abs=2e-4)
    assert not any("raise" in note for note in hand.notes())


# The step limit of the rig file: limits.human.max_step_rad. A squeeze starts a
# human drive. Its first target is held against the measured pose and every
# later one against the last joint target sent; one beyond the limit ends the
# drive, refused, and the arm holds.

# The home pose of APAI's rebot_rs profile: the arm raised over the table.
READY = [0.0, 1.2, 1.2, 0.0, 0.0, 0.0]
ONE_JOINT, EVERY_JOINT = (0,), (0, 1, 2, 3, 4, 5)
# Two more poses of the arm model: stretched forward, and folded near rest.
STRETCHED = [0.0, 1.5, 0.6, 0.0, 0.3, 0.0]
NEAR_REST = [0.0, 0.1, 0.1, 0.0, 0.0, 0.0]
by_joints = pytest.mark.parametrize(
    "joints", [ONE_JOINT, EVERY_JOINT], ids=["one joint", "every joint"]
)


def away(joints: Sequence[int], by: float) -> list[float]:
    """READY with these joints moved on by `by` rad."""
    return [q + (by if joint in joints else 0.0) for joint, q in enumerate(READY)]


def squeezing_at_ready(
    rig: PersonRig, goal: Sequence[float], stride: float
) -> tuple[JointHand, list[Any]]:
    """A person takes the arm over at READY and squeezes toward goal.

    The hand's target runs `stride` ahead of the last joint target sent.
    Returns the hand and how each human drive ended.
    """
    rig.place(READY)
    take_over(rig.h)
    ended = drives(rig.h)
    hand = JointHand(rig, stride)
    hand.squeeze(READY, goal)
    return hand, ended


@by_joints
def test_the_first_target_of_a_squeeze_is_taken_just_inside_the_step_limit(
    person_rig, joints
):
    # The largest jump a person can ask of the arm at a squeeze: 0.10 rad, 5.7
    # degrees, on every joint at once. On APAI's rebot_rs model that moves the
    # gripper tip up to 14.6 cm from READY, 13.2 cm with the arm stretched
    # forward and 12.2 cm near rest: the test of the tip's travel below.
    h, _, sent = person_rig
    goal = away(joints, 0.099)
    _, ended = squeezing_at_ready(person_rig, goal, stride=1.0)
    targets = sent()
    # Taken in four setpoints, 0.08 s: three at the speed clamp and the rest.
    assert [(end.status, end.sent) for end in ended] == [("released", 4)]
    assert targets[-1] == pytest.approx(goal, abs=1e-12)
    clamp = SPEED_MARGIN * HUMAN_SPEED * h.config.executor.period_s
    steps = np.abs(np.diff(np.array([READY, *targets]), axis=0))
    assert steps.max() == pytest.approx(clamp, abs=1e-12)
    assert steps[:3, list(joints)] == pytest.approx(clamp, abs=1e-12)
    assert h.heard("human") == [] and h.arm.torque_on()


@by_joints
def test_a_first_target_beyond_the_step_limit_is_refused_and_the_arm_holds(
    person_rig, joints
):
    h, _, sent = person_rig
    hand, ended = squeezing_at_ready(person_rig, away(joints, 0.101), stride=1.0)
    assert [(end.status, end.sent) for end in ended] == [("refused", 0)]
    assert re.fullmatch(
        r"the target is 0\.101 rad from the arm on joint index \d, "
        r"the limit is 0\.1 rad",
        ended[0].reason,
    )
    # Refused, not clipped: nothing was sent, and the arm holds with its
    # motors on under the person.
    assert sent() == [] and h.arm.torque_on()
    assert h.app.snapshot().owner is Owner.HUMAN
    assert h.app.motion_state is MotionState.HOLD
    assert len(h.heard("human")) == 1
    # A new squeeze with a nearer target is taken.
    near = away(joints, 0.06)
    hand.squeeze(READY, near)
    assert [(end.status, end.sent) for end in ended[1:]] == [("released", 2)]
    assert sent()[-1] == pytest.approx(near, abs=1e-12)


def test_a_target_that_stays_inside_the_step_limit_is_followed_at_the_speed_clamp(
    person_rig,
):
    # The step limit bounds the jump, not the travel. A target that keeps
    # 0.099 rad ahead of the last joint target sent is followed at the Thor's
    # clamp, 0.98 of the owner's 1.6 rad/s: 0.7 rad in 0.46 s. The human
    # program asks for a little less: its joint target moves at 0.9 of that
    # clamp and stays one such step ahead, as the tests below hold.
    h, _, sent = person_rig
    goal = away(ONE_JOINT, 0.7)
    _, ended = squeezing_at_ready(person_rig, goal, stride=0.099)
    targets = sent()
    assert [(end.status, end.sent) for end in ended] == [("released", 23)]
    assert targets[-1] == pytest.approx(goal, abs=1e-9)
    clamp = SPEED_MARGIN * HUMAN_SPEED * h.config.executor.period_s
    steps = np.abs(np.diff(np.array([READY, *targets]), axis=0))[:, 0]
    assert steps[:-1] == pytest.approx(clamp, abs=1e-12) and steps[-1] <= clamp
    assert h.heard("human") == []


# The human program on the rig's robot app: the human program's own graph,
# solver and logic on configs/human_rebot.yaml make the joint targets, from
# READY, on the fake clock. The hand stays inside the tip box of the rig file,
# which APAI's human checker holds a person's gripper tip to: from READY that
# is 10 cm forward, 26 cm up and 50 cm to each side. The Thor reads the arm
# for 0.06 s before a drive's first setpoint, and this hand makes no pass
# meanwhile, so it is no faster than 50 cm a second: the rate limiter would
# take a longer step in one pass for a hand it rejects.

by_way = pytest.mark.parametrize(
    "way", [HAND_UP, HAND_BACK, HAND_LEFT], ids=["up", "back", "left"]
)


def tip_way(way: Sequence[float]) -> np.ndarray:
    """The way the gripper tip goes, in the robot's base axes, for a hand move."""
    x, y, z = way
    return np.array([-z, -x, y])


def program_at_ready(
    rig: PersonRig, rows: Sequence[dict[str, Any]], run: bool = True
) -> tuple[ProgramHand, list[Any]]:
    """A person takes the arm over at READY; the human program runs a script.

    Returns its hand and how each human drive ended.
    """
    rig.place(READY)
    take_over(rig.h)
    ended = drives(rig.h)
    hand = ProgramHand(rig.h, rows)
    if run:
        hand.run()
    return hand, ended


def clamp_of(h: AppHarness) -> float:
    """The farthest the Thor moves a person's joint with one setpoint, rad."""
    return SPEED_MARGIN * HUMAN_SPEED * h.config.executor.period_s


@by_way
@pytest.mark.parametrize("speed", [0.05, 0.2, 0.5])
def test_the_human_program_drives_the_rig_robot_app_at_any_hand_speed(
    person_rig, way, speed
):
    h, _, sent = person_rig
    metres, period = 0.10, h.config.executor.period_s
    rows = hand_rows(way, metres, speed, hold_s=1.5)
    hand, ended = program_at_ready(person_rig, rows)
    targets = sent()
    # One human drive, ended by the released grip: the Thor refused no target
    # and ended no drive, and the human program ended no engagement.
    assert [(end.status, end.sent) for end in ended] == [("released", len(targets))]
    assert h.heard("human") == [] and hand.ended() == {}
    counts = hand.logic.counts()
    assert (counts["engagements"], counts["released"]) == (1, 1)
    assert counts["needs_release"] == 0
    # No joint of the arm's joint targets was faster than 0.9 of the Thor's
    # clamp, the human program's own bound; the Thor's clamp cut no step.
    clamp = clamp_of(h)
    steps = np.abs(np.diff(np.array([READY, *targets]), axis=0)).max(axis=1)
    assert steps.max() <= JOINT_SHARE * clamp + 1e-9
    assert state_now(h).health["clamped"] == 0
    # Nor was the gripper tip faster than the hand speed limit, 1 cm a pass.
    solver = hand.solver
    tips = np.array([solver.fk(q)[:3, 3] for q in (READY, *targets)])
    tip_steps = np.linalg.norm(np.diff(tips, axis=0), axis=1)
    assert tip_steps.max() <= TIP_SPEED * period + 2e-4
    if speed >= 0.5:
        # A hand at the hand speed limit is faster than the joints allow
        # from READY: the fastest joint ran at its bound, 1.41 rad/s, and
        # the tip at 19 to 40 cm a second, by its way.
        assert steps.max() == pytest.approx(JOINT_SHARE * clamp, abs=1e-9)
        at_the_bound = steps > JOINT_SHARE * clamp - 1e-9
        assert int(np.sum(at_the_bound)) > 10
        assert 0.0035 < tip_steps[at_the_bound].min() < tip_steps.max() < 0.0082
    # The arm stands where the hand stopped: its way, less what the hand had
    # gone when the squeeze was read.
    moved = solver.fk(targets[-1])[:3, 3] - solver.fk(solver.inside(READY))[:3, 3]
    along = float(moved @ tip_way(way))
    assert metres - 2 * speed * period - 1e-3 <= along <= metres + 1e-3
    assert np.linalg.norm(moved - along * tip_way(way)) < 1e-3
    np.testing.assert_allclose(targets[-1], hand.targets()[-1], atol=1e-12)
    assert h.arm.torque_on() and h.app.snapshot().owner is Owner.HUMAN


@pytest.mark.parametrize("stop", ["a released grip", "right B"])
def test_the_arm_gets_no_setpoint_after_a_release_or_right_b_at_full_speed(
    person_rig, stop
):
    h, _, sent = person_rig
    period = h.config.executor.period_s
    # The hand goes 25 cm to the left in 0.5 s; 0.4 s after the squeeze it
    # lets go of the grip, or presses right B, with the arm on its way at
    # full speed and the hand ahead of it.
    rows = hand_rows(HAND_LEFT, 0.25, 0.5)
    change = {"squeeze": 0.0} if stop == "a released grip" else {"b": True}
    rows.insert(2, {"t": 0.44, "pos": [-0.20, *HAND_AT[1:]], **change})
    hand, ended = program_at_ready(person_rig, rows)
    targets = sent()
    clamp = clamp_of(h)
    steps = np.abs(np.diff(np.array([READY, *targets]), axis=0)).max(axis=1)
    assert steps[-1] == pytest.approx(JOINT_SHARE * clamp, abs=1e-9)
    # The pass that read it made the last HUMAN_SETPOINT with a joint target
    # before it; the arm was sent that target, or the one before, and none
    # after: it stands within one step of the Thor, 1.7 degrees a joint.
    last = max(index for index, made in enumerate(hand.sent) if made.engaged)
    assert not hand.sent[last + 1].engaged
    asked = hand.targets()
    behind = np.abs(np.array(targets[-1]) - asked[-1]).max()
    assert behind <= JOINT_SHARE * clamp + 1e-9 < math.radians(1.7)
    assert h.arm.torque_on() and h.app.motion_state is MotionState.HOLD
    # It stands short of the hand's 20 cm: it did not go on.
    solver = hand.solver
    travelled = solver.fk(targets[-1])[:3, 3] - solver.fk(READY)[:3, 3]
    assert 0.02 < float(np.linalg.norm(travelled)) < 0.15
    if stop == "a released grip":
        assert [(end.status, end.sent) for end in ended] == [("released", len(targets))]
        assert h.heard("human") == [] and h.app.snapshot().owner is Owner.HUMAN
        assert hand.logic.counts()["released"] == 1
    else:
        assert [(end.status, end.sent) for end in ended] == [("stopped", len(targets))]
        now = h.app.snapshot()
        assert now.owner is Owner.NOBODY and now.stop_level is StopLevel.STOP
        assert [event[2]["sender"] for event in h.heard("stop")] == ["controller"]
    assert len(sent()) == len(targets) and period == 0.02


@pytest.mark.parametrize(
    "person_rig", [pytest.param("apai", marks=apai)], indirect=True
)
def test_a_joint_that_is_blocked_ends_the_drive_as_a_contact_within_a_fifth_of_a_second(
    person_rig,
):
    # Only APAI's contact watch reads whether the arm follows: the simulated
    # arm's checkers have none. The first joint stops where it is after 20
    # setpoints of a move to the right, which turns it at full speed.
    h, _, sent = person_rig
    sdk = h.arm.backend._arm
    hand_right = tuple(-step for step in HAND_LEFT)
    rows = hand_rows(hand_right, 0.25, 0.5, hold_s=2.0)
    hand, ended = program_at_ready(person_rig, rows, run=False)
    blocked: list[int] = []

    def block() -> None:
        if len(sent()) >= 20 and not blocked:
            sdk.arm.caps["motor1"] = sdk.arm._mm["motor1"].value
            blocked.append(len(sent()))

    hand.on_pass = block
    hand.run()
    targets = sent()
    # The Thor ended the drive at the contact and holds at the measured pose:
    # APAI's contact watch saw the joint stand for 0.12 s while it was told
    # to move. That is 6 setpoints, and one more for the hold.
    [end] = ended
    assert end.status == "contact" and "something is blocking the arm" in end.reason
    after = len(targets) - blocked[0]
    assert after == 7
    held = sdk.arm.caps["motor1"]
    assert targets[-1][0] == pytest.approx(held, abs=1e-9)
    # The hold put the Thor's own joint target back to where the arm is. The
    # human program's lead saw its joint target that far ahead of an arm that
    # does not follow, and ended the engagement on its next pass.
    assert hand.ended() == {"solution_ahead": 1}
    assert hand.logic.counts()["needs_release"] == 0
    ahead = float(abs(hand.targets()[-1, 0] - held))
    assert 0.16 < ahead < 0.21  # 7 passes at 1.41 rad/s
    last = max(index for index, made in enumerate(hand.sent) if made.engaged)
    said = re.fullmatch(
        r"release the grip and squeeze again: the solution is (0\.\d{3}) rad "
        r"ahead of the arm",
        hand.sent[last + 1].note,
    )
    assert said and float(said[1]) > HUMAN_AHEAD
    assert not any(made.engaged for made in hand.sent[last + 1 :])
    assert len(h.heard("human")) == 1 and h.arm.torque_on()
    assert h.app.snapshot().owner is Owner.HUMAN
    print(f"\nblocked: {after} setpoints to the hold; target {ahead:.3f} rad ahead")


# The tip box. APAI's human checker holds a person's gripper tip in the box
# the rig file names for a person, along the arm's base axes: 10 to 55 cm in
# front of the base, 50 cm to each side, from 1 cm under the table plane to
# 70 cm above it. The agent and a return to rest keep the workspace box of
# the rebot_rs profile. The robot app names a person's box in WELCOME; the
# human program keeps the tip of the pose it solves for 1 cm inside its
# walls, so the tip stops at a wall and slides along it. It names two more
# of that checker's bounds there: the table clearance of a person, the table
# plane on the rig, which the human program stops the tip 0.5 cm above, and
# the human joint box, which its joint target stops 0.01 rad inside.

TIP_MARGIN_M = 0.01  # human/logic.py, TIP_BOX_MARGIN_M
JOINT_MARGIN_RAD = 0.01  # human/logic.py, JOINT_BOX_MARGIN_RAD
# Hand moves in the stage space that push the gripper tip through each wall,
# with the base axis the tip moves along and the side of the box it meets.
WALLS = {
    "front": ((0.0, 0.0, -1.0), 0, 1),
    "back": (HAND_BACK, 0, 0),
    "left": (HAND_LEFT, 1, 1),
    "right": ((1.0, 0.0, 0.0), 1, 0),
    "top": (HAND_UP, 2, 1),
    "bottom": ((0.0, -1.0, 0.0), 2, 0),
}
# A third pose: the arm turned to the right, half raised.
TURNED = [0.5, 1.3, 1.0, 0.0, 0.2, 0.0]
WALL_POSES = {"ready": READY, "stretched": STRETCHED, "turned": TURNED}
PUSH_M = 0.45  # how far the hand is pushed toward a wall
# What a hand pushed 45 cm toward each wall from each pose meets, at 20 and
# at 50 cm a second alike: where the tip comes to stand, and what holds the
# arm there. The tip stands at a "wall", 1 cm inside it; at the "table",
# 0.5 cm over the table plane; at the "hand", the end of the hand's 45 cm;
# or "short" of the hand's point, on the edge of what the arm reaches. What
# holds the arm: "joint N", joint N at the human joint box; "reach", the
# hand's pose has no solution; "", nothing. Held so, the arm takes the tip
# to the hand's point all the same where it reaches that by position alone:
# the wrist gives way for it (`ik.reach.wrist: second`), and the note says
# what holds the arm. No push ends the engagement.
MET = {
    "ready": {
        "front": ("wall", ""),
        "back": ("wall", ""),
        "left": ("hand", "joint 2"),
        "right": ("hand", "joint 2"),
        "top": ("wall", "joint 3"),
        "bottom": ("table", "joint 2"),
    },
    "stretched": {
        "front": ("wall", "joint 2"),
        "back": ("wall", "reach"),
        "left": ("short", "joint 2"),
        "right": ("hand", "joint 2"),
        "top": ("hand", "joint 3"),
        "bottom": ("table", ""),
    },
    "turned": {
        "front": ("wall", ""),
        "back": ("wall", "reach"),
        "left": ("hand", ""),
        "right": ("wall", "joint 2"),
        "top": ("wall", "joint 3"),
        "bottom": ("table", "joint 2"),
    },
}


@apai
def test_the_solvers_gripper_tip_is_the_tcp_of_the_rig_checker(
    robot_rig, clock, tmp_path
):
    # The point the human program's IK calls the gripper tip against the TCP
    # the rig's human checker holds to its box, over the human joint box.
    profile = rig_profile(tmp_path)
    config = rs.apai_backend.config_for_profile(robot_rig, profile)
    checkers = rs.apai_backend.build_apai_checkers(config, profile, clock)
    human = checkers.human
    harness = human.harness
    settings = yaml.safe_load((CONFIGS / "human_rebot.yaml").read_text())
    solver = Solver.from_apai(settings["ik"]["apai_arm"])
    low, high = np.array(HUMAN_LOW), np.array(HUMAN_HIGH)
    poses = np.random.default_rng(7).uniform(low, high, size=(5000, len(low)))
    apart = max(
        float(np.linalg.norm(solver.fk(q)[:3, 3] - harness.kin.fk(q)[:3, 3]))
        for q in [*poses, low, high, READY, STRETCHED, list(robot_rig.rest.rest_q)]
    )
    # The same point, to the last bit: both are the FK of APAI's rebot_rs
    # model. The margin of 1 cm therefore only has to cover what a solve
    # leaves of its pose (ik.tol, 0.1 mm) and how far a setpoint of the Thor
    # lies off the way between two joint targets.
    assert apart == 0.0
    assert human_logic.TIP_BOX_MARGIN_M == TIP_MARGIN_M
    assert settings["ik"]["tol"] <= TIP_MARGIN_M / 50
    # The rig sets no base_pose. A person's box is the rig file's; the agent
    # and a return to rest keep the profile's workspace.
    assert harness.base_pose is None
    assert human.tip_box() == RIG_TIP_BOX
    for other in (checkers.agent, checkers.recovery):
        assert other.tip_box() == PROFILE_TIP_BOX
    print(f"\nthe solver's tip and the checker's TCP: at most {apart:g} m apart")


def test_the_rig_robot_app_names_the_bounds_of_its_human_checker(person_rig):
    h = person_rig.h
    welcome, human = h.client.welcome, h.checkers.human
    named = welcome.human_tip_box
    box = human.tip_box()
    if box is None:
        # The simulated arm's checkers know no kinematics: no box, no table.
        assert named is None
        assert human.tip_floor() is None and welcome.human_tip_floor is None
    else:
        assert named == [list(RIG_TIP_BOX[0]), list(RIG_TIP_BOX[1])]
        assert named == [list(box[0]), list(box[1])]
        # The height under which tip_state() gives a person's tip as low: the
        # table plane and the table clearance the file names for a person,
        # which is that of the human checker's harness as well.
        limits = human.harness.limits
        clearance = h.config.limits.human.table_clearance_m
        assert clearance == limits.table_clearance == 0.0
        assert human.tip_floor() == limits.table_z + clearance == RIG_TIP_FLOOR
        assert welcome.human_tip_floor == RIG_TIP_FLOOR
        # The agent and a return to rest keep 2 cm.
        for other in (h.checkers.agent, h.checkers.recovery):
            assert other.harness.limits.table_clearance == REST_CLEARANCE_M
            assert other.tip_floor() == limits.table_z + REST_CLEARANCE_M
        assert h.config.rest.table_clearance_m == REST_CLEARANCE_M
    # Both checkers hold a person's joint target in the file's human joint box.
    assert welcome.human_joint_box == [list(HUMAN_LOW), list(HUMAN_HIGH)]
    assert human.joint_box() == (list(HUMAN_LOW), list(HUMAN_HIGH))
    assert welcome.human_max_joint_speed == HUMAN_SPEED


@pytest.mark.parametrize(
    "person_rig", [pytest.param("apai", marks=apai)], indirect=True
)
@pytest.mark.parametrize("speed", [0.2, 0.5])
@pytest.mark.parametrize("wall", list(WALLS))
@pytest.mark.parametrize("pose", list(WALL_POSES))
def test_a_hand_pushed_through_a_wall_of_the_tip_box_ends_no_drive(
    person_rig, pose, wall, speed
):
    h, _, sent = person_rig
    start = WALL_POSES[pose]
    way, axis, side = WALLS[wall]
    person_rig.place(start)
    take_over(h)
    ended = drives(h)
    # 45 cm toward the wall, then the hand stays there for 3 s.
    hand = ProgramHand(h, hand_rows(way, PUSH_M, speed, hold_s=3.0))
    hand.run()
    targets = np.array(sent())
    solver = hand.solver
    tips = np.array([solver.fk(q)[:3, 3] for q in targets])
    low, high = (np.array(corner) for corner in RIG_TIP_BOX)
    # No setpoint's tip left the box or came nearer the table plane than
    # 0.5 cm, and no joint left the human joint box.
    assert np.all(tips >= low) and np.all(tips <= high)
    assert tips[:, 2].min() > TIP_STOP_M - 2e-4
    assert np.all(targets >= np.array(HUMAN_LOW))
    assert np.all(targets <= np.array(HUMAN_HIGH))
    # Every drive went on until the grip was released: the Thor refused
    # nothing and the human program ended nothing.
    assert [(end.status, end.sent) for end in ended] == [("released", len(targets))]
    assert hand.ended() == {} and h.heard("human") == []
    assert h.checkers.human.harness.violations == []
    stop, held = MET[pose][wall]
    reach = hand.settings.ik.reach
    assert reach.wrist == "second"
    home = solver.fk(solver.inside(start))
    first = home[:3, 3]
    bound = RIG_TIP_BOX[side][axis] + (TIP_MARGIN_M if side == 0 else -TIP_MARGIN_M)
    notes = [made.note for made in hand.sent if made.engaged]
    at_wall = f"at the workspace limit: {wall}"
    moved = tips[-1] - first
    off_axis = np.delete(moved, axis)
    # The arm stands at the end, and its tip never went back from the point
    # the hand asked it to: the hand's, held inside the walls and above the
    # table.
    assert np.abs(np.diff(targets[-20:], axis=0)).max() == 0.0
    inside_low = low + TIP_MARGIN_M
    inside_low[2] = RIG_TIP_FLOOR + TIP_STOP_M
    asked = np.clip(first + PUSH_M * tip_way(way), inside_low, high - TIP_MARGIN_M)
    off = np.linalg.norm(asked - tips, axis=1)
    assert np.diff(off).max() <= 1e-4
    # No setpoint took the tip, or a joint, further than a pass of a hand in
    # reach does: the hand speed limit and 0.9 of the Thor's clamp.
    period = h.config.executor.period_s
    tip_steps = np.linalg.norm(np.diff(tips, axis=0), axis=1)
    assert tip_steps.max() <= hand.settings.retarget.max_linear_velocity * period + 2e-4
    joint_steps = np.abs(np.diff(targets, axis=0)).max(axis=1)
    assert joint_steps.max() <= JOINT_SHARE * clamp_of(h) + 1e-9
    if stop == "wall":
        # The tip stands 1 cm inside the wall, within what a solve leaves,
        # straight ahead of where it began, and the note names the wall.
        assert tips[-1][axis] == pytest.approx(bound, abs=2e-4)
        assert abs(tips[:, axis] - RIG_TIP_BOX[side][axis]).min() > TIP_MARGIN_M - 2e-4
        assert np.abs(off_axis).max() < 3e-3
        assert at_wall in notes[-1]
    elif stop == "hand":
        # The hand's 45 cm end before the tip meets a wall: the tip stands at
        # the hand's point, straight ahead of where it began.
        assert abs(moved[axis]) == pytest.approx(PUSH_M, abs=0.011)
        assert np.abs(off_axis).max() < 3e-3
        assert not any("workspace" in note for note in notes)
    elif stop == "table":
        # The tip comes straight down to 0.5 cm above the table plane and
        # stands there; STRETCHED has it 2.7 cm above the plane. The note
        # names the table once the hand is 1 cm under that stop.
        if pose == "stretched":
            assert first[2] == pytest.approx(0.027, abs=1e-3)
        assert tips[-1][2] == pytest.approx(TIP_STOP_M, abs=2e-4)
        assert np.abs(off_axis).max() < 3e-3
        under = PUSH_M - 0.011 - (first[2] - RIG_TIP_FLOOR - TIP_STOP_M)
        if under > human_logic.WALL_NOTE_M:
            assert "at the workspace limit: table" in notes[-1]
    else:
        # The tip stands more than 4 cm short of the hand's point: it went
        # more than 30 cm of the hand's way, and aside along the edge of
        # what the arm reaches.
        assert stop == "short" and off[-1] > 0.04
        assert 0.30 < abs(moved[axis]) < PUSH_M - 0.04
    if stop != "short":
        # The tip stands at the point the hand asked it to, within what the
        # hand's script leaves of its 45 cm.
        assert off[-1] <= 0.011
    gave = turn_between(solver.fk(targets[-1]), home)
    if held == "":
        # Nothing holds the arm: the gripper has the hand's angle, and no
        # note says that the arm is short of the hand.
        assert gave < 2e-3
        assert not any(
            "joint" in note or human_logic.NOTE_OUT_OF_REACH in note for note in notes
        )
    else:
        # The wrist gave way for the tip's position, by less than the rig's
        # human file allows, and the note says what holds the arm.
        assert 0.1 < gave < reach.max_wrist_give_rad
        if held == "reach":
            assert human_logic.NOTE_OUT_OF_REACH in notes[-1]
        else:
            # The joint stands 0.01 rad inside the human joint box.
            joint = int(held.removeprefix("joint ")) - 1
            edge = HUMAN_HIGH[joint] - JOINT_MARGIN_RAD
            assert targets[-1][joint] == pytest.approx(edge, abs=1e-9)
            assert targets[:, joint].max() <= edge + 1e-9
            assert f"at a joint limit: {held}" in notes[-1]
    assert h.arm.torque_on() and h.app.snapshot().owner is Owner.HUMAN
    print(
        f"\n{pose}, {wall}, {speed} m/s: the tip at {stop}, held by "
        f"{held or 'nothing'}, the wrist {gave:.2f} rad off the hand's angle"
    )


def test_what_a_person_meets_at_the_walls_of_the_tip_box_is_counted():
    # Of the 36 pushes above, 3 poses by 6 walls by 2 speeds: the tip stands
    # at a wall in 18, above the table in 6 and at the end of the hand's
    # 45 cm in 10. In 2 it stands short of the hand's point. In 26 of the 36
    # something holds the arm, and the wrist gives way for the tip: the
    # human joint box 22 times, the end of the reach 4 times. None ends a
    # drive.
    met = [MET[pose][wall] for pose in WALL_POSES for wall in WALLS]
    stops = [stop for stop, _ in met]
    counts = {
        stop: 2 * stops.count(stop) for stop in ("wall", "table", "hand", "short")
    }
    assert counts == {"wall": 18, "table": 6, "hand": 10, "short": 2}
    helds = [held for _, held in met]
    counts = {
        held: 2 * helds.count(held) for held in ("", "joint 2", "joint 3", "reach")
    }
    assert counts == {"": 10, "joint 2": 16, "joint 3": 6, "reach": 4}
    assert 2 * len(met) == 36
    # The lowest wall is the stop above the table, not the box's bottom.
    assert RIG_TIP_BOX[0][2] < RIG_TIP_FLOOR + TIP_STOP_M


@pytest.mark.parametrize(
    "person_rig", [pytest.param("apai", marks=apai)], indirect=True
)
def test_the_tip_slides_along_a_wall_of_the_tip_box_while_the_hand_goes_on(person_rig):
    h, _, sent = person_rig
    person_rig.place(READY)
    take_over(h)
    ended = drives(h)
    # 20 cm forward and 20 cm to the left at once, in a second: the tip's
    # stop before the front wall is 9 cm away.
    goal = [HAND_AT[0] - 0.20, HAND_AT[1], HAND_AT[2] - 0.20]
    rows = [
        {"t": 0.0, "pos": list(HAND_AT), "quat": [0, 0, 0, 1]},
        {"t": 0.04, "squeeze": 1.0},
        {"t": 1.04, "pos": goal},
        {"t": 4.0, "squeeze": 0.0},
    ]
    hand = ProgramHand(h, rows)
    hand.run()
    targets = np.array(sent())
    assert [(end.status, end.sent) for end in ended] == [("released", len(targets))]
    assert hand.ended() == {} and h.heard("human") == []
    solver = hand.solver
    tips = np.array([solver.fk(q)[:3, 3] for q in targets])
    front = RIG_TIP_BOX[1][0] - TIP_MARGIN_M
    moved = tips[-1] - solver.fk(solver.inside(READY))[:3, 3]
    # It went forward to the wall and all of the hand's way to the left, less
    # the 4 mm the hand had gone when the squeeze was read.
    assert front == pytest.approx(0.54)
    assert tips[-1][0] == pytest.approx(front, abs=2e-4)
    assert moved[1] == pytest.approx(0.196, abs=1e-3) and abs(moved[2]) < 1e-3
    assert tips[:, 0].max() <= front + 2e-4
    # More than half of the way to the left was made at the wall.
    at_wall = tips[np.abs(tips[:, 0] - front) < 1e-3]
    assert at_wall[-1][1] - at_wall[0][1] > 0.10
    notes = [made.note for made in hand.sent if made.engaged]
    assert "at the workspace limit: front" in notes
    assert notes[-1] == "at the workspace limit: front"
    # The arm kept the hand's pace to the left: no note of a hand ahead. Until
    # the wall the note was the one about the jaws under the trigger.
    assert set(notes) == {
        "at the workspace limit: front",
        human_logic.NOTE_TRIGGER_PULL,
    }


def hand_for(tip_offset: Sequence[float]) -> list[float]:
    """Where the hand is, in the stage space, for a tip this far from the squeeze's."""
    dx, dy, dz = tip_offset
    return [HAND_AT[0] - dy, HAND_AT[1] + dz, HAND_AT[2] - dx]


def turned(axis: Sequence[float], angle: float) -> list[float]:
    """The quaternion x, y, z, w of a turn by angle about an axis."""
    unit = np.array(axis, dtype=float) / np.linalg.norm(axis)
    return [*(math.sin(0.5 * angle) * unit), math.cos(0.5 * angle)]


# A path gives, for a time since the squeeze, where the tip is asked to be
# from its place at the squeeze, m, and the hand's turn: its axis and angle.
Path_ = Callable[[float], tuple[Sequence[float], Sequence[float], float]]


def path_rows(path: Path_, seconds: float) -> list[dict[str, Any]]:
    """A script: a squeeze, the hand on this path, one row a pass, a release."""
    rows: list[dict[str, Any]] = [
        {"t": 0.0, "pos": list(HAND_AT), "quat": [0, 0, 0, 1]},
        {"t": 0.04, "squeeze": 1.0},
    ]
    for index in range(1, round(seconds / 0.02)):
        offset, axis, angle = path(index * 0.02)
        row = {"t": 0.06 + index * 0.02, "pos": hand_for(offset)}
        rows.append({**row, "quat": turned(axis, angle)})
    rows.append({"t": rows[-1]["t"] + 0.5, "squeeze": 0.0})
    return rows


def run_through(hand: ProgramHand, limit_s: float = 300.0) -> None:
    """ProgramHand.run() for a drive that lasts longer than the harness waits."""
    for _ in range(200):
        hand._pass()
        if hand.sent[-1].engaged:
            break
    assert hand.sent[-1].engaged, hand.sent[-1].note
    deadline = time.monotonic() + limit_s
    while not hand.h.app.wait_motion_idle(5.0):
        assert time.monotonic() < deadline, "the human drive did not end"
    for _ in range(3):
        hand._pass()


def into(t: float, over: float = 1.0) -> float:
    """From 0 to 1 over the first `over` seconds."""
    return min(1.0, t / over)


def turning_beyond(t: float) -> tuple[Sequence[float], Sequence[float], float]:
    # The hand stands 15 cm beyond the front wall and turns 34 degrees to and
    # fro every 1.7 s, about an axis that wanders.
    axis = (math.cos(0.7 * t), math.sin(0.7 * t), 0.5)
    return (0.15 * into(t), 0.0, 0.0), axis, 0.6 * math.sin(2 * math.pi * t / 1.7)


def sliding_and_turning(t: float) -> tuple[Sequence[float], Sequence[float], float]:
    # 20 cm through the front wall, then 25 cm to each side every 5 s, while
    # the hand turns 23 degrees to and fro every 3 s.
    y = 0.25 * math.sin(2 * math.pi * max(0.0, t - 1.0) / 5.0)
    turn = 0.4 * math.sin(2 * math.pi * t / 3.0)
    return (0.20 * into(t), y, 0.0), (1.0, 1.0, 0.0), turn


def sliding_fast(t: float) -> tuple[Sequence[float], Sequence[float], float]:
    # The same slide every 1.6 s, with no turn: the arm is behind the hand.
    y = 0.25 * math.sin(2 * math.pi * max(0.0, t - 1.0) / 1.6)
    return (0.20 * into(t), y, 0.0), (0.0, 1.0, 0.0), 0.0


def trembling(t: float) -> tuple[Sequence[float], Sequence[float], float]:
    # 15 cm beyond the front wall with a tremor: 1 degree and 2 mm at 4 Hz.
    shake = 0.002 * math.sin(2 * math.pi * 4.0 * t)
    turn = 0.0175 * math.sin(2 * math.pi * 4.0 * t + 1.0)
    return (0.15 * into(t), shake, -shake), (1.0, 0.0, 1.0), turn


AT_THE_WALL = {
    "turning 34 degrees to and fro every 1.7 s": (turning_beyond, 60.0),
    "sliding every 5 s with a turning hand": (sliding_and_turning, 60.0),
    "sliding 25 cm to each side every 1.6 s": (sliding_fast, 120.0),
    "a tremor of 1 degree and 2 mm at 4 Hz": (trembling, 120.0),
}
# How far past the line 1 cm inside a wall the tip may stand, m: what a
# solve leaves of its pose and how far a joint target on its way to the
# solution lies off the straight way of the tip.
PAST_THE_LINE_M = 0.003


@pytest.mark.parametrize(
    "person_rig", [pytest.param("apai", marks=apai)], indirect=True
)
@pytest.mark.parametrize("how", list(AT_THE_WALL))
def test_the_tip_does_not_creep_through_the_margin_at_a_wall(person_rig, how):
    # The room of the pose solved for is opened once, at the squeeze, and
    # then only narrowed: what a solve leaves outward is not kept, so a hand
    # that turns, slides or trembles beyond a wall for a minute or two does
    # not walk the tip to the Thor's wall.
    h, _, sent = person_rig
    person_rig.place(READY)
    take_over(h)
    ended = drives(h)
    path, seconds = AT_THE_WALL[how]
    hand = ProgramHand(h, path_rows(path, seconds))
    run_through(hand)
    targets = np.array(sent())
    assert len(targets) > (seconds - 1.0) / 0.02
    assert [(end.status, end.sent) for end in ended] == [("released", len(targets))]
    assert hand.ended() == {} and h.heard("human") == []
    x = np.array([hand.solver.fk(q)[0, 3] for q in targets])
    line = RIG_TIP_BOX[1][0] - TIP_MARGIN_M
    past = float(x.max() - line)
    assert -PAST_THE_LINE_M < past <= PAST_THE_LINE_M
    # The last ten seconds are no further out than the first ten.
    late, early = x[-500:].max(), x[100:600].max()
    assert late <= early + 5e-4
    print(f"\n{how}, {seconds:g} s: the tip up to {1000 * past:+.2f} mm past the line")


# Poses with the gripper tip 12 to 18 cm above the table plane, inside every
# limit of the rig's human checker.
ABOVE_TABLE = {
    "left": [-0.2113, 1.4471, 1.2153, -0.6294, 0.1652, -0.1673],
    "middle": [0.4824, 1.2995, 0.9759, -0.7678, 0.5672, 0.4455],
    "near": [0.2548, 1.2735, 0.853, -0.5611, 0.4508, 0.2212],
}
# Heights over the table plane, m, between the tip's stop and the 2 cm under
# which the agent's checker takes only a step that rises.
OVER_TABLE_M, NEARER_TABLE_M = 0.015, 0.008


@pytest.mark.parametrize(
    "person_rig", [pytest.param("apai", marks=apai)], indirect=True
)
@pytest.mark.parametrize("speed", [0.2, 0.5])
@pytest.mark.parametrize("pose", list(ABOVE_TABLE))
def test_a_hand_pushed_down_through_the_table_stops_the_tip_above_it(
    person_rig, pose, speed
):
    # The table for a person is a floor: the human program holds the gripper
    # tip 0.5 cm above the table plane, the height the Thor names for a
    # person, and the tip moves freely above that.
    h, _, sent = person_rig
    start = ABOVE_TABLE[pose]
    person_rig.place(start)
    take_over(h)
    ended = drives(h)
    first = tip_of(Solver.from_apai("rebot_rs").inside(start))
    over, nearer = OVER_TABLE_M - first[2], NEARER_TABLE_M - first[2]
    # 20 cm down, 2 s there, then 10 cm to the left with the hand still down.
    # Then up to 1.5 cm over the table, 10 cm to the right and 5 cm forward
    # at that height, and down to 0.8 cm.
    down = 0.10 + 0.20 / speed
    rows = [
        {"t": 0.0, "pos": list(HAND_AT), "quat": [0, 0, 0, 1]},
        {"t": 0.04, "squeeze": 1.0},
        {"t": 0.10},
        {"t": down, "pos": hand_for((0.0, 0.0, -0.20))},
        {"t": down + 2.0},
        {"t": down + 3.0, "pos": hand_for((0.0, 0.10, -0.20))},
        {"t": down + 4.0},
        {"t": down + 4.5, "pos": hand_for((0.0, 0.10, over))},
        {"t": down + 5.5, "pos": hand_for((0.0, 0.0, over))},
        {"t": down + 6.0, "pos": hand_for((0.05, 0.0, over))},
        {"t": down + 6.5, "pos": hand_for((0.05, 0.0, nearer))},
        {"t": down + 8.0, "squeeze": 0.0},
    ]
    hand = ProgramHand(h, rows)
    hand.run()
    targets = np.array(sent())
    assert [(end.status, end.sent) for end in ended] == [("released", len(targets))]
    assert hand.ended() == {} and h.heard("human") == []
    assert h.checkers.human.harness.violations == []
    tips = np.array([hand.solver.fk(q)[:3, 3] for q in targets])
    stop = RIG_TIP_FLOOR + TIP_STOP_M
    assert human_logic.TIP_FLOOR_MARGIN_M == TIP_STOP_M
    assert first[2] - 0.20 < RIG_TIP_FLOOR < stop  # the hand went under the table
    # The tip went down to 0.5 cm above the table plane and no lower, within
    # what a solve leaves of its pose.
    slack = 2e-4
    assert tips[:, 2].min() == pytest.approx(stop, abs=slack)
    # Then it slid along that height with the hand: 10 cm to the left.
    at_stop = np.nonzero(np.abs(tips[:, 2] - stop) < slack)[0]
    slid = tips[at_stop]
    assert slid[-1][1] - slid[0][1] == pytest.approx(0.10, abs=5e-3)
    notes = [made.note for made in hand.sent if made.engaged]
    assert "at the workspace limit: table" in notes
    assert not any("bottom" in note or "raise" in note for note in notes)
    # Above the stop the tip went with the hand in every direction: up, 10 cm
    # back to the right, 5 cm forward and down again, all under 2 cm.
    after = tips[at_stop[-1] + 1 :]
    assert after[:, 2].max() == pytest.approx(OVER_TABLE_M, abs=1e-3)
    assert stop < after[:, 2].min() and after[:, 2].max() < REST_CLEARANCE_M
    level = after[np.abs(after[:, 2] - OVER_TABLE_M) < 1e-3]
    assert level[0][1] - level[-1][1] == pytest.approx(0.10, abs=5e-3)
    assert level[-1][0] - level[0][0] == pytest.approx(0.05, abs=5e-3)
    went = tips[-1] - first
    np.testing.assert_allclose(went, [0.05, 0.0, nearer], atol=1e-3)
    assert notes[-1] == human_logic.NOTE_TRIGGER_PULL
    print(
        f"\n{pose}, {speed} m/s: the tip stopped at z {tips[:, 2].min():.4f} m and "
        f"slid {slid[-1][1] - slid[0][1]:.3f} m along it"
    )


def turn_between(a: np.ndarray, b: np.ndarray) -> float:
    """The angle between the orientations of two 4x4 poses, rad."""
    cosine = 0.5 * (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0)
    return math.acos(min(1.0, max(-1.0, cosine)))


# Pushes of the hand to where the arm cannot follow with the hand's pose, and
# back to the squeeze's place: the pose, the tip's way out in the base axes,
# m, what the note says meanwhile, how far short of the hand's point the tip
# comes to stand, cm, and how far the wrist stands off the hand's angle
# there, rad, with the hand at 0.2 and at 0.5 m/s. Once the tip stands, the
# base, the shoulder and the elbow do not move for the gripper's angle: at
# full stretch a faster hand leaves the wrist further off.
BEYOND_SPEEDS = [0.2, 0.5]
BEYOND = {
    # The tip goes on to its stop before the back wall of the tip box, 3.4 cm
    # short of the hand's point.
    "toward the base from STRETCHED": (
        STRETCHED,
        (-0.30, 0.0, 0.0),
        "out of reach",
        3.4,
        (0.23, 0.23),
    ),
    "toward the base from TURNED": (
        TURNED,
        (-0.30, 0.0, 0.0),
        "out of reach",
        0.0,
        (0.09, 0.09),
    ),
    "toward the base and down from READY": (
        READY,
        (-0.30, 0.0, -0.20),
        "out of reach",
        0.0,
        (0.45, 0.45),
    ),
    # The arm stretches until its third joint is at the human joint box.
    "to full stretch from READY": (
        READY,
        (0.03, 0.28, 0.10),
        "at a joint limit: joint 3",
        0.0,
        (0.19, 0.26),
    ),
    "to full stretch from TURNED": (
        TURNED,
        (0.05, -0.10, 0.25),
        "at a joint limit: joint 3",
        0.0,
        (0.43, 0.47),
    ),
    "to the right from STRETCHED": (
        STRETCHED,
        (0.0, -0.30, 0.0),
        "at a joint limit: joint 2",
        0.0,
        (0.07, 0.07),
    ),
}


@pytest.mark.parametrize(
    "person_rig", [pytest.param("apai", marks=apai)], indirect=True
)
@pytest.mark.parametrize("speed", BEYOND_SPEEDS)
@pytest.mark.parametrize("push", list(BEYOND))
def test_a_hand_out_of_reach_is_followed_as_far_as_the_arm_can_go_and_back(
    person_rig, push, speed
):
    h, _, sent = person_rig
    start, out, why, short_cm, gaves = BEYOND[push]
    gave = gaves[BEYOND_SPEEDS.index(speed)]
    person_rig.place(start)
    take_over(h)
    ended = drives(h)
    period = h.config.executor.period_s
    way_s = float(np.linalg.norm(out)) / speed
    there = 0.10 + way_s
    rows = [
        {"t": 0.0, "pos": list(HAND_AT), "quat": [0, 0, 0, 1]},
        {"t": 0.04, "squeeze": 1.0},
        {"t": 0.10},
        {"t": there, "pos": hand_for(out)},
        {"t": there + 3.0},
        {"t": there + 3.0 + way_s, "pos": list(HAND_AT)},
        {"t": there + 7.0 + way_s, "squeeze": 0.0},
    ]
    hand = ProgramHand(h, rows)
    hand.run()
    targets = np.array(sent())
    # One engagement, ended by the released grip: nothing the Thor refused,
    # nothing the human program ended.
    assert [(end.status, end.sent) for end in ended] == [("released", len(targets))]
    assert hand.ended() == {} and h.heard("human") == []
    assert hand.logic.counts()["engagements"] == 1
    assert h.checkers.human.harness.violations == []
    assert np.all(targets >= np.array(HUMAN_LOW))
    assert np.all(targets <= np.array(HUMAN_HIGH))
    solver = hand.solver
    made = [sent_ for sent_ in hand.sent if sent_.engaged]
    asked_q = np.array([sent_.q for sent_ in made])
    tips = np.array([solver.fk(q)[:3, 3] for q in asked_q])
    home = solver.fk(solver.inside(start))
    first = home[:3, 3]
    asked = first + np.array(out)
    # The arm followed the hand out as far as it could: the tip never went
    # back from the hand's point on the way, and after 2 s with the hand out
    # there the joint target stands, the note saying why.
    late = slice(round((there + 2.0) / period), round((there + 2.9) / period))
    off = np.linalg.norm(asked - tips[: late.stop], axis=1)
    assert np.diff(off).max() <= 1e-4
    held = asked_q[late]
    assert len(held) > 40 and np.abs(held - held[0]).max() < 1e-9
    assert all(why in sent_.note for sent_ in made[late])
    # The tip stands at the hand's point where the arm reaches it by
    # position alone, and short of it by what a wall of the tip box takes:
    # the tip's position first. The wrist gave way for that, by less than
    # the rig's human file allows: the wrist's angle second.
    reach = hand.settings.ik.reach
    assert reach.wrist == "second"
    stood = solver.fk(held[0])
    short = float(np.linalg.norm(asked - stood[:3, 3]))
    assert 100.0 * short == pytest.approx(short_cm, abs=0.2)
    assert np.linalg.norm(stood[:3, 3] - first) > 0.6 * np.linalg.norm(out)
    assert turn_between(stood, home) == pytest.approx(gave, abs=0.03)
    assert max(turn_between(solver.fk(q), home) for q in asked_q) < (
        reach.max_wrist_give_rad
    )
    # The hand came back: the arm followed again, with no new squeeze, and
    # stands where the squeeze began, the wrist turned back to the hand's
    # angle. The note is gone.
    assert why not in made[-1].note
    assert np.linalg.norm(tips[-1] - first) < 2e-3
    assert turn_between(solver.fk(asked_q[-1]), home) < 2e-3
    np.testing.assert_allclose(targets[-1], asked_q[-1], atol=1e-12)
    # On the way out, out there and on the way back: no setpoint took the
    # tip, or a joint, further than a pass of a hand in reach does, and none
    # had the tip outside the tip box or nearer the table plane than 0.5 cm.
    sent_tips = np.array([solver.fk(q)[:3, 3] for q in targets])
    tip_steps = np.linalg.norm(np.diff(sent_tips, axis=0), axis=1)
    assert tip_steps.max() <= hand.settings.retarget.max_linear_velocity * period + 2e-4
    joint_steps = np.abs(np.diff(targets, axis=0)).max(axis=1)
    assert joint_steps.max() <= JOINT_SHARE * clamp_of(h) + 1e-9
    low, high = (np.array(corner) for corner in RIG_TIP_BOX)
    assert np.all(sent_tips >= low) and np.all(sent_tips <= high)
    assert sent_tips[:, 2].min() > TIP_STOP_M - 2e-4
    print(
        f"\n{push}, {speed} m/s: stood {100 * short:.1f} cm short ({why}), the wrist "
        f"{turn_between(stood, home):.2f} rad off, came back"
    )


OUTSIDE = {
    # A pose of the human joint box with the tip 5 to 6 cm outside the tip
    # box, the wall it is beyond, and the hand's way further out. The box
    # reaches about as far as the arm does: these poses lie near the end of
    # its reach.
    "top": ([0.0, 1.1, 1.8, 0.0, 0.0, 0.0], HAND_UP),
    "front": ([0.0, 1.85, 1.5, 0.0, 0.0, 0.0], (0.0, 0.0, -1.0)),
    "right": ([1.2, 1.85, 1.5, 0.0, 0.0, 0.0], (1.0, 0.0, 0.0)),
}


def named_as_the_rig(rig: Any, human: Any) -> Any:
    """A Rig of test_human_program.py whose WELCOME names this human checker's bounds.

    The tip box, the table clearance and the joint box, as the rig's robot
    app names them.
    """
    low, high = human.tip_box()
    joints_low, joints_high = human.joint_box()
    rig.welcome = dataclasses.replace(
        rig.welcome,
        human_tip_box=[list(low), list(high)],
        human_tip_floor=human.tip_floor(),
        human_joint_box=[list(joints_low), list(joints_high)],
    )
    return rig


@apai
@pytest.mark.parametrize("wall", list(OUTSIDE))
def test_a_tip_outside_the_tip_box_at_a_squeeze_only_comes_toward_it(
    robot_rig, clock, tmp_path, wall
):
    # The checker's own rule, read in APAI's harness: a TCP that is outside
    # the workspace box already may move toward it, and no further out. The
    # human program keeps it on each axis by itself, which the checker's
    # distance to the box never grows under. A takeover is refused at such a
    # pose, so this runs on the stand-in Thor; APAI's human checker of the
    # rig file then vets every step of the joint target.
    hp = pytest.importorskip("test_human_program")
    pose, out = OUTSIDE[wall]
    _, axis, side = WALLS[wall]
    profile = rig_profile(tmp_path)
    config = rs.apai_backend.config_for_profile(robot_rig, profile)
    human = rs.apai_backend.build_apai_checkers(config, profile, clock).human
    low, high = (np.array(corner) for corner in human.tip_box())
    refused = rs.refusal_of(lambda: human.check_pose(pose), "outside workspace")
    assert refused.reason.startswith("TCP ")
    # The hand goes 10 cm further out, then 30 cm back in, then out again.
    at = np.array(hp.HAND)
    further, back = at + 0.10 * np.array(out), at - 0.20 * np.array(out)
    rows = [
        hp.BASE,
        {"t": 0.2, "squeeze": 1.0},
        {"t": 0.6},
        {"t": 0.8, "pos": list(further)},
        {"t": 1.6},
        {"t": 3.1, "pos": list(back)},
        {"t": 5.0},
        {"t": 6.0, "pos": list(further)},
    ]
    thor = hp.RigThor(pose, owner="human", start_passes=hp.START_READ)
    rig = named_as_the_rig(hp.Rig(rows, thor, hp.rig_settings()), human)
    made = [m for m in rig.run(8.0) if isinstance(m, HumanSetpoint)]
    targets = [m.q for m in made if m.engaged]
    assert not any(rig.ended().values()) and thor.refused == []
    # APAI's human checker takes every step of the joint target.
    last = list(pose)
    for q in targets:
        human.check_path(last, [q], hp.PASS_S)
        last = q
    tips = np.array([rig.tip(q) for q in targets])
    outside = np.maximum(np.maximum(low - tips, 0.0), tips - high)
    # How far the tip is outside grew by no more, over the whole run, than
    # what a solve leaves of its pose: not on any axis, not in all.
    assert (outside - np.minimum.accumulate(outside, axis=0)).max() <= 2e-4
    assert grown(outside) <= 2e-4
    assert outside[0].max() > 0.03 and outside[-1].max() == 0.0
    # While the hand went out the tip stood and the note named the wall;
    # then it came into the box with the hand, and stopped 1 cm inside the
    # wall when the hand went out again.
    notes = [m.note for m in made if m.engaged]
    assert f"at the workspace limit: {wall}" in notes
    held = [index for index, note in enumerate(notes) if wall in note]
    assert np.abs(tips[held[0]] - tips[0]).max() < 1e-3
    bound = (high if side else low)[axis] + (-TIP_MARGIN_M if side else TIP_MARGIN_M)
    assert tips[-1][axis] == pytest.approx(bound, abs=2e-4)
    assert notes[-1] == f"at the workspace limit: {wall}"


def grown(outside: np.ndarray) -> float:
    """How far the tip's distance to the box grew over its smallest so far, m.

    outside holds, per joint target, how far its tip is outside on each axis.
    """
    distance = np.linalg.norm(outside, axis=1)
    return float((distance - np.minimum.accumulate(distance)).max())


@apai
@pytest.mark.parametrize("wall", ["front", "right"])
def test_a_tip_outside_the_tip_box_goes_no_further_out_under_a_turning_hand(
    robot_rig, clock, tmp_path, wall
):
    # The hand goes 10 cm further out and 15 cm along the wall to and fro
    # every 3 s while it turns 17 degrees to and fro every 2.2 s, for 14 s;
    # then it comes 30 cm inward. The distance of the tip to the box grows by
    # no more than 3 mm in all: the room is not opened again to what a solve
    # left outward, and what is left is how far a joint target on its way to
    # the solution lies off the straight way of the tip, PAST_THE_LINE_M.
    # Above the top wall the arm has no room for this hand: joint 3 is at
    # its bound there, and the slide asks a joint for a jump.
    hp = pytest.importorskip("test_human_program")
    pose, _ = OUTSIDE[wall]
    _, axis, side = WALLS[wall]
    sign = 1.0 if side else -1.0
    profile = rig_profile(tmp_path)
    config = rs.apai_backend.config_for_profile(robot_rig, profile)
    human = rs.apai_backend.build_apai_checkers(config, profile, clock).human
    low, high = (np.array(corner) for corner in human.tip_box())

    def path(t: float) -> tuple[Sequence[float], Sequence[float], float]:
        offset = np.zeros(3)
        back = 0.40 * into(t - 14.0, 3.0) if t > 14.0 else 0.0
        offset[axis] = sign * (0.10 * into(t) - back)
        offset[(axis + 1) % 3] = 0.15 * math.sin(2 * math.pi * t / 3.0)
        return offset, (0.0, 1.0, 1.0), 0.3 * math.sin(2 * math.pi * t / 2.2)

    rows = [hp.BASE, {"t": 0.2, "squeeze": 1.0}]
    for index in range(1, round(20.0 / hp.PASS_S)):
        offset, turn_axis, angle = path(index * hp.PASS_S)
        dx, dy, dz = offset
        at = hp.HAND + np.array([-dy, dz, -dx])
        row = {"t": 0.4 + index * hp.PASS_S, "pos": list(at)}
        rows.append({**row, "quat": turned(turn_axis, angle)})
    thor = hp.RigThor(pose, owner="human", start_passes=hp.START_READ)
    rig = named_as_the_rig(hp.Rig(rows, thor, hp.rig_settings()), human)
    made = [m for m in rig.run(21.0) if isinstance(m, HumanSetpoint)]
    targets = [m.q for m in made if m.engaged]
    assert not any(rig.ended().values()) and thor.refused == []
    # APAI's human checker takes every step of the joint target.
    last = list(pose)
    for q in targets:
        human.check_path(last, [q], hp.PASS_S)
        last = q
    tips = np.array([rig.tip(q) for q in targets])
    outside = np.maximum(np.maximum(low - tips, 0.0), tips - high)
    assert outside[0].max() > 0.03 and outside[-1].max() == 0.0
    assert grown(outside) <= PAST_THE_LINE_M
    print(f"\n{wall}: the distance to the box grew by {1000 * grown(outside):.2f} mm")


@apai
def test_the_largest_jump_at_a_squeeze_moves_the_gripper_tip_by_centimetres(
    robot_rig,
):
    kinematics = rs.apai_backend.load_apai_profile("rebot_rs").kinematics
    step = robot_rig.limits.human.max_step_rad

    def travel(pose: Sequence[float]) -> float:
        """The farthest the tip goes with every joint `step` away, either way."""
        at = kinematics.fk(np.array(pose))[:3, 3]
        return max(
            float(np.linalg.norm(kinematics.fk(np.array(pose) + by)[:3, 3] - at))
            for by in itertools.product((-step, step), repeat=len(pose))
        )

    reached = [travel(pose) for pose in (READY, STRETCHED, NEAR_REST)]
    assert reached == pytest.approx([0.1459, 0.1323, 0.1215], abs=5e-4)
    # The rig file's comment names the largest jump.
    assert math.degrees(step) == pytest.approx(5.7, abs=0.05)
    comment = " ".join(ROBOT_RIG.read_text(encoding="utf-8").replace("#", " ").split())
    assert (
        "the largest jump at a squeeze is 5.7 degrees a joint: 14.6 cm at the "
        "gripper tip in the ready pose, up to 18 cm with the arm reaching out, "
        "taken in 0.08 s"
    ) in comment


# A squeeze on the rig files, wherever the arm stands. An arm settles when it
# comes to rest under its last joint target, as one that holds a load does:
# its droop. The agent's last grasp region is the column its last grasp was
# allowed to go down in. Neither counts for a person: the Thor's drive sends
# a setpoint on every pass, the engagement's first joint target is the arm's
# own pose, and from there the arm follows the hand in every direction, down
# to the tip's stop 0.5 cm over the table plane.

# Poses of the rebot_rs arm model with the gripper tip 1 cm over the table:
# the rig's, the arm stretched forward, and the arm folded with the tip near
# the base. tip_at() moves joint index 1 for the height a test names.
LOW_POSES = {
    "rig": TIP_LOW,
    "reaching": [0.0, 1.895, 1.0, 0.0, 0.0, 0.0],
    "folded": [0.0, 1.385, 0.2, 0.0, 1.0, 0.0],
}
# The farthest a setpoint moves the gripper tip under the hand's speed limit,
# m: retarget.max_linear_velocity for one setpoint period.
TIP_STEP_M = TIP_SPEED * 0.02
RAISED_M = 0.03  # how far the hand is raised, straight up
_RIG_SOLVER: list[Solver] = []


def tip_of(q: Sequence[float]) -> np.ndarray:
    """Where the arm model of configs/human_rebot.yaml has the gripper tip at q, m."""
    if not _RIG_SOLVER:
        settings = yaml.safe_load((CONFIGS / "human_rebot.yaml").read_text())
        _RIG_SOLVER.append(Solver.from_apai(settings["ik"]["apai_arm"]))
    return _RIG_SOLVER[0].fk([float(value) for value in q])[:3, 3]


def tip_at(pose: Sequence[float], z: float) -> list[float]:
    """pose with joint index 1 moved so that the gripper tip is z over the table, m."""

    def moved(by: float) -> list[float]:
        return [pose[0], pose[1] + by, *pose[2:]]

    low, high = -0.45, 0.15  # more of that joint lowers the tip
    for _ in range(60):
        middle = 0.5 * (low + high)
        if tip_of(moved(middle))[2] > z:
            low = middle
        else:
            high = middle
    found = moved(0.5 * (low + high))
    assert tip_of(found)[2] == pytest.approx(z, abs=1e-7)
    return found


class Squeezed(NamedTuple):
    """What a squeeze did on an arm that had come to rest."""

    hand: ProgramHand
    arm: list[float]  # where the arm was at the squeeze
    got: np.ndarray  # the joint targets the motors got from the squeeze on
    ended: list[Any]  # how its human drives ended


def squeeze_settled(
    rig: PersonRig,
    top: Sequence[float],
    arm: Sequence[float],
    move: Sequence[float],
    seconds: float,
    region: bool = False,
) -> Squeezed:
    """A still squeeze at top, the arm then at rest at `arm`, and a second squeeze.

    The first leaves top as the last joint target of this owner. From 0.3 s
    after the second the hand goes `move`, m in the stage space, in
    `seconds`; the grip is released 4 s after the second squeeze. region:
    the last grasp region, put on file in memory, is a column around the tip.
    """
    h, place, sent = rig
    place(top)
    if region:
        x, y, _ = tip_of(top)
        h.app._grasp_region = GraspRegion((float(x), float(y)), 0.05, 0.0, None)
    take_over(h)
    ended = drives(h)
    rows = [
        {"t": 0.0, "pos": list(HAND_AT), "quat": [0, 0, 0, 1]},
        {"t": 0.1, "squeeze": 1.0},
        {"t": 1.2, "squeeze": 0.0},
        {"t": 1.8, "squeeze": 1.0},
        {"t": 2.1},
        {"t": 2.1 + seconds, "pos": [at + by for at, by in zip(HAND_AT, move)]},
        {"t": 5.8, "squeeze": 0.0},
    ]
    hand = ProgramHand(h, rows, paced=True)
    hand.passes(1.5)
    assert [end.status for end in ended] == ["released"]
    if list(arm) != list(top):
        place(arm)
    before = len(sent())
    hand.passes(5.0)
    got = np.array(sent()[before:], dtype=float).reshape(-1, len(arm))
    return Squeezed(hand, list(arm), got, ended[1:])


def followed_at_once(rig: PersonRig, squeezed: Squeezed) -> np.ndarray:
    """What every squeeze shows, wherever the arm stands; the tip at each setpoint.

    One human drive, ended by the released grip, with a setpoint on every
    pass of its 4 s: the Thor's drive waits for nothing. Its first setpoint
    holds the arm where it is. APAI's human checker has no violation, the
    human program ended nothing and asked nobody to raise the hand. No joint
    was faster than 0.9 of the Thor's clamp and the tip no faster than the
    hand speed limit.
    """
    h = rig.h
    hand, arm, got, ended = squeezed
    assert h.checkers.human.harness.violations == []
    assert [(end.status, end.sent) for end in ended] == [("released", len(got))]
    assert hand.ended() == {} and h.heard("human") == []
    assert not any("raise" in note for note in hand.notes())
    period = h.config.executor.period_s
    assert len(got) > 4.0 / period - 10
    assert np.abs(got[0] - np.array(arm)).max() < 1e-9
    own = JOINT_SHARE * SPEED_MARGIN * h.config.limits.human.max_joint_speed * period
    joints = np.abs(np.diff(np.array([arm, *got]), axis=0)).max(axis=1)
    assert joints.max() <= own + 1e-9 and state_now(h).health["clamped"] == 0
    tips = np.array([tip_of(q) for q in (arm, *got)])
    assert np.linalg.norm(np.diff(tips, axis=0), axis=1).max() <= TIP_STEP_M + 2e-4
    assert h.arm.torque_on() and h.app.snapshot().owner is Owner.HUMAN
    return tips


@pytest.mark.parametrize(
    "person_rig", [pytest.param("apai", marks=apai)], indirect=True
)
@pytest.mark.parametrize("seconds", [3.0, 0.3], ids=["in 3 s", "in 0.3 s"])
@pytest.mark.parametrize("under_mm", [2.8, 5.0, 8.6])
@pytest.mark.parametrize("pose", ["rig", "reaching"])
def test_a_settled_arm_inside_the_last_grasp_region_is_lifted_like_any_other(
    person_rig, pose, under_mm, seconds
):
    # The tip 4.5 cm over the table inside the agent's last grasp region,
    # and the arm at rest 2.8 to 8.6 mm under its last joint target. The
    # hand is raised 3 cm: the arm rises 3 cm from where it stands, however
    # far it had settled.
    top = tip_at(LOW_POSES[pose], 0.045)
    arm = tip_at(LOW_POSES[pose], 0.045 - under_mm / 1000.0)
    up = (0.0, RAISED_M, 0.0)
    squeezed = squeeze_settled(person_rig, top, arm, up, seconds, region=True)
    tips = followed_at_once(person_rig, squeezed)
    assert tips[0][2] == pytest.approx(0.045 - under_mm / 1000.0, abs=1e-6)
    rise = tips[-1] - tips[0]
    np.testing.assert_allclose(rise, [0.0, 0.0, RAISED_M], atol=1e-3)
    assert np.diff(tips[:, 2]).min() > -1e-5  # it went up and nowhere else
    # A person lowers the tip there as well: the next squeeze goes 3 cm down.
    h, _, sent = person_rig
    before, ended = len(sent()), drives(h)
    rows = [
        {"t": 0.0, "pos": list(HAND_AT), "quat": [0, 0, 0, 1]},
        {"t": 0.1, "squeeze": 1.0},
        {"t": 0.4},
        {"t": 1.0, "pos": [HAND_AT[0], HAND_AT[1] - RAISED_M, HAND_AT[2]]},
        {"t": 2.5, "squeeze": 0.0},
    ]
    ProgramHand(h, rows, paced=True).passes(3.0)
    assert [end.status for end in ended] == ["released"] and h.heard("human") == []
    lowered = tip_of(sent()[-1]) - tips[-1]
    np.testing.assert_allclose(lowered, [0.0, 0.0, -RAISED_M], atol=1e-3)
    assert len(sent()) - before > 100
    print(
        f"\n{pose}, {under_mm} mm under, hand up in {seconds:g} s: lifted and lowered"
    )


# Hand moves of 5 cm in a second, in the stage space: up, level toward the
# person and level to the left.
CLOSE_MOVES = {"up": HAND_UP, "toward the person": HAND_BACK, "left": HAND_LEFT}
# How far the arm has settled under a last joint target whose tip is 1.1 cm
# over the table, mm: not at all, to 0.7 cm, and to 0.3 cm, under the stop.
CLOSE_UNDER_MM = [0.0, 4.0, 8.0]


@pytest.mark.parametrize(
    "person_rig", [pytest.param("apai", marks=apai)], indirect=True
)
@pytest.mark.parametrize("move", list(CLOSE_MOVES))
@pytest.mark.parametrize("under_mm", CLOSE_UNDER_MM)
@pytest.mark.parametrize("pose", list(LOW_POSES))
def test_a_squeeze_with_the_gripper_close_to_the_table_starts_like_any_other(
    person_rig, pose, under_mm, move
):
    # Under 2 cm the agent's checker takes only a step that rises. A person's
    # tip goes where the hand goes there: up, or level along the table. A
    # tip under its stop, 0.5 cm over the table plane, rises to the stop
    # while it goes.
    top = tip_at(LOW_POSES[pose], 0.011)
    arm = tip_at(LOW_POSES[pose], 0.011 - under_mm / 1000.0)
    way = CLOSE_MOVES[move]
    squeezed = squeeze_settled(person_rig, top, arm, [0.05 * v for v in way], 1.0)
    tips = followed_at_once(person_rig, squeezed)
    start_z = 0.011 - under_mm / 1000.0
    assert tips[0][2] == pytest.approx(start_z, abs=1e-6)
    assert RIG_TIP_FLOOR < start_z < REST_CLEARANCE_M
    to_the_stop = max(0.0, TIP_STOP_M - start_z)
    expected = 0.05 * tip_way(way)
    if move != "up":
        expected[2] = to_the_stop
    np.testing.assert_allclose(tips[-1] - tips[0], expected, atol=1e-3)
    # No setpoint lowered the tip by more than what a solve leaves of its
    # pose, and none had it under the table plane.
    slack = squeezed.hand.settings.ik.tol
    assert np.diff(tips[:, 2]).min() > -slack and tips[:, 2].min() > RIG_TIP_FLOOR
    if move != "up":
        # A level hand: the tip stays under 2 cm all the way.
        assert tips[:, 2].max() < max(start_z, TIP_STOP_M) + 1e-3 < REST_CLEARANCE_M
    print(f"\n{pose}, tip at {1000 * start_z:.0f} mm, hand {move}: followed at once")


@pytest.fixture
def speed_rig(request, robot_rig, clock, monkeypatch, tmp_path) -> Iterator[PersonRig]:
    """person_rig on APAI's driver, limits.human.max_joint_speed replaced in memory."""
    on = dataclasses.replace(robot_rig.human, enabled=True)
    human = dataclasses.replace(robot_rig.limits.human, max_joint_speed=request.param)
    limits = dataclasses.replace(robot_rig.limits, human=human)
    config = dataclasses.replace(robot_rig, human=on, limits=limits)
    yield from person_rig_on("apai", config, clock, monkeypatch, tmp_path)


@apai
@pytest.mark.parametrize("speed_rig", [2.0, 1.6, 0.8, 0.4], indirect=True)
def test_the_joints_follow_a_person_at_the_speed_limit_the_rig_file_names(speed_rig):
    # The rig file's 1.6 rad/s, the robot app's cap for a person, 2.0, and
    # two slower limits for a careful session. From the rig's low pose, the
    # tip 1.1 cm over the table, the hand is raised 20 cm in 0.4 s: faster
    # than the joints follow at any of them.
    h, _, sent = speed_rig
    speed = h.config.limits.human.max_joint_speed
    assert h.client.welcome.human_max_joint_speed == speed
    speed_rig.place(TIP_LOW)
    take_over(h)
    ended = drives(h)
    hand = ProgramHand(h, hand_rows(HAND_UP, 0.20, 0.5, hold_s=4.0))
    hand.run()
    targets = sent()
    assert [(end.status, end.sent) for end in ended] == [("released", len(targets))]
    assert hand.ended() == {} and h.heard("human") == []
    assert h.checkers.human.harness.violations == []
    # The fastest joint ran at 0.9 of the Thor's clamp of that limit, for
    # longer the slower the limit, and no step was above it.
    period = h.config.executor.period_s
    own = JOINT_SHARE * SPEED_MARGIN * speed * period
    steps = np.abs(np.diff(np.array([TIP_LOW, *targets]), axis=0)).max(axis=1)
    assert steps.max() == pytest.approx(own, abs=1e-9)
    at_the_bound = int(np.sum(steps > own - 1e-9))
    assert at_the_bound > 16 * 1.6 / speed
    assert state_now(h).health["clamped"] == 0
    # The arm stands where the hand stopped.
    rise = tip_of(targets[-1]) - tip_of(hand.solver.inside(TIP_LOW))
    np.testing.assert_allclose(rise, [0.0, 0.0, 0.20], atol=0.021)
    print(f"\n{speed} rad/s: {at_the_bound} setpoints at {own / period:.2f} rad/s")


def slow_start(h: AppHarness, extra_s: float) -> None:
    """From here on the start read of a human drive lasts extra_s longer."""
    drive = h.app._human_drive
    arm, period = drive._arm, h.config.executor.period_s

    def read_all() -> Any:
        progress = drive.progress()
        worker = threading.current_thread().name == MOTION_WORKER
        if worker and progress is not None and progress[1] == 0:
            for _ in range(round(extra_s / period)):
                h.clock.sleep(period)
        return arm.read_all()

    class Slow:
        def __getattr__(self, name: str) -> Any:
            return read_all if name == "read_all" else getattr(arm, name)

    drive._arm = Slow()


@pytest.mark.parametrize(
    "person_rig", [pytest.param("apai", marks=apai)], indirect=True
)
@pytest.mark.parametrize("extra_s", [0.2, 0.3])
@pytest.mark.parametrize(
    "way",
    [HAND_UP, (0.0, -1.0, 0.0), HAND_BACK, HAND_LEFT],
    ids=["up", "down", "back", "left"],
)
def test_a_slow_start_of_the_thors_drive_ends_no_engagement(person_rig, way, extra_s):
    # A squeeze at the raised pose. The Thor's start read is made to last
    # 0.2 or 0.3 s longer, while the hand goes 10 cm at 40 cm a second. The
    # engagement's first joint target is the arm's pose and stands until a
    # ROBOT_STATE shows the Thor's drive following it: the Thor's first
    # setpoint holds the arm where it is, and the arm then catches up with
    # the hand at the joints' pace.
    h, _, sent = person_rig
    person_rig.place(READY)
    take_over(h)
    ended = drives(h)
    slow_start(h, extra_s)
    metres = 0.10
    hand = ProgramHand(h, hand_rows(way, metres, HAND_SPEED, hold_s=1.0), paced=True)
    hand.passes(2.5)
    got = np.array(sent())
    assert [(end.status, end.sent) for end in ended] == [("released", len(got))]
    assert hand.ended() == {} and h.heard("human") == []
    assert h.checkers.human.harness.violations == []
    assert not any("raise" in note for note in hand.notes())
    assert np.abs(got[0] - np.array(READY)).max() < 1e-9
    own = JOINT_SHARE * clamp_of(h)
    joints = np.abs(np.diff(np.array([READY, *got]), axis=0)).max(axis=1)
    assert joints.max() <= own + 1e-9 and state_now(h).health["clamped"] == 0
    tips = np.array([tip_of(q) for q in (READY, *got)])
    assert np.linalg.norm(np.diff(tips, axis=0), axis=1).max() <= TIP_STEP_M + 2e-4
    # Nothing went down that the hand did not ask for, and the arm stands
    # where the hand stopped.
    heights = tips[:, 2] - tips[0][2]
    asked = min(0.0, metres * way[1])
    assert heights.min() >= asked - 5e-4
    moved = tips[-1] - tips[0]
    np.testing.assert_allclose(moved, metres * tip_way(way), atol=0.009)
    late = int(np.argmax(joints > 1e-9))
    print(f"\nhand {way}, start read {extra_s} s longer: moved from setpoint {late}")


# agent_rebot.yaml


def test_the_two_rig_files_agree_on_speed_waits_profile_and_calibration(
    robot_rig, path_variables
):
    settings = agent_config.load_settings(AGENT_RIG)
    thor = settings.thor
    assert thor.first_wait_s == robot_rig.permits.first_wait_s == 0.5
    assert thor.settle_timeout_s == robot_rig.executor.settle_timeout_s == 2.0
    # The agent's copy of the Thor's speed limit: its tasks are planned at the
    # experiment launcher's speed and at most at this one, the owner's.
    agent_speed = robot_rig.limits.agent.max_joint_speed
    assert thor.agent_max_joint_speed == agent_speed == OWNER_SPEED
    assert settings.task.timed_return is False and robot_rig.rest.auto_return is False
    link = settings.link
    assert link.expected_profile_id == robot_rig.profile_id == PROFILE_ID
    # The name is made from the two files' hashes; a robot app must name one.
    assert link.calibration_id == "" and link.allow_unnamed_calibration is False
    assert robot_rig.camera_calibration_id
    # The arm profile is the experiment's own: the file holds no copy of it.
    assert settings.rig == agent_config.RigSettings()
    assert "rig" not in shipped("agent_rebot.yaml")


@pytest.mark.experiment
def test_the_rig_agent_file_takes_its_arm_profile_from_the_experiment(
    robot_rig, experiment_dir: Path
):
    arm = agent_config.experiment_arm_profile(experiment_dir)
    theirs = yaml.safe_load(
        (experiment_dir / "configs/thor_operation.yaml").read_text()
    )
    assert arm["home_q"] == theirs["home_q"]
    assert arm["motion_bounds"] == theirs["motion_bounds"]
    assert tuple(arm["park_q"]) == robot_rig.rest.rest_q
    # The agent's bound on the joints is not wider than the Thor's working box.
    bound = arm["motion_bounds"]["max_joint_deviation_rad"]
    agent = robot_rig.limits.agent
    assert all(bound <= high or high < 2.0944 for high in agent.envelope_max)
    assert bound <= 2.0944


def test_the_rig_agent_file_is_the_real_run(path_variables):
    settings = agent_config.load_settings(AGENT_RIG)
    camera, experiment = settings.camera, settings.experiment
    folder = path_variables[agent_config.EXPERIMENT_DIR_ENV]
    assert camera.calibration_dir == f"{folder}/.state/thor/calibration"
    # The fit of 2026-11-17.
    assert camera.hand_eye_json == (
        f"{folder}/.state/thor/mounting/20261119T194659Z-live-0bc1o7xi/handeye.json"
    )
    camera_pr = path_variables["AGENTIC_REMOTE_CAMERA_PR"]
    assert camera.bridge_python == f"{camera_pr}/cuda_ipc_consumer/.venv/bin/python"
    assert (camera.depth_backend, camera.fps) == ("ffs", 7.0)
    assert camera.allow_invented_times is False
    assert experiment.stack == "full" and not settings.minimal
    env_dir = path_variables["AGENTIC_REMOTE_ENV_DIR"]
    assert experiment.codex_bin == f"{env_dir}/codex/node_modules/.bin/codex"
    # It runs against the real driver, and against nothing that declares none.
    agent_config.check_robot_driver(settings, "real", invented=False)
    agent_config.check_robot_driver(settings, "", invented=False)
    with pytest.raises(agent_config.ConfigError, match="allow_invented_times is true"):
        agent_config.check_robot_driver(settings, "real", invented=True)


def test_the_rig_agent_file_differs_from_the_shipped_one_where_the_rig_does(
    path_variables,
):
    rig, demo = shipped("agent_rebot.yaml"), shipped("agent.yaml")
    differs = {
        (block, key)
        for block in demo
        if isinstance(demo[block], dict)
        for key in demo[block]
        if rig[block][key] != demo[block][key]
    }
    assert differs == {
        ("link", "expected_profile_id"),
        # The copy of the rig robot file's agent speed limit.
        ("thor", "agent_max_joint_speed"),
        ("camera", "bridge_python"),
        ("camera", "calibration_dir"),
        ("camera", "hand_eye_json"),
        ("experiment", "codex_bin"),
    }
    assert set(rig) == set(demo)
    for block in demo:
        if isinstance(demo[block], dict):
            assert set(rig[block]) == set(demo[block]), block
        else:
            assert rig[block] == demo[block], block
    # The permits, the move and the jaws keep the shipped first values.
    settings = agent_config.load_settings(AGENT_RIG)
    assert settings.permits.reach_setpoints == 25
    assert (settings.permits.renew_s, settings.permits.life_s) == (0.05, 1.0)


def test_the_rig_agent_file_is_refused_without_its_variables(monkeypatch):
    for name in agent_config.PATH_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(agent_config.ConfigError, match="which is not set"):
        agent_config.load_settings(AGENT_RIG)


@pytest.mark.experiment
def test_the_two_rig_files_name_the_calibration_of_the_experiments_files(
    robot_rig, experiment_dir: Path, monkeypatch, tmp_path
):
    monkeypatch.setenv(agent_config.EXPERIMENT_DIR_ENV, str(experiment_dir))
    for name in ("AGENTIC_REMOTE_CAMERA_PR", "AGENTIC_REMOTE_ENV_DIR"):
        monkeypatch.setenv(name, str(tmp_path))
    settings = agent_config.load_settings(AGENT_RIG)
    assert Path(settings.camera.calibration_dir, "manifest.json").is_file()
    assert Path(settings.camera.hand_eye_json).is_file()
    named = agent_config.calibration_id(settings, "link")
    assert named == robot_rig.camera_calibration_id == CALIBRATION_ID
    # The motor file names the six joints the robot file names.
    motors = yaml.safe_load(
        (experiment_dir / ".state/thor/robot/sdk-can4.yaml").read_text()
    )
    assert tuple(motors["groups"]["arm"]["joints"]) == robot_rig.joint_names
    assert motors["channel"] == "can4" and robot_rig.robot_id.endswith("can4")


# link_service_rebot.yaml


def test_the_shipped_rig_service_file_is_refused_until_the_address_is_written(
    tmp_path, capsys
):
    # The file ships with an empty list. On a rig machine the Thor's address
    # is written in, as the file's comment says: the file as shipped is then
    # that file with the list emptied again.
    text = SERVICE_RIG.read_text(encoding="utf-8")
    lists = re.findall(r"^allowed_peers: \[(.*)\]$", text, re.M)
    assert len(lists) == 1 and "#   allowed_peers: [192.0.2.10]\n" in text
    as_shipped = tmp_path / "as_shipped.yaml"
    as_shipped.write_text(
        text.replace(f"\nallowed_peers: [{lists[0]}]\n", "\nallowed_peers: []\n"),
        encoding="utf-8",
    )
    text = as_shipped.read_text(encoding="utf-8")
    assert text.count("\nallowed_peers: []\n") == 1
    with pytest.raises(
        service_config.ConfigError, match="allowed_peers must be a non-empty list"
    ):
        service_config.load_link_service_config(as_shipped)
    # The program ends before it listens anywhere.
    assert service_main.main(["--config", str(as_shipped)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(
        "robot link service: the configuration cannot be used: allowed_peers must "
        "be a non-empty list"
    )
    # With the Thor's address written in, as the file's comment shows.
    written = tmp_path / "link_service_rebot.yaml"
    written.write_text(
        text.replace("\nallowed_peers: []\n", "\nallowed_peers: [192.0.2.10]\n"),
        encoding="utf-8",
    )
    config = service_config.load_link_service_config(written)
    assert config.listen_endpoint == "0.0.0.0:47610"
    assert config.allowed_peers == ("192.0.2.10",)
    # Everything else is the shipped service file.
    demo = service_config.load_link_service_config(CONFIGS / "link_service.yaml")
    assert config.service_options() == {
        **demo.service_options(),
        "allowed_peers": ("192.0.2.10",),
    }
    assert (config.socket_path, config.log_level) == (demo.socket_path, demo.log_level)
