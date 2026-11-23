# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The robot description the robot app makes from its own file
(isaaccapture_examples.agentic_remote.robot_app.robot_state).

A robot description is Isaac Capture's text that says which series of records
a robot sends. The tests marked "robot_state" hand it to Isaac Capture's own
parser; the others read the text with the standard library.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from isaaccapture_examples.agentic_remote.robot_app import robot_state
from isaaccapture_examples.agentic_remote.robot_app.config import (
    MIN_STALE_S,
    RobotAppConfig,
    RobotStateConfig,
    load_config,
)
from repo_paths import repo_root

needs_robot_state = pytest.mark.robot_state

CONFIGS = repo_root() / "examples" / "agentic_remote" / "configs"
ROBOT_FILES = sorted(path.name for path in CONFIGS.glob("robot_app*.yaml"))
# A session id and a driver as the robot app's WELCOME would name them.
SESSION_ID = "5f3c9a1e5d7b4c2a9e8f7a6b5c4d3e2f"
DRIVER = "apai-mock"
SERIES = [
    robot_state.ARM_SERIES,
    robot_state.JAWS_SERIES,
    robot_state.JOINT_READS_SERIES,
]

every_robot_file = pytest.mark.parametrize("name", ROBOT_FILES)


def built(config: RobotAppConfig):
    """The description of this configuration, as Isaac Capture's parser gives it."""
    return robot_state.build_description(config, session_id=SESSION_ID, driver=DRIVER)


def text_of(config: RobotAppConfig) -> dict:
    """The description's text, read as TOML by the standard library."""
    text = robot_state.description_text(config, session_id=SESSION_ID, driver=DRIVER)
    return tomllib.loads(text)


def test_every_robot_file_of_the_example_is_tried():
    assert {
        "robot_app.yaml",
        "robot_app_demo2.yaml",
        "robot_app_human_check.yaml",
        "robot_app_mock.yaml",
        "robot_app_rebot.yaml",
    } <= set(ROBOT_FILES)


@needs_robot_state
@every_robot_file
def test_each_shipped_robot_file_gives_a_description_the_library_takes(name):
    from isaaccapture.robot_state import RobotDescription

    config = load_config(CONFIGS / name)
    description = built(config)
    assert isinstance(description, RobotDescription)
    assert list(description.series) == SERIES
    # The jaws are the one gripper: closed at 0, open at 1.
    (gripper,) = description.grippers.values()
    assert (gripper.name, gripper.series) == ("jaws", robot_state.JAWS_SERIES)
    assert (gripper.joints, gripper.closed, gripper.open) == (("jaws",), 0.0, 1.0)


@needs_robot_state
@every_robot_file
def test_the_description_names_the_robot_and_the_joints_of_the_file(name):
    config = load_config(CONFIGS / name)
    description = built(config)
    assert description.robot == config.robot_id
    arm = description.series[robot_state.ARM_SERIES]
    assert arm.shape == "joints"
    assert arm.joint_names == list(config.joint_names)
    assert len(arm.joints) == config.n_joints
    # The widest joint box the robot app accepts, for a reader to show.
    box = config.limits.recovery
    for joint, low, high in zip(arm.joints, box.joint_min, box.joint_max):
        assert (joint.kind, joint.unit) == ("revolute", "rad"), joint.name
        assert (joint.min, joint.max) == (low, high), joint.name
    assert not arm.has_velocity and not arm.has_effort


@needs_robot_state
def test_the_three_series_and_their_freshness_limits_come_from_the_file():
    shipped = load_config(CONFIGS / "robot_app.yaml")
    other = RobotStateConfig(
        publish_period_s=shipped.robot_state.publish_period_s * 2,
        stale_arm_s=shipped.robot_state.stale_arm_s + 0.25,
        stale_jaws_s=shipped.robot_state.stale_jaws_s + 0.5,
        stale_joint_reads_s=0.0,
    )
    for config in (shipped, dataclasses.replace(shipped, robot_state=other)):
        settings = config.robot_state
        series = built(config).series
        stale = {name: entry.stale_after_s for name, entry in series.items()}
        assert stale == {
            robot_state.ARM_SERIES: settings.stale_arm_s,
            robot_state.JAWS_SERIES: settings.stale_jaws_s,
            robot_state.JOINT_READS_SERIES: settings.stale_joint_reads_s,
        }
        for entry in series.values():
            assert entry.rate_hz == pytest.approx(1.0 / settings.publish_period_s)
    jaws = series[robot_state.JAWS_SERIES]
    assert jaws.shape == "joints" and jaws.joint_names == [robot_state.JAWS_JOINT]
    (jaw,) = jaws.joints
    assert (jaw.kind, jaw.min, jaw.max) == ("gripper", 0.0, 1.0)
    # The single joint reads: a shape of the robot app's own, a list per field.
    reads = series[robot_state.JOINT_READS_SERIES]
    assert (reads.shape, reads.shape_name) == ("custom", "joint_reads")
    assert [(value.name, value.unit) for value in reads.values] == list(
        robot_state.JOINT_READS_FIELDS
    )
    assert {value.kind for value in reads.values} == {"numbers"}
    assert reads.value_names == [
        "joint",
        "value",
        "t_start_mono_s",
        "t_end_mono_s",
        "valid",
    ]


@needs_robot_state
def test_only_a_stale_limit_of_zero_reaches_isaac_capture_as_no_limit():
    from isaaccapture.robot_state.records import declarations

    shipped = load_config(CONFIGS / "robot_app.yaml")
    limits = RobotStateConfig(
        stale_arm_s=MIN_STALE_S, stale_jaws_s=0.0, stale_joint_reads_s=MIN_STALE_S
    )
    config = dataclasses.replace(shipped, robot_state=limits)
    # What a session declares for each series: the limit in whole nanoseconds,
    # where 0 means the series never goes stale.
    kept = {entry.name: entry.stale_after_ns for entry in declarations(built(config))}
    assert kept[robot_state.ARM_SERIES] >= 1
    assert kept[robot_state.JAWS_SERIES] == 0
    assert kept[robot_state.JOINT_READS_SERIES] >= 1
    # Every shipped series has a limit.
    kept = {entry.name: entry.stale_after_ns for entry in declarations(built(shipped))}
    assert all(kept[name] >= 1 for name in SERIES)


@needs_robot_state
@every_robot_file
def test_the_attributes_carry_session_driver_profile_and_contract(name):
    config = load_config(CONFIGS / name)
    assert dict(built(config).attributes) == {
        "session_id": SESSION_ID,
        "driver": DRIVER,
        "profile_id": config.profile_id,
        "contract": robot_state.SERIES_CONTRACT,
    }
    assert robot_state.SERIES_CONTRACT == "1"


@needs_robot_state
def test_a_joint_name_the_library_refuses_is_reported():
    from isaaccapture.robot_state import RobotDescriptionError

    shipped = load_config(CONFIGS / "robot_app.yaml")
    names = ("joint-1", *shipped.joint_names[1:])
    config = dataclasses.replace(shipped, joint_names=names)
    with pytest.raises(ValueError) as raised:
        built(config)
    assert str(raised.value) == (
        "the robot description cannot be built: the robot app's file: joint name "
        "'joint-1' must be 1 to 64 letters, digits or '_', starting with a letter"
    )
    # A plain ValueError: the caller needs no class of Isaac Capture to catch it.
    assert not isinstance(raised.value, RobotDescriptionError)


@needs_robot_state
@pytest.mark.parametrize(
    ("change", "told"),
    [
        ({"robot_id": "my arm"}, "robot must be a name of 1 to 64 letters"),
        ({"profile_id": "p" * 300}, "more than 256 characters in attribute"),
    ],
)
def test_a_name_the_library_refuses_is_reported_too(change, told):
    config = dataclasses.replace(load_config(CONFIGS / "robot_app.yaml"), **change)
    with pytest.raises(ValueError, match=told) as raised:
        built(config)
    start = "the robot description cannot be built: the robot app's file: "
    assert str(raised.value).startswith(start)


@needs_robot_state
def test_a_session_id_over_the_attribute_length_is_reported():
    config = load_config(CONFIGS / "robot_app.yaml")
    with pytest.raises(ValueError, match="in attribute 'session_id'"):
        robot_state.build_description(config, session_id="0" * 300, driver=DRIVER)


# The text alone, without Isaac Capture


@every_robot_file
def test_the_text_is_toml_that_holds_the_files_values(name):
    config = load_config(CONFIGS / name)
    settings = config.robot_state
    box = config.limits.recovery
    rate_hz = 1.0 / settings.publish_period_s
    assert text_of(config) == {
        "robot": config.robot_id,
        "attributes": {
            "session_id": SESSION_ID,
            "driver": DRIVER,
            "profile_id": config.profile_id,
            "contract": "1",
        },
        "shapes": {
            "joint_reads": {
                "fields": [
                    {"name": "joint", "kind": "numbers"},
                    {"name": "value", "kind": "numbers", "unit": "rad"},
                    {"name": "t_start_mono_s", "kind": "numbers", "unit": "s"},
                    {"name": "t_end_mono_s", "kind": "numbers", "unit": "s"},
                    {"name": "valid", "kind": "numbers"},
                ]
            }
        },
        "series": {
            "arm": {
                "shape": "joints",
                "rate_hz": rate_hz,
                "stale_after_s": settings.stale_arm_s,
                "joints": [
                    {"name": joint, "kind": "revolute", "min": low, "max": high}
                    for joint, low, high in zip(
                        config.joint_names, box.joint_min, box.joint_max
                    )
                ],
            },
            "jaws": {
                "shape": "joints",
                "rate_hz": rate_hz,
                "stale_after_s": settings.stale_jaws_s,
                "joints": [{"name": "jaws", "kind": "gripper", "min": 0.0, "max": 1.0}],
            },
            "joint_reads": {
                "shape": "joint_reads",
                "rate_hz": rate_hz,
                "stale_after_s": settings.stale_joint_reads_s,
            },
        },
    }


def test_the_text_keeps_every_number_of_the_file_exactly():
    shipped = RobotAppConfig.default()
    # Values with no short decimal form, and a very small one.
    low = tuple(-(1.0 / 3.0) - index for index in range(shipped.n_joints))
    high = tuple(2.0 / 3.0 + index for index in range(shipped.n_joints))
    wide = dataclasses.replace(shipped.limits.recovery, joint_min=low, joint_max=high)
    count = shipped.n_joints
    narrow = dataclasses.replace(
        shipped.limits.human, joint_min=(-0.25,) * count, joint_max=(0.25,) * count
    )
    limits = dataclasses.replace(shipped.limits, human=narrow, recovery=wide)
    settings = RobotStateConfig(publish_period_s=0.03, stale_arm_s=1e-7)
    config = dataclasses.replace(shipped, limits=limits, robot_state=settings)
    read = text_of(config)["series"]
    joints = read["arm"]["joints"]
    assert tuple(joint["min"] for joint in joints) == low
    assert tuple(joint["max"] for joint in joints) == high
    assert read["arm"]["stale_after_s"] == 1e-7
    assert read["jaws"]["rate_hz"] == 1.0 / 0.03


@pytest.mark.parametrize(
    "name",
    [
        'an "arm"',
        "back\\slash",
        "two\nlines",
        'x"\n[series.more]\nshape = "joints',
        "a tab\tand a delete\x7f",
        "Gelenk ärmel",
    ],
)
def test_a_name_with_a_quote_or_a_line_break_stays_one_text(name):
    shipped = RobotAppConfig.default()
    names = (name, *shipped.joint_names[1:])
    config = dataclasses.replace(
        shipped, robot_id=name, profile_id=name, joint_names=names
    )
    text = robot_state.description_text(config, session_id=name, driver=name)
    read = tomllib.loads(text)
    assert read["robot"] == name
    assert read["attributes"] == {
        "session_id": name,
        "driver": name,
        "profile_id": name,
        "contract": "1",
    }
    assert [joint["name"] for joint in read["series"]["arm"]["joints"]] == list(names)
    # Nothing a name holds becomes a key of the description.
    assert list(read) == ["robot", "attributes", "shapes", "series"]
    assert list(read["series"]) == SERIES


def test_the_module_loads_no_isaac_capture_until_a_description_is_built():
    package = Path(robot_state.__file__).resolve().parents[3]
    code = (
        "import sys\n"
        "from isaaccapture_examples.agentic_remote.robot_app import robot_state\n"
        "from isaaccapture_examples.agentic_remote.robot_app.config import "
        "RobotAppConfig\n"
        "config = RobotAppConfig.default()\n"
        "text = robot_state.description_text(config, session_id='s', driver='sim')\n"
        "assert text.startswith(f'robot = \"{config.robot_id}\"')\n"
        "assert not [m for m in sys.modules if m.split('.')[0] == 'isaaccapture']\n"
    )
    env = {**os.environ, "PYTHONPATH": str(package), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
