# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What each gripper ``--input`` reads and starts, and which lists of them are refused."""

import pytest

import gripper_support as given
import session_support as support
from isaaccapture_examples.teleop_viz import cli
from isaaccapture_examples.teleop_viz.app import main

SERIAL = "vive_tracker_SN0001"

# --input name -> (extra flags, source names, plugin: (name, root id, arguments)).
# A source name is the prefix of the MCAP channels the input records to.
GRIPPER_INPUTS = {
    "controller": ([], {"controllers"}, None),
    "hand": ([], {"hands"}, None),
    "vive-tracker": (
        ["--collection-id", SERIAL],
        {SERIAL},
        ("vive_se3_tracker", "vive_se3_tracker", []),
    ),
    "controller-se3": (
        [],
        {"se3_tracker"},
        ("controller_se3_tracker", "", ["right", "se3_tracker"]),
    ),
    "keyboard": ([], {"keyboard"}, None),
    "spacemouse": ([], {"spacemouse"}, ("spacemouse", "spacemouse", [])),
    "gamepad": ([], {"gamepad"}, ("gamepad", "gamepad", [])),
}


def gripper_argv(plugin_dir, *extra: str) -> list[str]:
    return ["teleop_viz", "--view", "gripper", "--plugin-dir", str(plugin_dir), *extra]


def gripper_view(plugin_dir, *extra: str):
    return cli.build_view(cli.parse(gripper_argv(plugin_dir, *extra)))


def sources(view) -> set[str]:
    return {leaf.name for leaf in view.pipeline.get_leaf_nodes()}


def usage_error(plugin_dir, capsys, *extra: str) -> str:
    """The message a refused command line ends with, having started no session."""
    session = support.FakeSession([{}])
    with pytest.raises(SystemExit) as stop:
        main(gripper_argv(plugin_dir, *extra), support.fake_runtime(session))
    assert stop.value.code == 2
    assert session.entered == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    return captured.err.splitlines()[-1]


@pytest.mark.parametrize("name", GRIPPER_INPUTS)
def test_input_reads_its_source_and_starts_its_plugin(plugin_dir, name):
    flags, source_names, plugin = GRIPPER_INPUTS[name]
    if plugin is not None:
        support.install_plugin(plugin_dir, plugin[0])

    view = gripper_view(plugin_dir, "--input", name, *flags)

    assert view.input_name == name
    assert sources(view) == source_names
    started = [
        (plugin.plugin_name, plugin.plugin_root_id, plugin.plugin_args)
        for plugin in view.plugins
    ]
    assert started == ([] if plugin is None else [plugin])
    assert all(plugin.required and plugin.enabled for plugin in view.plugins)
    assert all(plugin_dir in plugin.search_paths for plugin in view.plugins)


def test_gripper_inputs_are_the_documented_set():
    assert list(cli.VIEWS["gripper"].INPUTS) == list(GRIPPER_INPUTS)


def test_controller_is_the_default_gripper_input(plugin_dir):
    assert gripper_view(plugin_dir).input_name == "controller"


def test_controller_se3_plugin_is_told_the_side_and_the_collection(plugin_dir):
    support.install_plugin(plugin_dir, "controller_se3_tracker")
    flags = ["--side", "left", "--collection-id", "left_grip"]

    view = gripper_view(plugin_dir, "--input", "controller-se3", *flags)

    (plugin,) = view.plugins
    assert plugin.plugin_args == ["left", "left_grip"]
    assert sources(view) == {"left_grip"}


def test_several_inputs_share_one_run(plugin_dir):
    support.install_plugin(plugin_dir, "gamepad")

    view = gripper_view(plugin_dir, "--input", "controller,keyboard,gamepad")

    assert view.input_name == "controller,keyboard,gamepad"
    assert sources(view) == {"controllers", "keyboard", "gamepad"}
    assert [plugin.plugin_name for plugin in view.plugins] == ["gamepad"]
    frame = given.step(view)
    assert frame.status["mode"] == "controller"
    assert frame.status["modes"] == ["controller", "keyboard", "gamepad"]


@pytest.mark.parametrize(
    ("name", "plugin", "hint"),
    [
        ("controller-se3", "controller_se3_tracker", "-DBUILD_PLUGINS=ON"),
        ("vive-tracker", "vive_se3_tracker", "-DVUT_SDK_DIR="),
        ("spacemouse", "spacemouse", "isaaccapture wheel"),
    ],
)
def test_missing_plugin_stops_before_the_session(
    plugin_dir, capsys, name, plugin, hint
):
    error = usage_error(plugin_dir, capsys, "--input", name, "--collection-id", SERIAL)

    assert f"--input {name}" in error
    assert repr(plugin) in error
    assert hint in error
    assert str(plugin_dir) in error


def test_missing_plugin_of_a_later_input_stops_the_run(plugin_dir, capsys):
    error = usage_error(plugin_dir, capsys, "--input", "controller,gamepad")

    assert "'gamepad'" in error


def test_replay_starts_no_plugin(plugin_dir, tmp_path):
    recording = tmp_path / "any.mcap"
    recording.touch()

    view = gripper_view(
        plugin_dir, "--input", "controller-se3,gamepad", "--replay", str(recording)
    )

    assert view.plugins == []
    assert sources(view) == {"se3_tracker", "gamepad"}


def test_unknown_input_in_a_list_names_it_and_the_valid_ones(plugin_dir, capsys):
    error = usage_error(plugin_dir, capsys, "--input", "controller,mittens")

    assert "--view gripper has no input 'mittens'" in error
    for name in GRIPPER_INPUTS:
        assert name in error


def test_other_views_still_take_one_input(plugin_dir, capsys):
    session = support.FakeSession([support.hand_result()])
    argv = ["teleop_viz", "--view", "hand", "--input", "optical,synthetic"]

    with pytest.raises(SystemExit) as stop:
        main(argv, support.fake_runtime(session))

    assert stop.value.code == 2
    error = capsys.readouterr().err.splitlines()[-1]
    assert "--view hand has no input 'optical,synthetic'" in error


@pytest.mark.parametrize(
    ("flags", "problem"),
    [
        (["--input", "controller,controller"], "lists an input twice"),
        (
            ["--input", "vive-tracker,controller-se3", "--collection-id", SERIAL],
            "one SE3 tracker per run",
        ),
        (["--input", "vive-tracker"], "--collection-id vive_tracker_<serial>"),
        (["--workspace", "0", "0", "0", "1", "1", "0"], "--workspace"),
    ],
    ids=["repeated", "two-trackers", "vive-without-collection", "flat-workspace"],
)
def test_gripper_flags_that_cannot_work_are_usage_errors(
    plugin_dir, capsys, flags, problem
):
    assert problem in usage_error(plugin_dir, capsys, *flags)


def test_workspace_flag_sets_the_box_and_the_home(plugin_dir):
    flags = ["--workspace", "-1", "0", "-2", "1", "2", "0"]

    frame = given.step(gripper_view(plugin_dir, *flags))

    assert frame.status["target"]["position"] == [0.0, 1.0, -1.0]


def test_headset_run_homes_the_target_below_the_head(plugin_dir):
    desk = given.step(gripper_view(plugin_dir))
    worn = given.step(gripper_view(plugin_dir, "--headset"))

    assert desk.status["target"]["position"] == [0.0, 1.1, -0.4]
    assert worn.status["target"]["position"] == [0.0, -0.5, -0.4]


def test_workspace_flag_wins_over_the_headset_default(plugin_dir):
    flags = ["--headset", "--workspace", "-1", "0", "-2", "1", "2", "0"]

    frame = given.step(gripper_view(plugin_dir, *flags))

    assert frame.status["target"]["position"] == [0.0, 1.0, -1.0]


def test_keyboard_without_a_terminal_leaves_the_run_going(plugin_dir, monkeypatch):
    monkeypatch.setattr("sys.stdin", None)

    view = gripper_view(plugin_dir, "--input", "controller,keyboard")

    with view:
        frame = given.step(
            view, deviceio_controller_right=given.controller((0.2, 1.0, -0.3))
        )
    assert frame.status["input_active"] is True
    view.switch("keyboard")
    assert given.step(view).status["input_active"] is False
