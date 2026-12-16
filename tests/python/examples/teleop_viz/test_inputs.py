# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which plugin each ``--input`` starts, and what happens when it is not installed."""

import re

import pytest

import session_support as support
from isaaccapture_examples.teleop_viz import cli
from repo_paths import repo_root
from isaaccapture_examples.teleop_viz.app import main

# --input name -> (plugin.yaml name, plugin root id, plugin arguments)
HAND_PLUGINS = {
    "manus": ("manus_hand_plugin", "manus", ["--datasets=human"]),
    "wuji": ("wuji_glove_plugin", "wuji_glove", []),
    "haptikos": ("haptikos_hands_plugin", "haptikos", []),
    "sharpa": ("avatar_hand_plugin", "sharpa_avatar", ["--datasets=human"]),
    "synthetic": ("controller_synthetic_hands", "synthetic_hands", []),
}


def hand_view(plugin_dir, *extra: str):
    argv = ["teleop_viz", "--view", "hand", "--plugin-dir", str(plugin_dir), *extra]
    return cli.build_view(cli.parse(argv))


@pytest.mark.parametrize("name", HAND_PLUGINS)
def test_input_starts_its_plugin(plugin_dir, name):
    plugin_name, root_id, plugin_args = HAND_PLUGINS[name]
    support.install_plugin(plugin_dir, plugin_name)

    view = hand_view(plugin_dir, "--input", name)

    (plugin,) = view.plugins
    assert plugin.plugin_name == plugin_name
    assert plugin.plugin_root_id == root_id
    assert plugin.plugin_args == plugin_args
    assert plugin.required and plugin.enabled
    assert plugin_dir in plugin.search_paths
    assert view.input_name == name


def test_optical_starts_no_plugin(plugin_dir):
    view = hand_view(plugin_dir, "--input", "optical")

    assert view.plugins == []


def test_optical_is_the_default_hand_input(plugin_dir):
    view = hand_view(plugin_dir)

    assert view.input_name == "optical"


def test_hand_inputs_are_the_documented_set():
    assert list(cli.VIEWS["hand"].INPUTS) == ["optical", *HAND_PLUGINS]


def test_missing_plugin_stops_before_the_session(plugin_dir, capsys):
    session = support.FakeSession([support.hand_result()])
    argv = ["teleop_viz", "--view", "hand", "--plugin-dir", str(plugin_dir)]

    with pytest.raises(SystemExit) as stop:
        main([*argv, "--input", "wuji"], support.fake_runtime(session))

    assert stop.value.code == 2
    assert session.entered == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "wuji_glove_plugin" in captured.err
    assert "-DBUILD_PLUGIN_WUJI_GLOVE=ON" in captured.err
    assert str(plugin_dir) in captured.err


def test_unknown_input_lists_the_valid_names(plugin_dir, capsys):
    session = support.FakeSession([support.hand_result()])
    argv = ["teleop_viz", "--view", "hand", "--input", "mittens"]

    with pytest.raises(SystemExit) as stop:
        main(argv, support.fake_runtime(session))

    assert stop.value.code == 2
    assert session.entered == 0
    error = capsys.readouterr().err
    for name in ("optical", *HAND_PLUGINS):
        assert name in error.splitlines()[-1]


def test_every_plugin_name_is_one_a_plugin_in_this_repository_declares():
    # A stand-in manifest proves the lookup; this proves the names are real.
    declared = {
        match.group(1)
        for manifest in (repo_root() / "src" / "plugins").glob("*/plugin.yaml*")
        for match in re.finditer(r"^name:\s*(\S+)", manifest.read_text(), re.MULTILINE)
    }
    wanted = {
        spec.plugin.name
        for module in cli.VIEWS.values()
        for spec in module.INPUTS.values()
        if spec.plugin is not None
    }

    assert wanted <= declared, wanted - declared
