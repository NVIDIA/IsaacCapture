# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which vendor and plugins each body ``--input`` and ``--hand-input`` start."""

import pytest

import fixtures
import session_support as support
from isaaccapture_examples.teleop_viz import cli
from isaaccapture_examples.teleop_viz.app import main

# --input name -> (plugin.yaml name, plugin root id, FullBodyTracker vendor id)
BODY_PLUGINS = {
    "pico": (None, None, "body.pico-xr"),
    "noitom": ("noitom_mocap", "noitom_mocap", "body.noitom"),
    "xsens": ("xsens_full_body", "xsens_full_body", "body.xsens"),
}
MANUS = ("manus_hand_plugin", "manus", ["--datasets=human"])


def body_view(plugin_dir, *extra: str):
    argv = ["teleop_viz", "--view", "body", "--plugin-dir", str(plugin_dir), *extra]
    return cli.build_view(cli.parse(argv))


def vendor_of(view):
    return support.leaf_sources(view)["full_body"].get_vendor()


@pytest.mark.parametrize("name", BODY_PLUGINS)
def test_input_selects_its_vendor_and_starts_its_plugin(plugin_dir, name):
    plugin_name, root_id, vendor_id = BODY_PLUGINS[name]
    if plugin_name:
        support.install_plugin(plugin_dir, plugin_name)

    view = body_view(plugin_dir, "--input", name, "--hand-input", "none")

    assert vendor_of(view).id == vendor_id
    assert vendor_of(view).params == {}
    assert view.input_name == name
    if plugin_name is None:
        assert view.plugins == []
        return
    (plugin,) = view.plugins
    assert plugin.plugin_name == plugin_name
    assert plugin.plugin_root_id == root_id
    assert plugin.required and plugin.enabled
    assert plugin_dir in plugin.search_paths


def test_pico_with_optical_hands_is_the_default_and_starts_no_plugin(plugin_dir):
    view = body_view(plugin_dir)

    assert view.input_name == "pico"
    assert vendor_of(view).id == "body.pico-xr"
    assert view.plugins == []


def test_body_inputs_are_the_documented_set():
    assert list(cli.VIEWS["body"].INPUTS) == list(BODY_PLUGINS)


def test_missing_noitom_plugin_stops_before_the_session(plugin_dir, capsys):
    session = support.FakeSession([support.body_result()])
    argv = ["teleop_viz", "--view", "body", "--plugin-dir", str(plugin_dir)]

    with pytest.raises(SystemExit) as stop:
        main([*argv, "--input", "noitom"], support.fake_runtime(session))

    assert stop.value.code == 2
    assert session.entered == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "noitom_mocap" in captured.err
    assert "-DBUILD_PLUGIN_NOITOM_MOCAP=ON" in captured.err
    assert str(plugin_dir) in captured.err


def test_hand_input_starts_its_plugin_after_the_body_one(plugin_dir):
    support.install_plugin(plugin_dir, "xsens_full_body")
    support.install_plugin(plugin_dir, MANUS[0])

    view = body_view(plugin_dir, "--input", "xsens", "--hand-input", "manus")

    body, hands = view.plugins
    assert body.plugin_name == "xsens_full_body"
    assert (hands.plugin_name, hands.plugin_root_id, hands.plugin_args) == MANUS
    assert hands.required


def test_hand_input_alone_starts_one_plugin_on_the_headset_body(plugin_dir):
    support.install_plugin(plugin_dir, MANUS[0])

    view = body_view(plugin_dir, "--hand-input", "manus")

    (hands,) = view.plugins
    assert hands.plugin_name == MANUS[0]
    assert vendor_of(view).id == "body.pico-xr"


def test_missing_hand_plugin_names_the_hand_input(plugin_dir, capsys):
    session = support.FakeSession([support.body_result()])
    argv = ["teleop_viz", "--view", "body", "--plugin-dir", str(plugin_dir)]

    with pytest.raises(SystemExit) as stop:
        main([*argv, "--hand-input", "wuji"], support.fake_runtime(session))

    assert stop.value.code == 2
    assert session.entered == 0
    error = capsys.readouterr().err
    assert "--hand-input wuji" in error
    assert "wuji_glove_plugin" in error
    assert "-DBUILD_PLUGIN_WUJI_GLOVE=ON" in error


def test_hand_input_none_leaves_hands_and_their_plugin_out(plugin_dir):
    view = body_view(plugin_dir, "--hand-input", "none")

    assert set(support.leaf_sources(view)) == {"full_body", "head"}
    assert view.plugins == []


def test_hand_input_names_are_the_hand_views_and_none(plugin_dir, capsys):
    session = support.FakeSession([support.body_result()])
    argv = ["teleop_viz", "--view", "body", "--hand-input", "mittens"]

    with pytest.raises(SystemExit) as stop:
        main(argv, support.fake_runtime(session))

    assert stop.value.code == 2
    assert session.entered == 0
    error = capsys.readouterr().err
    for name in (*cli.VIEWS["hand"].INPUTS, "none"):
        assert name in error.splitlines()[-1]


def test_hand_input_belongs_to_the_body_view(capsys):
    session = support.FakeSession([support.hand_result()])
    argv = ["teleop_viz", "--view", "hand", "--hand-input", "manus"]

    with pytest.raises(SystemExit) as stop:
        main(argv, support.fake_runtime(session))

    assert stop.value.code == 2
    assert session.entered == 0
    assert "--hand-input" in capsys.readouterr().err


def test_replay_selects_no_vendor_and_starts_no_plugin(plugin_dir, tmp_path):
    recording = fixtures.write_body_recording(tmp_path / "body.mcap", frames=2)
    argv = [
        "teleop_viz",
        "--view",
        "body",
        "--input",
        "noitom",
        "--hand-input",
        "manus",
        "--plugin-dir",
        str(plugin_dir),
        "--replay",
        str(recording),
    ]

    view = cli.build_view(cli.parse(argv))

    assert view.plugins == []
    assert vendor_of(view) is None
