# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The session configuration ``--record`` asks for. No recording is made here:
that takes a live OpenXR session."""

import session_support as support
from isaaccapture.teleop_session_manager import SessionMode
from isaaccapture_examples.teleop_viz import cli
from isaaccapture_examples.teleop_viz.app import main
from isaaccapture_examples.teleop_viz.session import build_config

HAND = ["teleop_viz", "--view", "hand"]


def test_record_configures_a_live_session_that_writes_the_file(tmp_path):
    path = tmp_path / "take.mcap"
    view = cli.build_view(cli.parse(HAND))

    config = build_config(view, record=path)

    assert config.mode is SessionMode.LIVE
    assert config.mcap_config.filename == str(path)
    assert config.pipeline is view.pipeline


def test_live_session_without_record_writes_nothing():
    config = build_config(cli.build_view(cli.parse(HAND)))

    assert config.mode is SessionMode.LIVE
    assert config.mcap_config is None


def test_headset_session_factory_reaches_the_live_config():
    def factory(extensions):
        raise AssertionError("not called while building the config")

    config = build_config(cli.build_view(cli.parse(HAND)), oxr_session_factory=factory)

    assert config.oxr_session_factory is factory


def test_record_flag_reaches_the_session_and_makes_the_folder(tmp_path, capsys):
    path = tmp_path / "takes" / "today" / "take.mcap"
    session = support.FakeSession([support.hand_result()])

    code = main(
        [*HAND, "--record", str(path), "--frames", "1"], support.fake_runtime(session)
    )

    assert code == 0
    assert session.config.mode is SessionMode.LIVE
    assert session.config.mcap_config.filename == str(path)
    assert path.parent.is_dir()
