# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The launcher's option for the Human-1M camera timing summary: refused with the native writer, and passed to the
backend only when asked for."""

from __future__ import annotations

import pytest
import start_system as ss
from test_start_system import ORIN_ARGV, recorded_main  # noqa: F401 - the fixture

from egocap_web.operator_settings import CAMERA_TIMING_ENV, EPISODE_WRITER_ENV

FLAG = "--human1m-camera-timing"


def _backend_env(recorded) -> dict:
    return next(c.env for c in recorded.children if c.name == "backend")


def test_the_option_is_off_by_default():
    assert ss.parse_args([]).human1m_camera_timing is False


def test_the_option_with_the_human1m_writer_parses():
    args = ss.parse_args([FLAG, "--episode-writer", "human1m"])
    assert args.human1m_camera_timing is True and args.episode_writer == "human1m"


@pytest.mark.parametrize("extra", [[], ["--episode-writer", "egocap"]])
def test_the_option_without_the_human1m_writer_is_a_parser_error(capsys, extra):
    with pytest.raises(SystemExit) as stop:
        ss.parse_args([FLAG, *extra])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert FLAG in err and "human1m" in err


def test_the_backend_gets_the_option_only_when_asked_for(recorded_main):  # noqa: F811
    assert ss.main([*ORIN_ARGV, "--episode-writer", "human1m", FLAG]) == 0
    env = _backend_env(recorded_main)
    assert env[CAMERA_TIMING_ENV] == "1" and env[EPISODE_WRITER_ENV] == "human1m"
    recorded_main.children.clear()
    assert ss.main([*ORIN_ARGV, "--episode-writer", "human1m"]) == 0
    assert _backend_env(recorded_main)[CAMERA_TIMING_ENV] == "0"


def test_an_inherited_one_with_the_flag_off_reaches_the_backend_as_zero(recorded_main, monkeypatch):  # noqa: F811
    monkeypatch.setenv(CAMERA_TIMING_ENV, "1")
    assert ss.main([*ORIN_ARGV, "--episode-writer", "human1m"]) == 0
    assert _backend_env(recorded_main)[CAMERA_TIMING_ENV] == "0"


def test_the_option_is_not_passed_to_the_other_children(recorded_main):  # noqa: F811
    assert ss.main([*ORIN_ARGV, "--episode-writer", "human1m", FLAG]) == 0
    assert [c.name for c in recorded_main.children if c.env and CAMERA_TIMING_ENV in c.env] == ["backend"]


def test_a_native_start_passes_the_option_off(recorded_main, monkeypatch):  # noqa: F811
    monkeypatch.setenv(CAMERA_TIMING_ENV, "1")
    assert ss.main([*ORIN_ARGV]) == 0
    assert _backend_env(recorded_main)[CAMERA_TIMING_ENV] == "0"
