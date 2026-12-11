# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Which episode format a run uses: the backend's ``EGOCAP_EPISODE_WRITER`` choice and the launcher's option.

The session rule itself is in ``test_session_format.py``.
"""

import sys
from pathlib import Path

import pytest

from egocap_web import recording_session
from egocap_web.operator_settings import EPISODE_WRITER_ENV, EPISODE_WRITERS
from recording_service.human1m_recorder import Human1MFormat

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import start_system as ss  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_cache():
    recording_session._episode_format.cache_clear()
    yield
    recording_session._episode_format.cache_clear()


def test_episode_format_is_native_by_default(monkeypatch):
    monkeypatch.delenv(EPISODE_WRITER_ENV, raising=False)
    assert recording_session._episode_format() is None


@pytest.mark.parametrize("value", ["", "egocap", "HUMAN1M", "other"])
def test_episode_format_is_native_unless_human1m_is_chosen(monkeypatch, value):
    monkeypatch.setenv(EPISODE_WRITER_ENV, value)
    assert recording_session._episode_format() is None


def test_episode_format_human1m_is_one_bound_format(monkeypatch):
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    chosen = recording_session._episode_format()
    assert isinstance(chosen, Human1MFormat)
    assert recording_session._episode_format() is chosen


def test_launcher_episode_writer_option(capsys):
    assert EPISODE_WRITERS == ("egocap", "human1m")
    assert ss.parse_args([]).episode_writer == "egocap"
    for choice in EPISODE_WRITERS:
        assert ss.parse_args(["--episode-writer", choice]).episode_writer == choice
    with pytest.raises(SystemExit):
        ss.parse_args(["--episode-writer", "lerobot"])
    assert "invalid choice" in capsys.readouterr().err
