# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Which episode format a run uses: the backend's ``EGOCAP_EPISODE_WRITER`` choice and the launcher's option.

The session rule itself is in ``test_session_format.py``.
"""

import sys
from pathlib import Path

import pytest
from test_human1m_recorder import context, full_inputs, manifest

from egocap_web import recording_session
from egocap_web.operator_settings import EPISODE_WRITER_ENV, EPISODE_WRITERS
from recording_service.human1m_fields import Human1MError
from recording_service.human1m_recorder import Human1MFormat

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import start_system as ss  # noqa: E402


def test_episode_format_is_native_by_default(monkeypatch):
    monkeypatch.delenv(EPISODE_WRITER_ENV, raising=False)
    assert recording_session._episode_format() is None


@pytest.mark.parametrize("value", ["", "egocap", "HUMAN1M", "other"])
def test_episode_format_is_native_unless_human1m_is_chosen(monkeypatch, value):
    monkeypatch.setenv(EPISODE_WRITER_ENV, value)
    assert recording_session._episode_format() is None


def test_each_episode_format_call_returns_a_distinct_human1m_format(monkeypatch):
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    first = recording_session._episode_format()
    second = recording_session._episode_format()
    assert isinstance(first, Human1MFormat) and isinstance(second, Human1MFormat)
    assert first is not second


def test_the_episode_format_is_given_the_inputs_provider(monkeypatch):
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    provider = lambda manifest: full_inputs()  # noqa: E731
    assert recording_session._episode_format(provider)._inputs_for is provider


def test_two_episode_formats_do_not_share_the_admitted_inputs(monkeypatch, tmp_path):
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    first = recording_session._episode_format(lambda m: full_inputs())
    second = recording_session._episode_format()
    # Only the first has a provider that supplies complete inputs; the default provider supplies none.
    assert first.unavailable(manifest()) == []
    with pytest.raises(Human1MError, match="head_camera_extrinsics"):
        second.open_recorder(context(tmp_path))
    assert not (tmp_path / manifest().pending_path).exists()
    assert first.open_recorder(context(tmp_path)) is not None


def test_launcher_episode_writer_option(capsys):
    assert EPISODE_WRITERS == ("egocap", "human1m")
    assert ss.parse_args([]).episode_writer == "egocap"
    for choice in EPISODE_WRITERS:
        assert ss.parse_args(["--episode-writer", choice]).episode_writer == choice
    with pytest.raises(SystemExit):
        ss.parse_args(["--episode-writer", "lerobot"])
    assert "invalid choice" in capsys.readouterr().err
