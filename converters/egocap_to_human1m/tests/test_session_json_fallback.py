# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An unreadable session file falls back to the parent folder's copy, with a warning naming both files."""

import json
import logging
from types import SimpleNamespace

from egocap_to_human1m.native import Take


def _take(session):
    return SimpleNamespace(session=session, session_reads={})


def test_unreadable_session_file_uses_the_parent_value_and_warns(tmp_path, caplog):
    session = tmp_path / "session"
    session.mkdir()
    (session / "x.json").write_text("{not json")
    (tmp_path / "x.json").write_text(json.dumps({"v": 1}))
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap_to_human1m.native"):
        assert Take.session_json(_take(session), "x.json") == {"v": 1}
    (record,) = caplog.records
    assert str(session / "x.json") in record.getMessage() and str(tmp_path / "x.json") in record.getMessage()


def test_readable_session_file_does_not_warn(tmp_path, caplog):
    session = tmp_path / "session"
    session.mkdir()
    (session / "x.json").write_text(json.dumps({"v": 2}))
    (tmp_path / "x.json").write_text(json.dumps({"v": 1}))
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap_to_human1m.native"):
        assert Take.session_json(_take(session), "x.json") == {"v": 2}
    assert not caplog.records
