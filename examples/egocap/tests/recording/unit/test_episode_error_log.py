# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json

from egocap.recording.episode_error_log import ERROR_LOG_FILENAME, log_episode_errors


def test_log_episode_errors_appends_jsonl(tmp_path):
    log_episode_errors(tmp_path, 3, "live_abort", ["pico_controller: disconnected"])
    log_episode_errors(tmp_path, 3, "data_check", ["frozen stream"])

    path = tmp_path / ERROR_LOG_FILENAME
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2

    first = json.loads(lines[0])
    assert first["episode_id"] == 3
    assert first["kind"] == "live_abort"
    assert first["reasons"] == ["pico_controller: disconnected"]
    assert "ts" in first

    second = json.loads(lines[1])
    assert second["kind"] == "data_check"


def test_log_episode_errors_creates_parent_dir(tmp_path):
    session_root = tmp_path / "nested" / "session"
    log_episode_errors(session_root, 0, "data_check_error", ["crashed"])
    assert (session_root / ERROR_LOG_FILENAME).is_file()


def test_log_episode_errors_none_episode_id(tmp_path):
    log_episode_errors(tmp_path, None, "live_abort", ["reason"])
    record = json.loads((tmp_path / ERROR_LOG_FILENAME).read_text(encoding="utf-8"))
    assert record["episode_id"] is None


def test_log_episode_errors_coerces_reasons_to_str(tmp_path):
    log_episode_errors(tmp_path, 1, "live_abort", [ValueError("boom")])
    record = json.loads((tmp_path / ERROR_LOG_FILENAME).read_text(encoding="utf-8"))
    assert record["reasons"] == ["boom"]


def test_log_episode_errors_never_raises_on_failure(tmp_path):
    # session_root is a file, not a directory -- mkdir(parents=True) on it
    # raises, which log_episode_errors must swallow (never break recording).
    blocked = tmp_path / "not_a_dir"
    blocked.write_text("", encoding="utf-8")
    log_episode_errors(blocked / "session", 0, "live_abort", ["x"])


def _records(tmp_path):
    text = (tmp_path / ERROR_LOG_FILENAME).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_a_verdict_is_written_when_given(tmp_path):
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"], "quarantined")
    (record,) = _records(tmp_path)
    assert record["verdict"] == "quarantined" and record["reasons"] == ["frozen stream"]


def test_the_same_record_for_an_episode_is_written_once(tmp_path):
    for _ in range(2):
        log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"], "quarantined")
        log_episode_errors(tmp_path, 3, "data_check", ["frozen stream"])
    assert [r["episode_id"] for r in _records(tmp_path)] == [2, 3]


def test_a_changed_verdict_or_reason_is_written_again(tmp_path):
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"], "flagged")
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"], "quarantined")
    log_episode_errors(tmp_path, 2, "data_check", ["camera rate"], "quarantined")
    log_episode_errors(tmp_path, 2, "data_check", ["camera rate"])
    # Only the newest line counts: going back to an earlier verdict is a change too.
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"], "flagged")
    assert [r.get("verdict") for r in _records(tmp_path)] == [
        "flagged",
        "quarantined",
        "quarantined",
        None,
        "flagged",
    ]


def test_a_record_without_an_episode_is_never_taken_for_a_repeat(tmp_path):
    log_episode_errors(tmp_path, None, "live_abort", ["reason"])
    log_episode_errors(tmp_path, None, "live_abort", ["reason"])
    assert len(_records(tmp_path)) == 2


def test_lines_that_are_not_records_do_not_hide_the_ones_around_them(tmp_path):
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
    with open(tmp_path / ERROR_LOG_FILENAME, "a", encoding="utf-8") as log:
        log.write('{"ts": "cut sho\n[1, 2]\n')
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
    log_episode_errors(tmp_path, 4, "data_check", ["frozen stream"])
    lines = (tmp_path / ERROR_LOG_FILENAME).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and json.loads(lines[-1])["episode_id"] == 4
