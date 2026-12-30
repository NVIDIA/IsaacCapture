# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import os
import threading

from egocap.recording import episode_error_log as error_log

ERROR_LOG_FILENAME = error_log.ERROR_LOG_FILENAME
log_episode_errors = error_log.log_episode_errors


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


def test_the_recorders_name_for_the_take_is_written_when_given(tmp_path):
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"], "flagged", "session_a/episode_2")
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"], "flagged", "session_a/episode_2")
    (record,) = _records(tmp_path)
    assert (record["episode_id"], record["episode"]) == (2, "session_a/episode_2")


def test_lines_that_are_not_records_do_not_hide_the_ones_around_them(tmp_path):
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
    with open(tmp_path / ERROR_LOG_FILENAME, "a", encoding="utf-8") as log:
        log.write('{"ts": "cut sho\n[1, 2]\n')
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
    log_episode_errors(tmp_path, 4, "data_check", ["frozen stream"])
    lines = (tmp_path / ERROR_LOG_FILENAME).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and json.loads(lines[-1])["episode_id"] == 4


def test_a_last_line_cut_short_is_ended_before_the_next_record(tmp_path):
    log = tmp_path / ERROR_LOG_FILENAME
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
    with open(log, "a", encoding="utf-8") as torn:
        torn.write('{"ts": "cut sho')
    assert not log.read_text(encoding="utf-8").endswith("\n")
    # The take's own record is still whole, so it is not written again.
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
    log_episode_errors(tmp_path, 4, "data_check", ["camera rate"])
    # And a repeat after the mended line is still a repeat.
    log_episode_errors(tmp_path, 4, "data_check", ["camera rate"])
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and lines[1] == '{"ts": "cut sho'
    assert [json.loads(line)["episode_id"] for line in (lines[0], lines[2])] == [2, 4]


def test_a_byte_that_is_not_text_does_not_hide_the_records_around_it(tmp_path):
    log = tmp_path / ERROR_LOG_FILENAME
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
    with open(log, "ab") as damaged:
        damaged.write(b"\xff\xfe not text\n")
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
    log_episode_errors(tmp_path, 4, "data_check", ["camera rate"])
    log_episode_errors(tmp_path, 4, "data_check", ["camera rate"])
    lines = log.read_bytes().splitlines()
    assert len(lines) == 3 and [json.loads(line)["episode_id"] for line in (lines[0], lines[2])] == [2, 4]


def test_a_line_nested_deeper_than_the_parser_goes_does_not_stop_later_records(tmp_path, caplog):
    log = tmp_path / ERROR_LOG_FILENAME
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
    with open(log, "a", encoding="utf-8") as damaged:
        damaged.write("[" * 20000 + "]" * 20000 + "\n")
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.episode_error_log"):
        # Still a repeat of the take's own whole record, and a new take is still written.
        log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
        log_episode_errors(tmp_path, 4, "data_check", ["camera rate"])
    lines = log.read_text(encoding="utf-8").splitlines()
    assert caplog.text == "" and len(lines) == 3
    assert [json.loads(line)["episode_id"] for line in (lines[0], lines[2])] == [2, 4]


def test_a_record_only_partly_written_is_a_warning(tmp_path, monkeypatch, caplog):
    real_write = os.write
    # What a disk with no room does: it takes the start of the line and reports how much.
    monkeypatch.setattr(error_log.os, "write", lambda descriptor, data: real_write(descriptor, data[:10]))
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.episode_error_log"):
        log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
    monkeypatch.undo()
    assert "Failed to append" in caplog.text and "only 10 of" in caplog.text
    # The next record ends the cut line and is whole.
    log_episode_errors(tmp_path, 2, "data_check", ["frozen stream"])
    lines = (tmp_path / ERROR_LOG_FILENAME).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[1])["episode_id"] == 2


def test_only_the_end_of_a_long_log_is_read_for_a_repeat(tmp_path, monkeypatch):
    log_episode_errors(tmp_path, 1, "data_check", ["frozen stream"])
    for index in range(2, 6):
        log_episode_errors(tmp_path, index, "data_check", ["camera rate"])
    one_line = len((tmp_path / ERROR_LOG_FILENAME).read_bytes().splitlines()[-1]) + 1
    # Room for the last line and part of the one before it.
    monkeypatch.setattr(error_log, "_TAIL_BYTES", one_line + 10)
    log_episode_errors(tmp_path, 5, "data_check", ["camera rate"])
    assert [r["episode_id"] for r in _records(tmp_path)] == [1, 2, 3, 4, 5]
    # A record further back is not looked for, so the take is written again.
    log_episode_errors(tmp_path, 1, "data_check", ["frozen stream"])
    assert [r["episode_id"] for r in _records(tmp_path)] == [1, 2, 3, 4, 5, 1]


def test_a_link_in_the_logs_place_is_not_written_through(tmp_path, caplog):
    session, elsewhere = tmp_path / "session", tmp_path / "elsewhere.jsonl"
    session.mkdir()
    elsewhere.write_text("", encoding="utf-8")
    (session / ERROR_LOG_FILENAME).symlink_to(elsewhere)
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.episode_error_log"):
        log_episode_errors(session, 0, "data_check", ["frozen stream"])
    assert elsewhere.read_text(encoding="utf-8") == "" and "Failed to append" in caplog.text


def test_a_link_to_nothing_in_the_logs_place_creates_no_file(tmp_path):
    session, elsewhere = tmp_path / "session", tmp_path / "elsewhere.jsonl"
    session.mkdir()
    (session / ERROR_LOG_FILENAME).symlink_to(elsewhere)
    log_episode_errors(session, 0, "data_check", ["frozen stream"])
    assert not elsewhere.exists()


def test_a_pipe_in_the_logs_place_is_refused_without_waiting(tmp_path, caplog):
    os.mkfifo(tmp_path / ERROR_LOG_FILENAME)
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.episode_error_log"):
        # On a thread of its own, so that a wait for the pipe's other end fails this test instead of hanging it.
        call = threading.Thread(
            target=log_episode_errors, args=(tmp_path, 0, "data_check", ["frozen stream"]), daemon=True
        )
        call.start()
        call.join(timeout=10)
    assert not call.is_alive(), "the log waited for the other end of a pipe"
    assert "not a regular file" in caplog.text


def test_a_directory_in_the_logs_place_is_a_warning(tmp_path, caplog):
    (tmp_path / ERROR_LOG_FILENAME).mkdir()
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.episode_error_log"):
        log_episode_errors(tmp_path, 0, "data_check", ["frozen stream"])
    assert "Failed to append" in caplog.text and list((tmp_path / ERROR_LOG_FILENAME).iterdir()) == []
