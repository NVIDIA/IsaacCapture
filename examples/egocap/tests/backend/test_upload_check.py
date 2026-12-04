# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The connection test against the stand-in storage: what it finds, and how it tells each refusal apart."""

from __future__ import annotations

from pathlib import Path

import pytest

from egocap_web import upload_check as check
from egocap_web import upload_client as client
from egocap_web import upload_settings as us
from egocap_web.upload_keychain import AccessKey, Secret
from tests.backend.conftest import STAND_IN_BUCKET, STAND_IN_KEY_ID, STAND_IN_SECRET
from tests.support.s3_stand_in import UPLOAD_ONLY, Key, StandIn

FOLDERS = {"kept_folder": "incoming", "aligned_folder": "aligned", "flagged_folder": "set-aside"}


def _settings(store: StandIn, **changes) -> us.UploadSettings:
    given = {"endpoint": store.url, "bucket": STAND_IN_BUCKET, "region": store.region, **FOLDERS}
    return us.parse_settings({**given, "connect_timeout_s": 2, "read_timeout_s": 2, **changes})


def _run(store: StandIn, key=(STAND_IN_KEY_ID, STAND_IN_SECRET), ca_file: Path | None = None, **changes):
    seen: list[list[dict]] = []
    access = AccessKey(*(Secret(part) for part in key))
    test = check.ConnectionTest(
        _settings(store, **changes), access, ca_file, gate=lambda: None, changed=seen.append, part_bytes=2048
    )
    outcome = test.run()
    assert outcome.checks == test.rows() == seen[-1]
    return outcome, seen


def _states(outcome) -> dict[str, str]:
    return {row["id"]: row["state"] for row in outcome.checks}


def _failed(outcome) -> dict:
    (row,) = [row for row in outcome.checks if row["state"] == "failed"]
    return row


def test_a_key_that_can_only_upload_passes_every_check(stand_in: StandIn):
    stand_in.keys[STAND_IN_KEY_ID].may = UPLOAD_ONLY
    outcome, seen = _run(stand_in)
    assert outcome.passed and outcome.kind is None
    assert [row["id"] for row in outcome.checks] == [row[0] for row in check.text.CHECKS]
    assert set(_states(outcome).values()) == {"passed"}
    assert (outcome.tags, outcome.arrival, outcome.may_list, outcome.may_delete) == (True, True, False, False)
    assert outcome.writable == 3 and outcome.bytes_per_second > 0
    words = {row["id"]: row["word"] for row in outcome.checks}
    assert words["rights"] == "Upload only" and words["secure"] == "Local" and words["key"] == "Accepted"
    # Each check was shown running before it was shown done, and those not reached as waiting.
    assert any(row["state"] == "running" for rows in seen for row in rows)
    assert {row["state"] for row in seen[0]} == {"passed", "waiting"}
    # Only test files were written, each under the check area of a folder that is set; they stay there.
    names = stand_in.names(STAND_IN_BUCKET)
    assert names and all(f"/{check.CHECK_AREA}/" in name for name in names)
    assert {name.split("/")[0] for name in names} == {"incoming", "aligned", "set-aside"}
    assert stand_in.parts == {}


def test_a_station_without_aligned_copies_has_no_check_for_them(stand_in: StandIn):
    outcome, _seen = _run(stand_in, aligned_folder="")
    assert outcome.passed and "folder_aligned" not in _states(outcome) and len(outcome.checks) == 12
    assert outcome.writable == 2


@pytest.mark.parametrize(
    ("may", "said"),
    [
        (UPLOAD_ONLY | {"list", "delete"}, "can also list and delete. Uploading works."),
        (UPLOAD_ONLY | {"list"}, "can also list. Uploading works."),
        (UPLOAD_ONLY | {"delete"}, "can also delete. Uploading works."),
    ],
)
def test_a_key_that_may_do_more_is_said_so_and_its_test_files_are_removed(stand_in: StandIn, may, said):
    stand_in.keys[STAND_IN_KEY_ID].may = frozenset(may)
    outcome, _seen = _run(stand_in)
    rights = next(row for row in outcome.checks if row["id"] == "rights")
    assert outcome.passed and rights["state"] == "warning" and said in rights["sentence"]
    assert (outcome.may_list, outcome.may_delete) == ("list" in may, "delete" in may)
    assert ("The test files were removed." in rights["sentence"]) is ("delete" in may)
    assert (stand_in.names(STAND_IN_BUCKET) == []) is ("delete" in may)


def test_no_key_is_sent_to_an_address_that_does_not_answer(stand_in: StandIn):
    stand_in.fail(1, cut=True)
    outcome, _seen = _run(stand_in)
    assert not outcome.passed and outcome.kind == client.UNREACHABLE
    assert _failed(outcome)["id"] == "address" and _failed(outcome)["steps"]
    assert _states(outcome)["key"] == "waiting" and stand_in.signed_requests() == []


def test_an_unverified_storage_fails_the_secure_check_and_gets_no_key(
    tls_stand_in: StandIn, tmp_path, test_authority
):
    outcome, _seen = _run(tls_stand_in)
    assert outcome.kind == client.CERTIFICATE and _failed(outcome)["id"] == "secure"
    assert _states(outcome)["address"] == "passed" and tls_stand_in.requests == []
    authority = tmp_path / "authority.pem"
    test_authority.cert_pem.write_to_path(str(authority))
    trusted, _seen = _run(tls_stand_in, ca_file=authority)
    secure = next(row for row in trusted.checks if row["id"] == "secure")
    assert trusted.passed and secure["word"] == "Trusted" and "It runs out in" in secure["sentence"]


def test_a_clock_the_storage_refuses_fails_the_clock_check_with_the_difference(stand_in: StandIn, monkeypatch):
    stand_in.clock_ahead_s = -23 * 60
    outcome, _seen = _run(stand_in)
    row = _failed(outcome)
    assert outcome.kind == client.CLOCK and row["id"] == "clock"
    assert (row["word"], row["sentence"]) == ("23 minutes off", "23 minutes ahead of the storage's clock.")
    assert outcome.clock_ahead_s == pytest.approx(23 * 60, abs=5) and _states(outcome)["key"] == "waiting"
    # A refusal that does not state the storage's time is worded with the difference seen when it was reached.
    stand_in.clock_ahead_s = 600

    def refuse(_self, _prefix):
        raise client.StorageError(client.CLOCK, "RequestTimeTooSkewed")

    monkeypatch.setattr(client.Storage, "check_key", refuse)
    outcome, _seen = _run(stand_in)
    assert _failed(outcome)["sentence"] == "10 minutes behind the storage's clock."


@pytest.mark.parametrize(
    ("key", "change", "kind"),
    [
        (("nobody", STAND_IN_SECRET), {}, client.KEY_UNKNOWN),
        ((STAND_IN_KEY_ID, "wrong"), {}, client.REQUEST_REFUSED),
        ((STAND_IN_KEY_ID, STAND_IN_SECRET), {"bucket": "example-missing"}, client.NO_BUCKET),
    ],
)
def test_a_refused_key_or_request_fails_the_key_check_after_one_question(stand_in: StandIn, key, change, kind):
    outcome, _seen = _run(stand_in, key=key, **change)
    assert outcome.kind == kind and _failed(outcome)["id"] == "key"
    assert _states(outcome)["clock"] == "passed" and _states(outcome)["folder_kept"] == "waiting"
    # The key was sent once, and nothing was written.
    assert len(stand_in.signed_requests()) == 1 and stand_in.names(STAND_IN_BUCKET) == []


def test_a_key_that_has_run_out_is_told_apart(stand_in: StandIn):
    stand_in.keys["dated"] = Key("dated-secret", token="dated-token", expired=True)
    outcome, _seen = _run(stand_in, key=("dated", "dated-secret", "dated-token"))
    assert outcome.kind == client.KEY_EXPIRED and _failed(outcome)["word"] == "Run out"


def test_every_folder_is_tried_so_the_result_says_which_may_be_written_to(stand_in: StandIn):
    stand_in.keys[STAND_IN_KEY_ID].no_writing_under = ("set-aside/",)
    outcome, _seen = _run(stand_in)
    states = _states(outcome)
    assert (states["folder_kept"], states["folder_aligned"], states["folder_flagged"]) == (
        "passed",
        "passed",
        "failed",
    )
    assert (outcome.kind, outcome.folder, outcome.writable) == (client.FORBIDDEN, us.FLAGGED, 2)
    assert states["parts"] == "waiting" and not outcome.passed
    stand_in.keys[STAND_IN_KEY_ID].no_writing_under = ("incoming/", "set-aside/")
    outcome, _seen = _run(stand_in)
    assert (outcome.folder, outcome.writable) == (us.KEPT, 1)
    assert [row["id"] for row in outcome.checks if row["state"] == "failed"] == ["folder_kept", "folder_flagged"]


def _on(method: str, marker: str):
    return lambda sent, path: sent == method and marker in path


@pytest.mark.parametrize(
    ("fault", "failed_check"),
    [
        (_on("PUT", "/small"), "folder_kept"),
        (_on("POST", "uploads"), "parts"),
        (_on("PUT", "partNumber=2"), "parts"),
        (_on("PUT", "/damaged"), "damage"),
        (_on("POST", "/stopped?uploads"), "stopping"),
        (_on("DELETE", "/stopped?uploadId"), "stopping"),
        (_on("DELETE", "/small"), "rights"),
    ],
)
def test_a_storage_that_fails_part_way_ends_the_test_at_that_check(stand_in: StandIn, fault, failed_check):
    stand_in.fail(1, status=503, code="SlowDown", matches=fault)
    outcome, _seen = _run(stand_in)
    assert not outcome.passed and outcome.kind == client.BUSY and _failed(outcome)["id"] == failed_check
    # A file in parts that failed was abandoned, so nothing of it is left.
    assert stand_in.parts == {} or failed_check == "stopping"


@pytest.mark.parametrize("may_delete", [True, False])
def test_a_test_that_failed_after_it_had_written_removes_its_files_where_the_key_may(
    stand_in: StandIn, may_delete
):
    stand_in.keys[STAND_IN_KEY_ID].may = frozenset(UPLOAD_ONLY | ({"delete"} if may_delete else set()))
    stand_in.fail(1, status=503, code="SlowDown", matches=_on("PUT", "/damaged"))
    outcome, _seen = _run(stand_in)
    # The result is the failed check's alone: the removal is no check, and no right is concluded from it.
    assert not outcome.passed and outcome.kind == client.BUSY and _failed(outcome)["id"] == "damage"
    assert _states(outcome)["rights"] == "waiting" and not outcome.may_delete
    assert (stand_in.names(STAND_IN_BUCKET) == []) is may_delete


def test_a_storage_that_stopped_answering_is_asked_once_to_remove_the_test_files(stand_in: StandIn):
    stand_in.keys[STAND_IN_KEY_ID].may = frozenset(UPLOAD_ONLY | {"delete"})
    stand_in.fail(1, status=503, code="SlowDown", matches=_on("PUT", "/damaged"))
    stand_in.fail(1, status=503, code="SlowDown", matches=lambda sent, path: sent == "DELETE")
    outcome, _seen = _run(stand_in)
    assert not outcome.passed and _failed(outcome)["id"] == "damage"
    # The first removal was refused, so the others were not tried: every file written is still there.
    assert len(stand_in.names(STAND_IN_BUCKET)) >= 2


def test_a_file_in_parts_that_cannot_be_abandoned_still_ends_the_test_cleanly(stand_in: StandIn):
    stand_in.keys[STAND_IN_KEY_ID].may = frozenset({"put", "list"})
    stand_in.fail(1, status=503, code="SlowDown", matches=_on("PUT", "partNumber=1"))
    outcome, _seen = _run(stand_in)
    assert outcome.kind == client.BUSY and _failed(outcome)["id"] == "parts" and len(stand_in.parts) == 1


def test_a_key_that_may_not_drop_what_was_stopped_passes_with_a_warning(stand_in: StandIn):
    stand_in.keys[STAND_IN_KEY_ID].may = frozenset({"put"})
    outcome, _seen = _run(stand_in)
    stopping = next(row for row in outcome.checks if row["id"] == "stopping")
    assert outcome.passed and (stopping["state"], stopping["word"]) == ("warning", "May leave parts")


def test_a_storage_whose_tags_are_not_checksums_relies_on_the_check_on_arrival(stand_in: StandIn):
    stand_in.tags_are_checksums = False
    outcome, _seen = _run(stand_in)
    sentences = {row["id"]: row["sentence"] for row in outcome.checks}
    assert outcome.passed and (outcome.tags, outcome.arrival) == (False, True)
    assert sentences["folder_kept"] == "A small test file was written."
    assert sentences["parts"] == "Two parts were written and joined."


def test_a_storage_that_does_not_check_on_arrival_relies_on_its_tags(stand_in: StandIn):
    stand_in.checks_content = False
    outcome, _seen = _run(stand_in)
    damage = next(row for row in outcome.checks if row["id"] == "damage")
    assert outcome.passed and (outcome.tags, outcome.arrival) == (True, False)
    assert (damage["state"], damage["word"]) == ("warning", "Checked after arrival")


def test_a_storage_that_confirms_nothing_fails_the_test(stand_in: StandIn):
    stand_in.checks_content = False
    stand_in.tags_are_checksums = False
    outcome, _seen = _run(stand_in)
    assert not outcome.passed and outcome.kind == check.UNVERIFIABLE and _failed(outcome)["id"] == "damage"


def test_whatever_stops_the_gate_passes_through(stand_in: StandIn):
    class Stop(Exception):
        pass

    calls = []

    def gate() -> None:
        calls.append(1)
        if len(calls) == 3:
            raise Stop

    access = AccessKey(Secret(STAND_IN_KEY_ID), Secret(STAND_IN_SECRET))
    test = check.ConnectionTest(_settings(stand_in), access, None, gate=gate, changed=lambda rows: None)
    with pytest.raises(Stop):
        test.run()
    # It was stopped before the first folder was written to.
    assert stand_in.names(STAND_IN_BUCKET) == []


def test_refused_settings_are_the_tests_first_finding():
    outcome = check.refused_settings(us.IN_SOURCE)
    assert not outcome.passed and outcome.kind == us.IN_SOURCE and len(outcome.checks) == 13
    assert (outcome.checks[0]["state"], outcome.checks[0]["word"]) == ("failed", "Wrong place")
    assert {row["state"] for row in outcome.checks[1:]} == {"waiting"}


def test_settings_no_client_can_be_built_from_fail_the_first_check_without_a_word_of_the_librarys(
    stand_in, monkeypatch
):
    def refuse(*_arguments, **_named):
        raise ValueError("Invalid endpoint: https://storage.example.com")

    monkeypatch.setattr(client, "Storage", refuse)
    outcome, _seen = _run(stand_in)
    row = _failed(outcome)
    assert not outcome.passed and outcome.kind == check.UNUSABLE
    assert (row["id"], row["word"], row["sentence"]) == (
        "settings",
        "Not usable",
        "The settings cannot be used as they are.",
    )
    assert "example.com" not in str(outcome.checks) and stand_in.requests == []
