# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What the page is told about upload, and the sentences it is told in."""

from __future__ import annotations

import datetime
import json
from dataclasses import replace

import pytest

from egocap_web import upload_client as client
from egocap_web import upload_settings as us
from egocap_web import upload_status as st
from egocap_web import upload_text as text

NOW = datetime.datetime(2026, 11, 27, 12, 0, tzinfo=datetime.timezone.utc)
TODAY, YESTERDAY = NOW.date(), NOW.date() - datetime.timedelta(days=1)
STAMP = NOW.isoformat(timespec="seconds")
SAVED = replace(
    us.parse_settings(
        {
            "endpoint": "https://storage.example.com",
            "bucket": "example-bucket",
            "kept_folder": "incoming/bench-a",
            "flagged_folder": "set-aside/bench-a",
            "region": "region-1",
        }
    ),
    revision="revision",
    saved_at=STAMP,
    saved_by="alex",
)
KEY = {"where": "keychain", "since": STAMP, "by": "alex", "id": "key", "server": SAVED.server_digest()}
PASSED = {
    "revision": "revision",
    "destination": SAVED.destination_digest(),
    "key": "key",
    "at": STAMP,
    "passed": True,
    "kind": None,
    "checks": [],
}


def _state(**changes) -> dict:
    base = {
        "auto": False,
        "paused": False,
        "key": KEY,
        "key_gone": None,
        "key_left": False,
        "test": PASSED,
        "hold": None,
        "in_flight": [],
    }
    return {**base, **changes}


def _row(session: str = "one", **changes) -> st.BatchRow:
    base = {
        "session_id": session,
        "day": TODAY,
        "number": 1,
        "started_at": f"{TODAY}T09:14:00",
        "ended_at": f"{TODAY}T10:41:00",
        "ended": True,
        "counts": {"kept": 35, "flagged": 2},
        "takes": 37,
        "bytes": 3_900_000_000,
    }
    return st.BatchRow(**{**base, **changes})


def _snap(rows=(), **changes) -> st.Snapshot:
    base = {"now": NOW, "settings": SAVED, "settings_problem": None, "state": _state(), "rows": list(rows)}
    return st.Snapshot(**{**base, **changes})


def _told(snap: st.Snapshot, at_station: bool = True) -> dict:
    told = st.describe(snap, at_station)
    # Whatever the state, the answer names neither the storage nor its folders.
    for value in ("storage.example.com", "example-bucket", "incoming/bench-a", "set-aside/bench-a", "region-1"):
        assert value not in json.dumps(told)
    return told


def test_sizes_counts_and_times_are_said_as_an_operator_reads_them():
    assert (text.size(4_000_000_000), text.size(512_000_000), text.size(3_000)) == ("4.0 GB", "512 MB", "3 KB")
    assert (text.count(1, "take"), text.count(3, "take"), text.count(2, "batch", "batches")) == (
        "1 take",
        "3 takes",
        "2 batches",
    )
    assert (text.clock(STAMP), text.clock(None), text.clock("not a time")) == ("12:00", "", "")
    assert text.when(STAMP, TODAY) == "today at 12:00" and text.when(None, TODAY) == ""
    assert text.when(f"{YESTERDAY}T17:02:00", TODAY) == "yesterday at 17:02"
    assert text.when("2026-11-20T08:52:00", TODAY) == "20 November at 08:52"
    assert text.clock_difference(None) == "an unknown time"
    assert (text.clock_difference(45.2), text.clock_difference(-1380.0)) == ("45 seconds", "23 minutes")
    assert text.batch_name(TODAY, 2, TODAY) == "Today, batch 2"
    assert text.batch_name(YESTERDAY, 4, TODAY, possessive=True) == "yesterday's batch 4"
    assert text.batch_name(datetime.date(2026, 11, 20), 3, TODAY, possessive=True) == "batch 3 of 20 November"
    assert (text.batch_name(None, None, TODAY), text.batch_name(None, 1, TODAY, True)) == (
        "Earlier batch",
        "an earlier batch",
    )


def test_what_the_test_found_is_worded_for_each_finding():
    assert text.passed_address(0.24) == ("Reachable", "Answered in 0.2 seconds.")
    assert text.passed_secure(214) == ("Trusted", "The storage's certificate is trusted. It runs out in 214 days.")
    assert text.passed_secure(None) == ("Trusted", "The storage's certificate is trusted.")
    assert text.passed_clock(2.2) == ("Right", "2 seconds from the storage's clock.")
    assert text.passed_clock(None)[0] == "Accepted"
    assert text.passed_speed(41e6) == ("41 MB a second", "A batch of 4 GB takes about 2 minutes.")
    assert text.passed_speed(4e5) == ("0.4 MB a second", "A batch of 4 GB takes about 167 minutes.")
    assert text.rights_more(True, False)[1].startswith("This key can also list.")
    assert [text.may_write_elsewhere(count) for count in (0, 1, 2)] == [
        "It may not write to any folder that is set.",
        "It may write to the other folder.",
        "It may write to the other 2 folders.",
    ]


def test_every_failure_has_a_sentence_a_word_and_what_to_check():
    for kind in text.FAILURES:
        worded = text.failure(kind, clock_ahead_s=-1380.0, folder=us.ALIGNED)
        assert (
            worded["kind"] == kind
            and worded["headline"]
            and worded["word"]
            and worded["steps"]
            and worded["actions"]
        )
        assert not any("{" in worded[name] for name in ("headline", "detail", "found", "word"))
    clock = text.failure(client.CLOCK, clock_ahead_s=-1380.0)
    assert (clock["headline"], clock["found"]) == (
        "This computer's clock is 23 minutes off.",
        "23 minutes behind the storage's clock.",
    )
    assert (
        text.failure(client.FORBIDDEN, folder=us.ALIGNED)["headline"]
        == "This key may not write to the folder for time-aligned copies."
    )
    assert text.failure(client.FORBIDDEN)["headline"] == "This key may not write to a folder that is set."
    # A kind nobody named is worded as an answer the station does not understand.
    assert text.failure("something new")["headline"] == text.FAILURES[client.UNEXPECTED]["headline"]
    # What trying again may cure reads as "could not be reached" once it lasts.
    assert text.failure(client.BUSY)["word"] == "No answer"


def test_a_refused_value_is_named_and_never_quoted():
    for problem in (us.MISSING, us.NOT_HTTPS, us.HOLDS_KEY, us.FOLDERS_OVERLAP):
        assert text.invalid_setting("endpoint", problem).startswith("The storage address")
    assert text.invalid_setting("no such field", us.MISSING) == "The settings is needed."
    assert text.invalid_setting("bucket", "no such problem") == "The bucket cannot be used."
    assert text.key_refused("secret_key").startswith("The secret key must be pasted whole")
    assert text.key_refused("no such part").startswith("The key must be pasted whole")


def test_the_test_report_is_text_with_each_check_and_what_to_do():
    checks = [
        {"title": "Storage address", "word": "Reachable", "sentence": "Answered in 0.2 seconds.", "steps": []},
        {
            "title": "Access key",
            "word": "Not known",
            "sentence": "The storage does not know this access key ID.",
            "steps": ["Press Replace key."],
        },
        {"title": "Speed", "word": "Not tested", "sentence": ""},
    ]
    assert text.report_text(checks, "today at 08:57").splitlines() == [
        "Upload connection test, today at 08:57",
        "- Storage address: Reachable. Answered in 0.2 seconds.",
        "- Access key: Not known. The storage does not know this access key ID.",
        "    1. Press Replace key.",
        "- Speed: Not tested.",
    ]
    assert text.report_text([], None) == "Upload connection test"


def test_a_station_that_is_not_set_up_says_so_and_holds_the_switch():
    told = _told(_snap(settings=None, state=_state(key=None, test=None), rows=[_row()]))
    assert (told["state"], told["line"], told["actions"]) == (
        "not_set_up",
        {"text": "Upload not set up", "shape": "off"},
        ["set_up"],
    )
    assert told["ready"] is False and told["held"] == text.TEST_HOLDS
    assert told["auto"]["sentence"].endswith("It can be switched on once upload is set up.")
    assert told["setup"]["settings"] == {
        "set": False,
        "saved_at": None,
        "saved_by": None,
        "which": {},
        "sentence": "Not set on this station.",
    }
    assert (
        told["setup"]["key"]["sentence"] == "None on this station."
        and told["batches"][0]["word"] == "Waiting for a key"
    )
    assert told["what_goes_where_note"] == text.WHAT_GOES_WHERE_NOTE
    # Said on the page and not only in the guide: correcting the destination sends nothing a second time.
    assert "is not sent again when the destination is changed" in told["what_goes_where_note"]


@pytest.mark.parametrize("code", [us.IN_SOURCE, us.IN_RECORDINGS, us.NOT_PRIVATE, us.UNREADABLE])
def test_refused_settings_are_a_state_of_their_own(code):
    told = _told(_snap(settings=None, settings_problem=code, state=_state(key=None, test=None)))
    assert told["state"] == "settings_refused" and told["headline"] == text.FAILURES[code]["headline"]
    assert told["actions"] == ["enter_settings"] and told["line"]["shape"] == "attention"


def test_a_station_waiting_for_its_first_key_and_one_being_tested():
    told = _told(_snap(state=_state(key=None, test=None)))
    assert (told["state"], told["actions"]) == ("needs_key", ["enter_key"])
    assert told["setup"]["connection"] == {
        "sentence": "Cannot be tested without a key.",
        "passed_at": None,
        "testable": False,
    }
    rows = [
        {
            "id": "settings",
            "group": "reaching",
            "title": "Storage settings",
            "state": "passed",
            "word": "In place",
            "sentence": "",
            "steps": [],
        },
        {
            "id": "address",
            "group": "reaching",
            "title": "Storage address",
            "state": "running",
            "word": "Testing",
            "sentence": "",
            "steps": [],
        },
        {
            "id": "speed",
            "group": "writing",
            "title": "Speed",
            "state": "waiting",
            "word": "Not tested",
            "sentence": "",
            "steps": [],
        },
    ]
    told = _told(_snap(testing=rows))
    assert (told["state"], told["actions"], told["line"]["text"]) == (
        "testing",
        ["stop_test"],
        "Upload: testing the connection",
    )
    assert told["test"]["running"] and (told["test"]["checked"], told["test"]["of"], told["test"]["passed"]) == (
        1,
        3,
        None,
    )
    assert [len(group["checks"]) for group in told["test"]["groups"]] == [2, 1] and told["test"]["report"] == ""


def test_a_test_made_with_other_settings_or_another_key_does_not_count():
    # The revision is a text the settings file carries: a test made for another destination under the same
    # revision speaks for these settings as little as one made under another revision.
    elsewhere = replace(SAVED, bucket="another-bucket").destination_digest()
    for stale in (
        {**PASSED, "revision": "older"},
        {**PASSED, "key": "another"},
        {**PASSED, "destination": elsewhere},
    ):
        told = _told(_snap(state=_state(test=stale)))
        assert told["state"] == "needs_test" and told["test"]["current"] is False
        assert (
            told["setup"]["connection"]["sentence"]
            == "Not tested with these settings and this key. It last passed today at 12:00."
        )
    failed = {**PASSED, "passed": False, "kind": client.FORBIDDEN, "folder": us.FLAGGED, "writable": 1}
    told = _told(_snap(state=_state(test=failed)))
    assert told["state"] == "test_failed" and told["detail"].startswith(
        "It may write to the other folder. Every folder"
    )
    assert told["setup"]["connection"]["sentence"] == "Failed the test today at 12:00."


def test_the_queue_is_worded_by_what_it_is_doing():
    rows = [
        _row(
            "one",
            day=YESTERDAY,
            number=4,
            takes=38,
            takes_uploaded=22,
            bytes=4_000_000_000,
            bytes_uploaded=2_300_000_000,
        ),
        _row("two"),
        _row("open", number=2, ended=False, ended_at=None, takes=3, bytes=0, started_at=f"{TODAY}T10:55:00"),
    ]
    on = _state(auto=True)
    told = _told(_snap(rows, state=on, running="one"))
    assert told["state"] == "uploading" and told["headline"] == "Uploading yesterday's batch 4: 22 of 38 takes."
    assert told["detail"].startswith("1.7 GB to go, then today's batch 1. Recording can carry on")
    assert told["line"] == {"text": "Uploading: 22 of 38 takes", "shape": "active"}
    assert [row["word"] for row in told["batches"]] == ["Uploading", "Next", "Not yet"]
    assert told["batches"][0]["progress"] == "22 of 38 takes, 2.3 GB of 4.0 GB"
    assert told["batches"][2]["sentence"] == "Open since 10:55. It is uploaded when it ends."
    recording = _told(_snap(rows, state=on, running="one", recording=True))
    assert recording["state"] == "paused_recording" and recording["actions"] == []
    assert (
        recording["detail"] == "It carries on by itself when the take ends. Yesterday's batch 4 has 1.7 GB to go."
    )
    assert recording["batches"][0]["word"] == "Paused" and recording["batches"][2]["sentence"].endswith(
        "A take is being recorded."
    )
    for kind, cause in (
        (client.BUSY, "The storage is busy."),
        (client.UNREACHABLE, "The storage did not answer."),
    ):
        retry = _told(_snap(rows, state=on, running="one", retry={"kind": kind, "try": 2, "of": 5, "in_s": 40.2}))
        assert retry["state"] == "trying_again" and retry["headline"] == f"{cause} Trying again in 40 seconds."
        assert retry["detail"].startswith("This is try 2 of 5. The 22 takes already uploaded stay uploaded.")
    queued = _told(_snap(rows, state=on))
    assert (queued["state"], queued["line"]["text"]) == ("queued", "Upload: 2 batches waiting")
    waiting = _told(_snap(rows))
    assert waiting["headline"] == "2 batches are waiting to be uploaded: 53 takes, 5.6 GB."
    assert waiting["line"]["text"] == "Upload off: 2 batches waiting" and waiting["batches"][2][
        "sentence"
    ].endswith("once it has ended.")
    # Upload now was pressed and the worker has not begun: about to be sent, though the switch is off.
    pressed = _told(_snap(rows, requested=True))
    assert pressed["state"] == "queued" and pressed["auto"]["on"] is False
    # A run that was paused is taken up by Carry on, and the sentence says so: by a press, or by the switch.
    for carried in (
        _snap(rows, state=_state(paused=True), requested=True),
        _snap(rows, state=on | {"paused": True}),
    ):
        paused = _told(carried)
        assert paused["state"] == "paused" and paused["batches"][1]["word"] == "Paused"
        assert paused["detail"] == (
            "Nothing is sent until you press Carry on. 2 batches are waiting to be uploaded: 53 takes, 5.6 GB."
        )
    # With the switch off and nothing asked for, Carry on only lifts the pause, and that is what is said.
    lifted = _told(_snap([], state=_state(paused=True)))
    assert lifted["detail"] == "Nothing is sent. Upload automatically is off: press Carry on, then Upload now."
    # Pause is said from the moment it is pressed, also while the worker still lets go of what it was sending.
    letting_go = _told(_snap(rows, state=on | {"paused": True}, running="one"))
    assert letting_go["state"] == "paused" and letting_go["actions"] == ["resume"]
    # A stop that needs Retry now is said before a pause.
    both = _snap(rows, state=_state(paused=True), stopped={"kind": client.UNREACHABLE, "batch": "one", "tries": 5})
    assert _told(both)["state"] == "stopped"
    # A batch that vanished from the list while it was being sent is still worded.
    gone = _told(_snap(rows, state=on, running="gone"))
    assert gone["headline"] == "Uploading." and gone["line"]["text"] == "Uploading"


def test_waiting_for_an_earlier_request_is_a_state_of_its_own_and_not_an_upload_that_stands_still():
    rows = [_row("one", takes=2, bytes=120_000), _row("two", number=2)]
    for wanted in (
        _snap(rows, state=_state(auto=True), settling=True),
        _snap(rows, requested=True, settling=True),
    ):
        told = _told(wanted)
        assert told["state"] == "settling" and told["actions"] == ["pause"] and told["ready"] is True
        assert told["headline"] == "Waiting for the storage to answer an earlier request."
        assert told["detail"].endswith("There is nothing you need to press.")
        assert told["line"] == {"text": "Upload: waiting for the storage", "shape": "retry"}
    # Also while the worker still holds the batch of the run it is clearing up after.
    clearing = _told(_snap(rows, requested=True, settling=True, running="one"))
    assert clearing["state"] == "settling" and "Uploading" not in clearing["headline"]
    # With nothing wanted there is nothing held up: the station is as it is without it.
    assert _told(_snap(rows, settling=True))["state"] == "waiting"
    # A pause is said before it.
    assert _told(_snap(rows, state=_state(auto=True, paused=True), settling=True))["state"] == "paused"


def test_held_takes_are_never_up_to_date_and_are_said_beside_whatever_else_goes_on():
    done = _row("done", takes_uploaded=37, bytes_uploaded=3_900_000_000, never={"odd": 2})
    only_held = _row("held", number=2, counts={}, never={"odd": 1}, takes=0, bytes=0)
    told = _told(_snap([done, only_held]))
    assert told["state"] == "takes_held" and told["ready"] is True and told["actions"] == []
    assert told["headline"] == "3 takes are held: a file in them cannot be sent as it is."
    assert told["detail"] == text.TAKES_HELD_DETAIL and told["steps"] == list(text.TAKES_HELD_STEPS)
    assert told["line"] == {"text": "Upload needs attention: 3 takes held", "shape": "attention"}
    assert told["takes_held"] == {"batches": 2, "takes": 3} and told["notices"] == []
    assert "up to date" not in json.dumps(told).lower()
    # While other takes wait or are sent, the state is theirs: the held ones are said in the header and a notice.
    waiting = _row("waiting", number=3)
    for snap, line in (
        (_snap([done, waiting]), "Upload off: 1 batch waiting; 2 takes held"),
        (_snap([done, waiting], state=_state(auto=True)), "Upload: 1 batch waiting; 2 takes held"),
        (
            _snap([done, waiting], state=_state(auto=True), running="waiting"),
            "Uploading: 0 of 37 takes; 2 takes held",
        ),
        (_snap([done, waiting], state=_state(paused=True)), "Upload paused; 2 takes held"),
    ):
        both = _told(snap)
        assert both["state"] != "takes_held" and both["line"]["text"] == line
        (notice,) = both["notices"]
        assert notice["id"] == "takes_held" and notice["headline"].startswith("2 takes are held")
        assert notice["detail"].endswith(text.TAKES_HELD_WHAT_TO_DO)
        assert both["takes_held"] == {"batches": 1, "takes": 2} and both["waiting"]["takes"] == 37
    # A station that cannot upload for another reason says that reason in its header, and the notice beside it.
    no_key = _told(_snap([done], state=_state(key=None)))
    assert no_key["line"]["text"] == "Upload waiting: no access key"
    assert [notice["id"] for notice in no_key["notices"]] == ["takes_held"]
    # With none held nothing of this is said.
    plain = _told(_snap([_row("done", takes_uploaded=37, bytes_uploaded=1)]))
    assert plain["state"] == "up_to_date" and plain["takes_held"] == {"batches": 0, "takes": 0}


def test_a_record_that_could_not_be_read_is_said_in_a_notice():
    told = _told(_snap(state=_state(key=None, test=None), state_unreadable=True))
    assert [notice["id"] for notice in told["notices"]] == ["state_unreadable"]
    assert told["notices"][0] == {"id": "state_unreadable", **text.STATE_UNREADABLE_NOTICE}
    # The line about the key does not say there is none: that is what could not be read.
    assert told["setup"]["key"]["sentence"] == text.KEY_NOT_KNOWN
    # Where the settings' place is refused, that is the thing to put right, and it is the one thing said.
    refused = st.describe(_snap(settings=None, settings_problem=us.IN_SOURCE, state_unreadable=True), True)
    assert refused["state"] == "settings_refused" and refused["notices"] == []


def test_a_stop_says_where_it_stopped_and_what_to_check():
    rows = [_row("one", takes_uploaded=17, bytes_uploaded=1_000)]
    told = _told(_snap(rows, stopped={"kind": client.UNREACHABLE, "batch": "one", "tries": 5}))
    assert told["state"] == "stopped" and told["actions"] == ["upload_now"]
    assert told["detail"].startswith(
        "Today's batch 1 stopped at take 18 of 37, after 5 tries. The 17 takes already uploaded"
    )
    assert told["steps"][1] == "Press Test connection. It says which part does not answer."
    assert told["batches"][0]["word"] == "Stopped"
    local = _told(_snap(rows, stopped={"kind": "disk", "batch": None, "tries": 1}))
    assert local["detail"].startswith("What was uploaded is safe") and "recordings disk" in local["steps"][0]
    unknown = _told(_snap(rows, stopped={"kind": "something new", "batch": None, "tries": 1}))
    assert unknown["headline"] == "Uploading stopped until this is fixed: the storage could not be reached."


def test_batches_are_worded_by_what_became_of_them():
    done = _row("done", takes_uploaded=37, bytes_uploaded=3_900_000_000, uploaded_at=f"{TODAY}T11:53:00")
    earlier = _row(
        "earlier", day=YESTERDAY, takes_uploaded=37, bytes_uploaded=1, uploaded_at=f"{YESTERDAY}T17:35:00"
    )
    empty = _row("empty", counts={}, never={"discarded": 2}, takes=0, bytes=0)
    bare = _row("bare", counts={}, takes=0, bytes=0)
    unnamed = _row("unnamed", ended=False, started_at=None, day=None, number=None)
    unjudged = _row("unjudged", ended=None, started_at=None, day=None, number=None)
    let_go = _row("let go", ended=None, ended_at=None, started_at=f"{TODAY}T10:55:00", number=2)
    told = _told(_snap([done, earlier, empty, bare, unnamed, unjudged, let_go], older_uploaded=3))
    words = {row["id"]: (row["word"], row["sentence"]) for row in told["batches"]}
    # A batch that is not open here and not yet seen to have ended is said as that, and never as open.
    assert words["unjudged"] == ("Not yet", text.BATCH_JUST_ENDED)
    assert words["let go"] == ("Not yet", f"Started at 10:55. {text.BATCH_JUST_ENDED}")
    assert {row["id"]: row["open"] for row in told["batches"]} == {
        "done": False,
        "earlier": False,
        "empty": False,
        "bare": False,
        "unnamed": True,
        "unjudged": False,
        "let go": False,
    }
    assert "still open" not in _told(_snap([done, let_go]))["detail"]
    without_key = _told(_snap([let_go], state=_state(key=None)))
    assert without_key["batches"][0]["word"] == "Will wait"
    assert words["done"] == ("Uploaded at 11:53", "09:14 to 10:41. 35 kept and 2 flagged, 3.9 GB.")
    assert words["earlier"][0] == "Uploaded"
    assert words["empty"] == ("Nothing to upload", "09:14 to 10:41. 2 takes, none of them uploaded.")
    assert words["bare"] == ("Nothing to upload", "09:14 to 10:41. no takes.")
    assert words["unnamed"] == ("Not yet", "Open. It can be uploaded once it has ended.")
    assert (
        told["state"] == "up_to_date"
        and told["headline"] == "Every finished batch is uploaded."
        and told["older_uploaded"] == 3
    )
    three = _row(counts={"kept": 30, "flagged": 1, "quarantined": 2})
    assert "30 kept, 1 flagged and 2 quarantined" in _told(_snap([three]))["batches"][0]["sentence"]
    nothing = _told(_snap([]))
    assert (nothing["headline"], nothing["detail"], nothing["line"]["text"]) == (
        "Nothing is waiting to be uploaded.",
        "",
        "Upload up to date",
    )
    open_row = _row("open", ended=False, ended_at=None)
    assert (
        _told(_snap([open_row]))["detail"]
        == "Today's batch 1 is still open. It can be uploaded once it has ended."
    )
    assert _told(_snap([open_row], state=_state(auto=True)))["detail"].endswith("It is uploaded when it ends.")


def test_what_is_promised_for_the_open_batch_is_what_its_own_row_says_with_mock_capture():
    on = _state(auto=True)
    practice = _row("open", ended=False, ended_at=None, counts={}, never={"mock": 2}, takes=0, bytes=0)
    told = _told(_snap([practice], state=on, mock_capture=True))
    # Nothing is promised for a batch whose takes are all practice takes: the line and the row agree.
    assert told["detail"] == f"Today's batch 1 is still open. {text.MOCK_BATCH_OPEN}"
    assert told["batches"][0]["sentence"].endswith(text.MOCK_BATCH_OPEN) and "when it ends" not in told["detail"]
    # A batch with real takes in it is uploaded, and both say which of its takes are not.
    mixed = _row("open", ended=False, ended_at=None, counts={"kept": 3}, never={"mock": 2}, takes=3)
    for capture in (True, False):
        told = _told(_snap([mixed], state=on, mock_capture=capture))
        assert told["detail"] == (
            f"Today's batch 1 is still open. It is uploaded when it ends. {text.MOCK_TAKES_NEVER}"
        )
        assert told["batches"][0]["sentence"].endswith(f"It is uploaded when it ends. {text.MOCK_TAKES_NEVER}")
    # Real takes only, with the capture side on its mock now: the next takes are the ones that never go.
    real = _row("open", ended=False, ended_at=None, counts={"kept": 3}, takes=3)
    assert _told(_snap([real], mock_capture=True))["detail"].endswith(
        f"It can be uploaded once it has ended. {text.MOCK_TAKES_NEVER}"
    )
    assert text.MOCK_TAKES_NEVER not in json.dumps(_told(_snap([real])))


@pytest.mark.parametrize(
    ("why", "state", "said"),
    [
        ("forgotten", "key_forgotten", "Forgotten today at 12:00 by sam."),
        ("missing", "key_forgotten", "no longer in this computer's keychain"),
        ("run_out", "key_run_out", "Run out today at 12:00."),
        ("address_changed", "key_dropped", "a key is kept for the storage it was entered for"),
        ("restarted", "key_lost", "the station's services were restarted since"),
        ("replaced", "key_forgotten", "was not the one this station had recorded"),
        ("value_lost", "key_dropped", "a file that upload keeps beside its storage settings was lost"),
    ],
)
def test_a_station_without_its_key_says_why(why, state, said):
    open_row = _row("open", ended=False, ended_at=None)
    gone = {"why": why, "at": STAMP, "by": "sam"}
    told = _told(_snap([_row(), open_row], state=_state(key=None, key_gone=gone, auto=True)))
    assert told["state"] == state and said in told["setup"]["key"]["sentence"] and told["actions"] == ["enter_key"]
    assert told["auto"]["sentence"].startswith("On, and waiting for an access key.")
    assert [row["word"] for row in told["batches"]] == ["Waiting for a key", "Will wait"]
    assert told["batches"][1]["sentence"].endswith("When it ends it waits here for a key.")
    if why == "forgotten":
        assert "Today's batch 1 will wait on this station when it ends." in told["detail"]
        assert "will wait" not in _told(_snap([], state=_state(key=None, key_gone=gone)))["detail"]


def test_a_key_that_may_be_left_in_the_keychain_is_never_said_to_be_removed():
    # A station that has no record of a key at all, and a keychain that may hold one: never "none".
    unrecorded = _told(_snap([], state=_state(key=None, key_left=True)))
    assert unrecorded["state"] == "needs_key" and unrecorded["setup"]["key"]["sentence"] == text.KEY_UNRECORDED
    assert "None on this station" not in json.dumps(unrecorded)
    assert _told(_snap([], state=_state(key=None)))["setup"]["key"]["sentence"] == "None on this station."
    for why in ("forgotten", "run_out", "address_changed", "restarted", "missing", "replaced", "value_lost"):
        gone = {"why": why, "at": STAMP, "by": "sam"}
        left = _told(_snap([], state=_state(key=None, key_gone=gone, key_left=True)))
        # The line about the key and the state line say where it may still be, and the notice says what happens.
        assert left["setup"]["key"]["sentence"].endswith(text.KEY_LEFT)
        assert {"id": "key_left", **text.KEY_LEFT_NOTICE} in left["notices"]
        said = json.dumps([left["headline"], left["detail"], left["setup"]["key"]["sentence"]])
        assert "was removed from this" not in said
        gone_for_good = _told(_snap([], state=_state(key=None, key_gone=gone)))
        assert text.KEY_LEFT not in json.dumps(gone_for_good) and not gone_for_good["notices"]
    forgotten = {"why": "forgotten", "at": STAMP, "by": "sam"}
    told = _told(_snap([], state=_state(key=None, key_gone=forgotten, key_left=True)))
    assert told["detail"] == f"{text.KEY_LEFT} Enter a key to carry on."
    assert _told(_snap([], state=_state(key=None, key_gone=forgotten)))["detail"] == (
        "It was removed from this computer today at 12:00. Enter a key to carry on."
    )
    # A new key held in memory while the earlier one may be left: both notices, and the key's own line.
    replaced = _told(_snap(state=_state(key={**KEY, "where": "memory"}, key_left=True)))
    assert [notice["id"] for notice in replaced["notices"]] == ["memory", "key_left"]
    # The steps of a keychain that does not answer put unlocking it first, and say what Replace key then does.
    steps = text.failure("keychain")["steps"]
    assert steps[0].startswith("Unlock this computer's keychain") and steps[2].startswith("Only if the keychain")
    assert "taken out by itself as soon as the keychain can be reached" in steps[2]


def test_a_hold_is_worded_by_its_kind():
    hold = {"kind": client.KEY_UNKNOWN, "at": STAMP}
    told = _told(_snap(state=_state(hold=hold)))
    assert (told["state"], told["headline"]) == ("held", "The storage does not know this access key.")
    assert told["line"] == {"text": "Upload needs attention", "shape": "attention"}


def test_another_device_and_a_key_in_memory_are_said_in_notices():
    told = _told(_snap(), at_station=False)
    assert told["at_station"] is False and [notice["id"] for notice in told["notices"]] == ["remote"]
    assert told["setup"]["settings"]["sentence"].endswith("They are changed at the station computer.")
    assert told["setup"]["key"]["sentence"].startswith("In the station computer's keychain since today at 12:00")
    memory = _told(_snap(state=_state(key={**KEY, "where": "memory"})), at_station=False)
    assert [notice["id"] for notice in memory["notices"]] == ["remote", "memory"]
    assert memory["setup"]["key"]["sentence"].startswith("Held in memory since today at 12:00, entered by alex.")
    here = _told(_snap())
    assert here["setup"]["key"]["sentence"].endswith("Anyone using this computer's login can upload with it.")
    assert here["what_goes_where_note"].endswith(text.NO_ALIGNED_COPIES)
    with_aligned = replace(SAVED, aligned_folder="aligned/bench-a")
    assert st.describe(_snap(settings=with_aligned), True)["what_goes_where_note"] == text.WHAT_GOES_WHERE_NOTE


def test_the_switch_is_held_until_ready_and_then_only_away_from_the_station():
    not_ready = _told(_snap(state=_state(test=None)))
    assert not_ready["auto"]["held"] == text.TEST_HOLDS
    ready = _snap()
    assert _told(ready)["auto"]["held"] is None
    assert _told(ready, at_station=False)["auto"]["held"] == text.AUTO_AT_STATION
    odd = st.describe(ready, False, st.ODD_ADDRESS)
    assert odd["auto"]["held"] == text.NOT_A_LOOPBACK_ADDRESS and [notice["id"] for notice in odd["notices"]] == [
        "address"
    ]
    # Once on, nothing holds switching it off, wherever the page is open and whatever state upload is in.
    on = _state(auto=True)
    assert _told(_snap(state=on), at_station=False)["auto"]["held"] is None
    assert _told(_snap(state={**on, "key": None}), at_station=False)["auto"]["held"] is None


def test_what_saving_the_days_report_will_do_is_said_only_while_it_would_end_a_batch():
    open_row, ended_row = _row("open", ended=False), _row("ended")
    on = _state(auto=True)
    assert _told(_snap(rows=[ended_row, open_row], state=on))["end_of_day"] == text.END_OF_DAY_WILL_END
    # Nothing is ended with the switch off, with no batch open here, or while the station cannot upload.
    assert _told(_snap(rows=[ended_row, open_row]))["end_of_day"] is None
    assert _told(_snap(rows=[ended_row], state=on))["end_of_day"] is None
    assert _told(_snap(rows=[open_row], state={**on, "test": None}))["end_of_day"] is None
    assert st.unavailable(True)["end_of_day"] is None


def test_an_uploader_that_could_not_start_is_answered_with_every_field_the_page_reads():
    told = st.unavailable(True)
    assert set(told) == set(_told(_snap()))
    assert (told["state"], told["ready"], told["actions"], told["batches"]) == ("unavailable", False, [], [])
    assert (
        told["headline"] == text.COULD_NOT_START["headline"] and told["detail"] == text.COULD_NOT_START["detail"]
    )
    assert told["held"] == told["auto"]["held"] == text.REFUSALS["unavailable"]
    assert st.unavailable(False, st.ODD_ADDRESS)["notices"][0]["id"] == "address"
    assert st.unavailable(False)["notices"][0]["id"] == "remote"


def test_the_bound_on_what_is_held_in_memory_is_said_with_its_number():
    said = text.invalid_setting("parts_at_once", us.TOO_MUCH_AT_ONCE)
    assert said == (
        "The number of parts sent at once times the size of each part must not exceed 512 MB: that much is "
        "held in memory while a large file is sent."
    )
