# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The rectification routes: the credential on every one, and the listing, the preview and the save as the page
sends and reads them, over a small application that holds only these routes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap_web import rectification_routes
from egocap_web.rectification_service import STREAMS_UNREAD_NOTE, RectificationService
from egocap_web.streams_state import StreamsState, UnreadStreams
from tests.backend.test_rectification_service import (
    FISHEYE_SIZE,
    HEAD,
    HEAD_CHOICE,
    HEAD_FILE,
    SOURCE,
    Host,
    head_record,
    head_stream,
    image_of,
    install,
    launcher_applied,
    planners_refusal,
    streams,
    write_take,
)
from tests.recording.unit.calibration_rectify_helpers import smooth_image

TOKEN = "t" * 43
AUTH = {"X-Control-Token": TOKEN}
ROOT = "/api/calibration/rectification"
#: Every route, with the body a change sends.
ROUTES = [
    ("get", "", None),
    ("post", "/preview", {"role": "ego", **HEAD_CHOICE}),
    ("put", "/plan", {"cameras": {"ego": None}}),
]


def station(tmp_path: Path, state: StreamsState | None = None, ready: bool = True) -> tuple[TestClient, Host]:
    """A small application with only the rectification routes, over one station's stand-ins."""
    host = Host(tmp_path / "calibration")
    output = tmp_path / "recordings"
    output.mkdir(exist_ok=True)
    small = FastAPI()
    small.include_router(rectification_routes.router)
    if ready:
        small.state.calibration = host
        small.state.recording_context = SimpleNamespace(control_token=TOKEN)
        small.state.rectification = RectificationService(
            host=host, streams=state or StreamsState(), output_root=output
        )
    return TestClient(small), host


def call(client: TestClient, method: str, path: str, body, headers=None):
    arguments = {"headers": headers} if body is None else {"headers": headers, "json": body}
    return getattr(client, method)(f"{ROOT}{path}", **arguments)


@pytest.mark.parametrize(("method", "path", "body"), ROUTES)
def test_every_route_reads_included_needs_the_application_and_the_control_token(tmp_path, method, path, body):
    (tmp_path / "starting").mkdir()
    starting, _ = station(tmp_path / "starting", ready=False)
    before = call(starting, method, path, body, AUTH)
    assert (before.status_code, before.json()) == (503, {"detail": "calibration is not available yet"})
    client, host = station(tmp_path)
    for headers in (None, {"X-Control-Token": "wrong"}, {"X-Control-Token": TOKEN[:-1] + "x"}):
        refused = call(client, method, path, body, headers)
        assert (refused.status_code, refused.json()) == (403, {"detail": "control token rejected"})
        assert refused.headers["cache-control"] == "no-store"
    # Nothing was read or saved for a caller without the credential.
    assert host.refreshed == 0 and not host.directory.exists()


@pytest.mark.parametrize(("method", "path", "body"), ROUTES)
def test_an_application_built_without_the_tool_answers_that_it_is_not_available(tmp_path, method, path, body):
    client, _ = station(tmp_path)
    del client.app.state.rectification
    answer = call(client, method, path, body, AUTH)
    assert (answer.status_code, answer.json()) == (503, {"detail": "calibration is not available yet"})
    assert answer.headers["cache-control"] == "no-store"


def test_the_listing_the_preview_and_the_save_as_the_page_sends_and_reads_them(tmp_path):
    client, host = station(tmp_path, streams(head_stream()))
    install(host.directory, HEAD_FILE, head_record())
    write_take(tmp_path / "recordings" / "session_a" / "episode_0", HEAD, smooth_image(FISHEYE_SIZE))

    listing = client.get(ROOT, headers=AUTH)
    assert listing.status_code == 200 and listing.headers["cache-control"] == "no-store"
    body = listing.json()
    assert body["restart_needed"] is False and [row["role"] for row in body["cameras"]] == [
        "ego",
        "wrist_left",
        "wrist_right",
    ]
    # The plan file is sound, the launcher's report was read, and nothing needs a note.
    assert (body["plan_file_usable"], body["streams_reported"], body["notes"]) == (True, True, [])
    head = body["cameras"][0]
    assert head == {
        "role": "ego",
        "camera": HEAD,
        "intrinsics_file": HEAD_FILE,
        "installed": True,
        "model": "fisheye",
        "problems": [],
        "plan": None,
        "applied": None,
        "stream": {"source_size_wh": list(SOURCE), "divisor": 2, "published_size_wh": list(FISHEYE_SIZE)},
        "started_as": "ego",
        "restart_needed": False,
        "preview_source": "take",
        "plan_problem": None,
        "warnings": [],
    }

    preview = client.post(f"{ROOT}/preview", json={"role": "ego", **HEAD_CHOICE}, headers=AUTH)
    assert preview.status_code == 200 and preview.headers["cache-control"] == "no-store"
    shown = preview.json()
    assert (shown["source"], shown["received_size_wh"], shown["corrected_size_wh"]) == (
        "take",
        list(SOURCE),
        [960, 720],
    )
    assert image_of(shown["tiles"]["received"]).shape == (992, 1280, 3)
    assert image_of(shown["tiles"]["corrected"]).shape == (720, 960, 3)
    assert isinstance(shown["warnings"], list) and 0.0 <= shown["figures"]["outside_share"] <= 1.0
    assert len(shown["figures"]["principal_point"]) == 2 and len(shown["figures"]["K"]) == 3

    # Every role of the listing, as the page sends them: a plan for one, null for the rest.
    change = {"cameras": {"ego": {"enabled": True, **HEAD_CHOICE}, "wrist_left": None, "wrist_right": None}}
    saved = client.put(f"{ROOT}/plan", json=change, headers=AUTH)
    assert saved.status_code == 200 and saved.headers["cache-control"] == "no-store"
    # The reply is the listing, and says that what was saved waits for the capture stack's next start.
    assert saved.json()["restart_needed"] is True
    assert [row["restart_needed"] for row in saved.json()["cameras"]] == [True, False, False]
    assert saved.json()["cameras"][0]["plan"] == {"enabled": True, **HEAD_CHOICE}
    stored = json.loads((host.directory / "rectification" / "plan.json").read_text())
    assert stored == {"version": 1, "cameras": {"ego": {"enabled": True, **HEAD_CHOICE}}}
    assert client.get(ROOT, headers=AUTH).json() == saved.json()


@pytest.mark.parametrize("switch", [None, "0", "1"])
def test_the_one_frame_preview_on_a_recorded_take_does_not_ask_the_recordings_browsers_switch(
    tmp_path, monkeypatch, switch
):
    # The take screens are held to that switch; the preview that was here before them is as it was.
    if switch is None:
        monkeypatch.delenv("EGOCAP_RECORDINGS_ENABLED", raising=False)
    else:
        monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", switch)
    client, host = station(tmp_path, streams(head_stream()))
    install(host.directory, HEAD_FILE, head_record())
    write_take(tmp_path / "recordings" / "session_a" / "episode_0", HEAD, smooth_image(FISHEYE_SIZE))
    assert client.get(ROOT, headers=AUTH).json()["cameras"][0]["preview_source"] == "take"
    preview = client.post(f"{ROOT}/preview", json={"role": "ego", **HEAD_CHOICE}, headers=AUTH)
    assert preview.status_code == 200 and preview.json()["source"] == "take"
    assert image_of(preview.json()["tiles"]["received"]).shape == (992, 1280, 3)


def test_a_run_that_applies_what_is_saved_says_so_and_asks_for_no_restart(tmp_path):
    applied = launcher_applied(head_record(), SOURCE, HEAD_CHOICE)
    client, host = station(tmp_path, streams(head_stream(applied)))
    install(host.directory, HEAD_FILE, head_record())
    change = {"cameras": {"ego": {"enabled": True, **HEAD_CHOICE}}}
    saved = client.put(f"{ROOT}/plan", json=change, headers=AUTH).json()
    assert saved["restart_needed"] is False
    assert saved["cameras"][0]["applied"]["plan_matches"] is True
    assert saved["cameras"][0]["applied"]["calibration_matches"] is True
    # The applied view was fitted from a balance, which the page is told as the plan entry tells it.
    assert (saved["cameras"][0]["applied"]["explicit_K"], saved["cameras"][0]["applied"]["K"]) == (False, None)
    # Another balance is saved at once and applied only by the next start.
    change["cameras"]["ego"]["balance"] = 0.1
    again = client.put(f"{ROOT}/plan", json=change, headers=AUTH).json()
    assert again["restart_needed"] is True and again["cameras"][0]["applied"]["plan_matches"] is False


def test_a_run_whose_report_could_not_be_read_says_so_and_does_not_pass_for_one_that_corrects_nothing(tmp_path):
    client, host = station(tmp_path, UnreadStreams(path=tmp_path / "streams_state.json"))
    install(host.directory, HEAD_FILE, head_record())
    change = {"cameras": {"ego": {"enabled": True, **HEAD_CHOICE}}}
    # A choice can still be saved for the next start: the plan file is the station's, whatever this run is.
    saved = client.put(f"{ROOT}/plan", json=change, headers=AUTH).json()
    assert (saved["streams_reported"], saved["restart_needed"], saved["notes"]) == (
        False,
        False,
        [STREAMS_UNREAD_NOTE],
    )
    assert saved["cameras"][0]["plan"] == {"enabled": True, **HEAD_CHOICE}
    assert (saved["cameras"][0]["stream"], saved["cameras"][0]["applied"]) == (None, None)


def test_a_saved_choice_the_planner_refuses_reaches_the_page_beside_its_card(tmp_path):
    client, host = station(tmp_path, streams(head_stream()))
    install(host.directory, HEAD_FILE, head_record())
    wide = {"enabled": True, **HEAD_CHOICE, "balance": 1.0}
    install(host.directory / "rectification", "plan.json", {"version": 1, "cameras": {"ego": wide}})
    head = client.get(ROOT, headers=AUTH).json()["cameras"][0]
    assert head["plan_problem"] == planners_refusal(head_record(), SOURCE, wide)
    assert (head["problems"], head["restart_needed"], head["plan"]) == ([], False, wide)


def test_refusals_carry_the_operators_sentence_and_a_refused_save_the_role_it_is_about(tmp_path):
    client, host = station(tmp_path, streams(head_stream()))
    install(host.directory, HEAD_FILE, head_record())
    write_take(tmp_path / "recordings" / "session_a" / "episode_0", HEAD, smooth_image(FISHEYE_SIZE))
    wide = {"enabled": True, **HEAD_CHOICE, "balance": 1.0}
    # The planner's own sentence, whatever its words: the routes pass it on whole.
    no_source = planners_refusal(head_record(), SOURCE, wide)
    refused = client.put(f"{ROOT}/plan", json={"cameras": {"ego": wide}}, headers=AUTH)
    assert (refused.status_code, refused.json()) == (409, {"detail": no_source, "role": "ego"})
    assert refused.headers["cache-control"] == "no-store"
    assert not (host.directory / "rectification").exists()
    preview = client.post(f"{ROOT}/preview", json={"role": "ego", **HEAD_CHOICE, "balance": 1.0}, headers=AUTH)
    assert (preview.status_code, preview.json()) == (409, {"detail": no_source})
    unknown = client.post(f"{ROOT}/preview", json={"role": "chest", **HEAD_CHOICE}, headers=AUTH)
    assert (unknown.status_code, unknown.json()) == (
        400,
        {"detail": "role must be one of ego, wrist_left, wrist_right"},
    )
    malformed = client.put(f"{ROOT}/plan", json={"cameras": None}, headers=AUTH)
    assert (malformed.status_code, malformed.json()) == (
        400,
        {"detail": "cameras must be an object of camera role to its choice or null"},
    )


def test_a_change_with_a_body_too_large_or_not_an_object_is_refused_before_it_is_read(tmp_path):
    client, host = station(tmp_path)
    huge = client.put(f"{ROOT}/plan", json={"cameras": {}, "padding": "x" * (300 * 1024)}, headers=AUTH)
    assert (huge.status_code, huge.json()) == (413, {"detail": "request body is too large"})
    listed = client.post(f"{ROOT}/preview", json=[{"role": "ego"}], headers=AUTH)
    assert (listed.status_code, listed.json()) == (400, {"detail": "body must be an object"})
    # Brackets nested deeper than the parser follows are a malformed body like any other.
    nested = client.put(
        f"{ROOT}/plan", content=b"[" * 100_000, headers={**AUTH, "content-type": "application/json"}
    )
    assert (nested.status_code, nested.json()) == (400, {"detail": "body must be JSON"})
    # The older way of sending the credential, in the body, still admits a change.
    legacy = client.put(f"{ROOT}/plan", json={"cameras": {}, "control_token": TOKEN})
    assert legacy.status_code == 200 and host.refreshed == 2
