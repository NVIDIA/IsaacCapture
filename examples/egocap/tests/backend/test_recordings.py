# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The recordings PoC endpoints: the opt-in gate, path-traversal rejection,
listing/download behavior, and the real app's page-serving mount."""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from egocap_web import app as app_module
from egocap_web import recordings as recordings_module

TOKEN = "t" * 43


def _reload(monkeypatch, *, enabled: bool) -> object:
    """Re-imports recordings.py with the given env so its module-level
    ``if enabled():`` route registration (and ``_FRONTEND_DIST`` mount) is
    re-evaluated -- the routes only exist on the module at import time, so a
    live env var change alone wouldn't affect an already-imported module."""
    monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", "1" if enabled else "0")
    importlib.reload(recordings_module)
    return recordings_module


def _client(monkeypatch, *, enabled: bool, root: Path | None = None) -> TestClient:
    """``root``, when given, is set directly on the returned app's own
    ``state.recording_output_root`` -- the same attribute the real app's
    lifespan sets once at startup (see ``_recording_output_root`` in
    recordings.py)."""
    module = _reload(monkeypatch, enabled=enabled)
    small = FastAPI()
    small.include_router(module.router)
    if root is not None:
        small.state.recording_output_root = root
    small.state.recording_context = SimpleNamespace(control_token=TOKEN)
    # Every request of these tests presents the control token unless a test builds its own client.
    return TestClient(small, headers={"X-Control-Token": TOKEN})


@pytest.fixture(autouse=True)
def _restore_module_state(monkeypatch):
    # Every test reloads egocap_web.recordings with its own env; always leave
    # it reloaded back to its real default (disabled, since that's what a
    # plain `import egocap_web.app` elsewhere in the suite expects) afterward.
    yield
    monkeypatch.delenv("EGOCAP_RECORDINGS_ENABLED", raising=False)
    importlib.reload(recordings_module)


def test_disabled_by_default_the_feature_has_no_routes_at_all(monkeypatch, tmp_path):
    client = _client(monkeypatch, enabled=False, root=tmp_path)
    assert client.get("/recordings/api/list").status_code == 404
    assert client.get("/recordings/files/anything").status_code == 404
    assert client.get("/recordings/").status_code == 404


def test_enabled_the_feature_is_reachable(monkeypatch, tmp_path):
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    assert client.get("/recordings/api/list").status_code == 200


def test_missing_root_is_an_empty_listing_not_an_error(monkeypatch, tmp_path):
    client = _client(monkeypatch, enabled=True, root=tmp_path / "does-not-exist")
    response = client.get("/recordings/api/list")
    assert response.status_code == 200
    assert response.json() == {"path": "", "entries": []}


def test_missing_subpath_is_404(monkeypatch, tmp_path):
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    assert client.get("/recordings/api/list/nope").status_code == 404


def test_listing_shape_dirs_first_ordering_and_no_store_header(monkeypatch, tmp_path):
    (tmp_path / "b_file.mp4").write_bytes(b"x")
    (tmp_path / "a_dir").mkdir()
    (tmp_path / "a_dir" / "inner.mp4").write_bytes(b"y")
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    response = client.get("/recordings/api/list")
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["path"] == ""
    names = [e["name"] for e in body["entries"]]
    assert names == ["a_dir", "b_file.mp4"]  # dirs first, then alphabetical
    dir_entry, file_entry = body["entries"]
    assert dir_entry["is_dir"] is True and dir_entry["size"] is None
    assert file_entry["is_dir"] is False and file_entry["size"] == 1


def test_a_file_with_a_name_that_is_not_valid_utf8_does_not_break_the_listing(monkeypatch, tmp_path):
    (tmp_path / "ok.mp4").write_bytes(b"x")
    original_iterdir = Path.iterdir

    # macOS refuses these filenames on disk; the directory entry still exercises the filter.
    def entries(path):
        found = list(original_iterdir(path))
        return iter([*found, path / "bad\udcff.mp4"] if path == tmp_path else found)

    monkeypatch.setattr(Path, "iterdir", entries)
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    response = client.get("/recordings/api/list")
    assert response.status_code == 200
    assert [e["name"] for e in response.json()["entries"]] == ["ok.mp4"]


def test_a_folder_that_goes_away_while_it_is_listed_is_not_found_and_an_entry_that_does_is_left_out(
    monkeypatch, tmp_path
):
    (tmp_path / "kept.mp4").write_bytes(b"x")
    (tmp_path / "going.mp4").write_bytes(b"y")
    module = _reload(monkeypatch, enabled=True)
    original_stat, original_iterdir = Path.stat, Path.iterdir

    def stat(path, **options):
        if path.name == "going.mp4":
            raise FileNotFoundError(path)
        return original_stat(path, **options)

    monkeypatch.setattr(Path, "stat", stat)
    listing = module.directory_listing(tmp_path.resolve(), "")
    assert [entry["name"] for entry in listing["entries"]] == ["kept.mp4"]

    def iterdir(path):
        raise PermissionError(path)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    assert module.directory_listing(tmp_path.resolve(), "") is None
    monkeypatch.setattr(Path, "iterdir", original_iterdir)
    # A request with the token in its header is admitted as the routes admit one, without the page's cookie.
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(recording_context=SimpleNamespace(control_token=TOKEN))),
        headers={"x-control-token": TOKEN},
        cookies={module.SESSION_COOKIE: "anything"},
    )
    assert module.header_refusal(request) is None
    request.headers = {}
    assert module.header_refusal(request).status_code == 401


@pytest.mark.parametrize(("switch", "on"), [(None, False), ("", False), ("0", False), ("1", True), ("True", True)])
def test_why_recordings_may_not_be_browsed_is_one_sentence_that_follows_the_switch(monkeypatch, switch, on):
    if switch is None:
        monkeypatch.delenv("EGOCAP_RECORDINGS_ENABLED", raising=False)
    else:
        monkeypatch.setenv("EGOCAP_RECORDINGS_ENABLED", switch)
    module = importlib.reload(recordings_module)
    assert module.enabled() is on
    # The sentence names the setting and who changes it, and no place on disk.
    assert module.browsing_refusal() == (None if on else module.BROWSING_OFF)
    assert "EGOCAP_RECORDINGS_ENABLED=1" in module.BROWSING_OFF and "/" not in module.BROWSING_OFF


def test_the_requested_path_itself_being_hidden_404s_the_listing(monkeypatch, tmp_path):
    (tmp_path / "session").mkdir()
    (tmp_path / "session" / ".recording").mkdir()
    (tmp_path / "session" / ".recording" / "session.lock").write_bytes(b"x")
    (tmp_path / "session" / "episode_3.pending").mkdir()
    (tmp_path / "session" / "episode_3.pending" / "cam.mp4").write_bytes(b"x")
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    # Listing a hidden directory directly must 404, not list its contents --
    # the entries are hidden from the parent listing precisely because
    # they're not meant to be browsed at all, not just unlisted.
    assert client.get("/recordings/api/list/session/.recording").status_code == 404
    assert client.get("/recordings/api/list/session/episode_3.pending").status_code == 404


def test_hidden_entries_are_excluded_from_listings_and_downloads(monkeypatch, tmp_path):
    (tmp_path / ".recording").mkdir()
    (tmp_path / ".recording" / "session.lock").write_bytes(b"x")
    (tmp_path / "episode_0.pending").mkdir()
    (tmp_path / "episode_0.pending" / "cam.mp4").write_bytes(b"x")
    (tmp_path / "episode_0").mkdir()
    (tmp_path / "episode_0" / "cam.mp4").write_bytes(b"done")
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    names = [e["name"] for e in client.get("/recordings/api/list").json()["entries"]]
    assert names == ["episode_0"]  # .recording and episode_0.pending both hidden
    assert client.get("/recordings/files/.recording/session.lock").status_code == 404
    assert client.get("/recordings/files/episode_0.pending/cam.mp4").status_code == 404
    assert client.get("/recordings/files/episode_0/cam.mp4").status_code == 200


@pytest.mark.parametrize("name", ["errors.jsonl", "ERRORS.JSONL"])
def test_a_sessions_failure_log_is_neither_listed_nor_downloaded(monkeypatch, tmp_path, name):
    session = tmp_path / "session_a"
    (session / "episode_0").mkdir(parents=True)
    (session / name).write_text('{"episode_id": 1, "reasons": ["camera rate"]}\n')
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    listed = client.get("/recordings/api/list", params={"path": "session_a"}).json()["entries"]
    assert [entry["name"] for entry in listed] == ["episode_0"]
    assert client.get(f"/recordings/files/session_a/{name}").status_code == 404
    assert recordings_module._hidden(name) and not recordings_module._hidden("errors.json")


def test_path_traversal_is_rejected_on_both_routes(monkeypatch, tmp_path):
    # Real siblings of the root, not a nonexistent path like /etc/passwd --
    # a nonexistent target passes these assertions even with the
    # containment check deleted, because every failure mode (missing
    # subpath, not-a-file) already 404s on its own. These must only pass
    # because _resolve actually rejects the target.
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.txt"
    outside_file.write_text("nope")
    root = tmp_path / "root"
    root.mkdir()
    client = _client(monkeypatch, enabled=True, root=root)

    assert client.get("/recordings/api/list/..%2Foutside").status_code == 404
    assert client.get(f"/recordings/api/list/{outside_dir}").status_code == 404  # absolute path
    assert client.get("/recordings/files/..%2Foutside%2Fsecret.txt").status_code == 404
    assert client.get(f"/recordings/files/{outside_file}").status_code == 404  # absolute path


def test_a_symlink_escaping_the_root_is_rejected(monkeypatch, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("nope")
    root = tmp_path / "root"
    root.mkdir()
    (root / "escape").symlink_to(outside)
    client = _client(monkeypatch, enabled=True, root=root)
    assert client.get("/recordings/api/list/escape").status_code == 404
    assert client.get("/recordings/files/escape/secret.txt").status_code == 404


def test_a_successful_download(monkeypatch, tmp_path):
    (tmp_path / "episode_0").mkdir()
    (tmp_path / "episode_0" / "cam.mp4").write_bytes(b"video-bytes")
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    response = client.get("/recordings/files/episode_0/cam.mp4")
    assert response.status_code == 200
    assert response.content == b"video-bytes"
    assert "attachment" in response.headers["content-disposition"]
    # Admitted by a credential, so no cache may keep it for a request that has none.
    assert response.headers["cache-control"] == "no-store"


def test_recording_output_root_uses_app_state_when_set(monkeypatch, tmp_path):
    # app.state.recording_output_root is what the real app sets once at startup (see
    # app.py's lifespan); recordings.py's standalone router reads that same attribute
    # back -- proven through actual listing behavior, not just a direct attribute read.
    app_state_root = tmp_path / "from_app_state"
    app_state_root.mkdir()
    (app_state_root / "episode_5").mkdir()
    client = _client(monkeypatch, enabled=True, root=app_state_root)
    response = client.get("/recordings/api/list")
    assert response.status_code == 200
    assert {e["name"] for e in response.json()["entries"]} == {"episode_5"}


def test_the_real_application_serves_the_recordings_page_despite_the_router_mount(
    monkeypatch, unused_tcp_port, built_recordings_frontend_dist
):
    # built_recordings_frontend_dist runs the real `npm ci && npm run build`
    # for recordings_frontend/ into its real (gitignored) dist/ *before* the
    # reloads below -- recordings.py's `if _FRONTEND_DIST.is_dir():` route
    # registration happens at import/reload time, so the build has to land
    # first, not just before the app is used.
    recordings_dist = built_recordings_frontend_dist

    monkeypatch.setenv("EGOCAP_CAPTURE_SERVER_URL", f"ws://127.0.0.1:{unused_tcp_port}")  # nothing listens there
    _reload(monkeypatch, enabled=True)
    importlib.reload(app_module)
    try:
        with TestClient(app_module.app) as client:
            index = client.get("/recordings/")
            assert index.status_code == 200
            assert "text/html" in index.headers["content-type"]
            # Byte-for-byte, not just "some page came back" -- proves the
            # server delivered the actual built file, not a cached/stale one.
            assert index.content == (recordings_dist / "index.html").read_bytes()

            redirect = client.get("/recordings", follow_redirects=False)
            assert redirect.status_code == 307
            assert redirect.headers["location"] == "/recordings/"

            # A real asset the built page actually references, not just the
            # shell -- proves the frontend's `base: "/recordings/"` config
            # and this backend's mount prefix agree, not just that *some*
            # file under dist/ happens to be reachable.
            script_paths = re.findall(r'src="(/recordings/assets/[^"]+\.js)"', index.text)
            assert script_paths, "index.html referenced no /recordings/assets/*.js script"
            asset = client.get(script_paths[0])
            assert asset.status_code == 200
            asset_file = recordings_dist / script_paths[0].removeprefix("/recordings/")
            assert asset.content == asset_file.read_bytes()

            assert client.get("/recordings/assets/nonexistent.js").status_code == 404
    finally:
        # Leave both modules reloaded back to the disabled-by-default state
        # other test files importing them expect.
        monkeypatch.delenv("EGOCAP_RECORDINGS_ENABLED", raising=False)
        importlib.reload(recordings_module)
        importlib.reload(app_module)


def test_default_settings_and_imported_catalogs_are_hidden_from_the_recordings_browser(monkeypatch, tmp_path):
    from egocap_web.operator_settings import OperatorSettings, OperatorSettingsStore, operator_settings_path
    from egocap_web.task_files import import_task_file

    monkeypatch.delenv("EGOCAP_OPERATOR_SETTINGS_FILE", raising=False)
    store = OperatorSettingsStore(operator_settings_path(tmp_path))
    store.save(OperatorSettings(camera_type="sensing_gmsl"))
    import_task_file(store.path.parent / "taskfiles", "Tasks.csv", b"Task Name,Task Description\nfold,Fold\n")
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    assert client.get("/recordings/api/list").json()["entries"] == []
    assert client.get("/recordings/api/list", params={"path": ".egocap"}).status_code == 404
    for path in (".egocap/operator_settings.json", ".egocap/taskfiles/Tasks.csv"):
        assert client.get(f"/recordings/files/{path}").status_code == 404


# --- authentication and origin --------------------------------------------------------------------------------


def _anonymous(monkeypatch, root: Path) -> TestClient:
    """A client that presents nothing by default, as a browser that has not signed in."""
    client = _client(monkeypatch, enabled=True, root=root)
    return TestClient(client.app)


def test_nothing_is_listed_or_downloaded_without_the_control_token(monkeypatch, tmp_path):
    (tmp_path / "take.mp4").write_bytes(b"video")
    client = _anonymous(monkeypatch, tmp_path)
    for path in ("/recordings/api/list", "/recordings/files/take.mp4"):
        refused = client.get(path)
        assert (refused.status_code, refused.json()["detail"]) == (
            401,
            "enter the control token to browse recordings",
        )
        assert refused.headers["cache-control"] == "no-store"
        assert client.get(path, headers={"X-Control-Token": "wrong"}).status_code == 401
        assert client.get(path, headers={"X-Control-Token": TOKEN}).status_code == 200


def test_signing_in_gives_a_same_site_cookie_that_download_links_carry(monkeypatch, tmp_path):
    (tmp_path / "take.mp4").write_bytes(b"video")
    client = _anonymous(monkeypatch, tmp_path)
    assert client.post("/recordings/api/session").status_code == 401
    assert client.post("/recordings/api/session", headers={"X-Control-Token": "wrong"}).status_code == 401
    signed_in = client.post("/recordings/api/session", headers={"X-Control-Token": TOKEN})
    assert signed_in.status_code == 204
    cookie = signed_in.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie and "Path=/recordings" in cookie
    assert "Secure" not in cookie  # this test speaks plain HTTP; over HTTPS the cookie is marked secure
    assert TOKEN not in cookie  # the cookie proves the token was presented without being it
    assert client.get("/recordings/api/list").status_code == 200
    assert client.get("/recordings/files/take.mp4").content == b"video"


def test_the_cookie_is_marked_secure_over_https(monkeypatch, tmp_path):
    client = TestClient(_client(monkeypatch, enabled=True, root=tmp_path).app, base_url="https://station.example")
    cookie = client.post("/recordings/api/session", headers={"X-Control-Token": TOKEN}).headers["set-cookie"]
    assert "Secure" in cookie


@pytest.mark.parametrize("cookie", [b"forged", b"\xe9", b""])
def test_a_cookie_that_was_not_issued_by_this_run_is_refused(monkeypatch, tmp_path, cookie):
    client = _anonymous(monkeypatch, tmp_path)
    # Sent as raw bytes: a browser can be made to send a cookie that is not even ASCII.
    headers = {"Cookie": b"egocap_recordings=" + cookie}
    assert client.get("/recordings/api/list", headers=headers).status_code == 401
    # A cookie is never enough to sign in again: that takes the token itself.
    assert client.post("/recordings/api/session", headers=headers).status_code == 401


def test_a_request_from_another_site_is_refused_even_with_the_token(monkeypatch, tmp_path):
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    for headers in (
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
        {"Origin": "https://elsewhere.example"},
        {"Origin": "null"},
    ):
        refused = client.get("/recordings/api/list", headers=headers)
        assert (refused.status_code, refused.json()["detail"]) == (403, "origin not allowed"), headers
    for headers in (
        {"Sec-Fetch-Site": "same-origin", "Origin": "http://testserver"},
        {"Sec-Fetch-Site": "none"},
        {},
    ):
        assert client.get("/recordings/api/list", headers=headers).status_code == 200, headers


def test_the_origin_rule_follows_the_configured_origins_and_trusted_hosts(monkeypatch, tmp_path):
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    monkeypatch.setenv("EGOCAP_ALLOWED_ORIGINS", "https://console.example")
    assert client.get("/recordings/api/list", headers={"Origin": "https://console.example"}).status_code == 200
    # With trusted hostnames pinned, the backend's own origin counts only when it was reached by one of them.
    monkeypatch.setenv("EGOCAP_TRUSTED_HOSTNAMES", "station.local")
    assert client.get("/recordings/api/list", headers={"Origin": "http://testserver"}).status_code == 403
    monkeypatch.setenv("EGOCAP_TRUSTED_HOSTNAMES", "testserver")
    assert client.get("/recordings/api/list", headers={"Origin": "http://testserver"}).status_code == 200


def test_the_routes_refuse_everything_until_the_application_has_a_token(monkeypatch, tmp_path):
    module = _reload(monkeypatch, enabled=True)
    bare = FastAPI()
    bare.include_router(module.router)
    client = TestClient(bare, headers={"X-Control-Token": TOKEN})
    for response in (
        client.get("/recordings/api/list"),
        client.get("/recordings/files/take.mp4"),
        client.post("/recordings/api/session"),
    ):
        assert (response.status_code, response.json()["detail"]) == (503, "recordings are not available yet")


@pytest.mark.parametrize("name", ["episode_1.pending", "EPISODE_1.PENDING", "episode_1.Pending", ".recording"])
def test_a_take_being_written_is_hidden_however_its_name_is_cased(name):
    # On a disk that ignores case another spelling names the same folder, and its growing files with it.
    assert recordings_module._hidden(name)


@pytest.mark.parametrize("name", ["episode_1", "session_a", "pending", "notes.pending.txt"])
def test_a_finished_take_and_an_ordinary_name_are_not_hidden(name):
    assert not recordings_module._hidden(name)


# --- whether a take's video holds the corrected picture ----------------------------------------------------------

HEAD, LEFT, RIGHT = "head_camera", "left_wrist_camera", "right_wrist_camera"


def _take(session: Path, index: int = 0, cameras: tuple[str, ...] = (HEAD, LEFT, RIGHT)) -> Path:
    """A finished take with a video for each camera, in a session folder that carries the recorder's mark."""
    (session / ".recording").mkdir(parents=True, exist_ok=True)
    episode = session / f"episode_{index}"
    episode.mkdir()
    for camera in cameras:
        (episode / f"{camera}.mp4").write_bytes(b"video")
    (episode / "zarr.json").write_text("{}")
    return episode


def _record(holder: Path, cameras: dict) -> None:
    (holder / "rectification.json").write_text(json.dumps({"version": 1, "cameras": cameras}))


def _entries(client: TestClient, path: str) -> dict[str, dict]:
    return {entry["name"]: entry for entry in client.get(f"/recordings/api/list/{path}").json()["entries"]}


def test_a_take_row_says_of_each_camera_whether_it_was_recorded_corrected(monkeypatch, tmp_path):
    session = tmp_path / "studio" / "session_a"
    _take(session)
    _take(session, 1, cameras=(HEAD,))
    # The run corrected the head and the right wrist camera, and published the left wrist camera as received.
    _record(session, {HEAD: {"rectified": True, "image_size_wh": [640, 480]}, RIGHT: {"source_model": "fisheye"}})
    entries = _entries(_client(monkeypatch, enabled=True, root=tmp_path), "studio/session_a")
    assert entries["episode_0"]["cameras"] == [
        {"name": HEAD, "recorded": "corrected"},
        {"name": LEFT, "recorded": "as_received"},
        {"name": RIGHT, "recorded": "corrected"},
    ]
    assert entries["episode_1"]["cameras"] == [{"name": HEAD, "recorded": "corrected"}]
    # The session's record is a file like any other, and says nothing of itself.
    assert "cameras" not in entries["rectification.json"] and "recorded" not in entries["rectification.json"]


def test_a_take_without_a_record_in_its_session_was_recorded_as_received(monkeypatch, tmp_path):
    _take(tmp_path / "session_a", cameras=(HEAD, LEFT))
    entries = _entries(_client(monkeypatch, enabled=True, root=tmp_path), "session_a")
    assert entries["episode_0"]["cameras"] == [
        {"name": HEAD, "recorded": "as_received"},
        {"name": LEFT, "recorded": "as_received"},
    ]


def test_inside_a_take_each_cameras_video_says_how_it_was_recorded(monkeypatch, tmp_path):
    session = tmp_path / "session_a"
    _take(session, cameras=(HEAD, LEFT))
    _record(session, {HEAD: {"rectified": True}})
    entries = _entries(_client(monkeypatch, enabled=True, root=tmp_path), "session_a/episode_0")
    assert entries[f"{HEAD}.mp4"]["recorded"] == "corrected"
    assert entries[f"{LEFT}.mp4"]["recorded"] == "as_received"
    # Only a camera's video is marked, and only inside a take.
    assert "recorded" not in entries["zarr.json"]
    (session / "notes.mp4").write_bytes(b"x")
    assert "recorded" not in _entries(_client(monkeypatch, enabled=True, root=tmp_path), "session_a")["notes.mp4"]


def test_an_offline_corrected_copy_is_marked_by_the_record_it_keeps_inside_the_take(monkeypatch, tmp_path):
    copies = tmp_path / "session_a_rectified"
    copies.mkdir()
    episode = copies / "episode_0"
    episode.mkdir()
    for camera in (HEAD, LEFT):
        (episode / f"{camera}.mp4").write_bytes(b"video")
    left_alone = {"rectified": False, "reason": "no camera role was given for this video"}
    _record(episode, {HEAD: {"rectified": True}, LEFT: left_alone})
    entries = _entries(_client(monkeypatch, enabled=True, root=tmp_path), "session_a_rectified")
    assert entries["episode_0"]["cameras"] == [
        {"name": HEAD, "recorded": "corrected"},
        {"name": LEFT, "recorded": "as_received"},
    ]


@pytest.mark.parametrize("content", ["{not json", "[]", '{"version": 1}', '{"cameras": ["head_camera"]}'])
def test_a_record_that_cannot_be_read_is_unknown_and_never_as_received_or_corrected(
    monkeypatch, tmp_path, content
):
    session = tmp_path / "session_a"
    _take(session, cameras=(HEAD,))
    (session / "rectification.json").write_text(content)
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    assert _entries(client, "session_a")["episode_0"]["cameras"] == [{"name": HEAD, "recorded": "unknown"}]
    assert _entries(client, "session_a/episode_0")[f"{HEAD}.mp4"]["recorded"] == "unknown"


def test_a_take_that_is_not_in_a_recorded_session_or_lost_its_record_is_unknown(monkeypatch, tmp_path):
    # A folder named like a take, with no session of a recorder around it and no record: it has left its session.
    loose = tmp_path / "copied" / "episode_0"
    loose.mkdir(parents=True)
    (loose / f"{HEAD}.mp4").write_bytes(b"video")
    client = _client(monkeypatch, enabled=True, root=tmp_path)
    assert _entries(client, "copied")["episode_0"]["cameras"] == [{"name": HEAD, "recorded": "unknown"}]
    # A session that holds the lens file only a corrected run leaves, and no record of the run.
    session = tmp_path / "session_a"
    _take(session, cameras=(HEAD,))
    (session / "head_camera_lens_intrinsics.json").write_text("{}")
    assert _entries(client, "session_a")["episode_0"]["cameras"] == [{"name": HEAD, "recorded": "unknown"}]


def test_a_take_that_is_a_link_is_not_looked_through_and_one_that_cannot_be_listed_has_no_camera(
    monkeypatch, tmp_path
):
    elsewhere = tmp_path / "elsewhere"
    _take(elsewhere / "session_b", cameras=(HEAD,))
    root = tmp_path / "root"
    session = root / "session_a"
    _take(session, cameras=(HEAD,))
    (session / "episode_1").symlink_to(elsewhere / "session_b" / "episode_0")
    module = _reload(monkeypatch, enabled=True)
    entries = {
        entry["name"]: entry for entry in module.directory_listing(root, "session_a", recorded=True)["entries"]
    }
    assert "cameras" in entries["episode_0"] and "cameras" not in entries["episode_1"]
    assert module.take_cameras(session / "episode_9") == []
    # The Rectification tool's take chooser lists through the same function and asks for no marks.
    plain = {entry["name"]: entry for entry in module.directory_listing(root, "session_a")["entries"]}
    assert "cameras" not in plain["episode_0"]
    inside = module.directory_listing(root, "session_a/episode_0")["entries"]
    assert all("recorded" not in entry for entry in inside)


def test_a_video_whose_name_a_reply_cannot_carry_is_left_out_of_a_takes_cameras(monkeypatch, tmp_path):
    module = _reload(monkeypatch, enabled=True)
    episode = _take(tmp_path / "session_a", cameras=(HEAD,))
    original_iterdir = Path.iterdir

    # macOS refuses these filenames on disk; the directory entry still exercises the filter.
    def entries(path):
        found = list(original_iterdir(path))
        return iter([*found, path / "bad\udcff.mp4"] if path == episode else found)

    monkeypatch.setattr(Path, "iterdir", entries)
    assert module.take_cameras(episode) == [{"name": HEAD, "recorded": "as_received"}]


def test_a_folder_that_cannot_be_resolved_while_it_is_asked_is_unknown(monkeypatch, tmp_path):
    module = _reload(monkeypatch, enabled=True)
    episode = _take(tmp_path / "session_a", cameras=(HEAD,))

    def unresolvable(_episode):
        raise RuntimeError("Symlink loop")

    monkeypatch.setattr(module, "knows_how_recorded", unresolvable)
    assert module.how_recorded(episode, HEAD) == "unknown"


def test_the_words_for_how_a_take_was_recorded_are_the_take_inspections():
    from egocap_web import take_inspection

    assert (recordings_module.RECORDED_CORRECTED, recordings_module.AS_RECEIVED, recordings_module.UNKNOWN) == (
        take_inspection.RECORDED_CORRECTED,
        take_inspection.AS_RECEIVED,
        take_inspection.UNKNOWN,
    )
