# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# What a take's session says of the camera roles it was recorded with, read back by the library's one reader.

import json
from pathlib import Path

from egocap.calibration.files import SESSION_CAMERA_ROLES
from egocap.calibration.session_camera_roles import RECORD_VERSION, recorded_roles

ROLES = {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None}
NOTHING_SAVED = {"ego": None, "wrist_left": None, "wrist_right": None}


def session_take(tmp_path: Path, record: object = None) -> Path:
    session = tmp_path / "session_a"
    (session / "episode_0").mkdir(parents=True)
    (session / "config.yaml").write_text("sources: []\n")
    if record is not None:
        (session / SESSION_CAMERA_ROLES).write_text(record if isinstance(record, str) else json.dumps(record))
    return session / "episode_0"


def test_a_takes_roles_are_the_ones_its_session_saved_for_the_roles_that_had_a_camera(tmp_path):
    record = {"version": RECORD_VERSION, "camera_roles": ROLES, "started_as": {"cam_a": "ego", "cam_b": "ego"}}
    assert recorded_roles(session_take(tmp_path, record)) == {"ego": "cam_a", "wrist_left": "cam_b"}
    assert SESSION_CAMERA_ROLES == "camera_roles.json"


def test_a_role_with_no_saved_camera_is_the_streams_that_the_run_was_started_as_it(tmp_path):
    one_stream = {"version": 1, "camera_roles": NOTHING_SAVED, "started_as": {"cam_a": "ego"}}
    assert recorded_roles(session_take(tmp_path / "one", one_stream)) == {"ego": "cam_a"}
    # A saved role stands before what the run was started as, for the role and for the camera.
    saved = {"version": 1, "camera_roles": {"ego": "cam_a"}, "started_as": {"cam_b": "ego", "cam_a": "wrist_left"}}
    assert recorded_roles(session_take(tmp_path / "saved", saved)) == {"ego": "cam_a"}
    # A stream started with no role, a role that is none, and an entry of another shape tell nothing.
    odd = {
        "version": 1,
        "camera_roles": NOTHING_SAVED,
        "started_as": {"cam_a": None, "cam_b": "other", "cam_c": 5},
    }
    assert recorded_roles(session_take(tmp_path / "odd", odd)) == {}
    assert recorded_roles(session_take(tmp_path / "list", {**odd, "started_as": ["cam_a"]})) == {}


def test_a_record_that_is_missing_unreadable_newer_or_no_record_tells_nothing(tmp_path):
    cases = {
        "none": None,
        "damaged": "{",
        "a_list": [1],
        "newer": {"version": RECORD_VERSION + 1, "camera_roles": ROLES},
        "no_version": {"camera_roles": ROLES},
        "a_bool_for_a_version": {"version": True, "camera_roles": ROLES},
        "roles_that_are_no_object": {"version": 1, "camera_roles": ["cam_a"]},
        "cameras_that_are_no_names": {"version": 1, "camera_roles": {"ego": 5, "other": "cam_x"}},
    }
    for place, record in cases.items():
        assert recorded_roles(session_take(tmp_path / place, record)) == {}, place
    # An older layout than this software writes is read: its keys mean what they mean here.
    older = {"version": 0, "camera_roles": ROLES}
    assert recorded_roles(session_take(tmp_path / "older", older)) == {"ego": "cam_a", "wrist_left": "cam_b"}


def test_a_record_that_is_a_link_is_not_followed(tmp_path):
    episode = session_take(tmp_path)
    elsewhere = tmp_path / "placed_by_hand.json"
    elsewhere.write_text(json.dumps({"version": 1, "camera_roles": ROLES}))
    (episode.parent / SESSION_CAMERA_ROLES).symlink_to(elsewhere)
    assert recorded_roles(episode) == {}


def test_an_episode_linked_into_its_session_is_read_from_the_session_that_holds_the_link(tmp_path):
    session = tmp_path / "session_a"
    session.mkdir()
    (session / "config.yaml").write_text("sources: []\n")
    (session / SESSION_CAMERA_ROLES).write_text(json.dumps({"version": 1, "camera_roles": ROLES}))
    stored = tmp_path / "storage" / "episode_0"
    stored.mkdir(parents=True)
    (session / "episode_0").symlink_to(stored)
    assert recorded_roles(session / "episode_0") == {"ego": "cam_a", "wrist_left": "cam_b"}
    # Named by where the link leads, the take has left its session's record behind.
    assert recorded_roles(stored) == {}
