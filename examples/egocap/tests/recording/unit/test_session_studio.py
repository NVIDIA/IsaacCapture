# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The studio a recorded session is labelled with: its own metadata first, its folder's name only without it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from egocap.studio.session_studio import session_studio


def _session(root: Path, *, attributes: object = None, config: str | None = None) -> Path:
    session = root / "Kitchen" / "2026-01-02-09-00-00"
    session.mkdir(parents=True)
    if attributes is not None:
        (session / "zarr.json").write_text(json.dumps({"attributes": attributes, "node_type": "group"}))
    if config is not None:
        (session / "config.yaml").write_text(config)
    return session


def test_the_root_groups_own_label_is_the_studio_whatever_the_folder_is_called(tmp_path):
    session = _session(tmp_path, attributes={"studio": "Pantry"}, config="meta:\n  studio: Larder\n")
    assert session_studio(session, fallback="Kitchen") == "Pantry"


def test_a_session_without_a_root_group_is_known_by_its_config(tmp_path):
    session = _session(tmp_path, config="meta:\n  egocap_station_name: Bench A\n  studio: Pantry\n")
    assert session_studio(session, fallback="Kitchen") == "Pantry"
    # A root group that states no studio leaves the config to say it.
    stamped = _session(
        tmp_path / "other", attributes={"task_description": "pour"}, config="meta: {studio: Pantry}"
    )
    assert session_studio(stamped, fallback="Kitchen") == "Pantry"


def test_only_a_session_that_states_no_studio_is_known_by_its_folder(tmp_path):
    assert session_studio(_session(tmp_path), fallback="Kitchen") == "Kitchen"
    assert session_studio(tmp_path / "missing", fallback="Kitchen") == "Kitchen"
    # With nothing to fall back on, a session that says nothing has no studio.
    assert session_studio(tmp_path / "missing") is None
    assert session_studio(tmp_path / "missing", fallback="  ") is None


def test_attributes_the_caller_already_read_are_not_read_again(tmp_path):
    session = _session(tmp_path, attributes={"studio": "On disk"})
    assert session_studio(session, attributes={"studio": "Handed in"}) == "Handed in"
    # Handed in and stating nothing, the config and then the folder are asked as usual.
    assert session_studio(session, attributes={}, fallback="Kitchen") == "Kitchen"


@pytest.mark.parametrize(
    ("attributes", "config"),
    [
        ({"studio": ""}, None),
        ({"studio": "   "}, None),
        ({"studio": 7}, None),
        (["studio"], None),
        (None, "meta: [studio]\n"),
        (None, "- studio\n"),
        (None, "meta:\n  studio: 7\n"),
        (None, "meta:\n  studio: ''\n"),
        (None, "meta: {studio: [\n"),
        (None, b"\xff\xfe".decode("latin-1")),
    ],
)
def test_metadata_that_states_no_usable_label_falls_back_instead_of_raising(tmp_path, attributes, config):
    session = _session(tmp_path, attributes=attributes, config=config)
    assert session_studio(session, fallback="Kitchen") == "Kitchen"


def test_unreadable_metadata_falls_back_instead_of_raising(tmp_path):
    session = _session(tmp_path)
    (session / "zarr.json").write_text("{not json")
    (session / "config.yaml").write_bytes(b"\xff\xfe\x00meta")
    assert session_studio(session, fallback="Kitchen") == "Kitchen"
    (session / "zarr.json").write_text("[1, 2]")
    assert session_studio(session, fallback="Kitchen") == "Kitchen"
