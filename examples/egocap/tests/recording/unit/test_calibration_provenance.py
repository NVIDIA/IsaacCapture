# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a calibration file states of how it came to be: what is written, what an older file reads as, and the
one case a reader refuses."""

from __future__ import annotations

import copy
import json
from importlib import metadata

import pytest

from egocap.calibration import provenance
from egocap.calibration.provenance import (
    CAMERA_CALIBRATION,
    PROVENANCE_KEY,
    SCHEMA_VERSION,
    SCHEMA_VERSION_KEY,
    layout_problem,
    read,
    software_version,
    stamp,
    with_validity,
    without_validity,
)

#: A calibration file as it was written before any of these keys existed.
OLDER = {"calibrated_at": "2026-01-02T09:00:00+00:00", "camera": "head", "K": [[1, 0, 2], [0, 1, 3], [0, 0, 1]]}
NOTHING_STATED = {
    SCHEMA_VERSION_KEY: None,
    "software": None,
    "version": None,
    "tool": None,
    "grade": None,
    "install_rule": None,
    "valid_from": None,
}


def test_a_stamp_states_the_layout_what_made_the_file_its_grade_and_its_rule_beside_the_files_own_keys():
    record = copy.deepcopy(OLDER)
    stamp(
        record,
        tool=CAMERA_CALIBRATION,
        grade="excellent",
        install_rule="Intrinsics are installed only when excellent.",
    )
    # Every key the file had is as it was; two were added.
    assert {key: record[key] for key in OLDER} == OLDER
    assert sorted(set(record) - set(OLDER)) == [PROVENANCE_KEY, SCHEMA_VERSION_KEY]
    assert record[SCHEMA_VERSION_KEY] == SCHEMA_VERSION == 1
    assert record[PROVENANCE_KEY] == {
        "producer": {"software": "egocap", "version": metadata.version("egocap"), "tool": "camera_calibration"},
        "grade": "excellent",
        "install_rule": "Intrinsics are installed only when excellent.",
    }
    assert json.loads(json.dumps(record)) == record


def test_a_stamp_states_what_a_rule_was_held_against_only_when_the_caller_gives_it():
    record: dict = {}
    figures = {"left": {"rms_px": 3.5, "clicks": 9, "frames": 4}, "right": None}
    stamp(record, tool=provenance.WRIST_OFFSET_FIT, install_rule="at least 8 clicks", evidence=figures)
    statement = record[PROVENANCE_KEY]
    # A kind of calibration that is not graded says so with a null, never with a made-up grade.
    assert (statement["grade"], statement["evidence"]) == (None, figures)
    assert statement["evidence"] is not figures
    assert statement["producer"]["tool"] == "wrist_offset_fit"


def test_a_stamp_writes_a_closed_set_of_keys_whatever_a_caller_passes():
    record: dict = {}
    passed = {
        "left": {
            "rms_px": 3.5,
            "clicks": 9,
            "frames": 4,
            "at_translation_limit": False,
            # What the fit's clicks hold, how differently its frames show the hand and how well it predicts
            # frames left out: a fit is held against these as well.
            "fingertip_sigma_mm": 2.4,
            "view_turn_deg": 31.5,
            "held_out_px": 4.2,
            # Nothing of these is a figure a rule is held against.
            "operator": "someone",
            "path": "/somewhere/else",
        },
        "right": None,
        "host": "a machine",
        "head": {"rms_px": 1.0},
    }
    stamp(record, tool=provenance.WRIST_OFFSET_FIT, install_rule="  at least\n8 clicks  ", evidence=passed)
    statement = record[PROVENANCE_KEY]
    assert sorted(statement) == ["evidence", "grade", "install_rule", "producer"]
    assert sorted(statement["producer"]) == ["software", "tool", "version"]
    assert statement["evidence"] == {
        "left": {
            "rms_px": 3.5,
            "clicks": 9,
            "frames": 4,
            "at_translation_limit": False,
            "fingertip_sigma_mm": 2.4,
            "view_turn_deg": 31.5,
            "held_out_px": 4.2,
        },
        "right": None,
    }
    # The rule is one line of text.
    assert statement["install_rule"] == "at least 8 clicks"
    # A figure that is no number is left out, and one that is not finite is a null a strict reader accepts.
    stamp(record, tool=provenance.WRIST_OFFSET_FIT, evidence={"left": {"rms_px": float("nan"), "clicks": "nine"}})
    assert record[PROVENANCE_KEY]["evidence"] == {"left": {"rms_px": None}}
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    # Evidence that is no table of hands says nothing.
    stamp(record, tool=provenance.WRIST_OFFSET_FIT, evidence={"left": "good"})
    assert record[PROVENANCE_KEY]["evidence"] == {}


@pytest.mark.parametrize(
    "passed",
    [
        {"tool": "my_own_tool"},
        {"tool": provenance.CAMERA_CALIBRATION, "grade": "superb"},
        {"tool": provenance.CAMERA_CALIBRATION, "grade": 3},
        {"tool": provenance.CAMERA_CALIBRATION, "install_rule": ["a", "rule"]},
    ],
)
def test_a_stamp_refuses_a_solver_a_grade_or_a_rule_that_is_not_one_and_leaves_the_record_as_it_was(passed):
    record = copy.deepcopy(OLDER)
    with pytest.raises(ValueError):
        stamp(record, **passed)
    assert record == OLDER


def test_nothing_that_names_the_machine_is_written():
    record: dict = {}
    stamp(record, tool=CAMERA_CALIBRATION, grade="excellent", install_rule="rule", evidence={"n": 1})
    replaced = {"sha256": "ab", "calibrated_at": None}
    statement = with_validity(record, valid_from="2026-01-02T09:00:00+00:00", supersedes=replaced)[PROVENANCE_KEY]
    # A closed set of keys: no host, no account, no path has a place to be written.
    assert sorted(statement) == ["evidence", "grade", "install_rule", "producer", "validity"]
    assert sorted(statement["producer"]) == ["software", "tool", "version"]
    assert sorted(statement["validity"]) == ["supersedes", "valid_from"]
    assert sorted(statement["validity"]["supersedes"]) == ["calibrated_at", "sha256"]


def test_the_version_is_unknown_where_the_software_runs_without_being_installed(monkeypatch):
    def not_installed(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(provenance.metadata, "version", not_installed)
    assert software_version() == "unknown"
    record: dict = {}
    stamp(record, tool=CAMERA_CALIBRATION)
    assert record[PROVENANCE_KEY]["producer"]["version"] == "unknown"


def test_an_install_states_from_when_the_file_stands_and_what_it_replaced_in_a_copy_of_the_record():
    record: dict = {"K": [1]}
    stamp(record, tool=CAMERA_CALIBRATION, grade="acceptable", install_rule="rule")
    before = copy.deepcopy(record)
    replaced = {"sha256": "f" * 64, "calibrated_at": "2026-01-01T08:00:00+00:00"}
    written = with_validity(record, valid_from="2026-01-02T09:00:00+00:00", supersedes=replaced)
    # The caller's record is left as it was: it may be installed again, or held against the file.
    assert record == before and written is not record
    statement = written[PROVENANCE_KEY]
    assert statement["validity"] == {"valid_from": "2026-01-02T09:00:00+00:00", "supersedes": replaced}
    assert statement["validity"]["supersedes"] is not replaced
    assert (statement["grade"], statement["install_rule"], written["K"]) == ("acceptable", "rule", [1])
    # Installed again from what was written, the statement is replaced, not added to.
    again = with_validity(written, valid_from="2026-01-03T09:00:00+00:00", supersedes=None)
    assert again[PROVENANCE_KEY]["validity"] == {"valid_from": "2026-01-03T09:00:00+00:00", "supersedes": None}
    # Without what the install stated, the file's content is the record it was installed from.
    assert without_validity(written) == without_validity(again) == before


@pytest.mark.parametrize("left_by_another_tool", [None, "v2", ["a"], 7])
def test_a_file_another_tool_made_gains_a_statement_that_holds_only_its_validity(left_by_another_tool):
    record = copy.deepcopy(OLDER)
    if left_by_another_tool is not None:
        record[PROVENANCE_KEY] = left_by_another_tool
    written = with_validity(record, valid_from="2026-01-02T09:00:00+00:00", supersedes=None)
    assert written[PROVENANCE_KEY] == {"validity": {"valid_from": "2026-01-02T09:00:00+00:00", "supersedes": None}}
    assert SCHEMA_VERSION_KEY not in written
    # A statement that held nothing but the validity goes with it; anything else under the key stays.
    if left_by_another_tool is None:
        assert without_validity(written) == OLDER
    assert without_validity(record) == record


def test_a_file_from_before_these_keys_reads_as_stating_nothing():
    assert read(OLDER) == NOTHING_STATED
    assert layout_problem(OLDER, "head_camera_intrinsics.json") is None


def test_what_a_stamped_file_states_is_read_back():
    record = copy.deepcopy(OLDER)
    stamp(record, tool=CAMERA_CALIBRATION, grade="excellent", install_rule="rule")
    record = with_validity(record, valid_from="2026-01-02T09:00:00+00:00", supersedes=None)
    assert read(record) == {
        SCHEMA_VERSION_KEY: 1,
        "software": "egocap",
        "version": metadata.version("egocap"),
        "tool": "camera_calibration",
        "grade": "excellent",
        "install_rule": "rule",
        "valid_from": "2026-01-02T09:00:00+00:00",
    }


@pytest.mark.parametrize(
    "edited",
    [
        {SCHEMA_VERSION_KEY: "one", PROVENANCE_KEY: "none"},
        {SCHEMA_VERSION_KEY: True, PROVENANCE_KEY: ["producer"]},
        {SCHEMA_VERSION_KEY: 1.5, PROVENANCE_KEY: {"producer": "egocap", "grade": 3, "validity": "always"}},
        {SCHEMA_VERSION_KEY: float("nan")},
        {SCHEMA_VERSION_KEY: float("inf")},
        {SCHEMA_VERSION_KEY: "-2"},
        {SCHEMA_VERSION_KEY: [2]},
        # Text that is no whole number, however much of it looks like one.
        {SCHEMA_VERSION_KEY: "2.5"},
        {SCHEMA_VERSION_KEY: "1e-3"},
        {SCHEMA_VERSION_KEY: "2 0"},
        {SCHEMA_VERSION_KEY: "0x2"},
        {SCHEMA_VERSION_KEY: "1_0"},
        {SCHEMA_VERSION_KEY: "nan"},
        {SCHEMA_VERSION_KEY: "Infinity"},
        {SCHEMA_VERSION_KEY: "\uff12"},
        {SCHEMA_VERSION_KEY: "."},
        {SCHEMA_VERSION_KEY: "e5"},
        {SCHEMA_VERSION_KEY: ""},
        {PROVENANCE_KEY: {"producer": {"software": 1, "version": None, "tool": []}, "install_rule": {}}},
        {PROVENANCE_KEY: {"validity": {"valid_from": 20260102}}},
    ],
)
def test_keys_edited_by_hand_into_anything_else_read_as_stating_nothing_and_never_raise(edited):
    assert read(edited) == NOTHING_STATED
    assert layout_problem(edited, "x.json") is None


@pytest.mark.parametrize(
    ("written", "layout"),
    [
        ("2", 2),
        (" 2 ", 2),
        (2.0, 2),
        (float("2e0"), 2),
        ("1", 1),
        (1.0, 1),
        ("0", 0),
        ("12", 12),
        # The same numbers as text with a fraction part of zero, a sign, leading zeros or an exponent.
        ("2.0", 2),
        (" 2.000 ", 2),
        ("2.", 2),
        ("+2", 2),
        ("002", 2),
        ("2e0", 2),
        ("0.2E1", 2),
        ("20e-1", 2),
        ("1.0", 1),
        ("0.0", 0),
    ],
)
def test_a_layout_number_written_as_text_or_as_a_whole_float_is_that_number(written, layout):
    # Another tool, or a hand, writes a number its own way; a newer layout must not read as an older one for it.
    record = {SCHEMA_VERSION_KEY: written}
    assert read(record)[SCHEMA_VERSION_KEY] == layout
    refused = layout_problem(record, "head_camera_extrinsics.json")
    assert (refused is None) == (layout <= SCHEMA_VERSION)
    if refused is not None:
        assert refused.startswith(f"head_camera_extrinsics.json is written in layout {layout}, ")


@pytest.mark.parametrize("version", [0, 1, -3])
def test_a_layout_this_build_writes_or_an_older_one_is_read(version):
    assert layout_problem({SCHEMA_VERSION_KEY: version}, "head_camera_intrinsics.json") is None


def test_only_a_layout_newer_than_this_build_writes_is_refused_with_what_to_do():
    assert layout_problem({SCHEMA_VERSION_KEY: SCHEMA_VERSION + 1}, "head_camera_intrinsics.json") == (
        "head_camera_intrinsics.json is written in layout 2, and this software reads up to layout 1: "
        "update the software, or calibrate again with this one"
    )


@pytest.mark.parametrize(
    "written",
    [
        "9" * 5000,
        "9" * 100_000,
        "1" + "0" * 5000 + ".0",
        "1e400",
        # An exponent of twenty nines: no number type holds it.
        "1e" + "9" * 20,
        "0.1e" + "9" * 20,
        10**4000,
        10**6000,
        1e300,
    ],
    ids=[
        "5000 digits",
        "100000 digits",
        "5001 digits and a fraction of zero",
        "an exponent of 400",
        "an exponent no number type holds",
        "the same with a fraction",
        "a whole number of 4001 digits",
        "a whole number too long to print",
        "a float of 301 digits",
    ],
)
def test_a_layout_number_of_any_length_is_refused_in_a_sentence_of_bounded_length_and_never_raises(written):
    record = {SCHEMA_VERSION_KEY: written}
    # Read as a number no build will reach, small enough to send anywhere.
    assert read(record)[SCHEMA_VERSION_KEY] == provenance.LAYOUT_CEILING == 1_000_000
    assert layout_problem(record, "head_camera_extrinsics.json") == (
        "head_camera_extrinsics.json is written in a layout far newer than any this software knows, and this "
        "software reads up to layout 1: update the software, or calibrate again with this one"
    )
    assert provenance.newer_layout(record) == "a layout far newer than any this software knows"


def test_a_layout_just_under_the_ceiling_is_still_named_by_its_number_and_one_this_build_reads_is_not_newer():
    assert provenance.newer_layout({SCHEMA_VERSION_KEY: "999999"}) == "layout 999999"
    assert provenance.newer_layout({SCHEMA_VERSION_KEY: 2}) == "layout 2"
    for readable in (1, 0, "1.0", None, "two", "0e" + "9" * 20, "1e-" + "9" * 20):
        assert provenance.newer_layout({SCHEMA_VERSION_KEY: readable}) is None
