# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""An operator's glove calibration pair: its names, what the catalog makes of it, what a glove says of a file,
and saving a new pair in place of the one there was. Files are synthetic bytes in a temporary folder."""

from __future__ import annotations

import contextlib
import itertools
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from capture_server import mcal_catalog
from capture_server import protocol as p
from egocap_web import glove_pairs as g
from egocap_web.recording_command import normalize_operator

READY = p.ManusCalibrationCatalogStatus.READY


def decode_operator(encoded: str) -> str | None:
    """The operator a file name's first part stands for, or None when ``encode_operator`` writes no such text:
    the encoder's exact inverse, kept here to show that no two names share a file name."""
    body = encoded.removeprefix(g._LEAD)
    chars: list[str] = []
    at = 0
    while at < len(body):
        char = body[at]
        if char in g._PLAIN:
            chars.append(char)
            at += 1
            continue
        end = body.find("-", at)
        digits = body[at + 1 : end] if char == "." and end != -1 else ""
        try:
            chars.append(chr(int(digits, 16)))
        except (ValueError, OverflowError):
            return None
        at = end + 1
    operator = "".join(chars)
    # Only the one spelling the encoder itself writes counts, so reading back is exact.
    return operator if operator and g.encode_operator(operator) == encoded else None


def _entry(*files: str) -> p.DeviceEntry:
    return p.DeviceEntry(p.PluginType.MANUS, READY, tuple(sorted(files)))


def _catalog_of(folder: Path) -> p.DeviceEntry:
    """The entry CaptureServer's own catalog gives for a folder."""
    catalog = mcal_catalog.scan(folder)
    return p.DeviceEntry(p.PluginType.MANUS, catalog.status, catalog.files, catalog.error_message)


def _device(path: str, reason: p.StatusReason, device_id: str = "device") -> p.DeviceStatus:
    return p.DeviceStatus(
        id=device_id,
        path=path,
        type="hand",
        description="",
        provider_id="provider-manus",
        status=p.DeviceState.DEGRADED,
        reason=reason,
        error="glove calibration failed",
    )


def _contents(folder: Path) -> dict[str, bytes]:
    return {entry.name: entry.read_bytes() for entry in sorted(folder.iterdir())}


# --- names ------------------------------------------------------------------------------------------------------


def test_a_plain_name_is_its_own_file_names_as_takes_carry_it_then_the_side_as_the_capture_server_names_sides():
    pair = g.pair_for(normalize_operator("  Alex   Kim "))
    assert pair == g.Pair("Alex_Kim", "Alex_Kim_left.mcal", "Alex_Kim_right.mcal")
    assert pair.name(g.LEFT) == "Alex_Kim_left.mcal" and pair.name(g.RIGHT) == "Alex_Kim_right.mcal"
    assert pair.to_json() == {"left": "Alex_Kim_left.mcal", "right": "Alex_Kim_right.mcal"}
    # The names are ones the capture server's own rule for a listed file accepts.
    assert p.is_mcal_name(pair.left) and p.is_mcal_name(pair.right)


@pytest.mark.parametrize(
    ("operator", "stem"),
    [
        ("José", "Jos.e9-"),
        ("Anne-Marie", "Anne.2d-Marie"),
        ("O'Brien", "O.27-Brien"),
        ("Zoë_Müller", "Zo.eb-_M.fc-ller"),
        ("李雷", "0-.674e-.96f7-"),
        ("_x", "0-_x"),
        ("a.b", "a.2e-b"),
        ("../up", "0-.2e-.2e-.2f-up"),
        ("0-x", "0.2d-x"),
        ("\x00", "0-.0-"),
        ("😀", "0-.1f600-"),
    ],
)
def test_any_other_character_is_written_by_its_number_and_the_names_stay_ones_the_capture_server_admits(
    operator, stem
):
    pair = g.pair_for(operator)
    assert (pair.operator, pair.left, pair.right) == (operator, f"{stem}_left.mcal", f"{stem}_right.mcal")
    assert p.is_mcal_name(pair.left) and p.is_mcal_name(pair.right)
    assert decode_operator(stem) == operator


def _composed(name: str) -> str:
    return unicodedata.normalize("NFC", name)


def _decomposed(name: str) -> str:
    return unicodedata.normalize("NFD", name)


def _stem_of(name: str) -> str:
    return g.pair_for(name).left.removesuffix("_left.mcal")


def test_no_two_names_that_differ_once_composed_share_files_and_every_name_reads_back_from_its_files():
    # Characters chosen to collide if anything could: the ones the encoding itself is written with, a letter in
    # both cases, a letter with an accent beside the accent alone, and one outside Latin script.
    alphabet = ["0", "-", ".", "_", "a", "A", "e", "9", "é", "́", "李"]
    owner: dict[str, str] = {}
    for length in range(1, 5):
        for chars in itertools.product(alphabet, repeat=length):
            name = "".join(chars)
            stem = _stem_of(name)
            # The files stand for the name in its composed form, and for no other name.
            assert owner.setdefault(stem, _composed(name)) == _composed(name)
            assert decode_operator(stem) == _composed(name)
            assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", stem)
            # Text is written as it is given and read back as it was written, composed or not.
            assert decode_operator(g.encode_operator(name)) == name


def test_names_that_differ_only_in_case_are_different_operators():
    assert g.pair_for("alex") != g.pair_for("Alex")
    assert _stem_of("alex") != _stem_of("Alex")


@pytest.mark.parametrize("name", ["José", "Zoë_Müller", "한국", "Å", "ệ"])
def test_a_name_typed_in_either_unicode_form_has_the_same_files_and_keeps_its_own_spelling(name):
    composed, decomposed = _composed(name), _decomposed(name)
    assert composed != decomposed
    one, other = g.pair_for(composed), g.pair_for(decomposed)
    assert (one.left, one.right) == (other.left, other.right)
    # The files are the composed form's; each pair keeps the name as its takes carry it, for the sentences.
    assert _stem_of(decomposed) == g.encode_operator(composed) != g.encode_operator(decomposed)
    assert (one.operator, other.operator) == (composed, decomposed)
    assert decode_operator(_stem_of(decomposed)) == composed
    # One pair, however the name was typed: whoever compares what is loaded with what is wanted sees no change.
    assert one == other and hash(one) == hash(other)
    assert one != g.pair_for(composed + "x")


def test_the_length_of_a_name_is_counted_once_it_is_composed():
    typed_as_two = _decomposed("é")
    assert len(typed_as_two) == 2
    assert g.pair_for(typed_as_two * 30) is not None and g.pair_for(typed_as_two * 31) is None


@pytest.mark.parametrize(
    ("character", "fits"),
    [
        ("x", 122),
        # Latin with an accent, then Cyrillic and Greek: a number of two, then of three, hexadecimal digits.
        ("é", 30),
        ("д", 24),
        ("λ", 24),
        # Chinese, Japanese and Korean script: a number of four hexadecimal digits.
        ("李", 20),
        ("あ", 20),
        ("한", 20),
    ],
)
def test_how_long_a_name_of_each_script_can_be_is_what_the_refusal_and_the_modules_own_words_say(character, fits):
    assert g.pair_for(character * fits) is not None and g.pair_for(character * (fits + 1)) is None
    said = g.TOO_LONG.format(operator="a name")
    for words in (said, " ".join(g.__doc__.split())):
        assert '122 letters from A to Z, digits and "_"' in words
        assert "about 24 letters of an alphabet such as Greek or Cyrillic" in words
        assert "about 20 characters of Chinese, Japanese or Korean script" in words
    assert said.endswith("shorten the name")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Jos.E9-",
        ".e9-",
        "0-Alex",
        "Jos.e9",
        "Jos.-",
        "a.zz-",
        "a.110000-",
        "a." + "f" * 20 + "-",
        "a-b",
        "a.41-",
    ],
)
def test_a_text_the_encoding_never_writes_reads_back_as_no_operator(text):
    assert decode_operator(text) is None


def test_a_name_whose_encoding_is_too_long_has_no_files_and_is_refused_in_words():
    assert g.pair_for("x" * g.MAX_ENCODED_CHARS) is not None
    assert g.pair_for("x" * (g.MAX_ENCODED_CHARS + 1)) is None
    # Four characters of a file name for each accented letter.
    assert g.pair_for("é" * 30) is not None and g.pair_for("é" * 31) is None
    longest = g.pair_for("x" * g.MAX_ENCODED_CHARS)
    assert p.is_mcal_name(longest.right) and not p.is_mcal_name("x" + longest.right)
    choice = g.choose("é" * 31, _entry())
    assert choice.pair is None and choice.expected is None and choice.definite
    assert choice.problem == g.TOO_LONG.format(operator="é" * 31) and choice.public == g.PUBLIC_PROBLEM


def test_no_operators_files_can_be_taken_for_the_files_of_a_calibration_attempt():
    # The capture server names an attempt's files "cal-" and twelve hexadecimal digits; a "-" in a name is
    # written by its number, so no operator's files are spelled that way, on a disk that folds case either.
    assert g.pair_for("cal-0123456789ab").left == "cal.2d-0123456789ab_left.mcal"
    assert decode_operator("cal-0123456789ab") is None
    for name in ("cal-0123456789ab", "CAL-0123456789AB", "cal_0123456789ab", "cal0123456789ab", "cal-"):
        assert not re.fullmatch(r"cal-[0-9a-f]{12}", _stem_of(name), re.IGNORECASE)


# --- what the catalog makes of a pair ---------------------------------------------------------------------------


def test_both_files_listed_is_a_pair_to_load_with_no_problem():
    choice = g.choose("Alex", _entry("Alex_left.mcal", "Alex_right.mcal", "Sam_left.mcal"))
    assert choice.pair == g.Pair("Alex", "Alex_left.mcal", "Alex_right.mcal")
    assert choice.usable and choice.problem is None


def test_no_operator_selects_nothing_and_says_to_enter_one():
    choice = g.choose(None, _entry("Alex_left.mcal", "Alex_right.mcal"))
    assert (choice.pair, choice.expected, choice.problem) == (None, None, g.NO_OPERATOR)


def test_neither_file_listed_is_a_missing_pair_that_names_the_tool_that_makes_one():
    choice = g.choose("Alex", _entry("Sam_left.mcal", "Sam_right.mcal"))
    assert choice.pair is None and choice.expected == g.pair_for("Alex")
    assert choice.problem == g.NO_PAIR.format(operator="Alex")
    assert "Glove calibration under Settings, Devices" in choice.problem


@pytest.mark.parametrize(
    ("listed", "have", "missing"),
    [("Alex_left.mcal", "left", "Alex_right.mcal"), ("Alex_right.mcal", "right", "Alex_left.mcal")],
)
def test_one_file_listed_names_the_hand_that_has_one_and_the_file_that_is_missing(listed, have, missing):
    choice = g.choose("Alex", _entry(listed))
    assert choice.pair is None
    assert choice.problem == g.ONE_SIDE.format(have=have, operator="Alex", missing=missing)


def test_a_file_that_is_there_and_that_the_capture_server_does_not_list_is_refused_by_name(tmp_path):
    (tmp_path / "Alex_left.mcal").write_bytes(b"left")
    # An empty file is one the capture server's own catalog never offers.
    (tmp_path / "Alex_right.mcal").write_bytes(b"")
    pair = g.pair_for("Alex")
    choice = g.choose("Alex", _catalog_of(tmp_path), g.look(tmp_path, pair))
    assert choice.pair is None
    assert choice.problem == g.NOT_OFFERED.format(names="Alex_right.mcal")


def test_a_link_in_place_of_a_file_is_refused_by_name_even_when_what_it_points_at_is_missing(tmp_path):
    (tmp_path / "Alex_left.mcal").symlink_to(tmp_path / "nowhere.mcal")
    (tmp_path / "Alex_right.mcal").symlink_to(tmp_path / "nowhere-else.mcal")
    choice = g.choose("Alex", _catalog_of(tmp_path), g.look(tmp_path, g.pair_for("Alex")))
    assert choice.problem == g.NOT_OFFERED.format(names="Alex_left.mcal and Alex_right.mcal")


def test_without_a_look_at_the_folder_an_unlisted_file_reads_as_missing():
    assert g.choose("Alex", _entry()).problem == g.NO_PAIR.format(operator="Alex")


def test_a_capture_server_with_no_folder_and_one_that_cannot_read_it_each_say_so():
    off = p.DeviceEntry(p.PluginType.MANUS, p.ManusCalibrationCatalogStatus.DISABLED)
    assert g.choose("Alex", off).problem == g.CATALOG_OFF
    unreadable = p.DeviceEntry(
        p.PluginType.MANUS,
        p.ManusCalibrationCatalogStatus.UNAVAILABLE,
        error_message="the calibration directory cannot be read (permission denied)",
    )
    assert g.choose("Alex", unreadable).problem == g.CATALOG_UNAVAILABLE.format(
        reason="the calibration directory cannot be read (permission denied)"
    )


def test_no_answer_from_the_capture_server_selects_nothing_and_keeps_the_names_looked_for():
    choice = g.choose("Alex", None)
    assert choice.pair is None and choice.expected == g.pair_for("Alex")
    assert choice.problem == g.NO_ANSWER


def test_an_answer_that_could_not_be_given_is_told_apart_from_an_answer_that_there_is_no_pair():
    unreadable = p.DeviceEntry(
        p.PluginType.MANUS,
        p.ManusCalibrationCatalogStatus.UNAVAILABLE,
        error_message="the calibration directory has more than 2000 selectable files",
    )
    silent, unavailable = g.choose("Alex", None), g.choose("Alex", unreadable)
    assert (silent.definite, silent.unsure) == (False, g.DID_NOT_ANSWER)
    assert (unavailable.definite, unavailable.unsure) == (
        False,
        "the calibration directory has more than 2000 selectable files",
    )
    # Every other answer is one to act on, a folder that was never configured among them.
    off = p.DeviceEntry(p.PluginType.MANUS, p.ManusCalibrationCatalogStatus.DISABLED)
    for definite in (g.choose("Alex", _entry()), g.choose("Alex", off), g.choose(None, None)):
        assert definite.definite and definite.unsure is None


def test_a_reason_the_capture_server_words_with_a_path_is_not_passed_on():
    unreadable = p.DeviceEntry(
        p.PluginType.MANUS, p.ManusCalibrationCatalogStatus.UNAVAILABLE, error_message="cannot read /srv/gloves"
    )
    assert g.choose("Alex", unreadable).problem == g.CATALOG_UNAVAILABLE.format(
        reason="see the capture server's log"
    )


def test_what_a_route_without_the_token_may_say_names_no_operator_and_no_file():
    pair = g.pair_for("Alex")
    named = [
        g.choose("Alex", _entry()),
        g.choose("Alex", _entry(pair.left)),
        g.choose("Alex", _entry(), g.FolderLook(frozenset({pair.left}))),
        g.choose("Alex", _entry(pair.left), g.FolderLook(frozenset({pair.left}), cut_short=True)),
        g.choose("Alex", _entry(), g.FolderLook(clash=True)),
    ]
    for choice in named:
        assert "Alex" in choice.problem and choice.public == g.PUBLIC_PROBLEM
    assert "Alex" not in g.PUBLIC_PROBLEM and ".mcal" not in g.PUBLIC_PROBLEM
    # A sentence that names nobody is said as it is.
    for choice in (g.choose(None, None), g.choose("Alex", None)):
        assert choice.public == choice.problem
    assert g.choose("Alex", _entry(pair.left, pair.right)).public is None


def test_a_folder_that_cannot_be_read_shows_nothing(tmp_path, monkeypatch):
    def refuse(path):
        raise PermissionError("denied")

    monkeypatch.setattr(os, "listdir", refuse)
    assert g.look(tmp_path, g.pair_for("Alex")) == g.FolderLook()


def _fold_case(monkeypatch, folder: Path) -> None:
    """Make the folder answer as a disk that folds case does: a name is found whatever case it is asked in."""

    def found(path) -> bool:
        return Path(path).name.lower() in {name.lower() for name in os.listdir(folder)}

    monkeypatch.setattr(os.path, "lexists", found)


def test_on_a_disk_that_folds_case_another_operators_files_are_not_taken_for_ones_own(tmp_path, monkeypatch):
    (tmp_path / "Alex_left.mcal").write_bytes(b"Alex left")
    (tmp_path / "Alex_right.mcal").write_bytes(b"Alex right")
    _fold_case(monkeypatch, tmp_path)
    pair = g.pair_for("alex")
    seen = g.look(tmp_path, pair)
    assert seen == g.FolderLook(clash=True)
    choice = g.choose("alex", _catalog_of(tmp_path), seen)
    assert choice.pair is None and choice.problem == g.CASE_CLASH.format(operator="alex")
    # The operator the files do belong to is untouched by it.
    theirs = g.pair_for("Alex")
    assert g.choose("Alex", _catalog_of(tmp_path), g.look(tmp_path, theirs)).pair == theirs


def test_on_a_disk_that_tells_case_apart_two_such_operators_each_have_their_own_files(tmp_path, monkeypatch):
    # The disk as Linux keeps it, whatever disk the test runs on: a name is found only as it is spelled.
    monkeypatch.setattr(os.path, "lexists", lambda path: Path(path).name in os.listdir(tmp_path))
    (tmp_path / "Alex_left.mcal").write_bytes(b"Alex left")
    (tmp_path / "Alex_right.mcal").write_bytes(b"Alex right")
    seen = g.look(tmp_path, g.pair_for("alex"))
    assert seen == g.FolderLook()
    assert g.choose("alex", _entry("Alex_left.mcal", "Alex_right.mcal"), seen).problem == g.NO_PAIR.format(
        operator="alex"
    )


def test_a_marker_refuses_a_pair_only_while_one_of_its_files_is_missing(tmp_path):
    pair = g.pair_for("Alex")
    (tmp_path / ".Alex.glove-save").write_text("left right")
    (tmp_path / pair.left).write_bytes(b"left")
    seen = g.look(tmp_path, pair)
    assert seen == g.FolderLook(frozenset({pair.left}), cut_short=True)
    assert g.choose("Alex", _catalog_of(tmp_path), seen).problem == g.CUT_SHORT.format(operator="Alex")
    # With both files there the pair is whole, whatever else the folder holds: save never lets a new file
    # stand beside an old one.
    (tmp_path / pair.right).write_bytes(b"right")
    seen = g.look(tmp_path, pair)
    assert seen == g.FolderLook(frozenset({pair.left, pair.right}))
    assert g.choose("Alex", _catalog_of(tmp_path), seen).pair == pair


def test_no_operators_sentence_names_a_directory():
    pair = g.pair_for("Alex")
    sentences = [
        g.NO_OPERATOR,
        g.TOO_LONG.format(operator="a/b"),
        g.NO_PAIR.format(operator="Alex"),
        g.ONE_SIDE.format(have="left", operator="Alex", missing=pair.right),
        g.NOT_OFFERED.format(names=pair.left),
        g.CUT_SHORT.format(operator="Alex"),
        g.CASE_CLASH.format(operator="Alex"),
        g.CATALOG_OFF,
        g.NO_ANSWER,
        g.HAND_REFUSED.format(side="left", name=pair.left),
        g.FILES_NOT_FOUND,
        g.NOT_AN_ATTEMPT,
        g.NOT_SAVED.format(operator="Alex"),
        g.NOT_UNDONE.format(operator="Alex"),
        g.PUBLIC_PROBLEM,
    ]
    for said in sentences:
        # The one slash allowed is the operator's own name quoted back in the refusal of it.
        assert "/" not in said.replace('"a/b"', "") and "\\" not in said
        assert said[0].islower() and not said.endswith(".")


# --- what a glove says of a file --------------------------------------------------------------------------------


def test_a_hand_whose_glove_reports_a_failed_calibration_is_named_by_its_path():
    status = p.StatusSnapshot(
        updated_at_ns=1,
        devices=(
            _device("/hand/left", p.StatusReason.NONE),
            _device("/hand/right", p.StatusReason.CALIBRATION_FAILED),
        ),
    )
    assert g.refused_hands(status) == ("right",)


def test_both_hands_are_reported_in_order_and_one_hand_reported_twice_is_one_hand():
    failed = p.StatusReason.CALIBRATION_FAILED
    status = p.StatusSnapshot(
        updated_at_ns=1,
        devices=(
            _device("/hand/right", failed),
            _device("", failed, device_id="device-hand-right"),
            _device("", failed, device_id="device-hand-left"),
        ),
    )
    assert g.refused_hands(status) == ("left", "right")


def test_no_status_and_a_failed_calibration_on_a_device_of_no_side_report_no_hand():
    assert g.refused_hands(None) == ()
    status = p.StatusSnapshot(updated_at_ns=1, devices=(_device("/head", p.StatusReason.CALIBRATION_FAILED),))
    assert g.refused_hands(status) == ()


# --- saving a pair -----------------------------------------------------------------------------------------------

OLD = {"left": b"OLD left", "right": b"OLD right"}
NEW = {"left": b"NEW left", "right": b"NEW right"}
NEWER = {"left": b"NEWER left", "right": b"NEWER right"}
FIRST, SECOND = "cal-0a1b2c3d4e5f", "cal-ffffffffffff"
#: The pair an operator has before a save: both files, none, or one alone.
STARTS = ("pair", "none", "left only", "right only")
#: The functions through which a save changes the folder.
STEPS = ("_write_new", "_copy_new", "_rename", "_remove")


def _made(folder: Path, attempt: str = FIRST, content: dict[str, bytes] = NEW) -> dict[str, str]:
    """The two files a calibration attempt leaves, as the capture server names them."""
    names = {side: f"{attempt}_{side}.mcal" for side in g.SIDES}
    for side, name in names.items():
        (folder / name).write_bytes(content[side])
    return names


def _others(folder: Path) -> dict[str, bytes]:
    """Files of the folder that a save for Alex must leave exactly as they are."""
    kept = {
        "Sam_left.mcal": b"sam left",
        "Sam_right.mcal": b"sam right",
        "Alex_left.mcal.bak": b"a hand-made copy",
        # Another operator's save that was cut short: theirs to repair, not this save's to clear.
        ".Kim.glove-save": b"left right",
        ".Kim_right.mcal.previous": b"kim's right hand",
        "cal-123456789abc_left.mcal": b"another attempt",
        "cal-123456789abc_right.mcal": b"another attempt",
    }
    for name, data in kept.items():
        (folder / name).write_bytes(data)
    return kept


def _seed(folder: Path, start: str) -> None:
    """A folder with two attempts' files and the pair an operator has at ``start``."""
    folder.mkdir()
    _made(folder, FIRST, NEW)
    _made(folder, SECOND, NEWER)
    if start in ("pair", "left only"):
        (folder / "Alex_left.mcal").write_bytes(OLD["left"])
    if start in ("pair", "right only"):
        (folder / "Alex_right.mcal").write_bytes(OLD["right"])


def _save(folder: Path, attempt: str = FIRST) -> None:
    g.save(folder, g.pair_for("Alex"), {side: f"{attempt}_{side}.mcal" for side in g.SIDES})


def _verdict(folder: Path, *, knows_the_folder: bool) -> str:
    """What a reader makes of Alex's pair: the capture server's own catalog, with or without the backend's
    look at the folder (a backend that was not given the folder, or any other client, has the catalog alone)."""
    pair = g.pair_for("Alex")
    choice = g.choose("Alex", _catalog_of(folder), g.look(folder, pair) if knows_the_folder else None)
    if choice.pair is None:
        return "refused"
    held = {side: (folder / pair.name(side)).read_bytes() for side in g.SIDES}
    return next(
        (label for label, content in (("OLD", OLD), ("NEW", NEW), ("NEWER", NEWER)) if held == content), "MIXED"
    )


def _verdicts(folder: Path) -> tuple[str, str]:
    return _verdict(folder, knows_the_folder=True), _verdict(folder, knows_the_folder=False)


class _Died(BaseException):
    """Stands for the process dying at a step: nothing in save catches it, and save cleans up in no finally,
    so the folder is left exactly as a process killed there leaves it."""


@contextlib.contextmanager
def _stepping(at: int | None = None, error: BaseException | None = None):
    """Count the steps of a save and, at the step numbered ``at``, raise ``error`` in its place. Yields the
    steps reached, each named by the function and the file it was about to change."""
    reached: list[str] = []
    real = {name: getattr(g, name) for name in STEPS}

    def stepper(name: str):
        def step(*args):
            # The file a step is about to change: the one written or removed, or the name a file is given.
            target = args[0] if name in ("_write_new", "_remove") else args[1]
            reached.append(f"{name} {Path(target).name}")
            if at is not None and len(reached) == at + 1:
                raise error
            return real[name](*args)

        return step

    for name in STEPS:
        setattr(g, name, stepper(name))
    try:
        yield reached
    finally:
        for name, function in real.items():
            setattr(g, name, function)


def _steps(tmp_path: Path, start: str, label: str = "count", attempt: str = FIRST) -> list[str]:
    folder = tmp_path / f"{label}-{start}"
    _seed(folder, start)
    with _stepping() as reached:
        _save(folder, attempt)
    return reached


def _dot_files(folder: Path) -> list[str]:
    return sorted(entry.name for entry in folder.iterdir() if entry.name.startswith("."))


@pytest.fixture
def no_waiting_for_the_disk(monkeypatch):
    """The tests that interrupt a save at every step save thousands of times, and nothing they examine depends
    on bytes having reached the disk."""
    monkeypatch.setattr(os, "fsync", lambda handle: None)


def test_a_first_pair_is_saved_under_the_operators_names_and_the_catalog_then_selects_it(tmp_path):
    pair, made = g.pair_for("Alex"), _made(tmp_path)
    g.save(tmp_path, pair, made)
    assert (tmp_path / pair.left).read_bytes() == NEW["left"]
    assert (tmp_path / pair.right).read_bytes() == NEW["right"]
    choice = g.choose("Alex", _catalog_of(tmp_path), g.look(tmp_path, pair))
    assert choice.pair == pair and choice.problem is None


def test_saving_removes_the_attempts_two_files_and_touches_nothing_but_the_operators_two_names(tmp_path):
    others = _others(tmp_path)
    pair, made = g.pair_for("Alex"), _made(tmp_path)
    (tmp_path / pair.left).write_bytes(OLD["left"])
    (tmp_path / pair.right).write_bytes(OLD["right"])
    g.save(tmp_path, pair, made)
    # The attempt's files held the same bytes and are gone; every other file is as it was, byte for byte.
    assert _contents(tmp_path) == {**others, pair.left: NEW["left"], pair.right: NEW["right"]}


def test_many_calibrations_leave_one_pair_and_no_other_file(tmp_path):
    pair = g.pair_for("Alex")
    for round_ in range(5):
        made = _made(tmp_path, f"cal-{round_:012x}", {side: f"{side} {round_}".encode() for side in g.SIDES})
        g.save(tmp_path, pair, made)
    assert _contents(tmp_path) == {pair.left: b"left 4", pair.right: b"right 4"}


def test_a_name_written_by_its_numbers_is_saved_and_selected_like_any_other(tmp_path):
    pair, made = g.pair_for("José"), _made(tmp_path)
    g.save(tmp_path, pair, made)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["Jos.e9-_left.mcal", "Jos.e9-_right.mcal"]
    assert g.choose("José", _catalog_of(tmp_path), g.look(tmp_path, pair)).pair == pair


def test_a_pair_saved_under_one_unicode_form_of_a_name_is_the_pair_of_the_other_form(tmp_path):
    composed, decomposed = _composed("José"), _decomposed("José")
    g.save(tmp_path, g.pair_for(decomposed), _made(tmp_path))
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["Jos.e9-_left.mcal", "Jos.e9-_right.mcal"]
    for name in (composed, decomposed):
        pair = g.pair_for(name)
        seen = g.look(tmp_path, pair)
        assert seen == g.FolderLook(frozenset({pair.left, pair.right}))
        assert g.choose(name, _catalog_of(tmp_path), seen).pair == pair
    # A save under the one form that was cut short is seen under the other, which is told so by its own name.
    (tmp_path / ".Jos.e9-.glove-save").write_text("left right")
    (tmp_path / "Jos.e9-_right.mcal").unlink()
    for name in (composed, decomposed):
        choice = g.choose(name, _catalog_of(tmp_path), g.look(tmp_path, g.pair_for(name)))
        assert choice.problem == g.CUT_SHORT.format(operator=name)


@pytest.mark.parametrize("gone", ["left", "right"])
def test_an_attempt_whose_file_is_not_in_the_folder_changes_nothing(tmp_path, gone):
    pair, made = g.pair_for("Alex"), _made(tmp_path)
    (tmp_path / pair.left).write_bytes(OLD["left"])
    (tmp_path / made[gone]).unlink()
    before = _contents(tmp_path)
    with pytest.raises(g.SaveError) as refused:
        g.save(tmp_path, pair, made)
    assert str(refused.value) == g.FILES_NOT_FOUND and _contents(tmp_path) == before


def test_an_attempt_file_that_is_empty_or_a_link_is_not_saved(tmp_path):
    pair, made = g.pair_for("Alex"), _made(tmp_path)
    (tmp_path / made["left"]).write_bytes(b"")
    with pytest.raises(g.SaveError, match="not in the folder"):
        g.save(tmp_path, pair, made)
    (tmp_path / made["left"]).unlink()
    (tmp_path / made["left"]).symlink_to(tmp_path / made["right"])
    with pytest.raises(g.SaveError, match="not in the folder"):
        g.save(tmp_path, pair, made)
    assert not (tmp_path / pair.left).exists() and not (tmp_path / pair.right).exists()


def test_a_result_that_names_another_operators_files_as_the_attempts_saves_nothing_and_removes_nothing(tmp_path):
    for operator in ("Alex", "Blake"):
        for side in g.SIDES:
            (tmp_path / g.pair_for(operator).name(side)).write_bytes(f"{operator} {side}".encode())
    before = _contents(tmp_path)
    with pytest.raises(g.SaveError) as refused:
        g.save(tmp_path, g.pair_for("Alex"), {"left": "Blake_left.mcal", "right": "Blake_right.mcal"})
    assert str(refused.value) == g.NOT_AN_ATTEMPT
    # Blake's files and Alex's pair are exactly what they were.
    assert _contents(tmp_path) == before
    for operator in ("Alex", "Blake"):
        pair = g.pair_for(operator)
        assert g.choose(operator, _catalog_of(tmp_path), g.look(tmp_path, pair)).pair == pair


#: The file a result names for the left hand and for the right, each of them there in the folder.
_NOT_ONE_ATTEMPTS = {
    "an operator's own pair": ("Alex_left.mcal", "Alex_right.mcal"),
    "an operator's own pair, each file for the other hand": ("Alex_right.mcal", "Alex_left.mcal"),
    "an operator's pair written by its numbers": ("Jos.e9-_left.mcal", "Jos.e9-_right.mcal"),
    "an operator's left file beside the attempt's right": ("Sam_left.mcal", f"{FIRST}_right.mcal"),
    "the attempt's left beside an operator's right file": (f"{FIRST}_left.mcal", "Sam_right.mcal"),
    "two different attempts": (f"{FIRST}_left.mcal", f"{SECOND}_right.mcal"),
    "one attempt, each file for the other hand": (f"{FIRST}_right.mcal", f"{FIRST}_left.mcal"),
    "the attempt's left file for both hands": (f"{FIRST}_left.mcal", f"{FIRST}_left.mcal"),
    "a digit short of an attempt's": ("cal-0a1b2c3d4e5_left.mcal", "cal-0a1b2c3d4e5_right.mcal"),
    "a digit past an attempt's": ("cal-0a1b2c3d4e5f0_left.mcal", "cal-0a1b2c3d4e5f0_right.mcal"),
    "capitals in the digits": ("cal-0A1B2C3D4E5F_left.mcal", "cal-0A1B2C3D4E5F_right.mcal"),
    "a letter that is no digit": ("cal-0a1b2c3d4e5g_left.mcal", "cal-0a1b2c3d4e5g_right.mcal"),
    "something after the hand": (f"{FIRST}_left.mcal.mcal", f"{FIRST}_right.mcal.mcal"),
}


@pytest.mark.parametrize("named", list(_NOT_ONE_ATTEMPTS))
def test_a_result_whose_files_are_not_those_of_one_calibration_attempt_is_refused_and_nothing_is_changed(
    tmp_path, named
):
    others = _others(tmp_path)
    pair = g.pair_for("Alex")
    (tmp_path / pair.left).write_bytes(OLD["left"])
    (tmp_path / pair.right).write_bytes(OLD["right"])
    _made(tmp_path, FIRST)
    _made(tmp_path, SECOND, NEWER)
    left, right = _NOT_ONE_ATTEMPTS[named]
    for name in (left, right):
        if not (tmp_path / name).exists():
            (tmp_path / name).write_bytes(b"named by the result")
    before = _contents(tmp_path)
    with pytest.raises(g.SaveError) as refused:
        g.save(tmp_path, pair, {"left": left, "right": right})
    assert str(refused.value) == g.NOT_AN_ATTEMPT
    assert _contents(tmp_path) == before and before.items() >= others.items()


def test_a_result_that_names_no_file_of_the_folder_at_all_is_refused_as_not_an_attempts(tmp_path):
    pair, made = g.pair_for("Alex"), _made(tmp_path)
    outside = tmp_path.parent / "outside.mcal"
    outside.write_bytes(b"elsewhere")
    before = _contents(tmp_path)
    for name in ("../outside.mcal", str(outside), f"../{made['left']}", f"{made['left']}\n", "", None, 5):
        with pytest.raises(g.SaveError) as refused:
            g.save(tmp_path, pair, {"left": name, "right": made["right"]})
        assert str(refused.value) == g.NOT_AN_ATTEMPT
    for names in ({}, {"left": made["left"]}, {"right": made["right"]}):
        with pytest.raises(g.SaveError) as refused:
            g.save(tmp_path, pair, names)
        assert str(refused.value) == g.NOT_AN_ATTEMPT
    assert _contents(tmp_path) == before and outside.read_bytes() == b"elsewhere"


def test_a_link_or_a_folder_under_one_of_the_operators_names_is_not_replaced(tmp_path):
    pair, made = g.pair_for("Alex"), _made(tmp_path)
    victim = tmp_path.parent / "victim.mcal"
    victim.write_bytes(b"not the folder's")
    (tmp_path / pair.left).symlink_to(victim)
    with pytest.raises(g.SaveError) as refused:
        g.save(tmp_path, pair, made)
    assert str(refused.value) == g.NOT_SAVED.format(operator="Alex")
    (tmp_path / pair.left).unlink()
    (tmp_path / pair.left).mkdir()
    with pytest.raises(g.SaveError):
        g.save(tmp_path, pair, made)
    assert victim.read_bytes() == b"not the folder's" and _dot_files(tmp_path) == []
    assert sorted(made.values()) == sorted(name for name in os.listdir(tmp_path) if name.startswith("cal-"))


def test_a_name_that_cannot_be_examined_is_not_replaced(tmp_path, monkeypatch):
    pair, made = g.pair_for("Alex"), _made(tmp_path)
    (tmp_path / pair.left).write_bytes(OLD["left"])
    real = os.lstat

    def refuse(path, *args, **kwargs):
        if Path(path).name == pair.left:
            raise PermissionError("denied")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", refuse)
    with pytest.raises(g.SaveError) as refused:
        g.save(tmp_path, pair, made)
    assert str(refused.value) == g.NOT_SAVED.format(operator="Alex")


@pytest.mark.parametrize("planted", [".Alex_left.mcal.new", ".Alex_right.mcal.previous", ".Alex.glove-save.part"])
def test_a_link_planted_under_a_working_name_is_removed_and_never_written_through(tmp_path, planted):
    pair, made = g.pair_for("Alex"), _made(tmp_path)
    (tmp_path / pair.left).write_bytes(OLD["left"])
    (tmp_path / pair.right).write_bytes(OLD["right"])
    victim = tmp_path.parent / "victim.txt"
    victim.write_bytes(b"not the folder's")
    (tmp_path / planted).symlink_to(victim)
    g.save(tmp_path, pair, made)
    assert victim.read_bytes() == b"not the folder's"
    assert _contents(tmp_path) == {pair.left: NEW["left"], pair.right: NEW["right"]}


def test_a_working_file_is_never_created_through_a_link_that_appears_under_its_name(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"kept")
    (tmp_path / "working").symlink_to(victim)
    with pytest.raises(FileExistsError):
        g._write_new(tmp_path / "working", b"overwritten")
    (tmp_path / "source").symlink_to(victim)
    with pytest.raises(OSError):
        g._copy_new(tmp_path / "source", tmp_path / "copy")
    assert victim.read_bytes() == b"kept" and not (tmp_path / "copy").exists()


@pytest.mark.parametrize("kind", ["folder", "link", "other words", "not text"])
def test_a_marker_that_is_not_this_tools_own_refuses_the_save_and_leaves_the_pair_usable(tmp_path, kind):
    pair, made = g.pair_for("Alex"), _made(tmp_path)
    (tmp_path / pair.left).write_bytes(OLD["left"])
    (tmp_path / pair.right).write_bytes(OLD["right"])
    marker = tmp_path / ".Alex.glove-save"
    if kind == "folder":
        marker.mkdir()
    elif kind == "link":
        marker.symlink_to(tmp_path / pair.left)
    else:
        marker.write_bytes(b"left sideways" if kind == "other words" else b"\xff\xfe")
    before = {name: (tmp_path / name).read_bytes() for name in (pair.left, pair.right, *made.values())}
    with pytest.raises(g.SaveError) as refused:
        g.save(tmp_path, pair, made)
    assert str(refused.value) == g.NOT_SAVED.format(operator="Alex")
    assert {name: (tmp_path / name).read_bytes() for name in before} == before
    # Both files are there, so the pair is whole, whatever stands under the marker's name.
    assert _verdicts(tmp_path) == ("OLD", "OLD")


def test_on_a_disk_that_folds_case_a_save_never_writes_over_another_operators_pair(tmp_path, monkeypatch):
    (tmp_path / "Alex_left.mcal").write_bytes(OLD["left"])
    (tmp_path / "Alex_right.mcal").write_bytes(OLD["right"])
    made = _made(tmp_path)
    _fold_case(monkeypatch, tmp_path)
    before = _contents(tmp_path)
    with pytest.raises(g.SaveError) as refused:
        g.save(tmp_path, g.pair_for("alex"), made)
    assert str(refused.value) == f"{g.CASE_CLASH.format(operator='alex')}; nothing was saved"
    assert "differ from alex's only in capital and small letters" in str(refused.value)
    assert _contents(tmp_path) == before


@pytest.mark.parametrize("start", STARTS)
def test_a_failure_at_any_step_leaves_the_pair_as_it_was_and_never_a_new_file_beside_an_old_one(
    tmp_path, start, no_waiting_for_the_disk
):
    steps = _steps(tmp_path, start)
    for at, step in enumerate(steps):
        folder = tmp_path / f"{start}-fails-{at}"
        _seed(folder, start)
        before, files = _verdicts(folder), _contents(folder)
        try:
            with _stepping(at, OSError(5, f"injected at {step}")):
                _save(folder)
        except g.SaveError as unsaved:
            # Whatever failed, the pair and the attempt's files are what they were, and nothing is left over.
            assert str(unsaved) == g.NOT_SAVED.format(operator="Alex"), step
            assert _contents(folder) == files, step
        else:
            # Only tidying can fail without failing the save: the pair is in place.
            assert _verdicts(folder) == ("NEW", "NEW"), step
        assert "MIXED" not in _verdicts(folder) and _verdicts(folder)[0] in (before[0], "NEW"), step


@pytest.mark.parametrize("start", STARTS)
def test_a_save_that_dies_at_any_step_leaves_a_pair_that_is_whole_or_refused_for_every_reader(
    tmp_path, start, no_waiting_for_the_disk
):
    steps = _steps(tmp_path, start)
    for at, step in enumerate(steps):
        folder = tmp_path / f"{start}-dies-{at}"
        _seed(folder, start)
        before = _verdicts(folder)
        with pytest.raises(_Died), _stepping(at, _Died()):
            _save(folder)
        # Never a new file beside an old one, for a reader that knows of the marker and for one that does not.
        for verdict in _verdicts(folder):
            assert verdict in (before[0], "NEW", "refused"), (step, verdict)
        # The files there were before are still in the folder, under their names or the names they were kept as.
        held = [entry.read_bytes() for entry in folder.iterdir()]
        for side in g.SIDES:
            if start in ("pair", f"{side} only") and _verdicts(folder)[0] != "NEW":
                assert OLD[side] in held, step
        # A calibration saved after it goes through, and leaves nothing behind but its pair.
        again = tmp_path / f"{start}-dies-{at}-then-saved"
        shutil.copytree(folder, again)
        _save(again, SECOND)
        assert _verdicts(again) == ("NEWER", "NEWER") and _dot_files(again) == [], step
        # ... and that later save, dying at each of its own steps, leaves no mixed pair either.
        with _stepping() as later:
            trial = tmp_path / f"{start}-dies-{at}-count"
            shutil.copytree(folder, trial)
            _save(trial, SECOND)
        for second in range(len(later)):
            twice = tmp_path / f"{start}-dies-{at}-{second}"
            shutil.copytree(folder, twice)
            with pytest.raises(_Died), _stepping(second, _Died()):
                _save(twice, SECOND)
            assert "MIXED" not in _verdicts(twice), (step, later[second])
            shutil.rmtree(twice)
        shutil.rmtree(trial)
        shutil.rmtree(again)


def test_a_save_that_died_between_its_renames_is_undone_by_the_next_one_which_then_fails_without_loss(
    tmp_path, monkeypatch
):
    steps = _steps(tmp_path, "pair")
    # Die once the new left file is in place: the right file there was has been moved aside.
    at = steps.index("_rename Alex_left.mcal") + 1
    folder = tmp_path / "died"
    _seed(folder, "pair")
    with pytest.raises(_Died), _stepping(at, _Died()):
        _save(folder)
    assert _verdicts(folder) == ("refused", "refused")
    assert (folder / "Alex_left.mcal").read_bytes() == NEW["left"] and not (folder / "Alex_right.mcal").exists()
    assert g.choose("Alex", _catalog_of(folder), g.look(folder, g.pair_for("Alex"))).problem == g.CUT_SHORT.format(
        operator="Alex"
    )
    # The next save first puts the old pair back, so when it fails in turn the operator has that pair again.
    monkeypatch.setattr(g, "_copy_new", lambda source, destination: (_ for _ in ()).throw(OSError(28, "full")))
    with pytest.raises(g.SaveError) as refused:
        _save(folder, SECOND)
    assert str(refused.value) == g.NOT_SAVED.format(operator="Alex")
    assert _verdicts(folder) == ("OLD", "OLD") and _dot_files(folder) == []


def test_a_save_that_cannot_be_undone_says_so_and_still_leaves_no_mixed_pair(tmp_path, monkeypatch):
    folder = tmp_path / "gloves"
    _seed(folder, "pair")
    real = g._rename
    failing = {"Alex_right.mcal"}

    def rename(source, destination):
        # The new right file cannot be placed, and the old one cannot be put back either.
        if Path(destination).name in failing:
            raise OSError(5, "input/output error")
        real(source, destination)

    monkeypatch.setattr(g, "_rename", rename)
    with pytest.raises(g.SaveError) as refused:
        _save(folder)
    assert str(refused.value) == g.NOT_UNDONE.format(operator="Alex")
    assert _verdicts(folder) == ("refused", "refused")
    # Once the folder can be written again, the next save puts the old pair back before it does anything else.
    failing.clear()
    monkeypatch.setattr(g, "_copy_new", lambda source, destination: (_ for _ in ()).throw(OSError(28, "full")))
    with pytest.raises(g.SaveError) as refused:
        _save(folder, SECOND)
    assert str(refused.value) == g.NOT_SAVED.format(operator="Alex")
    assert _verdicts(folder) == ("OLD", "OLD")


def test_a_cut_short_save_that_cannot_be_put_right_refuses_the_next_save(tmp_path, monkeypatch):
    steps = _steps(tmp_path, "pair")
    folder = tmp_path / "died"
    _seed(folder, "pair")
    with pytest.raises(_Died), _stepping(steps.index("_rename Alex_left.mcal") + 1, _Died()):
        _save(folder)
    monkeypatch.setattr(g, "_rename", lambda source, destination: (_ for _ in ()).throw(OSError(30, "read-only")))
    with pytest.raises(g.SaveError) as refused:
        _save(folder, SECOND)
    assert str(refused.value) == g.NOT_UNDONE.format(operator="Alex")
    assert "MIXED" not in _verdicts(folder)


def test_a_file_left_over_that_cannot_be_removed_does_not_fail_a_save_that_put_the_pair_in_place(
    tmp_path, monkeypatch
):
    folder = tmp_path / "gloves"
    _seed(folder, "pair")
    real = g._remove

    def remove(path):
        if Path(path).name.startswith(FIRST):
            raise PermissionError("denied")
        real(path)

    monkeypatch.setattr(g, "_remove", remove)
    _save(folder)
    assert _verdicts(folder) == ("NEW", "NEW") and _dot_files(folder) == []
    assert (folder / f"{FIRST}_left.mcal").exists()


def test_a_folder_whose_entries_cannot_be_made_durable_still_takes_the_pair(tmp_path, monkeypatch):
    folder = tmp_path / "gloves"
    _seed(folder, "pair")
    real = os.open

    def open_refusing_directories(path, flags, *args, **kwargs):
        if Path(path) == folder:
            raise OSError("directories cannot be opened here")
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_refusing_directories)
    _save(folder)
    assert _verdicts(folder) == ("NEW", "NEW")


_CHILD = """
import os, sys
from pathlib import Path
from egocap_web import glove_pairs as g

folder, at = Path(sys.argv[1]), int(sys.argv[2])
reached = 0
for name in ("_write_new", "_copy_new", "_rename", "_remove"):
    def step(*args, _real=getattr(g, name)):
        global reached
        if reached == at:
            os._exit(9)
        reached += 1
        return _real(*args)
    setattr(g, name, step)
g.save(folder, g.pair_for("Alex"), {"left": "%s_left.mcal", "right": "%s_right.mcal"})
""" % (FIRST, FIRST)


def test_a_process_killed_at_a_step_leaves_the_folder_the_interrupted_save_of_these_tests_leaves(tmp_path):
    steps = _steps(tmp_path, "pair")
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONDONTWRITEBYTECODE": "1"}
    for at in range(len(steps)):
        killed, interrupted = tmp_path / f"killed-{at}", tmp_path / f"interrupted-{at}"
        _seed(killed, "pair")
        _seed(interrupted, "pair")
        child = subprocess.run([sys.executable, "-c", _CHILD, str(killed), str(at)], env=environment, check=False)
        assert child.returncode == 9
        with pytest.raises(_Died), _stepping(at, _Died()):
            _save(interrupted)
        assert _contents(killed) == _contents(interrupted), steps[at]


# --- a pair under the other spelling -----------------------------------------------------------------------------

OWN = ("Alex_left.mcal", "Alex_right.mcal")
#: The spelling that is read and never written: the name as it stands, then the hand with a capital letter.
OTHER = ("AlexLeft.mcal", "AlexRight.mcal")
THERE = {"left": b"THERE left", "right": b"THERE right"}


def _write(folder: Path, names: tuple[str, str], content: dict[str, bytes] = THERE) -> None:
    for name, side in zip(names, g.SIDES, strict=True):
        (folder / name).write_bytes(content[side])


def test_an_operator_with_only_a_pair_under_the_other_spelling_has_that_pair_chosen_and_it_is_usable():
    choice = g.choose("Alex", _entry(*OTHER, "Sam_left.mcal", "SamLeft.mcal"))
    assert choice.pair == g.Pair("Alex", *OTHER) == choice.expected
    assert choice.usable and choice.problem is None and choice.public is None and choice.definite
    assert choice.pair.to_json() == {"left": "AlexLeft.mcal", "right": "AlexRight.mcal"}
    assert g.pair_for("Alex", OTHER) == choice.pair != g.pair_for("Alex")
    # The name is the one takes carry, as it stands.
    carried = normalize_operator("  Alex   Kim ")
    assert g.pair_for(carried, ["Alex_KimLeft.mcal"]) == g.Pair(carried, "Alex_KimLeft.mcal", "Alex_KimRight.mcal")
    assert g.pair_for(carried, ["AlexKimLeft.mcal", "AlexLeft.mcal"]) == g.pair_for(carried)


def test_a_name_looked_at_with_no_catalog_in_hand_or_with_neither_spelling_offered_has_the_tools_own_names():
    own = g.Pair("Alex", *OWN)
    assert g.pair_for("Alex") == own
    assert g.pair_for("Alex", ()) == own
    assert g.pair_for("Alex", ["Sam_left.mcal", "SamLeft.mcal", "SamRight.mcal"]) == own
    # No answer names no file, so the names looked for are the ones a calibration would be saved under.
    assert g.choose("Alex", None).expected == own
    nothing = g.choose("Alex", _entry("SamLeft.mcal", "SamRight.mcal"))
    assert nothing.expected == own and nothing.problem == g.NO_PAIR.format(operator="Alex")


def test_with_a_pair_under_each_spelling_the_tools_own_names_win():
    choice = g.choose("Alex", _entry(*OWN, *OTHER))
    assert choice.pair == g.Pair("Alex", *OWN) and choice.usable


@pytest.mark.parametrize(
    ("listed", "have", "missing"),
    [
        (("Alex_left.mcal", "AlexRight.mcal"), "left", "Alex_right.mcal"),
        (("AlexLeft.mcal", "Alex_right.mcal"), "right", "Alex_left.mcal"),
        (("Alex_left.mcal", "AlexLeft.mcal", "AlexRight.mcal"), "left", "Alex_right.mcal"),
    ],
)
def test_one_file_of_each_spelling_is_never_a_pair_the_own_names_win_and_are_refused_as_one_side_missing(
    listed, have, missing
):
    choice = g.choose("Alex", _entry(*listed))
    assert choice.pair is None and choice.expected == g.Pair("Alex", *OWN)
    assert choice.problem == g.ONE_SIDE.format(have=have, operator="Alex", missing=missing)


@pytest.mark.parametrize(
    ("listed", "have", "missing"),
    [("AlexLeft.mcal", "left", "AlexRight.mcal"), ("AlexRight.mcal", "right", "AlexLeft.mcal")],
)
def test_one_file_alone_under_the_other_spelling_is_refused_naming_the_missing_file_of_that_spelling(
    listed, have, missing
):
    choice = g.choose("Alex", _entry(listed))
    assert choice.pair is None and choice.expected == g.Pair("Alex", *OTHER)
    assert choice.problem == g.ONE_SIDE.format(have=have, operator="Alex", missing=missing)
    assert choice.public == g.PUBLIC_PROBLEM


def test_an_own_name_file_the_capture_server_will_not_offer_keeps_the_own_names_and_is_refused_by_name(tmp_path):
    _write(tmp_path, OTHER)
    # An empty file is never offered; it is there all the same, and it is said, not passed over.
    (tmp_path / "Alex_right.mcal").write_bytes(b"")
    own = g.pair_for("Alex")
    seen = g.look(tmp_path, own)
    catalog = _catalog_of(tmp_path)
    assert set(catalog.mcal_files) == set(OTHER)
    assert g.pair_for("Alex", catalog.mcal_files, seen.present) == own
    choice = g.choose("Alex", catalog, seen)
    assert choice.pair is None and choice.expected == own
    assert choice.problem == g.NOT_OFFERED.format(names="Alex_right.mcal")
    # A reader that has the catalog alone knows of no such file, and reads the pair the catalog offers.
    assert g.choose("Alex", catalog).pair == g.Pair("Alex", *OTHER)


@pytest.mark.parametrize(
    ("operator", "own"),
    [("Anne-Marie", "Anne.2d-Marie_left.mcal"), ("a.b", "a.2e-b_left.mcal"), ("0-x", "0.2d-x_left.mcal")],
)
def test_a_name_that_needs_encoding_is_not_looked_for_under_the_other_spelling_though_the_capture_server_lists_it(
    operator, own
):
    plain = (f"{operator}Left.mcal", f"{operator}Right.mcal")
    # The capture server admits these names and offers such files; a name that is written out has one spelling.
    assert all(p.is_mcal_name(name) for name in plain)
    choice = g.choose(operator, _entry(*plain))
    assert choice.pair is None and choice.expected == g.pair_for(operator) and choice.expected.left == own
    assert choice.problem == g.NO_PAIR.format(operator=operator)


@pytest.mark.parametrize("operator", ["José", "_x", "李雷", "Alex Kim"])
def test_a_name_no_file_name_can_carry_as_it_stands_has_the_tools_own_names_alone(operator):
    plain = [f"{operator}Left.mcal", f"{operator}Right.mcal"]
    assert not any(p.is_mcal_name(name) for name in plain)
    assert g.pair_for(operator, plain) == g.pair_for(operator)


def test_a_name_that_composes_to_plain_letters_is_read_under_its_composed_spelling():
    # The kelvin sign composes to the letter K, so the name is Kim for the files under either spelling.
    typed = "Kim"
    assert _composed(typed) == "Kim" != typed
    choice = g.choose(typed, _entry("KimLeft.mcal", "KimRight.mcal"))
    assert choice.pair == g.Pair(typed, "KimLeft.mcal", "KimRight.mcal") and choice.pair.operator == typed
    assert g.pair_for(typed, ["Kim_left.mcal", "KimLeft.mcal"]) == g.Pair(typed, "Kim_left.mcal", "Kim_right.mcal")


def test_the_longest_name_is_read_under_the_other_spelling_and_a_longer_one_has_no_files_under_either():
    longest = "x" * g.MAX_ENCODED_CHARS
    plain = (f"{longest}Left.mcal", f"{longest}Right.mcal")
    assert g.choose(longest, _entry(*plain)).pair == g.Pair(longest, *plain)
    # One letter more: the capture server would still admit the plain names, but this tool could never save
    # a calibration for the name, and a name without files of its own has none at all.
    longer = longest + "x"
    plain = (f"{longer}Left.mcal", f"{longer}Right.mcal")
    assert all(p.is_mcal_name(name) for name in plain)
    assert g.pair_for(longer, plain) is None
    choice = g.choose(longer, _entry(*plain))
    assert choice.pair is None and choice.expected is None
    assert choice.problem == g.TOO_LONG.format(operator=longer)
    # And one more again is a name the capture server admits under no spelling.
    assert not p.is_mcal_name(f"{longer}xRight.mcal") and g.pair_for(longer + "x", ()) is None


def test_a_pair_under_the_other_spelling_has_no_marker_and_its_file_the_capture_server_refuses_is_said_by_name(
    tmp_path,
):
    _write(tmp_path, OTHER)
    pair = g.pair_for("Alex", OTHER)
    # A save under the tool's own names that was cut short before it placed a file, and files named as a
    # marker of the other spelling would be: neither is a save of this pair, which is never written.
    for name in (".Alex.glove-save", ".AlexLeft.mcal.glove-save", ".AlexLeft.glove-save", ".AlexRight.glove-save"):
        (tmp_path / name).write_text("left right")
    (tmp_path / "AlexRight.mcal").write_bytes(b"")
    seen = g.look(tmp_path, pair)
    assert seen == g.FolderLook(frozenset(OTHER))
    choice = g.choose("Alex", _catalog_of(tmp_path), seen)
    assert choice.expected == pair and choice.problem == g.NOT_OFFERED.format(names="AlexRight.mcal")
    # With the file gone the pair lacks a side, and that is what is said: nothing of it was cut short.
    (tmp_path / "AlexRight.mcal").unlink()
    seen = g.look(tmp_path, pair)
    assert seen == g.FolderLook(frozenset({"AlexLeft.mcal"}))
    assert g.choose("Alex", _catalog_of(tmp_path), seen).problem == g.ONE_SIDE.format(
        have="left", operator="Alex", missing="AlexRight.mcal"
    )
    # The own names' marker still tells of their own save.
    assert g.look(tmp_path, g.pair_for("Alex")) == g.FolderLook(cut_short=True)


def test_on_a_disk_that_folds_case_a_pair_under_the_other_spelling_clashes_as_any_other_pair_does(
    tmp_path, monkeypatch
):
    (tmp_path / "alexLeft.mcal").write_bytes(b"alex left")
    (tmp_path / "AlexRight.mcal").write_bytes(b"Alex right")
    _fold_case(monkeypatch, tmp_path)
    catalog = _entry("alexLeft.mcal", "AlexRight.mcal")
    pair = g.pair_for("alex", catalog.mcal_files)
    assert pair == g.Pair("alex", "alexLeft.mcal", "alexRight.mcal")
    seen = g.look(tmp_path, pair)
    assert seen == g.FolderLook(frozenset({"alexLeft.mcal"}), clash=True)
    choice = g.choose("alex", catalog, seen)
    assert choice.pair is None and choice.problem == g.CASE_CLASH.format(operator="alex")


def test_a_pair_under_the_other_spelling_is_never_written_a_save_under_its_names_is_refused_and_changes_nothing(
    tmp_path,
):
    others = _others(tmp_path)
    _write(tmp_path, OTHER)
    made = _made(tmp_path)
    before = _contents(tmp_path)
    with _stepping() as reached, pytest.raises(g.SaveError) as refused:
        g.save(tmp_path, g.pair_for("Alex", OTHER), made)
    assert str(refused.value) == g.NOT_SAVED.format(operator="Alex")
    assert reached == [] and _contents(tmp_path) == before
    assert before.items() >= others.items()


def test_a_save_beside_a_pair_under_the_other_spelling_leaves_its_two_files_as_they_are_and_the_own_names_then_win(
    tmp_path,
):
    _write(tmp_path, OTHER)
    found = g.choose("Alex", _catalog_of(tmp_path), g.look(tmp_path, g.pair_for("Alex", OTHER)))
    assert found.pair == g.Pair("Alex", *OTHER)
    # The pair a calibration is saved as is the one a name has with no catalog in hand.
    own = g.pair_for("Alex")
    with _stepping() as reached:
        g.save(tmp_path, own, _made(tmp_path))
    assert _contents(tmp_path) == {
        "AlexLeft.mcal": THERE["left"],
        "AlexRight.mcal": THERE["right"],
        "Alex_left.mcal": NEW["left"],
        "Alex_right.mcal": NEW["right"],
    }
    # No step of the save was about either file of the other spelling.
    assert not [step for step in reached if "AlexLeft" in step or "AlexRight" in step]
    catalog = _catalog_of(tmp_path)
    seen = g.look(tmp_path, g.pair_for("Alex", catalog.mcal_files))
    assert g.choose("Alex", catalog, seen).pair == own
