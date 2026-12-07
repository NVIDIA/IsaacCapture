# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What a calibration file says of how it came to be.

Every calibration file this project's tools write states the layout it is written in, what made it, how its
solve was graded and the rule under which it may be installed, and, once installed, from when it is the
station's calibration and which file it replaced. All of it is added beside the keys a file already had: a
file from before these keys existed, or from another tool, reads as it always did, and a reader that knows
none of them loses nothing.

Nothing here names the machine: no host, no account and no path. The operator who installed a file is in the
station's ledger, not in the file, which is copied into every session.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from importlib import metadata
from typing import Any

#: The layout of the calibration files this build writes, stated by each file under ``schema_version``. Raised
#: when a key a reader depends on changes its meaning or goes; adding a key does not raise it.
SCHEMA_VERSION = 1
SCHEMA_VERSION_KEY = "schema_version"
#: The largest layout number read as itself. A file can state a number of any length; one beyond this is read
#: as this, which is newer than any layout this software will have, and is never printed.
LAYOUT_CEILING = 1_000_000
#: A number written as text in plain digits: a sign, a fraction part and an exponent are taken, as another
#: tool's writer may put them, and nothing a number parser would also accept (names, underscores, other scripts).
_NUMBER_TEXT = re.compile(r"\+?(?P<digits>\d+\.?\d*|\.\d+)(?:[eE](?P<exponent>[+-]?\d+))?", re.ASCII)
#: The key every other statement here is kept under, so that a file's own keys stay as they were.
PROVENANCE_KEY = "provenance"
#: The distribution the tools ship in; its version is the version of whatever solved a file.
SOFTWARE = "egocap"

#: The solvers that make calibration files, as a file names them.
CAMERA_CALIBRATION = "camera_calibration"
WRIST_OFFSET_FIT = "wrist_offset_fit"
CAMERA_LATENCY_MEASUREMENT = "camera_latency_measurement"
_TOOLS = (CAMERA_CALIBRATION, WRIST_OFFSET_FIT, CAMERA_LATENCY_MEASUREMENT)
#: The grades a solve is given (grading.py); a kind of calibration that is not graded states a null.
_GRADES = ("excellent", "acceptable", "bad")
#: What a statement's ``evidence`` may hold: per hand, the figures an install rule was held against. A closed
#: set, so that nothing a caller happens to pass is written into a file every session copies.
EVIDENCE_HANDS = ("left", "right")
EVIDENCE_FIGURES = (
    "rms_px",
    "clicks",
    "frames",
    "at_translation_limit",
    "fingertip_sigma_mm",
    "view_turn_deg",
    "held_out_px",
)
#: The longest install rule written; the rules are a sentence or two.
_MAX_RULE_CHARS = 300


def software_version() -> str:
    """The installed version of this software, or ``unknown`` where it runs without being installed."""
    try:
        return metadata.version(SOFTWARE)
    except metadata.PackageNotFoundError:
        return "unknown"


def _figure(value: Any) -> tuple[bool, Any]:
    """Whether ``value`` is a figure, and the figure as a strict JSON reader takes it: a number that is not
    finite becomes a null."""
    if isinstance(value, (bool, int)):
        return True, value
    if isinstance(value, float):
        return True, value if math.isfinite(value) else None
    return False, None


def _closed_evidence(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """``evidence`` as a statement holds it: per hand a null or its known figures, and nothing else."""
    stated: dict[str, Any] = {}
    for hand in EVIDENCE_HANDS:
        if hand not in evidence:
            continue
        given = evidence[hand]
        if given is None:
            # A hand whose offset was not fitted this time says so with a null.
            stated[hand] = None
        elif isinstance(given, Mapping):
            figures = ((key, _figure(given[key])) for key in EVIDENCE_FIGURES if key in given)
            stated[hand] = {key: figure for key, (usable, figure) in figures if usable}
    return stated


def stamp(
    record: dict[str, Any],
    *,
    tool: str,
    grade: str | None = None,
    install_rule: str | None = None,
    evidence: Mapping[str, Any] | None = None,
) -> None:
    """State in ``record`` its layout, what made it, how it was graded and the rule it may be installed
    under. In place, beside the record's own keys, which are left as they are.

    ``tool`` is the solver. ``grade`` is the solve's grade, None for a kind of calibration that has none.
    ``install_rule`` is the rule in words. ``evidence`` is what the rule was held against, when the record's
    own keys do not already say it.

    What is written is a closed set whatever is passed: the solver and the grade are ones this module knows
    (``ValueError`` otherwise, with ``record`` unchanged), the rule is one bounded line, and of ``evidence``
    only each hand's known figures are kept.
    """
    if tool not in _TOOLS:
        raise ValueError(f"a calibration file is made by one of {', '.join(_TOOLS)}")
    if grade is not None and grade not in _GRADES:
        raise ValueError(f"a grade is one of {', '.join(_GRADES)}, or none")
    if install_rule is not None and not isinstance(install_rule, str):
        raise ValueError("an install rule is a sentence, or none")
    statement: dict[str, Any] = {
        "producer": {"software": SOFTWARE, "version": software_version(), "tool": tool},
        "grade": grade,
        # One line: the rule is shown as a sentence, and a file is no place for a caller's paragraphs.
        "install_rule": None if install_rule is None else " ".join(install_rule.split())[:_MAX_RULE_CHARS],
    }
    if evidence is not None:
        statement["evidence"] = _closed_evidence(evidence)
    record[SCHEMA_VERSION_KEY] = SCHEMA_VERSION
    record[PROVENANCE_KEY] = statement


def with_validity(
    record: Mapping[str, Any], *, valid_from: str, supersedes: Mapping[str, Any] | None
) -> dict[str, Any]:
    """``record`` as an install writes it: stating from when it is the station's calibration and which file
    it replaced. A copy; the caller's record is left as it was.

    A file is never rewritten once installed, since sessions hold its hash. It is superseded by the next file
    installed under its name, which names it here by the hash of its bytes; None when it replaced nothing.
    A record with no statement yet (one another tool made) gains one that holds only this.
    """
    statement = record.get(PROVENANCE_KEY)
    # What another tool left under the key and is no object cannot hold the stamp; an install states its own.
    statement = dict(statement) if isinstance(statement, dict) else {}
    statement["validity"] = {
        "valid_from": valid_from,
        "supersedes": None if supersedes is None else dict(supersedes),
    }
    return {**record, PROVENANCE_KEY: statement}


def without_validity(record: Mapping[str, Any]) -> dict[str, Any]:
    """``record`` without what only an install states, for holding an installed file against the record it
    was installed from. A statement that held nothing else goes with it."""
    statement = record.get(PROVENANCE_KEY)
    if not isinstance(statement, dict) or "validity" not in statement:
        return dict(record)
    rest = {key: value for key, value in statement.items() if key != "validity"}
    bare = {key: value for key, value in record.items() if key != PROVENANCE_KEY}
    return {**bare, PROVENANCE_KEY: rest} if rest else bare


def _text(value: Any) -> str | None:
    """``value`` when it is text, else None: a file edited by hand can hold anything under any key."""
    return value if isinstance(value, str) else None


def _whole(text: str) -> int | None:
    """The whole number ``text`` writes out, of any length, held to :data:`LAYOUT_CEILING`; None when the text
    is no number or the number is not whole."""
    written = _NUMBER_TEXT.fullmatch(text.strip())
    if written is None:
        return None
    try:
        # Exact at any length: a float would round, and a whole number of thousands of digits has no int().
        number = Decimal(written.group(0))
    except InvalidOperation:
        # Only an exponent beyond what any number type holds is left to fail. Such a number is past the
        # ceiling when it is not zero and its exponent is not negative, and is no layout otherwise.
        grows = not (written.group("exponent") or "-").startswith("-")
        return LAYOUT_CEILING if grows and written.group("digits").strip("0.") else None
    if number != number.to_integral_value():
        return None
    return int(min(number, LAYOUT_CEILING))


def _layout(value: Any) -> int | None:
    """The layout number a file states under ``schema_version``, however it wrote the number: a whole number,
    a float with a whole value, or either of them as text. None for anything else, which states no layout.

    Another tool, or a hand, writes a number its own way; a newer layout read as "none stated" would be read
    as the layout before the key existed. A number beyond :data:`LAYOUT_CEILING` is read as the ceiling: it
    is newer than this build reads whatever it is, and a file must not be able to make a reader fail, or a
    sentence endless, by the length of a number.
    """
    # A bool is a whole number to Python, and no layout is version True.
    if type(value) is int:
        return min(value, LAYOUT_CEILING)
    if isinstance(value, float) and math.isfinite(value) and value == int(value):
        return min(int(value), LAYOUT_CEILING)
    if isinstance(value, str):
        return _whole(value)
    return None


def read(record: Mapping[str, Any]) -> dict[str, Any]:
    """What a calibration file's record states of how it came to be, whatever it holds.

    Every field is present: the schema version (a whole number or None, read from however the file wrote the
    number and held to :data:`LAYOUT_CEILING`), the producer's software, version and tool, the grade, the
    install rule, and the time it stands
    from, each text or None. A file from before these keys existed gives None throughout. The text is as the
    file holds it; a caller that shows it makes it fit to show.
    """
    statement = record.get(PROVENANCE_KEY)
    statement = statement if isinstance(statement, dict) else {}
    producer = statement.get("producer")
    producer = producer if isinstance(producer, dict) else {}
    validity = statement.get("validity")
    validity = validity if isinstance(validity, dict) else {}
    return {
        SCHEMA_VERSION_KEY: _layout(record.get(SCHEMA_VERSION_KEY)),
        "software": _text(producer.get("software")),
        "version": _text(producer.get("version")),
        "tool": _text(producer.get("tool")),
        "grade": _text(statement.get("grade")),
        "install_rule": _text(statement.get("install_rule")),
        "valid_from": _text(validity.get("valid_from")),
    }


def newer_layout(record: Mapping[str, Any]) -> str | None:
    """How the layout a calibration file's ``record`` states is named in a sentence, when it is newer than
    this build reads: ``layout 2``. None when this build reads the file.

    A file that states no layout, or anything that is not a layout number, is read as the files written
    before the key existed are. A number at the ceiling is named without being printed.
    """
    version = read(record)[SCHEMA_VERSION_KEY]
    if version is None or version <= SCHEMA_VERSION:
        return None
    return f"layout {version}" if version < LAYOUT_CEILING else "a layout far newer than any this software knows"


def layout_problem(record: Mapping[str, Any], name: str) -> str | None:
    """Why the calibration file ``name``, whose content is ``record``, cannot be read by this build; None
    when it can.

    Only a file that states a layout newer than this build writes (:func:`newer_layout`): its keys may no
    longer mean what a reader here takes them to mean. The sentence is written for an operator.
    """
    newer = newer_layout(record)
    if newer is None:
        return None
    return (
        f"{name} is written in {newer}, and this software reads up to layout {SCHEMA_VERSION}: "
        "update the software, or calibrate again with this one"
    )
