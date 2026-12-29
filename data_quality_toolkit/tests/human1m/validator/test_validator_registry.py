# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The rule registry: emitted codes are registered once, the reference is generated, levels match the plan."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from data_quality_toolkit.human1m.writer.validator import RULES, rules
from vsupport import INVENTORY, LEVELS, PLAN_LEVELS

WRITER = Path(rules.__file__).resolve().parents[1]
VALIDATOR = Path(rules.__file__).resolve().parent
CODE = re.compile(r"^(?!observation\.state\.)[a-z_]+(\.[a-z_]+)+$")  # observation.state.* are field names
#: Call targets whose first or second positional string is a finding code.
EMITTERS = {
    "emit",
    "_emit",
    "_refuse",
    "_flag",
    "refuse",
    "block",
    "_block",
    "_warn",
    "once",
    "finding",
    "Issue",
    "err",
}
EMIT_DYNAMIC_PREFIX = "backfill."


def _sources():
    return sorted([*WRITER.glob("*.py"), *VALIDATOR.glob("*.py")])


def _is_code(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and bool(CODE.match(node.value))


def _callee(node: ast.Call) -> str:
    return node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")


def emitted_codes() -> tuple[dict[str, set[str]], set[str]]:
    """``({code: files}, dynamic prefixes)`` for every code literal passed to an emitting call."""
    found: dict[str, set[str]] = {}
    prefixes: set[str] = set()
    for path in _sources():
        if path.name in ("rules.py", "__main__.py"):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            is_check_input = (  # ("check ID", "confidence") names a skipped check, not a finding
                isinstance(node, ast.Tuple)
                and len(node.elts) == 2
                and isinstance(node.elts[1], ast.Constant)
                and node.elts[1].value in ("confidence", "mask")
            )
            if isinstance(node, ast.Tuple) and node.elts and _is_code(node.elts[0]) and not is_check_input:
                found.setdefault(node.elts[0].value, set()).add(path.name)
            if not isinstance(node, ast.Call) or _callee(node) not in EMITTERS:
                continue
            for arg in node.args[:3]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and CODE.match(arg.value):
                    found.setdefault(arg.value, set()).add(path.name)
                elif isinstance(arg, ast.JoinedStr) and isinstance(arg.values[0], ast.Constant):
                    if re.fullmatch(r"[a-z_]+\.", str(arg.values[0].value)):  # a code prefix, not message text
                        prefixes.add(arg.values[0].value)
    return found, prefixes


def test_every_emitted_code_is_registered():
    found, prefixes = emitted_codes()
    assert found, "the scan found no emitting call"
    assert {"writer.io_failed", "video.capture_failed", "tracking.freeze", "shard.schema"} <= set(found)
    assert [code for code in found if code not in RULES] == []
    assert prefixes <= {EMIT_DYNAMIC_PREFIX}, prefixes


def test_dynamic_backfill_codes_are_registered_for_every_key():
    """``Issue(f"backfill.{key}")`` is dynamic: every key the metadata check loops over is registered."""
    from data_quality_toolkit.human1m.writer import checks

    source = ast.parse(Path(checks.__file__).read_text())
    required = set()
    for node in ast.walk(source):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "required" for t in node.targets):
            required |= {e.value for e in node.value.elts}
        if isinstance(node, ast.Call) and _callee(node) == "append" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and arg.value == "task_diversity_id":
                required.add(arg.value)
    assert {"rig_id", "task", "country", "task_diversity_id"} <= required
    backfill = {c.removeprefix("backfill.") for c in RULES if c.startswith("backfill.")}
    assert required <= backfill
    assert {"calibration", "extrinsics"} <= backfill


def test_every_registered_code_is_emitted_by_the_sources():
    found, _ = emitted_codes()
    dead = [c for c in RULES if c not in found and not c.startswith(EMIT_DYNAMIC_PREFIX)]
    assert dead == []


def test_registry_entries_are_well_formed():
    assert len(RULES) == len({r.code for r in RULES.values()})
    for code, rule in RULES.items():
        assert rule.code == code and CODE.match(code), code
        assert rule.level in LEVELS, code  # exactly one minimum level, drawn from the cumulative order
        assert rule.severity in ("info", "warning", "error")
        assert rule.outcomes and len(set(rule.outcomes)) == len(rule.outcomes)
        for phase, effect in rule.outcomes:
            assert phase in ("declaration", "observation", "video", "episode_close", "shard_close")
            assert effect in ("continues", "input_rejected", "publication_blocked")
            assert (effect == "continues") == (rule.severity in ("info", "warning")), code
        assert rule.version >= 1 and rule.trigger


def test_levels_are_ordered_and_cumulative():
    assert rules.LEVELS == LEVELS == ("integrity", "capture", "audit")
    assert rules.DEFAULT_LEVEL == "integrity"
    assert [rules.level_rank(level) for level in LEVELS] == [0, 1, 2]
    for bad in ("full", None, 1, "", "Capture"):
        with pytest.raises(ValueError):
            rules.level_rank(bad)


# -- the generated reference ---------------------------------------------------------------------------------
LEVEL_TITLES = [f"{level.capitalize()} rules" for level in LEVELS]


def _reference() -> str:
    return rules.render_reference_rst()


def _entries(text: str) -> dict[str, tuple[str, str]]:
    """``{code: (level section it sits under, its entry text)}`` for every ``^``-underlined entry."""
    out: dict[str, tuple[str, str]] = {}
    level = ""
    lines = text.splitlines()
    starts = []
    for i in range(1, len(lines)):
        underline = lines[i]
        if (
            underline
            and set(underline) <= {"-", "~", "^"}
            and len(underline) == len(lines[i - 1])
            and lines[i - 1]
        ):
            starts.append((i - 1, lines[i - 1], underline[0]))
    for n, (i, title, char) in enumerate(starts):
        if char == "-":
            level = title
        elif char == "^":
            end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
            assert title not in out, f"{title} is listed twice"
            out[title] = (level, "\n".join(lines[i:end]))
    return out


def test_reference_lists_every_code_once_under_its_minimum_level():
    text = _reference()
    sections = [
        lines[i - 1]
        for lines in [text.splitlines()]
        for i in range(1, len(lines))
        if lines[i] and set(lines[i]) == {"-"} and len(lines[i]) == len(lines[i - 1])
    ]
    assert sections == LEVEL_TITLES
    entries = _entries(text)
    assert set(entries) == set(RULES)
    by_level = {level: [c for c in RULES if RULES[c].level == level] for level in LEVELS}
    assert list(entries) == [c for level in LEVELS for c in _family_order(by_level[level])]
    for code, (heading, _) in entries.items():
        assert heading == f"{RULES[code].level.capitalize()} rules", (
            code
        )  # only under the level that first runs it


def _family_order(codes: list[str]) -> list[str]:
    """The renderer groups a level's rules by family (first appearance), keeping RULES order inside each."""
    families = list(dict.fromkeys(RULES[c].family for c in codes))
    return [c for f in families for c in codes if RULES[c].family == f]


def test_each_level_intro_sentence_appears_once():
    text = _reference()
    for level in LEVELS:
        intro = rules.LEVEL_INTRO[level]
        assert text.count(intro) == 1, level
        title = f"{level.capitalize()} rules"
        assert f"{title}\n{'-' * len(title)}\n\n{intro}\n" in text, level


def test_reference_has_no_per_rule_level_line():
    text = _reference()
    assert "Minimum level" not in text
    assert not re.search(r"^\|", text, flags=re.M)
    assert not re.search(r"^- \*\*(Minimum )?[Ll]evel", text, flags=re.M)


def test_reference_entries_have_the_documented_bullets_in_order():
    order = ["Failure condition", "Why it matters", "Inputs", "Policy", "Callback parameters", "Example evidence"]
    for code, (_, block) in _entries(_reference()).items():
        bullets = re.findall(r"^- \*\*([^:*]+):\*\*", block, flags=re.M)
        expected = [b for b in order if b != "Why it matters" or RULES[code].why]
        assert bullets == expected, code
        assert f"``code`` ``{code}``" in block and f"``rule_version`` {RULES[code].version}" in block


def test_capture_and_audit_rules_with_a_consequence_say_why_it_matters():
    missing = [c for c, r in RULES.items() if r.level != "integrity" and not r.why]
    assert missing == []


def test_every_family_has_a_gloss_of_at_most_six_words():
    families = {r.family for r in RULES.values()}
    assert families == set(rules.GLOSSARY)
    text = _reference()
    for family, gloss in rules.GLOSSARY.items():
        assert 0 < len(gloss.split()) <= 6, (family, gloss)
        assert f"{family}\n{'~' * len(family)}\n\n*{gloss}.*\n" in text
    for rule in RULES.values():
        assert rule.gloss == rules.GLOSSARY[rule.family]


def test_thresholds_table_names_every_threshold_in_order_with_its_unit():
    import dataclasses

    from data_quality_toolkit.human1m.writer.validator import CapturePolicy

    text = rules.render_thresholds_rst()
    lines = text.splitlines()
    assert lines[0] == ".. list-table::"
    assert lines[1].strip() == ":header-rows: 1"
    assert [ln.strip() for ln in lines if ln.strip() in ("* - Name", "- Default", "- Unit")][:3] == [
        "* - Name",
        "- Default",
        "- Unit",
    ]
    assert lines.index("   * - Name") < lines.index("   * - ``" + next(iter(CapturePolicy.units())) + "``")
    rows = re.findall(r"^   \* - ``(\w+)``\n     - ([^\n]+)\n     - ([^\n]+)$", text, flags=re.M)
    fields = [f.name for f in dataclasses.fields(CapturePolicy)]
    assert [name for name, *_ in rows] == fields
    assert {name: unit.strip() for name, _, unit in rows} == CapturePolicy.units()
    defaults = CapturePolicy()
    for name, default, _ in rows:
        assert default.strip() == f"{getattr(defaults, name):g}", name
    assert "freeze_tolerance" in fields


def test_reference_and_thresholds_parse_as_restructuredtext_without_errors():
    docutils_core = pytest.importorskip("docutils.core")
    for source in (_reference(), rules.render_thresholds_rst()):
        docutils_core.publish_doctree(source, settings_overrides={"report_level": 2, "halt_level": 2})


# -- the plan's table ---------------------------------------------------------------------------------------
def test_inventory_has_25_rows_and_every_code_is_in_the_plan():
    assert [row[0] for row in INVENTORY] == list(range(1, 26))
    codes = {code for *_, row_codes in INVENTORY for code in row_codes}
    assert codes == set(PLAN_LEVELS)


@pytest.mark.parametrize("code", sorted(PLAN_LEVELS))
def test_each_inventory_code_has_the_planned_level(code):
    assert code in RULES, code
    assert RULES[code].level == PLAN_LEVELS[code]


def test_every_other_writer_rule_is_integrity_except_the_readback_failure():
    """``audit.read_failed`` is the one code outside the plan's 25 rows: the audit's own failure to read."""
    others = {c: r.level for c, r in RULES.items() if c not in PLAN_LEVELS}
    read_failed_level = others.pop("audit.read_failed")
    assert read_failed_level == "audit"
    later = {  # rules added after the plan, each with its minimum level
        "hand.geometry_missing": "capture",
        "timing.observation_gap": "capture",
        "timing.reference_offset": "capture",
        "subtask.no_observations": "capture",
        "audit.index_mismatch": "audit",
        "audit.reference_mismatch": "audit",
    }
    popped = {c: others.pop(c) for c in later}
    assert popped == later
    assert others and set(others.values()) == {"integrity"}


def test_planned_level_counts():
    counts = {level: sum(1 for v in PLAN_LEVELS.values() if v == level) for level in LEVELS}
    assert counts == {"integrity": 13, "capture": 18, "audit": 3}


def test_renamed_codes_exist_and_old_ones_are_gone():
    for old in ("storage.write", "episode.empty", "frame.timestamp.precision"):
        assert old not in RULES
    found, _ = emitted_codes()
    assert not {"storage.write", "episode.empty", "frame.timestamp.precision"} & set(found)
    assert RULES["video.missing"].outcomes == (("video", "input_rejected"), ("video", "publication_blocked"))
    assert RULES["video.frame_count_mismatch"].version == 2
    assert {"video.frame_parity", "episode.required_source", "episode.timestamp_integrity"} <= set(RULES)


REMOVED_MISUSE_CODES = (
    "shard.destination shard.staging episode.open shard.episode_open frame.open video.reserved "
    "video.unreserved video.submitted observation.duplicate config.invalid config.layout config.fps "
    "config.views config.calibration_features config.subtask_columns config.capture_policy config.vendor_id "
    "frame.index video.unknown video.path video.frame_count video.failure_reason video.inconsistent"
).split()


@pytest.mark.parametrize("code", REMOVED_MISUSE_CODES)
def test_misuse_and_argument_errors_have_no_rule(code):
    """Misuse and malformed arguments raise ``UsageError``; they are never findings, so no rule exists."""
    assert code not in RULES
    assert code not in emitted_codes()[0]
