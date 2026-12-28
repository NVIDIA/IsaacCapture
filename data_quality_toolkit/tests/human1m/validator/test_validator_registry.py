# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The rule registry: emitted codes are registered once, the reference is generated, levels match the plan."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest
from data_quality_toolkit.human1m.writer.validator import RULES, rules
from vsupport import INVENTORY, LEVELS, PLAN_LEVELS

WRITER = Path(rules.__file__).resolve().parents[1]
VALIDATOR = Path(rules.__file__).resolve().parent
REPO = Path(rules.__file__).resolve().parents[4]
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
def test_checks_md_equals_the_generated_reference():
    assert (VALIDATOR / "checks.md").read_text() == rules.render_reference()


def test_the_module_check_form_accepts_the_committed_file():
    done = subprocess.run(
        [sys.executable, "-m", "data_quality_toolkit.human1m.writer.validator", "--check"],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"},
        check=False,
    )
    assert done.returncode == 0, done.stderr


def _entries(text: str) -> dict[str, tuple[str, str]]:
    """``{code: (level heading it sits under, its entry text)}`` for every ``####`` entry of the reference."""
    out: dict[str, tuple[str, str]] = {}
    level = ""
    for block in re.split(r"^(?=#{2,4} )", text, flags=re.M):
        heading = block.split("\n", 1)[0]
        if heading.startswith("## "):
            level = heading[3:].strip()
        elif heading.startswith("#### "):
            code = heading[5:].strip()
            assert code not in out, f"{code} is listed twice"
            out[code] = (level, block)
    return out


def test_checks_md_lists_every_code_once_under_its_minimum_level():
    text = (VALIDATOR / "checks.md").read_text()
    assert re.findall(r"^## (.+)$", text, flags=re.M) == [
        "Integrity",
        "Capture",
        "Audit",
        "Capture policy thresholds",
    ]
    entries = _entries(text)
    assert list(entries) == sorted(RULES, key=lambda c: (RULES[c].rank, list(RULES).index(c)))
    assert set(entries) == set(RULES)
    for code, (heading, _) in entries.items():
        assert heading.lower() == RULES[code].level, code  # only under the level that first runs it


def test_each_level_heading_is_followed_by_one_sentence_before_its_first_family():
    text = (VALIDATOR / "checks.md").read_text()
    for level in ("Integrity", "Capture", "Audit"):
        body = text.split(f"\n## {level}\n", 1)[1].split("\n### ", 1)[0].strip("\n")
        assert body, level
        assert "\n" not in body, f"{level}: intro is not a single paragraph"
        assert body.endswith("."), level
        assert "." not in body[:-1], f"{level}: intro is more than one sentence"


def test_checks_md_has_no_per_level_summary_or_per_rule_level_line():
    text = (VALIDATOR / "checks.md").read_text()
    assert "Minimum level" not in text
    assert not re.search(r"^\|\s*Code\s*\|", text, flags=re.M)
    assert [
        t for t in re.findall(r"^\|.*\|$", text, flags=re.M) if "`" in t and t.split("|")[1].strip("` ") in RULES
    ] == []


def test_checks_md_entries_have_the_documented_bullets_in_order():
    order = ["Failure condition", "Why it matters", "Inputs", "Policy", "Callback parameters", "Example evidence"]
    for code, (_, block) in _entries((VALIDATOR / "checks.md").read_text()).items():
        bullets = re.findall(r"^- \*\*([^:*]+):\*\*", block, flags=re.M)
        wanted = [b for b in bullets if b in order]
        assert wanted == sorted(wanted, key=order.index), code
        for required in ("Failure condition", "Inputs", "Policy", "Callback parameters", "Example evidence"):
            assert required in bullets, (code, required)
        assert ("Why it matters" in bullets) == bool(RULES[code].why), code
        assert f"`code` `{code}`" in block and f"`rule_version` {RULES[code].version}" in block


def test_capture_and_audit_rules_with_a_consequence_say_why_it_matters():
    missing = [c for c, r in RULES.items() if r.level != "integrity" and not r.why]
    assert missing == []


def test_every_family_has_a_gloss_of_at_most_six_words():
    families = {r.family for r in RULES.values()}
    assert families == set(rules.GLOSSARY)
    for family, gloss in rules.GLOSSARY.items():
        assert 0 < len(gloss.split()) <= 6, (family, gloss)
        assert f"### {family}\n\n*{gloss}.*\n" in (VALIDATOR / "checks.md").read_text()
    for rule in RULES.values():
        assert rule.gloss == rules.GLOSSARY[rule.family]


def test_checks_md_ends_with_a_policy_table_naming_every_threshold():
    import dataclasses

    from data_quality_toolkit.human1m.writer.validator import CapturePolicy

    text = (VALIDATOR / "checks.md").read_text()
    section = text.split("## Capture policy thresholds", 1)[1]
    assert "## " not in section  # the last section
    rows = re.findall(r"^\| `(\w+)` \| ([^|]+) \| ([^|]+) \|$", section, flags=re.M)
    fields = [f.name for f in dataclasses.fields(CapturePolicy)]
    assert [name for name, *_ in rows] == fields
    assert {name: unit.strip() for name, _, unit in rows} == CapturePolicy.units()
    assert "| Name | Default | Unit |" in section
    assert "freeze_tolerance" in fields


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
