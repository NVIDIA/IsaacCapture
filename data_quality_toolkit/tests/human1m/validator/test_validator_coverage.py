# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The coverage map is current, and every inventory outcome and every capture or audit code has a test."""

from __future__ import annotations

import coverage_map
import pytest
from data_quality_toolkit.human1m.writer.validator import RULES
from vsupport import INVENTORY, PLAN_LEVELS


def referenced():
    """``{code: {outcome or None}}`` from the static ``@covers`` tags."""
    seen: dict[str, set] = {}
    for info in coverage_map.tags().values():
        for code, outcome in info["covers"]:
            seen.setdefault(code, set()).add(outcome)
    return seen


def test_every_covers_tag_names_a_registered_code_and_outcome():
    for code, outcomes in referenced().items():
        assert code in RULES, code
        for outcome in outcomes - {None}:
            assert outcome in RULES[code].outcomes, (code, outcome)


@pytest.mark.parametrize("code", sorted(PLAN_LEVELS))
def test_every_inventory_code_has_a_test(code):
    assert code in referenced(), code


@pytest.mark.parametrize("code", sorted(c for c, r in RULES.items() if r.level != "integrity"))
def test_every_capture_and_audit_code_has_a_test(code):
    assert code in referenced(), code


@pytest.mark.parametrize("code", sorted(PLAN_LEVELS))
def test_every_outcome_of_every_inventory_code_has_a_test(code):
    seen = referenced()[code]
    for outcome in RULES[code].outcomes:
        assert None in seen or outcome in seen, (code, outcome)


def test_the_28_rows_are_all_in_the_map():
    assert len(INVENTORY) == 28


def test_coverage_md_is_current():
    text = coverage_map.TARGET.read_text()
    assert text == coverage_map.render(), (
        "regenerate with: python data_quality_toolkit/tests/human1m/validator/coverage_map.py"
    )
    assert "NO TEST" not in text
    assert text.startswith("<!--\nSPDX-FileCopyrightText")
    assert text.count("\n## Row ") == 28
