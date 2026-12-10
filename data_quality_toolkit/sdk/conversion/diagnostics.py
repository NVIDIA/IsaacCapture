# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversion diagnostics for a delivered export: action alignment and joint encoding.

These describe how the rows were written. They are reported beside the four motion scores and never change them.
Both distinguish what was observed in the rows from what an independent recipe or loader contract expects: a
relationship seen in the delivered rows is evidence, not the intended convention, and is graded only against a
convention the caller declares.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import EvidenceUnavailable
from .lerobot import ACTION, STATE, Delivered, Embodiment

#: Largest observation-to-action row offset searched for.
MAX_OFFSET = 4
TERMINAL_RULES = frozenset({"hold"})


@dataclass(frozen=True)
class ExportRecipe:
    """An independently declared action convention: which state row an action row equals, and the last row.

    ``action_offset_rows`` of 1 means action row ``i`` equals state row ``i + 1``. ``terminal`` is ``"hold"`` when
    the last action repeats the last state.
    """

    id: str
    action_offset_rows: int
    terminal: str = "hold"

    def __post_init__(self) -> None:
        if self.terminal not in TERMINAL_RULES:
            raise ValueError(f"unsupported terminal rule {self.terminal!r}; supported: {sorted(TERMINAL_RULES)}")


def _equal(a: np.ndarray, b: np.ndarray, tolerance: float) -> np.ndarray:
    """Per row: every channel of ``a`` equals ``b`` within ``tolerance``; a non-finite value never matches."""
    return np.all(np.abs(a.astype(np.float64) - b.astype(np.float64)) <= tolerance, axis=1)


def _common_channels(delivered: Delivered) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, list[str]]]:
    """Names present once in both state and action, their column indices in each, and the names left out."""
    wanted = list(dict.fromkeys((*delivered.names[ACTION], *delivered.names[STATE])))
    in_action, bad_action = delivered.resolve(ACTION, wanted)
    in_state, bad_state = delivered.resolve(STATE, wanted)
    common = [n for n in wanted if n in in_action and n in in_state]
    ambiguous = set(bad_action["ambiguous"]) | set(bad_state["ambiguous"])
    left_out = {
        "ambiguous": sorted(ambiguous),
        "only_in_one_feature": sorted(
            n for n in wanted if n not in ambiguous and (n in in_action) != (n in in_state)
        ),
    }
    return (
        common,
        np.array([in_action[n] for n in common], dtype=int),
        np.array([in_state[n] for n in common], dtype=int),
        left_out,
    )


def diagnose_alignment(
    delivered: Delivered, recipe: ExportRecipe | None = None, tolerance: float = 1e-6
) -> dict[str, Any]:
    """The observed observation-to-action offset and terminal rule, and whether they match ``recipe``.

    Channels are paired by name, so a reordered feature list cannot fake or hide a match; names that are missing
    or ambiguous in either feature are reported in ``left_out`` and make the finding ``partial``. For each offset
    ``k`` the fraction of rows whose action equals the state ``k`` rows later is measured; the observed offset is
    the smallest ``k`` for which every comparable row matches (``None`` if none does). With no recipe the finding
    is ungraded: the rows alone cannot say what was intended.
    """
    common, a_cols, s_cols, left_out = _common_channels(delivered)
    n = delivered.times.size
    action, state = delivered.action[:, a_cols], delivered.state[:, s_cols]
    offsets: dict[str, dict[str, Any]] = {}
    for k in range(MAX_OFFSET + 1):
        if n <= k or not common:
            continue
        matched = _equal(action[: n - k], state[k:], tolerance)
        offsets[str(k)] = {"pairs": int(matched.size), "matched": int(matched.sum())}
    observed = next((int(k) for k, v in offsets.items() if v["pairs"] and v["matched"] == v["pairs"]), None)
    last = bool(_equal(action[-1:], state[-1:], tolerance)[0]) if n and common else False
    partial = bool(left_out["ambiguous"] or left_out["only_in_one_feature"])
    out: dict[str, Any] = {
        "observed_offset_rows": observed,
        "offsets": offsets,
        "terminal_action_equals_last_state": last,
        "channels_compared": len(common),
        "left_out": left_out,
        "partial": partial,
        "grading": "ungraded: no independent recipe declared",
    }
    if recipe is not None:
        expected = offsets.get(str(recipe.action_offset_rows), {"pairs": 0, "matched": 0})
        shift_ok = expected["pairs"] > 0 and expected["matched"] == expected["pairs"]
        terminal_ok = last
        out["grading"] = {
            "recipe": recipe.id,
            "offset_matches": shift_ok,
            "terminal_matches": terminal_ok,
            "matches": bool(shift_ok and terminal_ok and not partial),
        }
    return out


def _reference(values: Any, rows: int, name: str) -> np.ndarray:
    """A finite, row-aligned reference column, or ``EvidenceUnavailable`` naming the joint."""
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (rows,):
        raise EvidenceUnavailable(f"reference for {name} has shape {array.shape}, expected ({rows},)")
    if not np.all(np.isfinite(array)):
        raise EvidenceUnavailable(f"reference for {name} holds non-finite values")
    return array


def _contract(loader_contract: Mapping[str, int], width: int) -> dict[str, int]:
    """A joint-name to column mapping whose columns are integers in range and unique."""
    columns = list(loader_contract.values())
    if any(isinstance(c, bool) or not isinstance(c, (int, np.integer)) for c in columns):
        raise EvidenceUnavailable("loader contract columns must be integers")
    if any(c < 0 or c >= width for c in columns):
        raise EvidenceUnavailable(f"loader contract has a column outside 0..{width - 1}")
    if len(set(columns)) != len(columns):
        raise EvidenceUnavailable("loader contract assigns one column to more than one joint")
    return {k: int(v) for k, v in loader_contract.items()}


def diagnose_encoding(
    delivered: Delivered,
    embodiment: Embodiment,
    expected: Mapping[str, np.ndarray],
    loader_contract: Mapping[str, int] | None = None,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Decode the published action columns by name and compare them with the named values before packing.

    ``expected`` maps joint name to the solver's value per row; each must be finite and one value per delivered
    row (``EvidenceUnavailable`` otherwise). Without ``loader_contract`` the decode uses the export's own feature
    names, so a match shows the writer and reader agree (``round_trip``). With a contract (joint name to column
    index, from the independent loader) a match is a verification (``independent_contract``). A name whose
    published column equals a different name's expected values is reported as a swap. ``matches`` needs every
    joint compared; a clean comparison of only some joints is ``partial``.
    """
    names = embodiment.joint_names()
    rows = delivered.action.shape[0]
    if loader_contract is None:
        index, problems = delivered.resolve("action", names)
        kind = "round_trip"
    else:
        index = _contract(loader_contract, delivered.action.shape[1])
        problems = {"missing": [n for n in names if n not in index]}
        kind = "independent_contract"
    reference = {n: _reference(expected[n], rows, n) for n in names if n in expected}
    mismatched: dict[str, float | None] = {}
    non_finite: list[str] = []
    swaps: list[dict[str, str]] = []
    for name in names:
        if name not in index or name not in reference:
            continue
        column = delivered.action[:, index[name]].astype(np.float64)
        diff = float(np.max(np.abs(column - reference[name])))
        if not diff <= tolerance:
            # A non-finite published value has no finite error to report; it is named instead.
            finite = bool(np.isfinite(diff))
            mismatched[name] = diff if finite else None
            if not finite:
                non_finite.append(name)
            for other, ref in reference.items():
                if (
                    other != name
                    and np.max(np.abs(column - ref)) <= tolerance
                    and not np.allclose(ref, reference[name])
                ):
                    swaps.append({"published_as": name, "carries": other})
                    break
    unresolved = sorted({n for v in problems.values() for n in v})
    compared = [n for n in names if n in index and n in reference]
    not_in_reference = [n for n in names if n not in reference]
    complete = len(compared) == len(names)
    return {
        "kind": kind,
        "compared": len(compared),
        "unresolved": unresolved,
        "not_in_reference": not_in_reference,
        "mismatched": mismatched,
        "non_finite_published": non_finite,
        "swaps": swaps,
        "partial": bool(compared) and not complete and not mismatched,
        "matches": bool(complete and not mismatched and not unresolved),
    }
