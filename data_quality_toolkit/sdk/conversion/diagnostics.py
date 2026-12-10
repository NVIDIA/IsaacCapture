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

from .lerobot import Delivered, Embodiment

#: Largest observation-to-action row offset searched for.
MAX_OFFSET = 4


@dataclass(frozen=True)
class ExportRecipe:
    """An independently declared action convention: which state row an action row equals, and the last row.

    ``action_offset_rows`` of 1 means action row ``i`` equals state row ``i + 1``. ``terminal`` is ``"hold"`` when
    the last action repeats the last state.
    """

    id: str
    action_offset_rows: int
    terminal: str = "hold"


def _equal(a: np.ndarray, b: np.ndarray, tolerance: float) -> np.ndarray:
    """Per row: every channel of ``a`` equals ``b`` within ``tolerance``."""
    return np.all(np.abs(a.astype(np.float64) - b.astype(np.float64)) <= tolerance, axis=1)


def diagnose_alignment(
    delivered: Delivered, recipe: ExportRecipe | None = None, tolerance: float = 1e-6
) -> dict[str, Any]:
    """The observed observation-to-action offset and terminal rule, and whether they match ``recipe``.

    For each offset ``k`` the fraction of rows whose action equals the state ``k`` rows later is measured; the
    observed offset is the smallest ``k`` for which every comparable row matches (``None`` if none does). With no
    recipe the finding is ungraded: the rows alone cannot say what was intended.
    """
    state, action, n = delivered.state, delivered.action, delivered.times.size
    offsets: dict[str, dict[str, Any]] = {}
    for k in range(MAX_OFFSET + 1):
        if n <= k:
            continue
        matched = _equal(action[: n - k], state[k:], tolerance)
        offsets[str(k)] = {"pairs": int(matched.size), "matched": int(matched.sum())}
    observed = next((int(k) for k, v in offsets.items() if v["pairs"] and v["matched"] == v["pairs"]), None)
    last = bool(_equal(action[-1:], state[-1:], tolerance)[0]) if n else False
    out: dict[str, Any] = {
        "observed_offset_rows": observed,
        "offsets": offsets,
        "terminal_action_equals_last_state": last,
        "grading": "ungraded: no independent recipe declared",
    }
    if recipe is not None:
        expected = offsets.get(str(recipe.action_offset_rows), {"pairs": 0, "matched": 0})
        shift_ok = expected["pairs"] > 0 and expected["matched"] == expected["pairs"]
        terminal_ok = last if recipe.terminal == "hold" else None
        out["grading"] = {
            "recipe": recipe.id,
            "offset_matches": shift_ok,
            "terminal_matches": terminal_ok,
            "matches": bool(shift_ok and terminal_ok is not False),
        }
    return out


def diagnose_encoding(
    delivered: Delivered,
    embodiment: Embodiment,
    expected: Mapping[str, np.ndarray],
    loader_contract: Mapping[str, int] | None = None,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Decode the published action columns by name and compare them with the named values before packing.

    ``expected`` maps joint name to the solver's value per row. Without ``loader_contract`` the decode uses the
    export's own feature names, so a match shows the writer and reader agree (``round_trip``). With a contract
    (joint name to column index, from the independent loader) a match is a verification (``independent_contract``).
    A name whose published column equals a different name's expected values is reported as a swap.
    """
    names = embodiment.joint_names()
    if loader_contract is None:
        index, problems = delivered.resolve("action", names)
        kind = "round_trip"
    else:
        index, problems = dict(loader_contract), {"missing": [n for n in names if n not in loader_contract]}
        kind = "independent_contract"
    rows = delivered.action.shape[0]
    mismatched: dict[str, float] = {}
    swaps: list[dict[str, str]] = []
    for name in names:
        if name not in index or name not in expected:
            continue
        column = delivered.action[:, index[name]].astype(np.float64)
        diff = float(np.max(np.abs(column - np.asarray(expected[name], dtype=np.float64)[:rows])))
        if diff > tolerance:
            mismatched[name] = diff
            for other in names:
                if other != name and other in expected:
                    ref = np.asarray(expected[other], dtype=np.float64)[:rows]
                    if np.max(np.abs(column - ref)) <= tolerance and not np.allclose(ref, expected[name][:rows]):
                        swaps.append({"published_as": name, "carries": other})
                        break
    unresolved = sorted({n for v in problems.values() for n in v})
    compared = [n for n in names if n in index and n in expected]
    return {
        "kind": kind,
        "compared": len(compared),
        "unresolved": unresolved,
        "not_in_reference": [n for n in names if n not in expected],
        "mismatched": mismatched,
        "swaps": swaps,
        "matches": bool(compared) and not mismatched and not unresolved,
    }
