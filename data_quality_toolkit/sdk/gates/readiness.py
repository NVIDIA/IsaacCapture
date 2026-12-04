# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The readiness rule every gate shares: member levels in, a verdict out."""

from __future__ import annotations

from collections.abc import Mapping


def readiness(
    levels: Mapping[str, int | None],
    maxima: Mapping[str, int],
    minimums: Mapping[str, int] | None = None,
    incomplete: bool = False,
) -> tuple[str | None, list[str], list[str]]:
    """The verdict, the criteria at level 0 and the unmet must-haves, for one episode.

    A level of ``None`` means the criterion produced no level (unavailable or errored); ``incomplete`` says a
    required stream or camera could not be assessed even though levels were observed. Either makes the verdict
    ``Incomplete``, even when another criterion is at level 0. Otherwise: ``Not Ready`` when any criterion is at
    level 0, ``Ready`` when all are at their maximum, else ``Partial``. The level-0 criteria and the must-haves
    unmet by an *observed* level are reported whatever the verdict. No criteria at all gives ``None``.
    """
    if not levels:
        return None, [], []
    minimums = minimums or {}
    failed = sorted(c for c, level in levels.items() if level == 0)
    unmet = sorted(c for c, level in levels.items() if level is not None and level < minimums.get(c, 0))
    if incomplete or any(level is None for level in levels.values()):
        return "Incomplete", failed, unmet
    if failed:
        return "Not Ready", failed, unmet
    if all(level == maxima[c] for c, level in levels.items()):
        return "Ready", failed, unmet
    return "Partial", failed, unmet
