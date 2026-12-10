# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fixtures: every finding any test's shard delivered must be internally consistent."""

from __future__ import annotations

import pytest
import support


@pytest.fixture(autouse=True)
def finding_contract():
    """Severity, effect and phase agree, locations are zero-based, and a blocked shard is never published."""
    support.ALL_WORLDS.clear()
    yield
    for world in support.ALL_WORLDS:
        for f in world.findings:
            assert f.destination == world.destination
            assert f.severity in ("warning", "error")
            assert f.phase in ("declaration", "observation", "video", "episode_close", "shard_close")
            assert f.rule_version == 1
            if f.severity == "warning":
                assert f.effect == "continues", f
            else:
                assert f.effect in ("input_rejected", "publication_blocked"), f
            assert f.episode_index is None or f.episode_index >= 0
            if f.effect != "input_rejected":  # a refused frame_index is the caller's attempted value
                assert f.frame_index is None or f.frame_index >= 0
            if f.frame_index is not None:
                assert f.episode_index is not None, f
        if (
            world.blocked()
            and not world.shard._thread.is_alive()
            and not any(f.code == "shard.discard" for f in world.findings)
        ):
            assert world.published is None, world.blocked()
            assert not (world.destination / "meta" / "info.json").exists()
    support.ALL_WORLDS.clear()
