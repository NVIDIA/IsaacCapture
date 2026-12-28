# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fixtures: Human-1M deliveries built in tmp_path."""

from __future__ import annotations

import pytest


@pytest.fixture
def root(tmp_path):
    """The directory holding the delivery."""
    return tmp_path


@pytest.fixture
def reserve(monkeypatch):
    """Return ``reserve(registry, key)``: make ``key`` absent now and restored to absent at teardown."""

    def reserve_key(registry, key):
        """Register an undo for ``key`` and clear it so a test can register it afresh."""
        monkeypatch.setitem(registry, key, None)
        del registry[key]

    return reserve_key
