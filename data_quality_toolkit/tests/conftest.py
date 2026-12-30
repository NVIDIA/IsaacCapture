# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared test setup: the Human-1M fixture builders on the path, and an MP4 open spy."""

from __future__ import annotations

import builtins
import io
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
for sub in ("sdk", "human1m", "human1m/reader"):
    path = str(HERE / sub)
    if path not in sys.path:
        sys.path.insert(0, path)


@pytest.fixture
def mp4_spy(monkeypatch):
    """The list of MP4 paths opened (``open``, ``io.open``, ``os.open``, ``Path.open``) while a test runs."""
    opened: list[str] = []

    def wrap(real):
        def spy(file, *args, **kwargs):
            if str(file).endswith(".mp4"):
                opened.append(str(file))
            return real(file, *args, **kwargs)

        return spy

    monkeypatch.setattr(builtins, "open", wrap(builtins.open))
    monkeypatch.setattr(io, "open", wrap(io.open))
    monkeypatch.setattr(os, "open", wrap(os.open))
    real_path_open = Path.open

    def path_open(self, *args, **kwargs):
        if self.suffix == ".mp4":
            opened.append(str(self))
        return real_path_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", path_open)
    return opened
