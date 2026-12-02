# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What every test of the tools shares."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def saved_roles_file(monkeypatch, tmp_path: Path) -> Path:
    # The launcher reads the saved camera roles from the station's recordings directory, which for the example
    # station file is under the home directory: a test never reads or writes the machine's own.
    path = tmp_path / "station-settings" / "operator_settings.json"
    monkeypatch.setenv("EGOCAP_OPERATOR_SETTINGS_FILE", str(path))
    return path
