# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What every test of the tools shares."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import start_system  # noqa: E402

#: The launcher's look for a CloudXR service, kept for the tests that are about it.
REPORT_CLOUDXR = start_system.report_cloudxr


@pytest.fixture(autouse=True)
def saved_roles_file(monkeypatch, tmp_path: Path) -> Path:
    # The launcher reads the saved camera roles from the station's recordings directory, which for the example
    # station file is under the home directory: a test never reads or writes the machine's own.
    path = tmp_path / "station-settings" / "operator_settings.json"
    monkeypatch.setenv("EGOCAP_OPERATOR_SETTINGS_FILE", str(path))
    return path


@pytest.fixture(autouse=True)
def no_look_for_a_cloudxr_service(monkeypatch) -> None:
    # A start with real capture looks through the machine's process table for a CloudXR service. A test of the
    # launcher is about neither the machine's processes nor that look. The look cannot fail a start, but it runs
    # `ps`, and many of these tests give the launcher a scripted `time.sleep`, which waiting for `ps` calls
    # whenever `ps` has not ended yet: on a busy machine the look then uses up the script of the test.
    monkeypatch.setattr(start_system, "report_cloudxr", lambda: None)


@pytest.fixture
def report_cloudxr():
    # The launcher's real look, for the tests that are about it.
    return REPORT_CLOUDXR
