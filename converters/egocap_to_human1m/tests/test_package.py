# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "egocap_to_human1m"
FORBIDDEN = re.compile(r"^\s*(?:from|import)\s+(egocap\b|data_quality_toolkit\.human1m\.reader\b)", re.MULTILINE)
DOTTED = re.compile(r"data_quality_toolkit\.human1m\s+import\s+[^\n]*\breader\b")


def test_package_does_not_import_station_or_reader_modules():
    offenders = []
    for path in sorted(PACKAGE.glob("*.py")):
        text = path.read_text()
        if FORBIDDEN.search(text) or DOTTED.search(text):
            offenders.append(path.name)
    assert not offenders


def test_package_has_modules():
    assert {p.name for p in PACKAGE.glob("*.py")} >= {"convert.py", "rows.py", "native.py"}
    assert "verify.py" not in {p.name for p in PACKAGE.glob("*.py")}
