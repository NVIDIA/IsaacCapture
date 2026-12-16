# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``python -m data_quality_toolkit.human1m.writer.validator [--check]``: write or verify ``checks.md``."""

import sys
from pathlib import Path

from .rules import render_reference

target = Path(__file__).with_name("checks.md")
if "--check" in sys.argv:
    raise SystemExit(0 if target.read_text() == render_reference() else 1)
target.write_text(render_reference())
