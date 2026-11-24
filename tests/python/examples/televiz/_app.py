# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the tests share about the example: where it lives."""

from __future__ import annotations

from pathlib import Path

import isaaccapture_examples.televiz as televiz

#: The example's package directory.
PACKAGE_DIR = Path(televiz.__file__).resolve().parent
#: The example's root: configs/ and test_data/ live here.
EXAMPLE_DIR = Path(__file__).resolve().parents[4] / "examples" / "televiz"

#: The packages that run inside the app.
RUNTIME_PACKAGES = ("pipeline", "stages", "render", "sources")


def runtime_sources() -> list[Path]:
    """Every Python file the running app can import."""
    files = [PACKAGE_DIR / "app.py"]
    for package in RUNTIME_PACKAGES:
        files += sorted((PACKAGE_DIR / package).rglob("*.py"))
    return files


#: A ``source`` section for a config a test writes: a ZED, as camera_viz
#: describes one.
ZED_SOURCE = (
    "source: {camera: {name: zed, type: zed, stereo: true, width: 1280, height: 720}}\n"
)
