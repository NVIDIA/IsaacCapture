# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Puts the example's package, the camera_viz example it takes its cameras
from, and the tests' shared helpers on sys.path."""

import sys
from pathlib import Path

_tests_python = Path(__file__).resolve().parents[2]
if str(_tests_python) not in sys.path:
    sys.path.insert(0, str(_tests_python))

from repo_paths import repo_root  # noqa: E402

sys.path.insert(0, str(repo_root() / "examples" / "televiz" / "python"))
# The cameras are opened by the camera_viz example's code.
sys.path.insert(0, str(repo_root() / "examples" / "camera_viz" / "python"))
