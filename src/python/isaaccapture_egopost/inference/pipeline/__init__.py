# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Stable Python package name for the EgoHand v1 mono implementation."""

from pathlib import Path

# The versioned directory is not a Python identifier. Resolve submodules under
# their original names so spawned workers and existing pickles use the same classes.
__path__[:] = [str(Path(__file__).resolve().parents[1] / "inference-v1-mono")]
