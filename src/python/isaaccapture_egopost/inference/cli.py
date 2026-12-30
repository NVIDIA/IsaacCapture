# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Compatibility import for callers of the EgoHand v1 argument parser."""

from .pipeline.cli import parse_args

__all__ = ["parse_args"]
