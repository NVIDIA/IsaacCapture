# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The processes the application ships with, and the registry that holds them."""

from __future__ import annotations

from ..registry import Registry
from .inventory import INVENTORY


def default_registry() -> Registry:
    """A registry with every built-in process."""
    return Registry((INVENTORY,))
