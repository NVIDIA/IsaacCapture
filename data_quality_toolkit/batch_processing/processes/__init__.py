# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The processes the application ships with, and the registry that holds them."""

from __future__ import annotations

from ...sdk.config import Configuration
from ...sdk.profile import Profile
from ..registry import Registry
from .inventory import INVENTORY
from .sdk import sdk_definitions


def default_registry(configuration: Configuration | Profile | None = None) -> Registry:
    """A registry with every built-in process; criteria and gates are judged against ``configuration``."""
    return Registry((INVENTORY, *sdk_definitions(configuration)))
