# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility imports for the shared SOMA model contract."""

from isaaccapture.soma.contract import (
    SOMA_REFERENCE_VERSION,
    resolve_soma_body_contract,
    resolve_soma_hand_contract,
)

__all__ = [
    "SOMA_REFERENCE_VERSION",
    "resolve_soma_body_contract",
    "resolve_soma_hand_contract",
]
