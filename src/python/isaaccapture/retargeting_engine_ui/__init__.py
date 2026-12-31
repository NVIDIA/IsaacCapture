# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ImGui-based UI for retargeting engine parameter tuning.

Install the optional UI dependencies with
    pip install 'isaaccapture[ui]'

For just the tuning window, use
    pip install 'imgui-bundle[glfw]>=1.93.101'
"""

try:
    from .multi_retargeter_tuning_ui import (
        MultiRetargeterTuningUIImGui,
        LayoutModeImGui,
    )

    __all__ = [
        "MultiRetargeterTuningUIImGui",
        "LayoutModeImGui",
    ]
except ImportError as e:
    import sys

    from ..logging_config._core import logging_enabled

    error_msg = (
        "\n"
        "ImGui UI dependencies are not installed.\n"
        "Install with: pip install 'isaaccapture[ui]'\n"
        f"Original error: {e}\n"
    )
    if not logging_enabled():
        print(error_msg, file=sys.stderr)
    # With logging on, the raised ImportError alone carries this message to
    # the caller.
    raise ImportError(error_msg) from e
