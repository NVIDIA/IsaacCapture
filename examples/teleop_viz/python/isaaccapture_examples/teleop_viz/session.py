# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``TeleopSessionConfig`` a view runs under."""

from isaaccapture.teleop_session_manager import TeleopSessionConfig

from .view import View

APP_NAME = "TeleopViz"


def build_config(view: View) -> TeleopSessionConfig:
    return TeleopSessionConfig(
        app_name=APP_NAME, pipeline=view.pipeline, plugins=view.plugins
    )
