# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where this example's cameras come from.

Televiz opens no camera of its own. The cameras, the rules that place a
picture from the head alone and the panel in the headset belong to the
camera package, which is the camera_viz example. This module is the one
place in the example that names that package: everything else asks here,
so the package can move without another edit.

Each part is imported when it is first asked for. The camera package
brings camera SDKs with it, and a config check needs none of them.
"""

from __future__ import annotations

import importlib

#: The package the cameras come from.
PACKAGE = "isaaccapture_examples.camera_viz"

#: What installs it, for the message when it is missing.
INSTALL = 'uv pip install -e "./examples/camera_viz[oakd]" --no-sources'


def _part(name: str):
    return importlib.import_module(f"{PACKAGE}.{name}")


def sources():
    """The camera sources: ``build_stereo_camera`` and what tells whether
    an entry can be one."""
    return _part("sources")


def frames():
    """What a camera hands out: frames, a calibration and inertial samples."""
    return _part("pipeline")


def placements():
    """The strategies that place a picture from the operator's head."""
    return _part("placements")


def controls():
    """The panel in the headset, and the rules of the sticks."""
    return _part("controls")
