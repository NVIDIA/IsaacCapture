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

#: How the package's own messages to the operator begin: an error of its
#: viewer that starts this way is about the config, and needs no traceback.
MESSAGE_PREFIX = "camera_viz:"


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


def viewer():
    """The viewer that shows a list of cameras without tracking any: its
    ``main(argv)`` takes a config file and the display options."""
    return _part("camera_viz")


def viewer_config():
    """What the viewer reads from a config file's ``display`` section."""
    return _part("config")


def cloudxr_env():
    """The CloudXR runtime's settings as a config states them: which
    variables there are, and the file the launcher reads them from."""
    return _part("cloudxr_env")


def check_display(listed: dict, mode: str) -> None:
    """What the viewer checks of a camera list's ``display`` section before
    it opens a camera, by its own code, for a run in ``mode``. Raises as
    the viewer does. The one place these checks are named: both a list the
    viewer shows and one that is tracked here go through it."""
    viewer_config().check_shapes_are_displayable(listed, mode)
    controls().controls_config_from_yaml(listed.get("display") or {})
