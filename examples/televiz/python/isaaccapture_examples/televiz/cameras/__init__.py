# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where this example's cameras come from.

Televiz opens no camera of its own. The cameras, the rules that place a
picture from the head alone, the panel in the headset and the viewer that
shows cameras without tracking belong to the camera package, which is
installed beside this one from ``examples/televiz/cameras``. It needs no
``isaaccapture``, so it also runs on a robot, where it sends the cameras.
This module is the one place in the example that names that package:
everything else asks here.

Each part is imported when it is first asked for. The camera package
brings camera SDKs with it, and a config check needs none of them.
"""

from __future__ import annotations

import importlib

#: The package the cameras come from.
PACKAGE = "isaaccapture_examples.televiz_cameras"

#: Its folder in the repository.
FOLDER = "examples/televiz/cameras"

#: What installs it, for the message when it is missing.
INSTALL = f'uv pip install -e "./{FOLDER}[oakd]" --no-sources'

#: How the package's own messages to the operator begin: an error of its
#: viewer that starts this way is about the config, and needs no traceback.
MESSAGE_PREFIX = "televiz_cameras:"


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
    return _part("viewer")


def viewer_config():
    """What the viewer reads from a config file's ``display`` section."""
    return _part("config")


def cloudxr_env():
    """The CloudXR runtime's settings as a config states them: which
    variables there are, and the file the launcher reads them from."""
    return _part("cloudxr_env")


def setup_records():
    """What the package's setup script wrote into this environment for the
    programs it installs: the CUDA Toolkit, where CuPy cannot find it."""
    return _part("cuda_env")


def check_display(listed: dict, mode: str, *, is_orin: bool = False) -> None:
    """What the viewer checks of a camera list's ``display`` section before
    it opens a camera, by its own code, for a run in ``mode``. Raises as
    the viewer does. The one place these checks are named: both a list the
    viewer shows and one that is tracked here go through it. ``is_orin``
    is for a headset run on a Jetson Orin, where the viewer shows a camera
    with the built-in compositor alone; a tracked camera's is this
    example's own setting, and checked there."""
    viewer_config().check_shapes_are_displayable(listed, mode, is_orin=is_orin)
    controls().controls_config_from_yaml(listed.get("display") or {})
