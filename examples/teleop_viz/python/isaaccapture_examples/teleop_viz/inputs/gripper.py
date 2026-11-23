# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gripper inputs: what can place the gripper target, and the plugin each needs."""

from .plugins import InputSpec, PluginSpec

_INSTALL = "then `cmake --install build`"
_BUNDLED = "reinstall the isaaccapture wheel, which ships it"

# The collection controller_se3_tracker pushes to unless told otherwise.
DEFAULT_SE3_COLLECTION = "se3_tracker"

GRIPPER_INPUTS: dict[str, InputSpec] = {
    spec.name: spec
    for spec in (
        InputSpec("controller", "XR controller: its grip pose, the trigger closes"),
        InputSpec("hand", "tracked hand: its wrist pose, a pinch closes"),
        InputSpec(
            "vive-tracker",
            "VIVE Ultimate Tracker: its pose, in the VIVEHub frame",
            PluginSpec(
                name="vive_se3_tracker",
                root_id="vive_se3_tracker",
                build_hint=(
                    "install VIVEHub and build with "
                    f"-DVUT_SDK_DIR=<VIVEHub-Linux/sdk>, {_INSTALL}"
                ),
            ),
        ),
        InputSpec(
            "controller-se3",
            "XR controller grip pose, republished as an SE3 tracker",
            PluginSpec(
                name="controller_se3_tracker",
                # Empty: the launcher puts a root id first on the command line,
                # where this plugin expects the hand.
                root_id="",
                build_hint=f"build with -DBUILD_PLUGINS=ON (the default), {_INSTALL}",
            ),
        ),
        InputSpec(
            "keyboard",
            "keys in this terminal: W/S A/D Q/E move, Z/X T/G C/V turn, K grips",
        ),
        InputSpec(
            "spacemouse",
            "3Dconnexion SpaceMouse: the cap moves and turns, the left button grips",
            PluginSpec(
                name="spacemouse",
                root_id="spacemouse",
                build_hint=_BUNDLED,
                bundled=True,
            ),
        ),
        InputSpec(
            "gamepad",
            "gamepad: sticks and D-pad move and turn, the west button grips",
            PluginSpec(
                name="gamepad", root_id="gamepad", build_hint=_BUNDLED, bundled=True
            ),
        ),
    )
}
