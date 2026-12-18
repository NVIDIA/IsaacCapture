# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hand inputs.

Every glove plugin, and the synthetic one, injects into the OpenXR hand layer,
so one ``HandsSource`` reads them all. A row only names the plugin to start.
"""

from .plugins import InputSpec, PluginSpec

_INSTALL = "then `cmake --install build`"

HAND_INPUTS: dict[str, InputSpec] = {
    spec.name: spec
    for spec in (
        InputSpec("optical", "headset hand tracking (PICO, Quest) through CloudXR"),
        InputSpec(
            "manus",
            "Manus gloves",
            PluginSpec(
                name="manus_hand_plugin",
                root_id="manus",
                build_hint=(
                    "run src/plugins/manus/install_manus.sh for the Manus SDK, "
                    f"rebuild, {_INSTALL}"
                ),
                args=("--datasets=human",),
            ),
        ),
        InputSpec(
            "wuji",
            "Wuji glove",
            PluginSpec(
                name="wuji_glove_plugin",
                root_id="wuji_glove",
                build_hint=(
                    "install the wuji SDK and build with "
                    f"-DBUILD_PLUGIN_WUJI_GLOVE=ON, {_INSTALL}"
                ),
            ),
        ),
        InputSpec(
            "haptikos",
            "Haptikos gloves",
            PluginSpec(
                name="haptikos_hands_plugin",
                root_id="haptikos",
                build_hint=(
                    "install the Haptikos SDK so CMake finds HaptikosAPI, "
                    f"rebuild, {_INSTALL}"
                ),
            ),
        ),
        InputSpec(
            "sharpa",
            "Sharpa AvatarExo glove",
            PluginSpec(
                name="avatar_hand_plugin",
                root_id="sharpa_avatar",
                build_hint=(
                    "install avatar-sdk and build with "
                    f"-DBUILD_PLUGIN_SHARPA_AVATAR=ON, {_INSTALL}"
                ),
                args=("--datasets=human",),
            ),
        ),
        InputSpec(
            "synthetic",
            "hands synthesized from the controllers",
            PluginSpec(
                name="controller_synthetic_hands",
                root_id="synthetic_hands",
                build_hint=f"build with -DBUILD_PLUGINS=ON (the default), {_INSTALL}",
            ),
        ),
    )
}
