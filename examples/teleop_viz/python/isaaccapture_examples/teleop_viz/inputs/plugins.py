# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an ``--input`` name stands for, and the device plugin it needs."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from isaaccapture.plugin_manager import PluginManager
from isaaccapture.teleop_session_manager import BUNDLED_PLUGINS_DIR, PluginConfig

# The repo root in a source checkout, the install prefix in an install tree.
_TREE_ROOT = Path(__file__).resolve().parents[6]


@dataclass(frozen=True)
class PluginSpec:
    name: str  # `name` in plugin.yaml, what PluginManager discovers
    root_id: str  # PluginConfig.plugin_root_id
    build_hint: str  # how to get the plugin, naming the CMake flag or SDK step
    args: tuple[str, ...] = ()
    bundled: bool = False  # ships in the wheel under BUNDLED_PLUGINS_DIR


@dataclass(frozen=True)
class InputSpec:
    name: str
    summary: str  # one line for --help
    plugin: PluginSpec | None = None  # None: the OpenXR runtime supplies the data


class MissingPluginError(ValueError):
    """The plugin an input needs is not installed."""


def plugin_search_paths(extra: Sequence[str | Path] = ()) -> list[Path]:
    """``extra`` first, then the wheel's plugins and this tree's installed ones."""
    found = [
        path
        for path in (
            BUNDLED_PLUGINS_DIR,
            _TREE_ROOT / "install" / "plugins",
            _TREE_ROOT / "plugins",
        )
        if path.is_dir()
    ]
    return [Path(path) for path in extra] + found


def plugin_configs(
    spec: InputSpec, search_paths: Sequence[Path], *, flag: str = "--input"
) -> list[PluginConfig]:
    """The plugins to start for ``spec``, which ``flag`` selected.

    Raises:
        MissingPluginError: the plugin is in none of ``search_paths``.
    """
    plugin = spec.plugin
    if plugin is None:
        return []
    existing = [str(path) for path in search_paths if path.is_dir()]
    if plugin.name not in PluginManager(existing).get_plugin_names():
        searched = ", ".join(str(path) for path in search_paths) or "no directory"
        raise MissingPluginError(
            f"{flag} {spec.name} needs the plugin {plugin.name!r}, which is not "
            f"installed (searched: {searched}). To get it: {plugin.build_hint}. "
            "Pass --plugin-dir DIR to search another directory."
        )
    return [
        PluginConfig(
            plugin_name=plugin.name,
            plugin_root_id=plugin.root_id,
            search_paths=list(search_paths),
            plugin_args=list(plugin.args),
            required=True,
        )
    ]
