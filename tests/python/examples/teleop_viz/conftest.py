# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from repo_paths import repo_root  # noqa: E402

sys.path.insert(0, str(repo_root() / "examples" / "teleop_viz" / "python"))


@pytest.fixture
def plugin_dir(tmp_path, monkeypatch):
    """An empty directory that is the only place plugins are found."""
    from isaaccapture_examples.teleop_viz.inputs import plugins

    monkeypatch.setattr(plugins, "BUNDLED_PLUGINS_DIR", tmp_path / "bundled")
    monkeypatch.setattr(plugins, "_TREE_ROOT", tmp_path / "tree")
    path = tmp_path / "plugins"
    path.mkdir()
    return path
