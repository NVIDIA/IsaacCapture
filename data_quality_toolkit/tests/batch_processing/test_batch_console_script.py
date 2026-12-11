# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import importlib
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _declared_target() -> str:
    return tomllib.loads(PYPROJECT.read_text())["project"]["scripts"]["episode-batch"]


def test_episode_batch_console_script_target_resolves_to_a_callable_returning_an_exit_code(capsys):
    module_name, _, attribute = _declared_target().partition(":")
    entry = getattr(importlib.import_module(module_name), attribute)

    assert callable(entry)
    assert entry(["processes"]) == 0
    assert "command_smoothness" in capsys.readouterr().out


def test_package_list_covers_every_package_directory():
    declared = set(tomllib.loads(PYPROJECT.read_text())["tool"]["setuptools"]["packages"])
    root = PYPROJECT.parent
    found = {
        ".".join(("data_quality_toolkit", *init.parent.relative_to(root).parts))
        if init.parent != root
        else "data_quality_toolkit"
        for init in root.rglob("__init__.py")
        if not {"tests", ".venv", "__pycache__"} & set(init.relative_to(root).parts)
    }
    assert declared == found
