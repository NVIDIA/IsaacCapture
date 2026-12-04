# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One module of the example names the package its cameras come from."""

from __future__ import annotations

import ast
import importlib
import tomllib

import pytest
from _app import EXAMPLE_DIR

from isaaccapture_examples.televiz import cameras

REPO_ROOT = EXAMPLE_DIR.parents[1]
PACKAGE_DIR = EXAMPLE_DIR / "python" / "isaaccapture_examples" / "televiz"
TESTS_DIR = REPO_ROOT / "tests" / "python" / "examples" / "televiz"
SEAM = PACKAGE_DIR / "cameras" / "__init__.py"


def _names_the_package(path) -> list:
    """Lines of ``path`` that import the camera package or spell its name
    in a string, which is how a late import would."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            # `from a.b import c` names a.b and a.b.c.
            module = node.module or ""
            modules = [module] + [f"{module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            modules = [node.value] if cameras.PACKAGE in node.value else []
        else:
            continue
        if any(cameras.PACKAGE in module for module in modules):
            found.append(node.lineno)
    return found


@pytest.mark.parametrize(
    "line",
    [
        f"import {cameras.PACKAGE}",
        f"from {cameras.PACKAGE} import sources",
        f"from {cameras.PACKAGE}.sources import build_stereo_camera",
        "from {} import {}".format(*cameras.PACKAGE.rsplit(".", 1)),
        f"importlib.import_module('{cameras.PACKAGE}.sources')",
    ],
)
def test_the_check_sees_every_way_of_naming_the_package(tmp_path, line):
    path = tmp_path / "module.py"
    path.write_text(f"import importlib\n{line}\n")
    assert _names_the_package(path) == [2]


@pytest.mark.parametrize("folder", [PACKAGE_DIR, TESTS_DIR], ids=["example", "tests"])
def test_only_the_seam_names_the_camera_package(folder):
    files = [path for path in sorted(folder.rglob("*.py")) if path != SEAM]
    assert files, f"no Python files under {folder}"
    named = {
        str(path.relative_to(folder)): lines
        for path in files
        if (lines := _names_the_package(path))
    }
    assert named == {}, f"import these through televiz.cameras: {named}"


@pytest.mark.parametrize(
    "part, module",
    [
        ("sources", "sources"),
        ("frames", "pipeline"),
        ("placements", "placements"),
        ("controls", "controls"),
        ("viewer", "camera_viz"),
        ("viewer_config", "config"),
        ("cloudxr_env", "cloudxr_env"),
    ],
)
def test_each_part_is_the_camera_package_s_own_module(part, module):
    if part == "viewer":
        pytest.importorskip("isaaccapture.cloudxr")  # the viewer starts the runtime
    accessor = getattr(cameras, part)
    # The tests' guard stands in front of the viewer; ask what it guards.
    accessor = getattr(accessor, "real", accessor)
    assert accessor() is importlib.import_module(f"{cameras.PACKAGE}.{module}")


def test_the_install_step_names_the_camera_package_s_folder():
    folder = cameras.PACKAGE.rsplit(".", 1)[1]
    assert f"./examples/{folder}" in cameras.INSTALL
    assert (REPO_ROOT / "examples" / folder / "pyproject.toml").is_file()


def test_the_example_requires_the_camera_package_and_says_where_it_is():
    """It is on no package index, so the requirement comes with its path."""
    folder = REPO_ROOT / "examples" / cameras.PACKAGE.rsplit(".", 1)[1]
    name = tomllib.loads((folder / "pyproject.toml").read_text())["project"]["name"]
    example = tomllib.loads((EXAMPLE_DIR / "pyproject.toml").read_text())
    assert name in example["project"]["dependencies"]
    source = example["tool"]["uv"]["sources"][name]
    assert (EXAMPLE_DIR / source["path"]).resolve() == folder
