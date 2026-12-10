# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One module of the example names the package its cameras come from."""

from __future__ import annotations

import ast
import importlib
import os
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
        ("viewer", "viewer"),
        ("viewer_config", "config"),
        ("cloudxr_env", "cloudxr_env"),
        ("setup_records", "cuda_env"),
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
    assert f"./{cameras.FOLDER}" in cameras.INSTALL
    assert (REPO_ROOT / cameras.FOLDER / "pyproject.toml").is_file()
    package = cameras.PACKAGE.replace(".", "/")
    assert (REPO_ROOT / cameras.FOLDER / "python" / package).is_dir()


def test_the_example_requires_the_camera_package_and_says_where_it_is():
    """It is on no package index, so the requirement comes with its path."""
    folder = REPO_ROOT / cameras.FOLDER
    name = tomllib.loads((folder / "pyproject.toml").read_text())["project"]["name"]
    example = tomllib.loads((EXAMPLE_DIR / "pyproject.toml").read_text())
    assert name in example["project"]["dependencies"]
    source = example["tool"]["uv"]["sources"][name]
    assert (EXAMPLE_DIR / source["path"]).resolve() == folder


def test_setup_installs_each_package_the_example_requires():
    """Setup installs the example without resolving what it requires, since
    the camera package's metadata names CuPy for CUDA 12 whatever the
    toolkit. So the script has to name each requirement itself."""
    folder = REPO_ROOT / cameras.FOLDER
    script = (folder / "scripts" / "_install_deps.sh").read_text()
    # What every setup installs, and what a setup with the viewer adds.
    always = [line for line in script.splitlines() if line.startswith("PKGS=(")]
    viewer = [
        line
        for line in script.splitlines()
        if line.startswith('[[ "$MODE" == full ]] && PKGS=(')
    ]
    assert len(always) == 1 and len(viewer) == 1
    installed = always[0] + viewer[0]
    name = tomllib.loads((folder / "pyproject.toml").read_text())["project"]["name"]
    example = tomllib.loads((EXAMPLE_DIR / "pyproject.toml").read_text())
    for requirement in example["project"]["dependencies"]:
        if requirement == name:
            assert 'uv pip install --python "$PY" -e "$TELEVIZ_CAMERAS_DIR"' in script
        elif requirement == "isaaccapture[cloudxr]":
            assert 'ISAACCAPTURE_EXTRAS="[cloudxr]"' in script
            assert '"$ISAACCAPTURE_PKG"' in viewer[0]
        else:
            assert f'"{requirement}"' in installed, requirement


def test_the_app_takes_the_cuda_toolkit_the_setup_script_recorded(
    tmp_path, monkeypatch
):
    """CuPy finds some toolkits only through CUDA_PATH, which setup writes
    into the environment it builds."""
    from isaaccapture_examples.televiz import app

    record = cameras.setup_records().RECORD
    (tmp_path / record).write_text("/opt/a-cuda-toolkit\n")
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    monkeypatch.setenv("CUDA_PATH", "")
    monkeypatch.setenv("CUDA_HOME", "")
    config = EXAMPLE_DIR / "configs" / "stabilized" / "synthetic.yaml"
    assert app.main([str(config), "--mode", "none", "--check"]) == 0
    assert os.environ["CUDA_PATH"] == "/opt/a-cuda-toolkit"


def test_a_cuda_path_of_your_own_is_kept(tmp_path, monkeypatch):
    from isaaccapture_examples.televiz import app

    (tmp_path / cameras.setup_records().RECORD).write_text("/opt/a-cuda-toolkit\n")
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    monkeypatch.setenv("CUDA_PATH", "/usr/local/cuda")
    config = EXAMPLE_DIR / "configs" / "stabilized" / "synthetic.yaml"
    assert app.main([str(config), "--mode", "none", "--check"]) == 0
    assert os.environ["CUDA_PATH"] == "/usr/local/cuda"
