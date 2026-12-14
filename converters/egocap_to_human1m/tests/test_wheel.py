# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The built wheel runs from a fresh environment without the converter source tree on the path.

``data_quality_toolkit`` is not an installable distribution (its project sets ``package = false``), so the
wheel's declared dependency on it cannot be satisfied from an index. The environment therefore installs the
wheel without dependencies, installs the third-party requirements, and supplies ``data_quality_toolkit`` the way
the README documents: the repository root on ``PYTHONPATH``."""

import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest
import synth
import yaml

CONVERTER = Path(__file__).resolve().parents[1]
REQUIREMENTS = ["numpy", "scipy", "zarr>=3", "pyyaml", "pyarrow", "opencv-python-headless", "jsonschema"]

pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason="uv is needed to build and install the wheel")


def _run(*args, **kwargs):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, check=False, **kwargs)


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    work = tmp_path_factory.mktemp("wheel")
    source = work / "src"
    shutil.copytree(
        CONVERTER, source, ignore=shutil.ignore_patterns("__pycache__", ".ruff_cache", "build", "*.egg-info", "tests")
    )
    built = _run("uv", "build", "--wheel", "--out-dir", work / "dist", source)
    if built.returncode != 0:
        pytest.skip(f"cannot build the wheel here: {built.stderr[-300:]}")
    return next((work / "dist").glob("*.whl"))


@pytest.fixture(scope="module")
def env_python(wheel, tmp_path_factory):
    repo = CONVERTER.parents[1]
    if repo.parent.name == "worktrees" and repo.parents[1].name.endswith(".repodata"):
        venv = repo.parents[1] / "venv" / "egocap-h1m-wheel"
    else:
        venv = tmp_path_factory.mktemp("venv") / "wheel-env"
    python = venv / "bin" / "python"
    if not python.exists():
        made = _run("uv", "venv", "--python", "3.12", venv)
        if made.returncode != 0:
            pytest.skip(f"cannot create the environment: {made.stderr[-300:]}")
    deps = _run("uv", "pip", "install", "--python", python, *REQUIREMENTS)
    if deps.returncode != 0:
        pytest.skip(f"cannot install third-party requirements (offline?): {deps.stderr[-300:]}")
    ours = _run("uv", "pip", "install", "--python", python, "--no-deps", "--reinstall", wheel)
    assert ours.returncode == 0, ours.stderr
    return python


def _env(repo_root):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(repo_root)  # data_quality_toolkit only; the converter must come from the wheel
    return env


def test_wheel_contents_and_declared_dependency(wheel):
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        meta = z.read(next(n for n in names if n.endswith("METADATA"))).decode()
        entry = z.read(next(n for n in names if n.endswith("entry_points.txt"))).decode()
    modules = {Path(n).name for n in names if n.startswith("egocap_to_human1m/") and n.endswith(".py")}
    assert {"convert.py", "verify.py", "prepare.py", "hands.py", "subtasks.py", "rows.py", "native.py"} <= modules
    assert not [n for n in names if "tests" in Path(n).parts or n.startswith("egocap/")]
    assert "Requires-Dist: isaaccapture-data-quality-toolkit[human1m]" in meta
    assert "egocap-to-human1m = egocap_to_human1m.cli:main" in entry


def test_installed_command_runs_without_the_converter_source(env_python, repo_root, tmp_path):
    cli = env_python.parent / "egocap-to-human1m"
    helped = _run(cli, "--help", cwd=tmp_path, env=_env(repo_root))
    assert helped.returncode == 0 and "inspect" in helped.stdout
    where = _run(
        env_python, "-c", "import egocap_to_human1m as m; print(m.__file__)", cwd=tmp_path, env=_env(repo_root)
    )
    assert "site-packages" in where.stdout and str(CONVERTER) not in where.stdout


def test_installed_package_converts_and_validates(env_python, repo_root, tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    spec = synth.Spec()
    take = synth.build_session(archive, spec)
    labels = synth.write_labels(tmp_path / "labels.parquet", synth.label_records(spec))
    delivery = tmp_path / "delivery.yaml"
    delivery.write_text(yaml.safe_dump(synth.delivery_dict(labels)))
    cli = env_python.parent / "egocap-to-human1m"
    out = tmp_path / "out"
    inspected = _run(cli, "inspect", take, "--metadata", delivery, cwd=tmp_path, env=_env(repo_root))
    assert inspected.returncode == 0, inspected.stderr
    converted = _run(cli, "convert", take, "--metadata", delivery, "--output", out, cwd=tmp_path, env=_env(repo_root))
    assert converted.returncode == 0, converted.stderr
    assert json.loads(converted.stdout)["ok"] is True
    checked = _run(cli, "validate", out, "--source", take, cwd=tmp_path, env=_env(repo_root))
    assert checked.returncode == 0, checked.stderr


def test_installed_package_cannot_find_the_writer_without_the_repository_root(env_python, tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = _run(env_python, "-c", "import data_quality_toolkit", cwd=tmp_path, env=env)
    assert out.returncode != 0
