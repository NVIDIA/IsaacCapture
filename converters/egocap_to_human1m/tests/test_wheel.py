# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The documented checkout workflow: build the wheel, install it with its dependencies into a fresh venv, run it.

The shard writer is ``data_quality_toolkit`` in the repository, imported from a checkout, so the environment runs
the installed command with the repository root as the only ``PYTHONPATH`` entry. The dependencies come from the
package index, so these tests need the network; they skip only when ``uv`` or the index is unavailable, and a build
or install failure is a test failure."""

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest
import synth
import yaml

CONVERTER = Path(__file__).resolve().parents[1]
INDEX = "https://pypi.org/simple/"

pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason="uv is needed to build and install the wheel")


def _run(*args, **kwargs):
    return subprocess.run([str(a) for a in args], capture_output=True, text=True, check=False, **kwargs)


def _index_reachable() -> bool:
    try:
        urllib.request.urlopen(INDEX, timeout=10).close()
    except (urllib.error.URLError, OSError):
        return False
    return True


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    work = tmp_path_factory.mktemp("wheel")
    source = work / "src"
    shutil.copytree(
        CONVERTER, source, ignore=shutil.ignore_patterns("__pycache__", ".ruff_cache", "build", "*.egg-info", "tests")
    )
    if not _index_reachable():
        pytest.skip("the package index is unreachable: the build backend and dependencies cannot be fetched")
    built = _run("uv", "build", "--wheel", "--out-dir", work / "dist", source)
    assert built.returncode == 0, built.stderr
    return next((work / "dist").glob("*.whl"))


@pytest.fixture(scope="module")
def env_python(wheel, tmp_path_factory):
    venv = tmp_path_factory.mktemp("venv") / "converter-env"
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    made = _run("uv", "venv", "--python", version, venv)
    assert made.returncode == 0, made.stderr
    python = venv / "bin" / "python"
    installed = _run("uv", "pip", "install", "--python", python, wheel)
    assert installed.returncode == 0, installed.stderr
    return python


def _env(repo_root):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(repo_root)  # data_quality_toolkit from the checkout; the converter must come from the wheel
    return env


def test_wheel_contents_and_declared_dependencies(wheel):
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        meta = z.read(next(n for n in names if n.endswith("METADATA"))).decode()
        entry = z.read(next(n for n in names if n.endswith("entry_points.txt"))).decode()
    modules = {Path(n).name for n in names if n.startswith("egocap_to_human1m/") and n.endswith(".py")}
    assert {"convert.py", "verify.py", "prepare.py", "hands.py", "subtasks.py", "rows.py", "native.py"} <= modules
    assert not [n for n in names if "tests" in Path(n).parts or n.startswith("egocap/")]
    requires = [line.split(":", 1)[1].strip() for line in meta.splitlines() if line.startswith("Requires-Dist:")]
    names_required = {r.split(";")[0].split(">")[0].split("[")[0].strip() for r in requires}
    assert {"numpy", "scipy", "zarr", "pyyaml", "jsonschema", "pyarrow", "opencv-python-headless"} <= names_required
    assert not [r for r in requires if "data-quality-toolkit" in r]
    assert "egocap-to-human1m = egocap_to_human1m.cli:main" in entry


def test_installed_command_imports_from_site_packages(env_python, repo_root, tmp_path):
    cli = env_python.parent / "egocap-to-human1m"
    helped = _run(cli, "--help", cwd=tmp_path, env=_env(repo_root))
    assert helped.returncode == 0 and "inspect" in helped.stdout
    where = _run(
        env_python, "-c", "import egocap_to_human1m as m; print(m.__file__)", cwd=tmp_path, env=_env(repo_root)
    )
    assert where.returncode == 0, where.stderr
    assert "site-packages" in where.stdout and str(CONVERTER) not in where.stdout


def test_installed_package_inspects_converts_and_validates(env_python, repo_root, tmp_path):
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
    assert json.loads(checked.stdout)["ok"] is True
