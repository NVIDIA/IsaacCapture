# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise setup's real shell flow with isolated package-manager stand-ins."""

import errno
import json
import os
import pty
import select
import shutil
import signal
import subprocess
import sys
import time

import pytest
from repo_paths import repo_root


ORIN_MISSING = ["glslang-tools", "patchelf"]
THOR_MISSING = [
    "libxrandr-dev",
    "libxinerama-dev",
    "libxcursor-dev",
    "libxi-dev",
    "libxext-dev",
    "libxkbcommon-dev",
    *ORIN_MISSING,
]
BUILD_REACHED = 42

STAND_IN = """
import json
import os
from pathlib import Path
import sys

name = Path(sys.argv[0]).name
args = sys.argv[1:]
with open(os.environ['SETUP_CALLS'], 'a') as log:
    log.write(json.dumps([name, *args]) + '\\n')
if name == 'python3':
    print('/toolkit\\t13\\t0\\t/toolkit' if '--detect' in args else '3.12')
elif name == 'dpkg-query':
    missing = json.loads(Path(os.environ['SETUP_MISSING']).read_text())
    if args[-1] in missing:
        sys.exit(1)
    print('install ok installed', end='')
elif name == 'pkg-config':
    sys.exit(1)
elif name == 'uv':
    if args[:2] == ['pip', 'compile']:
        index = os.environ.get('SETUP_INDEX', '')
        if index == 'final' or (index == 'rc' and '--pre' in args):
            print('isaaccapture==1.7.3' if index == 'final' else 'isaaccapture==1.7.3rc1')
    elif args[:2] == ['pip', 'show']:
        sys.exit(1)
    elif args[:2] == ['pip', 'install']:
        sys.exit(42)  # Stop at the build handoff; never install or compile anything.
elif name == 'sudo' and 'install' in args:
    if os.environ.get('SETUP_APT_FAIL'):
        sys.exit(100)
    Path(os.environ['SETUP_MISSING']).write_text('[]')
"""


def _terminal_run(command, answers):
    pid, fd = pty.fork()
    if pid == 0:
        os.execve(command[0], command, os.environ.copy())
    output = pending = b""
    responses = iter(answers)
    deadline = time.monotonic() + 15
    try:
        while True:
            if time.monotonic() > deadline:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                pytest.fail(f"setup did not finish: {output.decode()}")
            if not select.select([fd], [], [], 0.1)[0]:
                continue
            try:
                data = os.read(fd, 65536)
            except OSError as error:
                if error.errno != errno.EIO:
                    raise
                break
            if not data:
                break
            output += data
            pending += data
            if b"[y/N]" in pending:
                os.write(fd, (next(responses, "n") + "\n").encode())
                pending = b""
        _, status = os.waitpid(pid, 0)
        return os.waitstatus_to_exitcode(status), output.decode()
    finally:
        os.close(fd)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    script = tmp_path / "repo/examples/televiz/cameras/scripts/_install_deps.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(
        repo_root() / "examples/televiz/cameras/scripts/_install_deps.sh", script
    )
    (tmp_path / "repo/pyproject.toml").touch()
    (tmp_path / "repo/VERSION").write_text("1.7.x\n")
    # The viewer the full setup installs: the televiz example, one folder up.
    viewer = tmp_path / "repo/examples/televiz/pyproject.toml"
    viewer.write_text('[project]\nname = "isaaccapture-examples-televiz"\n')
    venv = tmp_path / "venv"
    venv.mkdir()
    wheel = tmp_path / "isaaccapture.whl"
    wheel.touch()
    calls = tmp_path / "calls.jsonl"
    calls.touch()
    missing = tmp_path / "missing.json"
    missing.write_text("[]")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    # Stub runtime probes too, so the host's GStreamer plugins are never loaded.
    for name in (
        "python3",
        "uv",
        "dpkg-query",
        "sudo",
        "apt-get",
        "pkg-config",
        "gst-inspect-1.0",
    ):
        executable = fake_bin / name
        executable.write_text(f"#!{sys.executable}\n" + STAND_IN)
        executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake_bin) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("SETUP_CALLS", str(calls))
    monkeypatch.setenv("SETUP_MISSING", str(missing))
    monkeypatch.delenv("SETUP_INDEX", raising=False)
    monkeypatch.delenv("SETUP_APT_FAIL", raising=False)
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is required")

    def run(*args, packages=(), answers=None):
        missing.write_text(json.dumps(list(packages)))
        command = [bash, str(script), "--venv", str(venv), "--no-oakd", *args]
        if answers is None:
            result = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
                check=False,
                timeout=15,
            )
            code, output = result.returncode, result.stdout
        else:
            code, output = _terminal_run(command, answers)
        recorded = [json.loads(line) for line in calls.read_text().splitlines()]
        return code, output, recorded

    run.wheel = wheel
    run.viewer = viewer
    return run


def _install_calls(calls):
    return [call for call in calls if call[:3] == ["uv", "pip", "install"]]


@pytest.mark.parametrize("packages", [ORIN_MISSING, THOR_MISSING])
@pytest.mark.parametrize("argus", [(), ("--with-argus",)])
def test_source_setup_provisions_qa_packages_before_build(setup, packages, argus):
    code, output, calls = setup(
        "--jetson", "--build-from-source", *argus, packages=packages, answers=["yes"]
    )
    assert code == BUILD_REACHED, output
    apt = next(call for call in calls if call[0] == "sudo" and "install" in call)
    assert apt[apt.index("--no-install-recommends") + 1 :] == packages
    assert calls.index(apt) < calls.index(_install_calls(calls)[0])
    assert "source build (visualization module)" in output
    assert all(not package.startswith("clang-format") for package in apt)


@pytest.mark.parametrize("answers", [None, ["n"]])
def test_missing_packages_stop_unapproved_build_with_apt_command(setup, answers):
    code, output, calls = setup(
        "--build-from-source", packages=THOR_MISSING, answers=answers
    )
    assert code == 1, output
    command = "sudo apt-get install -y --no-install-recommends "
    assert command + " ".join(THOR_MISSING) in output
    assert not any(call[0] == "sudo" for call in calls)
    assert not _install_calls(calls)
    assert "CMake Error" not in output


def test_failed_apt_install_stops_before_build(setup, monkeypatch):
    monkeypatch.setenv("SETUP_APT_FAIL", "1")
    code, output, calls = setup(
        "--build-from-source", packages=ORIN_MISSING, answers=["y"]
    )
    assert code == 100, output
    assert not _install_calls(calls)


def test_already_installed_source_prerequisites_need_no_approval(setup):
    code, output, calls = setup("--build-from-source")
    assert code == BUILD_REACHED, output
    assert not any(call[0] == "sudo" for call in calls)
    assert "Missing system packages" not in output


@pytest.mark.parametrize("index", ["final", "rc", "wheel"])
def test_binary_install_skips_source_prerequisites(setup, monkeypatch, index):
    monkeypatch.setenv("SETUP_INDEX", index)
    args = ["--wheel", str(setup.wheel)] if index == "wheel" else []
    code, output, calls = setup(*args, packages=THOR_MISSING)
    assert code == BUILD_REACHED, output
    assert not any(call[0] in {"sudo", "dpkg-query"} for call in calls)


def test_index_fallback_checks_packages_before_source_build_prompt(setup):
    code, output, calls = setup(packages=ORIN_MISSING, answers=["y", "y"])
    assert code == BUILD_REACHED, output
    assert output.index("sudo apt-get install") < output.index(
        "Build isaaccapture from source now?"
    )
    assert _install_calls(calls)


def test_sender_only_keeps_rtp_provisioning_without_source_build_packages(setup):
    code, output, calls = setup("--sender-only", packages=THOR_MISSING, answers=["y"])
    assert code == BUILD_REACHED, output
    assert "Missing system packages for the RTP path" in output
    assert not any(call[0] == "dpkg-query" for call in calls)
    apt = next(call for call in calls if call[0] == "sudo" and "install" in call)
    assert not set(ORIN_MISSING).intersection(apt)


def test_rtp_setup_asks_for_python_headers_of_a_system_python_only(setup, tmp_path):
    """PyGObject is built against the environment's Python. One that uv
    manages has its own headers, and apt may have no -dev package for its
    version; a system Python needs its -dev package."""
    venv_python = tmp_path / "venv" / "bin" / "python"
    venv_python.parent.mkdir()

    def base_installation(prefix):
        # Stands in for the environment's Python, asked for sys.base_prefix.
        venv_python.write_text(f"#!/bin/sh\necho {prefix}\n")
        venv_python.chmod(0o755)

    base_installation("/home/user/.local/share/uv/python/cpython-3.12")
    code, output, _ = setup("--with-rtp", "--wheel", str(setup.wheel))
    assert code == 1, output
    assert "Missing system packages for the RTP path" in output
    assert "python3.12-dev" not in output

    base_installation("/usr")
    code, output, _ = setup("--with-rtp", "--wheel", str(setup.wheel))
    assert code == 1, output
    assert "python3.12-dev" in output

    # An environment that exists keeps its Python: the headers asked for
    # are that version's, not those of --python.
    base_installation("/usr 3.11")
    code, output, _ = setup("--with-rtp", "--wheel", str(setup.wheel))
    assert code == 1, output
    assert "python3.11-dev" in output
    assert "python3.12-dev" not in output


def test_full_setup_without_the_viewer_beside_it_stops_before_installing(setup):
    """A copy of the folder alone, as deploy puts on a robot, has no televiz
    to install: say so before the package index or a source build is tried."""
    setup.viewer.unlink()
    code, output, calls = setup("--wheel", str(setup.wheel))
    assert code == 1, output
    assert "televiz example, which is not beside this folder" in output
    assert "--sender-only" in output
    assert not any(call[0] == "uv" for call in calls)


def test_sender_only_setup_needs_no_viewer_beside_it(setup):
    setup.viewer.unlink()
    code, output, _ = setup("--sender-only", answers=["y"])
    assert code == BUILD_REACHED, output
    assert "televiz example" not in output
