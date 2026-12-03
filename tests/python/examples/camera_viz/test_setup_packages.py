# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise setup's real shell flow with isolated package-manager stand-ins."""

import errno
import json
import os
import pty
import re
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
import shutil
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
        # Stop at the build handoff unless a test runs setup to its end;
        # never install or compile anything either way.
        sys.exit(0 if os.environ.get('SETUP_INSTALL_OK') else 42)
elif name == 'sudo' and 'install' in args:
    if os.environ.get('SETUP_APT_FAIL'):
        sys.exit(100)
    Path(os.environ['SETUP_MISSING']).write_text('[]')
    if 'cmake' in args:
        shutil.copy(sys.argv[0], Path(sys.argv[0]).with_name('cmake'))
elif name == 'cmake' and os.environ.get('SETUP_CMAKE_FAIL'):
    print('CMake Error: synthetic configure failure')
    sys.exit(1)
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
    script = tmp_path / "repo/examples/camera_viz/scripts/_install_deps.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(
        repo_root() / "examples/camera_viz/scripts/_install_deps.sh", script
    )
    (tmp_path / "repo/pyproject.toml").touch()
    (tmp_path / "repo/VERSION").write_text("1.7.x\n")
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
    return run


def _install_calls(calls):
    return [call for call in calls if call[:3] == ["uv", "pip", "install"]]


@pytest.mark.parametrize("packages", [ORIN_MISSING, THOR_MISSING])
@pytest.mark.parametrize("argus", [(), ("--with-argus",)])
def test_source_setup_provisions_qa_packages_before_build(
    setup, tmp_path, packages, argus
):
    if argus:  # QA's Orin has the Multimedia API headers --with-argus needs
        _fake_argus_headers(tmp_path)
    code, output, calls = setup(
        "--jetson", "--build-from-source", *argus, packages=packages, answers=["yes"]
    )
    assert code == BUILD_REACHED, output
    apt = next(call for call in calls if call[0] == "sudo" and "install" in call)
    assert apt[apt.index("--no-install-recommends") + 1 :] == packages
    assert calls.index(apt) < calls.index(_install_calls(calls)[0])
    assert "source build (Televiz)" in output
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


ARGUS_HEADERS = "/usr/src/jetson_multimedia_api/argus"
ARGUS_BUILD = (
    "examples/camera_viz/python/isaaccapture_examples/camera_viz/argus/build.sh"
)
ARGUS_SOFT_FAIL = "Argus source build failed - type: argus will be unavailable"


def _deploy_install_args():
    """The _install_deps.sh flags ``camera_viz.sh deploy --with-argus`` sends."""
    text = (repo_root() / "examples/camera_viz/camera_viz.sh").read_text()
    base = re.search(r"bash scripts/_install_deps\.sh ([^\"$]*)\$argus_flag", text)
    flag = re.search(r'--with-argus\)\s+argus_flag="([^"]*)"', text)
    assert base and flag, "deploy's _install_deps.sh invocation moved"
    return [*base.group(1).split(), *flag.group(1).split()]


def _fake_argus_headers(tmp_path):
    """Point the copied setup script's Argus header gate at a temporary dir."""
    script = tmp_path / "repo/examples/camera_viz/scripts/_install_deps.sh"
    text = script.read_text()
    assert text.count(ARGUS_HEADERS) == 1, "Argus header gate moved"
    headers = tmp_path / "jetson_multimedia_api/argus"
    headers.mkdir(parents=True)
    script.write_text(text.replace(ARGUS_HEADERS, str(headers)))


@pytest.fixture
def argus_host(setup, tmp_path, monkeypatch):
    """A Jetson with Argus headers, no system cmake, and setup that runs to its end."""
    _fake_argus_headers(tmp_path)
    build = tmp_path / "repo" / ARGUS_BUILD
    build.parent.mkdir(parents=True)
    shutil.copy(repo_root() / ARGUS_BUILD, build)

    venv_bin = tmp_path / "venv/bin"
    venv_bin.mkdir()
    fake_bin = tmp_path / "bin"
    shutil.copy(fake_bin / "python3", venv_bin / "python")
    (venv_bin / "activate").write_text(
        f'export VIRTUAL_ENV="{venv_bin.parent}"\n'
        '_OLD_PATH="$PATH"; export PATH="$VIRTUAL_ENV/bin:$PATH"\n'
        'deactivate() { export PATH="$_OLD_PATH"; unset VIRTUAL_ENV; }\n'
    )

    # Every host tool except cmake, so its absence does not depend on the host.
    host_bin = tmp_path / "host_bin"
    host_bin.mkdir()
    for directory in os.environ["PATH"].split(os.pathsep)[1:]:
        if not os.path.isdir(directory):
            continue
        for entry in os.scandir(directory):
            link = host_bin / entry.name
            if entry.name != "cmake" and not link.exists():
                link.symlink_to(entry.path)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{host_bin}")
    monkeypatch.setenv("SETUP_INSTALL_OK", "1")
    monkeypatch.delenv("SETUP_CMAKE_FAIL", raising=False)

    def run(*args, cmake=False, answers=None):
        if cmake:
            shutil.copy(fake_bin / "python3", fake_bin / "cmake")
        return setup("--wheel", str(setup.wheel), "--no-v4l2", *args, answers=answers)

    return run


def _cmake_calls(calls):
    return [call for call in calls if call[0] == "cmake"]


def _apt_installs(calls):
    return [call for call in calls if call[0] == "sudo" and "install" in call]


def test_argus_setup_offers_missing_cmake_before_build(argus_host):
    code, output, calls = argus_host("--jetson", "--with-argus", answers=["y"])
    assert code == 0, output
    assert "Missing system packages for the Argus native source" in output
    (apt,) = _apt_installs(calls)
    assert apt[apt.index("--no-install-recommends") + 1 :] == ["cmake"]
    assert calls.index(apt) < calls.index(_cmake_calls(calls)[0])
    assert "extras  argus" in output
    assert "setup complete" in output


@pytest.mark.parametrize("answers", [None, ["n"]])
def test_argus_setup_without_cmake_fails_unless_approved(argus_host, answers):
    code, output, calls = argus_host("--jetson", "--with-argus", answers=answers)
    assert code == 1, output
    assert "sudo apt-get install -y --no-install-recommends cmake" in output
    assert "aborted" in output
    assert not _apt_installs(calls)
    assert "cmake: command not found" not in output
    assert "setup complete" not in output


@pytest.mark.parametrize("mode", [(), ("--sender-only",)])
def test_argus_build_failure_fails_setup(argus_host, monkeypatch, mode):
    monkeypatch.setenv("SETUP_CMAKE_FAIL", "1")
    code, output, calls = argus_host(
        *mode, "--jetson", "--with-argus", cmake=True, answers=["y"]
    )
    assert code == 1, output
    assert _cmake_calls(calls)
    assert "--with-argus: the native Argus source build failed" in output
    assert ARGUS_SOFT_FAIL not in output
    assert "setup complete" not in output


@pytest.mark.parametrize("cmake", [False, True])
def test_deploy_argus_keeps_soft_fail(argus_host, monkeypatch, cmake):
    monkeypatch.setenv("SETUP_CMAKE_FAIL", "1")
    # The RTP prompt that --sender-only always brings is answered; any further
    # prompt (a cmake offer) gets the default "n" and would abort setup.
    code, output, calls = argus_host(
        *_deploy_install_args(), cmake=cmake, answers=["y"]
    )
    assert code == 0, output
    assert not any("cmake" in call for call in _apt_installs(calls))
    assert "Argus native source" not in output
    assert ("cmake: command not found" in output) != cmake
    assert ARGUS_SOFT_FAIL in output
    assert "setup complete" in output


def test_setup_without_argus_is_unchanged(argus_host):
    code, output, calls = argus_host("--jetson")
    assert code == 0, output
    assert not _apt_installs(calls)
    assert not _cmake_calls(calls)
    assert "extras  none" in output
    assert "setup complete" in output


def _no_argus_headers(tmp_path):
    shutil.rmtree(tmp_path / "jetson_multimedia_api")


@pytest.mark.parametrize("mode", [(), ("--sender-only",)])
def test_argus_setup_without_headers_fails_before_install(argus_host, tmp_path, mode):
    _no_argus_headers(tmp_path)
    code, output, calls = argus_host(*mode, "--jetson", "--with-argus", cmake=True)
    assert code == 1, output
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output)
    assert re.search(
        r"^error: --with-argus: .*jetson_multimedia_api/argus", plain, re.M
    )
    # Stopped before CUDA detection (check_cuda.py), the banner, the venv
    # and any package work: no stand-in was called at all.
    assert calls == []
    assert "extras" not in output
    assert "setup complete" not in output


def test_deploy_argus_without_headers_warns_and_drops_argus(argus_host, tmp_path):
    _no_argus_headers(tmp_path)
    code, output, calls = argus_host(*_deploy_install_args(), cmake=True, answers=["y"])
    assert code == 0, output
    assert "warning:" in output and "jetson_multimedia_api/argus" in output
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output).replace("\r", "")
    assert re.search(r"^\s*extras  rtp$", plain, re.M), plain
    assert not _cmake_calls(calls)
    assert "setup complete" in output
