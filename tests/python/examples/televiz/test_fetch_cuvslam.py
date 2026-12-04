# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""fetch_cuvslam: nothing runs without the license flag, and nothing is
built unless the SDK archive matches its SHA-256 and the clone is the
pinned commit."""

from __future__ import annotations

import hashlib
import http.client
import io
import shlex
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
from repo_paths import repo_root

from isaaccapture_examples.televiz import fetch_cuvslam as fc

FILE = "cuvslam-cpp-0-test.tar.gz"
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _archive(entries: dict[str, bytes], links: dict[str, tuple] | None = None) -> bytes:
    """A .tar.gz of ``entries`` (name -> content) and links (name -> (type,
    target))."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, content in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
        for name, (kind, target) in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type, info.linkname = kind, target
            tar.addfile(info)
    return buffer.getvalue()


SDK = _archive(
    {"bin/libcuvslam.so": b"lib", "include/cuvslam/cuvslam2.h": b"h", "LICENSE": b"l"}
)


@pytest.fixture
def release(monkeypatch):
    """Serve SDK for any URL and record the URLs asked for."""
    asked = []

    def urlopen(url, timeout=None):
        asked.append(url)
        return io.BytesIO(SDK)

    monkeypatch.setattr(fc.urllib.request, "urlopen", urlopen)
    return asked


def test_without_the_license_flag_nothing_is_fetched(
    release, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(fc.subprocess, "run", lambda *a, **k: pytest.fail("ran"))
    assert fc.main(["--prefix", str(tmp_path / "out")]) == 2
    assert release == []
    assert not (tmp_path / "out").exists()
    err = capsys.readouterr().err
    assert "--accept-license" in err and fc.LICENSE_URL in err


# --- the SDK archive --------------------------------------------------------


def test_a_matching_download_is_kept(release, tmp_path):
    archive = fc.download(tmp_path, FILE, hashlib.sha256(SDK).hexdigest())
    assert archive == tmp_path / FILE and archive.read_bytes() == SDK
    assert release == [f"{fc.RELEASE_URL}/{FILE}"]


def test_a_mismatched_download_is_deleted(release, tmp_path):
    with pytest.raises(fc.FetchError, match="SHA-256 mismatch"):
        fc.download(tmp_path, FILE, "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_a_verified_copy_is_not_downloaded_again(release, tmp_path):
    (tmp_path / FILE).write_bytes(SDK)
    fc.download(tmp_path, FILE, hashlib.sha256(SDK).hexdigest())
    assert release == []


def test_a_stale_copy_is_replaced(release, tmp_path):
    (tmp_path / FILE).write_bytes(b"truncated")
    archive = fc.download(tmp_path, FILE, hashlib.sha256(SDK).hexdigest())
    assert archive.read_bytes() == SDK


@pytest.mark.parametrize(
    "error", [OSError("no route to host"), http.client.IncompleteRead(b"half")]
)
def test_a_failed_download_leaves_nothing(tmp_path, monkeypatch, error):
    class Broken(io.BytesIO):
        def read(self, *args):
            raise error

    monkeypatch.setattr(fc.urllib.request, "urlopen", lambda url, timeout: Broken())
    with pytest.raises(fc.FetchError, match="download failed"):
        fc.download(tmp_path, FILE, "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_the_checkout_is_this_repository():
    assert fc.checkout_root() == repo_root()


def test_a_copy_outside_isaac_capture_has_no_checkout(tmp_path, monkeypatch):
    # Installed into an environment that sits in some other repository.
    (tmp_path / ".git").mkdir()
    installed = tmp_path / ".venv" / "site-packages" / "televiz" / "fetch_cuvslam.py"
    monkeypatch.setattr(fc, "__file__", str(installed))
    assert fc.checkout_root() is None
    assert fc.resolve_prefix(tmp_path / "cuvslam") == tmp_path / "cuvslam"


def test_a_prefix_inside_this_checkout_is_refused(tmp_path):
    with pytest.raises(fc.FetchError, match="inside this checkout"):
        fc.resolve_prefix(repo_root() / "build" / "cuvslam")
    with pytest.raises(fc.FetchError, match="inside this checkout"):
        fc.resolve_prefix(repo_root())
    link = tmp_path / "link"
    link.symlink_to(repo_root() / "examples")
    with pytest.raises(fc.FetchError, match="inside this checkout"):
        fc.resolve_prefix(link / "cuvslam")


def test_a_prefix_outside_the_checkout_is_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert fc.resolve_prefix(Path("sdk")) == tmp_path / "sdk"


@pytest.mark.parametrize(
    "cuda, glibc, expected",
    [
        (12, "2.35", "cuda12.6.3-ubuntu22.04"),
        (13, "2.38", "cuda13.2.0-ubuntu22.04"),  # newer than 22.04, older than 24.04
        (12, "2.39", "cuda12.6.3-ubuntu24.04"),
        (13, "2.41", "cuda13.2.0-ubuntu24.04"),
    ],
)
def test_the_archive_follows_cuda_and_the_c_library(cuda, glibc, expected):
    file, _ = fc.select_archive(cuda, "x86_64", libc=("glibc", glibc))
    assert file == f"cuvslam-cpp-{fc.CUVSLAM_VERSION}-x86_64-{expected}.tar.gz"


@pytest.mark.parametrize("libc", [("glibc", "2.31"), ("", ""), ("musl", "1.2")])
def test_a_c_library_older_than_the_sdk_is_refused(libc):
    with pytest.raises(fc.FetchError, match=r"glibc 2\.35 or newer"):
        fc.select_archive(13, "x86_64", libc=libc)


@pytest.mark.parametrize(
    "target, cuda, glibc, expected",
    [
        ("orin", 12, "2.35", "orin-cuda12.6.3-ubuntu22.04"),
        ("thor", 13, "2.39", "thor-cuda13.0.1-ubuntu24.04"),
    ],
)
def test_a_jetson_gets_the_archive_of_its_family(target, cuda, glibc, expected):
    file, _ = fc.select_archive(cuda, target, libc=("glibc", glibc))
    assert file == f"cuvslam-cpp-{fc.CUVSLAM_VERSION}-{expected}.tar.gz"


@pytest.mark.parametrize(
    "target, cuda, glibc, has",
    [
        ("orin", 13, "2.39", "CUDA 12 on Ubuntu 22.04"),  # an Orin with JetPack 7
        ("orin", 12, "2.39", "CUDA 12 on Ubuntu 22.04"),  # the same, CuPy not swapped
        ("thor", 12, "2.39", "CUDA 13 on Ubuntu 24.04"),
        ("thor", 13, "2.35", "CUDA 13 on Ubuntu 24.04"),  # an older C library
    ],
)
def test_a_jetson_the_release_has_no_archive_for_is_refused(target, cuda, glibc, has):
    name = f"a Jetson {target.capitalize()}"
    with pytest.raises(fc.FetchError) as refused:
        fc.select_archive(cuda, target, libc=("glibc", glibc))
    message = str(refused.value)
    assert f"no SDK archive for {name} with CUDA {cuda}" in message
    assert message.endswith(f"for {name} it has: {has}")


@pytest.mark.parametrize(
    "machine, model, expected",
    [
        ("x86_64", "", "x86_64"),
        ("aarch64", "NVIDIA Jetson AGX Orin Developer Kit\x00", "orin"),
        (
            "aarch64",
            "NVIDIA Jetson Orin Nano Engineering Reference Developer Kit",
            "orin",
        ),
        ("aarch64", "NVIDIA Jetson AGX Thor Developer Kit", "thor"),
    ],
)
def test_the_target_is_the_cpu_or_the_jetson_family(machine, model, expected):
    assert fc.this_target(machine, model) == expected


def test_an_arm_board_that_is_not_a_jetson_is_refused_and_can_be_named():
    with pytest.raises(fc.FetchError, match=r"this is aarch64, and .* names neither"):
        fc.this_target("aarch64", "Raspberry Pi 5 Model B")
    with pytest.raises(fc.FetchError, match=r"this is riscv64$"):
        fc.this_target("riscv64", "")


def test_the_board_is_read_from_the_device_tree(tmp_path, monkeypatch):
    model = tmp_path / "model"
    monkeypatch.setattr(fc, "BOARD_MODEL", model)
    assert fc.jetson_family() is None  # as on a desktop: no such file
    model.write_bytes(b"NVIDIA Jetson AGX Thor Developer Kit\x00")
    assert fc.jetson_family() == "thor"
    assert fc.this_target("aarch64") == "thor"


def test_the_cuda_version_follows_the_installed_cupy(monkeypatch):
    installed = {"cupy-cuda13x"}

    def version(name):
        if name not in installed:
            raise fc.importlib.metadata.PackageNotFoundError(name)
        return "1"

    monkeypatch.setattr(fc.importlib.metadata, "version", version)
    assert fc.installed_cupy_cuda() == 13
    installed.add("cupy-cuda12x")  # two builds installed: no safe guess
    assert fc.installed_cupy_cuda() is None


@pytest.mark.parametrize("filters", [True, False])
def test_unpack_replaces_an_earlier_copy(tmp_path, monkeypatch, filters):
    if not filters:  # Python 3.11 before 3.11.4
        monkeypatch.delattr(tarfile, "data_filter", raising=False)
    archive = tmp_path / FILE
    archive.write_bytes(SDK)
    stale = tmp_path / "cuvslam-cpp-0-test" / "bin" / "edited.so"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"x")
    sdk = fc.unpack(archive)
    assert sdk == tmp_path / "cuvslam-cpp-0-test"
    assert (sdk / "bin" / "libcuvslam.so").read_bytes() == b"lib"
    assert (sdk / "include" / "cuvslam" / "cuvslam2.h").exists()
    assert not stale.exists()


@pytest.mark.parametrize(
    "entries, links",
    [
        ({"bin/libcuvslam.so": b"lib", "../escaped": b"x"}, None),
        ({"bin/libcuvslam.so": b"lib", "/tmp/absolute": b"x"}, None),
        ({"bin/libcuvslam.so": b"lib"}, {"bin/link": (tarfile.SYMTYPE, "/etc/passwd")}),
        (
            {"bin/libcuvslam.so": b"lib"},
            {"bin/hard": (tarfile.LNKTYPE, "bin/libcuvslam.so")},
        ),
        ({"bin/libcuvslam.so": b"lib"}, {"dev/null": (tarfile.CHRTYPE, "")}),
    ],
)
def test_an_archive_entry_that_is_not_a_plain_file_inside_is_refused(
    tmp_path, entries, links
):
    archive = tmp_path / "sdk" / FILE
    archive.parent.mkdir()
    archive.write_bytes(_archive(entries, links))
    with pytest.raises(fc.FetchError, match="unexpected entry"):
        fc.unpack(archive)
    assert sorted(p.name for p in tmp_path.rglob("*")) == [FILE, "sdk"]


def test_an_archive_without_the_library_is_refused(tmp_path):
    archive = tmp_path / FILE
    archive.write_bytes(_archive({"include/cuvslam/cuvslam2.h": b"h"}))
    with pytest.raises(fc.FetchError, match=r"no bin/libcuvslam\.so"):
        fc.unpack(archive)
    assert [p.name for p in tmp_path.iterdir()] == [FILE]


# --- the source clone -------------------------------------------------------


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    """A local repository standing in for cuVSLAM's, tagged as the release."""
    repo = tmp_path / "upstream"
    (repo / "python").mkdir(parents=True)
    (repo / "python" / "pyproject.toml").write_text("[project]\n")

    def git(*args):
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
        command = ["git", "-C", str(repo), *identity, *args]
        return subprocess.run(
            command, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "--quiet")
    git("add", ".")
    git("commit", "--quiet", "-m", "release")
    git("tag", f"v{fc.CUVSLAM_VERSION}")
    monkeypatch.setattr(fc, "REPO_URL", repo.as_uri())
    monkeypatch.setattr(fc, "CUVSLAM_COMMIT", git("rev-parse", "HEAD"))
    return repo


@needs_git
def test_the_clone_is_the_release_tag(upstream, tmp_path, monkeypatch):
    # A repository named by the environment must not replace the clone.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    source = fc.clone_source(prefix)
    assert source == prefix / f"cuVSLAM-{fc.CUVSLAM_VERSION}"
    assert (source / "python" / "pyproject.toml").read_text() == "[project]\n"
    assert [p.name for p in prefix.iterdir()] == [source.name]


@needs_git
@pytest.mark.parametrize("leftover", ["edited clone", "not a repository", "a file"])
def test_an_earlier_clone_is_replaced_whatever_its_state(upstream, tmp_path, leftover):
    source = tmp_path / f"cuVSLAM-{fc.CUVSLAM_VERSION}"
    if leftover == "edited clone":
        fc.clone_source(tmp_path)
        (source / "python" / "pyproject.toml").write_text("edited\n")
    elif leftover == "not a repository":  # a clone that was interrupted
        (source / "python").mkdir(parents=True)
    else:
        source.write_text("x")
    assert fc.clone_source(tmp_path) == source
    assert (source / "python" / "pyproject.toml").read_text() == "[project]\n"


@needs_git
def test_a_moved_tag_is_refused_and_leaves_nothing(upstream, tmp_path, monkeypatch):
    prefix = tmp_path / "prefix"
    prefix.mkdir()
    monkeypatch.setattr(fc, "CUVSLAM_COMMIT", "0" * 40)
    with pytest.raises(fc.FetchError, match=r"is commit \w{40}, not the pinned 0{40}"):
        fc.clone_source(prefix)
    assert list(prefix.iterdir()) == []


def test_a_failed_clone_says_why(tmp_path, monkeypatch):
    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 128, "", "fatal: no network\n")

    monkeypatch.setattr(fc.subprocess, "run", run)
    with pytest.raises(fc.FetchError, match="git clone failed: fatal: no network"):
        fc.clone_source(tmp_path)


# --- the build --------------------------------------------------------------


@pytest.fixture
def tools(tmp_path, monkeypatch):
    """Every tool present; a test takes away what it is about."""
    present = {"git", "c++", "make", "cmake", "uv"}
    include = tmp_path / "include"
    include.mkdir()
    (include / "Python.h").write_text("")
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(
        fc.shutil, "which", lambda name: f"/bin/{name}" if name in present else None
    )
    monkeypatch.setattr(fc.sysconfig, "get_paths", lambda: {"include": str(include)})
    monkeypatch.setattr(fc.importlib.util, "find_spec", lambda name: None)
    return present, include


def test_with_every_tool_present_nothing_is_asked_for(tools):
    fc.require_tools()


def test_missing_build_tools_are_named_with_their_packages(tools):
    present, include = tools
    present -= {"cmake", "c++", "make"}
    (include / "Python.h").unlink()
    version = f"{sys.version_info[0]}.{sys.version_info[1]}"
    with pytest.raises(fc.FetchError) as error:
        fc.require_tools()
    assert str(error.value) == (
        "installing cuVSLAM's Python package needs a C++ compiler, make, CMake, "
        "the Python headers; on Ubuntu: sudo apt install build-essential cmake "
        f"python{version}-dev"
    )


def test_an_installer_is_needed_and_either_one_will_do(tools, monkeypatch):
    present, _ = tools
    present.discard("uv")
    with pytest.raises(fc.FetchError, match="needs uv on PATH or pip in this"):
        fc.require_tools()
    monkeypatch.setattr(fc.importlib.util, "find_spec", lambda name: object())
    fc.require_tools()


def test_a_download_needs_git_only(tools):
    present, _ = tools
    present.intersection_update({"git"})
    fc.require_tools(build=False, install=False)
    present.clear()
    with pytest.raises(fc.FetchError, match="needs git; on Ubuntu: sudo apt install"):
        fc.require_tools(build=False, install=False)


def test_a_wheel_needs_an_installer_only(tools):
    present, _ = tools
    present.intersection_update({"uv"})
    fc.require_tools(source=False, build=False)
    present.clear()
    fc.require_tools(source=False, build=False, install=False)
    with pytest.raises(fc.FetchError, match="needs uv on PATH or pip in this"):
        fc.require_tools(source=False, build=False)


def test_the_install_command_prefers_uv(tmp_path, monkeypatch):
    source, pins, build = tmp_path / "src", tmp_path / "c.txt", tmp_path / "b"
    monkeypatch.setattr(fc.shutil, "which", lambda name: "/bin/uv")
    command, extra = fc.install_command(source, pins, build)
    assert command[:5] == ["/bin/uv", "pip", "install", "--python", sys.executable]
    # Without a reinstall uv reuses a build made against the other CUDA's SDK.
    assert command[5:7] == ["--reinstall-package", "cuvslam"]
    assert command[7:] == [
        "--build-constraints",
        str(pins),
        "--config-setting",
        f"build-dir={build}",
        str(source / "python"),
    ]
    assert extra == {}

    monkeypatch.setattr(fc.shutil, "which", lambda name: None)
    command, extra = fc.install_command(source, pins, build)
    assert command == [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--config-settings",
        f"build-dir={build}",
        str(source / "python"),
    ]
    # Newer and older pip read the build-tool pins from different variables.
    assert extra == {"PIP_BUILD_CONSTRAINT": str(pins), "PIP_CONSTRAINT": str(pins)}


@pytest.mark.parametrize("installer", ["uv", "pip"])
def test_the_build_is_its_own_and_pinned(tmp_path, monkeypatch, installer):
    prefix = tmp_path / "a prefix with spaces"
    source = prefix / "cuVSLAM"
    source.mkdir(parents=True)
    monkeypatch.setenv("PIP_CONSTRAINT", "/etc/pip/constraint.txt")
    monkeypatch.setattr(
        fc.shutil, "which", lambda name: "/bin/uv" if installer == "uv" else None
    )
    ran = []

    def run(command, env, check):
        setting = next(a for a in command if a.startswith("build-dir="))
        pins = Path(
            command[command.index("--build-constraints") + 1]
            if installer == "uv"
            else env["PIP_BUILD_CONSTRAINT"]
        )
        ran.append((command, env, Path(setting.split("=", 1)[1]), pins))
        ran.append(pins.read_text().split("\n"))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(fc.subprocess, "run", run)
    assert fc.build_and_install(prefix / "sdk", source) == 0
    (command, env, build_dir, pins), lines = ran
    assert command[-1] == str(source / "python")
    assert env["CUVSLAM_BUILD_DIR"] == str(prefix / "sdk")
    assert env["PATH"] == fc.os.environ["PATH"]  # the caller's environment is kept
    # Neither the clone nor the download directory is built in or written to.
    assert build_dir.parent == pins.parent and prefix not in build_dir.parents
    assert " " not in str(pins) and not pins.exists()  # removed after the build
    assert lines == [*fc.BUILD_CONSTRAINTS, "-c /etc/pip/constraint.txt", ""]
    assert all("==" in pin for pin in fc.BUILD_CONSTRAINTS)
    if installer == "pip":
        assert env["PIP_CONSTRAINT"] == str(pins)


def _included(pins: Path) -> list[str]:
    """What the ``-c`` lines of ``pins`` include, as pip finds it: a path
    is read against the directory of the file its line is in."""
    found = []
    for line in pins.read_text().splitlines():
        if line.startswith("-c "):
            (entry,) = shlex.split(line[3:])
            found.append(entry if "://" in entry else str(pins.parent / entry))
    return found


def test_a_constraints_file_of_the_user_is_included_where_it_is(tmp_path, monkeypatch):
    project = tmp_path / "a project"
    project.mkdir()
    monkeypatch.chdir(project)
    url = "https://example.com/pins.txt"
    monkeypatch.setenv("PIP_CONSTRAINT", f"constraints.txt {url} /etc/pip/pins.txt")
    monkeypatch.setattr(fc.shutil, "which", lambda name: None)
    included = []

    def run(command, env, check):
        included.extend(_included(Path(env["PIP_BUILD_CONSTRAINT"])))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(fc.subprocess, "run", run)
    assert fc.build_and_install(tmp_path / "sdk", tmp_path / "src") == 0
    assert included == [str(project / "constraints.txt"), url, "/etc/pip/pins.txt"]


def test_without_constraints_of_the_user_only_the_pins_are_written(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("PIP_CONSTRAINT", raising=False)
    monkeypatch.setattr(fc.shutil, "which", lambda name: None)
    written = []

    def run(command, env, check):
        written.append(Path(env["PIP_BUILD_CONSTRAINT"]).read_text())
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(fc.subprocess, "run", run)
    assert fc.build_and_install(tmp_path / "sdk", tmp_path / "src") == 0
    assert written == ["\n".join(fc.BUILD_CONSTRAINTS) + "\n"]


@pytest.mark.parametrize("code", [1, 2, -9])
def test_a_failed_build_is_exit_code_one(tmp_path, monkeypatch, code):
    monkeypatch.setattr(
        fc.subprocess,
        "run",
        lambda command, env, check: subprocess.CompletedProcess(command, code),
    )
    assert fc.build_and_install(tmp_path / "sdk", tmp_path / "src") == 1


# --- the release's wheel ----------------------------------------------------


@pytest.mark.parametrize(
    "cuda, target, python, libc, expected",
    [
        (
            13,
            "x86_64",
            (3, 12),
            ("glibc", "2.39"),
            "+cu13-cp312-abi3-manylinux_2_39_x86_64",
        ),
        (
            12,
            "x86_64",
            (3, 12),
            ("glibc", "2.41"),
            "+cu12-cp312-abi3-manylinux_2_39_x86_64",
        ),
        (13, "x86_64", (3, 11), ("glibc", "2.39"), None),
        (13, "x86_64", (3, 13), ("glibc", "2.39"), None),  # installs, does not import
        (13, "x86_64", (3, 12), ("glibc", "2.35"), None),  # Ubuntu 22.04
        (13, "x86_64", (3, 12), ("musl", "1.2"), None),
        (
            13,
            "thor",
            (3, 12),
            ("glibc", "2.39"),
            "+cu13-cp312-abi3-manylinux_2_39_aarch64",
        ),
        (13, "thor", (3, 11), ("glibc", "2.39"), None),
        (13, "orin", (3, 12), ("glibc", "2.39"), None),  # the aarch64 wheel is Thor's
        (12, "orin", (3, 12), ("glibc", "2.35"), None),
    ],
)
def test_the_wheel_follows_cuda_python_and_the_c_library(
    cuda, target, python, libc, expected
):
    wheel = fc.select_wheel(cuda, target, python, libc)
    if expected is None:
        assert wheel is None
    else:
        assert expected in wheel.file and wheel.cuda == cuda


def _wheel(file="w.whl", sha256="0" * 64, glibc=(2, 0), last_python=None):
    """A wheel for CUDA 13 on x86_64, for every Python up to ``last_python``."""
    return fc.Wheel(file, sha256, 13, "x86_64", glibc, (3, 0), last_python)


@pytest.mark.parametrize(
    "last_python, served", [(None, True), ((3, 99), True), ((3, 98), False)]
)
def test_a_wheel_serves_the_pythons_up_to_its_newest(monkeypatch, last_python, served):
    monkeypatch.setattr(fc, "WHEELS", (_wheel(last_python=last_python),))
    found = fc.select_wheel(13, "x86_64", (3, 99), ("glibc", "2.39"))
    assert (found is not None) is served


@pytest.mark.parametrize("why", ["another interpreter", "no GIL"])
def test_a_python_that_these_wheels_are_not_for_gets_none(monkeypatch, why):
    fits = _wheel()
    monkeypatch.setattr(fc, "WHEELS", (fits,))
    monkeypatch.setattr(fc.platform, "libc_ver", lambda: ("glibc", "2.39"))
    monkeypatch.setattr(fc.sysconfig, "get_config_var", lambda name: None)
    assert fc.select_wheel(13, "x86_64") is fits
    if why == "no GIL":
        monkeypatch.setattr(fc.sysconfig, "get_config_var", lambda name: 1)
    else:
        monkeypatch.setattr(fc.sys.implementation, "name", "pypy")
    assert fc.select_wheel(13, "x86_64") is None


def test_the_wheel_replaces_a_cuvslam_that_is_installed(tmp_path, monkeypatch):
    wheel = tmp_path / "cuvslam.whl"
    monkeypatch.setattr(fc.shutil, "which", lambda name: "/bin/uv")
    assert fc.wheel_install_commands(wheel) == [
        ["/bin/uv", "pip", "install", "--python", sys.executable]
        + ["--reinstall-package", "cuvslam", str(wheel)]
    ]
    monkeypatch.setattr(fc.shutil, "which", lambda name: None)
    # The second replaces cuvslam alone: what it requires is left as it is.
    pip = [sys.executable, "-m", "pip", "install"]
    assert fc.wheel_install_commands(wheel) == [
        pip + [str(wheel)],
        pip + ["--force-reinstall", "--no-deps", str(wheel)],
    ]


@pytest.mark.parametrize("code, expected", [(0, 0), (1, 1), (-9, 1)])
def test_the_wheel_install_reports_whether_it_worked(
    tmp_path, monkeypatch, code, expected
):
    def run(command, check):
        return subprocess.CompletedProcess(command, code)

    monkeypatch.setattr(fc.subprocess, "run", run)
    assert fc.install_wheel(tmp_path / "cuvslam.whl") == expected


@pytest.mark.parametrize(
    "module, loads",
    [
        (f"cuvslam/pycuvslam{fc.importlib.machinery.EXTENSION_SUFFIXES[0]}", True),
        ("cuvslam/pycuvslam.abi3.so", True),
        ("cuvslam/pycuvslam.cpython-399-x86_64-linux-gnu.so", False),
        ("cuvslam/__init__.py", True),  # no extension module of its own
    ],
)
def test_a_wheel_is_checked_for_modules_this_python_can_import(tmp_path, module, loads):
    wheel = tmp_path / "cuvslam.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in ("cuvslam/libcuvslam.so", module):
            archive.writestr(name, b"")
    assert fc.loads_here(wheel) is loads


# --- the whole script -------------------------------------------------------


@pytest.fixture
def staged(release, tmp_path, monkeypatch):
    """main() with the platform fixed, a fake clone and a recorded build."""
    built = []
    pin = (FILE, hashlib.sha256(SDK).hexdigest())
    monkeypatch.setattr(
        fc, "SDK_ARCHIVES", {("x86_64", 13, "24.04"): pin, ("orin", 12, "22.04"): pin}
    )
    monkeypatch.setattr(fc, "ubuntu_release", lambda libc=None: "24.04")
    monkeypatch.setattr(fc.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(fc, "installed_cupy_cuda", lambda: 13)
    monkeypatch.setattr(fc, "WHEELS", ())
    monkeypatch.setattr(fc, "require_tools", lambda **needs: None)
    monkeypatch.setattr(fc, "clone_source", lambda prefix: prefix / "cuVSLAM")
    monkeypatch.setattr(
        fc, "build_and_install", lambda sdk, source: built.append((sdk, source)) or 0
    )
    return built, ["--accept-license", "--prefix", str(tmp_path)]


def test_main_builds_against_the_verified_sdk(staged, tmp_path):
    built, args = staged
    assert fc.main(args) == 0
    assert built == [(tmp_path / "cuvslam-cpp-0-test", tmp_path / "cuVSLAM")]
    assert (tmp_path / "cuvslam-cpp-0-test" / "bin" / "libcuvslam.so").exists()


def test_main_builds_nothing_from_a_mismatched_sdk(staged, tmp_path, monkeypatch):
    built, args = staged
    monkeypatch.setattr(fc, "SDK_ARCHIVES", {("x86_64", 13, "24.04"): (FILE, "0" * 64)})
    assert fc.main(args) == 1
    assert built == [] and [p.name for p in tmp_path.iterdir()] == [".lock"]


def test_main_builds_nothing_from_a_refused_clone(staged, monkeypatch):
    built, args = staged

    def refuse(prefix):
        raise fc.FetchError("tag moved")

    monkeypatch.setattr(fc, "clone_source", refuse)
    assert fc.main(args) == 1
    assert built == []


def test_a_failed_build_fails_the_script(staged, monkeypatch):
    _, args = staged
    monkeypatch.setattr(fc, "build_and_install", lambda sdk, source: 1)
    assert fc.main(args) == 1


def test_an_unwritable_directory_is_an_error_message_not_a_traceback(
    staged, monkeypatch, capsys
):
    built, args = staged

    def denied(archive):
        raise PermissionError(13, "Permission denied", str(archive))

    monkeypatch.setattr(fc, "unpack", denied)
    assert fc.main(args) == 1
    assert built == []
    assert "error: PermissionError" in capsys.readouterr().err


def test_download_only_builds_nothing(staged, tmp_path):
    built, args = staged
    assert fc.main([*args, "--download-only"]) == 0
    assert built == []
    assert (tmp_path / "cuvslam-cpp-0-test" / "LICENSE").exists()


def test_a_cuda_version_other_than_cupys_is_warned_about(staged, monkeypatch, capsys):
    built, args = staged
    pin = (FILE, hashlib.sha256(SDK).hexdigest())
    monkeypatch.setattr(fc, "SDK_ARCHIVES", {("x86_64", 12, "24.04"): pin})
    assert fc.main([*args, "--cuda", "12"]) == 0
    assert "the installed CuPy is for CUDA 13" in capsys.readouterr().err
    assert len(built) == 1


def test_main_needs_a_cuda_version(staged, monkeypatch, capsys):
    _, args = staged
    monkeypatch.setattr(fc, "installed_cupy_cuda", lambda: None)
    assert fc.main(args) == 1
    assert "--cuda 12 or --cuda 13" in capsys.readouterr().err


WHEEL = "cuvslam-0+cu13-test.whl"


@pytest.fixture
def wheeled(staged, monkeypatch):
    """``staged``, on a system the release has a wheel for."""
    built, args = staged
    installed, needs = [], []
    fits = _wheel(WHEEL, hashlib.sha256(SDK).hexdigest())
    monkeypatch.setattr(fc, "WHEELS", (fits,))
    monkeypatch.setattr(fc, "loads_here", lambda path: True)
    monkeypatch.setattr(fc.platform, "libc_ver", lambda: ("glibc", "2.39"))
    monkeypatch.setattr(fc.sysconfig, "get_config_var", lambda name: None)
    monkeypatch.setattr(fc, "require_tools", lambda **kinds: needs.append(kinds))
    monkeypatch.setattr(fc, "install_wheel", lambda path: installed.append(path) or 0)
    return built, installed, needs, args


def test_main_installs_the_releases_wheel_where_it_has_one(wheeled, release, tmp_path):
    built, installed, needs, args = wheeled
    assert fc.main(args) == 0
    assert installed == [tmp_path / WHEEL] and built == []
    assert (tmp_path / WHEEL).read_bytes() == SDK
    # Neither git nor a compiler is asked for, and the + is quoted in the URL.
    assert needs == [{"source": False, "build": False, "install": True}]
    assert release == [f"{fc.RELEASE_URL}/cuvslam-0%2Bcu13-test.whl"]


def test_the_build_can_be_asked_for_where_there_is_a_wheel(wheeled, capsys):
    built, installed, _, args = wheeled
    assert fc.main([*args, "--build"]) == 0
    assert len(built) == 1 and installed == []
    assert "has no wheel" not in capsys.readouterr().err


def test_without_a_fitting_wheel_the_package_is_built(wheeled, monkeypatch, capsys):
    built, installed, _, args = wheeled
    monkeypatch.setattr(fc.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(fc.platform, "libc_ver", lambda: ("glibc", "2.35"))
    monkeypatch.setattr(fc, "WHEELS", (_wheel(WHEEL, glibc=(2, 39)),))
    assert fc.main(args) == 0
    assert len(built) == 1 and installed == []
    assert "has no wheel that this Python and system can use" in capsys.readouterr().err


def test_a_wheel_this_python_cannot_import_is_not_installed(
    wheeled, monkeypatch, capsys
):
    built, installed, _, args = wheeled
    monkeypatch.setattr(fc, "loads_here", lambda path: False)
    assert fc.main(args) == 0
    assert installed == [] and len(built) == 1
    assert "building its Python package" in capsys.readouterr().err


def test_a_mismatched_wheel_is_not_installed(wheeled, monkeypatch, tmp_path):
    built, installed, _, args = wheeled
    monkeypatch.setattr(fc, "WHEELS", (_wheel(WHEEL),))
    assert fc.main(args) == 1
    assert installed == [] and built == []
    assert [p.name for p in tmp_path.iterdir()] == [".lock"]


def test_download_only_keeps_the_wheel_and_installs_nothing(wheeled, tmp_path):
    built, installed, needs, args = wheeled
    assert fc.main([*args, "--download-only"]) == 0
    assert installed == [] and built == []
    assert (tmp_path / WHEEL).exists()
    assert needs == [{"source": False, "build": False, "install": False}]


def test_a_failed_wheel_install_fails_the_script_and_names_the_build(
    wheeled, monkeypatch, capsys
):
    _, _, _, args = wheeled
    monkeypatch.setattr(fc, "install_wheel", lambda path: 1)
    assert fc.main(args) == 1
    assert "--build builds the Python package instead" in capsys.readouterr().err


def test_a_system_the_release_does_not_serve_is_refused_before_any_build(
    wheeled, monkeypatch, capsys
):
    built, installed, _, args = wheeled
    monkeypatch.setattr(fc.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(fc, "BOARD_MODEL", Path("/nonexistent/model"))
    assert fc.main(args) == 1
    assert built == [] and installed == []
    err = capsys.readouterr().err
    assert "this is aarch64" in err and "building" not in err


def test_on_a_jetson_the_package_is_built_against_its_familys_sdk(
    staged, tmp_path, monkeypatch, release
):
    built, args = staged
    model = tmp_path / "model"
    model.write_bytes(b"NVIDIA Jetson AGX Orin Developer Kit\x00")
    monkeypatch.setattr(fc, "BOARD_MODEL", model)
    monkeypatch.setattr(fc.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(fc, "installed_cupy_cuda", lambda: 12)
    monkeypatch.setattr(fc, "ubuntu_release", lambda libc=None: "22.04")
    assert fc.main(args) == 0
    assert len(built) == 1 and release == [f"{fc.RELEASE_URL}/{FILE}"]
    # The same board with CUDA 13: the release has nothing for it.
    monkeypatch.setattr(fc, "installed_cupy_cuda", lambda: 13)
    assert fc.main(args) == 1 and len(built) == 1


def test_another_machines_archive_does_not_depend_on_this_ones_c_library():
    file, _ = fc.select_archive(13, "thor", libc=("glibc", "2.31"), elsewhere=True)
    assert (
        file == f"cuvslam-cpp-{fc.CUVSLAM_VERSION}-thor-cuda13.0.1-ubuntu24.04.tar.gz"
    )
    with pytest.raises(fc.FetchError) as refused:
        fc.select_archive(12, "thor", libc=("glibc", "2.31"), elsewhere=True)
    assert "a Jetson Thor with CUDA 12; for a Jetson Thor it has" in str(refused.value)


def test_another_machines_files_are_fetched_from_an_older_system(
    staged, tmp_path, monkeypatch, capsys
):
    built, args = staged
    pin = (FILE, hashlib.sha256(SDK).hexdigest())
    monkeypatch.setattr(fc, "SDK_ARCHIVES", {("thor", 13, "24.04"): pin})

    def too_old(libc=None):
        raise fc.FetchError("this system's C library is too old")

    monkeypatch.setattr(fc, "ubuntu_release", too_old)
    monkeypatch.setattr(fc, "installed_cupy_cuda", lambda: 12)
    assert fc.main([*args, "--cuda", "13", "--target", "thor", "--download-only"]) == 0
    assert built == [] and (tmp_path / "cuvslam-cpp-0-test" / "LICENSE").exists()
    # This machine's CuPy says nothing about that one.
    assert "the installed CuPy" not in capsys.readouterr().err


def test_for_a_named_machine_the_sdk_is_fetched_and_not_a_wheel(wheeled, tmp_path):
    built, installed, _, args = wheeled
    assert fc.main([*args, "--target", "x86_64", "--download-only"]) == 0
    assert built == [] and installed == []
    assert (tmp_path / "cuvslam-cpp-0-test" / "LICENSE").exists()
    assert not (tmp_path / WHEEL).exists()


def test_another_machines_files_can_be_fetched_but_not_installed(
    staged, tmp_path, capsys
):
    built, args = staged
    assert fc.main([*args, "--cuda", "12", "--target", "orin"]) == 1
    assert "--target orin is for aarch64; this is x86_64" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    assert fc.main([*args, "--cuda", "12", "--target", "orin", "--download-only"]) == 0
    assert built == [] and (tmp_path / "cuvslam-cpp-0-test" / "LICENSE").exists()
