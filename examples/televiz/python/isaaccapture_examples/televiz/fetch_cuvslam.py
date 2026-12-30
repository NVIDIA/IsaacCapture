# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Installs the pinned cuVSLAM release into the running environment.

Where the release has a wheel for this Python and system, it downloads the
wheel, checks its SHA-256 and installs it. Otherwise it:

1. downloads the C++ SDK archive of the release and checks its SHA-256;
2. clones cuVSLAM's source at the release tag and checks the commit;
3. builds cuVSLAM's Python package from that source, linking the SDK's
   libcuvslam.so, and installs it.

    python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license

cuVSLAM is not part of Isaac Capture and has its own license (README).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import http.client
import importlib.machinery
import importlib.metadata
import importlib.util
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import NamedTuple

# TODO(#1667): temporary duplicate. The pose provider's build_cuvslam.sh pins
# the same release and SDK archives. With both on main, keep one copy of the
# pins, or add a test that the two agree.
CUVSLAM_VERSION = "17.0.1"
#: The command that installs it, as the messages of this example name it.
FETCH_COMMAND = "python -m isaaccapture_examples.televiz.fetch_cuvslam --accept-license"
#: The commit of tag v17.0.1. A clone of anything else is refused.
CUVSLAM_COMMIT = "51631ba358ea51262342f9ae649820d639363eb9"
REPO_URL = "https://github.com/nvidia-isaac/cuVSLAM.git"
RELEASE_URL = (
    f"https://github.com/nvidia-isaac/cuVSLAM/releases/download/v{CUVSLAM_VERSION}"
)
LICENSE_URL = f"https://github.com/nvidia-isaac/cuVSLAM/blob/v{CUVSLAM_VERSION}/LICENSE"

#: What a file of the release is built for, and its CPU as
#: platform.machine() and a wheel's tag name it. The files for a Jetson are
#: named after its family, not after the CPU.
TARGET_MACHINE = {"x86_64": "x86_64", "orin": "aarch64", "thor": "aarch64"}

#: (target, CUDA major, Ubuntu release the archive is built on)
#: -> (file, SHA-256).
SDK_ARCHIVES = {
    ("x86_64", 12, "22.04"): (
        "cuvslam-cpp-17.0.1-x86_64-cuda12.6.3-ubuntu22.04.tar.gz",
        "4182904f97b4138576aad93868e588f6aaa4a10869f66ffdb721573a0444efe1",
    ),
    ("x86_64", 12, "24.04"): (
        "cuvslam-cpp-17.0.1-x86_64-cuda12.6.3-ubuntu24.04.tar.gz",
        "e7ee81fe4ff3b0769e6a613087747b75840e9381c3b4e7f235ee01380a2a2336",
    ),
    ("x86_64", 13, "22.04"): (
        "cuvslam-cpp-17.0.1-x86_64-cuda13.2.0-ubuntu22.04.tar.gz",
        "9d00ae47aacff37da9ffb069f343b4b1704f633aa1af3d2efc7f96932012db9b",
    ),
    ("x86_64", 13, "24.04"): (
        "cuvslam-cpp-17.0.1-x86_64-cuda13.2.0-ubuntu24.04.tar.gz",
        "1d8aa235e8c4a27370544c7609815a4e25f7df15b7b43faaa2decf424e05108c",
    ),
    # JetPack 6.
    ("orin", 12, "22.04"): (
        "cuvslam-cpp-17.0.1-orin-cuda12.6.3-ubuntu22.04.tar.gz",
        "65a2e24276665c8f466d3934bf78118aa001b30be2f8af219af33c7674c6ab64",
    ),
    # JetPack 7.
    ("thor", 13, "24.04"): (
        "cuvslam-cpp-17.0.1-thor-cuda13.0.1-ubuntu24.04.tar.gz",
        "e5ee5e47e8812b04755232d60949dd62bd86619b53dac038ba5941e91878913e",
    ),
}

#: The C library of each Ubuntu release an archive is built on, newest first.
UBUNTU_GLIBC = (("24.04", (2, 39)), ("22.04", (2, 35)))


class Wheel(NamedTuple):
    """A wheel of the release and what it runs on."""

    file: str
    sha256: str
    cuda: int
    target: str  # a key of TARGET_MACHINE
    glibc: tuple[int, int]  # the oldest C library
    python: tuple[int, int]  # the oldest CPython
    last_python: tuple[int, int] | None  # the newest, or None for no limit


#: The release's wheels for a Python that Isaac Capture supports. Where none
#: fits, the Python package is built from the SDK archive and the source.
#: They are tagged cp312-abi3 but hold a CPython 3.12 extension module:
#: they install on a newer Python and cannot be imported there.
WHEELS = (
    Wheel(
        "cuvslam-17.0.1+cu12-cp312-abi3-manylinux_2_39_x86_64.whl",
        "a02e41dae6e2b6547a0cad81ff59743e5224a8f23d0c4fd42fac095e4a37ac2b",
        cuda=12,
        target="x86_64",
        glibc=(2, 39),
        python=(3, 12),
        last_python=(3, 12),
    ),
    Wheel(
        "cuvslam-17.0.1+cu13-cp312-abi3-manylinux_2_39_x86_64.whl",
        "dba2079a3e013b6bb37d8c9965e4beb42007282f33863815d69689568f820ed1",
        cuda=13,
        target="x86_64",
        glibc=(2, 39),
        python=(3, 12),
        last_python=(3, 12),
    ),
    Wheel(
        "cuvslam-17.0.1+cu13-cp312-abi3-manylinux_2_39_aarch64.whl",
        "b6b98ff484e5bc07333fb4231cf99b87906312534763dac2abfb8ed9dd5af752",
        cuda=13,
        target="thor",
        glibc=(2, 39),
        python=(3, 12),
        last_python=(3, 12),
    ),
)

#: The build tools cuVSLAM's Python package asks for, and what those need,
#: at the versions this was tested with.
BUILD_CONSTRAINTS = (
    "nanobind==3.1.0",
    "scikit-build-core==1.1.2",
    "packaging==26.3",
    "pathspec==1.1.1",
)

DEFAULT_PREFIX = Path.home() / "cuvslam"

#: Where a Jetson names its board.
BOARD_MODEL = Path("/proc/device-tree/model")

# What pip and uv read as a URL where a constraints file is named.
_URL = re.compile(r"(https?|file):", re.IGNORECASE)

# Variables that would point git at another repository than the clone.
_GIT_REDIRECTS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_COMMON_DIR",
)


class FetchError(Exception):
    """A reason cuVSLAM cannot be installed, written for the operator."""


def installed_cupy_cuda() -> int | None:
    """CUDA major version of the installed CuPy wheel, or None. cuVSLAM
    and CuPy share one process, so they must use the same CUDA libraries."""
    found = []
    for major in (12, 13):
        try:
            importlib.metadata.version(f"cupy-cuda{major}x")
        except importlib.metadata.PackageNotFoundError:
            continue
        found.append(major)
    return found[0] if len(found) == 1 else None


def _glibc(libc: tuple[str, str]) -> tuple[int, ...]:
    """The version of the C library, or () for one that is not glibc."""
    name, version = libc
    if name != "glibc":
        return ()
    try:
        return tuple(int(part) for part in version.split(".")[:2])
    except ValueError:
        return ()


def ubuntu_release(libc: tuple[str, str] | None = None) -> str:
    """The newest Ubuntu release whose C library this system has."""
    name, version = platform.libc_ver() if libc is None else libc
    glibc = _glibc((name, version))
    for release, needed in UBUNTU_GLIBC:
        if glibc >= needed:
            return release
    raise FetchError(
        f"the cuVSLAM {CUVSLAM_VERSION} SDK needs glibc 2.35 or newer "
        f"(Ubuntu 22.04); this system has {name or 'an unknown C library'} "
        f"{version}"
    )


def jetson_family(model: str | None = None) -> str | None:
    """The Jetson family that the board's ``model`` names, or None."""
    if model is None:
        try:
            model = BOARD_MODEL.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
    model = model.lower()
    return next((family for family in ("orin", "thor") if family in model), None)


def this_target(machine: str | None = None, model: str | None = None) -> str:
    """What a file of the release must be built for to run on this machine."""
    machine = platform.machine() if machine is None else machine
    if machine == "x86_64":
        return machine
    family = jetson_family(model) if machine == "aarch64" else None
    if family is None:
        message = (
            f"the cuVSLAM {CUVSLAM_VERSION} release has files for x86_64 and "
            f"for a Jetson Orin or Thor; this is {machine}"
        )
        if machine == "aarch64":
            message += (
                f", and {BOARD_MODEL} names neither board (--target orin or "
                "--target thor says which it is)"
            )
        raise FetchError(message)
    return family


def _named(target: str) -> str:
    return target if target == "x86_64" else f"a Jetson {target.capitalize()}"


def select_archive(
    cuda: int,
    target: str,
    libc: tuple[str, str] | None = None,
    elsewhere: bool = False,
) -> tuple[str, str]:
    """The SDK archive and its SHA-256 for this CUDA version and system.
    ``elsewhere``: the archive is fetched for another machine, about which
    this one's C library says nothing, so the newest is taken."""
    built = sorted((c, release) for t, c, release in SDK_ARCHIVES if t == target)
    fits = [release for c, release in built if c == cuda]
    where = f"CUDA {cuda}"
    if not elsewhere:
        here = ubuntu_release(libc)
        fits = [release for release in fits if release == here]
        where += f" and the C library of Ubuntu {here}"
    if not fits:
        has = ", ".join(f"CUDA {c} on Ubuntu {release}" for c, release in built)
        raise FetchError(
            f"the cuVSLAM {CUVSLAM_VERSION} release has no SDK archive for "
            f"{_named(target)} with {where}; for {_named(target)} it has: {has}"
        )
    return SDK_ARCHIVES[(target, cuda, max(fits))]


def select_wheel(
    cuda: int,
    target: str,
    python: tuple[int, int] | None = None,
    libc: tuple[str, str] | None = None,
) -> Wheel | None:
    """The release's wheel for this CUDA version, Python and system, or None
    where it has none and the Python package is built instead."""
    if python is None:
        # These wheels are for a CPython with the GIL.
        if sys.implementation.name != "cpython":
            return None
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            return None
        python = sys.version_info[:2]
    glibc = _glibc(platform.libc_ver() if libc is None else libc)
    for wheel in WHEELS:
        if (wheel.cuda, wheel.target) != (cuda, target) or glibc < wheel.glibc:
            continue
        last = wheel.last_python or python
        if wheel.python <= python <= last:
            return wheel
    return None


def loads_here(wheel: Path) -> bool:
    """Whether this interpreter can import the extension modules in the
    downloaded ``wheel``. Its tags do not settle that: a wheel tagged for
    the stable ABI may hold a module built for one CPython."""
    with zipfile.ZipFile(wheel) as archive:
        files = [name.rsplit("/", 1)[-1] for name in archive.namelist()]
    for file in files:
        # module.cpython-312-x86_64-linux-gnu.so is found by that CPython only.
        if file.endswith(".so") and ".cpython-" in file:
            suffix = file[file.index(".") :]
            if suffix not in importlib.machinery.EXTENSION_SUFFIXES:
                return False
    return True


def require_tools(
    source: bool = True, build: bool = True, install: bool = True
) -> None:
    """Raise unless what this run uses is here: git for the ``source``, a
    compiler and CMake to ``build``, and uv or pip to ``install``."""
    version = f"{sys.version_info[0]}.{sys.version_info[1]}"
    # (what is needed, whether it is there, the Ubuntu package that has it)
    needed = []
    if source:
        needed.append(("git", shutil.which("git"), "git"))
    if build:
        compiler = os.environ.get("CXX") or next(
            (name for name in ("c++", "g++", "clang++") if shutil.which(name)), None
        )
        headers = Path(sysconfig.get_paths()["include"]) / "Python.h"
        needed += [
            ("a C++ compiler", compiler, "build-essential"),
            ("make", shutil.which("make"), "build-essential"),
            ("CMake", shutil.which("cmake"), "cmake"),
            ("the Python headers", headers.is_file(), f"python{version}-dev"),
        ]
    if install:
        installer = shutil.which("uv") or importlib.util.find_spec("pip")
        needed.append(("uv on PATH or pip in this environment", installer, None))
    missing = [(label, package) for label, found, package in needed if not found]
    if not missing:
        return
    message = "installing cuVSLAM's Python package needs " + ", ".join(
        label for label, _ in missing
    )
    packages = list(dict.fromkeys(package for _, package in missing if package))
    if packages:
        message += "; on Ubuntu: sudo apt install " + " ".join(packages)
    raise FetchError(message)


def checkout_root() -> Path | None:
    """The Isaac Capture checkout this file sits in, or None for a copy
    installed elsewhere."""
    for parent in Path(__file__).resolve().parents:
        example = parent / "examples" / "televiz" / "pyproject.toml"
        if (parent / ".git").exists() and example.is_file():
            return parent
    return None


def resolve_prefix(prefix: Path) -> Path:
    """The absolute download directory, refused inside this checkout."""
    prefix = prefix.expanduser().resolve()
    root = checkout_root()
    if root is not None and (prefix == root or root in prefix.parents):
        raise FetchError(
            f"--prefix {prefix} is inside this checkout ({root}); cuVSLAM is "
            "kept outside it"
        )
    return prefix


@contextlib.contextmanager
def locked(prefix: Path):
    """One run at a time in a download directory: two would unpack, clone
    and build over each other."""
    prefix.mkdir(parents=True, exist_ok=True)
    with open(prefix / ".lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(prefix: Path, file: str, sha256: str) -> Path:
    """Fetch ``file`` into ``prefix`` and verify it. A copy already there
    with the right SHA-256 is kept. A download that fails the check is
    deleted and replaces nothing."""
    target = prefix / file
    if target.exists() and sha256_of(target) == sha256:
        print(f"already downloaded: {target}", file=sys.stderr)
        return target
    part = target.with_name(target.name + ".part")
    # Quoted for the + in a wheel's name.
    url = f"{RELEASE_URL}/{urllib.parse.quote(file)}"
    print(f"downloading {url}", file=sys.stderr)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as f:
            shutil.copyfileobj(response, f, 1 << 20)
    except (OSError, http.client.HTTPException) as exc:
        part.unlink(missing_ok=True)
        raise FetchError(f"download failed: {exc}") from exc
    actual = sha256_of(part)
    if actual != sha256:
        part.unlink()
        raise FetchError(
            f"SHA-256 mismatch for {file}: expected {sha256}, got {actual}; "
            "nothing was installed"
        )
    part.replace(target)
    return target


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def unpack(archive: Path) -> Path:
    """Extract the verified archive next to itself and return the SDK
    directory (bin/, include/, LICENSE). An earlier copy is replaced, so
    the directory always holds exactly what the archive does."""
    sdk = archive.with_name(archive.name.removesuffix(".tar.gz"))
    part = sdk.with_name(sdk.name + ".part")
    for stale in (part, sdk):
        _remove(stale)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            plain = member.isfile() or member.isdir()
            if not plain or path.is_absolute() or ".." in path.parts:
                raise FetchError(f"unexpected entry in {archive.name}: {member.name}")
        # Python 3.11 before 3.11.4 has no extraction filters.
        safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(part, members, **safe)
    if not (part / "bin" / "libcuvslam.so").is_file():
        shutil.rmtree(part)
        raise FetchError(f"{archive.name} holds no bin/libcuvslam.so")
    part.replace(sdk)
    return sdk


def _git(*args: str, cwd: Path | None = None) -> str:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_REDIRECTS}
    # The build needs none of the repository's Git LFS files (images).
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    result = subprocess.run(
        ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise FetchError(f"git {args[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def clone_source(prefix: Path) -> Path:
    """A fresh clone of cuVSLAM's source at the release tag, in ``prefix``.
    It replaces an earlier one, so the build always gets the pinned commit
    and no local change."""
    source = prefix / f"cuVSLAM-{CUVSLAM_VERSION}"
    part = source.with_name(source.name + ".part")
    for stale in (part, source):
        _remove(stale)
    print(f"cloning {REPO_URL} at v{CUVSLAM_VERSION}", file=sys.stderr)
    _git(
        "clone",
        "--quiet",
        "--depth=1",
        f"--branch=v{CUVSLAM_VERSION}",
        "--config=advice.detachedHead=false",
        REPO_URL,
        str(part),
    )
    head = _git("rev-parse", "HEAD", cwd=part)
    if head != CUVSLAM_COMMIT:
        shutil.rmtree(part)
        raise FetchError(
            f"tag v{CUVSLAM_VERSION} of {REPO_URL} is commit {head}, not the "
            f"pinned {CUVSLAM_COMMIT}; nothing was built"
        )
    part.replace(source)
    return source


def install_command(
    source: Path, constraints: Path, build_dir: Path
) -> tuple[list[str], dict[str, str]]:
    """The command that builds and installs cuVSLAM's Python package into
    this interpreter's environment, and the environment it needs. uv when
    it is on PATH, since a uv venv has no pip."""
    package = str(source / "python")
    # cuVSLAM's own build directory sits inside the clone, where every
    # environment and both SDKs would share it.
    settings = f"build-dir={build_dir}"
    uv = shutil.which("uv")
    if uv:
        # Reinstalling also rebuilds: uv's cache does not know which SDK
        # (CUDA 12 or 13) an earlier build was made against.
        command = [uv, "pip", "install", "--python", sys.executable]
        command += ["--reinstall-package", "cuvslam"]
        command += ["--build-constraints", str(constraints)]
        command += ["--config-setting", settings, package]
        return command, {}
    command = [sys.executable, "-m", "pip", "install"]
    command += ["--config-settings", settings, package]
    # pip 25.3 and newer take the build tools' pins from
    # PIP_BUILD_CONSTRAINT, older ones from PIP_CONSTRAINT.
    pins = str(constraints)
    return command, {"PIP_BUILD_CONSTRAINT": pins, "PIP_CONSTRAINT": pins}


def _user_constraint(entry: str) -> str:
    """The line that includes ``entry``, one item of PIP_CONSTRAINT, in the
    constraints file written here. pip and uv read a relative path in that
    line against the file's own directory, so a path is made absolute."""
    if _URL.match(entry):
        return f"-c {entry}"
    return f"-c {shlex.quote(str(Path(entry).absolute()))}"


def build_and_install(sdk: Path, source: Path) -> int:
    """Build cuVSLAM's Python package against ``sdk`` and install it.
    Returns 0, or 1 if the build or the install failed."""
    with tempfile.TemporaryDirectory(prefix="cuvslam-build-") as work:
        # In the temporary directory because pip splits the variables
        # above on spaces, which a download directory may contain.
        constraints = Path(work) / "constraints.txt"
        lines = list(BUILD_CONSTRAINTS)
        # Keep the constraints the user's environment already imposes.
        user = os.environ.get("PIP_CONSTRAINT", "").split()
        lines += [_user_constraint(entry) for entry in user]
        constraints.write_text("\n".join(lines) + "\n")
        command, extra = install_command(source, constraints, Path(work) / "build")
        # CUVSLAM_BUILD_DIR is where cuVSLAM's build looks for
        # bin/libcuvslam.so.
        env = {**os.environ, **extra, "CUVSLAM_BUILD_DIR": str(sdk)}
        return 1 if subprocess.run(command, env=env, check=False).returncode else 0


def wheel_install_commands(wheel: Path) -> list[list[str]]:
    """The commands that install the downloaded ``wheel`` into this
    interpreter's environment in place of a cuvslam that is there. uv when
    it is on PATH, since a uv venv has no pip."""
    uv = shutil.which("uv")
    if uv:
        command = [uv, "pip", "install", "--python", sys.executable]
        return [command + ["--reinstall-package", "cuvslam", str(wheel)]]
    pip = [sys.executable, "-m", "pip", "install"]
    # The first brings what the wheel requires and keeps an installed cuvslam
    # of the same version; the second replaces cuvslam alone. One command
    # with --force-reinstall would reinstall every requirement as well.
    return [
        pip + [str(wheel)],
        pip + ["--force-reinstall", "--no-deps", str(wheel)],
    ]


def install_wheel(wheel: Path) -> int:
    """Install the verified ``wheel``. Returns 0, or 1 if that failed."""
    for command in wheel_install_commands(wheel):
        if subprocess.run(command, check=False).returncode:
            return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m isaaccapture_examples.televiz.fetch_cuvslam",
        description=(
            f"Install cuVSLAM {CUVSLAM_VERSION} into this environment: the "
            "release's wheel where it has one for this Python and system, "
            "and otherwise its C++ SDK and its source, from which the Python "
            "package is built here. A download is checked against a pinned "
            "SHA-256 and the source against a pinned commit. cuVSLAM is "
            "licensed under the NVIDIA Community License, which permits its "
            f"use on NVIDIA platforms only: {LICENSE_URL}"
        ),
    )
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help="accept the NVIDIA Community License; required",
    )
    parser.add_argument(
        "--cuda",
        type=int,
        choices=(12, 13),
        help="CUDA major version to install for (default: the installed CuPy's)",
    )
    parser.add_argument(
        "--target",
        choices=tuple(TARGET_MACHINE),
        help=(
            "what to install for: x86_64, or the Jetson family orin or thor "
            "(default: this machine's). With --download-only, the SDK and the "
            "source for that machine, whatever this one is"
        ),
    )
    parser.add_argument(
        "--prefix",
        type=Path,
        default=DEFAULT_PREFIX,
        help=f"download directory, not inside this checkout (default: {DEFAULT_PREFIX})",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="build the Python package even where the release has a wheel",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="download and verify without building or installing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.accept_license:
        parser.print_usage(sys.stderr)
        print(
            f"error: read the license, then pass --accept-license\n  {LICENSE_URL}",
            file=sys.stderr,
        )
        return 2
    try:
        of_cupy = installed_cupy_cuda()
        cuda = args.cuda or of_cupy
        if cuda is None:
            raise FetchError(
                "cannot tell the CUDA version from the installed CuPy; pass "
                "--cuda 12 or --cuda 13"
            )
        # Files fetched for a machine that is named are chosen for that
        # machine: this one's CuPy, C library and Python say nothing about it.
        elsewhere = args.download_only and args.target is not None
        if of_cupy is not None and cuda != of_cupy and not elsewhere:
            print(
                f"warning: --cuda {cuda}, but the installed CuPy is for CUDA "
                f"{of_cupy}; the two share one process and must match",
                file=sys.stderr,
            )
        target, installs = args.target or this_target(), not args.download_only
        machine = platform.machine()
        if installs and TARGET_MACHINE[target] != machine:
            raise FetchError(
                f"--target {target} is for {TARGET_MACHINE[target]}; this is "
                f"{machine}, where --download-only can fetch its files"
            )
        prefix = resolve_prefix(args.prefix)
        # A wheel is for one Python: for another machine, the SDK and the
        # source serve whichever it has.
        build = args.build or elsewhere
        wheel = None if build else select_wheel(cuda, target)
        if wheel is not None:
            require_tools(source=False, build=False, install=installs)
            with locked(prefix):
                path = download(prefix, wheel.file, wheel.sha256)
                print(f"cuVSLAM {CUVSLAM_VERSION} wheel: {path}", file=sys.stderr)
                if not loads_here(path):
                    wheel = None
                elif installs and install_wheel(path):
                    print(
                        "error: the wheel could not be installed; --build "
                        "builds the Python package instead",
                        file=sys.stderr,
                    )
                    return 1
            if wheel is not None:
                return 0
        file, sha256 = select_archive(cuda, target, elsewhere=elsewhere)
        require_tools(build=installs, install=installs)
        if not build:
            print(
                f"the cuVSLAM {CUVSLAM_VERSION} release has no wheel that this "
                "Python and system can use: building its Python package",
                file=sys.stderr,
            )
        with locked(prefix):
            sdk = unpack(download(prefix, file, sha256))
            source = clone_source(prefix)
            print(f"cuVSLAM {CUVSLAM_VERSION} SDK: {sdk}", file=sys.stderr)
            print(f"cuVSLAM {CUVSLAM_VERSION} source: {source}", file=sys.stderr)
            if args.download_only:
                return 0
            return build_and_install(sdk, source)
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
    except (OSError, tarfile.TarError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
