# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a private environment and record the shipped Franka stacking task."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from urllib.request import urlopen

TASK = "IsaacContrib-Stack-Cube-Franka-IK-Abs"
ROOT = Path(__file__).resolve().parents[2]
BUILD_OPTIONS = (
    "-DISAAC_TELEOP_PYTHON_VERSION=3.12",
    "-DBUILD_VIZ=OFF",
    "-DBUILD_TESTING=OFF",
    "-DBUILD_EXAMPLES=OFF",
    "-DENABLE_CLOUDXR_EXP_BUNDLE=OFF",
    "-DENABLE_CLOUDXR_BUNDLE_CHECK=ON",
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--lab-root", type=Path, help="Existing Lab source; its .venv is left unchanged"
    )
    p.add_argument("--task", default=TASK, choices=[TASK])
    p.add_argument("--dataset_file", type=Path, default=Path("recordings/franka.hdf5"))
    p.add_argument("--num_demos", type=int, choices=[1], default=1)
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache/isaaccapture/synthetic-xr",
    )
    p.add_argument("--browser", help="Chrome/Chromium executable")
    p.add_argument(
        "--browser-renderer",
        choices=["default", "swiftshader"],
        default="default",
        help="Use the documented SwiftShader/512x448 fallback for synthetic recording",
    )
    p.add_argument(
        "--accept-eula",
        action="store_true",
        help="Accept CloudXR and Isaac Sim/Kit terms",
    )
    p.add_argument(
        "--trust-localhost",
        action="store_true",
        help="Temporarily trust this run's localhost certificate; remove on exit",
    )
    p.add_argument("--setup-only", action="store_true")
    p.add_argument(
        "--check",
        action="store_true",
        help="Check host and supplied Lab without installing or starting anything",
    )
    p.add_argument("--startup-timeout", type=float, default=300)
    p.add_argument("--ack-timeout", type=float, default=30)
    p.add_argument("--session-timeout", type=float, default=900)
    p.add_argument(
        "selectors", nargs="*", help="Supported Lab selectors: env.seed=<integer>"
    )
    return p


def arguments(argv=None):
    p = parser()
    a = p.parse_args(argv)
    for name in ("startup_timeout", "ack_timeout", "session_timeout"):
        value = getattr(a, name)
        if not math.isfinite(value) or value <= 0:
            p.error(name.replace("_", "-") + " must be positive and finite")
        if name != "session_timeout" and value > 300:
            p.error(name.replace("_", "-") + " must not exceed 300 seconds")
    if a.session_timeout <= a.startup_timeout:
        p.error("session-timeout must exceed startup-timeout")
    if len(a.selectors) > 1 or any(not s.startswith("env.seed=") for s in a.selectors):
        p.error("Only env.seed=<integer> is supported by the validated Kit XR task")
    try:
        a.seed = int(a.selectors[0].split("=", 1)[1]) if a.selectors else 42
    except ValueError:
        p.error("env.seed must be an integer")
    a.dataset_file = a.dataset_file.expanduser().resolve()
    if a.dataset_file.suffix != ".hdf5":
        p.error("dataset_file must end in .hdf5")
    a.cache_dir = a.cache_dir.expanduser().resolve()
    if a.lab_root:
        a.lab_root = a.lab_root.expanduser().resolve()
    return a


def tool(name):
    found = shutil.which(name)
    if not found and name == "uv":
        local = Path.home() / ".local/bin/uv"
        found = str(local) if local.is_file() else None
    if not found:
        raise RuntimeError(
            f"Missing prerequisite: {name}. See the source-build prerequisites in README.md."
        )
    return found


def lab_check(lab):
    for name in (
        "uv.lock",
        "scripts/tools/record_demos.py",
        "source/isaaclab_teleop/isaaclab_teleop/cloudxrjs-cloudxr.env",
    ):
        if not (lab / name).is_file():
            raise RuntimeError(f"Unsupported Lab checkout: missing {lab / name}")
    processor = (
        lab / "source/isaaclab_teleop/isaaclab_teleop/teleop_message_processor.py"
    )
    if (
        "from isaacteleop" in processor.read_text()
        and not (ROOT / "src/compat/isaacteleop.py").is_file()
    ):
        raise RuntimeError(
            "This Lab imports isaacteleop, but this Isaac Capture checkout removed that alias. Use a compatible released combination; Lab source will not be modified."
        )


def preflight(a):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("This example requires Linux x86-64")
    if os.geteuid() == 0:
        raise RuntimeError(
            "Run from your graphical desktop as a regular user; Chrome uses its normal sandbox"
        )
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError(
            "No graphical session. Run in a desktop terminal or supply that session's DISPLAY/XAUTHORITY."
        )
    if shutil.which("xdpyinfo") and os.environ.get("DISPLAY"):
        # Report desktop authorization failures before installing dependencies.
        probe = subprocess.run(
            ["xdpyinfo"], capture_output=True, timeout=10, check=False
        )
        if probe.returncode:
            raise RuntimeError(
                "Cannot open DISPLAY. Use your desktop session's DISPLAY and XAUTHORITY."
            )
    for name in (
        "git",
        "git-lfs",
        "uv",
        "cmake",
        "clang-format-14",
        "patchelf",
        "node",
        "npm",
        "certutil",
        "nvidia-smi",
    ):
        tool(name)
    major = int(
        subprocess.check_output([tool("node"), "--version"], text=True)
        .strip()
        .lstrip("v")
        .split(".")[0]
    )
    if major < 20:
        raise RuntimeError("Node.js 20 or newer is required")
    a.browser = (
        shutil.which(a.browser)
        if a.browser
        else next(
            (
                shutil.which(n)
                for n in (
                    "google-chrome",
                    "google-chrome-stable",
                    "chromium",
                    "chromium-browser",
                )
                if shutil.which(n)
            ),
            None,
        )
    )
    if not a.browser:
        raise RuntimeError(
            "Chrome/Chromium not found; install it or pass --browser /absolute/path/to/chrome"
        )
    subprocess.run(
        [
            tool("nvidia-smi"),
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ],
        check=True,
        timeout=15,
    )
    if a.lab_root:
        lab_check(a.lab_root)


def identity(path, sdk_only=False):
    head = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    paths = ["."]
    if sdk_only:
        paths += [
            ":(exclude)examples",
            ":(exclude)docs",
            ":(exclude)skills",
            ":(exclude)AGENTS.md",
            ":(exclude).agents",
            ":(exclude).claude",
        ]
    diff = subprocess.check_output(
        ["git", "-C", str(path), "diff", "HEAD", "--", *paths]
    )
    return {
        "path": str(path),
        "commit": head,
        "diff_sha256": hashlib.sha256(diff).hexdigest(),
    }


def command(args, cwd, env, log):
    print("Preparing: " + log.stem + " (log: " + str(log) + ")", flush=True)
    with log.open("w") as stream:
        subprocess.run(
            [str(v) for v in args],
            cwd=cwd,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def consent(flag, message):
    if flag:
        return
    if not sys.stdin.isatty() or input(message + " [y/N] ").strip().lower() not in {
        "y",
        "yes",
    }:
        raise RuntimeError(message + ": not accepted. No runtime started.")


def prepare(a):
    cache = a.cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        env.pop(name, None)
    if a.lab_root is None:
        with urlopen(
            "https://github.com/isaac-sim/IsaacLab/releases/latest", timeout=30
        ) as response:
            tag = response.url.rstrip("/").rsplit("/", 1)[-1]
        if not tag.startswith("v") or any(
            c not in "0123456789.v-abcdefghijklmnopqrstuvwxyz" for c in tag
        ):
            raise RuntimeError("Could not resolve latest stable Lab release")
        a.lab_root = cache / ("IsaacLab-" + tag)
        if not a.lab_root.exists():
            command(
                [
                    "git",
                    "clone",
                    "--branch",
                    tag,
                    "--depth",
                    "1",
                    "https://github.com/isaac-sim/IsaacLab.git",
                    a.lab_root,
                ],
                ROOT,
                env,
                cache / "lab-clone.log",
            )
    lab_check(a.lab_root)
    lock = {
        "capture": identity(ROOT, sdk_only=True),
        "lab": identity(a.lab_root),
        "build_options": BUILD_OPTIONS,
    }
    key = hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()[:20]
    work = cache / key
    work.mkdir(exist_ok=True)
    python = work / "venv/bin/python"
    stamp = work / "setup.json"
    with (work / "setup.lock").open("w") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not stamp.exists():
            uv = tool("uv")
            command(
                [
                    uv,
                    "sync",
                    "--project",
                    a.lab_root,
                    "--locked",
                    "--extra",
                    "teleop",
                    "--extra",
                    "isaacsim",
                    "--extra",
                    "ov",
                ],
                ROOT,
                dict(env, UV_PROJECT_ENVIRONMENT=str(work / "venv")),
                work / "lab-install.log",
            )
            # CMake's stubgen has its own uv project; never point it at Lab's env.
            command(
                [
                    "cmake",
                    "-S",
                    ROOT,
                    "-B",
                    work / "build",
                    *BUILD_OPTIONS,
                    "-DCMAKE_INSTALL_PREFIX=" + str(work / "install"),
                ],
                ROOT,
                env,
                work / "sdk-configure.log",
            )
            command(
                ["cmake", "--build", work / "build", "--parallel", "6"],
                ROOT,
                env,
                work / "sdk-build.log",
            )
            command(
                ["cmake", "--install", work / "build"],
                ROOT,
                env,
                work / "sdk-install.log",
            )
            wheels = work / "install/wheels"
            sdk_wheels = list(wheels.glob("isaaccapture-*.whl"))
            if len(sdk_wheels) != 1:
                raise RuntimeError(
                    "Expected exactly one SDK wheel from this source build"
                )
            command(
                [
                    uv,
                    "pip",
                    "install",
                    "--python",
                    python,
                    "--find-links",
                    wheels,
                    "isaaccapture[retargeters-lite,cloudxr,ui] @ "
                    + sdk_wheels[0].as_uri(),
                    *wheels.glob("isaacteleop-*.whl"),
                ],
                ROOT,
                env,
                work / "sdk-python.log",
            )
            stamp.write_text(json.dumps(lock, indent=2) + "\n")
        # The client output lives in the checkout, shared by different SDK caches.
        client = ROOT / "deps/cloudxr/webxr_client"
        client_stamp = client / "build/.synthetic-xr-source"
        if (
            not (client / "build/index.html").is_file()
            or not client_stamp.is_file()
            or client_stamp.read_text() != key
        ):
            script = "set -a; source deps/cloudxr/.env.default; set +a; exec bash scripts/download_cloudxr_sdk.sh"
            command(["bash", "-c", script], ROOT, env, work / "web-sdk.log")
            command(["npm", "ci"], client, env, work / "web-install.log")
            command(["npm", "run", "build"], client, env, work / "web-build.log")
            client_stamp.write_text(key)
        # Refresh application code without recompiling an unchanged native SDK.
        example = ROOT / "examples/synthetic_xr"
        sources = sorted((example / "python").rglob("*.py")) + [
            example / "pyproject.toml",
            example / "README.md",
        ]
        code_hash = hashlib.sha256(
            b"".join(
                str(p.relative_to(example)).encode() + p.read_bytes() for p in sources
            )
        ).hexdigest()
        code_stamp = work / "example.sha256"
        if not code_stamp.exists() or code_stamp.read_text() != code_hash:
            command(
                [
                    tool("uv"),
                    "pip",
                    "install",
                    "--python",
                    python,
                    "--reinstall-package",
                    "isaaccapture-examples-synthetic-xr",
                    str(example) + "[franka]",
                ],
                ROOT,
                env,
                work / "example-install.log",
            )
            code_stamp.write_text(code_hash)
    command(
        [
            python,
            "-I",
            "-c",
            "from isaaccapture_examples.synthetic_xr.franka.record import check_environment; "
            "import json; print(json.dumps(check_environment(), indent=2))",
        ],
        ROOT,
        env,
        work / "imports.log",
    )
    return python, work


def main(argv=None):
    a = arguments(argv)
    try:
        preflight(a)
        if a.check:
            print("PASS — host prerequisites and supplied Lab source checks")
            return 0
        if a.dataset_file.exists() or a.dataset_file.with_suffix(".run").exists():
            raise RuntimeError(
                "Dataset or run directory already exists; choose a new --dataset_file"
            )
        consent(
            a.accept_eula,
            "Accept the NVIDIA CloudXR and Isaac Sim/Kit license terms?",
        )
        if not a.setup_only:
            consent(
                a.trust_localhost,
                "Temporarily trust this run's generated localhost certificate and remove that trust on exit?",
            )
        python, work = prepare(a)
        if a.setup_only:
            print("PASS — setup complete: " + str(work))
            return 0
        args = [
            str(python),
            "-I",
            "-m",
            "isaaccapture_examples.synthetic_xr.franka.record",
            "--capture-root",
            str(ROOT),
            "--lab-root",
            str(a.lab_root),
            "--work-dir",
            str(work),
            "--browser",
            a.browser,
            "--browser-renderer",
            a.browser_renderer,
            "--task",
            a.task,
            "--dataset_file",
            str(a.dataset_file),
            "--num_demos",
            "1",
            "--startup-timeout",
            str(a.startup_timeout),
            "--ack-timeout",
            str(a.ack_timeout),
            "--session-timeout",
            str(a.session_timeout),
            "--seed",
            str(a.seed),
        ]
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        return subprocess.call(args, env=env)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print("FAIL — " + str(error), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
