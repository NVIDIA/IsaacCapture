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
import re
import shutil
import subprocess
import sys

TASK = "IsaacContrib-Stack-Cube-Franka-IK-Abs"
ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--lab-root",
        type=Path,
        required=True,
        help="Existing user-selected Lab checkout; its .venv is left unchanged",
    )
    p.add_argument(
        "--sdk-version",
        help="Require this exact SDK version from the selected Lab lockfile",
    )
    p.add_argument("--task", default=TASK, choices=[TASK])
    p.add_argument("--dataset_file", type=Path, default=Path("recordings/franka.hdf5"))
    p.add_argument("--num_demos", type=int, choices=[1], default=1)
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache/isaaccapture/synthetic-xr",
    )
    p.add_argument("--browser", help="Google Chrome executable")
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


def locked_sdk(lab, requested=None):
    # The release lock owns the published SDK and its artifact hashes.
    match = re.search(
        r'(?ms)^\[\[package\]\]\nname = "isaaccapture"\nversion = "([^"\n]+)"',
        (lab / "uv.lock").read_text(),
    )
    if not match:
        raise RuntimeError("Selected Lab has no locked isaaccapture SDK")
    version = match.group(1)
    if requested is not None and requested != version:
        raise RuntimeError(
            f"Selected SDK {requested} differs from Lab locked SDK {version}"
        )
    return version


def child_environment():
    env = os.environ.copy()
    # One simulated environment shares the host with streaming and the controller.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")
    return env


def recording_desktop(browser):
    env = child_environment()
    print(
        "CPU math threads: "
        + ", ".join(
            f"{name}={env[name]}"
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        ),
        flush=True,
    )
    version = subprocess.check_output(
        [browser, "--version"], text=True, timeout=10
    ).strip()
    if not re.match(r"Google Chrome \d+\.", version):
        raise RuntimeError(
            f"Expected Google Chrome; found {version!r}. "
            "Select its executable with --browser."
        )
    gdbus = shutil.which("gdbus")
    probe = (
        subprocess.run(
            [
                gdbus,
                "call",
                "--session",
                "--dest",
                "org.gnome.ScreenSaver",
                "--object-path",
                "/org/gnome/ScreenSaver",
                "--method",
                "org.gnome.ScreenSaver.GetActive",
            ],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        if gdbus
        else None
    )
    if (
        probe is None
        or probe.returncode
        or probe.stdout.strip() not in {"(true,)", "(false,)"}
    ):
        print(
            "Desktop lock state unavailable; keep the desktop unlocked during recording.",
            flush=True,
        )
    elif probe.stdout.strip() == "(true,)":
        raise RuntimeError(
            "Desktop is locked. Unlock it and keep the recording browser visible "
            "until recording finishes."
        )
    print("Recording browser: " + version, flush=True)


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
                )
                if shutil.which(n)
            ),
            None,
        )
    )
    if not a.browser:
        raise RuntimeError(
            "Google Chrome not found; install it or pass --browser /absolute/path/to/chrome"
        )
    recording_desktop(a.browser)
    subprocess.run(
        [
            tool("nvidia-smi"),
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ],
        check=True,
        timeout=15,
    )
    lab_check(a.lab_root)
    locked_sdk(a.lab_root, a.sdk_version)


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
    env = child_environment()
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        env.pop(name, None)
    lab_check(a.lab_root)
    a.sdk_version = locked_sdk(a.lab_root, a.sdk_version)
    lock = {
        "schema": 2,
        "sdk_version": a.sdk_version,
        "client": identity(ROOT, sdk_only=True),
        "lab": identity(a.lab_root),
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
            f"import json; print(json.dumps(check_environment({a.sdk_version!r}), indent=2))",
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
            "--sdk-version",
            a.sdk_version,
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
        env = child_environment()
        env.pop("PYTHONPATH", None)
        # The recorder owns signals and cleanup; a waiting parent can kill it on Ctrl+C.
        os.execve(str(python), args, env)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print("FAIL — " + str(error), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
