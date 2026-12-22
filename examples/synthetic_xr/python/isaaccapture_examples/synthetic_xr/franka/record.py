# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own the local service, observer, browser and driver for one native episode."""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import time
from urllib.request import HTTPSHandler, ProxyHandler, build_opener
import uuid

import h5py
import numpy as np
import websocket


def check_environment(expected_sdk=None):
    import isaaccapture
    import isaaclab_teleop.teleop_message_processor

    prefix = Path(sys.prefix).resolve()
    for name, filename in (
        ("isaaccapture", isaaccapture.__file__),
        ("record", __file__),
    ):
        if not Path(filename).resolve().is_relative_to(prefix):
            raise RuntimeError("Module outside the dedicated environment: " + name)
    foreign = [
        p
        for p in sys.path
        if "site-packages" in p and not Path(p).resolve().is_relative_to(prefix)
    ]
    if foreign:
        raise RuntimeError("Foreign site-packages in worker: " + str(foreign))
    distribution = importlib.metadata.distribution("isaaccapture")
    if expected_sdk is not None and distribution.version != expected_sdk:
        raise RuntimeError(
            f"Installed SDK {distribution.version} differs from selected SDK {expected_sdk}"
        )
    native_files = {}
    for entry in distribution.files or []:
        if str(entry).endswith((".so", ".so.1")) or str(entry) in {
            "isaaccapture/__init__.py",
            "isaacteleop.py",
        }:
            filename = Path(distribution.locate_file(entry)).resolve()
            native_files[str(filename)] = hashlib.sha256(
                filename.read_bytes()
            ).hexdigest()
    return {
        "python": sys.executable,
        "expected_sdk_version": expected_sdk,
        "sdk_file_sha256": native_files,
        "sdk_version": distribution.version,
        "sdk_module": isaaccapture.__file__,
        "sdk_direct_url": json.loads(
            distribution.read_text("direct_url.json") or "null"
        ),
        "lab_module": isaaclab_teleop.teleop_message_processor.__file__,
        "site_packages": [p for p in sys.path if "site-packages" in p],
    }


def snapshot(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def browser_capabilities(browser):
    capabilities = browser.evaluate(
        "({secureContext:window.isSecureContext,"
        "webgl2:typeof WebGL2RenderingContext==='function',"
        "webrtc:typeof RTCPeerConnection==='function',"
        "webxr:typeof navigator.xr?.requestSession==='function'})"
    )
    missing = [
        name
        for name in ("secureContext", "webgl2", "webrtc", "webxr")
        if not isinstance(capabilities, dict) or capabilities.get(name) is not True
    ]
    if missing:
        raise RuntimeError(
            "Chrome missing required capabilities: " + ", ".join(missing)
        )
    return {"version": browser.call("Browser.getVersion"), "capabilities": capabilities}


def read_json(path):
    return json.loads(path.read_text())


def scene_has_simulator_feedback(scene, run_id):
    return bool(
        scene.get("run_id") == run_id
        and 0 <= time.time() - scene.get("timestamp", 0) <= 5
        and scene.get("ee_positions_world")
        and scene.get("cubes")
    )


def scene_has_xr_feedback(scene, run_id):
    # Scene creation publishes robot poses before setup_teleop_device returns.
    # The driver also needs the native XR anchor and target-frame transforms.
    return bool(
        scene_has_simulator_feedback(scene, run_id)
        and "base_T_world" in scene
        and scene.get("world_T_anchor")
        and isinstance(scene.get("control", {}).get("is_active"), bool)
    )


def browser_options(renderer):
    resolution = "&perEyeWidth=512&perEyeHeight=448"
    if renderer == "swiftshader":
        return [
            "--use-gl=angle",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
            "--disable-gpu-compositing",
        ], resolution
    if renderer != "default":
        raise ValueError("Unsupported browser renderer")
    return [], resolution + "&warmupBeginTimeoutMs=0&warmupEndTimeoutMs=0"


def native_launch_arguments(lab, seed):
    args = ["--xr", "--viz", "kit", "--cloudxr_env", "none", "--no-auto_launch_cloudxr"]
    if (
        lab / "source/isaaclab_teleop/isaaclab_teleop/entrypoints/record_demos.py"
    ).is_file():
        # Franka declares a physics preset; its automatic renderer follows Kit.
        args += ["physics=isaacsim_physx"]
    return [*args, "env.seed=" + str(seed)]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def service_port(preferred, explicit, label="PROXY_PORT"):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            if explicit:
                raise RuntimeError(
                    f"{label} {preferred} is occupied; existing services were left unchanged"
                ) from None
    return free_port()


class Browser:
    def __init__(self, port):
        self.port = port
        self.socket = None
        self.sequence = 0

    def call(self, method, params=None):
        if self.socket is None:
            with build_opener(ProxyHandler({})).open(
                f"http://127.0.0.1:{self.port}/json/list", timeout=2
            ) as response:
                pages = [p for p in json.load(response) if p.get("type") == "page"]
            if len(pages) != 1:
                raise RuntimeError("Expected one page in the owned Chrome profile")
            self.socket = websocket.create_connection(
                pages[0]["webSocketDebuggerUrl"],
                timeout=2,
                suppress_origin=True,
                http_no_proxy=["localhost", "127.0.0.1"],
            )
        self.sequence += 1
        self.socket.send(
            json.dumps({"id": self.sequence, "method": method, "params": params or {}})
        )
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.socket.settimeout(max(0.01, deadline - time.monotonic()))
            value = json.loads(self.socket.recv())
            if value.get("id") == self.sequence:
                if "error" in value or "exceptionDetails" in value.get("result", {}):
                    raise RuntimeError("Chrome rejected " + method)
                return value.get("result", {})
        raise TimeoutError("Chrome did not answer " + method)

    def evaluate(self, expression):
        return (
            self.call(
                "Runtime.evaluate",
                {"expression": expression, "returnByValue": True, "userGesture": True},
            )
            .get("result", {})
            .get("value")
        )

    def close(self):
        if self.socket:
            self.socket.close()


def verify(dataset, run, processes):
    final = read_json(run / "observations/sim-state.json")
    worker = read_json(run / "observations/worker-exit.json")
    exported = read_json(run / "observations/exported-episode-1.json")
    supervisor = read_json(run / "observations/supervisor.json")
    results = list((run / "logic").glob("stack-logic-*/result.json"))
    if len(results) != 1:
        raise RuntimeError("Expected one driver result")
    driver = read_json(results[0])
    run_id = supervisor["run_id"]
    checks = {
        "matching_run_ids": all(
            v.get("run_id") == run_id for v in (final, worker, exported, driver)
        ),
        "driver_pass": driver.get("status") == "PASS"
        and processes["driver"].returncode == 0,
        "observer_exit_zero": processes["observer"].returncode == 0,
        "completed": final.get("phase") == "completed",
        "native_closed": final.get("native_environment_closed") is True,
        "worker_exit_zero": worker.get("returncode") == 0
        and final.get("worker_returncode") == 0,
        "no_forced_shutdown": not worker.get("interrupted", True)
        and not worker.get("shutdown_signals", ["unknown"]),
        "no_native_error": final.get("completion_error") is None,
        "one_native_export": final.get("exported_successful_episodes") == 1
        and exported.get("exported_successful_episodes") == 1,
    }
    with h5py.File(dataset, "r") as h:
        data = h["data"]
        demos = list(data.keys())
        checks["one_hdf5_episode"] = len(demos) == 1
        info = json.loads(data.attrs["env_args"])
        checks["task_identity"] = (
            info.get("env_name") == "IsaacContrib-Stack-Cube-Franka-IK-Abs"
        )
        samples = 0
        finite = True
        if len(demos) == 1:
            demo = data[demos[0]]
            actions = np.asarray(demo["actions"])
            samples = len(actions)
            checks["actions"] = (
                actions.ndim == 2 and samples > 0 and np.isfinite(actions).all().item()
            )
            checks["successful_demo"] = bool(demo.attrs.get("success", False))
            state_datasets = []

            def inspect(name, obj):
                nonlocal finite
                if isinstance(obj, h5py.Dataset) and np.issubdtype(
                    obj.dtype, np.number
                ):
                    state_datasets.append(name)
                    finite = (
                        finite
                        and obj.ndim > 0
                        and obj.shape[0] >= samples
                        and bool(np.isfinite(obj[...]).all())
                    )

            demo["states"].visititems(inspect)
            checks["finite_native_states"] = bool(state_datasets) and finite
        cubes = final["cubes"]
        positions = np.array(
            [cubes[n]["position_world"][0] for n in ("cube_1", "cube_2", "cube_3")]
        )
        checks["stack_geometry"] = bool(
            np.isfinite(positions).all()
            and np.all(
                np.linalg.norm(positions[1:, :2] - positions[:1, :2], axis=1) < 0.015
            )
            and np.all(np.abs(np.diff(positions[:, 2]) - 0.0468) < 0.006)
        )
        checks["released_gripper"] = bool(
            np.all(np.asarray(final["joints"])[0, -2:] > 0.03)
        )
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "run_id": run_id,
        "dataset": str(dataset),
        "sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "samples": samples,
        "checks": checks,
    }
    if not all(checks.values()):
        result["failed_checks"] = [k for k, v in checks.items() if not v]
    return result


class Recording:
    def __init__(self, args):
        self.args = args
        self.run = args.dataset_file.with_suffix(".run")
        self.run.mkdir(parents=True, exist_ok=False)
        self.processes = {}
        self.logs = []
        self.browser = None
        self.trusted = False
        self.nickname = "synthetic-xr-" + uuid.uuid4().hex
        legacy = Path.home() / ".pki/nssdb"
        self.nss = legacy if legacy.is_dir() else Path.home() / ".local/share/pki/nssdb"
        self.env = os.environ.copy()
        for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            self.env.pop(name, None)
        # CloudXR's Unix socket path must fit in sockaddr_un, regardless of dataset path.
        self.cloudxr = Path(tempfile.mkdtemp(prefix="icxr-", dir="/tmp"))
        self.env.update(
            OMNI_KIT_ACCEPT_EULA="YES",
            SYNTHETIC_XR_VISIBLE="1",
            TELEOP_WEB_CLIENT_STATIC_DIR=str(
                args.capture_root / "deps/cloudxr/webxr_client/build"
            ),
            TELEOP_OOB_HUB_ONLY="1",
            CONTROL_TOKEN=secrets.token_urlsafe(32),
            TELEOP_PROXY_HOST="127.0.0.1",
        )
        self.result = {
            "status": "RUNNING",
            "phase": "initializing",
            "dataset": str(args.dataset_file),
            "run_dir": str(self.run),
        }
        self.deadline = time.monotonic() + args.startup_timeout
        self.end = time.monotonic() + args.session_timeout

    def spawn(self, name, args, env=None):
        log = (self.run / (name + ".log")).open("w")
        self.logs.append(log)
        p = subprocess.Popen(
            [str(v) for v in args],
            cwd=self.args.capture_root,
            env=env or self.env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.processes[name] = p
        snapshot(
            self.run / "processes.json",
            {
                k: {"pid": v.pid, "returncode": v.poll()}
                for k, v in self.processes.items()
            },
        )
        return p

    def wait(self, phase, predicate):
        self.result["phase"] = phase
        snapshot(self.run / "verification.json", self.result)
        print("Waiting: " + phase, flush=True)
        last = None
        while time.monotonic() < self.deadline:
            for name, process in self.processes.items():
                if process.poll() is not None:
                    raise RuntimeError(
                        f"{name} exited during {phase} ({process.returncode}); see {self.run / (name + '.log')}"
                    )
            try:
                value = predicate()
                if value:
                    return value
            except (
                OSError,
                ValueError,
                RuntimeError,
                websocket.WebSocketException,
            ) as error:
                last = str(error)
            time.sleep(0.25)
        raise TimeoutError(
            f"Startup deadline in {phase}; last error: {last}. Logs: {self.run}"
        )

    def trust(self):
        from isaaccapture.cloudxr.wss import cert_paths_from_dir, ensure_certificate

        ensure_certificate(cert_paths_from_dir(self.cloudxr / "certs"))
        self.nss.mkdir(parents=True, exist_ok=True)
        if not (self.nss / "cert9.db").exists():
            subprocess.run(
                ["certutil", "-N", "--empty-password", "-d", "sql:" + str(self.nss)],
                check=True,
            )
        subprocess.run(
            [
                "certutil",
                "-A",
                "-d",
                "sql:" + str(self.nss),
                "-n",
                self.nickname,
                "-t",
                "P,,",
                "-i",
                str(self.cloudxr / "certs/server.crt"),
            ],
            check=True,
        )
        self.trusted = True

    def execute(self):
        from isaaccapture.cloudxr.oob_teleop_env import wss_proxy_port
        from isaaccapture.cloudxr.wss import run as proxy_run

        a = self.args
        snapshot(self.run / "environment.json", check_environment(a.sdk_version))
        backend = inspect.signature(proxy_run).parameters["backend_port"].default
        if int(self.env.get("NV_CXR_SERVER_PORT", backend)) != backend:
            raise RuntimeError(
                "NV_CXR_SERVER_PORT must match this SDK service's backend port"
            )
        service_port(backend, explicit=True, label="CloudXR backend port")
        proxy = service_port(wss_proxy_port(), bool(self.env.get("PROXY_PORT")))
        self.env.update(
            PROXY_PORT=str(proxy),
            TELEOP_STREAM_PORT=str(proxy),
            TELEOP_STREAM_SERVER_IP="127.0.0.1",
        )
        self.result["proxy_port"] = proxy
        snapshot(
            self.run / "recording-options.json",
            {
                "browser_renderer": a.browser_renderer,
                "startup_timeout": a.startup_timeout,
                "ack_timeout": a.ack_timeout,
                "session_timeout": a.session_timeout,
                "cpu_math_threads": {
                    name: self.env.get(name)
                    for name in (
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                    )
                },
            },
        )
        self.trust()
        self.spawn(
            "service",
            [
                sys.executable,
                "-m",
                "isaaccapture.cloudxr.service",
                "run",
                "--cloudxr-install-dir",
                self.cloudxr,
                "--cloudxr-env-config",
                a.lab_root
                / "source/isaaclab_teleop/isaaclab_teleop/cloudxrjs-cloudxr.env",
                "--setup-oob",
                "--host-client",
                "--accept-eula",
            ],
        )
        context = ssl.create_default_context(
            cafile=str(self.cloudxr / "certs/server.crt")
        )

        def service_ready():
            if not (self.cloudxr / "run/cloudxr.env").is_file():
                return False
            with build_opener(ProxyHandler({}), HTTPSHandler(context=context)).open(
                f"https://localhost:{proxy}/client/", timeout=2
            ) as response:
                return response.status == 200

        self.wait("service", service_ready)
        port = free_port()
        feedback_url = f"http://127.0.0.1:{port}/state"
        observer = [
            sys.executable,
            "-m",
            "isaaccapture_examples.synthetic_xr.franka.observe_record_demos",
            "--lab-root",
            str(a.lab_root),
            "--output",
            str(self.run / "observations"),
            "--feedback-port",
            str(port),
            "--session-timeout",
            str(a.session_timeout),
            "--task",
            a.task,
            "--dataset_file",
            str(a.dataset_file),
            "--num_demos",
            "1",
            *native_launch_arguments(a.lab_root, a.seed),
        ]
        shell = (
            "set -a; source "
            + shlex.quote(str(self.cloudxr / "run/cloudxr.env"))
            + "; set +a; exec "
            + shlex.join(observer)
        )
        self.spawn("observer", ["bash", "-c", shell])
        supervisor = self.wait(
            "observer-supervisor",
            lambda: read_json(self.run / "observations/supervisor.json"),
        )

        def simulator_ready():
            with build_opener(ProxyHandler({})).open(
                feedback_url, timeout=2
            ) as response:
                scene = json.load(response)
            return scene_has_simulator_feedback(scene, supervisor["run_id"])

        self.wait("simulator-scene", simulator_ready)
        profile = self.run / "browser-profile"
        renderer_flags, resolution_query = browser_options(a.browser_renderer)
        self.spawn(
            "browser",
            [
                a.browser,
                *renderer_flags,
                "--user-data-dir=" + str(profile),
                "--remote-debugging-address=127.0.0.1",
                "--remote-debugging-port=0",
                "--no-first-run",
                "--no-default-browser-check",
                "--password-store=basic",
                "--disable-search-engine-choice-screen",
                "about:blank",
            ],
        )
        active = profile / "DevToolsActivePort"
        debug_port = self.wait(
            "browser-debugger", lambda: int(active.read_text().splitlines()[0])
        )
        self.browser = Browser(debug_port)
        url = (
            f"https://localhost:{proxy}/client/?syntheticXR=1&immersiveMode=vr&oobEnable=1&serverIP=localhost&port={proxy}&codec=h264"
            + resolution_query
            + "#/sim/isaaclab?controlToken="
            + self.env["CONTROL_TOKEN"]
        )
        self.wait(
            "browser-navigation",
            lambda: self.browser.call("Page.navigate", {"url": url}).get("frameId"),
        )
        self.wait(
            "browser-app",
            lambda: self.browser.evaluate(
                "!!window.syntheticXR && !!document.getElementById('startButton') && !document.getElementById('startButton').disabled"
            ),
        )
        self.browser.call("Page.bringToFront")
        snapshot(
            self.run / "browser-capabilities.json", browser_capabilities(self.browser)
        )
        self.browser.evaluate("document.getElementById('startButton').click(); true")

        def xr_ready():
            browser = self.browser.evaluate(
                "(()=>{const f=window.syntheticXR?.lastFrame,b=document.getElementById('synthetic-xr-start-teleop');return {age:f?performance.now()-f.time:null,hands:f?.sources.filter(s=>s.grip).map(s=>s.hand),enabled:!!b&&!b.disabled};})()"
            )
            with build_opener(ProxyHandler({})).open(
                feedback_url, timeout=2
            ) as response:
                scene = json.load(response)
            age = time.time() - scene.get("timestamp", 0)
            valid = (
                browser
                and browser.get("age") is not None
                and 0 <= browser["age"] <= 1000
                and {"left", "right"} <= set(browser.get("hands") or [])
                and browser.get("enabled")
                and scene_has_xr_feedback(scene, supervisor["run_id"])
            )
            snapshot(
                self.run / "last-readiness.json",
                {
                    "browser": browser,
                    "scene_age": age,
                    "scene_phase": scene.get("phase"),
                    "run_id": scene.get("run_id"),
                    "matching_run_id": scene.get("run_id") == supervisor["run_id"],
                },
            )
            if valid:
                snapshot(
                    self.run / "readiness.json", {"browser": browser, "scene": scene}
                )
            return valid

        self.wait("fresh-xr-and-scene", xr_ready)
        # Kit creates its window asynchronously and may take desktop focus.
        self.browser.call("Page.bringToFront")
        self.result["phase"] = "recording"
        snapshot(self.run / "verification.json", self.result)
        print("Recording one Franka stacking episode…", flush=True)
        driver = self.spawn(
            "driver",
            [
                sys.executable,
                "-m",
                "isaaccapture_examples.synthetic_xr.franka.stack_logic",
                "--observation-dir",
                self.run / "observations",
                "--output",
                self.run / "logic",
                "--cdp-url",
                f"http://127.0.0.1:{debug_port}",
                "--feedback-url",
                feedback_url,
                "--startup-timeout",
                str(max(0.01, min(300, self.deadline - time.monotonic()))),
                "--ack-timeout",
                str(a.ack_timeout),
            ],
        )
        while driver.poll() is None:
            if time.monotonic() >= self.end:
                raise TimeoutError("Recording exceeded session-timeout")
            time.sleep(0.5)
        if driver.returncode:
            raise RuntimeError(
                f"Driver exited {driver.returncode}; see {self.run / 'driver.log'}"
            )
        self.processes["observer"].wait(timeout=40)
        self.result = verify(a.dataset_file, self.run, self.processes)

    def cleanup(self):
        errors = []
        driver = self.processes.get("driver")
        if driver and driver.poll() is None:
            try:
                os.killpg(driver.pid, signal.SIGINT)
                driver.wait(timeout=5)
            except (OSError, subprocess.SubprocessError) as error:
                errors.append("Driver shutdown: " + str(error))
        if self.browser:
            try:
                self.browser.evaluate("window.syntheticXR?.stop(); true")
            except (OSError, RuntimeError, websocket.WebSocketException):
                pass
        observer = self.processes.get("observer")
        if observer and observer.poll() is None:
            try:
                if (self.run / "observations").is_dir():
                    (self.run / "observations/stop").touch()
                observer.wait(timeout=40)
            except (OSError, subprocess.TimeoutExpired) as error:
                errors.append("Observer shutdown: " + str(error))
        # A failed process cleanup must not prevent removal of temporary trust.
        for name in ("driver", "observer", "browser", "service"):
            p = self.processes.get(name)
            if p and p.poll() is None:
                try:
                    os.killpg(
                        p.pid,
                        signal.SIGINT
                        if name in {"observer", "service"}
                        else signal.SIGTERM,
                    )
                    try:
                        p.wait(timeout=40)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)
                        p.wait(timeout=5)
                        errors.append(name + " required SIGKILL")
                except (OSError, subprocess.SubprocessError) as error:
                    errors.append(name + ": " + str(error))
        if self.browser:
            try:
                self.browser.close()
            except OSError as error:
                errors.append("Browser debugger: " + str(error))
        if self.trusted:
            try:
                rc = subprocess.call(
                    [
                        "certutil",
                        "-D",
                        "-d",
                        "sql:" + str(self.nss),
                        "-n",
                        self.nickname,
                    ]
                )
                if rc:
                    errors.append("Could not remove localhost certificate trust")
                self.result["certificate_trust_removed"] = rc == 0
            except OSError as error:
                errors.append("Certificate cleanup: " + str(error))
        for log in self.logs:
            log.close()
        snapshot(
            self.run / "processes.json",
            {
                k: {"pid": v.pid, "returncode": v.poll()}
                for k, v in self.processes.items()
            },
        )
        service = self.processes.get("service")
        observer = self.processes.get("observer")
        if all(p is None or p.poll() is not None for p in (service, observer)):
            try:
                shutil.move(str(self.cloudxr), str(self.run / "cloudxr"))
            except OSError as error:
                errors.append("CloudXR runtime archive: " + str(error))
        else:
            errors.append("CloudXR runtime retained at " + str(self.cloudxr))
        self.result["cleanup_errors"] = errors
        if errors:
            self.result["status"] = "FAIL"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture-root", "lab-root", "work-dir", "dataset_file"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--sdk-version", required=True)
    p.add_argument("--browser", required=True)
    p.add_argument(
        "--browser-renderer", choices=["default", "swiftshader"], default="default"
    )
    p.add_argument("--task", required=True)
    p.add_argument("--num_demos", type=int, choices=[1], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--startup-timeout", type=float, default=300)
    p.add_argument("--ack-timeout", type=float, default=30)
    p.add_argument("--session-timeout", type=float, default=900)
    args = p.parse_args()
    if args.dataset_file.exists():
        p.error("Dataset already exists")
    args.dataset_file.parent.mkdir(parents=True, exist_ok=True)
    os.umask(0o077)
    recording = Recording(args)

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    previous = {
        sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        recording.execute()
    except (Exception, KeyboardInterrupt) as error:
        recording.result.update(
            status="FAIL", error=type(error).__name__ + ": " + str(error)
        )
    finally:
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        try:
            recording.cleanup()
        except Exception as error:
            recording.result.update(status="FAIL", cleanup_error=str(error))
        snapshot(recording.run / "verification.json", recording.result)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    print(recording.result["status"] + " — " + str(args.dataset_file))
    print("Verification: " + str(recording.run / "verification.json"))
    return 0 if recording.result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
