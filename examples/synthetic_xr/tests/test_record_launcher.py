# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check argument boundaries, native-result validation and resource ownership."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np

from isaaccapture_examples.synthetic_xr.franka import record
from isaaccapture_examples.synthetic_xr.franka import xr_controller_bridge as bridge

spec = importlib.util.spec_from_file_location(
    "record_bootstrap", Path(__file__).parents[1] / "run.py"
)
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


class ArgumentTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lab_args = ["--lab-root", str(Path(tmp.name) / "Lab")]

    def test_cancellation_reaches_recorder_and_allows_cleanup(self):
        for process_group in (False, True):
            with self.subTest(process_group=process_group), TemporaryDirectory() as tmp:
                root = Path(tmp)
                recorder = root / "recorder"
                recorder.write_text(
                    f"#!{sys.executable}\n"
                    "import os, signal, time\n"
                    "from pathlib import Path\n"
                    f"root = Path({str(root)!r})\n"
                    "def stop(signum, frame):\n"
                    "    time.sleep(0.5)\n"
                    "    (root / 'cleaned').touch()\n"
                    "    raise SystemExit(1)\n"
                    "signal.signal(signal.SIGINT, stop)\n"
                    "(root / 'ready').write_text(str(os.getpid()))\n"
                    "while True: time.sleep(0.1)\n"
                )
                recorder.chmod(0o700)
                launch = (
                    "import importlib.util\n"
                    f"spec = importlib.util.spec_from_file_location('launcher', {str(Path(bootstrap.__file__).resolve())!r})\n"
                    "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
                    "m.preflight = lambda a: None\n"
                    f"m.prepare = lambda a: ({str(recorder)!r}, {str(root)!r})\n"
                    f"raise SystemExit(m.main({self.lab_args + ['--dataset_file', str(root / 'one.hdf5'), '--sdk-version', '1.7.135', '--browser', 'chrome', '--accept-eula', '--trust-localhost']!r}))\n"
                )
                process = subprocess.Popen(
                    [sys.executable, "-c", launch], start_new_session=True
                )
                try:
                    deadline = time.monotonic() + 5
                    while not (root / "ready").exists():
                        self.assertIsNone(process.poll())
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.01)
                    self.assertEqual(int((root / "ready").read_text()), process.pid)
                    if process_group:
                        os.killpg(process.pid, signal.SIGINT)
                    else:
                        process.send_signal(signal.SIGINT)
                    self.assertEqual(process.wait(timeout=5), 1)
                    self.assertTrue((root / "cleaned").exists())
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)

    def test_recording_desktop_rejects_other_browser_before_desktop_probe(self):
        for version in (
            "Chromium 159.0.0.0",
            "Google Chrome for Testing 159.0.8154.112",
        ):
            with (
                self.subTest(version=version),
                patch.object(
                    bootstrap.subprocess, "check_output", return_value=version
                ),
                patch.object(bootstrap.subprocess, "run") as probe,
                self.assertRaisesRegex(RuntimeError, "Expected Google Chrome"),
            ):
                bootstrap.recording_desktop("chrome")
            probe.assert_not_called()

    def test_child_threads_default_without_mutating_or_overriding_parent(self):
        with patch.dict(bootstrap.os.environ, {"PATH": "/example"}, clear=True):
            env = bootstrap.child_environment()
            self.assertEqual(
                [
                    env[n]
                    for n in (
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                    )
                ],
                ["1"] * 3,
            )
            self.assertEqual(dict(bootstrap.os.environ), {"PATH": "/example"})
            bootstrap.os.environ.update(
                OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="4"
            )
            env = bootstrap.child_environment()
            self.assertEqual(
                [
                    env[n]
                    for n in (
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                    )
                ],
                ["2", "3", "4"],
            )

    def test_chrome_capabilities_are_required_independently_of_version(self):
        valid = dict.fromkeys(("secureContext", "webgl2", "webrtc", "webxr"), True)
        browser = Mock()
        browser.evaluate.return_value = valid
        self.assertEqual(record.browser_capabilities(browser)["capabilities"], valid)
        for name in valid:
            browser.evaluate.return_value = dict(valid, **{name: False})
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, name):
                record.browser_capabilities(browser)

    def test_recording_desktop_requires_confirmed_unlocked_session(self):
        for version, code, output, message in (
            ("139", 0, "(false,)", None),
            ("159", 0, "(false,)", None),
            ("160", 0, "(false,)", None),
            ("159", 0, "(true,)", "Desktop is locked"),
            ("159", 1, "", None),
            ("159", 0, "unexpected", None),
        ):
            with (
                self.subTest(code=code, output=output),
                patch.object(
                    bootstrap.subprocess,
                    "check_output",
                    return_value=f"Google Chrome {version}.0.0.0",
                ),
                patch.object(bootstrap.shutil, "which", return_value="gdbus"),
                patch.object(
                    bootstrap.subprocess,
                    "run",
                    return_value=SimpleNamespace(returncode=code, stdout=output),
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                if message:
                    with self.assertRaisesRegex(RuntimeError, message):
                        bootstrap.recording_desktop("chrome")
                else:
                    bootstrap.recording_desktop("chrome")

    def test_recording_desktop_reports_actual_thread_environment(self):
        output = io.StringIO()
        with (
            patch.dict(
                bootstrap.os.environ,
                {
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "3",
                    "MKL_NUM_THREADS": "2",
                },
            ),
            patch.object(
                bootstrap.subprocess,
                "check_output",
                return_value="Google Chrome 159.0.8154.107",
            ),
            patch.object(bootstrap, "tool", return_value="gdbus"),
            patch.object(
                bootstrap.subprocess,
                "run",
                return_value=SimpleNamespace(returncode=0, stdout="(false,)"),
            ),
            contextlib.redirect_stdout(output),
        ):
            bootstrap.recording_desktop("chrome")
        self.assertIn(
            "OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=3, MKL_NUM_THREADS=2",
            output.getvalue(),
        )

    def test_lab_path_is_required_before_host_checks_or_setup(self):
        error = io.StringIO()
        with (
            patch.object(bootstrap, "preflight") as preflight,
            patch.object(bootstrap, "prepare") as prepare,
            patch.object(bootstrap.subprocess, "run") as run,
            contextlib.redirect_stderr(error),
            self.assertRaises(SystemExit) as raised,
        ):
            bootstrap.main([])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--lab-root", error.getvalue())
        preflight.assert_not_called()
        prepare.assert_not_called()
        run.assert_not_called()

    def test_missing_lab_checkout_is_rejected_without_creating_it(self):
        lab = Path(self.lab_args[1])
        with self.assertRaisesRegex(RuntimeError, "Unsupported Lab checkout"):
            bootstrap.lab_check(lab)
        self.assertFalse(lab.exists())

    def test_explicit_browser_fallback_keeps_default_renderer_unchanged(self):
        # The native app starts paused: decoder watchdogs must not tear down idle XR.
        self.assertEqual(
            record.browser_options("default"),
            (
                [],
                "&perEyeWidth=512&perEyeHeight=448&warmupBeginTimeoutMs=0&warmupEndTimeoutMs=0",
            ),
        )
        flags, query = record.browser_options("swiftshader")
        self.assertIn("--use-angle=swiftshader", flags)
        self.assertIn("--enable-unsafe-swiftshader", flags)
        self.assertEqual(query, "&perEyeWidth=512&perEyeHeight=448")
        args = bootstrap.arguments(
            self.lab_args + ["--browser-renderer", "swiftshader", "--ack-timeout", "45"]
        )
        self.assertEqual((args.browser_renderer, args.ack_timeout), ("swiftshader", 45))

    def test_initial_native_render_uses_bounded_startup_budget(self):
        for timeout, succeeds in ((20, False), (30, True)):
            clock = [0]
            client = Mock()
            client.state.side_effect = lambda clock=clock: {
                "steps": 3 if clock[0] >= 25 else 0
            }

            def sleep(_, clock=clock):
                clock[0] += 1

            with (
                self.subTest(timeout=timeout),
                patch.object(
                    bridge.time, "monotonic", side_effect=lambda clock=clock: clock[0]
                ),
                patch.object(bridge.time, "sleep", side_effect=sleep),
            ):
                if succeeds:
                    self.assertEqual(
                        bridge.play(client=client, timeout=timeout)["steps"], 3
                    )
                else:
                    with self.assertRaises(TimeoutError):
                        bridge.play(client=client, timeout=timeout)
            self.assertLessEqual(clock[0], timeout)

    def test_scene_creation_is_not_xr_feedback_readiness(self):
        scene = {
            "run_id": "this-run",
            "timestamp": 100,
            "ee_positions_world": [[[0, 0, 0]]],
            "cubes": {"cube_1": {}},
        }
        with patch.object(record.time, "time", return_value=101):
            self.assertTrue(record.scene_has_simulator_feedback(scene, "this-run"))
            self.assertFalse(record.scene_has_xr_feedback(scene, "this-run"))
            scene.update(
                base_T_world=None,
                world_T_anchor=np.eye(4).tolist(),
                control={"is_active": None},
            )
            self.assertFalse(record.scene_has_xr_feedback(scene, "this-run"))
            scene["control"]["is_active"] = False
            self.assertTrue(record.scene_has_xr_feedback(scene, "this-run"))
            self.assertFalse(record.scene_has_xr_feedback(scene, "another-run"))
        with patch.object(record.time, "time", return_value=106):
            self.assertFalse(record.scene_has_xr_feedback(scene, "this-run"))

    def test_lab_locked_sdk_is_not_replaced_by_feature_checkout(self):
        with TemporaryDirectory() as tmp:
            capture = Path(tmp) / "Capture"
            example = capture / "examples/synthetic_xr"
            (example / "python").mkdir(parents=True)
            module = example / "python/example.py"
            module.write_text("flag = 0\n")
            (example / "README.md").write_text("Example")
            (example / "pyproject.toml").write_text("[project]\nname='example'\n")
            args = bootstrap.arguments(
                ["--lab-root", tmp + "/Lab", "--cache-dir", tmp + "/cache"]
            )
            calls = []

            def command(argv, cwd, env, log):
                calls.append((log.stem, list(argv), dict(env)))
                if log.stem == "web-build":
                    build = capture / "deps/cloudxr/webxr_client/build"
                    build.mkdir(parents=True, exist_ok=True)
                    (build / "index.html").write_text("built client")

            with (
                patch.object(bootstrap, "ROOT", capture),
                patch.object(
                    bootstrap, "identity", side_effect=lambda p, **kw: {"path": str(p)}
                ),
                patch.object(bootstrap, "lab_check"),
                patch.object(bootstrap, "locked_sdk", return_value="1.7.135"),
                patch.object(bootstrap, "tool", return_value="uv"),
                patch.object(bootstrap, "command", side_effect=command),
                patch.dict(
                    bootstrap.os.environ,
                    {"UV_PROJECT_ENVIRONMENT": "/existing/user/env"},
                ),
            ):
                bootstrap.prepare(args)
                lab = next(c for c in calls if c[0] == "lab-install")
                self.assertTrue(lab[2]["UV_PROJECT_ENVIRONMENT"].endswith("/venv"))
                self.assertEqual(lab[1][lab[1].index("--project") + 1], args.lab_root)
                self.assertEqual(
                    [c[0] for c in calls],
                    [
                        "lab-install",
                        "web-sdk",
                        "web-install",
                        "web-build",
                        "example-install",
                        "imports",
                    ],
                )
                for name, _, env in calls:
                    if name != "lab-install":
                        self.assertNotIn("UV_PROJECT_ENVIRONMENT", env, name)
                self.assertFalse(any(c[0].startswith("sdk-") for c in calls))
                self.assertEqual(args.sdk_version, "1.7.135")
                calls.clear()
                bootstrap.prepare(args)
                self.assertEqual([c[0] for c in calls], ["imports"])
                calls.clear()
                module.write_text("flag = 1\n")
                bootstrap.prepare(args)
                self.assertEqual([c[0] for c in calls], ["example-install", "imports"])
                calls.clear()
                client_stamp = (
                    capture / "deps/cloudxr/webxr_client/build/.synthetic-xr-source"
                )
                client_stamp.write_text("another SDK cache overwrote the client")
                bootstrap.prepare(args)
                self.assertEqual(
                    [c[0] for c in calls],
                    ["web-sdk", "web-install", "web-build", "imports"],
                )

    def test_lab_flags_and_seed(self):
        a = bootstrap.arguments(
            [
                "--lab-root",
                "/tmp/lab with spaces",
                "--dataset_file",
                "one.hdf5",
                "--num_demos",
                "1",
                "env.seed=7",
            ]
        )
        self.assertEqual(a.lab_root, Path("/tmp/lab with spaces"))
        self.assertEqual(a.seed, 7)

    def test_unsupported_modes_rejected_before_setup(self):
        for args in (
            ["--task", "Another-Task"],
            ["--num_demos", "2"],
            ["physics=ovphysx"],
            ["env.seed=bad"],
            ["--startup-timeout", "nan"],
            ["--startup-timeout", "1000"],
            ["--startup-timeout", "301", "--session-timeout", "1000"],
            ["--ack-timeout", "nan"],
            ["--ack-timeout", "0"],
            ["--ack-timeout", "301"],
            ["--browser-renderer", "unknown"],
            ["--dataset_file", "file.txt"],
        ):
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                bootstrap.arguments(self.lab_args + args)

    def test_noninteractive_consent_does_not_start_setup(self):
        with (
            patch.object(bootstrap.sys.stdin, "isatty", return_value=False),
            self.assertRaisesRegex(RuntimeError, "not accepted"),
        ):
            bootstrap.consent(False, "License")

    def test_existing_dataset_never_overwritten(self):
        with TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "one.hdf5"
            dataset.write_bytes(b"existing user data")
            with (
                patch.object(bootstrap, "preflight"),
                patch.object(bootstrap, "prepare") as prepare,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(
                    bootstrap.main(self.lab_args + ["--dataset_file", str(dataset)]), 1
                )
            prepare.assert_not_called()
            self.assertEqual(dataset.read_bytes(), b"existing user data")

    def test_previous_failed_run_is_preserved(self):
        with TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "one.hdf5"
            dataset.with_suffix(".run").mkdir()
            with (
                patch.object(bootstrap, "preflight"),
                patch.object(bootstrap, "prepare") as prepare,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(
                    bootstrap.main(self.lab_args + ["--dataset_file", str(dataset)]), 1
                )
            prepare.assert_not_called()
            self.assertTrue(dataset.with_suffix(".run").is_dir())

    def test_lab_namespace_is_supplied_by_locked_release_without_modifying_lab(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in [
                "uv.lock",
                "scripts/tools/record_demos.py",
                "source/isaaclab_teleop/isaaclab_teleop/cloudxrjs-cloudxr.env",
            ]:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("")
            processor = (
                root
                / "source/isaaclab_teleop/isaaclab_teleop/teleop_message_processor.py"
            )
            processor.write_text("from isaacteleop import retargeters\n")
            bootstrap.lab_check(root)
            self.assertEqual(
                processor.read_text(), "from isaacteleop import retargeters\n"
            )

    def test_requested_sdk_must_match_lab_lock_before_installation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "uv.lock").write_text(
                '[[package]]\nname = "isaaccapture"\nversion = "1.7.135"\n'
            )
            self.assertEqual(bootstrap.locked_sdk(root), "1.7.135")
            self.assertEqual(bootstrap.locked_sdk(root, "1.7.135"), "1.7.135")
            with self.assertRaisesRegex(RuntimeError, "differs from Lab locked"):
                bootstrap.locked_sdk(root, "1.9.0")
            (root / "uv.lock").write_text("")
            with self.assertRaisesRegex(RuntimeError, "no locked"):
                bootstrap.locked_sdk(root)


class NativeVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "observations").mkdir()
        (self.root / "logic/stack-logic-1").mkdir(parents=True)
        state = {
            "run_id": "run-one",
            "phase": "completed",
            "native_environment_closed": True,
            "worker_returncode": 0,
            "completion_error": None,
            "exported_successful_episodes": 1,
            "joints": [[0, 0.04, 0.04]],
            "cubes": {
                f"cube_{i + 1}": {"position_world": [[0.4, 0, 0.02 + i * 0.0468]]}
                for i in range(3)
            },
        }
        record.snapshot(self.root / "observations/sim-state.json", state)
        record.snapshot(self.root / "observations/exported-episode-1.json", state)
        record.snapshot(
            self.root / "observations/supervisor.json", {"run_id": "run-one"}
        )
        record.snapshot(
            self.root / "observations/worker-exit.json",
            {
                "run_id": "run-one",
                "returncode": 0,
                "interrupted": False,
                "shutdown_signals": [],
            },
        )
        record.snapshot(
            self.root / "logic/stack-logic-1/result.json",
            {"run_id": "run-one", "status": "PASS"},
        )
        self.dataset = self.root / "one.hdf5"
        self.processes = {
            n: SimpleNamespace(returncode=0) for n in ["driver", "observer"]
        }
        with h5py.File(self.dataset, "w") as h:
            d = h.create_group("data")
            d.attrs["env_args"] = json.dumps({"env_name": bootstrap.TASK})
            demo = d.create_group("demo_0")
            demo.attrs["success"] = True
            demo.create_dataset("actions", data=np.zeros((3, 8)))
            states = demo.create_group("states")
            states.create_dataset("joints", data=np.zeros((4, 9)))

    def check_result(self):
        return record.verify(self.dataset, self.root, self.processes)

    def test_complete_native_receipts_and_finite_dataset_pass(self):
        self.assertEqual(self.check_result()["status"], "PASS")

    def test_driver_failure_cannot_be_hidden_by_native_export(self):
        self.processes["driver"].returncode = 1
        self.assertIn("driver_pass", self.check_result()["failed_checks"])

    def test_mismatched_run_rejected(self):
        path = self.root / "observations/exported-episode-1.json"
        state = record.read_json(path)
        state["run_id"] = "old-run"
        record.snapshot(path, state)
        self.assertIn("matching_run_ids", self.check_result()["failed_checks"])

    def test_empty_hdf5_cannot_pass(self):
        with h5py.File(self.dataset, "a") as h:
            del h["data/demo_0"]
        self.assertIn("one_hdf5_episode", self.check_result()["failed_checks"])

    def test_nonfinite_action_and_state_rejected(self):
        with h5py.File(self.dataset, "a") as h:
            h["data/demo_0/actions"][0, 0] = np.nan
            h["data/demo_0/states/joints"][0, 0] = np.inf
        self.assertEqual(
            set(self.check_result()["failed_checks"]),
            {"actions", "finite_native_states"},
        )

    def test_interrupted_worker_rejected(self):
        record.snapshot(
            self.root / "observations/worker-exit.json",
            {
                "run_id": "run-one",
                "returncode": 0,
                "interrupted": True,
                "shutdown_signals": ["SIGINT"],
            },
        )
        self.assertIn("no_forced_shutdown", self.check_result()["failed_checks"])

    def test_missing_export_receipt_rejected(self):
        (self.root / "observations/exported-episode-1.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.check_result()


class OwnershipTests(unittest.TestCase):
    def test_busy_default_port_selects_another_without_taking_over(self):
        with record.socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            port = occupied.getsockname()[1]
            self.assertNotEqual(record.service_port(port, explicit=False), port)
            with self.assertRaisesRegex(
                RuntimeError, "existing services were left unchanged"
            ):
                record.service_port(port, explicit=True)

    def test_long_dataset_path_does_not_extend_cloudxr_socket_path(self):
        with TemporaryDirectory() as tmp:
            parent = Path(tmp) / ("nested-" * 20)
            parent.mkdir()
            args = SimpleNamespace(
                dataset_file=parent / "episode.hdf5",
                capture_root=Path(tmp),
                startup_timeout=1,
                session_timeout=2,
            )
            r = record.Recording(args)
            runtime = r.cloudxr
            self.assertLess(len(str(runtime)), 40)
            (runtime / "retained.log").write_text("native log")
            r.cleanup()
            self.assertFalse(runtime.exists())
            self.assertEqual((r.run / "cloudxr/retained.log").read_text(), "native log")
            self.assertEqual(r.result["cleanup_errors"], [])

    def test_process_cleanup_failure_does_not_skip_certificate_removal(self):
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                dataset_file=Path(tmp) / "one.hdf5",
                capture_root=Path(tmp),
                startup_timeout=1,
                session_timeout=2,
            )
            r = record.Recording(args)
            r.trusted = True
            r.processes = {"browser": Mock(pid=12345)}
            r.processes["browser"].poll.return_value = None
            with (
                patch.object(
                    record.os, "killpg", side_effect=PermissionError("cannot signal")
                ),
                patch.object(record.subprocess, "call", return_value=0) as call,
            ):
                r.cleanup()
            call.assert_called_once()
            self.assertTrue(r.result["certificate_trust_removed"])
            self.assertEqual(r.result["status"], "FAIL")

    def test_cleanup_only_signals_owned_processes_and_removes_own_cert(self):
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                dataset_file=Path(tmp) / "one.hdf5",
                capture_root=Path(tmp),
                startup_timeout=1,
                session_timeout=2,
            )
            r = record.Recording(args)
            r.trusted = True
            r.processes = {"browser": Mock(pid=12345)}
            r.processes["browser"].poll.side_effect = [None, 0]
            with (
                patch.object(record.os, "killpg") as kill,
                patch.object(record.subprocess, "call", return_value=0) as call,
            ):
                r.cleanup()
            kill.assert_called_once_with(12345, record.signal.SIGTERM)
            self.assertIn(r.nickname, call.call_args.args[0])
            self.assertEqual(r.result["cleanup_errors"], [])
