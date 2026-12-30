# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tactile_metadata_editor.sdk import Receiver, _configure_openxr, live


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"HOME": str(home)}, clear=True))
        self.run_dir = home / ".cloudxr" / "run"
        self.run_dir.mkdir(parents=True)
        self.env_file = self.run_dir / "cloudxr.env"

    def test_receiver_adopts_the_running_service_without_launching_one(self):
        manifest = self.run_dir.parent / "runtime with spaces.json"
        self.env_file.write_text(
            f"export NV_CXR_RUNTIME_DIR='{self.run_dir}'\nexport XR_RUNTIME_JSON='{manifest}'\n"
        )
        with (
            patch("isaaccapture.cloudxr.runtime.is_runtime_live", return_value=True),
            patch(
                "isaaccapture.cloudxr.launcher.CloudXRLauncher.__init__",
                return_value=None,
            ) as launch,
            patch(
                "isaaccapture.oxr.OpenXRSession", side_effect=RuntimeError("stop")
            ) as session,
        ):
            live(Mock(), {"collection": "tactile", "side": "right"})
        launch.assert_not_called()
        session.assert_called_once()
        self.assertEqual(os.environ["XR_RUNTIME_JSON"], str(manifest))
        self.assertEqual(os.environ["NV_CXR_RUNTIME_DIR"], str(self.run_dir))

    def test_missing_service_reports_failure_without_starting_one(self):
        os.environ["CXR_INSTALL_DIR"] = str(self.run_dir / "custom")
        connection = Mock()
        with patch(
            "isaaccapture.cloudxr.launcher.CloudXRLauncher.__init__", return_value=None
        ) as launch:
            live(connection, {})
        launch.assert_not_called()
        status = json.loads(connection.send_bytes.call_args.args[0])["status"]
        self.assertIn("No CloudXR service", status)
        self.assertIn(str(self.run_dir / "custom" / "run"), status)
        self.assertFalse((self.run_dir / "custom").exists())

    def test_reject_incomplete_or_mismatched_service_environment(self):
        os.environ["NV_CXR_RUNTIME_DIR"] = str(self.run_dir)
        with patch("isaaccapture.cloudxr.runtime.is_runtime_live", return_value=True):
            for data in (
                "",
                "export XR_RUNTIME_JSON=x",
                "export NV_CXR_RUNTIME_DIR=other\nexport XR_RUNTIME_JSON=x",
            ):
                with self.subTest(data=data):
                    self.env_file.write_text(data)
                    with self.assertRaises(RuntimeError):
                        _configure_openxr()
                    self.assertNotIn("XR_RUNTIME_JSON", os.environ)

    def test_explicit_openxr_configuration_takes_precedence(self):
        for config in (
            {"XR_RUNTIME_JSON": "selected.json", "NV_CXR_RUNTIME_DIR": "selected"},
            {"ISAAC_TELEOP_DISABLE_CXR_ENV_CHECKS": "1"},
        ):
            with (
                self.subTest(config=config),
                patch.dict(os.environ, config, clear=True),
            ):
                _configure_openxr()
                self.assertEqual(dict(os.environ), config)


class ReceiverTests(unittest.TestCase):
    def test_receiver_is_inactive_until_the_first_frame(self):
        context = Mock()
        context.Pipe.return_value = Mock(), Mock()
        with (
            patch(
                "tactile_metadata_editor.sdk.multiprocessing.get_context",
                return_value=context,
            ),
            patch("tactile_metadata_editor.sdk.threading.Thread"),
        ):
            receiver = Receiver({})

        self.assertFalse(receiver.active)
        self.assertEqual(receiver.status, "Connecting")

        def receive(_):
            if not receiver.latest:
                return b'{"frame": {"hand": null}}'
            self.assertTrue(receiver.active)
            self.assertEqual(receiver.status, "Live")
            raise EOFError

        receiver.connection.recv_bytes.side_effect = receive
        receiver._receive()
        self.assertEqual(receiver.latest, {"hand": None})
        self.assertFalse(receiver.active)

    def test_pipe_close_preserves_child_errors(self):
        for messages, expected in (
            (
                [b'{"status": "ImportError: SDK unavailable"}'],
                "ImportError: SDK unavailable",
            ),
            ([b'{"frame": {}}'], "Disconnected"),
            ([], "Disconnected"),
        ):
            with self.subTest(messages=messages):
                receiver = Receiver.__new__(Receiver)
                receiver.status, receiver.active = "Connecting", True
                receiver.connection = Mock()
                receiver.connection.recv_bytes.side_effect = [*messages, EOFError()]

                receiver._receive()

                self.assertEqual(receiver.status, expected)
                self.assertFalse(receiver.active)


if __name__ == "__main__":
    unittest.main()
