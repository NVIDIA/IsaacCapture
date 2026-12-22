# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the released recorder lifecycle without a simulator dependency."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from isaaccapture_examples.synthetic_xr.franka import recorder_adapter as adapter
from isaaccapture_examples.synthetic_xr.franka import record


class RecorderAdapterTests(unittest.TestCase):
    def test_public_entrypoint_uses_selected_module_and_forwards_cli(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = (
                root
                / "source/isaaclab_teleop/isaaclab_teleop/entrypoints/record_demos.py"
            )
            source.parent.mkdir(parents=True)
            source.touch()
            cli = Mock(return_value=17)
            native = SimpleNamespace(__file__=str(source), run_record_demos_cli=cli)
            argv = [
                "--task",
                "native-task",
                "--num_demos",
                "1",
                *record.native_launch_arguments(root, 42),
            ]
            self.assertIn("physics=isaacsim_physx", argv)
            self.assertFalse(any(arg.startswith("renderer=") for arg in argv))
            self.assertIn("env.seed=42", argv)
            with patch.object(adapter.importlib, "import_module", return_value=native):
                loaded, reference, run = adapter.load_recorder(root, argv)
                self.assertIs(loaded, native)
                self.assertEqual(reference, source)
                self.assertEqual(run(), 17)
            cli.assert_called_once_with(argv)
            native.__file__ = "/another/Lab/record_demos.py"
            with patch.object(adapter.importlib, "import_module", return_value=native):
                with self.assertRaisesRegex(RuntimeError, "outside the selected"):
                    adapter.load_recorder(root, argv)

    def test_legacy_cli_keeps_original_backend_selection(self):
        with TemporaryDirectory() as tmp:
            argv = record.native_launch_arguments(Path(tmp), 7)
            self.assertEqual(argv[-1], "env.seed=7")
            self.assertFalse(
                any(arg.startswith(("physics=", "renderer=")) for arg in argv)
            )

    def test_public_loop_observes_unwrapped_native_environment_and_preserves_result(
        self,
    ):
        events = []
        env = SimpleNamespace(cfg=object())
        success, limiter, cameras, teleop = (object() for _ in range(4))
        presentation = object()

        def original(*args, **kwargs):
            events.append("native-loop")
            self.assertEqual(args, (env, success, limiter, cameras, teleop))
            self.assertEqual(kwargs, {"presentation": presentation})
            return 1

        native = SimpleNamespace(run_simulation_loop=original)
        observe = Mock(side_effect=lambda *args: events.append("observe"))
        adapter.observe_environment_creation(native, observe)
        self.assertEqual(
            native.run_simulation_loop(
                env, success, limiter, cameras, teleop, presentation=presentation
            ),
            1,
        )
        observe.assert_called_once_with(env, env.cfg)
        self.assertEqual(events, ["observe", "native-loop"])

    def test_legacy_creation_preserves_native_object_and_exception(self):
        cfg, env = object(), object()
        create = Mock(return_value=env)
        native = SimpleNamespace(create_environment=create)
        observe = Mock()
        adapter.observe_environment_creation(native, observe)
        self.assertIs(native.create_environment(cfg), env)
        create.assert_called_once_with(cfg)
        observe.assert_called_once_with(env, cfg)
        create.side_effect = RuntimeError("native creation failed")
        with self.assertRaisesRegex(RuntimeError, "native creation failed"):
            native.create_environment(cfg)
        self.assertEqual(observe.call_count, 1)
