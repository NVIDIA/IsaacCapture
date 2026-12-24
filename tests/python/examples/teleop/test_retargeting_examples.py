# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise example entry points with simulated input and native session boundaries."""

import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from repo_paths import repo_root


EXAMPLES = [
    ("gripper_retargeting_example_simple", None),
    ("se3_retargeting_example", "1"),
    ("se3_retargeting_example", "2"),
    ("se3_retargeting_example", "3"),
    ("se3_retargeting_example", "4"),
]


@pytest.fixture
def module(monkeypatch):
    def install(name, **attributes):
        result = ModuleType(name)
        result.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    return install


def _load_example(name, monkeypatch):
    # python/ is the namespace root, so the relative `._example_loop` import resolves.
    namespace_root = repo_root() / "examples" / "teleop" / "python"
    monkeypatch.syspath_prepend(str(namespace_root))
    package = namespace_root / "isaaccapture_examples" / "teleop"
    spec = importlib.util.spec_from_file_location(
        f"isaaccapture_examples.teleop.{name}", package / f"{name}.py"
    )
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


@pytest.fixture(
    params=EXAMPLES,
    ids=["gripper", "hand-abs", "controller-abs", "hand-rel", "controller-rel"],
)
def example(request, monkeypatch, tmp_path, module):
    name, choice = request.param
    state = SimpleNamespace(
        steps=0,
        now=0.0,
        wall_time=1000.0,
        events=[],
        stop_after=25,
        step_error=None,
        cleanup_error=None,
        launcher_cleanup_error=None,
        adjust_wallclock=False,
    )

    class Session:
        def __init__(self, config):
            self.frame_count = 0

        def __enter__(self):
            state.events.append("session-enter")
            return self

        def __exit__(self, *args):
            state.events.append("session-exit")
            if state.cleanup_error:
                raise state.cleanup_error

        def step(self):
            state.steps += 1
            self.frame_count += 1
            if state.steps == state.stop_after:
                raise state.step_error or KeyboardInterrupt()
            return {
                "gripper_command": [1.0],
                "ee_pose": [np.array([0, 0, 0, 0, 0, 0, 1])],
                "ee_delta": [np.zeros(6)],
            }

        def get_elapsed_time(self):
            return state.now

    class Launcher:
        @staticmethod
        def add_launcher_arguments(parser):
            pass

        @staticmethod
        def launch_context(args):
            return Launcher()

        def __enter__(self):
            state.events.append("launcher-enter")
            return self

        def __exit__(self, *args):
            state.events.append("launcher-exit")
            if state.launcher_cleanup_error:
                raise state.launcher_cleanup_error

    root = module("isaaccapture")
    root.__path__ = []
    root.deviceio = module(
        "isaaccapture.deviceio", HandTracker=MagicMock(), ControllerTracker=MagicMock()
    )
    module("isaaccapture.cloudxr", CloudXRLauncher=Launcher)
    module(
        "isaaccapture.retargeters",
        GripperRetargeter=MagicMock(),
        GripperRetargeterConfig=SimpleNamespace,
        Se3AbsRetargeter=MagicMock(),
        Se3RelRetargeter=MagicMock(),
        Se3RetargeterConfig=SimpleNamespace,
    )
    module(
        "isaaccapture.teleop_session_manager",
        TeleopSession=Session,
        TeleopSessionConfig=SimpleNamespace,
        PluginConfig=SimpleNamespace,
        create_standard_inputs=lambda trackers: {
            "hands": MagicMock(),
            "controllers": MagicMock(),
        },
    )
    module("isaaccapture.retargeting_engine").__path__ = []
    module(
        "isaaccapture.retargeting_engine.deviceio_source_nodes",
        HandsSource=MagicMock(),
        ControllersSource=MagicMock(),
    )
    loaded = _load_example(name, monkeypatch)
    monkeypatch.setattr(
        loaded, "PLUGIN_ROOT_DIR", tmp_path / "no-plugins", raising=False
    )
    monkeypatch.setattr("builtins.input", lambda prompt: choice)

    def sleep(_):
        state.now += 1.0
        # Wall clock corrections must not change a requested duration.
        state.wall_time += -100.0 if state.adjust_wallclock else 1.0

    clock = SimpleNamespace(
        monotonic=lambda: state.now, time=lambda: state.wall_time, sleep=sleep
    )
    if hasattr(loaded, "time"):
        monkeypatch.setattr(loaded, "time", clock)
    example_loop = sys.modules.get("isaaccapture_examples.teleop._example_loop")
    if example_loop is not None:
        monkeypatch.setattr(example_loop, "time", clock)

    def run(*args):
        monkeypatch.setattr(sys, "argv", [f"{name}.py", *args])
        return loaded.main()

    return state, run


def test_default_runs_until_interrupted_and_closes_in_order(example, capsys):
    state, run = example
    assert run() == 0
    assert state.steps == 25  # Continue beyond the old 20-second cutoff.
    assert state.events == [
        "launcher-enter",
        "session-enter",
        "session-exit",
        "launcher-exit",
    ]
    output = capsys.readouterr().out
    assert "Ctrl+C" in output
    assert "Stop requested" in output
    assert "Session closed." in output


def test_duration_uses_monotonic_time_and_reports_completion(example, capsys):
    state, run = example
    state.adjust_wallclock = True
    assert run("--duration", "3") == 0
    assert state.steps == 3
    assert state.events[-2:] == ["session-exit", "launcher-exit"]
    output = capsys.readouterr().out
    assert "Duration reached" in output
    assert "Session closed." in output


def test_zero_duration_runs_until_interrupted(example):
    state, run = example
    assert run("--duration", "0") == 0
    assert state.steps == state.stop_after


def test_stream_failure_is_not_reported_as_success(example, capsys):
    state, run = example
    state.stop_after = 2
    state.step_error = RuntimeError("stream connection lost")
    with pytest.raises(RuntimeError, match="stream connection lost"):
        run()
    assert state.events[-2:] == ["session-exit", "launcher-exit"]
    assert "Session closed." not in capsys.readouterr().out


@pytest.mark.parametrize("boundary", ["session", "launcher"])
def test_cleanup_failure_is_not_reported_as_success(example, capsys, boundary):
    state, run = example
    error = RuntimeError("teardown failed")
    if boundary == "session":
        state.cleanup_error = error
    else:
        state.launcher_cleanup_error = error
    with pytest.raises(RuntimeError, match="teardown failed"):
        run("--duration", "1")
    assert state.events[-2:] == ["session-exit", "launcher-exit"]
    assert "Session closed." not in capsys.readouterr().out


@pytest.mark.parametrize("duration", ["-1", "nan", "inf", "-inf"])
def test_invalid_duration_fails_before_starting_runtime(example, duration):
    state, run = example
    with pytest.raises(SystemExit) as error:
        run(f"--duration={duration}")
    assert error.value.code == 2
    assert state.events == []


@pytest.fixture
def umi_printer(module, monkeypatch, tmp_path):
    module("isaaccapture").__path__ = []
    module("isaaccapture.cloudxr", CloudXRLauncher=MagicMock())
    module("isaaccapture.retargeting_engine").__path__ = []
    module(
        "isaaccapture.retargeting_engine.deviceio_source_nodes",
        JointStateSource=MagicMock(RAW="raw"),
    )
    module(
        "isaaccapture.teleop_session_manager",
        BUNDLED_PLUGINS_DIR=tmp_path,
        DeviceState=SimpleNamespace(
            CONNECTED=SimpleNamespace(value="connected"),
            DEGRADED=SimpleNamespace(value="degraded"),
        ),
        StatusReason=SimpleNamespace(
            DEVICE_ERROR=SimpleNamespace(value="device_error")
        ),
        PluginConfig=SimpleNamespace,
        TeleopSessionConfig=SimpleNamespace,
        TeleopSession=MagicMock(),
    )
    return _load_example("umi_gripper_printer_example", monkeypatch)


def test_umi_printer_rejects_serial_override(umi_printer, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["printer", "--config=calibration.yaml", "--gripper-serial=SN42"]
    )
    with pytest.raises(SystemExit) as error:
        umi_printer.main()
    assert error.value.code == 2
    assert "unrecognized arguments: --gripper-serial=SN42" in capsys.readouterr().err


def test_umi_printer_launch_and_refresh(umi_printer, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    calibration = tmp_path / "calibration.yaml"
    calibration.touch()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "printer",
            "--config",
            calibration.name,
            "--collection-id=left",
            "--port=/dev/ttyUSB1",
        ],
    )
    sample = SimpleNamespace(
        device_id="umi-SN42",
        joints=[
            SimpleNamespace(name="other", position=0.9, valid=True),
            SimpleNamespace(name="gripper", position=0.0325, valid=True),
        ],
    )
    session = umi_printer.TeleopSession.return_value.__enter__.return_value
    session.step.side_effect = [{"raw": [sample]}] * 3 + [KeyboardInterrupt()]
    session.get_device_status.return_value.status = umi_printer.DeviceState.CONNECTED
    session.get_elapsed_time.side_effect = [2.0, 2.01, 2.11]
    monkeypatch.setattr("isaaccapture_examples.teleop._example_loop.time", MagicMock())
    assert umi_printer.main() == 0
    config = umi_printer.TeleopSession.call_args.args[0]
    (plugin,) = config.plugins
    assert plugin.plugin_name == "umi_gripper"
    assert plugin.plugin_root_id == "left"
    assert plugin.search_paths == [tmp_path] and plugin.required
    assert set(plugin.plugin_args) == {
        f"--config={calibration}",
        "--collection-id=left",
        "--port=/dev/ttyUSB1",
    }
    umi_printer.JointStateSource.assert_called_once_with(
        name="umi_gripper",
        collection_id="left",
        joint_names=["gripper"],
        include_raw=True,
    )
    assert config.pipeline is umi_printer.JointStateSource.return_value
    session.get_device_status.assert_called_with("left/gripper")
    output = capsys.readouterr().out
    assert "[  2.0s]" in output and "[  2.1s]" in output
    assert output.count("device_id=umi-SN42 gap=32.50 mm valid=true") == 2
    assert "Stop requested" in output


def test_umi_printer_suppresses_unusable_gaps(umi_printer):
    connected = SimpleNamespace(status=umi_printer.DeviceState.CONNECTED)
    joint = SimpleNamespace(name="gripper", position=0.025, valid=False)
    sample = SimpleNamespace(device_id="SN42", joints=[joint])

    def check(data, status, reason):
        line = umi_printer._format_reading(1.0, data, status)
        assert "gap=-- valid=false" in line and reason in line

    check(None, connected, "no sample")
    check(SimpleNamespace(device_id="SN42", joints=[]), connected, "missing")
    check(sample, connected, "invalid")
    joint.valid = True
    joint.position = 0.0
    assert "gap=0.00 mm valid=true" in umi_printer._format_reading(1, sample, connected)
    check(sample, None, "no device status")
    for state, reason in [
        ("unknown", "stale_report"),
        ("disconnected", "no_hardware_signal"),
        ("degraded", "no_current_data"),
        ("degraded", "calibration_failed"),
        ("failed", "device_error"),
    ]:
        device = SimpleNamespace(
            status=SimpleNamespace(value=state), reason=SimpleNamespace(value=reason)
        )
        check(sample, device, f"{state}: {reason}")


def test_umi_printer_shows_only_valid_degraded_readings(umi_printer):
    device = SimpleNamespace(
        status=umi_printer.DeviceState.DEGRADED,
        reason=umi_printer.StatusReason.DEVICE_ERROR,
    )
    joint = SimpleNamespace(name="gripper", position=0.025, valid=True)
    sample = SimpleNamespace(device_id="SN42", joints=[joint])
    line = umi_printer._format_reading(1, sample, device)
    assert "gap=25.00 mm valid=true (degraded: device_error)" in line

    # The plugin retains the same position when a subsequent reading is invalid.
    joint.valid = False
    line = umi_printer._format_reading(1, sample, device)
    assert "gap=-- valid=false (degraded: device_error)" in line
