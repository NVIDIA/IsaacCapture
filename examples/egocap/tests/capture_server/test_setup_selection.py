# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Setup-time selection of the acquisition implementation (mock vs real) from ServerConfig.mock.

Import-isolation checks run in a fresh interpreter, because what a process has already imported
is the thing under test.
"""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from capture_server import protocol as p
from capture_server.acquisition import SourceError
from capture_server.launch import build_real_source_factory, build_source_factory
from capture_server.server import CaptureServer, ServerConfig
from tests.support.fake_isaac_capture import build_mock_source_factory

SDK_MODULES = ("isaaccapture", "isaacteleop")


def _run_isolated(code: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter with ISAAC_ROOT removed, so only the code under test can read it."""
    import os

    env = {k: v for k, v in os.environ.items() if k != "ISAAC_ROOT"}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)


def _never(*_args):
    raise AssertionError("no session is begun in these tests")


def test_the_mock_is_strictly_opt_in():
    """Nothing runs synthetic data unless the caller asks for it."""
    assert ServerConfig().mock is False
    assert CaptureServer(ServerConfig(), source_factory=_never)._mode is p.CaptureMode.LIVE


BOTH = frozenset({"pico", "manus"})


@pytest.mark.parametrize(
    "config,expected",
    [
        (ServerConfig(mock_tracking=BOTH), p.CaptureMode.MOCK),
        (ServerConfig(replay=True), p.CaptureMode.MOCK),
        (ServerConfig(), p.CaptureMode.LIVE),
    ],
)
def test_reported_capture_mode_is_derived_from_the_setup_flags(config, expected):
    """The server has no separate mode setting: the capture mode always agrees with ServerConfig.mock."""
    assert CaptureServer(config, source_factory=_never)._mode is expected


def test_mock_is_derived_from_the_two_mock_inputs():
    assert ServerConfig().mock is False
    assert ServerConfig(mock_tracking=frozenset({"pico"})).mock is True
    assert ServerConfig(mock_tracking={"manus"}).mock_tracking == frozenset({"manus"})
    assert ServerConfig(replay=True).mock is True


def test_an_unknown_mock_tracking_device_is_rejected():
    with pytest.raises(ValueError, match="pico and/or manus"):
        ServerConfig(mock_tracking=frozenset({"pico", "quest"}))


def test_capture_server_no_longer_accepts_an_independent_mode():
    """A caller cannot construct a server whose reported mode disagrees with its selected implementation."""
    with pytest.raises(TypeError):
        # Intentionally wrong: `mode` is a removed kwarg; this call must fail exactly this way.
        CaptureServer(ServerConfig(), mode=p.CaptureMode.LIVE, source_factory=_never)  # type: ignore[call-arg]


def test_server_selects_its_own_implementation_from_the_setup_flags():
    """With no source_factory the server chooses the mock or real factory itself, once, at construction."""
    assert CaptureServer(ServerConfig(mock_tracking=BOTH))._mode is p.CaptureMode.MOCK
    assert CaptureServer(ServerConfig())._mode is p.CaptureMode.LIVE


def test_a_mock_factory_cannot_be_paired_with_real_setup():
    """A launch-built mock factory with a real config is rejected, so LIVE can never serve synthetic data."""
    with pytest.raises(ValueError, match="for mock acquisition but ServerConfig.mock=False"):
        CaptureServer(ServerConfig(), source_factory=build_mock_source_factory())


def test_real_is_the_default_and_mock_inputs_select_the_mock_factory():
    """Nothing selects the mock factory unless a mock input is set; each mock input does."""
    real = build_source_factory(ServerConfig())
    assert real.mock is False and callable(build_real_source_factory(ServerConfig()))
    for config in (ServerConfig(mock_tracking=BOTH), ServerConfig(replay=True)):
        assert build_source_factory(config).mock is True


async def test_fake_session_faults_reach_the_production_adapter():
    """The test-only mock factory forwards a fault to the fake session the production adapter drives."""
    begin = p.BeginRequest(tracking=p.TrackingConfig(sources=(p.SourceType.HEAD,)))
    acq = build_mock_source_factory(ic_faults=frozenset({"startup_error"}))(begin)
    try:
        with pytest.raises(SourceError):
            await acq.enter()
    finally:
        await acq.close()


def test_mock_setup_needs_no_isaac_root_and_loads_no_hardware_sdk():
    """With ISAAC_ROOT unset, building the mock factory imports neither hardware SDK."""
    result = _run_isolated(
        "import sys\n"
        "from capture_server.launch import build_source_factory\n"
        "from capture_server.server import ServerConfig\n"
        "build_source_factory(ServerConfig(mock_tracking=frozenset({'pico', 'manus'})))\n"
        f"loaded = [m for m in {SDK_MODULES!r} if m in sys.modules]\n"
        "assert not loaded, loaded\n"
        "print('OK')\n"
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr


def test_load_isaac_capture_reports_an_unimportable_installed_package_as_unavailable(monkeypatch):
    from capture_server.acquisition import isaac_sdk

    monkeypatch.setattr(isaac_sdk, "_loaded", None)
    monkeypatch.delenv("ISAAC_ROOT", raising=False)
    monkeypatch.setitem(sys.modules, "isaaccapture", None)

    with pytest.raises(isaac_sdk.IsaacCaptureUnavailable, match="install the built IsaacCapture wheel"):
        isaac_sdk.load_isaac_capture()


def test_source_checkout_root_is_this_checkout_when_run_from_the_source_tree():
    from capture_server.acquisition import isaac_sdk

    root = isaac_sdk.source_checkout_root()
    assert root is not None and (root / "examples" / "egocap").is_dir()
    assert root == Path(__file__).resolve().parents[4]


def _plugin_config_search_paths(monkeypatch, checkout):
    pytest.importorskip("isaaccapture")
    from capture_server.acquisition import isaac_sdk

    teleop = importlib.import_module("isaaccapture.teleop_session_manager")
    seen: dict = {}
    monkeypatch.setattr(isaac_sdk, "_loaded", None)
    monkeypatch.setattr(teleop, "PluginConfig", lambda **kwargs: seen.update(kwargs))
    if checkout is not False:
        monkeypatch.setattr(isaac_sdk, "source_checkout_root", lambda: checkout)
    isaac_sdk.load_isaac_capture().PluginConfig(plugin_name="manus")
    return seen["search_paths"], teleop


def test_plugin_config_default_search_paths_add_the_checkout_install_plugins(monkeypatch, tmp_path):
    paths, teleop = _plugin_config_search_paths(monkeypatch, tmp_path)
    assert paths == [teleop.BUNDLED_PLUGINS_DIR, tmp_path / "install" / "plugins"]


def test_plugin_config_default_search_paths_are_the_bundled_plugins_outside_a_checkout(monkeypatch):
    paths, teleop = _plugin_config_search_paths(monkeypatch, None)
    assert paths == [teleop.BUNDLED_PLUGINS_DIR]


def test_plugin_config_default_search_paths_use_this_checkouts_install_plugins(monkeypatch):
    paths, teleop = _plugin_config_search_paths(monkeypatch, False)
    assert paths == [teleop.BUNDLED_PLUGINS_DIR, Path(__file__).resolve().parents[4] / "install" / "plugins"]


def test_real_setup_never_loads_the_mock_sdk_files():
    """Choosing real acquisition does not import the mock SDKs, so mock data cannot be reached by accident."""
    result = _run_isolated(
        "import sys\n"
        "from capture_server.launch import build_source_factory\n"
        "from capture_server.server import ServerConfig\n"
        "build_source_factory(ServerConfig())\n"
        "loaded = [m for m in sys.modules if m.startswith('capture_server.mock')]\n"
        "assert not loaded, loaded\n"
        "print('OK')\n"
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stderr


async def test_configured_delays_reach_the_fake_session(monkeypatch):
    from tests.support import fake_isaac_capture

    seen = {}

    class RecordingSession(fake_isaac_capture.TeleopSession):
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(fake_isaac_capture, "TeleopSession", RecordingSession)
    delays = {"controller_delay_s": 0.12, "glove_delay_s": 0.05, "delay_jitter_s": 0.01}
    begin = p.BeginRequest(tracking=p.TrackingConfig(sources=(p.SourceType.HEAD,)))
    acq = build_mock_source_factory(delays=delays)(begin)
    try:
        await acq.enter()
    finally:
        await acq.close()
    assert {k: seen[k] for k in delays} == delays


# -- the request is split once between synthetic and real devices ------------------------------------------------
def _split(monkeypatch, devices, sources, *, manus=False):
    """The acquisition built for a request, and how many times the SDK was loaded."""
    from capture_server.acquisition import isaac_sdk
    from tests.support import fake_isaac_capture

    loads = []

    def load():
        loads.append(1)
        return fake_isaac_capture

    monkeypatch.setattr(isaac_sdk, "load_isaac_capture", load)
    plugins = (p.PluginRequest(plugin=p.PluginType.MANUS, enabled=True, required=False),) if manus else ()
    begin = p.BeginRequest(tracking=p.TrackingConfig(sources=sources), plugins=plugins)
    return build_source_factory(ServerConfig(mock_tracking=frozenset(devices)))(begin), loads


HEAD, HANDS = p.SourceType.HEAD, p.SourceType.HANDS


def test_all_synthetic_request_loads_no_sdk_and_is_synthetic(monkeypatch):
    acq, loads = _split(monkeypatch, BOTH, (HEAD, HANDS))
    assert loads == [] and acq.mock_sources == {HEAD, HANDS}
    assert acq.tracking._selection is None and acq.tracking._synthetic is not None


def _groups(selection):
    return (selection.head, selection.hand_left, selection.manus_enabled)


# (mocked devices, manus plugin requested) -> (real head/hands/manus, synthetic head/hands/manus, mock sources)
@pytest.mark.parametrize(
    ("mocked", "manus", "real", "synthetic", "mock_sources"),
    [
        ({"pico"}, True, (False, True, True), (True, False, False), {HEAD}),  # mock pico, real gloves
        ({"manus"}, True, (True, False, False), (False, True, True), {HANDS}),  # mock gloves, real pico
        ({"pico"}, False, None, (True, True, False), {HEAD, HANDS}),  # no glove plugin: hands are the headset's
        ({"manus"}, False, (True, True, False), None, set()),  # a mock glove the request does not use
        (set(), True, (True, True, True), None, set()),  # nothing mocked: nothing is marked
    ],
)
def test_mixed_request_loads_the_sdk_for_the_real_device_only(
    monkeypatch, mocked, manus, real, synthetic, mock_sources
):
    acq, loads = _split(monkeypatch, mocked, (HEAD, HANDS), manus=manus)
    tracking = acq.tracking
    assert loads == ([1] if real else [])
    assert (None if tracking._selection is None else _groups(tracking._selection)) == real
    assert (None if tracking._synthetic is None else _groups(tracking._synthetic.selection)) == synthetic
    assert acq.mock_sources == frozenset(mock_sources) == tracking.mock_sources


def test_a_mock_headset_marks_the_controllers_it_serves(monkeypatch):
    sources = (HEAD, p.SourceType.CONTROLLERS, HANDS)
    acq, _ = _split(monkeypatch, {"pico"}, sources, manus=True)
    assert acq.mock_sources == {HEAD, p.SourceType.CONTROLLERS}


def test_headset_only_request_with_mock_manus_stays_real(monkeypatch):
    acq, loads = _split(monkeypatch, {"manus"}, (HEAD,))
    assert loads == [1] and not acq.mock_sources and acq.tracking._synthetic is None


def test_a_configured_mock_the_request_does_not_use_leaves_the_session_real(monkeypatch):
    acq, loads = _split(monkeypatch, {"pico"}, (HANDS,), manus=True)
    assert loads == [1] and not acq.mock_sources and acq.tracking._synthetic is None


def test_a_plugin_only_real_request_beside_a_synthetic_pico(monkeypatch):
    acq, loads = _split(monkeypatch, {"pico"}, (HEAD,), manus=True)
    real = acq.tracking._selection
    assert loads == [1] and bool(acq.mock_sources)
    assert real.manus_enabled and not (real.head or real.hand_left or real.controller_left)
