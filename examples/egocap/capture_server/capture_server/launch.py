# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Launch composition: the ONE place that selects mock vs real
acquisition dependencies: ``ServerConfig.mock`` selects them once, here --
adapters themselves do not branch on mock/real, test mock classes or
silently fall back to generated values. Real setup never falls back to the
mock, and each side's SDK imports happen only on its own
path: the synthetic tracking module is imported inside :func:`_tracking_adapter`,
so real setup never loads it, and a fully synthetic setup never loads a hardware SDK.

Everything downstream of :func:`build_source_factory` -- the
:class:`~capture_server.acquisition.acquisition.Acquisition` it returns,
the concrete adapters it composes, and all of ``server.py`` -- is
mode-agnostic; this module is the only one that imports
:mod:`capture_server.mock.synthetic_tracking`.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable

from . import mcal_catalog
from . import protocol as p
from .acquisition import Acquisition, IsaacCaptureAdapter, TrackingSelection
from .server import ServerConfig

if TYPE_CHECKING:
    from .replay.episode import Episode

__all__ = [
    "build_mock_source_factory",
    "build_real_source_factory",
    "build_replay_source_factory",
    "build_source_factory",
]

SourceFactory = Callable[[p.BeginRequest], Acquisition]


def _group_selected(begin: p.BeginRequest, source_type: p.SourceType) -> bool:
    return source_type in begin.tracking.sources


def _calibration_path(name: str | None, directory: Path | None, *, real_hardware: bool = False) -> str | None:
    """The host path of a selected MCAL file; the name itself where no folder exists to resolve it.

    The server has already checked the name against the folder before this runs. Without a folder (the mock
    and replay setups, which never reach real hardware) the name is kept as an inert marker; real hardware
    refuses it, because the plugin would throw on a relative path and both hands would be lost.
    """
    if name is None:
        return None
    if directory is None:
        if real_hardware:
            raise ValueError(f"calibration file {name!r} was selected but no calibration directory is configured")
        return name
    return str(mcal_catalog.resolve(directory, name))


def _restrict(selection: TrackingSelection, devices: frozenset[str]) -> TrackingSelection | None:
    """*selection* cut to the groups of *devices*, or None when nothing of theirs is requested.

    The hand groups belong to Manus when its plugin is requested, otherwise to Pico's headset hand tracking.
    """
    pico, manus = "pico" in devices, "manus" in devices
    hands = manus if selection.manus_enabled else pico
    kept = replace(
        selection,
        head=selection.head and pico,
        controller_left=selection.controller_left and pico,
        controller_right=selection.controller_right and pico,
        hand_left=selection.hand_left and hands,
        hand_right=selection.hand_right and hands,
        manus_enabled=selection.manus_enabled and manus,
        manus_sensors=selection.manus_sensors and manus,
    )
    wanted = (kept.head, kept.controller_left, kept.controller_right, kept.hand_left, kept.hand_right)
    return kept if any(wanted) or kept.manus_enabled else None


def _groups(selection: TrackingSelection | None) -> frozenset[p.SourceType]:
    """The output groups a selection serves."""
    if selection is None:
        return frozenset()
    return frozenset(
        source
        for source, served in (
            (p.SourceType.HEAD, selection.head),
            (p.SourceType.CONTROLLERS, selection.controller_left or selection.controller_right),
            (p.SourceType.HANDS, selection.hand_left or selection.hand_right),
        )
        if served
    )


def _tracking_adapter(
    begin: p.BeginRequest,
    *,
    sdk: ModuleType | None = None,
    session_factory: Callable[[Any], Any] | None = None,
    calibration_dir: Path | None = None,
    synthetic_devices: frozenset[str] = frozenset(),
    load_sdk: Callable[[], ModuleType] | None = None,
    replay: bool = False,
) -> IsaacCaptureAdapter | None:
    """The IsaacCapture adapter for the requested tracking outputs, or None when none are requested.

    The request is split once between the synthetic devices of ``synthetic_devices`` (served in-process) and the
    real session, which exists, and loads the SDK through ``load_sdk``, only when a real device is requested.
    Replay and tests pass ``sdk`` and ``session_factory`` directly. server.py's Begin validation rejects
    ``tracking.sources=[]`` combined with any enabled plugin before a factory is called, so tracking can be gated
    on ``sources`` alone.
    """
    if not begin.tracking.sources:
        return None
    manus_plugin_request = next(
        (plugin for plugin in begin.plugins if plugin.plugin == p.PluginType.MANUS and plugin.enabled), None
    )
    real_manus = "manus" not in synthetic_devices

    def calibration(attribute: str) -> str | None:
        name = getattr(manus_plugin_request, attribute) if manus_plugin_request is not None else None
        # Glove calibration files are the real plugin's arguments; a synthetic glove takes the name as given.
        return _calibration_path(name, calibration_dir, real_hardware=load_sdk is not None and real_manus)

    selection = TrackingSelection(
        head=_group_selected(begin, p.SourceType.HEAD),
        controller_left=_group_selected(begin, p.SourceType.CONTROLLERS),
        controller_right=_group_selected(begin, p.SourceType.CONTROLLERS),
        hand_left=_group_selected(begin, p.SourceType.HANDS),
        hand_right=_group_selected(begin, p.SourceType.HANDS),
        manus_enabled=manus_plugin_request is not None,
        manus_required=manus_plugin_request.required if manus_plugin_request is not None else False,
        manus_sensors=manus_plugin_request is not None and p.ManusDataset.SENSORS in manus_plugin_request.datasets,
        manus_left_calibration=calibration("left_calibration"),
        manus_right_calibration=calibration("right_calibration"),
    )
    live_devices = frozenset({"pico", "manus"}) - synthetic_devices
    real = _restrict(selection, live_devices) if synthetic_devices else selection
    synthetic_selection = _restrict(selection, synthetic_devices) if synthetic_devices else None
    synthetic = None
    if synthetic_selection is not None:
        from .mock.synthetic_tracking import SyntheticTracking

        synthetic = SyntheticTracking(synthetic_devices, synthetic_selection)
    if real is not None and sdk is None and load_sdk is not None:
        sdk = load_sdk()
        session_factory = sdk.TeleopSession
    return IsaacCaptureAdapter(
        sdk=sdk,
        session_factory=session_factory,
        selection=real,
        rate_hz=begin.tracking.rate_hz,
        synthetic=synthetic,
        mock_sources=frozenset(begin.tracking.sources) if replay else _groups(synthetic_selection),
    )


def _live_source_factory(config: ServerConfig, synthetic_devices: frozenset[str], *, mock: bool) -> SourceFactory:
    """The source factory of a live session: tracking devices in ``synthetic_devices`` are synthetic and every
    other input is real. The SDK is resolved when a request first needs a real device, so a fully synthetic
    session needs none."""
    from .acquisition.isaac_sdk import load_isaac_capture

    def source_factory(begin: p.BeginRequest) -> Acquisition:
        """Build this session's acquisition: tracking only if requested."""
        tracking = _tracking_adapter(
            begin,
            load_sdk=load_isaac_capture,
            calibration_dir=config.manus_calibration_dir,
            synthetic_devices=synthetic_devices,
        )
        return Acquisition(tracking=tracking)

    # Lets CaptureServer reject a launch-built factory that disagrees with ServerConfig.mock;
    # untagged custom factories are not checked.
    source_factory.mock = mock  # type: ignore[attr-defined]
    return source_factory


def build_mock_source_factory(config: ServerConfig) -> SourceFactory:
    """The factory for a MOCK session: the devices in ``config.mock_tracking`` are synthetic, every other input
    stays real."""
    return _live_source_factory(config, frozenset(config.mock_tracking), mock=True)


def build_real_source_factory(config: ServerConfig) -> SourceFactory:
    """The real-acquisition source factory: nothing is ever synthesized."""
    return _live_source_factory(config, frozenset(), mock=False)


def build_replay_source_factory(episode: Episode) -> SourceFactory:
    """The replay source factory: recorded tracking rows from *episode*, through the same tracking adapter
    the synthetic and real sources use.

    Every session gets one new playback timeline. Recorded video is not replayed: cameras reach the PC
    through LiveKit, so this server carries tracking only.
    """
    # Imported here, like the synthetic source, so choosing mock or real acquisition never loads replay.
    from .replay import replay_isaac_capture
    from .replay.playback import PlaybackClock

    def source_factory(begin: p.BeginRequest) -> Acquisition:
        """Build this session's replay acquisition on one new timeline."""
        playback = PlaybackClock(episode.period)
        tracking = _tracking_adapter(
            begin,
            sdk=replay_isaac_capture,
            session_factory=partial(replay_isaac_capture.TeleopSession, episode=episode, playback=playback),
            replay=True,
        )
        return Acquisition(tracking=tracking)

    # Replay is recorded data, not live hardware: it is served under ServerConfig.replay=True and reported as
    # CaptureMode.MOCK, so the server's mock/real consistency check treats it as a mock-side factory.
    source_factory.mock = True  # type: ignore[attr-defined]
    return source_factory


def build_source_factory(config: ServerConfig) -> SourceFactory:
    """Select the acquisition implementation once: real unless ``config`` names a synthetic input."""
    if not config.mock:
        return build_real_source_factory(config)
    return build_mock_source_factory(config)
