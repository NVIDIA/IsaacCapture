# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Launch composition: the ONE place that selects mock vs real
acquisition dependencies and binds mock-only options (scenario/seed/
faults) into them: ``ServerConfig.mock`` selects dependencies once, here --
adapters themselves do not branch on mock/real, import mock scenarios, test
mock classes or silently fall back to generated values. Real setup never
falls back to the mock, and each side's SDK imports happen only on its own
path: the mock SDK file is imported inside :func:`build_mock_source_factory`,
so real setup never loads it, and mock setup never loads a hardware SDK
or imports it.

Everything downstream of :func:`build_mock_source_factory` -- the
:class:`~capture_server.acquisition.acquisition.Acquisition` it returns,
the tracking adapter it composes, and all of ``server.py`` -- is
mode-agnostic; this module is the only one (outside the mock SDK file
itself) that imports :mod:`capture_server.mock.mock_isaac_capture`
directly, and the only one that knows what "scenario", "seed" and fault
names mean.
"""

from __future__ import annotations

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


def _tracking_adapter(
    begin: p.BeginRequest,
    *,
    sdk: ModuleType,
    session_factory: Callable[[Any], Any],
    calibration_dir: Path | None = None,
    real_hardware: bool = False,
) -> IsaacCaptureAdapter | None:
    """The IsaacCapture adapter for the requested tracking outputs, or None when none are requested.

    Shared by mock and real composition: only ``sdk`` (the source/config construction surface) and
    ``session_factory`` differ. server.py's Begin validation rejects ``tracking.sources=[]`` combined
    with any enabled plugin before a factory is called, so tracking can be gated on ``sources`` alone.
    """
    if not begin.tracking.sources:
        return None
    manus_plugin_request = next(
        (plugin for plugin in begin.plugins if plugin.plugin == p.PluginType.MANUS and plugin.enabled), None
    )
    selection = TrackingSelection(
        head=_group_selected(begin, p.SourceType.HEAD),
        controller_left=_group_selected(begin, p.SourceType.CONTROLLERS),
        controller_right=_group_selected(begin, p.SourceType.CONTROLLERS),
        hand_left=_group_selected(begin, p.SourceType.HANDS),
        hand_right=_group_selected(begin, p.SourceType.HANDS),
        manus_enabled=manus_plugin_request is not None,
        manus_required=manus_plugin_request.required if manus_plugin_request is not None else False,
        manus_sensors=manus_plugin_request is not None and p.ManusDataset.SENSORS in manus_plugin_request.datasets,
        manus_left_calibration=_calibration_path(
            manus_plugin_request.left_calibration if manus_plugin_request is not None else None,
            calibration_dir,
            real_hardware=real_hardware,
        ),
        manus_right_calibration=_calibration_path(
            manus_plugin_request.right_calibration if manus_plugin_request is not None else None,
            calibration_dir,
            real_hardware=real_hardware,
        ),
    )
    return IsaacCaptureAdapter(
        sdk=sdk, session_factory=session_factory, selection=selection, rate_hz=begin.tracking.rate_hz
    )


def build_mock_source_factory(
    *,
    scenario: str,
    seed: int,
    ic_faults: set[str] | frozenset[str] = frozenset(),
    delays: dict[str, float] | None = None,
) -> SourceFactory:
    """The default ``CaptureServer`` source factory, wired to the mock
    SDK file. ``ic_faults`` is captured here, once, from CLI/test
    configuration -- "[e]xisting documented local CLI controls may delegate
    to the mock without becoming protocol fields" -- and baked into each new
    mock session this composition builds; it is never read or stored by
    ``ServerConfig`` or the adapter."""
    # Imported here, not at module level, so choosing real acquisition never loads the mock.
    from .mock import mock_isaac_capture

    def source_factory(begin: p.BeginRequest) -> Acquisition:
        """Build this session's mock acquisition: tracking only if requested."""
        tracking = _tracking_adapter(
            begin,
            sdk=mock_isaac_capture,
            session_factory=partial(
                mock_isaac_capture.TeleopSession,
                scenario=scenario,
                seed=seed,
                faults=set(ic_faults),
                **(delays or {}),
            ),
        )
        return Acquisition(tracking=tracking)

    # Lets CaptureServer reject a launch-built factory that disagrees with ServerConfig.mock;
    # untagged custom factories are not checked.
    source_factory.mock = True  # type: ignore[attr-defined]
    return source_factory


def build_real_source_factory(config: ServerConfig) -> SourceFactory:
    """The real-acquisition source factory: IsaacCapture tracking from the installed ``isaaccapture`` package.

    The SDK is resolved when a session first asks for tracking; a resolution failure rejects that Begin with
    the reason. Nothing is ever synthesized.
    """

    def source_factory(begin: p.BeginRequest) -> Acquisition:
        """Build this session's real acquisition: tracking only if requested."""
        from .acquisition.isaac_sdk import load_isaac_capture

        sdk = load_isaac_capture() if begin.tracking.sources else None
        tracking = (
            _tracking_adapter(
                begin,
                sdk=sdk,
                session_factory=sdk.TeleopSession,
                calibration_dir=config.manus_calibration_dir,
                real_hardware=True,
            )
            if sdk
            else None
        )
        return Acquisition(tracking=tracking)

    source_factory.mock = False  # type: ignore[attr-defined]
    return source_factory


def build_replay_source_factory(episode: Episode) -> SourceFactory:
    """The replay source factory: recorded tracking rows from *episode*, through the same tracking adapter
    the mock and real sources use.

    Every session gets one new playback timeline. Recorded video is not replayed: cameras reach the PC
    through LiveKit, so this server carries tracking only.
    """
    # Imported here, like the mock SDK file, so choosing mock or real acquisition never loads replay.
    from .replay import replay_isaac_capture
    from .replay.playback import PlaybackClock

    def source_factory(begin: p.BeginRequest) -> Acquisition:
        """Build this session's replay acquisition on one new timeline."""
        playback = PlaybackClock(episode.period)
        tracking = _tracking_adapter(
            begin,
            sdk=replay_isaac_capture,
            session_factory=partial(replay_isaac_capture.TeleopSession, episode=episode, playback=playback),
        )
        return Acquisition(tracking=tracking)

    # Replay is recorded data, not live hardware: it is served under ServerConfig.mock=True and reported as
    # CaptureMode.MOCK, so the server's mock/real consistency check treats it as a mock-side factory.
    source_factory.mock = True  # type: ignore[attr-defined]
    return source_factory


def build_source_factory(
    config: ServerConfig,
    *,
    scenario: str = "demo",
    seed: int = 0,
    faults: frozenset[str] = frozenset(),
    delays: dict[str, float] | None = None,
) -> SourceFactory:
    """Select the acquisition implementation once, from ``config.mock``.

    Mock-only options (scenario/seed/faults) reach only the mock composition.
    ``ValueError`` names an unknown mock scenario.
    """
    if not config.mock:
        return build_real_source_factory(config)
    from .mock.mock_isaac_capture import SCENARIOS

    if scenario not in SCENARIOS:
        raise ValueError(f"unknown mock scenario {scenario!r}; choose one of {', '.join(SCENARIOS)}")
    return build_mock_source_factory(scenario=scenario, seed=seed, ic_faults=set(faults), delays=delays)
