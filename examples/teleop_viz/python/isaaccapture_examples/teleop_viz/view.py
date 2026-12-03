# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The contract between the app loop and one ``--view``."""

from dataclasses import dataclass
from typing import Any, Protocol

from isaaccapture.retargeting_engine.interface.retargeter_core_types import (
    GraphExecutable,
    RetargeterIO,
)
from isaaccapture.teleop_session_manager import PluginConfig

from .scene import Scene


@dataclass(frozen=True)
class ViewFrame:
    scene: Scene
    status: dict[str, Any]  # JSON-serialisable: plain bool, int, float, str, dict


class View(Protocol):
    """One way of looking at an input device.

    ``step`` is the only per-frame entry point: the app loop never reads
    ``result`` itself, and a view keeps its own state between calls.
    """

    name: str
    input_name: str | None  # None: a replay that reads the same channels for any input
    pipeline: GraphExecutable
    plugins: list[PluginConfig]  # empty in replay

    def step(self, result: RetargeterIO, dt: float) -> ViewFrame: ...

    def setup_gui(self, server: Any) -> None:
        """Add this view's controls to the viser server."""

    def __enter__(self) -> "View":
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None
