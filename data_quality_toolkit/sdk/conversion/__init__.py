# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EgoCap episode to LeRobot v2.1 conversion, and the joint evidence the joint quality gate scores."""

from __future__ import annotations

from pathlib import Path

from .artifact import JointArtifacts, build_artifacts
from .writer import ConversionResult, write_dataset

__all__ = ["ConversionResult", "JointArtifacts", "build_artifacts", "convert_episode_to_lerobot"]


def convert_episode_to_lerobot(
    episode: str | Path,
    *,
    output_dir: str | Path,
    robot_profile: str | Path,
    solver: str = "dls",
    fps: int = 30,
) -> ConversionResult:
    """Convert one finalized episode to a LeRobot v2.1 dataset and return where it was published.

    Raises ``EvidenceUnavailable`` for missing source evidence (a stream, a calibration, a solver dependency) and
    ``ValidationError`` for invalid arguments or an existing ``output_dir``. Solver dependencies are loaded lazily.
    """
    artifacts = build_artifacts(episode, robot_profile, solver)
    return write_dataset(artifacts, output_dir, fps=fps)
