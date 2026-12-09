# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A tiny synthetic robot, robot profile and native episode for the joint quality tests.

The robot has, per side, seven revolute arm joints (links of 0.1 m along X, alternating axes) and twenty-two
revolute hand joints hanging off the tool link. With identity calibration the wrist target of a row is the
recorded controller pose re-expressed in forward-left-up axes, so ``write_world`` can record controllers whose
targets are exactly the forward kinematics of a chosen joint trajectory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr
from data_quality_toolkit.sdk.conversion.kinematics import forward

SIDES = ("left", "right")
FPS = 30.0
ARM_AXES = ("0 0 1", "0 1 0", "1 0 0", "0 1 0", "0 0 1", "0 1 0", "1 0 0")
NEUTRAL_ARM = (0.0, 0.3, 0.0, 0.6, 0.0, 0.3, 0.0)
#: OpenXR -> forward-left-up axes; written out here so the helper does not import the code under test.
C = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def arm_names(side: str) -> list[str]:
    """The seven arm joint names of a side."""
    return [f"{side}_arm_{i}" for i in range(7)]


SHARPA_JOINTS = (
    "thumb_CMC_FE thumb_CMC_AA thumb_MCP_FE thumb_MCP_AA thumb_IP "
    "index_MCP_FE index_MCP_AA index_PIP index_DIP middle_MCP_FE middle_MCP_AA middle_PIP middle_DIP "
    "ring_MCP_FE ring_MCP_AA ring_PIP ring_DIP pinky_CMC pinky_MCP_FE pinky_MCP_AA pinky_PIP pinky_DIP"
).split()
#: Set by a test that needs the world's hand joints to carry the public Sharpa names.
USE_SHARPA_NAMES = False


def hand_names(side: str) -> list[str]:
    """The twenty-two hand joint names of a side."""
    if USE_SHARPA_NAMES:
        return [f"{side}_{name}" for name in SHARPA_JOINTS]
    return [f"{side}_hand_{i}" for i in range(22)]


def urdf_text(arm_upper: float = 2.5) -> str:
    """The URDF of the two-armed robot as text."""
    out = ['<robot name="tiny"><link name="base"/>']
    for side, y in (("left", 0.2), ("right", -0.2)):
        parent = "base"
        for i, name in enumerate(arm_names(side)):
            xyz = f"0 {y} 0" if i == 0 else "0.1 0 0"
            child = f"{side}_link_{i}"
            out.append(
                f'<link name="{child}"/><joint name="{name}" type="revolute">'
                f'<parent link="{parent}"/><child link="{child}"/><origin xyz="{xyz}" rpy="0 0 0"/>'
                f'<axis xyz="{ARM_AXES[i]}"/><limit lower="-2.5" upper="{arm_upper}" effort="1" velocity="1"/>'
                "</joint>"
            )
            parent = child
        out.append(
            f'<link name="{side}_tool"/><joint name="{side}_tool_fixed" type="fixed">'
            f'<parent link="{parent}"/><child link="{side}_tool"/><origin xyz="0.1 0 0"/></joint>'
        )
        for name in hand_names(side):
            out.append(
                f'<link name="{name}_l"/><joint name="{name}" type="revolute"><parent link="{side}_tool"/>'
                f'<child link="{name}_l"/><origin xyz="0.01 0 0"/><axis xyz="0 0 1"/>'
                '<limit lower="-1" upper="1" effort="1" velocity="1"/></joint>'
            )
    out.append("</robot>")
    return "".join(out)


def profile_dict(**overrides) -> dict:
    """The robot profile mapping, with ``overrides`` replacing top-level keys."""
    data = {
        "id": "tiny-robot",
        "urdf": "tiny.urdf",
        "base_link": "base",
        "tool_frames": {"left": "left_tool", "right": "right_tool"},
        "arm_joints": {s: arm_names(s) for s in SIDES},
        "hand_joints": {s: hand_names(s) for s in SIDES},
        "base_from_camera": np.eye(4).tolist(),
        "neutral": {n: q for s in SIDES for n, q in zip(arm_names(s), NEUTRAL_ARM, strict=True)},
    }
    data.update(overrides)
    return data


def write_robot(directory: Path, **overrides) -> Path:
    """Write ``tiny.urdf`` and ``robot.yaml`` into ``directory``; return the YAML path."""
    import yaml

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tiny.urdf").write_text(urdf_text())
    path = directory / "robot.yaml"
    path.write_text(yaml.safe_dump(profile_dict(**overrides)))
    return path


def trajectory(n: int = 90, amplitude: float = 0.2) -> dict[str, np.ndarray]:
    """Smooth arm joint trajectories (n, 7) per side around the neutral pose."""
    t = np.arange(n) / FPS
    phase = np.arange(7) * 0.7
    out = {}
    for k, side in enumerate(SIDES):
        out[side] = np.array(NEUTRAL_ARM) + amplitude * np.sin(2 * np.pi * 0.5 * t[:, None] + phase + k)
    return out


def wrist_poses(arm: np.ndarray, side: str, urdf) -> np.ndarray:
    """Base-frame tool poses (n, 4, 4) of an arm trajectory by the model's own forward kinematics."""
    chain = urdf.chain("base", f"{side}_tool")
    names = arm_names(side)
    return np.array([forward(chain, dict(zip(names, q, strict=True))) for q in arm])


def flu_to_openxr(poses: np.ndarray) -> np.ndarray:
    """Inverse of the OpenXR to forward-left-up conjugation."""
    out = np.array(poses, copy=True)
    out[..., :3, :3] = C.T @ poses[..., :3, :3] @ C
    out[..., :3, 3] = poses[..., :3, 3] @ C
    return out


def write_calibration(
    session: Path, pose_source: str = "openxr", corr=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 0.0)
) -> None:
    """Identity calibration files in the session directory."""
    session.mkdir(parents=True, exist_ok=True)
    (session / "head_camera_extrinsics.json").write_text(
        json.dumps({"pose_source": pose_source, "T_headset_camera": np.eye(4).tolist()})
    )
    offsets: dict = {"pose_source": pose_source}
    for side in SIDES:
        offsets[side] = {
            f"hand_{side}_pico_rotation": np.eye(3).tolist(),
            f"hand_{side}_pico_translation": list(translation),
        }
        offsets[f"corr_{side}_deg"] = list(corr)
    (session / "wrist_calibration_offsets.json").write_text(json.dumps(offsets))


def open_hand() -> np.ndarray:
    """Positions (25, 3) of a flat open hand: root at the origin, fingers along +x, index on the +y side."""
    pos = np.zeros((25, 3))
    for i in range(4):
        pos[1 + i] = (0.02 + 0.02 * i, -0.04, 0.01)
    for f in range(4):
        for j in range(5):
            pos[5 + 5 * f + j] = (0.03 + 0.03 * j, 0.03 - 0.02 * f, 0.0)
    return pos


def write_world(
    session: Path,
    name: str = "ep",
    *,
    n: int = 90,
    arm: dict[str, np.ndarray] | None = None,
    drop: tuple[str, ...] = (),
    pose_source: str = "openxr",
    mutate=None,
    robot_overrides: dict | None = None,
    corr=(0.0, 0.0, 0.0),
    translation=(0.0, 0.0, 0.0),
) -> Path:
    """A session directory with calibration files, a robot profile and one native episode; return the episode.

    ``mutate(streams)`` may edit the stream arrays in place before they are written; ``drop`` omits datasets
    by ``group/name``.
    """
    from data_quality_toolkit.sdk.conversion.kinematics import Urdf

    write_robot(session, **(robot_overrides or {}))
    write_calibration(session, pose_source, corr, translation)
    urdf = Urdf.load(session / "tiny.urdf")
    arm = arm or trajectory(n)
    times = 100.0 + np.arange(n) / FPS
    streams: dict[str, np.ndarray] = {"pico_controller/head_pose_interp": np.tile(np.eye(4), (n, 1, 1))}
    for side in SIDES:
        streams[f"pico_controller/{side}_pose_interp"] = flu_to_openxr(wrist_poses(arm[side], side, urdf))
        skeleton = np.tile(np.eye(4), (n, 25, 1, 1))
        skeleton[:, :, :3, 3] = open_hand()
        streams[f"manus_glove/{side}_hand_pose_interp"] = skeleton
    if mutate is not None:
        mutate(streams)
    root = zarr.open_group(str(session / name), mode="w", zarr_format=3)
    for group in ("pico_controller", "manus_glove"):
        g = root.create_group(group)
        g.create_array("capture_time", data=times)
    for key, values in streams.items():
        if key in drop:
            continue
        group, field = key.split("/")
        root[group].create_array(field, data=np.asarray(values, dtype=np.float64))
    return session / name


def joint_settings(session: Path, **extra) -> dict:
    """The profile's ``joint_quality`` settings for a world written into ``session``."""
    return {"robot_profile": str(session / "robot.yaml"), "solver": "dls", "commands": "mapping", **extra}


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """``(session_dir, episode_path)`` of a clean synthetic world; read-only for tests."""
    session = tmp_path_factory.mktemp("joint_world")
    return session, write_world(session)


@pytest.fixture(scope="session")
def clean_artifacts_once(world):
    """The converted clean world, built once."""
    from data_quality_toolkit.sdk.conversion import build_artifacts

    session, episode = world
    return build_artifacts(episode, session / "robot.yaml")


@pytest.fixture
def clean_art(clean_artifacts_once):
    """A private copy of the clean artifacts that a test may mutate."""
    import copy

    return copy.deepcopy(clean_artifacts_once)
