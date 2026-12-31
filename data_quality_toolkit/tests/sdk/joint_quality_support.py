# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Synthetic robots, Human-1M shards and benchmark directories for the joint quality tests.

Everything here is written with numpy, pyarrow and json only, and the expected values are computed in this module
by its own transform arithmetic, never by calling the code under test's target equation.
"""

from __future__ import annotations

import asyncio
import copy
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import reader_support as rs
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.retarget import processor as processor_module
from data_quality_toolkit.sdk.retarget.processor import Retargeted
from data_quality_toolkit.sdk.retarget.robot import parse_robot
from data_quality_toolkit.sdk.retarget.tracking import Tracking

REPO = Path(__file__).resolve().parents[3]
EXAMPLE = REPO / "data_quality_toolkit" / "benchmarks" / "joint_quality"
H2_DIR = REPO / "deps" / "third_party" / "unitree_h2_plus"
SIDES = ("left", "right")
#: Dyadic so the float32 ``timestamp`` column stores every time exactly.
DT = 1.0 / 32.0
CAMERA0 = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0.30], [0, 0, 0, 1.0]])
GAP = 0.25  # larger than the example maximum_gap_s of 0.1


# --- transform arithmetic (independent of the code under test) ------------------------------------


def rot(axis: str, angle: float) -> np.ndarray:
    """A 4x4 rotation about a coordinate axis."""
    c, s = np.cos(angle), np.sin(angle)
    m = np.eye(4)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


def trans(x: float, y: float, z: float) -> np.ndarray:
    """A 4x4 pure translation."""
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def quat_xyzw(r: np.ndarray) -> np.ndarray:
    """XYZW quaternion of a 3x3 or 4x4 rotation (Shepperd's method)."""
    m = r[:3, :3]
    t = np.trace(m)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    else:
        k = int(np.argmax(np.diag(m)))
        a, b = (k + 1) % 3, (k + 2) % 3
        s = 2 * np.sqrt(1 + m[k, k] - m[a, a] - m[b, b])
        q = [0.0] * 4
        q[k], q[3] = s / 4, (m[b, a] - m[a, b]) / s
        q[a], q[b] = (m[a, k] + m[k, a]) / s, (m[b, k] + m[k, b]) / s
    return np.array(q) / np.linalg.norm(q)


def inv(m: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform."""
    return np.linalg.inv(m)


# --- a hand skeleton ------------------------------------------------------------------------------


def open_hand() -> np.ndarray:
    """21 joints in the wrist frame (x forward, y lateral, z palm normal), metres: a flat open hand."""
    pts = np.zeros((21, 3))
    thumb = [(0.03, 0.025, 0.0), (0.06, 0.04, 0.0), (0.085, 0.05, 0.0), (0.105, 0.058, 0.0)]
    pts[1:5] = thumb
    for k, (y, length) in enumerate(((0.03, 0.09), (0.01, 0.095), (-0.01, 0.09), (-0.03, 0.075))):
        for j, frac in enumerate((0.0, 0.4, 0.65, 0.85)):
            pts[5 + 4 * k + j] = (0.09 + length * frac * 0.9, y, 0.0)
    return pts


def hand_in_camera(
    camera_from_wrist: np.ndarray, local: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Stored hand fields (21x3 metres, 21x4 XYZW) of a hand whose wrist is at ``camera_from_wrist``."""
    local = open_hand() if local is None else local
    pos = camera_from_wrist[:3, :3] @ local.T + camera_from_wrist[:3, 3:4]
    rot_q = np.tile(quat_xyzw(camera_from_wrist), (21, 1))
    return pos.T, rot_q


# --- H2 trajectories ------------------------------------------------------------------------------

ARM_BASE = {
    "left": np.array([0.3, 0.3, 0.1, 0.8, 0.1, 0.1, 0.05]),
    "right": np.array([0.3, -0.3, -0.1, 0.8, -0.1, 0.1, -0.05]),
}


def arm_path(side: str, n: int, amplitude: float = 0.05, cycles: float = 0.5, step: float = 0.0) -> np.ndarray:
    """Arm joint angles (n, 7): the base pose plus a sinusoid, or a ``step`` rad alternating jitter per row."""
    t = np.arange(n) / max(n - 1, 1)
    phase = np.arange(7) * 0.6 + (0.0 if side == "left" else 1.0)
    q = ARM_BASE[side] + amplitude * np.sin(2 * np.pi * cycles * t[:, None] + phase)
    if step:
        q = q + step * (np.arange(n) % 2)[:, None] * np.array([1, 0, 0, 0, 0, 0, 0])
    return q


@dataclass
class Recording:
    """One synthetic episode: stored fields as arrays, ``None`` for a field the episode declares unavailable."""

    episode_id: str
    times: np.ndarray
    camera_position: np.ndarray
    camera_rotation: np.ndarray
    hand_pos: dict[str, np.ndarray | None]
    hand_rot: dict[str, np.ndarray | None]
    confidence: dict[str, np.ndarray | None]
    #: Rows whose hand geometry is stored as null (only legal when the field is declared unavailable).
    null_rows: dict[str, tuple[int, ...]] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.times.size


def times_at(n: int, gap_at: int | None = None, gap: float = GAP) -> np.ndarray:
    """Row times at ``DT``, with one interval of ``gap`` after row ``gap_at``."""
    dt = np.full(n - 1, DT)
    if gap_at is not None:
        dt[gap_at] = gap
    return np.concatenate([[1.0], 1.0 + np.cumsum(dt)])


def recording(
    robot_model,
    episode_id: str = "ep",
    n: int = 24,
    arms: dict[str, np.ndarray] | None = None,
    times: np.ndarray | None = None,
    data_from_tool: np.ndarray | None = None,
    placement: np.ndarray = CAMERA0,
) -> Recording:
    """A stationary camera at the world origin observing hands whose wrists sit exactly on the arms' tool poses.

    ``camera_from_wrist = inverse(placement) @ base_from_tool @ data_from_tool``; the default ``data_from_tool`` is
    the identity, matching the example benchmark's wrist convention. Any other value records a wrist that
    differs from the configured convention by that constant rigid transform.
    """
    from data_quality_toolkit.sdk.retarget.kinematics import forward

    arms = arms or {s: arm_path(s, n) for s in SIDES}
    extra = np.eye(4) if data_from_tool is None else data_from_tool
    pos, rot_q = {}, {}
    for side in SIDES:
        chain = robot_model.urdf.chain(robot_model.base_link, robot_model.tool_frames[side])
        names = robot_model.arm_joints[side]
        poses = []
        for q in arms[side]:
            tool = forward(chain, dict(zip(names, q, strict=True)))
            poses.append(hand_in_camera(inv(placement) @ tool @ extra))
        pos[side] = np.array([p for p, _ in poses])
        rot_q[side] = np.array([r for _, r in poses])
    return Recording(
        episode_id=episode_id,
        times=times if times is not None else times_at(arms["left"].shape[0]),
        camera_position=np.zeros((arms["left"].shape[0], 3)),
        camera_rotation=np.tile([0.0, 0.0, 0.0, 1.0], (arms["left"].shape[0], 1)),
        hand_pos=pos,
        hand_rot=rot_q,
        confidence={s: np.full(arms["left"].shape[0], 0.9) for s in SIDES},
    )


# --- shards ---------------------------------------------------------------------------------------

HAND = {s: f"observation.state.hand_{s}_cam" for s in SIDES}
HAND_ROT = {s: f"observation.state.hand_{s}_cam_rotation" for s in SIDES}
CONF = {s: f"{s}_hand_confidence" for s in SIDES}


def write_shard(
    path: Path, recordings: list[Recording], unavailable: dict[str, tuple[str, ...]] | None = None
) -> Path:
    """A packed Human-1M shard of ``recordings``; ``unavailable`` maps an episode id to its declared fields."""
    unavailable = unavailable or {}
    packed, start = [], 0
    for k, rec in enumerate(recordings):
        packed.append(
            rs.PackedEpisode(
                k + 1, rec.n, start, episode_id=rec.episode_id, unavailable=unavailable.get(rec.episode_id, ())
            )
        )
        start += rec.n

    def stack(get) -> list[Any]:
        return [row for rec in recordings for row in get(rec)]

    def edit(table: Any) -> Any:
        def put(table: Any, name: str, rows: list[Any]) -> Any:
            return rs.replace_column(table, name, pa.array(rows, type=table.schema.field(name).type))

        table = put(table, "timestamp", [float(t) for t in stack(lambda r: r.times)])
        table = put(table, rs.POS, stack(lambda r: r.camera_position.tolist()))
        table = put(table, rs.ROT, stack(lambda r: r.camera_rotation.tolist()))
        for side in SIDES:
            for name, get in (
                (HAND[side], lambda r, s=side: r.hand_pos[s]),
                (HAND_ROT[side], lambda r, s=side: r.hand_rot[s]),
            ):
                rows = []
                for rec in recordings:
                    data = get(rec)
                    for i in range(rec.n):
                        null = data is None or i in rec.null_rows.get(side, ())
                        rows.append(None if null else data[i].reshape(-1).tolist())
                table = put(table, name, rows)
            rows = []
            for rec in recordings:
                conf = rec.confidence[side]
                rows += [None if conf is None or np.isnan(conf[i]) else float(conf[i]) for i in range(rec.n)]
            table = put(table, CONF[side], rows)
        return table

    return rs.make_packed(path, [rs.PackedFile(0, 0, 0, start, 4)], packed, video_names=(), edit=edit)


def read_tracking_of(shard: Path, episode_id: str):
    """The tracking arrays of one episode read back through the real reader."""
    from data_quality_toolkit.sdk.readers import human1m
    from data_quality_toolkit.sdk.retarget.tracking import read_tracking

    ds = sdk.open_dataset(shard)
    ref = next(e for e in ds.episodes if e.episode_id == episode_id)
    with human1m.open_episode(ref) as episode:
        return read_tracking(episode)


# --- benchmark directories ------------------------------------------------------------------------


def stage_benchmark(root: Path, edit=None) -> Path:
    """A copy of the example benchmark with the H2 URDF staged where its gate file expects it.

    ``edit(gate_dict)`` may change the gate file before it is written. The URDF is copied here, never checked in a
    second time, so a test that changes it changes only its own copy.
    """
    bench = root / "bench"
    (bench / "gates").mkdir(parents=True, exist_ok=True)
    (bench / "robot").mkdir(exist_ok=True)
    shutil.copy(EXAMPLE / "profile.json", bench / "profile.json")
    for name in ("H2_Plus.urdf", "LICENSE"):
        shutil.copy(H2_DIR / name, bench / "robot" / name)
    gate = json.loads((EXAMPLE / "gates" / "joint_quality.json").read_text())
    if edit is not None:
        edit(gate)
    (bench / "gates" / "joint_quality.json").write_text(json.dumps(gate, indent=2))
    return bench


def example_robot():
    """The example benchmark's robot, parsed from the staged-free example gate and the repository URDF."""
    gate = json.loads((EXAMPLE / "gates" / "joint_quality.json").read_text())["preprocessing"]
    return parse_robot(
        gate["robot"],
        H2_DIR / "H2_Plus.urdf",
        gate["placement"]["base_from_camera0"],
        gate["wrist_convention"]["wrist_from_tool"],
    )


def run_gate(shard: Path, bench: Path, work: Path, episode_id: str, member: str | None = None) -> dict[str, Any]:
    """The gate (or one member) result of an episode through the public SDK."""
    dataset = sdk.open_dataset(shard, bench, work_dir=work)
    target = dataset.get_gate("joint_quality") if member is None else dataset.get_criterion(member)
    return asyncio.run(target.run(episode_id=episode_id))


# --- a fake hand backend --------------------------------------------------------------------------


class FakeHand:
    """Stands in for the Sharpa hand IK so most tests need no grounding stack.

    The commanded fingers are ``3 * (palm-local x of the middle DIP - 0.145)`` on every hand joint, so a test
    chooses the finger trajectory through the data; ``fail_rows`` makes those solves raise.
    """

    compared_names = ["index_tip"]

    def __init__(self, fail_rows: tuple[int, ...] = (), angle: float | None = None) -> None:
        self.fail_rows = fail_rows
        self.angle = angle
        self.calls = 0

    def __call__(self, landmarks: np.ndarray, side: str) -> np.ndarray:
        self.calls += 1
        if self.angle is not None:
            return np.full(22, self.angle)
        value = 3.0 * (landmarks[len(landmarks) // 2, 0] - 0.145)
        return np.full(22, np.clip(value, -0.9, 0.9))


def install_fake_hand(monkeypatch, fake: FakeHand | None = None, residual_mm: float = 1.0) -> FakeHand:
    """Replace the hand backend of the processor with ``fake``; residuals are a constant ``residual_mm``."""
    fake = fake or FakeHand()
    row = {"n": 0}

    def load_hand(robot, *scales):
        def ordered(landmarks: np.ndarray, side: str) -> np.ndarray:
            row["n"] += 1
            if row["n"] - 1 in fake.fail_rows:
                raise ValueError("hand solve failed")
            return fake(landmarks, side)

        return fake, ordered

    def residuals(hand, robot, angles, targets, side, index):
        out = np.full((angles.shape[0], 1), np.nan)
        out[targets.hand_valid[side]] = residual_mm
        return out, FakeHand.compared_names

    monkeypatch.setattr(processor_module, "load_hand", load_hand)
    monkeypatch.setattr(processor_module, "_hand_residuals", residuals)
    return fake


def no_hand_backend(monkeypatch, reason: str = "no hand stack here") -> None:
    """Make the hand backend unavailable as a missing install is: its loader raises ``EvidenceUnavailable``."""
    from data_quality_toolkit.sdk.errors import EvidenceUnavailable

    def load_hand(robot, *scales):
        raise EvidenceUnavailable(reason)

    monkeypatch.setattr(processor_module, "load_hand", load_hand)


class Rig:
    """A staged benchmark, the example robot and a work directory; each call writes its own shard."""

    def __init__(self, root: Path, edit=None) -> None:
        """The arms start each solve at ``ARM_BASE``, so the first row sits on the branch the data came from."""
        self.root = root
        self.bench = self.stage("bench", edit)
        self.work = root / "work"
        self.robot = example_robot()
        self.shards = 0

    def stage(self, name: str, edit=None) -> Path:
        """Another benchmark directory like this rig's, with ``edit(gate)`` applied on top."""

        def neutral_then_edit(gate: dict) -> None:
            robot = gate["preprocessing"]["robot"]
            robot["neutral"] = {
                name: float(angle)
                for side in SIDES
                for name, angle in zip(robot["arm_joints"][side], ARM_BASE[side], strict=True)
            }
            if edit is not None:
                edit(gate)

        return stage_benchmark(self.root / name, neutral_then_edit)

    def shard(self, recordings: list[Recording], unavailable: dict[str, tuple[str, ...]] | None = None) -> Path:
        self.shards += 1
        return write_shard(self.root / f"shard{self.shards}", recordings, unavailable)

    def gate(self, rec: Recording, unavailable: tuple[str, ...] = (), member: str | None = None) -> dict[str, Any]:
        """The gate (or one member) result of one recording; its ``unavailable`` fields must be ``None``."""
        shard = self.shard([rec], {rec.episode_id: unavailable} if unavailable else None)
        return run_gate(shard, self.bench, self.work, rec.episode_id, member)

    def recording(self, **kwargs: Any) -> Recording:
        return recording(self.robot, **kwargs)


# --- hand-built products and trackings ------------------------------------------------------------


def retargeted(
    n: int = 20,
    times: np.ndarray | None = None,
    angles: np.ndarray | None = None,
    arm_state: int = 0,
    **overrides: Any,
) -> Retargeted:
    """A prepared episode in which everything succeeded, with any array or evidence entry replaced by name."""
    times = times if times is not None else 1.0 + np.arange(n) * DT
    n = times.size
    angles = angles if angles is not None else np.zeros((n, 58))
    arrays: dict[str, np.ndarray] = {
        "times": times,
        "angles": angles,
        "joint_names": np.array([f"j{i}" for i in range(58)]),
        "lower": np.full(58, -1.0),
        "upper": np.full(58, 1.0),
    }
    for side in SIDES:
        arrays[f"{side}_wrist_fk"] = np.tile(np.eye(4), (n, 1, 1))
        arrays[f"{side}_wrist_target"] = np.tile(np.eye(4), (n, 1, 1))
        arrays[f"{side}_wrist_valid"] = np.ones(n, bool)
        arrays[f"{side}_hand_valid"] = np.ones(n, bool)
        arrays[f"{side}_arm_state"] = np.full(n, arm_state, np.int8)
        arrays[f"{side}_hand_state"] = np.zeros(n, np.int8)
        arrays[f"{side}_at_limit"] = np.zeros(n, bool)
        arrays[f"{side}_hand_residual_mm"] = np.full((n, 1), 1.0)
    evidence: dict[str, Any] = {
        "placement_available": True,
        "placement_reason": None,
        "hand_available": True,
        "hand_reason": None,
        "compared_landmarks": ["index_tip"],
        "time_basis": {"field": "timestamp", "clock": "delivered", "unit": "s"},
        "solver": {"arm": "damped_least_squares"},
    }
    for key, value in overrides.items():
        (evidence if key in evidence else arrays)[key] = value
    return Retargeted(arrays, evidence, None)


def settings(**overrides: Any) -> sdk.Profile:
    """A profile carrying the example gate's scoring settings, with ``overrides`` replacing some."""
    gate = json.loads((EXAMPLE / "gates" / "joint_quality.json").read_text())
    config = {k: v for k, v in gate.items() if k not in ("schema_version", "preprocessing", "minimum_levels")}
    config.update(overrides)
    return sdk.Profile(profile_id="t/v1", config=config)


def tracking(n: int = 3, **fields: Any) -> Tracking:
    """A hand-built ``Tracking`` of ``n`` rows: stationary camera at the origin, hands at the open-hand pose."""
    local = open_hand()
    pos, rot_q = hand_in_camera(np.eye(4), local)
    base = dict(
        times=1.0 + np.arange(n) * DT,
        camera_position=np.zeros((n, 3)),
        camera_rotation=np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)),
        hand_position={s: np.tile(pos, (n, 1, 1)) for s in SIDES},
        hand_rotation={s: np.tile(rot_q, (n, 1, 1)) for s in SIDES},
        confidence={s: np.full(n, 0.9) for s in SIDES},
    )
    base.update(fields)
    return Tracking(**base)


def edited(gate: dict, **changes: Any) -> dict:
    """A deep copy of a gate file with top-level or dotted ``preprocessing.`` keys replaced."""
    out = copy.deepcopy(gate)
    out.update(changes)
    return out
