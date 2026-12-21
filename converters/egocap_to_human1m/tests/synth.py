# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic native EgoCap takes (Zarr v3 + MP4 + session files) and independent readers for the output."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import zarr
from scipy.spatial.transform import Rotation

T0 = 1000.0
CAM_DT = 1.0 / 30.0
TRACK_DT = 1.0 / 60.0
HEAD_T_CAMERA = np.eye(4)
HEAD_T_CAMERA[:3, :3] = Rotation.from_euler("xyz", [0.05, -0.02, 0.03]).as_matrix()
HEAD_T_CAMERA[:3, 3] = [0.05, 0.0, 0.02]
#: Glove slots that the converter delivers (wrist, then four joints per finger).
SELECTED_SLOT = 8
METADATA_VALUES = {
    "rig_id": "rig-1",
    "collector_id": "collector-1",
    "scene_id": "scene-1",
    "scene": "Kitchen A",
    "environment": "Apartment kitchen - Household",
    "country": "US",
    "capture_privacy": "public",
    "task_diversity_id": "td-1",
}


def rigid(rotvec: Any, translation: Any) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    out[:3, 3] = translation
    return out


def head_pose(s: float) -> np.ndarray:
    return rigid([0.0, 0.0, 0.2 * s + 0.1], [0.3 * s + 0.05 * s * s, -0.2 * s, 1.5 + 0.1 * s])


def controller_pose(s: float, side: int) -> np.ndarray:
    return rigid([0.1 * side, 0.3 * s + 0.1, 0.0], [0.2 + 0.1 * s, 0.3 * side - 0.1, 1.0 + 0.05 * s])


def glove_pose(slot: int, side: int) -> np.ndarray:
    return rigid([0.05 * (slot + 1), 0.02 * side, 0.0], [0.01 * slot, 0.002 * side, 0.001])


@dataclass
class Spec:
    """What one synthetic take looks like; every field beyond the defaults introduces one defect."""

    frames: int = 12
    wrist_frames: int | None = None
    wrist_size: tuple[int, int] = (80, 60)
    head_size: tuple[int, int] = (64, 48)
    cameras: tuple[str, ...] = ("head_camera", "left_cam")
    track_phase: float = 0.0
    margin_s: float = 0.2
    track_start_frame: int = 0
    track_stop_frames: int = 0
    gap: tuple[float, float] | None = None
    drop_wrist_frame: int | tuple[int, ...] | None = None
    ref_jitter_s: float = 0.0  # reference exposure times off the nominal grid, alternating in sign
    identity_head_row: int | None = None
    partial_hand_row: int | None = None
    invalid_hand_side: str | None = None
    episode_id: str | None = "ep-0001"
    synthetic_capture: bool | None = None  # the take says whether it holds mock data
    attrs: dict[str, Any] = field(default_factory=dict)
    duplicate_ref_time: int | None = None
    backward_ref_time: int | None = None
    video_extra_frames: int = 0
    streams: tuple[str, ...] = ("pico_controller", "manus_glove")
    roles: bool = True
    extrinsics: bool = True
    intrinsics: bool = True
    t0: float = T0
    unqualified: tuple[str, ...] = ()
    continuity: str | None = None  # None: complete evidence; "missing" or "unknown"
    breaks: dict[str, list[int]] = field(default_factory=dict)
    sequence_reset: tuple[str, int] | None = None
    sequence_decrease: tuple[str, int] | None = None
    reverse_wrist_at: int | None = None
    zarr_format: int = 3
    no_mp4: tuple[str, ...] = ()
    model: Any = "pinhole"
    dist_coeffs: Any = (0.0,) * 5
    intrinsics_size: Any = None
    left_mask: int = 1
    right_mask: int = 1
    left_confidence: float = 0.9
    right_confidence: float = 0.9
    label_skip_rows: tuple[int, ...] = ()
    label_time_shift_row: int | None = None
    label_bad_value: float | None = None
    legacy_glove: bool = False
    legacy_wrist_offsets: bool = False  # wrist_calibration_offsets.json, as the historical click calibration wrote it
    legacy_extrinsics: bool = False  # the headset-to-camera transform under its historical key
    drop_arrays: tuple[tuple[str, str], ...] = ()
    static_cameras: tuple[str, ...] = ()
    session_root: bool = True
    role_map: dict[str, Any] | None = None
    invalid_samples: tuple[tuple[str, int, int, tuple[int, ...] | None], ...] = ()


def _write_video(path: Path, frames: int, size: tuple[int, int], seed: int = 0, static: bool = False) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, size)
    assert writer.isOpened()
    width, height = size
    ramp = np.linspace(0, 255, width, dtype=np.uint8)
    for i in range(frames):
        image = np.zeros((height, width, 3), np.uint8)
        image[:, :, 0] = np.roll(ramp, seed * 17)[None, :]
        image[:, :, 1] = ((0 if static else i * 9) + seed * 100) % 256
        image[:, :, 2] = np.roll(np.linspace(0, 255, height, dtype=np.uint8), seed * 23)[:, None]
        writer.write(image)
    writer.release()


def _json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data))


def camera_times(spec: Spec, camera: str) -> np.ndarray:
    ref = spec.t0 + np.arange(spec.frames) * CAM_DT + spec.ref_jitter_s * np.where(np.arange(spec.frames) % 2, 1, -1)
    if spec.duplicate_ref_time is not None:
        ref[spec.duplicate_ref_time] = ref[spec.duplicate_ref_time - 1]
    if spec.backward_ref_time is not None:
        ref[spec.backward_ref_time] = ref[spec.backward_ref_time - 1] - 0.001
    if camera == spec.cameras[0]:
        return ref
    count = spec.wrist_frames if spec.wrist_frames is not None else spec.frames
    times = spec.t0 + np.arange(count) * CAM_DT + 0.002
    if spec.drop_wrist_frame is not None:
        times = np.delete(times, spec.drop_wrist_frame)  # an index or several
    if spec.reverse_wrist_at is not None:
        k = spec.reverse_wrist_at
        times[k], times[k + 1] = times[k + 1], times[k]
    return times


def tracking_times(spec: Spec) -> np.ndarray:
    start = spec.t0 + spec.track_start_frame * CAM_DT - spec.margin_s + spec.track_phase
    stop = spec.t0 + (spec.frames - 1 - spec.track_stop_frames) * CAM_DT + spec.margin_s + spec.track_phase
    times = np.arange(start, stop + 1e-9, TRACK_DT)
    if spec.gap is not None:
        lo, hi = spec.t0 + spec.gap[0], spec.t0 + spec.gap[1]
        times = times[(times < lo) | (times > hi)]
    return times


def _put(spec: Spec, sub: Any, name: str, data: Any) -> None:
    if (sub.basename, name) not in spec.drop_arrays:
        sub.create_array(name, data=data)


def _sequence(spec: Spec, source: str, count: int) -> np.ndarray:
    seq = np.arange(count, dtype=np.int64)
    if spec.sequence_reset and spec.sequence_reset[0] == source:
        seq[spec.sequence_reset[1] :] -= spec.sequence_reset[1]
    if spec.sequence_decrease and spec.sequence_decrease[0] == source:
        seq[spec.sequence_decrease[1] :] -= 2
    return seq


def build_session(
    root: Path, spec: Spec | None = None, *, session: str = "session", episode: str = "episode_0"
) -> Path:
    """Write one take (and session files on first use); returns the take directory."""
    spec = spec or Spec()
    session_dir = root / session
    take = session_dir / episode
    take.parent.mkdir(parents=True, exist_ok=True)
    group = zarr.open_group(str(take), mode="w", zarr_format=spec.zarr_format)
    if spec.episode_id is not None:
        group.attrs["recording_episode_id"] = spec.episode_id
    if spec.synthetic_capture is not None:
        group.attrs["synthetic_capture"] = spec.synthetic_capture
    group.attrs["task_description"] = "Wipe the table"
    group.attrs["recorded_at"] = "2026-01-02T03:04:05Z"
    sources = [*spec.cameras, *spec.streams]
    group.attrs["timing"] = {
        "event_time": {name: {"qualified": True} for name in sources if name not in spec.unqualified}
    }
    for key, value in spec.attrs.items():
        group.attrs[key] = value
    for n, camera in enumerate(spec.cameras):
        sub = group.create_group(camera)
        times = camera_times(spec, camera)
        _put(spec, sub, "capture_time", times)
        _put(spec, sub, "receive_time", times + 0.001)
        _put(spec, sub, "source_sequence", _sequence(spec, camera, times.size))
        size = spec.head_size if camera == spec.cameras[0] else spec.wrist_size
        if camera not in spec.no_mp4:
            _write_video(
                take / f"{camera}.mp4",
                times.size + spec.video_extra_frames,
                size,
                seed=n,
                static=camera in spec.static_cameras,
            )
    t = tracking_times(spec)
    s = t - spec.t0
    if "pico_controller" in spec.streams:
        sub = group.create_group("pico_controller")
        _put(spec, sub, "capture_time", t)
        _put(spec, sub, "receive_time", t + 0.001)
        _put(spec, sub, "source_sequence", _sequence(spec, "pico_controller", t.size))
        poses = {
            "head_pose": np.stack([head_pose(x) for x in s]),
            "left_pose": np.stack([controller_pose(x, 0) for x in s]),
            "right_pose": np.stack([controller_pose(x, 1) for x in s]),
        }
        if spec.identity_head_row is not None:
            nearest = int(np.argmin(np.abs(t - (spec.t0 + spec.identity_head_row * CAM_DT))))
            poses["head_pose"][nearest] = np.eye(4)
        for name, value in poses.items():
            _put(spec, sub, name, value)
    if "manus_glove" in spec.streams:
        sub = group.create_group("manus_glove")
        _put(spec, sub, "capture_time", t)
        _put(spec, sub, "receive_time", t + 0.001)
        _put(spec, sub, "source_sequence", _sequence(spec, "manus_glove", t.size))
        for n, side in enumerate(("left", "right")):
            joints = np.stack([glove_pose(slot, n) for slot in range(25)])
            _put(spec, sub, f"{side}_hand_pose", np.broadcast_to(joints, (t.size, 25, 4, 4)).copy())
            valid = np.ones((t.size, 25), bool)
            if spec.invalid_hand_side == side:
                valid[:] = False
            for who, lo, hi, slots in spec.invalid_samples:
                if who == side:
                    valid[lo : hi + 1, list(range(25)) if slots is None else list(slots)] = False
            if spec.partial_hand_row is not None and side == "left":
                rows = np.abs(t - (spec.t0 + spec.partial_hand_row * CAM_DT)) < 0.05
                valid[rows, SELECTED_SLOT] = False
            if not spec.legacy_glove:
                _put(spec, sub, f"{side}_hand_joint_valid", valid)
    if spec.roles:
        _json(
            session_dir / "camera_roles.json",
            {
                "version": 1,
                "camera_roles": spec.role_map
                if spec.role_map is not None
                else {"ego": "head_camera", "wrist_left": "left_cam"},
            },
        )
    if spec.legacy_wrist_offsets:
        _json(
            session_dir / "wrist_calibration_offsets.json",
            {
                **{
                    side: {
                        f"hand_{side}_pico_rotation": np.eye(3).tolist(),
                        f"hand_{side}_pico_translation": [0.0, 0.0, 0.05],
                    }
                    for side in ("left", "right")
                },
                "corr_left_deg": [0.0, 0.0, 0.0],
                "corr_right_deg": [0.0, 0.0, 0.0],
            },
        )
    if spec.extrinsics:
        _json(
            session_dir / "head_camera_extrinsics.json",
            {("T_headset_camera" if spec.legacy_extrinsics else "T_headset_camera_openxr"): HEAD_T_CAMERA.tolist()},
        )
    if spec.intrinsics:
        for name, size in (("head_camera", spec.head_size), ("left_wrist_camera", spec.wrist_size)):
            shown = spec.intrinsics_size or size
            _json(
                session_dir / f"{name}_intrinsics.json",
                {
                    "K": [[50.0, 0, size[0] / 2], [0, 51.0, size[1] / 2], [0, 0, 1]],
                    "dist_coeffs": list(spec.dist_coeffs)
                    if isinstance(spec.dist_coeffs, (tuple, list))
                    else spec.dist_coeffs,
                    "model": spec.model,
                    "image_size_wh": list(shown) if isinstance(shown, (tuple, list)) else shown,
                },
            )
    if spec.episode_id is not None and spec.continuity != "missing":
        number = episode.split("_")[-1] if episode.split("_")[-1].isdigit() else episode
        entry = {"known": spec.continuity != "unknown", "scope": "host_clock", "identity": "x"}
        manifest = {
            "episode_id": spec.episode_id,
            "continuity": {
                name: {**entry, "breaks": spec.breaks.get(name, [])} for name in ("pico_controller", "manus_glove")
            },
        }
        (session_dir / ".recording").mkdir(exist_ok=True)
        _json(session_dir / ".recording" / f"episode_{number}.json", manifest)
    if spec.session_root:
        root = zarr.open_group(str(session_dir), mode="a", zarr_format=3)
        children = [p for p in session_dir.iterdir() if p.is_dir() and p.name.startswith("episode_")]
        root.attrs.update(
            {"num_episodes": len(children), "episode_lengths": [spec.frames] * len(children), "recording_route_id": "r"}
        )
    return take


def label_records(spec: Spec) -> list[dict[str, Any]]:
    """One independent hand label per native reference exposure of ``spec``'s take."""
    times = camera_times(spec, spec.cameras[0])
    records = []
    for row, time in enumerate(times.tolist()):
        if row in spec.label_skip_rows:
            continue
        shift = 0.01 if spec.label_time_shift_row == row else 0.0
        conf = spec.label_bad_value if spec.label_bad_value is not None and row == 3 else spec.left_confidence
        records.append(
            {
                "episode_id": spec.episode_id,
                "frame": row,
                "capture_time": time + shift,
                "left_mask": spec.left_mask,
                "left_confidence": conf,
                "right_mask": spec.right_mask,
                "right_confidence": spec.right_confidence,
            }
        )
    return records


def write_labels(path: Path, records: list[dict[str, Any]], fmt: str = "parquet") -> Path:
    if fmt == "jsonl":
        path = path.with_suffix(".jsonl")
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    else:
        import pyarrow as pa

        pq.write_table(pa.Table.from_pylist(records), path)
    return path


def delivery_dict(labels: Path | None = None, **overrides: Any) -> dict[str, Any]:
    """A complete delivery file as a mapping; top-level ``overrides`` replace whole sections."""
    identity = np.eye(4).tolist()
    data: dict[str, Any] = {
        "version": 1,
        "delivery": {"id": "batch-test"},
        "episode_metadata": dict(METADATA_VALUES),
        "cameras": {"reference": "head_camera", "views": {"head_camera": "main", "left_cam": "wrist_left"}},
        "tracking": {"pico": "pico_controller", "glove": "manus_glove"},
        "transforms": {
            "head_T_camera": "from_session",
            "controller_T_glove": {"left": identity, "right": identity},
            "joint_basis": "identity",
            "convention": "openxr",
        },
        "hands": {"evidence": str(labels) if labels else "labels.parquet"},
        "calibration": "from_session",
        "clock": {"offsets": {}, "max_bracket_s": 0.25},
        "shard": {"max_episodes": 100},
    }
    data.update(overrides)
    return data


def sha_tree(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def set_read_only(root: Path) -> None:
    for path in [root, *root.rglob("*")]:
        mode = stat.S_IMODE(path.stat().st_mode)
        path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def set_writable(root: Path) -> None:
    for path in [root, *root.rglob("*")]:
        path.chmod(stat.S_IMODE(path.stat().st_mode) | stat.S_IWUSR)


def read_info(shard: Path) -> dict[str, Any]:
    return json.loads((shard / "meta" / "info.json").read_text())


def read_data(shard: Path):
    import pyarrow as pa

    files = sorted((shard / "data").glob("chunk-*/file-*.parquet"))
    return pa.concat_tables([pq.read_table(f) for f in files])


def read_episodes(shard: Path):
    import pyarrow as pa

    files = sorted((shard / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    return pa.concat_tables([pq.read_table(f) for f in files])


def column(table: Any, name: str) -> np.ndarray:
    return np.asarray(table.column(name).to_pylist(), np.float64)


def ffprobe(path: Path) -> dict[str, Any]:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=width,height,codec_name,nb_read_frames", "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(out.stdout)["streams"][0]


def videos(shard: Path) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    for path in sorted((shard / "videos").rglob("*.mp4")):
        key = path.relative_to(shard / "videos").parts[0]
        found.setdefault(key, []).append(path)
    return found


def leftovers(parent: Path) -> list[str]:
    return sorted(p.name for p in parent.iterdir() if p.name.endswith(".partial") or p.name.startswith("."))


def codes(report: Any) -> set[str]:
    out = {f.code for f in report.findings}
    for take in report.takes:
        out |= {f.code for f in take.findings}
    return out


def blocking_codes(report: Any) -> set[str]:
    out = {f.code for f in report.findings if f.blocking}
    for take in report.takes:
        out |= {f.code for f in take.findings if f.blocking}
    return out


def env_for_cli(root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(root), str(root / "converters" / "egocap_to_human1m")])
    return env
