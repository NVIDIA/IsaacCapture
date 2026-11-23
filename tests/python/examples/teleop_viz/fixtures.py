# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generated MCAP recordings for the viewer's replay tests.

Every value in a recording is a function of the frame number, so a test knows
what each replayed frame must show. Also a script, for a recording to replay by
hand:

    python fixtures.py hand OUT.mcap [--frames N]
"""

import argparse
import math
import sys
from functools import partial
from pathlib import Path

import numpy as np
from mcap.writer import CompressionType, Writer

from isaaccapture import schema

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from repo_paths import repo_root  # noqa: E402

PERIOD_NS = 16_666_667
IDENTITY_XYZW = (0.0, 0.0, 0.0, 1.0)
SIDES = ("left", "right")

# The recording repeats this many frames. Within each cycle the right hand is
# inactive for one stretch and two left-hand joints are invalid for another.
CYCLE = 60
RIGHT_INACTIVE = range(40, 50)
LEFT_INVALID = range(20, 30)
LEFT_INVALID_JOINTS = (9, 10)  # index distal and tip

# Right hand in its wrist frame: fingers toward -Z, palm down, thumb toward -X.
# First joint of each finger, then where its knuckle sits.
_FINGERS = {6: -0.024, 11: -0.004, 16: 0.015, 21: 0.032}
_PHALANGES = (0.040, 0.025, 0.020)
_THUMB_BASE = np.array([-0.022, -0.012, -0.028])
_THUMB_DIRECTION = np.array([-0.6, -0.2, -0.77]) / np.linalg.norm([-0.6, -0.2, -0.77])
_THUMB_BONES = (0.045, 0.032, 0.026)


def _right_hand_shape(curl: float) -> np.ndarray:
    """Joint positions of a right hand about its wrist, fingers bent by ``curl`` radians."""
    joints = np.zeros((26, 3))
    for first, x in _FINGERS.items():
        joints[first] = (0.3 * x, 0.0, -0.025)
        point = np.array([x, 0.0, -0.09])
        joints[first + 1] = point
        for bone, length in enumerate(_PHALANGES, start=1):
            bend = bone * curl
            point = point + length * np.array([0.0, -math.sin(bend), -math.cos(bend)])
            joints[first + 1 + bone] = point
    point = _THUMB_BASE
    for joint, length in zip(range(2, 6), (0.0, *_THUMB_BONES)):
        point = point + length * _THUMB_DIRECTION
        joints[joint] = point
    joints[0] = (joints[11] + joints[12]) / 2
    return joints


def hand(side: str, frame: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Joint positions (26, 3) and validity (26,) of a hand; None while it is inactive."""
    phase = frame % CYCLE
    if side == "right" and phase in RIGHT_INACTIVE:
        return None
    turn = 2 * math.pi * frame / CYCLE
    shape = _right_hand_shape(curl=math.radians(15) * (1 - math.cos(turn)))
    sign = 1.0 if side == "right" else -1.0
    shape[:, 0] *= sign
    wrist = np.array([sign * 0.2, 1.1 + 0.05 * math.sin(turn), -0.3])
    valid = np.ones(26, dtype=bool)
    if side == "left" and phase in LEFT_INVALID:
        valid[list(LEFT_INVALID_JOINTS)] = False
    return (shape + wrist).astype(np.float32), valid


def head(frame: int) -> tuple[np.ndarray, np.ndarray]:
    """Head position and orientation (xyzw): turning left and right about +Y."""
    yaw = math.radians(20) * math.sin(2 * math.pi * frame / CYCLE)
    orientation = (0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2))
    return np.float32([0.0, 1.6, 0.0]), np.float32(orientation)


def controller(side: str, frame: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Grip position, aim position and trigger value of a controller."""
    sign = 1.0 if side == "right" else -1.0
    lift = 0.1 * math.sin(2 * math.pi * frame / CYCLE)
    grip = np.float32([sign * 0.35, 0.9 + lift, -0.2])
    return grip, grip + np.float32([0.0, 0.0, -0.05]), (frame % CYCLE) / CYCLE


def _pose(position, orientation=IDENTITY_XYZW) -> schema.Pose:
    return schema.Pose(
        schema.Point(*(float(value) for value in position)),
        schema.Quaternion(*(float(value) for value in orientation)),
    )


def _hand_record(side: str, frame: int, stamp) -> bytes:
    tracked = hand(side, frame)
    if tracked is None:
        return schema.HandPoseRecord(None, stamp).to_bytes()
    positions, valid = tracked
    joints = schema.HandJoints()
    joints.positions[:] = positions
    joints.orientations[:] = IDENTITY_XYZW
    joints.radii[:] = 0.008
    joints.is_valid[:] = valid
    return schema.HandPoseRecord(schema.HandPose(joints), stamp).to_bytes()


def _head_record(frame: int, stamp) -> bytes:
    pose = schema.HeadPose(_pose(*head(frame)), True, True)
    return schema.HeadPoseRecord(pose, stamp).to_bytes()


def _controller_record(side: str, frame: int, stamp) -> bytes:
    grip, aim, trigger = controller(side, frame)
    snapshot = schema.ControllerSnapshot(
        schema.ControllerPose(_pose(grip), True),
        schema.ControllerPose(_pose(aim), True),
        schema.ControllerInputState(False, False, False, False, 0.0, 0.0, 0.0, trigger),
    )
    return schema.ControllerSnapshotRecord(snapshot, stamp).to_bytes()


# topic -> (schema file stem, record type, encoder of one frame). A topic is
# `<source name>/<channel>`, which is how a replay session finds its data.
_HAND_CHANNELS = {
    "hands/left_hand": ("hand", "HandPoseRecord", partial(_hand_record, "left")),
    "hands/right_hand": ("hand", "HandPoseRecord", partial(_hand_record, "right")),
    "head/head": ("head", "HeadPoseRecord", _head_record),
    "controllers/left_controller": (
        "controller",
        "ControllerSnapshotRecord",
        partial(_controller_record, "left"),
    ),
    "controllers/right_controller": (
        "controller",
        "ControllerSnapshotRecord",
        partial(_controller_record, "right"),
    ),
}


def _write(path: Path, channels: dict, frames: int) -> Path:
    golden = repo_root() / "src" / "core" / "schema" / "golden"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        writer = Writer(stream, compression=CompressionType.NONE)
        writer.start(profile="teleop", library="teleop-viz-fixtures")
        schemas: dict[str, int] = {}
        encoders = {}
        for topic, (stem, record, encode) in channels.items():
            if record not in schemas:
                schemas[record] = writer.register_schema(
                    name=f"core.{record}",
                    encoding="flatbuffer",
                    data=(golden / f"{stem}.bfbs").read_bytes(),
                )
            channel = writer.register_channel(
                topic=topic, message_encoding="flatbuffer", schema_id=schemas[record]
            )
            encoders[channel] = encode
        for frame in range(frames):
            time_ns = 1_000_000_000 + frame * PERIOD_NS
            stamp = schema.DeviceDataTimestamp(time_ns, time_ns, time_ns)
            for channel, encode in encoders.items():
                writer.add_message(
                    channel_id=channel,
                    log_time=time_ns,
                    publish_time=time_ns,
                    sequence=frame,
                    data=encode(frame, stamp),
                )
        writer.finish()
    return path


def write_hand_recording(path: Path, frames: int) -> Path:
    """Hands, head and controllers for ``frames`` frames, as the hand view records them."""
    return _write(Path(path), _HAND_CHANNELS, frames)


RECORDINGS = {"hand": write_hand_recording}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("view", choices=list(RECORDINGS), help="which view to feed")
    parser.add_argument("output", type=Path, help="MCAP file to write")
    parser.add_argument("--frames", type=int, default=300, help="frames, at 60 Hz")
    args = parser.parse_args(argv[1:])
    path = RECORDINGS[args.view](args.output, args.frames)
    print(f"wrote {args.frames} frames to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
