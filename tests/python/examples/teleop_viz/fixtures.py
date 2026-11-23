# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generated MCAP recordings for the viewer's replay tests.

Every value in a recording is a function of the frame number, so a test knows
what each replayed frame must show. Also a script, for a recording to replay by
hand:

    python fixtures.py {hand,body,gripper} OUT.mcap [--frames N]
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


# The gripper recording's SE3 tracker: its collection, the frames of each cycle
# where it streams with tracking lost, and those where it sends nothing.
SE3_COLLECTION = "se3_tracker"
SE3_LOST = range(10, 15)
SE3_SILENT = range(25, 30)


def grip_orientation(frame: int) -> np.ndarray:
    """Grip orientation (xyzw) in the gripper recording: swinging about +Y."""
    yaw = math.radians(60) * math.sin(2 * math.pi * frame / CYCLE)
    return np.float32([0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)])


def se3_tracker(frame: int) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Position, orientation (xyzw) and validity of the SE3 tracker; None: no sample."""
    phase = frame % CYCLE
    if phase in SE3_SILENT:
        return None
    turn = 2 * math.pi * frame / CYCLE
    position = np.float32([0.1 * math.cos(turn), 1.2, -0.4 + 0.1 * math.sin(turn)])
    roll = math.radians(45) * math.sin(turn)
    orientation = np.float32([0.0, 0.0, math.sin(roll / 2), math.cos(roll / 2)])
    return position, orientation, phase not in SE3_LOST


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


def _gripper_controller_record(side: str, frame: int, stamp) -> bytes:
    grip, aim, trigger = controller(side, frame)
    orientation = grip_orientation(frame)
    snapshot = schema.ControllerSnapshot(
        schema.ControllerPose(_pose(grip, orientation), True),
        schema.ControllerPose(_pose(aim, orientation), True),
        schema.ControllerInputState(False, False, False, False, 0.0, 0.0, 0.0, trigger),
    )
    return schema.ControllerSnapshotRecord(snapshot, stamp).to_bytes()


def _se3_record(frame: int, stamp) -> bytes:
    tracked = se3_tracker(frame)
    if tracked is None:
        return schema.Se3TrackerPoseRecord(None, stamp).to_bytes()
    position, orientation, valid = tracked
    pose = schema.Se3TrackerPose(_pose(position, orientation), valid)
    return schema.Se3TrackerPoseRecord(pose, stamp).to_bytes()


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


_GRIPPER_CHANNELS = {
    "controllers/left_controller": (
        "controller",
        "ControllerSnapshotRecord",
        partial(_gripper_controller_record, "left"),
    ),
    "controllers/right_controller": (
        "controller",
        "ControllerSnapshotRecord",
        partial(_gripper_controller_record, "right"),
    ),
    # A replay reads an SE3 tracker from its once-per-frame channel.
    f"{SE3_COLLECTION}/se3_tracker_tracked": (
        "se3_tracker",
        "Se3TrackerPoseRecord",
        _se3_record,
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


def write_gripper_recording(path: Path, frames: int) -> Path:
    """Both controllers, turning, and an SE3 tracker, for the gripper view's inputs."""
    return _write(Path(path), _GRIPPER_CHANNELS, frames)


RECORDINGS = {"hand": write_hand_recording, "gripper": write_gripper_recording}

# The body view's recording repeats `CYCLE` frames too. The body is inactive for
# one stretch, both hand joints (what Xsens always reports) are invalid for
# another, and a knee and an ankle for a third. Invalid joints are stored at the
# origin, below the feet, so a reader that trusts them puts the floor at zero.
BODY_INACTIVE = range(40, 50)
BODY_NO_HANDS = range(20, 30)
BODY_NO_HANDS_JOINTS = (22, 23)  # left and right hand
BODY_LEG_INVALID = range(30, 36)
BODY_LEG_INVALID_JOINTS = (5, 7)  # right knee, left ankle

# A standing body facing -Z, so RIGHT_* joints sit at +X, in BodyJoint order:
# each joint's parent and its offset from that parent, in metres.
_BODY_TREE = (
    (None, (0.0, 0.98, 0.0)),  # pelvis, where the body stands
    (0, (-0.09, -0.02, 0.0)),  # left hip
    (0, (0.09, -0.02, 0.0)),  # right hip
    (0, (0.0, 0.10, 0.0)),  # spine 1
    (1, (0.0, -0.42, 0.0)),  # left knee
    (2, (0.0, -0.42, 0.0)),  # right knee
    (3, (0.0, 0.12, 0.0)),  # spine 2
    (4, (0.0, -0.41, 0.0)),  # left ankle
    (5, (0.0, -0.41, 0.0)),  # right ankle
    (6, (0.0, 0.13, 0.0)),  # spine 3
    (7, (0.0, -0.07, -0.12)),  # left foot
    (8, (0.0, -0.07, -0.12)),  # right foot
    (9, (0.0, 0.18, 0.0)),  # neck
    (9, (-0.04, 0.14, 0.0)),  # left collar
    (9, (0.04, 0.14, 0.0)),  # right collar
    (12, (0.0, 0.12, 0.0)),  # head
    (13, (-0.13, 0.02, 0.0)),  # left shoulder
    (14, (0.13, 0.02, 0.0)),  # right shoulder
    (16, (-0.03, -0.28, 0.0)),  # left elbow
    (17, (0.03, -0.28, 0.0)),  # right elbow
    (18, (0.0, -0.02, -0.25)),  # left wrist
    (19, (0.0, -0.02, -0.25)),  # right wrist
    (20, (0.0, 0.0, -0.08)),  # left hand
    (21, (0.0, 0.0, -0.08)),  # right hand
)

BODY_PARENT = {
    joint: parent for joint, (parent, _) in enumerate(_BODY_TREE) if parent is not None
}


def body(frame: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Joint positions (24, 3) and validity (24,) of the body; None while it is inactive."""
    phase = frame % CYCLE
    if phase in BODY_INACTIVE:
        return None
    turn = 2 * math.pi * frame / CYCLE
    positions = np.zeros((24, 3))
    for joint, (parent, offset) in enumerate(_BODY_TREE):
        positions[joint] = np.array(offset) + (
            0.0 if parent is None else positions[parent]
        )
    positions[0, 1] += 0.02 * math.sin(turn)  # the whole body bobs
    positions[[20, 22], 2] += 0.05 * math.sin(turn)  # the left forearm swings
    valid = np.ones(24, dtype=bool)
    if phase in BODY_NO_HANDS:
        valid[list(BODY_NO_HANDS_JOINTS)] = False
    if phase in BODY_LEG_INVALID:
        valid[list(BODY_LEG_INVALID_JOINTS)] = False
    positions[~valid] = 0.0
    return positions.astype(np.float32), valid


def _body_record(frame: int, stamp) -> bytes:
    tracked = body(frame)
    if tracked is None:
        return schema.FullBodyPoseRecord(None, stamp).to_bytes()
    positions, valid = tracked
    joints = schema.BodyJoints()
    joints.positions[:] = positions
    joints.orientations[:] = IDENTITY_XYZW
    joints.is_valid[:] = valid
    pose = schema.FullBodyPose(joints, bool(valid.all()))
    return schema.FullBodyPoseRecord(pose, stamp).to_bytes()


_BODY_CHANNELS = {
    "full_body/full_body": ("full_body", "FullBodyPoseRecord", _body_record),
    "head/head": _HAND_CHANNELS["head/head"],
}
_BODY_HAND_CHANNELS = {
    topic: _HAND_CHANNELS[topic] for topic in ("hands/left_hand", "hands/right_hand")
}


def write_body_recording(path: Path, frames: int, hands: bool = True) -> Path:
    """Body, head and, unless ``hands`` is False, hands, as the body view records them."""
    channels = {**_BODY_CHANNELS, **(_BODY_HAND_CHANNELS if hands else {})}
    return _write(Path(path), channels, frames)


RECORDINGS["body"] = write_body_recording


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
