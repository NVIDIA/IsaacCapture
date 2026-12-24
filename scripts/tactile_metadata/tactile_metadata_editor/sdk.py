# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from hashlib import sha256
import json
import multiprocessing
import sys
import threading
import time

import numpy as np
from numpy.typing import NDArray

from .document import JOINTS

MAX_AGE_S = 0.5

# Omit the palm and the non-thumb metacarpals from the OpenXR joint order.
_LANDMARKS = np.delete(np.arange(26), [0, 6, 11, 16, 21])


class Receiver:
    def __init__(self, config: dict):
        context = multiprocessing.get_context("spawn")
        context.set_executable(sys.executable)
        self.connection, child = context.Pipe(duplex=False)
        self.latest, self.status, self.active = {}, "Connecting", False
        self.process = context.Process(target=live, args=(child, config), daemon=True)
        self.process.start()
        child.close()
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def _receive(self) -> None:
        try:
            while True:
                value = json.loads(self.connection.recv_bytes(16 * 1024 * 1024))
                self.status = value.get("status", "Live")
                if "frame" in value:
                    self.latest = value["frame"]
                    self.active = True
        except (EOFError, OSError, ValueError):
            self.active = False
            if self.status in ("Connecting", "Live"):
                self.status = "Disconnected"

    def close(self) -> None:
        self.process.terminate()
        self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.connection.close()
        self.thread.join(timeout=2)


def _pose_rows(values) -> list[dict]:
    return [
        {
            "position": dict(zip("xyz", row[:3])),
            "orientation": dict(zip("xyzw", row[3:])),
        }
        for row in values.copy().tolist()
    ]


def _metadata(value) -> dict | None:
    if value is None or value.geometry_mapping is None or value.segment_source is None:
        return None
    mapping = value.geometry_mapping
    return {
        "geometry_mapping_type": "LBS",
        "geometry_mapping": {
            "segment_bind_poses": _pose_rows(mapping.segment_bind_poses),
            "taxel_bind_poses": _pose_rows(mapping.taxel_bind_poses),
            "taxel_segment_indices": [
                {"values": row} for row in mapping.taxel_segment_indices.copy().tolist()
            ],
            "taxel_segment_weights": [
                {"values": row} for row in mapping.taxel_segment_weights.copy().tolist()
            ],
        },
        "segment_source_type": "HandSkeletonRef",
        "segment_source": {
            "joint_ids": [
                JOINTS[int(joint)] for joint in value.segment_source.joint_ids
            ]
        },
    }


def _hand(value) -> dict | None:
    if value is None:
        return None
    joints = value.joints
    return {
        name: getattr(joints, name).copy().tolist()
        for name in ("positions", "orientations", "is_valid")
    }


def live(connection, config: dict) -> None:
    try:
        from isaaccapture.deviceio_session import DeviceIOSession
        from isaaccapture.deviceio_trackers import (
            HandTracker,
            JointStateTracker,
            TactileTracker,
        )
        from isaaccapture.oxr import OpenXRSession

        hand = HandTracker()
        mesh = config.get("soma", False)
        if mesh:
            from isaaccapture.deviceio_trackers import TactileLayoutTracker
            from isaaccapture.schema import TRACKER_METADATA_MAX_SIZE

            # Even shared MeshTaxel tables cost one 32-bit offset per row.
            # Three float32 components per row bound the corresponding force frame.
            tactile = TactileLayoutTracker(
                config["collection"], max_flatbuffer_size=3 * TRACKER_METADATA_MAX_SIZE
            )
        else:
            tactile = TactileTracker(config["collection"])
        joint = (
            JointStateTracker(config["joint_state"])
            if config.get("joint_state")
            else None
        )
        trackers = [hand, tactile, *([joint] if joint else [])]
        with OpenXRSession(
            "TactileMetadataEditor", DeviceIOSession.get_required_extensions(trackers)
        ) as oxr:
            with DeviceIOSession.run(trackers, oxr.get_handles()) as session:
                poll_id = 0
                snapshot = None
                previous_forces = None
                force_time = 0.0
                while True:
                    session.update()
                    poll_id += 1
                    # SchemaMetadataTracker fixes the first accepted snapshot for the session.
                    if (
                        snapshot is None
                        and (metadata := tactile.get_metadata(session)) is not None
                    ):
                        snapshot = (
                            layout_key(metadata.mesh) if mesh else _metadata(metadata)
                        )
                    data = tactile.get_data(session)
                    now = time.monotonic()
                    forces = data.taxel_forces if data is not None else None
                    # SchemaTracker retains its last buffer until a new sample arrives.
                    if forces is not None and (
                        previous_forces is None
                        or not np.shares_memory(forces, previous_forces)
                    ):
                        force_time = now
                    previous_forces = forces
                    hand_value = getattr(hand, f"get_{config['side']}_hand")(session)
                    joint_value = joint.get_data(session) if joint else None
                    frame = {
                        "poll_id": poll_id,
                        "metadata": snapshot,
                        "forces": forces.tolist() if forces is not None else None,
                        "force_time": force_time,
                        "hand": _hand(hand_value),
                        "joints": {
                            item.name: [item.position, item.valid]
                            for item in joint_value.joints
                        }
                        if joint_value is not None
                        else {},
                        "read_time": now,
                    }
                    connection.send_bytes(json.dumps({"frame": frame}).encode())
                    time.sleep(1 / 30)
    except Exception as exc:
        connection.send_bytes(
            json.dumps({"status": f"{type(exc).__name__}: {exc}"}).encode()
        )
    finally:
        connection.close()


def layout_key(mesh) -> str:
    """Compare canonical SDK encodings, including every binding in channel order."""
    from isaaccapture.schema import TactileLayoutMetadata

    return sha256(TactileLayoutMetadata(mesh).to_bytes()).hexdigest()


def to_landmarks(
    positions_m: NDArray, orientations_xyzw: NDArray, valid: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Map OpenXR to wrist, thumb, then the four proximal-to-tip chains."""
    from .geometry import matrix

    positions = np.asarray(positions_m, dtype=float)
    orientations = np.asarray(orientations_xyzw, dtype=float)
    flags = np.asarray(valid, dtype=bool)
    if (
        positions.shape != (26, 3)
        or orientations.shape != (26, 4)
        or flags.shape != (26,)
    ):
        raise ValueError("Expected 26 OpenXR joint poses and validity flags")
    if not flags[1]:
        raise ValueError("Wrist tracking lost")
    wrist = matrix([*positions[1], *orientations[1]])
    selected = positions[_LANDMARKS]
    tracked = flags[_LANDMARKS] & np.isfinite(selected).all(axis=1)
    points = np.zeros_like(selected)
    points[tracked] = (selected[tracked] - wrist[:3, 3]) @ wrist[:3, :3]
    return points, tracked.astype(float), wrist
