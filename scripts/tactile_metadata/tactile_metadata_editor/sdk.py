# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

from .document import JOINTS

MAX_AGE_S = 0.5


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
        layout = None
        try:
            while True:
                value = json.loads(self.connection.recv_bytes(16 * 1024 * 1024))
                self.status = value.get("status", "Live")
                if "frame" in value:
                    frame = value["frame"]
                    if "layout" in frame:
                        layout = bytes.fromhex(frame["layout"])
                    if layout is not None:
                        frame["layout"] = layout
                    self.latest = frame
                    self.active = True
        except (EOFError, OSError, ValueError):
            self.active = False
            if self.status in ("Connecting", "Live"):
                self.status = "Disconnected"

    def is_alive(self) -> bool:
        return self.thread.is_alive()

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


def _configure_openxr() -> None:
    """Adopt a running service in the receiver child, preserving explicit OpenXR setups."""
    run = os.getenv("NV_CXR_RUNTIME_DIR")
    manifest = os.getenv("XR_RUNTIME_JSON")
    if (run and manifest) or "ISAAC_TELEOP_DISABLE_CXR_ENV_CHECKS" in os.environ:
        return

    from isaaccapture.cloudxr.env_config import ENV_FILE_NAME, read_exported_env
    from isaaccapture.cloudxr.runtime import is_runtime_live

    # CloudXRLauncher can start a service. This reader must only attach.
    install = Path(os.getenv("CXR_INSTALL_DIR") or "~/.cloudxr")
    run_dir = (Path(run) if run else install / "run").expanduser()
    if not is_runtime_live(str(run_dir)):
        raise RuntimeError(
            f"No CloudXR service at {run_dir}. Start the feeder or CloudXR service, then reconnect."
        )
    path = run_dir / ENV_FILE_NAME
    env = read_exported_env(path)
    if not env.get("NV_CXR_RUNTIME_DIR") or not env.get("XR_RUNTIME_JSON"):
        raise RuntimeError(f"Missing or incomplete CloudXR environment at {path}")
    if Path(env["NV_CXR_RUNTIME_DIR"]).resolve() != run_dir.resolve():
        raise RuntimeError(
            f"NV_CXR_RUNTIME_DIR in {path} points to a different service"
        )
    if manifest and Path(manifest).resolve() != Path(env["XR_RUNTIME_JSON"]).resolve():
        raise RuntimeError(f"XR_RUNTIME_JSON conflicts with the service at {run_dir}")
    os.environ.update(env)


def live(connection, config: dict) -> None:
    try:
        _configure_openxr()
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
            from isaaccapture.schema import TactileLayoutMetadata
            from isaaccapture.tactile import MAX_LAYOUT_FORCE_BYTES

            tactile = TactileLayoutTracker(
                config["collection"], max_flatbuffer_size=MAX_LAYOUT_FORCE_BYTES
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
                    layout = None
                    # SchemaMetadataTracker fixes the first accepted snapshot for the session.
                    if (
                        snapshot is None
                        and (metadata := tactile.get_metadata(session)) is not None
                    ):
                        if mesh:
                            layout = TactileLayoutMetadata(metadata.mesh).to_bytes()
                            snapshot = sha256(layout).hexdigest()
                        else:
                            snapshot = _metadata(metadata)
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
                    if layout is not None:
                        # Send a session's binding rows once, even if the UI skips this poll.
                        frame["layout"] = layout.hex()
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
