# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, nonblocking access to the existing validated DAYANGlove UDP stream."""

from dataclasses import dataclass
import select

import numpy as np

from ..receiver import MAX_PACKET_BYTES, UdpReceiver, load_frame_type


@dataclass(frozen=True)
class HandSample:
    joints21: np.ndarray | None
    mano_pose45: np.ndarray | None
    raw_adc: np.ndarray
    glove_id: str
    sequence: int
    simulation: bool
    pose_source: str
    received_ns: int
    pose_id: str
    replay_loop: int
    frame_number: int = 0
    source_monotonic_ns: int = 0
    source_received_unix_ns: int = 0
    session_id: str = ""
    pose_generation: int = 0


class RightHandStream:
    """Keep all protocol ordering/session checks and expire pose independently."""

    def __init__(self, host="127.0.0.1", port=50051, stale_after=0.35, glove_id=None):
        self.receiver = UdpReceiver(load_frame_type(), host, port, stale_after)
        self.receiver.socket.setblocking(False)
        self.glove_id = glove_id
        self.stale_after = stale_after
        self.last_pose_ns = 0
        self._pose_generation = 0

    @property
    def address(self):
        return self.receiver.address

    def _accept_frame(self, frame):
        return not self.glove_id or (
            frame.hand == 2 and frame.glove_id == self.glove_id
        )

    def poll(self, max_packets=256):
        state = self.receiver.state
        for _ in range(max_packets):
            if not select.select([self.receiver.socket], [], [], 0)[0]:
                break
            try:
                payload, peer = self.receiver.socket.recvfrom(MAX_PACKET_BYTES + 1)
            except BlockingIOError:
                break
            accepted = state.feed(payload, peer, accept_frame=self._accept_frame)
            if accepted is None or accepted.frame.hand != 2:
                continue
            # A fresh pose can replace an expired one in the same poll.
            received_ns = accepted.received_monotonic_ns
            if self.last_pose_ns and (
                not accepted.frame.pose_valid
                or received_ns - self.last_pose_ns >= state.stale_ns
            ):
                self._pose_generation += 1
            self.last_pose_ns = received_ns if accepted.frame.pose_valid else 0
        state.expire()
        received = state.latest.get(2)
        if received is None:
            return None
        frame = received.frame
        joints = None
        pose = None
        if frame.pose_valid:
            joints = np.array(frame.joints21_xyz_m).reshape(21, 3)
            pose = np.array(frame.mano_pose45).reshape(15, 3)
        return HandSample(
            joints,
            pose,
            np.array(frame.palm_adc, dtype=np.uint16),
            frame.glove_id,
            frame.output_sequence,
            frame.simulation,
            frame.pose_source,
            received.received_monotonic_ns,
            frame.pose_id,
            frame.replay_loop,
            frame.frame_number,
            frame.monotonic_ns,
            frame.received_unix_ns,
            frame.session_id,
            pose_generation=self._pose_generation,
        )

    def summary(self):
        return self.receiver.state.summary()

    def close(self):
        self.receiver.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
