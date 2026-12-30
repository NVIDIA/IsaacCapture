# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session results built from the product's tensor types, plus stand-ins for
the session and the viser server."""

import contextlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from isaaccapture.retargeting_engine.interface.tensor_group import OptionalTensorGroup
from isaaccapture.retargeting_engine.interface.tensor_group_type import OptionalType
from isaaccapture.retargeting_engine.tensor_types import (
    NUM_BODY_JOINTS,
    NUM_HAND_JOINTS,
    ControllerInput,
    FullBodyInput,
    HandInput,
    HeadInput,
)
from isaaccapture.retargeting_engine.tensor_types.indices import (
    ControllerInputIndex,
    FullBodyInputIndex,
    HandInputIndex,
    HeadInputIndex,
)
from isaaccapture_examples.teleop_viz.app import Runtime

IDENTITY_XYZW = (0.0, 0.0, 0.0, 1.0)


def hand_positions(offset=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Distinct positions for every hand joint: joint i sits at (i, 2i, 3i) cm."""
    index = np.arange(NUM_HAND_JOINTS, dtype=np.float32)[:, None]
    return index * np.float32([0.01, 0.02, 0.03]) + np.float32(offset)


def hand(positions=None, invalid=()) -> OptionalTensorGroup:
    """A tracked hand; joints listed in ``invalid`` are flagged not valid."""
    group = OptionalTensorGroup(OptionalType(HandInput()))
    valid = np.ones(NUM_HAND_JOINTS, dtype=np.uint8)
    valid[list(invalid)] = 0
    orientations = np.tile(np.float32(IDENTITY_XYZW), (NUM_HAND_JOINTS, 1))
    group[HandInputIndex.JOINT_POSITIONS] = (
        hand_positions() if positions is None else np.float32(positions)
    )
    group[HandInputIndex.JOINT_ORIENTATIONS] = orientations
    group[HandInputIndex.JOINT_RADII] = np.full(NUM_HAND_JOINTS, 0.01, np.float32)
    group[HandInputIndex.JOINT_VALID] = valid
    return group


def head(position=(0.0, 1.6, 0.0), orientation=IDENTITY_XYZW, valid=True, tracked=None):
    group = OptionalTensorGroup(OptionalType(HeadInput()))
    group[HeadInputIndex.POSITION] = np.float32(position)
    group[HeadInputIndex.ORIENTATION] = np.float32(orientation)
    group[HeadInputIndex.IS_VALID] = valid
    group[HeadInputIndex.IS_TRACKED] = valid if tracked is None else tracked
    return group


def controller(
    grip=(0.2, 1.0, -0.3),
    aim=(0.2, 1.0, -0.4),
    grip_valid=True,
    aim_valid=True,
    trigger=0.0,
    squeeze=0.0,
):
    group = OptionalTensorGroup(OptionalType(ControllerInput()))
    group[ControllerInputIndex.GRIP_POSITION] = np.float32(grip)
    group[ControllerInputIndex.GRIP_ORIENTATION] = np.float32(IDENTITY_XYZW)
    group[ControllerInputIndex.GRIP_IS_VALID] = grip_valid
    group[ControllerInputIndex.AIM_POSITION] = np.float32(aim)
    group[ControllerInputIndex.AIM_ORIENTATION] = np.float32(IDENTITY_XYZW)
    group[ControllerInputIndex.AIM_IS_VALID] = aim_valid
    for field in (
        ControllerInputIndex.PRIMARY_CLICK,
        ControllerInputIndex.SECONDARY_CLICK,
        ControllerInputIndex.THUMBSTICK_X,
        ControllerInputIndex.THUMBSTICK_Y,
        ControllerInputIndex.THUMBSTICK_CLICK,
        ControllerInputIndex.MENU_CLICK,
    ):
        group[field] = 0.0
    group[ControllerInputIndex.SQUEEZE_VALUE] = squeeze
    group[ControllerInputIndex.TRIGGER_VALUE] = trigger
    return group


def hand_result(
    *, left=None, right=None, head=None, controller_left=None, controller_right=None
) -> dict:
    """What a session step returns for the hand view. None: that tracker is absent."""
    absent = {
        "hand_left": HandInput(),
        "hand_right": HandInput(),
        "head": HeadInput(),
        "controller_left": ControllerInput(),
        "controller_right": ControllerInput(),
    }
    given = {
        "hand_left": left,
        "hand_right": right,
        "head": head,
        "controller_left": controller_left,
        "controller_right": controller_right,
    }
    return {
        key: OptionalTensorGroup(OptionalType(absent[key])) if value is None else value
        for key, value in given.items()
    }


def body_positions(offset=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Distinct positions for every body joint: joint i sits at (i, 2i, 3i) cm."""
    index = np.arange(NUM_BODY_JOINTS, dtype=np.float32)[:, None]
    return index * np.float32([0.01, 0.02, 0.03]) + np.float32(offset)


def body(positions=None, invalid=()) -> OptionalTensorGroup:
    """A tracked body; joints listed in ``invalid`` are flagged not valid."""
    group = OptionalTensorGroup(OptionalType(FullBodyInput()))
    valid = np.ones(NUM_BODY_JOINTS, dtype=np.uint8)
    valid[list(invalid)] = 0
    group[FullBodyInputIndex.JOINT_POSITIONS] = (
        body_positions() if positions is None else np.float32(positions)
    )
    group[FullBodyInputIndex.JOINT_ORIENTATIONS] = np.tile(
        np.float32(IDENTITY_XYZW), (NUM_BODY_JOINTS, 1)
    )
    group[FullBodyInputIndex.JOINT_VALID] = valid
    return group


def body_result(
    *, body=None, left=None, right=None, head=None, hands: bool = True
) -> dict:
    """What a session step returns for the body view. None: that tracker is absent.

    ``hands=False`` is a view run with ``--hand-input none``: it has no hand outputs.
    """
    given = hand_result(left=left, right=right, head=head)
    result = {
        "body": OptionalTensorGroup(OptionalType(FullBodyInput()))
        if body is None
        else body,
        "head": given["head"],
    }
    if hands:
        result.update(hand_left=given["hand_left"], hand_right=given["hand_right"])
    return result


def leaf_sources(view) -> dict:
    """The DeviceIO sources of a view's pipeline, by source name."""
    return {node.name: node for node in view.pipeline.get_leaf_nodes()}


class FakeSession:
    """Stands in for TeleopSession: ``step()`` walks ``results``, repeating the last.

    A result that is an exception is raised instead of returned.
    """

    def __init__(self, results) -> None:
        self._results = list(results)
        self.config = None
        self.entered = 0
        self.steps = 0

    def __enter__(self) -> "FakeSession":
        self.entered += 1
        return self

    def __exit__(self, *exc_info) -> None:
        return None

    def step(self):
        result = self._results[min(self.steps, len(self._results) - 1)]
        self.steps += 1
        if isinstance(result, BaseException):
            raise result
        return result


class RecordingServer:
    """Stands in for viser.ViserServer: keeps every scene node it was asked for.

    ``initial_camera=False`` is viser 0.2, which has no server-wide camera and
    aims each browser as it connects.
    """

    def __init__(self, initial_camera: bool = True) -> None:
        self.nodes: dict[str, SimpleNamespace] = {}
        self.added: list[str] = []
        self.labels = SimpleNamespace(content="")
        if initial_camera:
            self.initial_camera = SimpleNamespace(position=None, look_at=None)
        self.clients: dict[int, SimpleNamespace] = {}
        self._on_connect: list = []
        self.stopped = False
        self.port = 8080  # what the server bound, which may not be the port asked for
        self.scene = SimpleNamespace(
            set_up_direction=lambda direction: None,
            add_grid=self._add,
            add_point_cloud=self._add,
            add_line_segments=self._add,
            add_frame=self._add,
        )
        self.gui = SimpleNamespace(add_markdown=lambda content: self.labels)

    def _add(self, name, **properties) -> SimpleNamespace:
        self.nodes[name] = SimpleNamespace(visible=True, **properties)
        self.added.append(name)
        return self.nodes[name]

    def visible(self) -> set[str]:
        return {name for name, node in self.nodes.items() if node.visible}

    def on_client_connect(self, callback):
        self._on_connect.append(callback)
        return callback

    def connect_client(self) -> SimpleNamespace:
        """A browser that opens the page, starting at the server's initial camera."""
        initial = getattr(self, "initial_camera", SimpleNamespace())
        client = SimpleNamespace(camera=SimpleNamespace(**vars(initial)))
        self.clients[len(self.clients)] = client
        for callback in self._on_connect:
            callback(client)
        return client

    def get_clients(self) -> dict:
        return self.clients

    def get_port(self) -> int:
        return self.port

    def stop(self) -> None:
        self.stopped = True


def fake_runtime(session: FakeSession, server=None, **overrides) -> Runtime:
    """A Runtime with no CloudXR, no network port and no sleeping."""

    def open_session(config):
        session.config = config
        return session

    def open_server(host, port):
        return RecordingServer() if server is None else server

    return Runtime(
        **{
            "session": open_session,
            "cloudxr": lambda args: contextlib.nullcontext(),
            "viser_server": open_server,
            "sleep": lambda seconds: None,
            **overrides,
        }
    )


def install_plugin(directory: Path, name: str) -> None:
    """Make ``name`` discoverable in ``directory`` with a manifest and no binary."""
    (directory / name).mkdir()
    (directory / name / "plugin.yaml").write_text(
        f'name: {name}\ndescription: "stand-in"\ncommand: "./{name}"\nversion: "1.0.0"\n'
    )
