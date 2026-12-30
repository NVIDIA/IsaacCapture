# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``--view body``: the body skeleton, with the hands of a hand input and the head."""

import argparse

import numpy as np

from isaaccapture.deviceio import TrackerVendor
from isaaccapture.retargeting_engine.deviceio_source_nodes import FullBodySource
from isaaccapture.retargeting_engine.interface import OutputCombiner
from isaaccapture.retargeting_engine.interface.retargeter_core_types import (
    RetargeterIO,
)
from isaaccapture.retargeting_engine.tensor_types.indices import FullBodyInputIndex
from isaaccapture.teleop_session_manager import PluginConfig

from ..inputs.body import BODY_INPUTS
from ..inputs.plugins import plugin_configs, plugin_search_paths
from ..scene import BD_BODY_BONES, Color, Scene, merge, skeleton
from ..view import View, ViewFrame
from . import hand

INPUTS = BODY_INPUTS

NO_HANDS = "none"
DEFAULT_HAND_INPUT = next(iter(hand.INPUTS))

_COLOR: Color = (1.0, 0.65, 0.15)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--hand-input",
        choices=(*hand.INPUTS, NO_HANDS),
        metavar="NAME",
        help=(
            "--view body: hand input that draws the hands, one of "
            f"{', '.join(hand.INPUTS)}; {NO_HANDS} leaves hands out "
            f"(default: {DEFAULT_HAND_INPUT})"
        ),
    )


def build(args: argparse.Namespace, *, replay: bool) -> View:
    spec = INPUTS[args.input]
    hand_input = args.hand_input or DEFAULT_HAND_INPUT
    hands = hand_input != NO_HANDS
    # A replay reads every vendor's recording from the same channel and starts
    # no plugin, so it selects no vendor.
    vendor = None if replay else TrackerVendor(spec.vendor_id)
    plugins: list[PluginConfig] = []
    if not replay:
        search_paths = plugin_search_paths(args.plugin_dir)
        plugins = plugin_configs(spec, search_paths)
        if hands:
            plugins += plugin_configs(
                hand.INPUTS[hand_input], search_paths, flag="--hand-input"
            )
    return BodyView(
        input_name=None if replay else spec.name,
        vendor=vendor,
        plugins=plugins,
        hands=hands,
        upright=args.hand_frame == "upright",
    )


def _body(group) -> tuple[Scene, dict]:
    if group.is_none:
        return Scene(), {"active": False, "joints_valid": 0}
    positions = np.asarray(group[FullBodyInputIndex.JOINT_POSITIONS], dtype=np.float32)
    valid = np.asarray(group[FullBodyInputIndex.JOINT_VALID], dtype=bool)
    count = int(np.count_nonzero(valid))
    if count == 0:
        return Scene(), {"active": True, "joints_valid": 0}
    drawn = skeleton(
        "body",
        positions,
        valid,
        BD_BODY_BONES,
        color=_COLOR,
        point_size=0.02,
        line_width=3.0,
    )
    # The lowest valid joint is the floor: the grid then sits under the feet.
    floor = Scene(
        labels=(f"body: {count} joints",),
        floor_y=float(positions[valid, 1].min()),
        from_head=False,
    )
    return merge(drawn, floor), {"active": True, "joints_valid": count}


class BodyView(View):
    name = "body"

    def __init__(
        self,
        *,
        input_name: str | None,
        vendor: TrackerVendor | None,
        plugins: list[PluginConfig],
        hands: bool = True,
        upright: bool = False,
    ) -> None:
        self.input_name = input_name
        self.plugins = plugins
        self._hands = hands
        self._upright = upright
        # The source name is the MCAP channel prefix a recording is read back by.
        body = FullBodySource(name="full_body", vendor=vendor)
        self.pipeline = OutputCombiner(
            {
                "body": body.output(FullBodySource.FULL_BODY),
                **(hand.hand_outputs() if hands else {}),
                **hand.head_output(),
            }
        )

    def step(self, result: RetargeterIO, dt: float) -> ViewFrame:
        body, body_status = _body(result["body"])
        parts = [body]
        status: dict = {"body": body_status}
        if self._hands:
            hands, hands_status = hand.hands_scene(result, upright=self._upright)
            parts.append(hands)
            status.update(hands_status)
        head, status["head"] = hand.head_scene(result["head"])
        parts.append(head)
        return ViewFrame(merge(*parts), status)
