# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Binding modes shared by the tactile feeder and printer."""

import argparse

from isaaccapture.cloudxr import CloudXRLauncher
from isaaccapture.deviceio_trackers import TactileLayoutTracker, TactileTracker

DEFAULT_COLLECTION_ID = "tactile"


def add_binding_modes(
    parser: argparse.ArgumentParser, shared: argparse.ArgumentParser
) -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    shared.add_argument("--collection-id", default=DEFAULT_COLLECTION_ID)
    CloudXRLauncher.add_launcher_arguments(shared)
    modes = parser.add_subparsers(dest="mode", required=True)
    hand = modes.add_parser(
        "hand-skeleton",
        parents=[shared],
        help="OpenXR hand skeleton with LBS (default)",
    )
    hand.set_defaults(tracker_type=TactileTracker)
    soma = modes.add_parser("soma", parents=[shared], help="SOMA hand mesh")
    soma.set_defaults(tracker_type=TactileLayoutTracker)
    return hand, soma


def parse_binding_args(
    parser: argparse.ArgumentParser, argv: list[str]
) -> argparse.Namespace:
    # Preserve existing hand-skeleton invocations without hiding top-level help.
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["hand-skeleton", *argv]
    return parser.parse_args(argv)
