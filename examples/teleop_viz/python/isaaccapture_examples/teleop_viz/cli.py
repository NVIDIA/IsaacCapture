# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command line of the viewer, and the registry of its views."""

import argparse
from pathlib import Path
from typing import NoReturn

from isaaccapture.cloudxr import CloudXRLauncher

from .pipelines import body, gripper, hand
from .view import View

# A view module exports INPUTS (name -> InputSpec, the default first),
# add_arguments(parser) and build(args, *, replay) -> View.
VIEWS = {"hand": hand, "body": body, "gripper": gripper}

_DESCRIPTION = """\
Show an Isaac Capture input device live: in a browser, at the URL viser prints.

Pick what to look at with --view and which device feeds it with --input.
--headset also shows the view on a panel in the XR headset.
--record FILE also writes the session to an MCAP file, and --replay FILE shows
such a file again with no headset, CloudXR or device plugin.
Press Ctrl+C to stop.
"""


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{text} is not a positive number")
    return value


def _rate(text: str) -> float:
    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} is negative")
    return value


def _inputs_help() -> str:
    lines = []
    for view, module in VIEWS.items():
        lines.append(f"inputs of --view {view}:")
        lines += [
            f"  {spec.name:<14} {spec.summary}" for spec in module.INPUTS.values()
        ]
    return "\n".join(lines)


def _add_headset_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("headset panel")
    group.add_argument(
        "--headset",
        action="store_true",
        help="also show the view on a panel in the XR headset (live only)",
    )
    group.add_argument(
        "--panel-anchor",
        choices=("head", "world"),
        default="head",
        help=(
            "head: the panel stays in front of the head. world: it stays where "
            "the head first faced (default: head)"
        ),
    )
    group.add_argument(
        "--panel-distance",
        type=_positive_float,
        default=0.9,
        metavar="M",
        help="metres from the head to the panel (default: 0.9)",
    )
    group.add_argument(
        "--panel-width",
        type=_positive_float,
        default=0.6,
        metavar="M",
        help="width of the panel in metres (default: 0.6)",
    )
    group.add_argument(
        "--xr-wait",
        type=int,
        default=60,
        metavar="S",
        help=(
            "seconds to wait for the headset to connect; 0 does not wait and a "
            "negative value waits until Ctrl+C (default: 60)"
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m isaaccapture_examples.teleop_viz",
        description=_DESCRIPTION,
        epilog=_inputs_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--view", choices=list(VIEWS), required=True, help="what to look at"
    )
    parser.add_argument(
        "--input",
        metavar="NAME",
        help=(
            "device that feeds the view, listed below (default: the view's first). "
            "The gripper view takes several, as in controller,keyboard: it starts "
            "on the first and switches between them while it runs"
        ),
    )
    parser.add_argument(
        "--plugin-dir",
        action="append",
        default=[],
        metavar="DIR",
        help="extra directory to search for device plugins (repeatable)",
    )
    mcap = parser.add_mutually_exclusive_group()
    mcap.add_argument(
        "--record",
        type=Path,
        metavar="FILE",
        help="also record the live session to this MCAP file",
    )
    mcap.add_argument(
        "--replay",
        type=Path,
        metavar="FILE",
        help="show this MCAP recording instead of a live device, then stop",
    )
    parser.add_argument(
        "--loop", action="store_true", help="with --replay: start over at the end"
    )
    parser.add_argument(
        "--frames", type=_positive_int, metavar="N", help="stop after N frames"
    )
    parser.add_argument(
        "--duration", type=_positive_float, metavar="S", help="stop after S seconds"
    )
    parser.add_argument(
        "--fps",
        type=_rate,
        metavar="HZ",
        help=(
            "frame rate of the loop; 0 runs unpaced (default: 60 live, the "
            "recording's own rate in a replay)"
        ),
    )
    parser.add_argument(
        "--status",
        choices=("text", "json"),
        default="text",
        help=(
            "status line format on stdout; json writes one object per line and "
            "nothing else (default: text)"
        ),
    )
    parser.add_argument(
        "--status-every",
        type=_positive_int,
        default=60,
        metavar="N",
        help="report the first frame, then every Nth (default: 60)",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="viser bind address; 127.0.0.1 keeps it local (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port", type=int, default=8080, help="viser port (default: 8080)"
    )
    _add_headset_arguments(parser)
    for module in VIEWS.values():
        module.add_arguments(parser)
    CloudXRLauncher.add_launcher_arguments(parser)
    return parser


def usage_error(message: str) -> NoReturn:
    """Print usage and ``message`` to stderr, then exit with status 2."""
    build_parser().error(message)


def parse(argv: list[str]) -> argparse.Namespace:
    """Parse ``argv`` (program name first) and settle ``--input`` for the view."""
    parser = build_parser()
    args = parser.parse_args(argv[1:])
    if args.loop and args.replay is None:
        parser.error("--loop needs --replay")
    if args.headset and args.replay is not None:
        parser.error("--headset shows a live session; --replay is desktop only")
    if args.replay is not None and not args.replay.is_file():
        parser.error(f"--replay {args.replay}: no such file")
    if args.hand_input is not None and args.view != "body":
        parser.error("--hand-input applies to --view body only")
    module = VIEWS[args.view]
    inputs = module.INPUTS
    if args.input is None:
        args.input = next(iter(inputs))
    # A view that sets SEVERAL_INPUTS takes a comma-separated list and splits
    # it itself; one that defines check_arguments(args) names what else is wrong.
    several = getattr(module, "SEVERAL_INPUTS", False)
    for name in args.input.split(",") if several else [args.input]:
        if name not in inputs:
            parser.error(
                f"--view {args.view} has no input {name!r}; "
                f"choose from: {', '.join(inputs)}"
            )
    problem = getattr(module, "check_arguments", lambda _args: None)(args)
    if problem is not None:
        parser.error(problem)
    return args


def build_view(args: argparse.Namespace) -> View:
    """The view ``args`` selects. Raises ``MissingPluginError``."""
    return VIEWS[args.view].build(args, replay=args.replay is not None)
