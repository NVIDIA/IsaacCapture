# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command line of the viewer, and the registry of its views."""

import argparse
from typing import NoReturn

from isaaccapture.cloudxr import CloudXRLauncher

from .pipelines import hand
from .view import View

# A view module exports INPUTS (name -> InputSpec, the default first),
# add_arguments(parser) and build(args, *, replay) -> View.
VIEWS = {"hand": hand}

_DESCRIPTION = """\
Show an Isaac Capture input device live: in a browser, at the URL viser prints.

Pick what to look at with --view and which device feeds it with --input.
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
            f"  {spec.name:<10} {spec.summary}" for spec in module.INPUTS.values()
        ]
    return "\n".join(lines)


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
        help="device that feeds the view, listed below (default: the view's first)",
    )
    parser.add_argument(
        "--plugin-dir",
        action="append",
        default=[],
        metavar="DIR",
        help="extra directory to search for device plugins (repeatable)",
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
        default=60.0,
        metavar="HZ",
        help="frame rate of the loop; 0 runs unpaced (default: 60)",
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
    inputs = VIEWS[args.view].INPUTS
    if args.input is None:
        args.input = next(iter(inputs))
    elif args.input not in inputs:
        parser.error(
            f"--view {args.view} has no input {args.input!r}; "
            f"choose from: {', '.join(inputs)}"
        )
    return args


def build_view(args: argparse.Namespace) -> View:
    """The view ``args`` selects. Raises ``MissingPluginError``."""
    return VIEWS[args.view].build(args, replay=False)
