# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``egocap-to-human1m``: the same operations as the Python API, reporting JSON on stdout."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import sources
from .convert import convert, inspect


def _hand_source_options(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    group = parser.add_argument_group("hand source", "how the stored hand poses were produced; never inferred")
    group.add_argument("--hand-model-name", help="name of the model that produced the hands (needs a version)")
    group.add_argument("--hand-model-version", help="exact version string of that model")
    group.add_argument("--hand-unknown", action="store_true", help="declare the hand source investigated and unknown")
    return parser


def _declared(args: argparse.Namespace) -> dict | None:
    """The hand-source declaration the options give, or ``None`` when they give none."""
    model = sources.hands_model(args.hand_model_name, args.hand_model_version)
    if model is not None and args.hand_unknown:
        raise ValueError("give a hand model or --hand-unknown, not both")
    return sources.hands_unknown() if args.hand_unknown else model


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="egocap-to-human1m", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect", help="inventory finalized takes; writes nothing")
    p.add_argument("source", nargs="+")
    p.add_argument("--metadata")
    p = sub.add_parser("convert", help="convert takes to a Human-1M delivery")
    p.add_argument("source", nargs="+")
    p.add_argument("--metadata", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--camera-timing", action="store_true", help="add each shard's camera timing summary (default off)")
    _hand_source_options(p)
    p = sub.add_parser(
        "edit",
        help="copy a shard with its hand source set or removed; a dry run unless --apply",
    )
    p.add_argument("shard")
    p.add_argument("--output", required=True)
    p.add_argument("--apply", action="store_true", help="write the copy; without it only the change is reported")
    _hand_source_options(p).add_argument(
        "--remove-hand-source", action="store_true", help="remove the shard's hand source declaration"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            report = inspect(args.source[0] if len(args.source) == 1 else args.source, metadata=args.metadata)
        elif args.command == "edit":
            assignment = sources.REMOVE if args.remove_hand_source else _declared(args)
            if assignment is None or (args.remove_hand_source and _declared(args) is not None):
                parser.error("edit needs exactly one of a hand model, --hand-unknown or --remove-hand-source")
            report = sources.edit(args.shard, args.output, assignment, apply=args.apply)
        else:
            report = convert(
                args.source[0] if len(args.source) == 1 else args.source,
                args.output,
                metadata=args.metadata,
                camera_timing=args.camera_timing,
                data_sources=_declared(args),
            )
    except (ValueError, OSError, RuntimeError) as error:
        print(f"egocap-to-human1m: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(report.to_json())
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
