# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``egocap-to-human1m``: the same operations as the Python API, reporting JSON on stdout."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .convert import convert, inspect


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
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            report = inspect(args.source[0] if len(args.source) == 1 else args.source, metadata=args.metadata)
        else:
            report = convert(
                args.source[0] if len(args.source) == 1 else args.source,
                args.output,
                metadata=args.metadata,
                camera_timing=args.camera_timing,
            )
    except (ValueError, OSError, RuntimeError) as error:
        print(f"egocap-to-human1m: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(report.to_json())
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
