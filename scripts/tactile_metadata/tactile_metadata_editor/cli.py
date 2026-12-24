# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import argparse
import os
import sys
from pathlib import Path

from . import storage
from .document import State


def main() -> int:
    parser = argparse.ArgumentParser(description="Local tactile metadata editor")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--metadata", help="Metadata JSON or SOMA .tlay path")
    parser.add_argument(
        "--soma",
        action="store_true",
        help="Edit a SOMA mesh. First use may download SOMA-X assets.",
    )
    parser.add_argument(
        "--soma-assets",
        type=Path,
        help="Select SOMA mode and use this local directory instead of SOMA_ASSETS or automatic download",
    )
    parser.add_argument("--side", choices=("left", "right"))
    parser.add_argument("--urdf", help="URDF path")
    args = parser.parse_args()
    try:
        from .ui import Editor

        state = State()
        if (
            args.soma
            or args.soma_assets
            or (args.metadata and args.metadata.lower().endswith(".tlay"))
        ):
            from .soma_editor import SomaEditor

            if args.urdf:
                parser.error("--urdf is only available for hand-skeleton layouts")
            root = args.soma_assets or os.getenv("SOMA_ASSETS") or None
            SomaEditor(state, args, root).run()
            return 0
        args.side = args.side or "left"
        if args.metadata:
            path = Path(args.metadata).expanduser().resolve()
            state.replace(storage.load(path), str(path))
        Editor(state, args).run()
        return 0
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
