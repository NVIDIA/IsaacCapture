# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import argparse
import os
import sys
from pathlib import Path

from . import storage
from .document import MeshDocument, State


def main() -> int:
    parser = argparse.ArgumentParser(description="Local tactile metadata editor")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--metadata", help="Metadata JSON or SOMA .tlay path")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--soma",
        action="store_true",
        help="Edit a SOMA mesh (default). First use may download SOMA-X assets.",
    )
    mode.add_argument(
        "--hand-skeleton",
        dest="soma",
        action="store_false",
        help="Edit an OpenXR hand-skeleton layout.",
    )
    parser.set_defaults(soma=True)
    parser.add_argument(
        "--soma-assets",
        type=Path,
        help="Use this local directory instead of SOMA_ASSETS or automatic download.",
    )
    parser.add_argument("--side", choices=("left", "right"))
    parser.add_argument("--urdf", help="URDF path")
    args = parser.parse_args()
    if not args.soma and args.soma_assets is not None:
        parser.error("--soma-assets cannot be used with --hand-skeleton")
    args.soma_assets = args.soma_assets or os.getenv("SOMA_ASSETS") or None
    try:
        from .ui import Editor

        state = State()
        if args.metadata:
            path = Path(args.metadata).expanduser().resolve()
            document = storage.load(path)
            if args.soma != isinstance(document, MeshDocument):
                parser.error(
                    "Use --hand-skeleton to open hand-skeleton JSON"
                    if args.soma
                    else "Remove --hand-skeleton to open SOMA metadata"
                )
            state.replace(document, str(path))
        elif args.soma:
            from isaaccapture.tactile import soma_hand_asset_ref

            state.document = MeshDocument(soma_hand_asset_ref(args.side or "left"))
        Editor(state, args).run()
        return 0
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
