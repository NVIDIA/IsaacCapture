#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Says of a recorded take whether each camera's video was recorded corrected.

    uv run python tools/check_take_corrected.py <session>/episode_N
    uv run python tools/check_take_corrected.py <session>

Given a take's folder it checks that take; given a session's folder, every finished take in it. For each camera
whose video the take holds it prints one line: ``CORRECTED`` with the corrected picture's size and the lens model
the correction was built from, ``NOT CORRECTED`` for video recorded as the camera sent it, or ``UNKNOWN`` with the
reason when the take's records cannot say.

The answer is read from the take's own records, as every program here reads it
(``egocap.calibration.rectification_files``): a session whose video the capture stack corrected carries
``rectification.json``, and a take in the session it was recorded in that has none was recorded as received.
Nothing is written, and no video is opened.

Exit status: 0 when every camera of every take given is corrected, 1 when any is not or cannot be told, 2 when a
folder given is neither a finished take nor a session that holds one.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from egocap.calibration.rectification_files import (
    TAKE_OUTSIDE_SESSION,
    TakeRecordError,
    knows_how_recorded,
    recorded_rectification,
)

#: The exit statuses: every camera corrected, one that is not or cannot be told, and a folder that is no take.
ALL_CORRECTED, NOT_ALL_CORRECTED, NOT_A_TAKE = 0, 1, 2

#: The name of a finished take's folder. A take still being written has another name and is not checked.
_TAKE_DIR = re.compile(r"episode_(\d+)")
#: What a camera's video is named in a take, after the camera.
_VIDEO_SUFFIX = ".mp4"


class NotATake(ValueError):
    """A folder that is neither a finished take nor a session that holds one. The message is one sentence."""


def _take_index(directory: Path) -> int | None:
    """The number in a finished take's folder name, or None for a folder that is not named as one."""
    named = _TAKE_DIR.fullmatch(directory.name)
    return None if named is None else int(named.group(1))


def cameras_of(take: Path) -> list[str]:
    """The cameras whose video a take holds, by name."""
    return sorted(
        entry.name[: -len(_VIDEO_SUFFIX)]
        for entry in take.iterdir()
        if entry.name.endswith(_VIDEO_SUFFIX) and entry.is_file()
    )


def takes_in(directory: Path) -> list[Path]:
    """The finished takes a folder stands for: itself when it is one, else every one directly inside it, in
    the order they were recorded. ``NotATake`` for a folder that is neither, and for a take with no video."""
    if not directory.is_dir():
        raise NotATake(f"{directory} is not a folder")
    if _take_index(directory) is not None:
        takes = [directory]
    else:
        inside = [entry for entry in directory.iterdir() if entry.is_dir() and _take_index(entry) is not None]
        takes = sorted(inside, key=_take_index)
        if not takes:
            raise NotATake(f"{directory} is not a take (episode_N) and holds no finished take")
    for take in takes:
        # A folder named like a take that holds no video has no camera to answer for.
        if not cameras_of(take):
            raise NotATake(f"{take.name} holds no camera video (<camera>{_VIDEO_SUFFIX}), so it is not a take")
    return takes


def _size_words(size: Any) -> str:
    """A picture size a record states, as ``WxH``; said plainly when the record states none."""
    sized = isinstance(size, list) and len(size) == 2 and all(type(side) is int for side in size)
    return f"{size[0]}x{size[1]}" if sized else "a size its record does not state"


def _lens_words(model: Any) -> str:
    """The lens model a record says the correction was built from; said plainly when it states none."""
    return (
        f"a {model} lens" if isinstance(model, str) and model else "a lens whose model its record does not state"
    )


def camera_line(take: Path, camera: str) -> tuple[bool, str]:
    """Whether a take's video of ``camera`` was recorded corrected, and the line that says so. Reads files."""
    try:
        applied = recorded_rectification(take, camera)
    except TakeRecordError as unknown:
        # A record that cannot be read says nothing: it is never taken for "as received".
        return False, f"{camera}: UNKNOWN: {unknown}"
    if applied is None:
        return False, f"{camera}: NOT CORRECTED (recorded as received)"
    size, lens = _size_words(applied.get("image_size_wh")), _lens_words(applied.get("source_model"))
    return True, f"{camera}: CORRECTED to {size}, from {lens}"


def check_take(take: Path, out: TextIO) -> tuple[int, int]:
    """Print a take's name and a line for each of its cameras; how many cameras it has and how many of them
    were recorded corrected. Reads files."""
    cameras = cameras_of(take)
    # Named with its session, as given: a take's own name is the same in every session.
    print(f"{take.absolute().parent.name}/{take.name}", file=out)
    # A take copied or moved out of its session left the record of a corrected run behind: without it the take
    # would read as recorded as received, which nobody can know.
    if not knows_how_recorded(take):
        for camera in cameras:
            print(f"  {camera}: UNKNOWN: {TAKE_OUTSIDE_SESSION}", file=out)
        return len(cameras), 0
    corrected = 0
    for camera in cameras:
        is_corrected, line = camera_line(take, camera)
        corrected += is_corrected
        print(f"  {line}", file=out)
    return len(cameras), corrected


def _parser() -> argparse.ArgumentParser:
    """The command line: one or more folders, each a take or a session."""
    parser = argparse.ArgumentParser(
        prog="check_take_corrected.py",
        description=(
            "Say of a recorded take whether each camera's video was recorded corrected, from the take's own "
            "records. Prints one line for each camera: CORRECTED with the corrected picture's size and the lens "
            "model the correction was built from, NOT CORRECTED for video recorded as the camera sent it, or "
            "UNKNOWN with the reason. Reads only: nothing is written and no video is opened."
        ),
        epilog=(
            "Exit status: 0 when every camera of every take given is corrected, 1 when any is not or cannot be "
            "told, 2 when a folder given is neither a finished take nor a session that holds one."
        ),
    )
    parser.add_argument(
        "folder",
        nargs="+",
        type=Path,
        help="a take's folder (<session>/episode_N), or a session's folder to check every finished take in it",
    )
    return parser


def main(argv: Sequence[str] | None = None, out: TextIO | None = None, err: TextIO | None = None) -> int:
    """Check every folder given and return the exit status. Nothing is printed about any take when one of the
    folders is no take: a partial answer would read as the whole one."""
    out, err = out or sys.stdout, err or sys.stderr
    arguments = _parser().parse_args(argv)
    try:
        takes = [take for folder in arguments.folder for take in takes_in(folder)]
    except NotATake as refused:
        print(f"error: {refused}", file=err)
        return NOT_A_TAKE
    except OSError as unreadable:
        # A folder nobody may list is no take to answer for either.
        print(f"error: a folder given could not be read ({type(unreadable).__name__})", file=err)
        return NOT_A_TAKE
    cameras = corrected = 0
    for take in takes:
        counted, found = check_take(take, out)
        cameras, corrected = cameras + counted, corrected + found
    take_words = "1 take" if len(takes) == 1 else f"{len(takes)} takes"
    if corrected == cameras:
        print(f"Every camera of {take_words} was recorded corrected ({cameras} checked).", file=out)
        return ALL_CORRECTED
    missing = cameras - corrected
    print(f"{missing} of {cameras} camera videos in {take_words} are not known to be corrected.", file=out)
    return NOT_ALL_CORRECTED


if __name__ == "__main__":
    sys.exit(main())
