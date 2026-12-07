#!/usr/bin/env python

# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Time-align one kept episode and publish the aligned copy beside its session.

The raw session is only read. The episode's stored continuity evidence comes from its manifest, and which
sources have a qualified event time from the episode's own ``timing`` attribute; an episode that lacks either is
refused with the reason, never assumed good. When the head-camera extrinsics file the session carries states
the camera's lag, it is taken off the cameras' times before pictures are paired with tracking; the line printed
on success says how much was taken off, or that nothing was.

Usage (from any directory outside ``egocap`` itself)::

    <egocap>/.venv/bin/python recording/tools/align_episode.py SESSION_DIR --episode N --index-source NAME \
        [--manifest-session DIR] [--manifest-episode N] [--aligned-session DIR] [--downsample K]

``--manifest-session`` is where the episode's manifest lives when that is not ``SESSION_DIR`` (a routed
episode's manifest stays in the session it was recorded in), and ``--manifest-episode`` its index there when that
differs from ``--episode`` (a routed episode sits under its slot). The manifest is used only if it describes
exactly this finalized, kept episode. Exit status 0 means the aligned episode was
published; 1 means it was refused (the same input is refused every time); 2 means the manifest could not be read
(retry later); 3 means the session carries a file written in a layout newer than this software reads (the take
is aligned once the software is updated). The reason is on stderr.
"""

import argparse
import sys
from pathlib import Path

from egocap.recording.aligned_writer import AlignedWriteError, NewerLayoutError, align_kept_episode
from egocap.recording.alignment import AlignmentError
from egocap.recording.episode_layout import manifest_path, read_manifest

#: The exit statuses a caller acts on. A refusal is the same for the same input under any build; the other two
#: are not the take's fault and are worth trying again: later, or once the software is updated.
REFUSED = 1
MANIFEST_UNREADABLE = 2
NEWER_SOFTWARE_NEEDED = 3


def main(argv: list[str] | None = None) -> int:
    """Align the named episode and report the result; returns the process exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("session", type=Path, help="the raw session directory holding episode_N")
    parser.add_argument("--episode", type=int, required=True, help="the episode's index in that directory")
    parser.add_argument("--index-source", required=True, help="the camera whose frames define the timeline")
    parser.add_argument("--manifest-session", type=Path, help="the session whose manifest describes the episode")
    parser.add_argument(
        "--manifest-episode",
        type=int,
        help="the episode's index in that session's manifests, when it differs from --episode (a routed episode)",
    )
    parser.add_argument("--aligned-session", type=Path, help="where to publish (default: <session>_aligned)")
    parser.add_argument("--downsample", type=int, default=1, help="keep every K-th index frame (default 1)")
    args = parser.parse_args(argv)

    # The manifest carries the continuity evidence; without a readable one the episode cannot be vouched for.
    try:
        manifest_episode = args.episode if args.manifest_episode is None else args.manifest_episode
        manifest = read_manifest(manifest_path(args.manifest_session or args.session, manifest_episode))
    except (OSError, ValueError) as exc:
        print(f"cannot read the episode's manifest: {exc}", file=sys.stderr)
        return MANIFEST_UNREADABLE
    try:
        aligned = align_kept_episode(
            args.session,
            args.episode,
            args.index_source,
            manifest,
            aligned_session=args.aligned_session,
            downsample=args.downsample,
        )
    except NewerLayoutError as exc:
        # Said in the same words as a refusal, under a status of its own: whoever runs this must not put the
        # take aside for good, since the build the sentence asks for aligns it.
        print(f"not aligned: {exc}", file=sys.stderr)
        return NEWER_SOFTWARE_NEEDED
    except (AlignedWriteError, AlignmentError) as exc:
        print(f"not aligned: {exc}", file=sys.stderr)
        return REFUSED
    kept, total = int(aligned.valid_indices.sum()), len(aligned.valid_indices)
    # Said either way: a take aligned without the lag looks the same in every other respect.
    lag = f"{aligned.camera_lag_s * 1000.0:.1f} ms of" if aligned.camera_lag_s else "no"
    # Named only when a measurement placed a camera against the head camera.
    offsets = "".join(
        f", {offset * 1000.0:+.1f} ms more off {camera}"
        for camera, offset in sorted(aligned.camera_offsets_s.items())
    )
    print(f"aligned episode_{args.episode}: {kept} of {total} frames, {lag} camera lag taken off{offsets}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
