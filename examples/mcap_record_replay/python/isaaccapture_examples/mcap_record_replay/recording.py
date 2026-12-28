# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MCAP file helpers usable without viewer or OpenXR imports."""

from pathlib import Path

from mcap.reader import make_reader


def resolve_recording(path_arg, prefix):
    if path_arg:
        path = Path(path_arg)
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist")
        return path
    recordings = Path.cwd() / "recordings"
    candidates = list(recordings.glob(f"{prefix}_*.mcap"))
    if not candidates:
        raise FileNotFoundError(f"No {prefix}_*.mcap in {recordings}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def channel_counts(path: Path) -> dict[str, int]:
    # Live polls can repeat the last value. Count actual messages in the file.
    with path.open("rb") as stream:
        summary = make_reader(stream).get_summary()
    if not summary or not summary.statistics:
        raise ValueError(f"No MCAP statistics in {path}")
    counts = {}
    for key, channel in summary.channels.items():
        count = summary.statistics.channel_message_counts.get(key, 0)
        counts[channel.topic] = counts.get(channel.topic, 0) + count
    return counts
