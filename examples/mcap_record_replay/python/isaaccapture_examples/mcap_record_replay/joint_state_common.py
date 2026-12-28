# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
from pathlib import Path

from .recording import channel_counts


def collection_ids(value: str) -> list[str]:
    ids = [item.strip() for item in value.split(",")]
    if not all(ids) or len(set(ids)) != len(ids):
        raise argparse.ArgumentTypeError("Expected distinct, nonempty collection IDs")
    return ids


def sample_counts(
    path: Path, collections: list[str] | None
) -> dict[str, tuple[int, int]]:
    counts = channel_counts(path)
    suffix = "/joint_state_tracked"
    if collections is None:
        collections = [
            topic.removesuffix(suffix) for topic in counts if topic.endswith(suffix)
        ]
    if not collections:
        raise ValueError(f"No tracked joint-state channels in {path}")
    result = {}
    for cid in collections:
        tracked = counts.get(cid + suffix, 0)
        if not tracked:
            raise ValueError(f"No tracked joint states for {cid!r} in {path}")
        result[cid] = counts.get(f"{cid}/joint_state", 0), tracked
    return result


def check_device(devices: dict[str, str], cid: str, device_id: str) -> None:
    if not device_id or devices.setdefault(cid, device_id) != device_id:
        raise ValueError(f"Unexpected device_id for {cid!r}: {device_id!r}")
