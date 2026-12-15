# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The one definition of the Human-1M v1.7.1 data columns, path templates and feature declarations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

CODEBASE_VERSION = "v3.0"
DATA_FORMAT_VERSION = "v1.7.1"
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
EPISODES_PATH = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
DICTIONARY_DIR = "meta/chunk_000"
HAND_JOINTS = 21
SIDES = ("left", "right")
IMAGE_PREFIX = "observation.images."
LAYOUTS = ("collection", "packaging")
CODECS = ("h264", "h265")
CAPTURE_PRIVACY = ("public", "private")
ENVIRONMENT_CATEGORIES = (
    "Studio/workbench",
    "Household",
    "Industrial workspace",
    "Logistics floor",
    "Commercial kitchen",
    "Retail/merchandising floor",
    "Workshop/on-site repair",
    "Service counter/care",
    "Agriculture",
)
MAX_GOP = 16
MAX_CRF = 18.0
MAX_SHARD_HOURS = 50.0
MAX_JOINT_RANGE_M = 5.0
NO_SUBTASK = -1
ANNOTATION_TIERS = ("T1", "T1_T2")


@dataclass(frozen=True)
class Column:
    """One observation column: Parquet kind and, for a vector, its length."""

    name: str
    kind: str
    length: int | None = None

    @property
    def feature_shape(self) -> list[int]:
        return [self.length] if self.length else [1]


#: The ten fields a caller supplies for every observation, by schema name.
SUPPLIED_COLUMNS: tuple[Column, ...] = (
    Column("observation.state.camera_position", "float32", 3),
    Column("observation.state.camera_rotation", "float32", 4),
    *(
        c
        for side in SIDES
        for c in (
            Column(f"observation.state.hand_{side}_cam", "float32", HAND_JOINTS * 3),
            Column(f"observation.state.hand_{side}_cam_rotation", "float32", HAND_JOINTS * 4),
            Column(f"{side}_hand_mask", "int64"),
            Column(f"{side}_hand_confidence", "float32"),
        )
    ),
)
#: The context columns the writer fills.
CONTEXT_COLUMNS: tuple[Column, ...] = (
    Column("index", "int64"),
    Column("episode_index", "int64"),
    Column("frame_index", "int64"),
    Column("timestamp", "float32"),
    Column("task_index", "int64"),
    Column("subtask_index", "int64"),
    Column("environment_index", "int64"),
    Column("scene_index", "int64"),
    Column("scene_id", "string"),
    Column("collector_id", "string"),
)
SUPPLIED_NAMES = frozenset(c.name for c in SUPPLIED_COLUMNS)
#: Fields an episode may declare unavailable: stored as real nulls, never as a placeholder value. Everything else
#: is required of every frame.
OMITTABLE_FIELDS = frozenset(f"{side}_hand_{kind}" for side in SIDES for kind in ("mask", "confidence"))
#: Episode-table column and ``info.json`` key of the availability extension, present only when some episode
#: of the shard declares a field unavailable.
UNAVAILABLE_COLUMN = "unavailable_fields"
EXTENSION_KEY = "isaac_capture_extensions"
EXTENSION_VERSION = 1
#: ``info.json`` extension entry present, and true, when the shard holds mock (synthetic) data.
MOCK_DATA_KEY = "recorded_with_mock_data"


def calibration_column(name: str, length: int) -> Column:
    """An observation column declared through ``config.calibration_features`` (float64 list)."""
    return Column(name, "float64", length)


def arrow_schema(extra: tuple[Column, ...] = ()) -> Any:
    """The data Parquet's Arrow schema: context columns, supplied fields, then declared calibration columns."""
    import pyarrow as pa

    kinds = {"int64": pa.int64(), "float32": pa.float32(), "float64": pa.float64(), "string": pa.large_string()}
    cols = (*CONTEXT_COLUMNS, *SUPPLIED_COLUMNS, *extra)
    return pa.schema(
        [pa.field(c.name, pa.list_(kinds[c.kind], c.length) if c.length else kinds[c.kind]) for c in cols]
    )


def features(
    views: dict[str, tuple[int, int, str]], fps: int, extra: tuple[Column, ...], declared: dict[str, Any]
) -> dict[str, Any]:
    """``meta/info.json`` features: every data column plus each view with its size and codec."""
    out: dict[str, Any] = {
        c.name: {"dtype": c.kind, "shape": c.feature_shape, "names": None}
        for c in (*CONTEXT_COLUMNS, *SUPPLIED_COLUMNS, *extra)
    }
    for name, descriptor in declared.items():
        out[name] = {
            **out[name],
            **{k: v for k, v in descriptor.items() if k not in ("shape", "dtype", "per_frame")},
        }
    for key, (width, height, codec) in views.items():
        out[key] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channels"],
            "info": {"video.fps": fps, "video.codec": codec, "video.pix_fmt": "yuv420p"},
        }
    return out


def pandas_index_metadata(index_name: str, columns: list[str]) -> dict[bytes, bytes]:
    """Schema metadata that makes a Parquet table read as a Pandas frame indexed by ``index_name``."""
    meta = {
        "index_columns": [index_name],
        "column_indexes": [],
        "columns": [
            {
                "name": n,
                "field_name": n,
                "pandas_type": "object" if n == index_name else "int64",
                "numpy_type": "object" if n == index_name else "int64",
                "metadata": None,
            }
            for n in [*columns, index_name]
        ],
        "creator": {"library": "pyarrow", "version": "n/a"},
        "pandas_version": "2.0.0",
    }
    return {b"pandas": json.dumps(meta).encode()}
