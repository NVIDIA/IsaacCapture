# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One episode of a shard: numeric reads and scans, video references and metadata."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import data_sources, schema
from . import _columns
from .errors import ShardFormatError

if TYPE_CHECKING:
    from ..acquisition import CameraTiming
    from ._columns import Field
    from .shard import EpisodeRef, Shard

#: Episode-table columns that describe layout rather than the episode.
_KEYS = ("index", "episode_index", "frame_index")
#: Stand-in for a null in a row key, distinct from any valid index.
_NULL_KEY = -9
_STRUCTURAL = ("data/", "meta/", "videos/", "camera_model/", "camera_intrinsics", "camera_extrinsics/", "dataset_")


@dataclass(frozen=True)
class VideoRef:
    """Where one view's video of an episode lives. Nothing here is probed or decoded.

    ``start_s`` is inclusive and ``end_s`` exclusive on the MP4's own presentation timeline; ``frame_count`` is the
    number of images the episode segment should present; the other declarations are ``None`` when absent."""

    name: str
    filename: Path
    start_s: float
    end_s: float
    frame_count: int
    width: int | None
    height: int | None
    fps: float | None
    codec: str | None
    _shard: Any = field(default=None, repr=False, compare=False)
    _where: Any = field(default=None, repr=False, compare=False)

    def timestamps(self) -> np.ndarray:
        """Presentation times in seconds of the segment's pictures (``float64``, the MP4's own time origin).

        Read from container packet timing without decoding pixels; needs PyAV and opens the MP4."""
        from . import video

        return video.timestamps(self)

    def read_frame(self, frame: int) -> np.ndarray:
        """The RGB ``uint8`` picture ``(H, W, 3)`` at the zero-based episode ordinal ``frame``."""
        from . import video

        return video.read_frame(self, frame)

    def read(self, first_frame: int = 0, num_frames: int | None = None) -> np.ndarray:
        """RGB ``uint8`` pictures ``(N, H, W, 3)``; ranges follow ``Episode.read``."""
        from . import video

        return video.read(self, first_frame, num_frames)

    def scan(self, first_frame: int = 0, num_frames: int | None = None, *, batch_size: int = 32):
        """Sequential batches of at most ``batch_size`` pictures from one decoder; arguments checked early."""
        from . import video

        return video.scan(self, first_frame, num_frames, batch_size=batch_size)


def _int_arg(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


class Episode:
    """Read access to one episode. Obtain it from ``Shard.open_episode``."""

    def __init__(self, shard: Shard, row: int, ref: EpisodeRef) -> None:
        self.shard, self.ref, self._row = shard, ref, row
        self.frame_count = ref.frame_count
        self.unavailable: frozenset[str] = shard._unavailable[row]
        self._where = {"episode": ref.episode_index, "episode_id": ref.episode_id}
        self._path = shard.path / schema.DATA_PATH.format(chunk_index=ref.data_chunk, file_index=ref.data_file)
        self.observations: Mapping[str, Field] = shard._fields(self.unavailable)
        self._videos: Mapping[str, VideoRef] | None = None

    @property
    def camera_timing(self) -> Mapping[str, CameraTiming] | None:
        """Each original camera's timing summary keyed by source name, or None for a shard without the optional
        acquisition file. A shard whose file has no row for this episode gives an empty mapping.

        Opens no video. A damaged file raises ``AcquisitionError`` here and nowhere else."""
        found = self.shard.camera_timing_of(self.ref.episode_id)
        return None if found is None else MappingProxyType(found)

    def __enter__(self) -> Episode:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    # -- numeric rows --------------------------------------------------------------------------------------------
    def _window(self, first_frame: int, num_frames: int | None) -> tuple[int, int]:
        first = _int_arg(first_frame, "first_frame")
        if first < 0 or first > self.frame_count:
            raise ValueError(
                f"first_frame {first} is outside the episode's {self.frame_count} frames {self._where}"
            )
        count = self.frame_count - first if num_frames is None else _int_arg(num_frames, "num_frames")
        if count < 0 or first + count > self.frame_count:
            raise ValueError(
                f"frames {first}..{first + count} exceed the episode's {self.frame_count} frames {self._where}"
            )
        return first, count

    def _names(self, observations: Sequence[str] | None) -> list[str]:
        if observations is None:
            return list(self.observations)
        if isinstance(observations, str):
            raise ValueError("observations must be a sequence of names, not a string")
        observations = list(observations)
        unknown = [n for n in observations if n not in self.observations]
        if unknown:
            hint = " (videos are in episode.videos)" if any(n in self.shard.video_names for n in unknown) else ""
            raise ValueError(f"unknown observations {unknown}{hint}")
        return list(dict.fromkeys(observations))

    def read(
        self, first_frame: int = 0, num_frames: int | None = None, *, observations: Sequence[str] | None = None
    ) -> dict[str, np.ndarray]:
        """Arrays of ``num_frames`` frames from the zero-based episode-local ``first_frame``.

        ``observations`` selects fields (default every non-video field). Arrays share the frame order and leading
        dimension; a field the episode declares nullable (unavailable) is a masked array, whose entries are masked
        where it is unavailable or null; a null in any other field raises.
        A range outside the episode raises ``ValueError``."""
        first, count = self._window(first_frame, num_frames)
        names = self._names(observations)
        return self._read(first, count, names)

    def _where_for(self, first: int, count: int) -> dict[str, Any]:
        return {"shard": self.shard.path, **self._where, "frames": f"{first}..{first + count}"}

    def _read(self, first: int, count: int, names: list[str]) -> dict[str, np.ndarray]:
        fields = [self.observations[n] for n in names]
        if count == 0:
            return {f.name: _columns.empty(f) for f in fields}
        where = self._where_for(first, count)
        columns = self._columns(fields, where)
        table = self.shard.read_rows(self._path, self.ref.dataset_from + first, count, columns, where)
        return self._convert(table, fields, first, where)

    def _columns(self, fields: Sequence[Field], where: dict[str, Any]) -> list[str]:
        """The stored columns to read: the row keys used to verify the selection, then the fields present."""
        present = set(self.shard.file_columns(self._path))
        missing = [k for k in _KEYS if k not in present]
        if missing:
            raise ShardFormatError(f"the data file lacks the row keys {missing}", **where)
        return list(dict.fromkeys([*_KEYS, *(f.name for f in fields if f.name in present)]))

    def _verify_keys(self, table, first: int, where: dict[str, Any]) -> None:
        """Raise unless ``table`` holds exactly this episode's consecutive rows starting at frame ``first``."""
        count = table.num_rows
        keys = {k: table.column(k).fill_null(_NULL_KEY).to_numpy(zero_copy_only=False) for k in _KEYS}
        expected = {
            "index": self.ref.dataset_from + first + np.arange(count),
            "episode_index": np.full(count, self.ref.episode_index),
            "frame_index": first + np.arange(count),
        }
        for key, want in expected.items():
            bad = np.flatnonzero(keys[key] != want)
            if len(bad):
                at = int(bad[0])
                raise ShardFormatError(
                    f"the rows read for this episode do not belong to it: {key} is {int(keys[key][at])} at "
                    f"episode frame {first + at}, expected {int(want[at])}",
                    **where,
                )

    def _convert(self, table, fields: Sequence[Field], first: int, where: dict[str, Any]) -> dict[str, np.ndarray]:
        """Arrays for ``fields`` from a table of consecutive rows starting at episode frame ``first``."""
        count = table.num_rows
        self._verify_keys(table, first, where)
        out: dict[str, np.ndarray] = {}
        names = set(table.schema.names)
        for f in fields:
            loc = {**where, "field": f.name}
            if f.name not in names:
                if f.name not in self.unavailable:
                    raise ShardFormatError(f"the data file lacks {f.name}", **where)
                data = np.zeros((count, *f.shape), dtype=f.dtype)
                out[f.name] = np.ma.MaskedArray(data, mask=np.ones(data.shape, dtype=bool))
                continue
            column = table.column(f.name)
            if f.name in self.unavailable:
                if column.null_count != count:
                    raise ShardFormatError(f"{f.name} is declared unavailable but stores values", **loc)
                data = np.zeros((count, *f.shape), dtype=f.dtype)
                out[f.name] = np.ma.MaskedArray(data, mask=np.ones(data.shape, dtype=bool))
            else:
                out[f.name] = _columns.to_numpy(column, f, location=loc)
        return out

    def scan(
        self,
        first_frame: int = 0,
        num_frames: int | None = None,
        *,
        observations: Sequence[str] | None = None,
        batch_size: int = 1024,
    ) -> Iterator[dict[str, np.ndarray]]:
        """The same dictionary as ``read``, in consecutive batches of at most ``batch_size`` frames.

        Arguments are checked at the call. Batches are independent arrays that stay valid after the iterator
        advances."""
        size = _int_arg(batch_size, "batch_size")
        if size <= 0:
            raise ValueError("batch_size must be positive")
        first, count = self._window(first_frame, num_frames)
        names = self._names(observations)
        return self._batches(first, count, size, names)

    def _batches(self, first: int, count: int, size: int, names: list[str]) -> Iterator[dict[str, np.ndarray]]:
        fields = [self.observations[n] for n in names]
        if count == 0:
            return
        where = self._where_for(first, count)
        columns = self._columns(fields, where)
        begin = first
        for table in self.shard.iter_rows(self._path, self.ref.dataset_from + first, count, columns, where, size):
            yield self._convert(table, fields, begin, {**where, "frames": f"{begin}..{begin + table.num_rows}"})
            begin += table.num_rows

    # -- videos ----------------------------------------------------------------------------------------------
    @property
    def videos(self) -> Mapping[str, VideoRef]:
        """One immutable ``VideoRef`` per view, keyed by the full feature name. Reads metadata only."""
        if self._videos is None:
            shard, row = self.shard, self._row
            out = {}
            for name in shard.video_names:
                where = {"shard": shard.path, **self._where, "view": name}
                c = shard._columns
                keys = [
                    f"videos/{name}/{k}" for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
                ]
                missing = [k for k in keys if k not in c]
                if missing:
                    raise ShardFormatError(f"the episode table lacks {missing}", **where)
                chunk, file, start, end = (c[k][row] for k in keys)
                ints = all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (chunk, file))
                times = all(isinstance(v, (int, float)) and math.isfinite(v) for v in (start, end))
                if not (ints and times and start < end):
                    raise ShardFormatError(
                        f"the video locator is null or invalid: chunk {chunk}, file {file}, "
                        f"interval [{start}, {end})",
                        **where,
                    )
                feature = shard.features[name]
                height, width = (feature.get("shape") or [None, None, None])[:2]
                info = feature.get("info") or {}
                out[name] = VideoRef(
                    name=name,
                    filename=shard.path
                    / schema.VIDEO_PATH.format(video_key=name, chunk_index=chunk, file_index=file),
                    start_s=float(start),
                    end_s=float(end),
                    frame_count=self.frame_count,
                    width=width,
                    height=height,
                    fps=info.get("video.fps"),
                    codec=info.get("video.codec"),
                    _shard=shard,
                    _where=where,
                )
            self._videos = MappingProxyType(out)
        return self._videos

    @property
    def reference_view(self) -> str | None:
        """The full key of ``main`` (mono) or ``main_left`` (stereo), or None when the shard has neither."""
        for view in ("main", "main_left"):
            if schema.IMAGE_PREFIX + view in self.videos:
                return schema.IMAGE_PREFIX + view
        return None

    # -- metadata --------------------------------------------------------------------------------------------
    @property
    def raw(self) -> dict[str, Any]:
        """This episode's row of the episode table, exactly as stored."""
        return {k: v[self._row] for k, v in self.shard._columns.items()}

    @property
    def metadata(self) -> dict[str, Any]:
        """Descriptive fields of the episode table, plus the task, environment, scene and physical IDs of its first
        stored row (read from the data file, one row, only when this is accessed)."""
        out = {k: v for k, v in self.raw.items() if not k.startswith(_STRUCTURAL) and k != "length"}
        if self.frame_count:
            names = ("task_index", "environment_index", "scene_index", "scene_id", "collector_id")
            where = self._where_for(0, 1)
            have = set(self.shard.file_columns(self._path))
            wanted = [n for n in names if n in have]
            columns = [*self._columns([], where), *wanted]
            table = self.shard.read_rows(self._path, self.ref.dataset_from, 1, columns, where)
            self._verify_keys(table, 0, where)
            first = {n: table.column(n)[0].as_py() for n in wanted}
            for index_name, table_name, column in (
                ("task_index", "tasks", "task"),
                ("environment_index", "environments", "environment"),
                ("scene_index", "scenes", "scene"),
            ):
                out[column] = self.shard.labels(table_name, column).get(first.get(index_name))
            out["scene_id"], out["collector_id"] = first.get("scene_id"), first.get("collector_id")
        return out

    @property
    def calibration(self) -> dict[str, Any]:
        """Camera models, ordered intrinsic parameters and fixed transforms. A null calibration stays ``None``."""
        raw, views, extrinsics = self.raw, {}, {}
        for name in self.shard.video_names:
            suffix = name.removeprefix(schema.IMAGE_PREFIX)
            if f"camera_model/{suffix}" not in raw:
                continue
            values = raw.get(f"camera_intrinsics/{suffix}")
            views[name] = {
                "model": raw[f"camera_model/{suffix}"],
                "parameter_names": raw.get(f"camera_intrinsics_parameter_names/{suffix}"),
                "intrinsics": None if values is None else np.asarray(values, dtype=np.float64),
            }
        for key, value in raw.items():
            if key.startswith("camera_extrinsics/"):
                extrinsics[key.removeprefix("camera_extrinsics/")] = (
                    None if value is None else np.asarray(value, dtype=np.float64).reshape(4, 4)
                )
        return {"views": views, "extrinsics": extrinsics}

    @property
    def annotations(self) -> dict[str, Any]:
        """The annotation tier, the episode's task labels and every stored subtask occurrence with its columns."""
        raw = self.raw
        occurrences = []
        for number, row in enumerate(self.shard.subtasks_of(self.ref.episode_index)):
            row.pop("episode_index", None)
            occurrences.append({"occurrence": number, **row})
        return {"tier": raw.get("annotation_tier"), "tasks": raw.get("tasks"), "occurrences": occurrences}

    @property
    def capabilities(self) -> dict[str, Any]:
        """What this episode provides: layout, views, annotation tier and fields it declares unavailable."""
        return {
            "layout": self.shard.info.get("delivery_layout"),
            "views": list(self.videos),
            "reference_view": self.reference_view,
            "annotation_tier": self.raw.get("annotation_tier"),
            "unavailable_fields": sorted(self.unavailable),
            "extensions": {
                k: v for k, v in (self.shard.info.get(schema.EXTENSION_KEY) or {}).items() if k != data_sources.KEY
            },
        }
