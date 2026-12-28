# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Human-1M shard opened for reading: metadata, episode enumeration and file-level row access."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from .. import data_sources, schema
from ..acquisition import CAMERA_TIMING_PATH, AcquisitionFormatError, CameraTiming, read_camera_timing
from ._columns import Field, field_from_feature
from .errors import (
    AcquisitionError,
    AmbiguousIdentityError,
    ReaderError,
    ShardFormatError,
    StaleReferenceError,
    UnsupportedVersionError,
)

_DICTIONARIES = ("tasks", "environments", "scenes", "subtasks")


@dataclass(frozen=True)
class EpisodeRef:
    """A frozen, serializable reference to one episode of one shard.

    ``revision`` pins the shard's metadata and files as they were when the reference was taken; the other fields
    locate the episode's rows without reading them."""

    shard: str
    revision: str
    episode_index: int
    episode_id: str | None
    frame_count: int
    data_chunk: int
    data_file: int
    dataset_from: int
    dataset_to: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EpisodeRef:
        try:
            return cls(**{name: value[name] for name in cls.__dataclass_fields__})
        except KeyError as error:
            raise ReaderError(f"episode reference lacks {error.args[0]!r}") from error


def open_shard(path: str | Path) -> Shard:
    """Open the shard directory ``path`` (use it as a context manager to release cached file handles)."""
    return Shard(path)


def _positive(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class Shard:
    """The metadata of one shard; episodes are opened from references this object enumerates."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve()
        info_path = self.path / "meta" / "info.json"
        if not info_path.is_file():
            raise ShardFormatError("not a Human-1M shard: meta/info.json is missing", shard=self.path)
        raw = info_path.read_bytes()
        try:
            info = json.loads(raw)
        except ValueError as error:
            raise ShardFormatError(f"meta/info.json is not valid JSON: {error}", shard=self.path) from error
        if not isinstance(info, dict):
            raise ShardFormatError("meta/info.json is not a JSON object", shard=self.path)
        self.info: dict[str, Any] = info
        self._check_versions()
        features = self.info.get("features") or {}
        if not isinstance(features, dict):
            raise ShardFormatError("meta/info.json features is not a JSON object", shard=self.path)
        self.features: Mapping[str, Any] = MappingProxyType(features)
        self._lock = threading.RLock()
        self._files: dict[Path, Any] = {}
        self._bounds: dict[Path, tuple[list[int], list[int], int]] = {}  # row-group starts, ends, base index
        self._media: dict[Path, Any] = {}  # packet timing per video file, filled by the optional video module
        self._tables: dict[str, Any] = {}
        self._episode_files = sorted((self.path / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
        if not self._episode_files:
            raise ShardFormatError("the shard has no episode table", shard=self.path)
        self._columns = self._load_episodes()
        self._rows = len(self._columns["episode_index"])
        self.video_names: tuple[str, ...] = tuple(
            name for name, f in self.features.items() if isinstance(f, dict) and f.get("dtype") == "video"
        )
        self.revision = self._pin(raw)
        self._unavailable = [
            frozenset(names or ()) for names in self._columns.get(schema.UNAVAILABLE_COLUMN, [None] * self._rows)
        ]
        self._identities()
        every = frozenset().union(*self._unavailable) if self._unavailable else frozenset()
        self.observations: Mapping[str, Field] = self._fields(every)
        self._subtasks: dict[int, list[dict[str, Any]]] | None = None
        self._labels: dict[str, dict[Any, Any]] = {}
        self._timing: dict[str, dict[str, CameraTiming]] | Literal[False] | None = None  # False: no file

    # -- context -------------------------------------------------------------------------------------------
    def __enter__(self) -> Shard:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Drop cached Parquet handles and tables; the shard can still be used and reopens what it needs."""
        with self._lock:
            self._files.clear()
            self._tables.clear()
            self._bounds.clear()
            self._media.clear()
            self._subtasks = None
            self._labels.clear()
            self._timing = None

    # -- open ------------------------------------------------------------------------------------------------
    def _check_versions(self) -> None:
        if (problem := schema.version_problem(self.info)) is not None:
            malformed = any(
                schema.parse_version(self.info.get(key)) is None
                for key in ("codebase_version", "data_format_version")
            )
            error = ShardFormatError if malformed else UnsupportedVersionError
            raise error(problem, shard=self.path)
        for key, expected in (("data_path", schema.DATA_PATH), ("video_path", schema.VIDEO_PATH)):
            found = self.info.get(key)
            if found is not None and found != expected:
                raise UnsupportedVersionError(
                    f"{key} {found!r} is not supported; expected {expected!r}", shard=self.path
                )
        try:
            schema.mock_data(self.info)
        except ValueError as error:
            raise ShardFormatError(str(error), shard=self.path) from error
        version = (self.info.get(schema.EXTENSION_KEY) or {}).get(schema.UNAVAILABLE_COLUMN)
        if version is not None and (type(version) is not int or version != schema.UNAVAILABLE_FIELDS_VERSION):
            raise UnsupportedVersionError(
                f"{schema.EXTENSION_KEY}.{schema.UNAVAILABLE_COLUMN} version {version!r} is not supported",
                shard=self.path,
            )

    def _read_episode_table(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        try:
            tables = [pq.read_table(p) for p in self._episode_files]
            return pa.concat_tables(tables, promote_options="default") if len(tables) > 1 else tables[0]
        except (OSError, pa.ArrowException) as error:
            raise ShardFormatError(f"the episode table cannot be read: {error}", shard=self.path) from error

    def _load_episodes(self) -> dict[str, list[Any]]:
        table = self._read_episode_table()
        self._tables["episodes"] = table
        columns = table.to_pydict()
        for name in (
            "episode_index",
            "length",
            "dataset_from_index",
            "dataset_to_index",
            "data/chunk_index",
            "data/file_index",
        ):
            if name not in columns:
                raise ShardFormatError(f"the episode table lacks {name}", shard=self.path)
        return columns

    def _pin(self, info_bytes: bytes) -> str:
        """A digest of ``info.json`` and of the size and modification time of the metadata tables, dictionaries,
        data files and referenced video files. Media are stat-ed, never opened, and content is not hashed."""
        digest = hashlib.sha256(info_bytes)
        files = {*self._episode_files}
        files.update(
            (self.path / schema.DICTIONARY_DIR / f"{n}.parquet")
            for n in ("tasks", "environments", "scenes", "subtasks")
        )
        c = self._columns
        for chunk, file in {*zip(c["data/chunk_index"], c["data/file_index"], strict=True)}:
            if isinstance(chunk, int) and isinstance(file, int):  # a null is reported when the episode is opened
                files.add(self.path / schema.DATA_PATH.format(chunk_index=chunk, file_index=file))
        for name in self.video_names:
            keys = (f"videos/{name}/chunk_index", f"videos/{name}/file_index")
            if all(k in c for k in keys):
                for chunk, file in {*zip(c[keys[0]], c[keys[1]], strict=True)}:
                    if isinstance(chunk, int) and isinstance(file, int):
                        files.add(
                            self.path
                            / schema.VIDEO_PATH.format(video_key=name, chunk_index=chunk, file_index=file)
                        )
        files.add(self.path / CAMERA_TIMING_PATH)
        for path in sorted(files):
            rel = path.relative_to(self.path)
            try:
                stat = path.stat()
            except OSError:
                if path in self._episode_files or rel.parts[0] == "data":
                    raise ShardFormatError(f"{rel} cannot be read", shard=self.path) from None
                digest.update(f"{rel}:missing".encode())
                continue
            digest.update(f"{rel}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        return digest.hexdigest()

    def _identities(self) -> None:
        seen_index: set[int] = set()
        seen_id: dict[str, int] = {}
        ids = self._columns.get("episode_id", [None] * self._rows)
        for i, index in enumerate(self._columns["episode_index"]):
            if not _positive(index) or not _positive(self._columns["length"][i]):
                raise ShardFormatError(
                    f"episode table row {i} has an invalid episode_index or length", shard=self.path
                )
            if index in seen_index:
                raise AmbiguousIdentityError(f"episode_index {index} appears twice", shard=self.path)
            seen_index.add(index)
            if ids[i] is not None:
                if ids[i] in seen_id:
                    raise AmbiguousIdentityError(
                        f"episode_id {ids[i]!r} names episodes {seen_id[ids[i]]} and {index}", shard=self.path
                    )
                seen_id[ids[i]] = index
        self._by_index = {index: i for i, index in enumerate(self._columns["episode_index"])}

    @property
    def data_sources(self) -> dict[str, Any] | None:
        """A copy of the shard's declared ``data_sources`` (shared by every episode) without its storage version,
        or ``None`` when it declares none. Categories this reader does not know are kept as stored.

        Raises ``UnsupportedVersionError`` for an unsupported version and ``ShardFormatError`` for a malformed
        value; opening the shard and reading its episodes do not."""
        extensions = self.info.get(schema.EXTENSION_KEY) or {}
        if data_sources.KEY not in extensions:
            return None
        declared = extensions[data_sources.KEY]
        try:
            data_sources.check(declared)
        except data_sources.UnsupportedVersionError as error:
            raise UnsupportedVersionError(str(error), shard=self.path) from error
        except data_sources.DataSourcesError as error:
            raise ShardFormatError(str(error), shard=self.path) from error
        return {k: copy.deepcopy(v) for k, v in declared.items() if k != "version"}

    def _fields(self, unavailable: frozenset[str]) -> Mapping[str, Field]:
        out = {}
        for name, feature in self.features.items():
            try:
                field = field_from_feature(name, feature, unavailable) if isinstance(feature, dict) else None
            except ValueError as error:
                raise ShardFormatError(str(error), shard=self.path) from error
            if field is not None:
                out[name] = field
        return MappingProxyType(out)

    # -- metadata ----------------------------------------------------------------------------------------------
    @property
    def frame_count(self) -> int:
        """Observation rows across every episode, from the episode table."""
        return sum(self._columns["length"])

    @property
    def recorded_with_mock_data(self) -> bool:
        """Whether the shard says it holds mock data; a shard without the entry holds none."""
        return schema.mock_data(self.info)

    @property
    def tables(self) -> Mapping[str, Any]:
        """The metadata tables as Arrow tables (loaded on first use): ``episodes``, ``tasks``, ``environments``,
        ``scenes`` and ``subtasks``."""
        with self._lock:
            for name in ("episodes", *_DICTIONARIES):
                self._table(name)
            return MappingProxyType(dict(self._tables))

    def _table(self, name: str) -> Any:
        """One metadata table, read on first use."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        with self._lock:
            if name not in self._tables:
                if name == "episodes":
                    self._tables[name] = self._read_episode_table()
                else:
                    try:
                        self._tables[name] = pq.read_table(self.path / schema.DICTIONARY_DIR / f"{name}.parquet")
                    except (OSError, pa.ArrowException) as error:
                        raise ShardFormatError(
                            f"{name}.parquet cannot be read: {error}", shard=self.path
                        ) from error
            return self._tables[name]

    def episodes(self, filter: Callable[[EpisodeRef], bool] | None = None) -> Iterator[EpisodeRef]:  # noqa: A002
        """Frozen references to the shard's episodes, in stored order, from metadata only."""
        for i in range(self._rows):
            ref = self._ref(i)
            if filter is None or filter(ref):
                yield ref

    def _ref(self, i: int) -> EpisodeRef:
        c = self._columns
        ids = c.get("episode_id")
        return EpisodeRef(
            shard=str(self.path),
            revision=self.revision,
            episode_index=c["episode_index"][i],
            episode_id=None if ids is None else ids[i],
            frame_count=c["length"][i],
            data_chunk=c["data/chunk_index"][i],
            data_file=c["data/file_index"][i],
            dataset_from=c["dataset_from_index"][i],
            dataset_to=c["dataset_to_index"][i],
        )

    def open_episode(self, ref: EpisodeRef):
        """The ``Episode`` ``ref`` names; ``StaleReferenceError`` when it no longer matches this shard."""
        from .episode import Episode

        if ref.shard != str(self.path) or ref.revision != self.revision:
            raise StaleReferenceError(
                "the reference was taken from a different shard or revision", shard=self.path
            )
        row = self._by_index.get(ref.episode_index)
        if row is None or self._ref(row) != ref:
            raise StaleReferenceError(
                f"episode {ref.episode_index} no longer matches its reference", shard=self.path
            )
        locators = (ref.data_chunk, ref.data_file, ref.dataset_from, ref.dataset_to, ref.frame_count)
        if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in locators):
            raise ShardFormatError(
                f"the episode table holds a null or negative data locator or length: {locators}",
                shard=self.path,
                episode=ref.episode_index,
            )
        if ref.dataset_to - ref.dataset_from != ref.frame_count:
            raise ShardFormatError(
                "the episode's row bounds disagree with its length", shard=self.path, episode=ref.episode_index
            )
        return Episode(self, row, ref)

    # -- rows ----------------------------------------------------------------------------------------------------
    def labels(self, table: str, column: str) -> dict[Any, Any]:
        """``{index: label}`` of a dictionary table (``tasks``, ``environments`` or ``scenes``), built once."""
        with self._lock:
            if table not in self._labels:
                rows = self._table(table)
                self._labels[table] = dict(
                    zip(rows.column(f"{column}_index").to_pylist(), rows.column(column).to_pylist(), strict=True)
                )
            return self._labels[table]

    def subtasks_of(self, episode_index: int) -> list[dict[str, Any]]:
        """The stored subtask occurrences of one episode, in stored order, with every column."""
        with self._lock:
            if self._subtasks is None:
                rows: dict[int, list[dict[str, Any]]] = {}
                for row in self._table("subtasks").to_pylist():
                    rows.setdefault(row.get("episode_index"), []).append(row)
                self._subtasks = rows
            return [dict(r) for r in self._subtasks.get(episode_index, [])]

    def camera_timing_of(self, episode_id: str | None) -> dict[str, CameraTiming] | None:
        """``{source_name: CameraTiming}`` of one episode, or None when the shard has no acquisition summary.

        The small table is read and checked once per open shard, on first use."""
        with self._lock:
            if self._timing is None:
                self._timing = self._load_timing()
            if self._timing is False:
                return None
            return dict(self._timing.get(episode_id, {})) if episode_id is not None else {}

    def _load_timing(self) -> dict[str, dict[str, CameraTiming]] | Literal[False]:
        path = self.path / CAMERA_TIMING_PATH
        # Only an absent file is no evidence; anything else at the path is damage found on access.
        if not os.path.lexists(path):
            return False
        try:
            if not path.is_file():
                raise AcquisitionFormatError(f"{CAMERA_TIMING_PATH} is not a regular file")
            rows = read_camera_timing(path)
        except AcquisitionFormatError as error:
            raise AcquisitionError(str(error), shard=self.path) from error
        known = {i for i in self._columns.get("episode_id", []) if i is not None}
        out: dict[str, dict[str, CameraTiming]] = {}
        for row in rows:
            if row.episode_id not in known:
                raise AcquisitionError(
                    f"the camera timing names episode {row.episode_id!r}, which the shard does not have",
                    shard=self.path,
                    source_name=row.source_name,
                )
            out.setdefault(row.episode_id, {})[row.source_name] = row
        return out

    def _parquet(self, path: Path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        if path not in self._files:
            try:
                self._files[path] = pq.ParquetFile(path)
            except (OSError, pa.ArrowException) as error:
                raise ShardFormatError(
                    f"{path.relative_to(self.path)} cannot be opened: {error}", shard=self.path
                ) from error
        return self._files[path]

    def _select(self, path: Path, first_index: int, count: int, where: dict[str, Any]):
        """``(file, row groups, rows before the first group, offset of the range in those groups)``."""
        import pyarrow as pa

        pf = self._parquet(path)
        if path not in self._bounds:
            try:
                base = (
                    pf.read_row_group(0, columns=["index"]).column("index")[0].as_py() if pf.num_row_groups else 0
                )
            except (OSError, pa.ArrowException) as error:
                raise ShardFormatError(
                    f"{path.name} cannot be read: {error}", **{"shard": self.path, **where}
                ) from error
            if base is None:
                raise ShardFormatError(f"{path.name} has a null first row index", **{"shard": self.path, **where})
            starts, ends = [], []
            total = 0
            for g in range(pf.num_row_groups):
                starts.append(total)
                total += pf.metadata.row_group(g).num_rows
                ends.append(total)
            self._bounds[path] = (starts, ends, base)
        starts, ends, base = self._bounds[path]
        start = first_index - base
        total = ends[-1] if ends else 0
        if start < 0 or start + count > total:
            raise ShardFormatError(
                f"rows {first_index}..{first_index + count} lie outside {path.name} "
                f"(global indices {base}..{base + total})",
                **{"shard": self.path, **where},
            )
        # Groups that end after `start` and begin before `start + count`.
        low, high = bisect_right(ends, start), bisect_left(starts, start + count)
        groups = list(range(low, high))
        begin = starts[low] if groups else None
        return pf, groups, begin, start

    def read_rows(self, path: Path, first_index: int, count: int, columns: list[str], where: dict[str, Any]):
        """The rows with global indices ``[first_index, first_index + count)`` of one data file, as an Arrow table.

        Only ``columns`` are read, and only the row groups that hold the range."""
        import pyarrow as pa

        with self._lock:
            pf, groups, begin, start = self._select(path, first_index, count, where)
            try:
                table = pf.read_row_groups(groups, columns=columns)
            except (OSError, pa.ArrowException) as error:
                raise ShardFormatError(
                    f"{path.name} cannot be read: {error}", **{"shard": self.path, **where}
                ) from error
            return table.slice(start - begin, count)

    def iter_rows(
        self, path: Path, first_index: int, count: int, columns: list[str], where: dict[str, Any], batch_size: int
    ) -> Iterator[Any]:
        """The same rows as ``read_rows``, as Arrow tables of ``batch_size`` rows (the last may be shorter).

        The overlapping row groups are streamed once, so a group is decoded once however many batches it holds."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        with self._lock:
            pf, groups, begin, start = self._select(path, first_index, count, where)
            stream = pq.ParquetFile(path, metadata=pf.metadata)  # own reader: the generator outlives the lock
        skip, remaining, held, pending = start - begin, count, 0, []
        try:
            try:
                for batch in stream.iter_batches(batch_size=batch_size, row_groups=groups, columns=columns):
                    if skip:
                        if batch.num_rows <= skip:
                            skip -= batch.num_rows
                            continue
                        batch, skip = batch.slice(skip), 0
                    batch = batch.slice(0, remaining)
                    pending.append(batch)
                    held += batch.num_rows
                    remaining -= batch.num_rows
                    while held >= batch_size:
                        table = pa.Table.from_batches(pending)
                        yield table.slice(0, batch_size)
                        rest = table.slice(batch_size)
                        pending, held = (rest.to_batches() if rest.num_rows else []), rest.num_rows
                    if remaining == 0:
                        break
            except (OSError, pa.ArrowException) as error:
                raise ShardFormatError(
                    f"{path.name} cannot be read: {error}", **{"shard": self.path, **where}
                ) from error
            if held:
                yield pa.Table.from_batches(pending)
        finally:
            stream.close()

    def file_columns(self, path: Path) -> list[str]:
        """The column names of one data file."""
        with self._lock:
            return list(self._parquet(path).schema_arrow.names)
