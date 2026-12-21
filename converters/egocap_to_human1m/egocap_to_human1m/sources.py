# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The hand-source declaration of a shard: chosen with explicit options, applied to a whole shard and never inferred.

``convert`` declares it on every shard it writes. ``edit`` labels an existing shard by copying it to a new
destination with its ``data_sources`` set or removed; a dry run reports the change and writes nothing."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .reports import Report

#: ``edit`` argument that removes the declaration.
REMOVE = "remove"


def hands_model(name: str | None, version: str | None) -> dict[str, Any] | None:
    """A ``{"hands": model}`` declaration from the paired name and version options, or ``None`` when neither is given.

    Both are required together and kept exactly as given: nothing is trimmed, defaulted or guessed."""
    if name is None and version is None:
        return None
    if name is None or version is None:
        raise ValueError("a hand model needs both a name and a version")
    return {"hands": {"type": "model", "name": name, "version": version}}


def hands_unknown() -> dict[str, Any]:
    """The explicit statement that the hand source was investigated and could not be resolved."""
    return {"hands": {"type": "unknown"}}


def check(value: Mapping[str, Any]) -> dict[str, Any]:
    """The value as the writer will store it (plain dicts and lists), or ``ValueError`` if it is not valid."""
    from data_quality_toolkit.human1m.writer import checks

    try:
        declared = checks.take_data_sources(value)
    except checks.UsageError as error:
        raise ValueError(str(error)) from error
    assert declared is not None
    return declared


def _inside(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _plan(before: Any, assignment: Mapping[str, Any] | str) -> tuple[dict[str, Any] | None, str]:
    """The declaration after the edit and the action taken. Only ``hands`` changes; the stored version and every
    other category stay."""
    if assignment == REMOVE:
        if before is None:
            return None, "none"
        if "hands" not in before:
            return before, "none"
        kept = {k: v for k, v in before.items() if k != "hands"}
        return (kept if set(kept) - {"version"} else None), "remove"
    after = {**(before or {}), **check(assignment)}
    after["version"] = (before or {}).get("version", after["version"])
    return after, "set"


def edit(source: str | Path, output: str | Path, assignment: Mapping[str, Any] | str, *, apply: bool = False) -> Report:
    """Set (a declaration mapping) or remove (``REMOVE``) the whole shard's hand source in a copy at ``output``.

    Without ``apply`` nothing is written. An assignment that matches what the shard already declares is a no-op.
    Only ``hands`` changes: every other byte of the shard is copied unchanged, including other ``data_sources``
    categories and every unrelated extension. A shard with a malformed or unsupported declaration, or with linked
    metadata, is refused rather than edited, and the source is never modified. A delivery inventory beside the
    shard is not touched."""
    from data_quality_toolkit.human1m import data_sources, schema

    source, output = Path(source), Path(output)
    report = Report("edit", output=str(output))
    meta_dir, info_path = source / "meta", source / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"{source} is not a Human-1M shard: meta/info.json is missing")
    if meta_dir.is_symlink() or info_path.is_symlink():
        raise ValueError(f"{source}: meta and meta/info.json must not be links")
    info = json.loads(info_path.read_text())
    extensions = dict(info.get(schema.EXTENSION_KEY) or {})
    before = extensions.get(data_sources.KEY)
    if data_sources.KEY in extensions:
        try:
            data_sources.check(before)
        except data_sources.DataSourcesError as error:
            raise ValueError(f"{source}: the stored data_sources cannot be edited: {error}") from error
    after, action = _plan(before, assignment)
    changed = before != after
    report.shards = [str(source)]
    report.add("edit.plan", "the planned change to the shard's hand source", "info", action=action, changed=changed)
    if not changed:
        report.add("edit.unchanged", "the shard already carries this declaration; nothing to write", "info")
        return report
    if not apply:
        return report
    real_source, real_output = source.resolve(), output.parent.resolve() / output.name
    if _inside(real_output, real_source):
        raise ValueError("the output must not be inside the source shard")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output {output} already exists")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"the parent of {output} is not a directory")
    # A staging directory this call owns, so cleanup can never remove another process's work.
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", suffix=".partial", dir=output.parent))
    try:
        copy = staging / "shard"
        if _inside(staging.resolve(), real_source):
            raise ValueError("the staging directory must not be inside the source shard")
        shutil.copytree(source, copy, symlinks=True)
        if after is None:
            extensions.pop(data_sources.KEY)
        else:
            extensions[data_sources.KEY] = after
        if extensions:
            info[schema.EXTENSION_KEY] = extensions
        else:
            info.pop(schema.EXTENSION_KEY, None)
        target = copy / "meta" / "info.json"
        if target.is_symlink() or (copy / "meta").is_symlink():
            raise ValueError("the copied metadata is a link")
        mode = target.stat().st_mode
        target.chmod(mode | 0o200)  # the copy keeps a read-only source's mode; only the copy is changed
        target.write_text(json.dumps(info, indent=2, sort_keys=True))
        with target.open("rb") as handle:
            os.fsync(handle.fileno())
        target.chmod(mode)
        _read_back(copy, after, report)
        if report.ok:
            os.rename(copy, output)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return report


def _read_back(shard: Path, expected: Mapping[str, Any] | None, report: Report) -> None:
    """Open the written copy through the public reader and compare its declaration with the plan."""
    from data_quality_toolkit.human1m import reader

    try:
        with reader.open_shard(shard) as opened:
            found = opened.data_sources
    except Exception as error:  # noqa: BLE001 - any reader refusal blocks publication
        report.add("edit.readback", f"the edited shard cannot be read back: {type(error).__name__}")
        return
    wanted = None if expected is None else {k: v for k, v in expected.items() if k != "version"}
    if found != wanted:
        report.add("edit.readback", "the edited shard reads back a different declaration")
