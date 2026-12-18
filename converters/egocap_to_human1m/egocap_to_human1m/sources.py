# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The hand-source declaration of a shard: chosen with explicit options, applied to a whole shard and never inferred.

``convert`` declares it on every shard it writes. ``edit`` labels an existing shard by copying it to a new
destination with its ``data_sources`` set or removed; a dry run reports the change and writes nothing."""

from __future__ import annotations

import json
import os
import shutil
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
    """The value as the writer will store it, or ``ValueError`` if it is not a valid declaration."""
    from data_quality_toolkit.human1m import data_sources

    declared = {"version": data_sources.VERSION, **value}
    try:
        data_sources.check(declared, writing=True)
    except data_sources.DataSourcesError as error:
        raise ValueError(f"data_sources: {error}") from error
    return declared


def edit(source: str | Path, output: str | Path, assignment: Mapping[str, Any] | str, *, apply: bool = False) -> Report:
    """Set (a declaration mapping) or remove (``REMOVE``) the whole shard's hand source in a copy at ``output``.

    Without ``apply`` nothing is written. An assignment that matches what the shard already declares is a no-op.
    Every other byte of the shard is copied unchanged, including unknown siblings of ``data_sources`` and every
    unrelated extension. A shard whose existing declaration cannot be read is refused rather than overwritten
    silently."""
    from data_quality_toolkit.human1m import data_sources, schema

    source, output = Path(source), Path(output)
    report = Report("edit", output=str(output))
    info_path = source / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"{source} is not a Human-1M shard: meta/info.json is missing")
    info = json.loads(info_path.read_text())
    extensions = dict(info.get(schema.EXTENSION_KEY) or {})
    before = extensions.get(data_sources.KEY)
    if assignment == REMOVE:
        after = None
    else:
        after = check(assignment)
        if before is not None:
            # Categories this version does not define are siblings of the declared one and stay.
            after = {**{k: v for k, v in before.items() if k not in after}, **after}
    report.shards = [str(source)]
    summary = {"before": before, "after": after, "changed": before != after}
    report.add("edit.plan", "the change to the shard's hand source", "info", **summary)
    if before == after:
        report.add("edit.unchanged", "the shard already carries this declaration; nothing to write", "info")
        return report
    if not apply:
        return report
    if output.exists():
        raise FileExistsError(f"output {output} already exists")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"the parent of {output} is not a directory")
    staging = output.parent / f".{output.name}.partial"
    if staging.exists():
        raise FileExistsError(f"staging directory {staging} exists; remove it to start over")
    published = False
    try:
        shutil.copytree(source, staging, symlinks=True)
        if after is None:
            extensions.pop(data_sources.KEY)
        else:
            extensions[data_sources.KEY] = after
        if extensions:
            info[schema.EXTENSION_KEY] = extensions
        else:
            info.pop(schema.EXTENSION_KEY, None)
        target = staging / "meta" / "info.json"
        target.write_text(json.dumps(info, indent=2, sort_keys=True))
        with target.open("rb") as handle:
            os.fsync(handle.fileno())
        _read_back(staging, after, report)
        if not report.ok:
            return report
        os.rename(staging, output)
        published = True
    finally:
        if not published:
            shutil.rmtree(staging, ignore_errors=True)
    return report


def _read_back(shard: Path, expected: Mapping[str, Any] | None, report: Report) -> None:
    """Open the written copy through the public reader and compare its declaration with the assignment."""
    from data_quality_toolkit.human1m import reader

    try:
        with reader.open_shard(shard) as opened:
            found = opened.data_sources
    except Exception as error:  # noqa: BLE001 - any reader refusal blocks publication
        report.add("edit.readback", f"the edited shard cannot be read back: {type(error).__name__}: {error}")
        return
    wanted = None if expected is None else {k: v for k, v in expected.items() if k != "version"}
    if found != wanted:
        report.add("edit.readback", "the edited shard reads back a different declaration", found=found, wanted=wanted)
