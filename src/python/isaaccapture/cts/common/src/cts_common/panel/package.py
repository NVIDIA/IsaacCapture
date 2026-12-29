# SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The packaging command every schema shares: one verified archive, without the viewer."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable

from ..report import Report
from .bundle import companions

# Runs the schema's checks over the recording at the path and returns the report, archive
# name and bytes. The string is the path the report names as its source.
Build = Callable[[Path, str], tuple[Report, str, bytes]]


def main(description: str | None, build: Build, argv: list[str] | None = None) -> None:
    """Build and verify one complete take without overwriting an existing archive."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    recording = args.recording.resolve()
    sidecars, missing = companions(recording)
    required = [recording, *sidecars]
    if not recording.is_file():
        missing.insert(0, str(recording))
    if missing:
        parser.error("missing take files: " + ", ".join(missing))

    # Score and pack one private copy, so the verdict always belongs to the packed files.
    with tempfile.TemporaryDirectory(prefix="cts-package-") as private:
        copies = [Path(shutil.copyfile(p, Path(private, p.name))) for p in required]
        digests = {copy.name: _sha256(copy) for copy in copies}
        report, name, data = build(copies[0], str(recording))
    manifest = _verified_manifest(name, data, digests)
    for path in required:
        if not path.is_file() or _sha256(path) != digests[path.name]:
            raise RuntimeError(
                f"take changed during packaging: {path}; "
                "finish recording before packaging"
            )

    output_dir = args.output_dir or recording.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / name
    _publish(output, data)
    print(
        json.dumps(
            {
                "archive": str(output),
                "verdict": report.verdict,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "checker": manifest["tool"],
            },
            indent=2,
        )
    )


def _publish(output: Path, data: bytes) -> None:
    """Write ``data`` to ``output``, whole or not at all; never replaces a file."""
    with tempfile.TemporaryDirectory(prefix=".cts-package-", dir=output.parent) as d:
        staged = Path(d, output.name)
        staged.write_bytes(data)
        # Claim the name, then rename over the claim: a rename alone would overwrite, and
        # a hard link, the other exclusive publish, is missing on some filesystems.
        output.touch(exist_ok=False)
        try:
            staged.replace(output)
        except BaseException:
            output.unlink()
            raise


def _verified_manifest(
    name: str, data: bytes, digests: dict[str, str]
) -> dict[str, Any]:
    """The packed report, once the archive is shown to hold exactly ``digests``."""
    root = name.removesuffix(".zip")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        manifest = json.loads(archive.read(f"{root}/report.json"))
        members = [*digests, "report.json", "report.txt"]
        inputs = manifest["inputs"]
        if (
            sorted(archive.namelist()) != sorted(f"{root}/{m}" for m in members)
            or {item["name"]: item["sha256"] for item in inputs["files"]} != digests
            or any(
                hashlib.sha256(archive.read(f"{root}/{member}")).hexdigest() != digest
                for member, digest in digests.items()
            )
            or inputs["missing"]
            or not inputs["labels"]["present"]
        ):
            raise RuntimeError("the archive does not hold the complete take")
    return manifest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
