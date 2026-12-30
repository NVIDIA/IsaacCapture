# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check and package a full-body take with the official CTS viewer's bundle builder."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from cts_common.panel import package

from full_body_cts.labels import StepTimeline
from full_body_cts.mcap_source import McapFrameSource
from full_body_cts.panel import bundle
from full_body_cts.panel.track import TeeSource
from full_body_cts.report import Report, run


def build(recording: Path, shown_as: str) -> tuple[Report, str, bytes]:
    """The report, archive name and archive bytes for ``recording``.

    The report names ``shown_as`` as its source.
    """
    timeline = StepTimeline.beside(recording)
    source = TeeSource(McapFrameSource(recording), timeline)
    report = replace(run(source, timeline=timeline), source=shown_as)
    name, data = bundle.build(report, source.track(), recording, timeline)
    return report, name, data


def main(argv: list[str] | None = None) -> None:
    package.main(__doc__, build, argv)


if __name__ == "__main__":
    main()
