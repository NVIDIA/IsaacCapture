#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Check and package a hand take with the official CTS viewer's bundle builder."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from cts_common.panel import package

from hand_cts.labels import StepTimeline
from hand_cts.mcap_source import McapFrameSource
from hand_cts.panel import bundle
from hand_cts.panel.track import HandTee
from hand_cts.report import Report, run


def build(recording: Path, shown_as: str) -> tuple[Report, str, bytes]:
    """The report, archive name and archive bytes for ``recording``.

    The report names ``shown_as`` as its source.
    """
    timeline = StepTimeline.beside(recording)
    source = HandTee(McapFrameSource(recording), timeline)
    report = replace(run(source, timeline=timeline), source=shown_as)
    name, data = bundle.build(report, source.tracks(), recording, timeline)
    return report, name, data


def main(argv: list[str] | None = None) -> None:
    package.main(__doc__, build, argv)


if __name__ == "__main__":
    main()
