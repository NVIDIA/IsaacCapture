<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent notes — `cts/common/`

**CRITICAL:** complete the mandatory `AGENTS.md` preflight in [`../../../../../AGENTS.md`](../../../../../AGENTS.md)
before editing here. A change here reaches every schema's checker, so also read the
`AGENTS.md` of each checker under `../*/checker/`.

`cts_common` is what the per-schema checkers share: file-order MCAP reading by
schema name, the accumulator model, the envelope and payload checks, verdict
aggregation, `Mark`, the label sidecar, and the viewer's `Sample`, `Track`, `Skeleton`,
status-list HTML and submission archive.

- **Schema-agnostic.** No record type, joint table, profile or check group lives here;
  `tests/test_boundaries.py` rejects the names. A shared check carries no `group` — each
  schema package subclasses it to set one.
- **Same dependency floor as the checkers:** `mcap` and `flatbuffers`, no
  `isaaccapture`. viser only in `panel/skeleton.py`.
- **The oracles import nothing from here.** Their quaternion arithmetic is duplicated on
  purpose; each schema's `test_boundaries.py` asserts it.
- **Changing a shared check changes every schema's verdict.** Run each checker's suite.
- **The submission archive (`panel/bundle.py`) takes the schema's parts as arguments**:
  each schema's `panel/bundle.py` passes the result groups, the frame series and its own
  package for `tool`. The archive carries the inputs that cannot be regenerated, above
  all the labels sidecar. Keep `inputs` (file hashes, labels, `tool.commit`) apart from
  outputs; the packed report is a cache and the recording wins. A missing companion goes
  in `inputs.missing`, not an error; only the packaging command (`panel/package.py`)
  refuses an incomplete take. It is a zip so `report.json` reads without decompressing
  the recording.
- **Score the bytes you pack.** The packaging command reads the take once, into a private
  copy, and scores and packs that copy; reading the original twice lets the verdict and
  the packed files disagree. The viewers do the same with `bundle.private_copy`, which they
  keep until they close. Comparing hashes before and after is not enough: a file can change
  and change back in between.
- **After moving code in or out of here, run pre-commit, not only the tests.** Under
  `from __future__ import annotations` a name used only in a type hint is never
  evaluated, so a dropped import passes every test and fails ruff (F821).
