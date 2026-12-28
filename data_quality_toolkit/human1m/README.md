<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# human1m — Human-1M v1.7.1 shard writer

`data_quality_toolkit.human1m` writes Human-1M v1.7.1 (LeRobot v3.0) shards. Your application encodes each camera's
MP4 at a path the writer reserves and submits the numeric observations frame by frame; the writer builds the
Parquet tables, verifies the closed videos and publishes the shard atomically. It needs `pyarrow` and
`opencv-python-headless` (`uv sync --extra human1m`) and `ffprobe` on `PATH`, which supplies each video's
presentation interval and the keyframe-spacing check.

See [Human-1M extensions](extensions.md) for hand-label availability and camera timing, including the on-disk schemas, examples and compatibility rules.

- [User guide](USER_GUIDE.md): a step-by-step walkthrough of one recording.
- [Reference](../../docs/source/references/human1m_writer.rst): parameters, units, exceptions and the
  `ValidationFinding` contract.

Every call returns immediately, except that `discard` waits and `end_shard` waits unless `on_complete` is given. `FrameWriter.end`, `end_episode` and `end_shard` accept `wait_for_validation=True` to wait until their checks have run and every finding raised so far has been delivered.

- [Validation API guide](writer/validator/README.md): validation levels, the finding fields and thread guarantees.
- Validation rules: every rule code with its level, thresholds and evidence are in the generated rule reference on the Human-1M validation page of the documentation site.
- [Reader](reader/README.md): reading shards back with NumPy and Arrow.
