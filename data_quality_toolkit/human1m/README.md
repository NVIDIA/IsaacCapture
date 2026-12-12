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

- [User guide](USER_GUIDE.md): a step-by-step walkthrough of one recording.
- [Reference](../../docs/source/references/human1m_writer.rst): parameters, units, exceptions and the
  `ValidationFinding` contract.

Every call returns immediately except `end_shard` and `discard`, which wait for queued work and pending validation
callbacks.
- [Validation API guide](writer/validator/README.md): validation levels, the finding fields and thread guarantees.
- [Validation rules](writer/validator/checks.md): every rule code with its level, thresholds and evidence.
