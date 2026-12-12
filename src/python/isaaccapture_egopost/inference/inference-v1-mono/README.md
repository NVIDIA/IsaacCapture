<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: LicenseRef-OpenMDW-1.1
-->

# EgoHand v1 mono

`pipeline.py` and `pipeline_three_stage.py` both run the v1 monocular model.
They share the argument parser, predictor, weight loader, crop batching,
SOMA batching and result writers in this directory. Camera, media, detector
and postprocessing utilities remain outside the versioned implementation.

Use the [original entrypoints](../scripts/README.md) to run inference. For Python
callers, `inference.pipeline` is the import name for this directory. Keeping
that name stable also lets spawned workers unpickle requests and results without
loading a second copy of the model modules. The parser is available through
`inference.pipeline.cli` and the compatibility import `inference.cli`.

For throughput across independent clips, see [three-stage video queues](../scripts/README.md#three-stage-video-queues).
For long recordings, read [memory limits and alternatives](../scripts/README.md#three-stage-memory-limits)
before selecting a driver.
