# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""EgoHand inference and shared video, camera and hand-processing utilities.

Both v1 mono pipelines live in ``inference-v1-mono/`` and are imported through
``inference.pipeline``. The original video and three-stage queue commands are
in ``scripts/``. Shared utilities must remain importable without loading a model.
"""
