# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inference.pipeline.predictor import EgoHandPredictor


def _predictor(backbone, batch_size=640):
    predictor = object.__new__(EgoHandPredictor)
    predictor.model = SimpleNamespace(backbone=backbone)
    predictor.batch_size = batch_size
    return predictor


@pytest.mark.parametrize("scope", ["block", "whole"])
def test_predictor_compiles_its_full_batch_size(scope):
    backbone = Mock()
    _predictor(backbone).enable_backbone_compile(scope)
    backbone.enable_full_batch_compile.assert_called_once_with(
        640, scope=scope, options=None
    )


def test_predictor_rejects_compilation_for_an_unsupported_backbone():
    with pytest.raises(RuntimeError, match="DINOv3 backbone"):
        _predictor(object()).enable_backbone_compile()
