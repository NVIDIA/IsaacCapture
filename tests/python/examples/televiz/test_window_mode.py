# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from isaaccapture_examples.televiz import app as televiz


# -- the headset session's GPU ----------------------------------------------------


class _Session:
    def __init__(self, cuda_device_id):
        self.cuda_device_id = cuda_device_id
        self.destroyed = False

    def destroy(self):
        self.destroyed = True


@pytest.fixture
def stages_on_device_0(monkeypatch):
    cupy = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: SimpleNamespace(id=0)))
    monkeypatch.setitem(sys.modules, "cupy", cupy)


def test_a_display_on_the_stages_gpu_is_accepted(stages_on_device_0):
    session = _Session(cuda_device_id=0)
    televiz._require_same_gpu(session)
    assert not session.destroyed


def test_a_display_on_another_gpu_stops_the_app(stages_on_device_0):
    session = _Session(cuda_device_id=1)
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        televiz._require_same_gpu(session)
    assert session.destroyed
