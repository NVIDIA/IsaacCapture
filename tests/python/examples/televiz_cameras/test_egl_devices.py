# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which EGL device a GPU is, from PCI addresses. Needs neither a GPU nor
EGL: the addresses are given, or read from a stand-in for the kernel's
files."""

from __future__ import annotations

import pytest

from isaaccapture_examples.televiz_cameras.sources import _egl as egl


def test_the_egl_device_is_the_one_at_the_gpus_pci_address():
    # EGL's order is not CUDA's, and each writes an address its own way.
    egl_order = ["0000:af:00.0", "0000:17:00.0", None]
    assert egl.choose_egl_device("0000:17:00.0", egl_order) == 1
    assert egl.choose_egl_device("0000:AF:00.0", egl_order) == 0
    assert egl.choose_egl_device("00000000:17:00.0", egl_order) == 1
    with pytest.raises(
        RuntimeError, match=r"no EGL device is the GPU at 0000:03:00\.0"
    ):
        egl.choose_egl_device("0000:03:00.0", egl_order)


def test_the_renderer_chooses_the_egl_device_when_no_address_is_known():
    assert egl.choose_egl_device("0000:17:00.0", []) == -1
    assert egl.choose_egl_device("0000:17:00.0", [None, None]) == -1
    assert egl.choose_egl_device(None, ["0000:17:00.0"]) == -1
    assert egl.choose_egl_device("gpu0", ["0000:17:00.0"]) == -1


def test_a_drm_node_is_filed_under_its_cards_pci_address(tmp_path, monkeypatch):
    # As the kernel lays it out: the node's directory links to its card.
    card = tmp_path / "devices" / "pci0000:64" / "0000:65:00.0"
    node = card / "drm" / "card1"
    node.mkdir(parents=True)
    (node / "device").symlink_to(card)
    nodes = tmp_path / "class" / "drm"
    nodes.mkdir(parents=True)
    (nodes / "card1").symlink_to(node)
    monkeypatch.setattr(egl, "_DRM_NODES", str(nodes))
    assert egl._address_of_drm_node("/dev/dri/card1") == "0000:65:00.0"
    assert egl._address_of_drm_node("/dev/dri/card7") is None


def test_egl_that_cannot_be_asked_gives_no_addresses(monkeypatch):
    def missing(_name):
        raise OSError("libEGL.so.1: cannot open shared object file")

    monkeypatch.setattr(egl.ctypes, "CDLL", missing)
    assert egl.egl_device_addresses() == []
