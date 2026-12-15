# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unreadable sources, receive_time length and non-finite native times are blocking findings, not crashes."""

import numpy as np
import synth
import zarr

import egocap_to_human1m as converter
from egocap_to_human1m import hands, native


def test_inspect_blocks_a_take_whose_fingerprint_cannot_be_read(take, delivery, monkeypatch):
    def unreadable(path):
        raise PermissionError("camera.mp4: permission denied")

    monkeypatch.setattr(native, "fingerprint", unreadable)
    monkeypatch.setattr("egocap_to_human1m.prepare.fingerprint", unreadable)
    report = converter.inspect(take, metadata=delivery)
    assert "source.unreadable" in synth.blocking_codes(report)


def test_receive_time_with_a_different_length_blocks_before_alignment(take, delivery):
    synth.set_writable(take.parent)
    group = zarr.open_group(str(take), mode="r+")
    source = "manus_glove"
    group[source]["receive_time"].resize(group[source]["capture_time"].shape[0] - 2)
    report = converter.inspect(take, metadata=delivery)
    assert "source.array_length" in synth.blocking_codes(report)
    finding = next(f for t in report.takes for f in t.findings if f.code == "source.array_length")
    assert source in finding.message and finding.detail["source"] == source


def test_per_row_rejects_a_non_finite_native_time():
    labels = hands.Labels(
        {
            0: {
                "capture_time": 1.0,
                "left_mask": 1,
                "left_confidence": 1.0,
                "right_mask": 1,
                "right_confidence": 1.0,
            }
        }
    )
    for bad in (np.nan, np.inf):
        out, problems = hands.per_row(labels, np.array([0]), np.array([bad]))
        assert out is None and any("capture time" in p for p in problems)
