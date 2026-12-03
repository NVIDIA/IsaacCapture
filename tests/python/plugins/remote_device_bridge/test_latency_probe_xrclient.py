# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""latency_probe_xrclient: fingertips_curl on get_hand_fingertips() arrays shaped like the isaac_teleop
backend's (identity = slot not filled), the argument checks, and the sampling loop's end."""

from __future__ import annotations

import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

import latency_probe_xrclient as probe

TIP = np.array([0.03, -0.02, 0.17])


def hand(wrist_at_origin: bool) -> np.ndarray:
    joints = np.tile(np.eye(4), (25, 1, 1))
    for slot in range(25):
        joints[slot, :3, 3] = [0.0, 0.0, 0.01 * (slot + 1)]
    joints[probe.INDEX_TIP_SLOT, :3, 3] = TIP
    if wrist_at_origin:
        joints[probe.WRIST_SLOT] = np.eye(4)
    return joints


def test_wrist_at_origin_still_gives_curl():
    # Manus without a headset wrist pose: the wrist slot is exactly eye(4).
    curl, n_set = probe.fingertips_curl(hand(wrist_at_origin=True))
    assert n_set == 24
    assert curl == pytest.approx(float(np.linalg.norm(TIP)))


def test_curl_is_relative_to_wrist():
    joints = hand(wrist_at_origin=False)
    joints[probe.WRIST_SLOT, :3, 3] = [0.5, 0.0, 0.0]
    curl, n_set = probe.fingertips_curl(joints)
    assert n_set == 25
    assert curl == pytest.approx(float(np.linalg.norm(TIP - np.array([0.5, 0.0, 0.0]))))


def test_unfilled_index_tip_has_no_curl():
    joints = hand(wrist_at_origin=False)
    joints[probe.INDEX_TIP_SLOT] = np.eye(4)
    curl, n_set = probe.fingertips_curl(joints)
    assert math.isnan(curl)
    assert n_set == 24


def test_no_hand():
    curl, n_set = probe.fingertips_curl(None)
    assert math.isnan(curl)
    assert n_set == 0


def test_all_identity():
    curl, n_set = probe.fingertips_curl(np.tile(np.eye(4), (25, 1, 1)))
    assert math.isnan(curl)
    assert n_set == 0


def test_non_finite_tip():
    joints = hand(wrist_at_origin=True)
    joints[probe.INDEX_TIP_SLOT, 0, 3] = np.nan
    assert math.isnan(probe.fingertips_curl(joints)[0])


@pytest.mark.parametrize(
    "bad",
    [
        "--hz=0",
        "--hz=-5",
        "--hz=nan",
        "--hz=inf",
        "--hz=1001",
        "--hz=2e9",
        "--seconds=0",
        "--seconds=-1",
        "--seconds=nan",
        "--seconds=inf",
        "--port=0",
        "--port=70000",
        "--sides=up",
        "--sides=,",
    ],
)
def test_rejects_values_the_sampling_loop_cannot_run_with(
    bad: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # Before XRClient is created: a usage error, status 2, no traceback.
    with pytest.raises(SystemExit) as exit_info:
        probe.parse_args(["--out=probe.csv", bad])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert bad.split("=")[0] in err


def test_accepts_the_ends_of_the_ranges() -> None:
    args = probe.parse_args(
        [
            "--out=probe.csv",
            "--hz=1000",
            "--seconds=0.001",
            "--port=65535",
            "--sides=right",
        ]
    )
    assert (args.hz, args.seconds, args.port, args.sides) == (
        1000.0,
        0.001,
        65535,
        ["right"],
    )


def test_stops_at_seconds_when_it_falls_behind_its_schedule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    class SlowClient:
        """Takes 5 ms per read, so 1000 Hz for two sides cannot keep up."""

        def __init__(self, host: str, port: int | None = None) -> None:
            pass

        def start_streaming(self) -> None:
            pass

        def get_hand_fingertips(self, side: str) -> np.ndarray:
            calls.append(side)
            time.sleep(0.005)
            return hand(wrist_at_origin=False)

        def close(self) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "groot.core.robotics.teleop.xr.xr_client",
        types.SimpleNamespace(XRClient=SlowClient),
    )

    out = tmp_path / "probe.csv"
    start = time.monotonic()
    assert probe.main([f"--out={out}", "--hz=1000", "--seconds=0.2"]) == 0
    elapsed = time.monotonic() - start
    # On schedule it would take 400 reads (2 s); it stops at the 0.2 s mark instead.
    assert elapsed < 1.0
    assert 0 < len(calls) < 400
    assert len(out.read_text().splitlines()) == len(calls) + 1
