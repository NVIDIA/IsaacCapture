# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""latency_breakdown.py recovers known stage delays from synthetic bridge/probe CSV pairs and refuses to
report the consumer stage when the signals do not correlate."""

from __future__ import annotations

import contextlib
import csv
import io
import re
from pathlib import Path

import numpy as np
import pytest

import latency_breakdown
from repo_paths import repo_root

MS = 1_000_000
NETWORK_MS, BRIDGE_MS, CONSUMER_MS = 70, 3, 40
OFFSET_NS = 5_000_000 * MS  # bridge clock - sender clock


def bridge_header() -> list[str]:
    """The columns the bridge writes, read from SampleCsv::kHeader so this test follows the real format."""
    source = (
        repo_root()
        / "src/plugins/remote_device_bridge/server/inc/remote_device_bridge/latency_stats.hpp"
    ).read_text()
    match = re.search(r'kHeader =\s*"([^"]*)\\n";', source)
    assert match, "SampleCsv::kHeader not found"
    return match.group(1).split(",")


BRIDGE_HEADER = bridge_header()


def write_csvs(
    directory: Path,
    capture_mapped: np.ndarray,
    recv: np.ndarray,
    push: np.ndarray,
    curl: np.ndarray,
    probe_t: np.ndarray,
    probe_curl: np.ndarray,
) -> tuple[Path, Path]:
    """Right-hand rows only; capture_sender = capture_mapped - OFFSET_NS."""
    directory.mkdir(parents=True, exist_ok=True)
    bridge = directory / "bridge.csv"
    with open(bridge, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(BRIDGE_HEADER)
        for i in range(len(push)):
            age = (push[i] - capture_mapped[i]) / 1e6
            w.writerow(
                [
                    push[i],
                    recv[i],
                    capture_mapped[i] - OFFSET_NS,
                    capture_mapped[i],
                    f"{age:.3f}",
                    "hand_right",
                    i,
                    f"{curl[i]:.5f}",
                ]
            )
    probe = directory / "probe.csv"
    with open(probe, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mono_ns", "side", "curl", "n_set"])
        for t, c in zip(probe_t, probe_curl):
            w.writerow([t, "right", f"{c:.5f}", 25])
    return bridge, probe


def write_case(
    directory: Path,
    network_ms: float,
    bridge_ms: float,
    consumer_ms: float,
    curl_fn,
    probe_noise: bool = False,
    seconds: float = 60.0,
) -> tuple[Path, Path]:
    """90 Hz bridge rows with 10 ms network jitter; a 200 Hz probe (0-2 ms jitter) sees curl_fn
    consumer_ms after the push, or independent noise when probe_noise."""
    rng = np.random.default_rng(35)
    capture_s = np.arange(0.0, seconds, 1 / 90)
    capture_mapped = (2_000 * 1e9 + capture_s * 1e9).astype(np.int64)
    recv = capture_mapped + (
        network_ms * MS + rng.normal(0, 10 * MS, len(capture_s))
    ).astype(np.int64)
    push = recv + int(bridge_ms * MS)
    curl = curl_fn(capture_s, rng)
    probe_t = np.arange(push.min(), push.max(), 5 * MS, dtype=np.int64)
    probe_t += rng.integers(0, 2 * MS, len(probe_t))
    if probe_noise:
        probe_curl = curl_fn(np.zeros(len(probe_t)), rng)
    else:
        probe_curl = latency_breakdown.hold(push, curl, probe_t - int(consumer_ms * MS))
    return write_csvs(directory, capture_mapped, recv, push, curl, probe_t, probe_curl)


def three_steps(t_s: np.ndarray, rng) -> np.ndarray:
    return 0.07 + 0.06 * (np.searchsorted([12.3, 27.8, 44.1], t_s) % 2)


def static_noise(t_s: np.ndarray, rng) -> np.ndarray:
    return 0.09 + rng.normal(0, 0.0005, len(t_s))  # 0.5 mm


def flat(t_s: np.ndarray, rng) -> np.ndarray:
    return np.full(len(t_s), 0.09)


def run_cli(bridge: Path, probe: Path, side: str = "right") -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = latency_breakdown.main(
            ["--bridge", str(bridge), "--probe", str(probe), "--side", side]
        )
    return rc, out.getvalue(), err.getvalue()


def write_pair(directory: Path) -> tuple[Path, Path]:
    """Steps of random length between two curl levels, sampled at 90 Hz and probed at 200 Hz."""
    rng = np.random.default_rng(32)
    switch_s = np.cumsum(rng.uniform(0.4, 1.2, size=80))
    level = lambda t_s: 0.08 + 0.05 * (np.searchsorted(switch_s, t_s) % 2)  # noqa: E731

    capture_s = np.arange(0.0, 60.0, 1 / 90)
    capture_mapped = (1_000 * 1e9 + capture_s * 1e9).astype(np.int64) + OFFSET_NS
    recv = capture_mapped + (
        NETWORK_MS * MS + rng.normal(0, 2 * MS, len(capture_s))
    ).astype(np.int64)
    push = recv + BRIDGE_MS * MS
    curl = level(capture_s)
    probe_t = np.arange(push[0], push[-1], 5 * MS, dtype=np.int64)
    seen = latency_breakdown.hold(push, curl, probe_t - CONSUMER_MS * MS)
    bridge, probe = write_csvs(
        directory, capture_mapped, recv, push, curl, probe_t, seen
    )
    # The probe also writes the other hand; an empty curl there must not disturb the right hand.
    with open(probe, "a", newline="") as f:
        w = csv.writer(f)
        for t in probe_t:
            w.writerow([t, "left", "", 0])
    # The bridge file also has the other hand's rows and schema rows (empty curl, a quoted channel); only
    # hand_right rows may be read.
    with open(bridge, "a", newline="") as f:
        w = csv.writer(f)
        for i, t in enumerate(push):
            w.writerow([t, t, t, t, "0.000", "hand_left", i, "0.50000"])
            w.writerow([t, t, t, t, "0.000", 'schema:tactile,"v2"', i, ""])
    return bridge, probe


def test_recovers_70_3_40_ms(tmp_path: Path) -> None:
    bridge_csv, probe_csv = write_pair(tmp_path)
    r = latency_breakdown.breakdown(
        latency_breakdown.load_bridge(str(bridge_csv), "right"),
        latency_breakdown.load_probe(str(probe_csv), "right"),
    )
    assert r.network_p50 == pytest.approx(NETWORK_MS, abs=5)
    assert r.bridge_p50 == pytest.approx(BRIDGE_MS, abs=5)
    assert r.consumer_p50 == pytest.approx(CONSUMER_MS, abs=5)
    assert r.edge_p50 == pytest.approx(CONSUMER_MS, abs=5)
    assert len(r.edge_delays_ms) > 40
    assert r.total_p50 == pytest.approx(NETWORK_MS + BRIDGE_MS + CONSUMER_MS, abs=5)
    assert r.offset_ms == pytest.approx(OFFSET_NS / 1e6, abs=1e-3)
    assert r.estimated


def test_recovers_110_2_25_ms_with_three_edges(tmp_path: Path) -> None:
    bridge_csv, probe_csv = write_case(tmp_path, 110, 2, 25, three_steps)
    r = latency_breakdown.breakdown(
        latency_breakdown.load_bridge(str(bridge_csv), "right"),
        latency_breakdown.load_probe(str(probe_csv), "right"),
    )
    assert r.estimated
    assert len(r.edge_delays_ms) == 3
    assert r.network_p50 == pytest.approx(110, abs=5)
    assert r.bridge_p50 == pytest.approx(2, abs=5)
    assert r.consumer_p50 == pytest.approx(25, abs=5)
    assert r.edge_p50 == pytest.approx(25, abs=5)
    assert r.total_p50 == pytest.approx(137, abs=5)


def test_static_hand_with_uncorrelated_noise_is_not_estimated(tmp_path: Path) -> None:
    rc, out, _ = run_cli(
        *write_case(tmp_path, 110, 2, 25, static_noise, probe_noise=True)
    )
    assert rc == 0
    assert latency_breakdown.NOT_ESTIMATED in out
    assert "(a) network" in out
    assert "(c)" not in out
    assert "(d)" not in out


def test_flat_curl_is_not_estimated(tmp_path: Path) -> None:
    rc, out, _ = run_cli(*write_case(tmp_path, 110, 2, 25, flat))
    assert rc == 0
    assert latency_breakdown.NOT_ESTIMATED in out
    assert "(c)" not in out


@pytest.mark.parametrize(
    ("curl_fn", "seconds", "side"),
    [
        pytest.param(three_steps, 60.0, "left", id="empty side"),
        pytest.param(
            lambda t, rng: np.full(len(t), np.nan), 60.0, "right", id="all-NaN curl"
        ),
        pytest.param(three_steps, 1.5, "right", id="short overlap"),
    ],
)
def test_unusable_input_exits_2_without_traceback(
    tmp_path: Path, curl_fn, seconds: float, side: str
) -> None:
    bridge_csv, probe_csv = write_case(tmp_path, 110, 2, 25, curl_fn, seconds=seconds)
    rc, out, err = run_cli(bridge_csv, probe_csv, side)
    assert rc == 2
    assert out == ""
    assert len(err.strip().splitlines()) == 1
    assert "Traceback" not in err


def staircase_case() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Bridge curl rises in three steps at 3.00, 3.21 and 3.42 s; the probe follows with one step at 3.45 s."""
    t = np.arange(0, 6000, 11, dtype=np.int64) * MS
    steps = sum(np.where(t >= at * MS, 1 / 3, 0.0) for at in (3000, 3210, 3420))
    bridge = {
        "push_mono_ns": t,
        "recv_mono_ns": t - BRIDGE_MS * MS,
        "capture_sender_ns": t - (NETWORK_MS + BRIDGE_MS) * MS - OFFSET_NS,
        "capture_mapped_ns": t - (NETWORK_MS + BRIDGE_MS) * MS,
        "curl": steps,
    }
    probe = {"mono_ns": t, "curl": np.where(t >= 3450 * MS, 1.0, 0.0)}
    return bridge, probe


def test_one_probe_step_pairs_with_one_bridge_edge() -> None:
    # The three bridge edges all have the probe step within their window (450, 240 and 30 ms). Only the nearest
    # keeps it, so one probe transition is one paired edge, short of --min-edges=3.
    bridge, probe = staircase_case()
    r = latency_breakdown.breakdown(bridge, probe, min_edges=3)
    assert (
        r.consumer_windows == 1
    )  # the correlation side would report: only the edge rule stops it
    assert r.edges_paired == 1
    assert len(r.edge_delays_ms) == 1
    assert r.edge_delays_ms[0] == pytest.approx(30, abs=12)
    assert not r.estimated


@pytest.mark.parametrize(
    "bad",
    [
        "--min-edges=0",
        "--min-edges=-3",
        "--min-xcorr=nan",
        "--min-xcorr=0",
        "--min-xcorr=-1",
        "--min-xcorr=1.5",
    ],
)
def test_rejects_thresholds_that_cannot_mean_what_they_say(
    bad: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        latency_breakdown.main(["--bridge=b.csv", "--probe=p.csv", bad])
    assert exit_info.value.code == 2
    assert "error: --min-" in capsys.readouterr().err
