# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Command line of run_egohand_three_stage.py: rejected options, exit status,
summary file names."""

from __future__ import annotations

import os
import sys

import pytest

pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def driver():
    from inference.scripts import run_egohand_three_stage as drv

    return drv


def _cli_args(monkeypatch, drv, *extra):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_egohand_inference_pipeline.py",
            "--input",
            "in.mp4",
            "--egohand_ckpt",
            "m.ckpt",
            "--output_dir",
            "out",
            "--no_save_videos",
            *extra,
        ],
    )
    return drv.cli.parse_args()


def test_supported_arguments_pass(monkeypatch, driver):
    driver.check_supported(_cli_args(monkeypatch, driver))
    # --dino_compile is --backbone_compile block (compiled and warmed up
    # before the queue starts).
    driver.check_supported(_cli_args(monkeypatch, driver, "--dino_compile"))


@pytest.mark.parametrize(
    "extra",
    [
        ["--save_npzs"],
        ["--frame_batch_size", "64"],
        ["--save_images"],
        ["--per_frame_results"],
        ["--postprocessing_qc", "--intrinsics_json", "cam.json"],
        ["--max_seconds", "10"],
        ["--perf_output", "p.json"],
        ["--device", "cpu"],
    ],
)
def test_unsupported_arguments_are_invalid_input(monkeypatch, capsys, driver, extra):
    args = _cli_args(monkeypatch, driver, *extra)
    with pytest.raises(SystemExit) as exc:
        driver.check_supported(args)
    assert exc.value.code == driver.cli.EXIT_INVALID_INPUT
    assert extra[0] in capsys.readouterr().err


def test_driver_help_works_without_double_dash(capsys, driver):
    with pytest.raises(SystemExit) as exc:
        driver.parse_driver_args(["--help"])
    assert exc.value.code == 0
    assert "--queue" in capsys.readouterr().out


@pytest.mark.parametrize(
    "bad_flag",
    [
        ["--soma_videos", "0"],
        ["--prepare_ahead", "0"],
        ["--crop_workers", "0"],
        ["--norm_workers", "0"],
        ["--switch_interval", "0"],
    ],
)
def test_driver_rejects_nonpositive_numeric_flags(driver, bad_flag):
    with pytest.raises(SystemExit) as exc:
        driver.parse_driver_args(["--queue", "q.json", *bad_flag, "--", "--input", "x"])
    assert exc.value.code == 2


def test_exit_status(driver):
    ok, failed = {"status": "ok"}, {"status": "error"}
    assert driver.exit_status("done", []) == 0
    assert driver.exit_status("done", [ok, ok]) == 0
    assert driver.exit_status("done", [ok, failed]) == driver.EXIT_SOME_ITEMS_FAILED
    assert driver.exit_status("aborted", [ok]) == driver.cli.EXIT_RUNTIME_ERROR


def test_workers_sharing_a_queue_write_separate_summaries(driver):
    from inference.pipeline import three_stage as ts

    requests = [
        ts.ClipRequest(
            index=0, name="a", video="a.mp4", intrinsics=None, out_root="/r/out"
        )
    ]
    assert driver.default_summary_path(requests, None) == os.path.join(
        "/r", "three_stage_summary.json"
    )
    assert driver.default_summary_path(requests, "/r/claims") == os.path.join(
        "/r", f"three_stage_summary_{os.getpid()}.json"
    )
