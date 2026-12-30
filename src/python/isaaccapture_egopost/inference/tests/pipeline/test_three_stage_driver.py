# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Command line of run_egohand_three_stage.py: rejected options, exit status,
summary file names."""

from __future__ import annotations

import json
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


def _parse_queue_args(driver, *argv):
    opt, rest = driver.parse_driver_args(["--queue", "q.json", *argv])
    args = driver.cli.parse_pipeline_args(rest, require_io=False)
    driver.check_supported(args)
    return opt, args


def test_supported_arguments_pass(monkeypatch, driver):
    driver.check_supported(_cli_args(monkeypatch, driver))


@pytest.mark.parametrize(
    ("profile", "extra", "expected"),
    [
        ("full", [], "off"),
        ("full", ["--backbone_compile", "off"], "off"),
        ("full", ["--backbone_compile", "block"], "block"),
        ("full", ["--backbone_compile", "whole"], "whole"),
        ("release", [], "off"),
        ("release", ["--backbone_compile", "off"], "off"),
    ],
)
def test_backbone_compile_is_a_driver_option(
    monkeypatch, driver, profile, extra, expected
):
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", profile)
    opt, args = _parse_queue_args(driver, *extra, "--", "--batch_size", "640")
    assert opt.backbone_compile == expected
    assert args.batch_size == 640


@pytest.mark.parametrize(
    ("profile", "argv"),
    [
        ("full", ["--backbone_compile", "--"]),
        ("full", ["--backbone_compile", "graph", "--"]),
        ("full", ["--dino_compile", "--"]),
        ("full", ["--", "--dino_compile"]),
        ("full", ["--", "--backbone_compile", "block"]),
        ("release", ["--backbone_compile", "block", "--"]),
        ("release", ["--backbone_compile", "whole", "--"]),
    ],
)
def test_driver_rejects_invalid_compile_options(
    monkeypatch, capsys, driver, profile, argv
):
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", profile)
    with pytest.raises(SystemExit) as exc:
        _parse_queue_args(driver, *argv)
    assert exc.value.code == driver.cli.EXIT_INVALID_INPUT
    option = argv[1] if argv[0] == "--" else argv[0]
    assert option in capsys.readouterr().err


def test_queue_arguments_and_per_item_calibration(tmp_path, driver):
    queue = tmp_path / "queue.json"
    cfg = {"detector_backend": "rtdetr"}
    item = {"name": "a", "video": "a.mp4", "out_root": str(tmp_path)}
    opt, _ = driver.parse_driver_args(["--queue", str(queue), "--"])
    args = driver.cli.parse_pipeline_args(
        [
            "--save_npzs",
            "--per_frame_results",
            "--postprocessing_qc",
            "--max_seconds",
            "10",
            "--perf_output",
            "metrics.json",
        ],
        require_io=False,
    )
    driver.check_supported(args)
    assert args.no_save_videos
    queue.write_text(json.dumps({"items": [item]}))
    with pytest.raises(SystemExit) as exc:
        driver.load_queue(opt, args, cfg)
    assert exc.value.code == 2
    args.intrinsics_json = "shared.json"
    other = {**item, "name": "b", "video": "b.mp4", "intrinsics": "own.json"}
    queue.write_text(json.dumps({"items": [item, other]}))
    requests, _ = driver.load_queue(opt, args, cfg)
    assert [r.intrinsics for r in requests] == ["shared.json", "own.json"]
    for claim_dir, summary in (("claims", None), (None, "./metrics.json")):
        opt.claim_dir, opt.summary = claim_dir, summary
        with pytest.raises(SystemExit) as exc:
            driver.load_queue(opt, args, cfg)
        assert exc.value.code == 2


def test_queue_rejects_invalid_camera_and_ambiguous_saved_boxes(
    tmp_path, driver, capsys
):
    path = tmp_path / "queue.json"
    opt, _ = driver.parse_driver_args(["--queue", str(path), "--"])
    args = driver.cli.parse_pipeline_args(["--perspective_cropping"], require_io=False)
    cfg = {"detector_backend": "saved_bboxes", "saved_bbox_path": str(tmp_path)}
    item = {"name": "a", "video": "a/take.mp4", "out_root": str(tmp_path / "out")}
    for intrinsics in (None, "", 1, ["cam.json"]):
        path.write_text(json.dumps({"items": [dict(item, intrinsics=intrinsics)]}))
        with pytest.raises(SystemExit) as exc:
            driver.load_queue(opt, args, cfg)
        assert exc.value.code == 2
        assert "intrinsics" in capsys.readouterr().err

    args.intrinsics_json = "shared.json"
    other = dict(item, name="b", video="b/take.mp4", out_root=str(tmp_path / "other"))
    path.write_text(json.dumps({"items": [item, other]}))
    with pytest.raises(SystemExit):
        driver.load_queue(opt, args, cfg)
    assert "share saved boxes" in capsys.readouterr().err
    driver.load_queue(opt, args, {"detector_backend": "rtdetr"})
    other["out_root"] = item["out_root"]
    path.write_text(json.dumps({"items": [item, other]}))
    with pytest.raises(SystemExit):
        driver.load_queue(opt, args, {"detector_backend": "rtdetr"})
    assert "multiple items" in capsys.readouterr().err


def test_queue_reports_cannot_replace_inputs_or_claims(tmp_path, driver):
    path = tmp_path / "queue.json"
    opt, _ = driver.parse_driver_args(["--queue", str(path), "--"])
    args = driver.cli.parse_pipeline_args([], require_io=False)
    cfg = {"detector_backend": "saved_bboxes", "saved_bbox_path": str(tmp_path)}
    item = {"name": "a", "video": "a.mp4", "out_root": str(tmp_path / "out")}
    path.write_text(json.dumps({"items": [item]}))
    boxes = tmp_path / "a/a_left_bbox.json"
    boxes.parent.mkdir()
    boxes.write_text("{}")
    for target in (path, boxes, tmp_path, tmp_path / "out/a/quality_control.json"):
        args.perf_output = str(target)
        with pytest.raises(SystemExit) as exc:
            driver.load_queue(opt, args, cfg)
        assert exc.value.code == 2
    args.perf_output = None
    opt.summary = str(tmp_path / "claims/00000.claim")
    opt.claim_dir = str(tmp_path / "claims")
    with pytest.raises(SystemExit):
        driver.load_queue(opt, args, cfg)
    assert boxes.read_text() == "{}"
    assert json.loads(path.read_text())["items"] == [item]


@pytest.mark.parametrize("report", ["perf.json", "quality_control.json"])
def test_implicit_clip_reports_never_overwrite_queue(tmp_path, driver, report):
    folder = tmp_path / "a"
    folder.mkdir()
    path = folder / report
    content = json.dumps(
        {"items": [{"name": "a", "video": "a.mp4", "out_root": str(tmp_path)}]}
    )
    path.write_text(content)
    opt, _ = driver.parse_driver_args(["--queue", str(path), "--"])
    args = driver.cli.parse_pipeline_args([], require_io=False)
    with pytest.raises(SystemExit) as exc:
        driver.load_queue(opt, args, {"detector_backend": "rtdetr"})
    assert exc.value.code == 2
    assert path.read_text() == content


def test_queue_rendering_is_opt_in_and_profile_aware(monkeypatch, driver):
    parse = driver.cli.parse_pipeline_args
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", "full")
    assert not parse(["--input", "a.mp4", "--output_dir", "out"]).no_save_videos
    images = parse(["--save_images", "--save_crop_overlays"], require_io=False)
    assert images.no_save_videos and images.save_images
    driver.check_supported(images)
    assert not parse(["--save_videos"], require_io=False).no_save_videos
    with pytest.raises(SystemExit):
        parse(["--save_videos", "--no_save_videos"], require_io=False)
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", "release")
    for arg in ("--save_videos", "--save_images", "--save_crop_overlays"):
        with pytest.raises(SystemExit) as exc:
            parse([arg], require_io=False)
        assert exc.value.code == 2


@pytest.mark.parametrize(
    "extra",
    [
        ["--frame_batch_size", "64"],
        ["--device", "cpu"],
        ["--save_crop_overlays"],
        ["--save_crop_overlays", "--save_images", "--perspective_cropping"],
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


@pytest.mark.parametrize("profile", ["full", "release"])
def test_queue_help_does_not_advertise_legacy_frame_batching(
    monkeypatch, capsys, driver, profile
):
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", profile)
    with pytest.raises(SystemExit) as exc:
        driver.cli.parse_pipeline_args(["--help"], require_io=False)
    assert exc.value.code == 0
    # argparse may wrap a hyphenated word such as "per-item" after the hyphen.
    text = " ".join(capsys.readouterr().out.split()).replace("- ", "-")
    assert "per-item intrinsics" in text and "out_root" in text
    assert "--frame_batch_size FRAME_BATCH_SIZE" not in text
    assert "--background_model_load" not in text
    assert ("--save_videos" in text) == (profile == "full")
    if profile == "full":
        assert "--no-draw_skeleton" in text
    with pytest.raises(SystemExit) as exc:
        driver.parse_driver_args(["--help"])
    assert exc.value.code == 0
    driver_help = capsys.readouterr().out
    assert ("{off,block,whole}" in driver_help) == (profile == "full")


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
    from inference.pipeline import pipeline_three_stage as ts

    requests = [
        ts.ClipRequest(
            index=0, name="a", video="a.mp4", intrinsics=None, out_root="/r/out"
        )
    ]
    assert driver.default_summary_path(requests, None) == os.path.join(
        "/r", "three_stage_summary.json"
    )
    first = driver.default_summary_path(requests, "/r/claims")
    assert first.startswith(f"/r/three_stage_summary_{os.getpid()}_")
    assert first.endswith(".json")
    assert driver.default_summary_path(requests, "/r/claims") != first


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        (
            "run_egohand_three_stage.py",
            ("--queue", "throughput", "memory", "--frame_batch_size"),
        ),
        (
            "run_egohand_inference_pipeline.py",
            ("--input", "--output_dir", "--bbox_detector_config", "--frame_batch_size"),
        ),
        (
            "export_inference_weights.py",
            ("--checkpoint", "--output_dir", "--verify"),
        ),
    ],
)
def test_script_help_outside_source_tree(tmp_path, script, expected):
    import subprocess
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[2] / "scripts"
    env = os.environ.copy()
    # The image's /workspace on PYTHONPATH can mask broken script imports.
    env.pop("PYTHONPATH", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    result = subprocess.run(
        [sys.executable, scripts / script, "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    help_text = result.stdout.lower()
    for term in expected:
        assert term in help_text
