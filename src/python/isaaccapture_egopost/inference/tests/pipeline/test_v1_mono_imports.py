# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Public import and pickle paths for the v1 mono inference pipeline."""

import pickle
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

EGOPOST = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "name",
    [
        "cli",
        "pipeline",
        "pipeline_three_stage",
        "predictor",
        "crop_stream",
        "soma_batching",
        "results_io",
        "mhr_presort",
        "inference_weights",
    ],
)
def test_pipeline_modules_resolve_to_v1_mono(name):
    spec = find_spec(f"inference.pipeline.{name}")
    assert spec is not None and spec.origin is not None
    expected = EGOPOST / "inference" / "inference-v1-mono" / f"{name}.py"
    assert Path(spec.origin).resolve(strict=True) == expected


def test_cli_and_shared_media_import_without_inference_dependencies():
    script = """
import sys
sys.path.insert(0, sys.argv[1])

import inference.cli
from inference.pipeline.cli import parse_args
from inference.media import runtime_profile, video_io

assert parse_args is inference.cli.parse_args
assert parse_args(["--input", "clip.mp4", "--output_dir", "out"]).input == "clip.mp4"
loaded = {"torch", "cv2", "inference.hand_detector_2d"} & sys.modules.keys()
assert not loaded, loaded
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(EGOPOST)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_clip_request_pickle_preserves_public_class_identity():
    pytest.importorskip("cv2")
    pytest.importorskip("torch")
    from inference.pipeline.pipeline_three_stage import ClipRequest

    request = ClipRequest(1, "clip", "clip.mp4", None, "out")
    restored = pickle.loads(pickle.dumps(request))

    assert ClipRequest.__module__ == "inference.pipeline.pipeline_three_stage"
    assert type(restored) is ClipRequest
    assert restored == request
