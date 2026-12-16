# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

from __future__ import annotations

import sys

import pytest

from inference.cli import parse_args


def _parse(monkeypatch, *extra: str, profile: str = "full"):
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", profile)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_egohand_inference_pipeline.py",
            "--input",
            "input.mp4",
            "--egohand_ckpt",
            "model.ckpt",
            "--output_dir",
            "output",
            *extra,
        ],
    )
    return parse_args()


@pytest.mark.parametrize("profile", ["full", "release"])
def test_backbone_compile_defaults_to_off(monkeypatch, profile):
    assert _parse(monkeypatch, profile=profile).backbone_compile == "off"
    args = _parse(monkeypatch, "--backbone_compile", "off", profile=profile)
    assert args.backbone_compile == "off"


@pytest.mark.parametrize("scope", ["block", "whole"])
def test_backbone_compile_preserves_the_configured_egohand_batch(monkeypatch, scope):
    args = _parse(monkeypatch, "--batch_size", "640", "--backbone_compile", scope)

    assert args.batch_size == 640
    assert args.backbone_compile == scope


@pytest.mark.parametrize(
    ("profile", "extra"),
    [
        ("full", ["--dino_compile"]),
        ("full", ["--backbone_compile"]),
        ("full", ["--backbone_compile", "graph"]),
        ("release", ["--backbone_compile", "block"]),
        ("release", ["--backbone_compile", "whole"]),
    ],
)
def test_invalid_compile_arguments(monkeypatch, capsys, profile, extra):
    with pytest.raises(SystemExit) as exc:
        _parse(monkeypatch, *extra, profile=profile)
    assert exc.value.code == 2
    assert extra[0] in capsys.readouterr().err


def test_smoothing_remains_enabled_by_default_and_can_be_disabled(monkeypatch):
    assert _parse(monkeypatch).postprocessing_smooth is True
    assert (
        _parse(monkeypatch, "--no-postprocessing_smooth").postprocessing_smooth is False
    )
    assert _parse(monkeypatch, "--postprocessing_smooth").postprocessing_smooth is True
