# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The config file: what the loader refuses by name, and what the pipeline
and the command line take from it."""

from __future__ import annotations

import dataclasses
import textwrap
import re
import shutil

import pytest
import yaml
from _app import EXAMPLE_DIR, ZED_SOURCE, guide_text

from isaaccapture_examples.televiz import app as televiz
from isaaccapture_examples.televiz.pipeline import config as config_module
from isaaccapture_examples.televiz.pipeline.config import AppConfig, ConfigError

CAMERA = "camera: {name: zed, type: zed, stereo: true, width: 1280, height: 720}"


def _write(tmp_path, text):
    path = tmp_path / "televiz.yaml"
    path.write_text(text)
    return path


@pytest.mark.parametrize(
    "config, message",
    [
        (
            f'source: {{{CAMERA}, rectify_alpha: "0.5"}}\n',
            r"source\.rectify_alpha takes a number, got '0\.5'",
        ),
        (
            f"source: {{{CAMERA}, calibration: 5}}\n",
            r"source\.calibration takes text, got 5",
        ),
        (
            ZED_SOURCE + 'pipeline: {max_runtime_s: "1"}\n',
            r"pipeline\.max_runtime_s takes a number, got '1'",
        ),
        (
            ZED_SOURCE + "pipeline: {stop_timeout_s: true}\n",
            r"pipeline\.stop_timeout_s takes a number, got True",
        ),
        (
            ZED_SOURCE + "pipeline: {stop_timeout_s: null}\n",
            r"pipeline\.stop_timeout_s takes a number, got None",
        ),
        (
            f"source: {{{CAMERA}, rectify_alpha: .nan}}\n",
            r"source\.rectify_alpha takes a number, got nan",
        ),
        (
            ZED_SOURCE + "pipeline: {stop_timeout_s: .inf}\n",
            r"pipeline\.stop_timeout_s takes a number, got inf",
        ),
    ],
    ids=[
        "quoted-number",
        "number-for-text",
        "quoted-optional",
        "flag",
        "nothing",
        "not-a-number",
        "endless",
    ],
)
def test_a_value_of_another_type_than_its_key_takes_is_refused_by_name(
    tmp_path, config, message
):
    with pytest.raises(ConfigError, match=message):
        AppConfig.load(_write(tmp_path, config))


@pytest.mark.parametrize(
    "pipeline, message",
    [
        ("{stats_interval_s: 0}", r"stats_interval_s must be above 0"),
        ("{max_runtime_s: -1}", r"max_runtime_s must be 0 or above"),
        ("{stop_timeout_s: 0}", r"stop_timeout_s must be a time above 0"),
    ],
)
def test_a_time_the_run_cannot_use_is_refused(tmp_path, pipeline, message):
    with pytest.raises(ConfigError, match=message):
        AppConfig.load(_write(tmp_path, ZED_SOURCE + f"pipeline: {pipeline}\n"))


def test_a_gravity_alignment_time_that_is_no_number_is_refused(tmp_path):
    config = ZED_SOURCE + "corrections: {gravity_align_s: .nan}\n"
    complaint = r"corrections\.gravity_align_s takes a number, got nan"
    with pytest.raises(ConfigError, match=complaint):
        AppConfig.load(_write(tmp_path, config))


def test_a_run_time_of_zero_is_a_time(tmp_path):
    config = ZED_SOURCE + "pipeline: {max_runtime_s: 0}\n"
    assert AppConfig.load(_write(tmp_path, config)).pipeline.max_runtime_s == 0


@pytest.mark.parametrize("option", [["--stats", "0"], ["--max-runtime", "-1"]])
def test_a_time_the_run_cannot_use_is_refused_on_the_command_line(tmp_path, option):
    with pytest.raises(SystemExit):
        televiz.main([str(_write(tmp_path, ZED_SOURCE)), *option])


def test_a_whole_number_is_a_number_and_an_optional_key_can_be_empty(tmp_path):
    config = ZED_SOURCE + "pipeline: {stats_interval_s: 5, max_runtime_s: null}\n"
    pipeline = AppConfig.load(_write(tmp_path, config)).pipeline
    assert (pipeline.stats_interval_s, pipeline.max_runtime_s) == (5, None)


def test_every_key_has_its_type_checked_or_is_left_to_the_code_that_reads_it():
    for name, section in config_module._SECTIONS.items():
        for key in dataclasses.fields(section):
            full = f"{name}.{key.name}"
            wrong = config_module._wrong_type(section, {key.name: object()}, name)
            left = {full, name} & set(config_module._OWN_CHECK)
            assert bool(wrong) != bool(left), full


@pytest.mark.parametrize(
    "config, message",
    [
        (ZED_SOURCE + "7: x\ntypo: y\n", r"unknown top-level key\(s\) \[7, 'typo'\]"),
        (
            f"source: {{{CAMERA}, 7: x, typo: y}}\n",
            r"source: unknown key\(s\) \[7, 'typo'\]",
        ),
    ],
    ids=["top-level", "in-a-section"],
)
def test_unknown_keys_are_named_whatever_their_types(tmp_path, config, message):
    with pytest.raises(ConfigError, match=message):
        AppConfig.load(_write(tmp_path, config))


def test_a_recording_that_is_not_there_fails_when_the_config_is_loaded(tmp_path):
    """As the shipped replay config does until it names the user's own."""
    recording = tmp_path / "clips" / "pair.mp4"
    config = _write(
        tmp_path,
        "source:\n"
        "  camera: {name: clip, type: video, stereo: true, path: clips/pair.mp4}\n"
        "  calibration: rig.yaml\n",
    )
    shutil.copy(
        EXAMPLE_DIR / "configs/stabilized/calibrations/calibration_params.yaml",
        tmp_path / "rig.yaml",
    )
    complaint = rf"no recording at {re.escape(str(recording))}: none ships with"
    with pytest.raises(ConfigError, match=complaint):
        AppConfig.load(config)
    recording.parent.mkdir()
    recording.touch()
    assert AppConfig.load(config).source.camera["path"] == str(recording)


def test_a_calibration_file_that_cannot_be_used_fails_when_the_config_is_loaded(
    tmp_path,
):
    (tmp_path / "pair.mp4").touch()
    config = _write(
        tmp_path,
        "source:\n"
        "  camera: {name: clip, type: video, stereo: true, path: pair.mp4}\n"
        "  calibration: rig.yaml\n",
    )
    with pytest.raises(ConfigError, match=r"cannot open calib .*rig\.yaml"):
        AppConfig.load(config)
    (tmp_path / "rig.yaml").write_text("K1: [[1, 0, 0], [0, 1, 0], [0, 0, 1]]\n")
    with pytest.raises(ConfigError, match=r"rig\.yaml' lacks .*D1, K2, D2, R, T"):
        AppConfig.load(config)


def test_the_stages_stop_budget_is_the_configs(tmp_path):
    config = AppConfig.load(
        _write(tmp_path, ZED_SOURCE + "pipeline: {stop_timeout_s: 20}\n")
    )
    assert televiz.build_pipeline(config).stop_timeout_s == 20.0


# A camera alone: no tracker, and no display section, which means xr.
NO_TRACKER = ZED_SOURCE + "pose: {type: none}\n"


def test_the_command_lines_mode_counts_for_the_rules_between_sections(tmp_path):
    path = _write(tmp_path, NO_TRACKER)
    with pytest.raises(ConfigError, match=r"display\.mode xr needs a tracker"):
        AppConfig.load(path)
    assert AppConfig.load(path, display_mode="none").display.mode == "none"
    with pytest.raises(
        ConfigError, match=r"\(--mode window\): display\.mode window needs a tracker"
    ):
        AppConfig.load(path, display_mode="window")


def test_mode_none_runs_a_config_that_has_no_tracker(tmp_path, monkeypatch, capsys):
    pytest.importorskip("isaaccapture", reason="needs isaaccapture")
    monkeypatch.setattr(televiz, "_configure_logging", lambda verbose: None)
    path = _write(tmp_path, NO_TRACKER)
    assert televiz.main([str(path), "--mode", "none", "--check"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(
        "no view: the camera in source.camera runs alone, with no tracker\n"
    )
    assert "pipeline stages: camera:zed\n" in out
    assert televiz.main([str(path), "--check"]) == 2  # xr, by default


def test_a_quoted_flag_is_refused_and_not_read_as_true(tmp_path):
    config = ZED_SOURCE + 'render: {stereo: "false"}\n'
    with pytest.raises(
        ConfigError, match=r"render\.stereo takes true or false, got 'false'"
    ):
        AppConfig.load(_write(tmp_path, config))


def test_the_guide_lists_every_key_with_its_default():
    text = guide_text()
    # The block under the guide's Configuration heading, wherever the page
    # puts it and however far it is indented there.
    start = text.index("display:\n", text.index(".. _televiz-configuration:"))
    start = text.rindex("\n", 0, start) + 1
    block = textwrap.dedent(
        text[start : text.index("A camera that is shown as", start)]
    )
    listed = yaml.safe_load(block.replace("{...}", "null"))
    defaults = {
        section.name: dataclasses.asdict(getattr(AppConfig(), section.name))
        for section in dataclasses.fields(AppConfig)
    }
    assert listed == defaults
