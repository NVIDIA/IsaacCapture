# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The capture-QC policy loader: the shipped defaults file, a station's overrides, and what a session runs."""

import dataclasses
import hashlib

import pytest
import yaml

from egocap.recording import capture_qc_policy as policy_module
from egocap.recording.capture_qc import CaptureQcConfig, PolicySource
from egocap.recording.capture_qc_policy import (
    SHIPPED_POLICY_FILE,
    CaptureQcPolicy,
    CaptureQcPolicyError,
    capture_config_for,
    effective_mapping,
    load_policy,
    resolve_policy,
    validate_section,
)
from egocap.recording.episode_store import FieldSpec, NumericSourceSpec, VideoSourceSpec

TRACKING = (("tracker", "head"), ("tracker", "left"))
GLOVES = (("glove", "left_hand"), ("glove", "right_hand"))
NUMERIC = (
    NumericSourceSpec("tracker", (FieldSpec("head", "float64", (4, 4)), FieldSpec("left", "float64", (4, 4)))),
    NumericSourceSpec(
        "glove", (FieldSpec("left_hand", "float64", (25, 4, 4)), FieldSpec("right_hand", "float64", (25, 4, 4)))
    ),
)
VIDEO = (VideoSourceSpec("cam_a", 64, 48, 60.0), VideoSourceSpec("cam_b", 64, 48, 30.0))


def _thresholds(policy):
    """A policy without the record of where its values came from."""
    return dataclasses.replace(policy, source=PolicySource())


def _flat_keys(mapping, prefix=""):
    """Every leaf key of a nested mapping, dotted."""
    keys = set()
    for name, value in mapping.items():
        if isinstance(value, dict):
            keys |= _flat_keys(value, f"{prefix}{name}.")
        else:
            keys.add(f"{prefix}{name}")
    return keys


def test_the_shipped_file_resolves_to_exactly_the_built_in_values():
    assert _thresholds(load_policy()) == CaptureQcPolicy()


def test_the_shipped_file_documents_every_key_a_defaults_file_may_hold():
    documented = _flat_keys(yaml.safe_load(SHIPPED_POLICY_FILE.read_text()))
    assert documented == set(policy_module._FILE_KEYS)


def test_every_policy_field_is_reachable_from_a_key_and_no_key_is_orphaned():
    reachable = {name for name, _ in (*policy_module._FILE_KEYS.values(), *policy_module._STATION_KEYS.values())}
    assert reachable | {"source"} == {f.name for f in dataclasses.fields(CaptureQcPolicy)}


def test_the_built_in_numbers_are_the_checkers_own_defaults():
    policy, checker = CaptureQcPolicy(), CaptureQcConfig()
    config = capture_config_for(policy, ("cam_a",), TRACKING)
    # Built from the policy, every threshold the two share is the checker's default: one authority per number.
    shared = {
        f.name
        for f in dataclasses.fields(CaptureQcConfig)
        if isinstance(getattr(checker, f.name), (int, float)) and not isinstance(getattr(checker, f.name), bool)
    }
    assert shared and all(getattr(config, name) == getattr(checker, name) for name in shared)


def test_quarantine_is_on_and_no_gate_is_switched_to_trial_by_default():
    policy = CaptureQcPolicy()
    assert policy.enabled and policy.quarantine and policy.camera_min_fps_enabled and policy.freeze_enabled
    assert not policy.tracking_gap_marks_bad and not policy.duration_marks_bad and not policy.gloves_expected
    assert not hasattr(policy, "camera_min_fps_rejects")


def test_the_loaded_policy_names_its_file_by_base_name_and_digest_only():
    source = load_policy().source
    assert source.defaults_file == "data_check_config.yaml"
    assert source.defaults_sha256 == hashlib.sha256(SHIPPED_POLICY_FILE.read_bytes()).hexdigest()
    assert source.station_overrides == ()


def test_a_station_section_overrides_one_key_and_leaves_the_rest():
    policy = load_policy(station={"guardrails": {"camera_min_fps_ratio": 0.8}})
    assert policy.camera_min_fps_ratio == 0.8
    assert dataclasses.replace(_thresholds(policy), camera_min_fps_ratio=0.86) == CaptureQcPolicy()
    assert policy.source.station_overrides == (("guardrails.camera_min_fps_ratio", 0.8),)


def test_the_station_section_wins_over_the_file_which_wins_over_the_built_in_value(tmp_path):
    path = tmp_path / "site.yaml"
    path.write_text("guardrails:\n  freeze_seconds: 2.0\n  flat_seconds: 3.0\nduration:\n  marks_bad: true\n")
    policy = load_policy(path, {"guardrails": {"freeze_seconds": 4, "quarantine": False}})
    assert (policy.freeze_seconds, policy.flat_seconds, policy.duration_marks_bad) == (4.0, 3.0, True)
    assert policy.quarantine is False and policy.tracking_gap_seconds == 1.0
    assert policy.source.defaults_file == "site.yaml"
    assert policy.source.station_overrides == (
        ("guardrails.freeze_seconds", 4.0),
        ("guardrails.quarantine", False),
    )


def test_an_empty_file_and_an_empty_section_set_nothing(tmp_path):
    (tmp_path / "empty.yaml").write_text("# nothing configured\n")
    assert _thresholds(load_policy(tmp_path / "empty.yaml", {})) == CaptureQcPolicy()
    assert _thresholds(resolve_policy()) == CaptureQcPolicy()
    assert _thresholds(resolve_policy({"guardrails": None, "duration": {"default": None}})) == CaptureQcPolicy()


def test_whole_numbers_are_accepted_for_thresholds_and_stored_as_floats():
    policy = resolve_policy({"guardrails": {"freeze_seconds": 2, "camera_min_fps_ratio": 1}})
    assert policy.freeze_seconds == 2.0 and isinstance(policy.freeze_seconds, float)
    assert policy.camera_min_fps_ratio == 1.0


@pytest.mark.parametrize(
    ("section", "named"),
    [
        ({"guardrails": {"camera_min_fps_rejects": False}}, "unknown key 'guardrails.camera_min_fps_rejects'"),
        ({"guardrails": {"frozen_seconds": 1.0}}, "unknown key 'guardrails.frozen_seconds'"),
        ({"timestamp": {"coverage_threshold": 0.9}}, "unknown key 'timestamp.coverage_threshold'"),
        ({"pico_body_joints": {"enabled": True}}, "unknown key 'pico_body_joints'"),
        ({"duration": {"default": {"shortest": 1}}}, "unknown key 'duration.default.shortest'"),
        ({"guardrails": {"enabled": "yes"}}, "guardrails.enabled must be true or false, got 'yes'"),
        ({"guardrails": {"quarantine": 1}}, "guardrails.quarantine must be true or false, got 1"),
        ({"guardrails": {"freeze_seconds": "1.0"}}, "guardrails.freeze_seconds must be a finite number > 0"),
        ({"guardrails": {"freeze_seconds": True}}, "guardrails.freeze_seconds must be a finite number > 0"),
        ({"guardrails": {"freeze_seconds": 0}}, "guardrails.freeze_seconds must be a finite number > 0, got 0"),
        ({"guardrails": {"freeze_eps": float("inf")}}, "guardrails.freeze_eps must be a finite number > 0"),
        (
            {"guardrails": {"camera_min_fps_ratio": 1.5}},
            "guardrails.camera_min_fps_ratio must be a number > 0 and",
        ),
        ({"guardrails": {"camera_min_fps_ratio": 0}}, "guardrails.camera_min_fps_ratio must be a number > 0 and"),
        ({"guardrails": {"dead_frac_identical": "0.9"}}, "guardrails.dead_frac_identical must be a number > 0"),
        ({"guardrails": {"max_dropped_frames": 1.5}}, "guardrails.max_dropped_frames must be an integer >= 0"),
        ({"guardrails": {"max_dropped_frames": -1}}, "guardrails.max_dropped_frames must be an integer >= 0"),
        (
            {"guardrails": {"camera_frame_parity_max_diff": True}},
            "camera_frame_parity_max_diff must be an integer",
        ),
        ({"timestamp": {"fps_deviation_pct": -5}}, "timestamp.fps_deviation_pct must be a finite number > 0"),
        ({"duration": {"default": {"min_duration_s": -1}}}, "duration.default.min_duration_s must be a finite"),
        ({"duration": {"default": {"min_duration_s": "1"}}}, "duration.default.min_duration_s must be a finite"),
        (
            {"duration": {"default": {"max_duration_s": 0.5}}},
            "max_duration_s must be above min_duration_s, got 0.5",
        ),
        ({"guardrails": [1, 2]}, "guardrails must be a mapping"),
        ({"duration": {"default": 600}}, "duration.default must be a mapping"),
        (["guardrails"], "the data-check configuration must be a mapping"),
    ],
)
def test_an_unknown_key_a_wrong_type_and_an_out_of_range_value_are_each_refused_by_name(section, named):
    with pytest.raises(CaptureQcPolicyError) as raised:
        resolve_policy(section)
    assert named in str(raised.value)
    # The same key is refused the same way in a station's section.
    with pytest.raises(CaptureQcPolicyError):
        resolve_policy({}, section)


def test_the_duration_bounds_are_checked_on_the_merged_result():
    with pytest.raises(CaptureQcPolicyError, match="max_duration_s must be above min_duration_s"):
        resolve_policy(
            {"duration": {"default": {"max_duration_s": 30}}}, {"duration": {"default": {"min_duration_s": 60}}}
        )


def test_a_camera_rate_override_belongs_to_a_station_section_only():
    rates = {"guardrails": {"camera_expected_fps": {"cam_a": 30}}}
    assert resolve_policy({}, rates).camera_expected_fps == (("cam_a", 30.0),)
    with pytest.raises(CaptureQcPolicyError, match="allowed only in a station's data_check section"):
        resolve_policy(rates)
    assert validate_section(rates, station=True) == {"guardrails.camera_expected_fps": (("cam_a", 30.0),)}


@pytest.mark.parametrize(
    ("rates", "named"),
    [
        ([("cam_a", 30)], "must map camera names to rates in Hz"),
        ({1: 30}, "must map camera names to rates in Hz"),
        ({"": 30}, "must map camera names to rates in Hz"),
        ({"cam_a": 0}, "rate for 'cam_a' must be a finite number > 0"),
        ({"cam_a": "60"}, "rate for 'cam_a' must be a finite number > 0"),
        ({"cam_a": True}, "rate for 'cam_a' must be a finite number > 0"),
    ],
)
def test_a_malformed_camera_rate_override_is_refused_by_name(rates, named):
    with pytest.raises(CaptureQcPolicyError) as raised:
        resolve_policy({}, {"guardrails": {"camera_expected_fps": rates}})
    assert "guardrails.camera_expected_fps" in str(raised.value) and named in str(raised.value)


@pytest.mark.parametrize(
    ("content", "named"),
    [
        (b"guardrails:\n  freeze_seconds: 1.0\n  freeze_seconds: 2.0\n", "duplicate key 'freeze_seconds'"),
        (b"guardrails: [unclosed\n", "cannot be read"),
        (b"\xff\xfe not utf-8", "cannot be read"),
        (b"? [a, b]\n: 1\n", "cannot be read"),
    ],
)
def test_a_file_that_cannot_be_parsed_is_refused_and_named_without_its_directory(tmp_path, content, named):
    path = tmp_path / "broken.yaml"
    path.write_bytes(content)
    with pytest.raises(CaptureQcPolicyError) as raised:
        load_policy(path)
    assert named in str(raised.value) and str(tmp_path) not in str(raised.value)


def test_a_missing_file_is_refused_and_named_by_base_name():
    with pytest.raises(CaptureQcPolicyError, match="data-check file absent.yaml cannot be read"):
        load_policy(SHIPPED_POLICY_FILE.with_name("absent.yaml"))


def test_switching_capture_qc_off_yields_no_configuration():
    assert capture_config_for(resolve_policy({"guardrails": {"enabled": False}}), ("cam_a",), TRACKING) is None


def test_the_session_configuration_declares_every_camera_and_the_tracking_streams():
    config = capture_config_for(CaptureQcPolicy(), ("cam_a", "cam_b"), TRACKING, GLOVES)
    assert config.camera_expected_fps == (("cam_a", None), ("cam_b", None))
    assert config.camera_expected_size == (("cam_a", None), ("cam_b", None))
    assert config.pose_streams == TRACKING and config.tracking_gap_sources == ("tracker",)
    assert config.duration_limits_s == (1.0, 600.0) and config.camera_parity == ()
    assert config.problems(NUMERIC, VIDEO) == []
    resolved = config.resolved(VIDEO)
    assert resolved.camera_expected_fps == (("cam_a", 60.0), ("cam_b", 30.0))
    assert resolved.camera_expected_size == (("cam_a", (64, 48)), ("cam_b", (64, 48)))


def test_glove_streams_are_judged_only_where_the_station_expects_gloves():
    expected = capture_config_for(
        resolve_policy({"guardrails": {"gloves_expected": True}}), ("cam_a",), TRACKING, GLOVES
    )
    assert expected.pose_streams == TRACKING + GLOVES and expected.tracking_gap_sources == ("tracker", "glove")
    assert expected.problems(NUMERIC, VIDEO) == []


def test_every_switch_and_threshold_of_the_policy_reaches_the_session_configuration():
    section = {
        "guardrails": {
            "camera_min_fps_enabled": False,
            "camera_min_fps_ratio": 0.5,
            "camera_frame_parity_enabled": True,
            "camera_frame_parity_max_diff": 7,
            "freeze_enabled": False,
            "freeze_seconds": 3.0,
            "freeze_eps": 0.01,
            "tracking_gap_seconds": 4.0,
            "tracking_gap_marks_bad": True,
            "max_dropped_frames": 9,
            "drop_window_s": 5.0,
            "flat_seconds": 6.0,
            "flat_motion_eps": 0.02,
            "zero_pose_eps": 0.03,
            "dead_stream_enabled": False,
            "dead_std_eps": 0.04,
            "dead_frac_identical": 0.5,
        },
        "timestamp": {"fps_deviation_pct": 25.0},
        "duration": {"default": {"min_duration_s": 2.0, "max_duration_s": 90.0}, "marks_bad": True},
        "resolution": {"enabled": False},
    }
    config = capture_config_for(resolve_policy(section), ("cam_a", "cam_b"), TRACKING)
    assert (config.camera_min_fps_enabled, config.camera_min_fps_ratio) == (False, 0.5)
    assert config.camera_parity == ("cam_a", "cam_b") and config.camera_parity_max_diff == 7
    assert (config.freeze_enabled, config.freeze_seconds, config.freeze_eps) == (False, 3.0, 0.01)
    assert (config.tracking_gap_seconds, config.tracking_gap_marks_bad) == (4.0, True)
    assert (config.max_dropped_frames, config.drop_window_s) == (9, 5.0)
    assert (config.flat_seconds, config.flat_eps, config.zero_pose_eps) == (6.0, 0.02, 0.03)
    assert (config.dead_stream_enabled, config.dead_std_eps, config.dead_frac_identical) == (False, 0.04, 0.5)
    assert config.fps_deviation_pct == 25.0
    assert (config.duration_limits_s, config.duration_marks_bad) == ((2.0, 90.0), True)
    assert config.camera_expected_size == ()
    assert config.problems(NUMERIC, VIDEO) == []


def test_frame_parity_needs_two_cameras_to_compare():
    policy = resolve_policy({"guardrails": {"camera_frame_parity_enabled": True}})
    assert capture_config_for(policy, ("cam_a",), TRACKING).camera_parity == ()


def test_a_station_rate_replaces_the_declared_one_and_a_rate_for_an_unrecorded_camera_is_refused_at_open():
    policy = resolve_policy({}, {"guardrails": {"camera_expected_fps": {"cam_a": 30, "ghost": 15}}})
    config = capture_config_for(policy, ("cam_a", "cam_b"), TRACKING)
    assert config.camera_expected_fps == (("cam_a", 30.0), ("cam_b", None), ("ghost", 15.0))
    assert config.problems(NUMERIC, VIDEO) == ["camera_expected_fps names unknown video source 'ghost'"]
    assert config.resolved(VIDEO).camera_expected_fps[:2] == (("cam_a", 30.0), ("cam_b", 30.0))


def test_the_session_configuration_carries_where_the_values_came_from():
    policy = load_policy(station={"guardrails": {"quarantine": False}})
    assert capture_config_for(policy, ("cam_a",), TRACKING).source == policy.source


def test_the_effective_mapping_has_the_shape_of_the_file_with_the_resolved_values():
    policy = resolve_policy(
        {"guardrails": {"freeze_seconds": 2.0}}, {"guardrails": {"camera_expected_fps": {"cam_a": 30}}}
    )
    effective = effective_mapping(policy)
    assert effective["guardrails"]["freeze_seconds"] == 2.0 and effective["guardrails"]["quarantine"] is True
    assert effective["guardrails"]["camera_expected_fps"] == {"cam_a": 30.0}
    assert effective["duration"] == {
        "default": {"min_duration_s": 1.0, "max_duration_s": 600.0},
        "marks_bad": False,
    }
    assert effective["timestamp"] == {"fps_deviation_pct": 10.0} and effective["resolution"] == {"enabled": True}
    # Everything the file documents is reported, plus the station-only key.
    assert _flat_keys(effective_mapping(CaptureQcPolicy())) == set(policy_module._FILE_KEYS)
