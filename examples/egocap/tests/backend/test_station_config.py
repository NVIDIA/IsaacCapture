# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Deployment station YAML loader: flat/merged layouts, validation, and the unset-path default."""

from pathlib import Path
from typing import get_args

import pytest

from capture_server import protocol as p
from egocap.recording.video_writer_backends import VideoEncoderKind
from egocap_web.station_config import (
    DEFAULT_VIDEO_ENCODER,
    STATION_CONFIG_ENV,
    ResolvedStation,
    StationConfigError,
    load_station_config,
    station_config_path_from_env,
)


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "station.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_unset_path_returns_none(tmp_path):
    assert load_station_config(None) is None


def test_flat_file_with_station_name_uses_it_as_id(tmp_path):
    path = _write(
        tmp_path,
        """
meta:
  egocap_station_name: Station 01
  operator_name: Alex
recording:
  data_dir: ./recordings
""",
    )
    resolved = load_station_config(path)
    assert resolved == ResolvedStation(
        station_id="Station 01",
        station_label="Station 01",
        operator_name="Alex",
        auto_fill_operator_name=False,
        task_description=None,
        data_dir=tmp_path / "recordings",
        cameras=(),
        latency={},
        alignment_index=None,
    )


def test_flat_file_without_station_name_gets_generic_id(tmp_path):
    path = _write(tmp_path, "meta: {}\n")
    resolved = load_station_config(path)
    assert resolved.station_id == "station_01"
    assert resolved.station_label is None
    assert resolved.operator_name == ""
    assert resolved.auto_fill_operator_name is False


def test_merged_file_selects_first_entry_in_yaml_order(tmp_path):
    path = _write(
        tmp_path,
        """
stations:
  station_02:
    meta:
      egocap_station_name: Station 02
  station_01:
    meta:
      egocap_station_name: Station 01
""",
    )
    resolved = load_station_config(path)
    assert resolved.station_id == "station_02"
    assert resolved.station_label == "Station 02"


def test_merged_file_with_empty_stations_mapping_is_rejected(tmp_path):
    path = _write(tmp_path, "stations: {}\n")
    with pytest.raises(StationConfigError, match="nonempty mapping"):
        load_station_config(path)


def test_duplicate_top_level_key_is_rejected(tmp_path):
    path = _write(tmp_path, "meta:\n  operator_name: A\nmeta:\n  operator_name: B\n")
    with pytest.raises(StationConfigError, match="duplicate key"):
        load_station_config(path)


def test_duplicate_station_key_in_merged_file_is_rejected(tmp_path):
    path = _write(
        tmp_path,
        """
stations:
  station_01:
    meta: {}
  station_01:
    meta: {}
""",
    )
    with pytest.raises(StationConfigError, match="duplicate key"):
        load_station_config(path)


def test_missing_file_is_a_station_config_error(tmp_path):
    with pytest.raises(StationConfigError, match="cannot read"):
        load_station_config(tmp_path / "missing.yaml")


def test_malformed_yaml_is_a_station_config_error(tmp_path):
    path = _write(tmp_path, "meta: [unbalanced\n")
    with pytest.raises(StationConfigError, match="not valid YAML"):
        load_station_config(path)


def test_non_utf8_file_is_a_station_config_error(tmp_path):
    path = tmp_path / "station.yaml"
    path.write_bytes("meta:\n  operator_name: Álex\n".encode("latin-1"))
    with pytest.raises(StationConfigError, match="not valid UTF-8"):
        load_station_config(path)


def test_an_out_of_range_date_scalar_is_a_station_config_error(tmp_path):
    # Not a YAMLError: PyYAML's own timestamp constructor raises a plain ValueError from
    # datetime's own validation (month 13 is impossible) for a bare (unquoted) date scalar.
    path = _write(tmp_path, "meta:\n  operator_name: 2026-13-45\n")
    with pytest.raises(StationConfigError, match="not valid"):
        load_station_config(path)


def test_an_unhashable_mapping_key_is_a_station_config_error(tmp_path):
    path = _write(tmp_path, "meta:\n  ? [a, b]\n  : value\n")
    with pytest.raises(StationConfigError, match="not valid"):
        load_station_config(path)


def test_non_mapping_document_is_rejected(tmp_path):
    path = _write(tmp_path, "- just\n- a\n- list\n")
    with pytest.raises(StationConfigError, match="must be a mapping"):
        load_station_config(path)


@pytest.mark.parametrize(
    "yaml_text,message",
    [
        ("meta:\n  operator_name: 5\n", "must be a string"),
        ("recording:\n  data_dir: 5\n", "nonempty string"),
        ("meta: not-a-mapping\n", "must be a mapping"),
        ("recording: not-a-mapping\n", "must be a mapping"),
        ("meta:\n  auto_fill_operator_name: 1\n", "must be a boolean"),
    ],
)
def test_invalid_consumed_field_types_are_rejected(tmp_path, yaml_text, message):
    path = _write(tmp_path, yaml_text)
    with pytest.raises(StationConfigError, match=message):
        load_station_config(path)


def test_auto_fill_operator_name_can_be_opted_into(tmp_path):
    path = _write(tmp_path, "meta:\n  operator_name: Alex\n  auto_fill_operator_name: true\n")
    assert load_station_config(path).auto_fill_operator_name is True


def test_relative_data_dir_resolves_against_the_config_files_own_directory(tmp_path):
    sub = tmp_path / "deploy"
    sub.mkdir()
    path = sub / "station.yaml"
    path.write_text("recording:\n  data_dir: ../recordings\n", encoding="utf-8")
    resolved = load_station_config(path)
    assert resolved.data_dir == sub / "../recordings"
    assert resolved.data_dir.resolve() == tmp_path / "recordings"


def test_absolute_data_dir_is_used_as_is(tmp_path):
    path = _write(tmp_path, f"recording:\n  data_dir: {tmp_path / 'abs'}\n")
    resolved = load_station_config(path)
    assert resolved.data_dir == tmp_path / "abs"


def test_no_video_sources_is_an_explicit_empty_camera_selection(tmp_path):
    path = _write(tmp_path, "meta:\n  operator_name: Alex\n")
    resolved = load_station_config(path)
    assert resolved.cameras == ()


def test_video_sources_become_arbitrary_named_camera_selections(tmp_path):
    path = _write(
        tmp_path,
        """
video_sources:
- type: oak_camera
  name: some_custom_camera_name
- type: oak_camera
  name: another_camera
""",
    )
    resolved = load_station_config(path)
    assert resolved.cameras == (
        p.CameraSelection(name="some_custom_camera_name", type=p.CameraType.OAK_D_COLOR),
        p.CameraSelection(name="another_camera", type=p.CameraType.OAK_D_COLOR),
    )


def test_an_unsupported_video_source_type_is_a_station_config_error(tmp_path):
    path = _write(tmp_path, "video_sources:\n- type: some_other_camera\n  name: head_human_camera\n")
    with pytest.raises(StationConfigError, match="oak_camera"):
        load_station_config(path)


def test_an_unhashable_video_source_type_does_not_crash(tmp_path):
    path = _write(tmp_path, "video_sources:\n- type: [not, a, string]\n  name: head_human_camera\n")
    with pytest.raises(StationConfigError, match="oak_camera"):
        load_station_config(path)


def test_a_duplicate_video_source_name_is_a_station_config_error(tmp_path):
    path = _write(
        tmp_path,
        "video_sources:\n- type: oak_camera\n  name: dup\n- type: oak_camera\n  name: dup\n",
    )
    with pytest.raises(StationConfigError, match="duplicate"):
        load_station_config(path)


def test_too_many_video_sources_is_a_station_config_error(tmp_path):
    entries = "\n".join(f"- type: oak_camera\n  name: cam{i}" for i in range(4))
    path = _write(tmp_path, f"video_sources:\n{entries}\n")
    with pytest.raises(StationConfigError, match="at most 3"):
        load_station_config(path)


def test_station_config_path_from_env(monkeypatch, tmp_path):
    monkeypatch.delenv(STATION_CONFIG_ENV, raising=False)
    assert station_config_path_from_env() is None

    monkeypatch.setenv(STATION_CONFIG_ENV, "")
    assert station_config_path_from_env() is None

    monkeypatch.setenv(STATION_CONFIG_ENV, str(tmp_path / "x.yaml"))
    assert station_config_path_from_env() == tmp_path / "x.yaml"


_SHIPPED_TEMPLATE = (
    Path(__file__).resolve().parents[2] / "recording" / "egocap" / "stations" / "ego_stations.example.yaml"
)


def test_the_shipped_template_resolves_a_real_station_label():
    # A deployment that copies the shipped template as-is (the documented first step) must get a
    # real, distinct label -- not the generic development default every station would otherwise
    # share if meta.egocap_station_name were left blank.
    resolved = load_station_config(_SHIPPED_TEMPLATE)
    assert resolved.station_id == "station_01"
    assert resolved.station_label == "Station 01"
    assert resolved.auto_fill_operator_name is False


def test_the_sensing_station_file_requests_no_cameras_and_aligns_on_the_sender_stream():
    resolved = load_station_config(_SHIPPED_TEMPLATE.with_name("ego_stations.sensing.yaml"))
    assert resolved.station_id == "station_01"
    assert resolved.cameras == ()
    assert resolved.alignment_index == "head"


def _latency_yaml(**seconds):
    return "alignment:\n  tracking_latency_s:\n" + "".join(
        f"    {name}: {value}\n" for name, value in seconds.items()
    )


def test_tracking_source_latencies_are_resolved_in_seconds(tmp_path):
    path = _write(tmp_path, _latency_yaml(pico_controller=0.05, manus_glove=1))
    assert load_station_config(path).latency == {"pico_controller": 0.05, "manus_glove": 1.0}


def test_numeric_sources_latency_is_ignored(tmp_path):
    path = _write(
        tmp_path,
        "numeric_sources:\n  - name: pico_controller\n    latency: 0.1\n  - name: manus_glove\n  - just_a_string\n",  # noqa: E501
    )
    assert load_station_config(path).latency == {}


def test_absent_or_empty_tracking_latency_resolves_to_no_latency(tmp_path):
    assert load_station_config(_write(tmp_path, "alignment:\n  tracking_latency_s:\n")).latency == {}
    assert load_station_config(_write(tmp_path, "alignment: {}\n")).latency == {}


@pytest.mark.parametrize("value", ["true", "'0.1'", "-0.1", ".inf", ".nan", "[1]"])
def test_an_invalid_tracking_latency_is_a_station_config_error(tmp_path, value):
    path = _write(tmp_path, _latency_yaml(pico_controller=value))
    with pytest.raises(StationConfigError, match="tracking_latency_s.pico_controller must be"):
        load_station_config(path)


def test_a_tracking_latency_for_an_unknown_source_is_a_station_config_error(tmp_path):
    with pytest.raises(StationConfigError, match="unknown source 'head'"):
        load_station_config(_write(tmp_path, _latency_yaml(head=0.1)))


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("alignment: [1]\n", "'alignment' must be a mapping"),
        ("alignment: []\n", "'alignment' must be a mapping"),
        ("alignment: 0\n", "'alignment' must be a mapping"),
        ("alignment:\n  tracking_latency_s: 0\n", "tracking_latency_s must be a mapping"),
        ("alignment:\n  tracking_latency_s: []\n", "tracking_latency_s must be a mapping"),
        ("alignment:\n  tracking_latency_s: [0.1]\n", "tracking_latency_s must be a mapping"),
    ],
)
def test_a_non_mapping_alignment_or_tracking_latency_is_a_station_config_error(tmp_path, text, match):
    with pytest.raises(StationConfigError, match=match):
        load_station_config(_write(tmp_path, text))


_CAMERAS = "video_sources:\n  - type: oak_camera\n    name: head\n  - type: oak_camera\n    name: wrist\n"


def test_alignment_is_off_without_an_index_source_even_with_cameras(tmp_path):
    assert load_station_config(_write(tmp_path, _CAMERAS)).alignment_index is None


def test_alignment_index_source_can_be_named(tmp_path):
    path = _write(tmp_path, _CAMERAS + "alignment:\n  index_source: wrist\n")
    assert load_station_config(path).alignment_index == "wrist"


def test_alignment_can_be_disabled(tmp_path):
    path = _write(tmp_path, _CAMERAS + "alignment:\n  enabled: false\n  index_source: head\n")
    assert load_station_config(path).alignment_index is None


def test_alignment_is_off_without_an_alignment_section(tmp_path):
    assert load_station_config(_write(tmp_path, "meta: {}\n")).alignment_index is None


@pytest.mark.parametrize("section", ["[a, b]", "yes", "3"])
def test_a_non_mapping_alignment_section_is_a_station_config_error(tmp_path, section):
    with pytest.raises(StationConfigError, match="alignment"):
        load_station_config(_write(tmp_path, _CAMERAS + f"alignment: {section}\n"))


_NAMED = "meta:\n  egocap_station_name: Bench 7\n"


def test_recording_video_encoder_defaults_to_software_h264(tmp_path):
    resolved = load_station_config(_write(tmp_path, _NAMED))
    assert (resolved.video_encoder, resolved.video_encoder_options) == ("ffmpeg_h264", None)


def test_recording_video_encoder_and_options_resolve_into_the_station(tmp_path):
    path = _write(
        tmp_path,
        _NAMED + "recording:\n  video_encoder: ffmpeg_h264_nvenc\n  video_encoder_options:\n    crf: 12\n",
    )
    resolved = load_station_config(path)
    assert (resolved.video_encoder, resolved.video_encoder_options) == ("ffmpeg_h264_nvenc", {"crf": 12})


@pytest.mark.parametrize(
    "recording",
    [
        "video_encoder: x265",
        "video_encoder: ffmpeg_h264\n  video_encoder_options: {crf: 99}",
        "video_encoder: opencv_mp4v\n  video_encoder_options: {crf: 20}",
        "video_encoder: ffmpeg_h264_nvenc\n  video_encoder_options: {preset: []}",
    ],
)
def test_an_invalid_recording_video_encoder_is_a_station_config_error_naming_the_station(tmp_path, recording):
    with pytest.raises(StationConfigError, match="Bench 7"):
        load_station_config(_write(tmp_path, _NAMED + f"recording:\n  {recording}\n"))


@pytest.mark.parametrize("options", ["5", "['crf']"])
def test_non_mapping_video_encoder_options_are_a_station_config_error_naming_the_station(tmp_path, options):
    with pytest.raises(StationConfigError, match="Bench 7"):
        load_station_config(_write(tmp_path, _NAMED + f"recording:\n  video_encoder_options: {options}\n"))


def test_nvenc_accepts_an_x264_preset_name_and_keeps_the_raw_options(tmp_path):
    path = _write(
        tmp_path,
        _NAMED + "recording:\n  video_encoder: ffmpeg_h264_nvenc\n  video_encoder_options:\n    preset: medium\n",
    )
    resolved = load_station_config(path)
    assert (resolved.video_encoder, resolved.video_encoder_options) == ("ffmpeg_h264_nvenc", {"preset": "medium"})


def test_a_null_video_encoder_is_the_default_encoder(tmp_path):
    resolved = load_station_config(_write(tmp_path, _NAMED + "recording:\n  video_encoder: null\n"))
    assert (resolved.video_encoder, resolved.video_encoder_options) == (DEFAULT_VIDEO_ENCODER, None)


def test_the_accepted_encoder_names_are_exactly_the_writers_kinds(tmp_path):
    for kind in get_args(VideoEncoderKind):
        resolved = load_station_config(_write(tmp_path, _NAMED + f"recording:\n  video_encoder: {kind}\n"))
        assert resolved.video_encoder == kind
    with pytest.raises(StationConfigError, match="not supported"):
        load_station_config(_write(tmp_path, _NAMED + "recording:\n  video_encoder: not_a_writer\n"))


def test_a_station_without_a_data_check_section_overrides_no_threshold(tmp_path):
    assert load_station_config(_write(tmp_path, "meta: {egocap_station_name: Station 01}\n")).data_check is None
    assert load_station_config(_write(tmp_path, "data_check:\n")).data_check is None


def test_the_data_check_section_is_kept_as_written_once_every_key_is_accepted(tmp_path):
    station = load_station_config(
        _write(
            tmp_path,
            """
stations:
  station_01:
    data_check:
      guardrails:
        camera_min_fps_ratio: 0.80
        gloves_expected: true
        quarantine: false
        camera_expected_fps: {head_human_camera: 60}
      duration:
        marks_bad: true
""",
        )
    )
    assert station.data_check == {
        "guardrails": {
            "camera_min_fps_ratio": 0.80,
            "gloves_expected": True,
            "quarantine": False,
            "camera_expected_fps": {"head_human_camera": 60},
        },
        "duration": {"marks_bad": True},
    }


@pytest.mark.parametrize(
    ("section", "named"),
    [
        ("{guardrails: {camera_min_fps_rejects: false}}", "unknown key 'guardrails.camera_min_fps_rejects'"),
        ("{guardrails: {camera_min_fps_ratio: 1.5}}", "guardrails.camera_min_fps_ratio must be a number > 0"),
        ("{guardrails: {quarantine: sometimes}}", "guardrails.quarantine must be true or false"),
        ("{guardrails: {camera_expected_fps: {head: 0}}}", "rate for 'head' must be a finite number > 0"),
        ("[guardrails]", "must be a mapping"),
    ],
)
def test_a_bad_data_check_key_fails_the_station_load_naming_the_station_and_the_key(tmp_path, section, named):
    path = _write(tmp_path, f"stations:\n  station_07:\n    data_check: {section}\n")
    with pytest.raises(StationConfigError) as raised:
        load_station_config(path)
    assert "station 'station_07': data_check: " in str(raised.value) and named in str(raised.value)


_CAMERA = "video_sources:\n  - name: cam\n    type: oak_camera\n    params:\n      "


@pytest.mark.parametrize(
    "yaml_text",
    [
        # A credential's name, wherever it stands and however it is cased.
        "meta:\n  egocap_station_name: A\naccess_key_id: somewhere\n",
        "meta:\n  egocap_station_name: A\nrecording:\n  Secret_Access_Key: somewhere\n",
        "stations:\n  a:\n    video_sources:\n      - name: cam\n        params: {secret_key: somewhere}\n",
        "meta:\n  egocap_station_name: A\nextras:\n  - - access_key: somewhere\n",
        # A section that tries to configure upload, at the top or in a station's entry.
        "meta:\n  egocap_station_name: A\nupload:\n  url: somewhere\n  token: somewhere\n",
        "meta:\n  egocap_station_name: A\nUpload: somewhere\n",
        "stations:\n  a:\n    upload:\n      folder: somewhere\n",
        "stations:\n  a:\n    meta: {}\n  b:\n    upload: [somewhere]\n",
    ],
)
def test_a_station_file_with_a_credential_or_an_upload_section_is_refused_without_its_value(tmp_path, yaml_text):
    with pytest.raises(StationConfigError, match="Upload tab") as refused:
        load_station_config(_write(tmp_path, yaml_text))
    assert "somewhere" not in str(refused.value)


@pytest.mark.parametrize(
    "yaml_text",
    [
        # Names with honest uses of their own in a camera's or a tracker's settings.
        f"meta:\n  egocap_station_name: A\n{_CAMERA}endpoint: rtsp://192.0.2.20/stream\n",
        f"meta:\n  egocap_station_name: A\n{_CAMERA}endpoint_url: tcp://192.0.2.21:9000\n",
        f"meta:\n  egocap_station_name: A\n{_CAMERA}session_token: a-ticket\n",
        f"meta:\n  egocap_station_name: A\n{_CAMERA}bucket: 16\n",
        # A plain yes or no under these names is another tool's flag.
        "meta:\n  egocap_station_name: A\nupload: true\nstorage: false\n",
        "stations:\n  A:\n    meta:\n      egocap_station_name: A\n    upload: false\n",
        # A station's own disk is not upload: "storage" is an ordinary word, at any depth and of any shape.
        "meta:\n  egocap_station_name: A\nstorage:\n  min_free_gb: 20\n  warn_free_gb: 50\n",
        "meta:\n  egocap_station_name: A\nstorage: /mnt/recordings\n",
        "stations:\n  A:\n    meta:\n      egocap_station_name: A\n    storage: [a-disk]\n",
        "meta:\n  egocap_station_name: A\nrecording:\n  storage:\n    kind: local\n",
        # Deeper than a station's entry the section name means whatever its owner means by it.
        "meta:\n  egocap_station_name: A\nrecording:\n  upload:\n    enabled: false\n",
        # A document whose stations are not a mapping is refused for that, by the loader's own check.
        "meta:\n  egocap_station_name: A\nextras: [upload, storage]\n",
    ],
)
def test_a_station_file_with_ordinary_keys_is_accepted(tmp_path, yaml_text):
    assert load_station_config(_write(tmp_path, yaml_text)).station_label == "A"


def test_the_shipped_station_file_is_accepted():
    shipped = (
        Path(__file__).resolve().parents[2] / "recording" / "egocap" / "stations" / "ego_stations.example.yaml"
    )
    assert load_station_config(shipped) is not None


def test_a_station_entry_that_is_not_a_mapping_is_still_refused_by_the_loaders_own_check(tmp_path):
    with pytest.raises(StationConfigError, match="must be a mapping"):
        load_station_config(_write(tmp_path, "stations:\n  a: 5\n"))
