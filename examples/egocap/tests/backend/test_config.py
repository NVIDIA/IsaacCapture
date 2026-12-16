# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import logging

import pytest

from capture_server import protocol as p
from egocap_web.config import (
    MANUS_DATASETS,
    PluginConfigError,
    SourceConfigError,
    _parse_manus_datasets,
    _parse_plugins,
    _parse_sources,
    config_from_env,
)


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_unset_or_blank_plugins_selects_none(raw):
    assert _parse_plugins(raw) == ()


@pytest.mark.parametrize("raw", ["manus", "MANUS", "  Manus  "])
def test_manus_is_accepted_in_any_case_with_surrounding_whitespace(raw):
    assert _parse_plugins(raw) == (p.PluginType.MANUS,)


def test_unknown_plugin_name_fails_naming_the_value_and_the_valid_names():
    with pytest.raises(PluginConfigError, match=r"'oglo' is not a known plugin.*\['manus'\]"):
        _parse_plugins("oglo")


def test_duplicate_plugin_is_rejected():
    with pytest.raises(PluginConfigError, match="more than once"):
        _parse_plugins("manus, manus")


@pytest.mark.parametrize("raw", ["manus,", ",manus", "manus,,manus"])
def test_empty_entry_is_rejected_rather_than_ignored(raw):
    with pytest.raises(PluginConfigError, match="empty entry"):
        _parse_plugins(raw)


def test_every_protocol_plugin_type_is_configurable_by_its_lowercase_name():
    for member in p.PluginType:
        assert _parse_plugins(member.name.lower()) == (member,)


def test_config_from_env_reads_plugins(monkeypatch):
    monkeypatch.delenv("EGOCAP_CAPTURE_PLUGINS", raising=False)
    assert config_from_env().plugins == ()
    monkeypatch.setenv("EGOCAP_CAPTURE_PLUGINS", "manus")
    assert config_from_env().plugins == (p.PluginType.MANUS,)


def test_config_from_env_fails_at_startup_on_a_bad_plugin_name(monkeypatch):
    monkeypatch.setenv("EGOCAP_CAPTURE_PLUGINS", "gloves")
    with pytest.raises(PluginConfigError):
        config_from_env()


def test_manus_raw_sensors_are_always_requested_with_the_plugin(monkeypatch):
    monkeypatch.setenv("EGOCAP_CAPTURE_PLUGINS", "manus")
    monkeypatch.delenv("EGOCAP_MANUS_DATASETS", raising=False)
    assert MANUS_DATASETS == (p.ManusDataset.HUMAN, p.ManusDataset.SENSORS)
    assert config_from_env().manus_sensors

    monkeypatch.delenv("EGOCAP_CAPTURE_PLUGINS")
    assert not config_from_env().manus_sensors, "no Manus plugin, no sensors"


@pytest.mark.parametrize("raw", ["human", " Human, sensors ", "sensors"])
def test_a_start_up_line_that_still_names_manus_datasets_starts_and_drops_no_sensors(monkeypatch, raw):
    monkeypatch.setenv("EGOCAP_CAPTURE_PLUGINS", "manus")
    monkeypatch.setenv("EGOCAP_MANUS_DATASETS", raw)
    config = config_from_env()
    assert config.manus_sensors
    assert not hasattr(config, "manus_datasets"), "the variable selects nothing any more"


def test_a_manus_dataset_list_that_asks_for_less_is_said_to_change_nothing(monkeypatch, caplog):
    monkeypatch.setenv("EGOCAP_MANUS_DATASETS", "human")
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.backend.config"):
        config_from_env()
    assert "EGOCAP_MANUS_DATASETS" in caplog.text and "always" in caplog.text

    caplog.clear()
    monkeypatch.setenv("EGOCAP_MANUS_DATASETS", "human,sensors")
    with caplog.at_level(logging.WARNING, logger="isaaccapture.egocap.backend.config"):
        config_from_env()
    assert caplog.text == ""


def test_a_misspelt_manus_dataset_list_still_stops_the_start(monkeypatch):
    monkeypatch.setenv("EGOCAP_MANUS_DATASETS", "human,tips")
    with pytest.raises(PluginConfigError):
        config_from_env()


@pytest.mark.parametrize("raw", ["human,", "tips", "sensors,sensors"])
def test_a_malformed_manus_dataset_list_fails_at_startup(raw):
    with pytest.raises(PluginConfigError):
        _parse_manus_datasets(raw)


@pytest.mark.parametrize("raw", [None, "", "  "])
def test_unset_or_blank_sources_keeps_the_default(raw):
    assert _parse_sources(raw) is None


def test_none_selects_a_cameras_only_session():
    assert _parse_sources(" None ") == ()


def test_sources_are_accepted_in_any_case_with_surrounding_whitespace():
    assert _parse_sources(" Head , hands") == (p.SourceType.HEAD, p.SourceType.HANDS)


@pytest.mark.parametrize("raw", ["gloves", "head,", "head,head"])
def test_a_malformed_sources_value_is_rejected(raw):
    with pytest.raises(SourceConfigError):
        _parse_sources(raw)


def test_config_from_env_reads_sources(monkeypatch):
    monkeypatch.delenv("EGOCAP_CAPTURE_SOURCES", raising=False)
    default = config_from_env().sources
    assert default == (p.SourceType.HEAD, p.SourceType.CONTROLLERS, p.SourceType.HANDS)
    monkeypatch.setenv("EGOCAP_CAPTURE_SOURCES", "none")
    assert config_from_env().sources == ()
