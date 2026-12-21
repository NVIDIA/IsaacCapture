# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``data_sources`` value: validation of the shard-level extension and of a ``hands`` source."""

from __future__ import annotations

import pytest
from data_quality_toolkit.human1m import data_sources as ds
from data_quality_toolkit.human1m.data_sources import DataSourcesError, UnsupportedVersionError

SHA = "a" * 64
MODEL = {"type": "model", "name": "recon", "version": "1.0"}
DEVICE = {"type": "glove", "side": "left"}
HARDWARE = {"type": "hardware", "devices": [DEVICE]}
UNKNOWN = {"type": "unknown"}


def extension(**overrides):
    return {"version": 1, "hands": UNKNOWN, **overrides}


def test_a_full_model_record_is_valid_and_its_version_string_is_kept_verbatim():
    full = {**MODEL, "version": "007-rc1+build.5", "provider": "lab", "checkpoint_sha256": SHA}
    ds.check(extension(hands=full))
    assert full["version"] == "007-rc1+build.5"


def test_a_model_may_state_a_null_version():
    ds.check_hands({**MODEL, "version": None})


@pytest.mark.parametrize(
    ("record", "fragment"),
    [
        ({"type": "model", "name": "recon"}, "version"),
        ({**MODEL, "name": " "}, "model name"),
        ({"type": "model", "version": "1"}, "model name"),
        ({**MODEL, "version": ""}, "model version"),
        ({**MODEL, "provider": ""}, "provider"),
        ({**MODEL, "checkpoint_sha256": "A" * 64}, "checkpoint_sha256"),
        ({**MODEL, "checkpoint_sha256": "a" * 63}, "checkpoint_sha256"),
        ({**MODEL, "checkpoint_sha256": 5}, "checkpoint_sha256"),
        ({**MODEL, "extra": 1}, "unsupported keys: 'extra'"),
        ({**MODEL, "devices": [DEVICE]}, "unsupported keys: 'devices'"),
    ],
)
def test_invalid_model_records_are_refused(record, fragment):
    with pytest.raises(DataSourcesError, match=fragment):
        ds.check_hands(record)


def test_a_hardware_record_with_every_device_field_is_valid():
    device = {
        "type": "glove",
        "manufacturer": "m",
        "model": "x",
        "firmware_version": "1",
        "plugin_version": "2",
        "side": "right",
        "device_id": "id",
    }
    ds.check_hands({"type": "hardware", "devices": [device, DEVICE]})


@pytest.mark.parametrize(
    ("record", "fragment"),
    [
        ({"type": "hardware"}, "at least one device"),
        ({"type": "hardware", "devices": []}, "at least one device"),
        ({"type": "hardware", "devices": {"type": "glove"}}, "at least one device"),
        ({"type": "hardware", "devices": ["glove"]}, "must be an object"),
        ({"type": "hardware", "devices": [{"side": "left"}]}, "device type"),
        ({"type": "hardware", "devices": [{**DEVICE, "side": "middle"}]}, "side"),
        ({"type": "hardware", "devices": [{**DEVICE, "extra": 1}]}, "unsupported keys: 'extra'"),
        ({"type": "hardware", "devices": [{**DEVICE, "manufacturer": 3}]}, "manufacturer"),
        ({"type": "hardware", "devices": [{**DEVICE, "device_id": ""}]}, "device_id"),
        ({**HARDWARE, "name": "recon"}, "unsupported keys: 'name'"),
        ({**HARDWARE, "version": "1"}, "unsupported keys: 'version'"),
    ],
)
def test_invalid_hardware_records_are_refused(record, fragment):
    with pytest.raises(DataSourcesError, match=fragment):
        ds.check_hands(record)


def test_an_unknown_record_carries_nothing_else():
    ds.check_hands(UNKNOWN)
    with pytest.raises(DataSourcesError, match="unsupported keys: 'name'"):
        ds.check_hands({**UNKNOWN, "name": "x"})


@pytest.mark.parametrize("value", ["model", None, [], {}, {"type": "sensor"}, {"type": 1}])
def test_a_hands_source_must_be_an_object_with_a_known_type(value):
    with pytest.raises(DataSourcesError):
        ds.check_hands(value)


def test_an_unknown_category_is_accepted_when_reading_and_refused_when_writing():
    value = extension(body={"anything": [1, None]})
    ds.check(value)
    with pytest.raises(DataSourcesError, match="unsupported keys: 'body'"):
        ds.check(value, writing=True)
    ds.check(extension(), writing=True)


def test_writing_requires_hands_or_cameras_but_reading_does_not():
    ds.check({"version": 1})
    with pytest.raises(DataSourcesError, match="declares the hands or the cameras source"):
        ds.check({"version": 1}, writing=True)


@pytest.mark.parametrize("writing", [False, True])
@pytest.mark.parametrize("version", [1.0, True, "1", 2, 0, None])
def test_only_the_exact_integer_version_one_is_supported(version, writing):
    with pytest.raises(UnsupportedVersionError, match="not supported"):
        ds.check(extension(version=version), writing=writing)


@pytest.mark.parametrize("value", [{}, {"hands": UNKNOWN}, [], None, "version"])
def test_the_extension_must_be_an_object_with_a_version(value):
    with pytest.raises(DataSourcesError, match="object with a version"):
        ds.check(value)


def test_hands_is_validated_inside_the_extension():
    with pytest.raises(DataSourcesError, match="hands source type"):
        ds.check(extension(hands={"type": "sensor"}))


@pytest.mark.parametrize(
    "hands",
    [
        {1: "x", "type": "unknown"},
        {**MODEL, 2: "x"},
        {"type": "hardware", "devices": [{**DEVICE, 3: "x"}]},
    ],
)
def test_a_non_string_key_gives_a_controlled_error_not_a_type_error(hands):
    with pytest.raises(DataSourcesError):
        ds.check(extension(hands=hands), writing=True)


@pytest.mark.parametrize("mock", [True, False])
def test_a_model_or_a_device_may_state_mock_as_a_bool(mock):
    ds.check_hands({**MODEL, "mock": mock})
    ds.check_hands({"type": "hardware", "devices": [{**DEVICE, "mock": mock}]})


@pytest.mark.parametrize("mock", [1, "true", None])
def test_mock_that_is_not_a_bool_is_refused_on_a_model_and_a_device(mock):
    with pytest.raises(DataSourcesError, match="mock must be true or false"):
        ds.check_hands({**MODEL, "mock": mock})
    with pytest.raises(DataSourcesError, match="mock must be true or false"):
        ds.check_hands({"type": "hardware", "devices": [{**DEVICE, "mock": mock}]})


def test_a_device_may_state_an_sdk_version_but_not_an_empty_one():
    ds.check_hands({"type": "hardware", "devices": [{**DEVICE, "sdk_version": "3.1"}]})
    with pytest.raises(DataSourcesError, match="sdk_version"):
        ds.check_hands({"type": "hardware", "devices": [{**DEVICE, "sdk_version": ""}]})


CAMERA = {"manufacturer": "m", "model": "x", "firmware_version": "1", "backend": "argus", "mock": False}


@pytest.mark.parametrize("backend", ds.BACKENDS)
def test_a_full_camera_record_is_valid_for_each_backend(backend):
    ds.check_cameras({"head": {**CAMERA, "backend": backend}})


@pytest.mark.parametrize("camera", [{}, {"mock": True}, {"backend": "sipl"}])
def test_every_camera_field_is_optional(camera):
    ds.check_cameras({"head": camera})


@pytest.mark.parametrize("value", [[], "head", None, {}, {"head": []}, {"head": None}, {"head": "argus"}])
def test_cameras_must_map_at_least_one_view_to_an_object(value):
    with pytest.raises(DataSourcesError, match="cameras|camera"):
        ds.check_cameras(value)


@pytest.mark.parametrize(
    ("camera", "fragment"),
    [
        ({"extra": 1}, "unsupported keys: 'extra'"),
        ({"manufacturer": ""}, "manufacturer"),
        ({"model": " "}, "model"),
        ({"firmware_version": ""}, "firmware_version"),
        ({"backend": ""}, "backend"),
        ({"backend": "v4l2"}, "backend must be one of argus, sipl"),
        ({"backend": None}, "backend"),
        ({"mock": 1}, "mock must be true or false"),
        ({"mock": "true"}, "mock must be true or false"),
        ({"mock": None}, "mock must be true or false"),
    ],
)
def test_invalid_camera_records_are_refused(camera, fragment):
    with pytest.raises(DataSourcesError, match=fragment):
        ds.check_cameras({"head": camera})


def test_a_camera_view_id_must_be_a_non_empty_string():
    for view in ("", 1):
        with pytest.raises(DataSourcesError):
            ds.check_cameras({view: CAMERA})


def test_cameras_may_stand_without_hands_when_writing():
    ds.check({"version": 1, "cameras": {"head": CAMERA}}, writing=True)
    ds.check({"version": 1, "cameras": {"head": CAMERA}})


def test_cameras_are_validated_inside_the_extension():
    with pytest.raises(DataSourcesError, match="backend"):
        ds.check(extension(cameras={"head": {"backend": "x"}}))


def test_camera_view_ids_are_checked_against_the_shard_views_when_given():
    ds.check_cameras({"head": CAMERA}, views=["head", "left"])
    with pytest.raises(DataSourcesError, match="'wrist'.*not a view of the shard"):
        ds.check_cameras({"head": CAMERA, "wrist": CAMERA}, views=["head", "left"])
    with pytest.raises(DataSourcesError, match="not a view"):
        ds.check({"version": 1, "cameras": {"wrist": CAMERA}}, writing=True, views=["head"])
    ds.check({"version": 1, "cameras": {"wrist": CAMERA}}, writing=True)
