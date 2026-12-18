# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How the parts of a Human-1M episode were produced: the ``data_sources`` extension of ``meta/info.json``.

The extension is one object, ``{"version": 1, "hands": ...}``, stored at ``isaac_capture_extensions.data_sources``
and shared by every episode of the shard. Version 1 knows one category, ``hands``, with three exclusive forms:
``model`` (a named, versioned reconstruction), ``hardware`` (the devices that supplied the hand poses) and
``unknown``. A model or a device may state ``"mock": true|false``: the source is generated, not a real model run or
real equipment; absent means the producer did not say. The value only describes poses that are already
stored. A reader keeps categories it does not know; a writer refuses to assign them. Importing this module needs
only the standard library.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

#: Key under ``isaac_capture_extensions`` in ``meta/info.json``.
KEY = "data_sources"
VERSION = 1
HANDS = "hands"
MODEL, HARDWARE, UNKNOWN = "model", "hardware", "unknown"
TYPES = (MODEL, HARDWARE, UNKNOWN)

_MODEL_KEYS = {"type", "name", "version", "provider", "checkpoint_sha256", "mock"}
_DEVICE_KEYS = {
    "type",
    "manufacturer",
    "model",
    "firmware_version",
    "plugin_version",
    "side",
    "device_id",
    "mock",
}
_SIDES = ("left", "right")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class DataSourcesError(ValueError):
    """A ``data_sources`` value breaks the contract."""


class UnsupportedVersionError(DataSourcesError):
    """The ``data_sources`` extension declares a version this code does not read."""


def _text(value: Any, what: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise DataSourcesError(f"{what} must be a non-empty string, got {value!r}")


def _only(value: Mapping[Any, Any], allowed: set[str], what: str) -> None:
    extra = sorted(repr(k) for k in value if k not in allowed)
    if extra:
        raise DataSourcesError(f"{what} has unsupported keys: {', '.join(extra)}")


def _mock(value: Mapping[str, Any], what: str) -> None:
    if "mock" in value and type(value["mock"]) is not bool:
        raise DataSourcesError(f"{what} mock must be true or false")


def _check_model(value: Mapping[str, Any]) -> None:
    _only(value, _MODEL_KEYS, "a model hand source")
    _mock(value, "the model")
    _text(value.get("name"), "the model name")
    if "version" not in value:
        raise DataSourcesError("a model hand source states its version, or null when it has none")
    if value["version"] is not None:
        _text(value["version"], "the model version")
    if "provider" in value:
        _text(value["provider"], "the model provider")
    if "checkpoint_sha256" in value and not (
        isinstance(value["checkpoint_sha256"], str) and _SHA256.fullmatch(value["checkpoint_sha256"])
    ):
        raise DataSourcesError("checkpoint_sha256 must be 64 lowercase hex digits")


def _check_hardware(value: Mapping[str, Any]) -> None:
    _only(value, {"type", "devices"}, "a hardware hand source")
    devices = value.get("devices")
    if not isinstance(devices, list) or not devices:
        raise DataSourcesError("a hardware hand source lists at least one device")
    for device in devices:
        if not isinstance(device, Mapping):
            raise DataSourcesError(f"a device must be an object, got {device!r}")
        _only(device, _DEVICE_KEYS, "a device")
        _text(device.get("type"), "the device type")
        _mock(device, "the device")
        for key in _DEVICE_KEYS - {"type", "side", "mock"}:
            if key in device:
                _text(device[key], f"the device {key}")
        if "side" in device and device["side"] not in _SIDES:
            raise DataSourcesError(f"the device side must be one of {', '.join(_SIDES)}")


def check_hands(value: Any) -> None:
    """Raise :class:`DataSourcesError` unless ``value`` is a valid ``hands`` source.

    The forms are exclusive: a model record has no device list and a hardware record has no model fields."""
    if not isinstance(value, Mapping):
        raise DataSourcesError(f"the hands source must be an object, got {value!r}")
    kind = value.get("type")
    if kind == MODEL:
        _check_model(value)
    elif kind == HARDWARE:
        _check_hardware(value)
    elif kind == UNKNOWN:
        _only(value, {"type"}, "an unknown hand source")
    else:
        raise DataSourcesError(f"the hands source type must be one of {', '.join(TYPES)}, got {kind!r}")


def check(value: Any, *, writing: bool = False) -> None:
    """Raise unless ``value`` is a valid ``isaac_capture_extensions.data_sources`` object.

    ``writing`` is for a producer declaring sources: it requires ``hands`` and refuses categories this version does
    not define, which a reader keeps."""
    if not isinstance(value, Mapping) or "version" not in value:
        raise DataSourcesError("data_sources must be an object with a version")
    version = value["version"]
    if type(version) is not int or version != VERSION:
        raise UnsupportedVersionError(f"data_sources version {version!r} is not supported")
    if writing:
        _only(value, {"version", HANDS}, "data_sources")
        if HANDS not in value:
            raise DataSourcesError("data_sources declares the hands source")
    if HANDS in value:
        check_hands(value[HANDS])
