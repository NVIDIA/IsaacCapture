# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""An asset that only describes a session stays out of the configuration a take is held to, by its own word:
naming it strands no take recorded before it existed. Every other asset's name is part of it, as before."""

from pathlib import Path

import recording_service.recording_service as impl
from egocap.recording.episode_store import FieldSpec, NumericSourceSpec
from recording_service import CalibrationAsset, ServiceConfig

NUMERIC = NumericSourceSpec("tracker", (FieldSpec("pose", "float64", (3,)),))
STATION = CalibrationAsset("head_camera_intrinsics.json", Path("calibration/head_camera_intrinsics.json"), False)


def _config(*assets: CalibrationAsset) -> ServiceConfig:
    return ServiceConfig(Path("out"), (NUMERIC,), calibration_assets=assets)


def test_an_asset_left_out_of_the_configuration_changes_neither_digest():
    described = CalibrationAsset("camera_roles.json", Path("run/camera_roles.json"), False, in_configuration=False)
    before, after = _config(STATION), _config(STATION, described)
    assert impl._digest(after) == impl._digest(before)
    assert impl._layout_digest(after) == impl._layout_digest(before)


def test_every_other_assets_name_is_part_of_the_configuration_as_before():
    added = CalibrationAsset("rectification.json", Path("run/rectification.json"))
    assert added.in_configuration and STATION.in_configuration
    assert impl._digest(_config(STATION, added)) != impl._digest(_config(STATION))
    assert impl._layout_digest(_config(STATION, added)) != impl._layout_digest(_config(STATION))
