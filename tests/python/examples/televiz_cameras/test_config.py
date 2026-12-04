# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""YAML -> SourceEntry parsing and validation."""

from __future__ import annotations

import pytest

from isaaccapture_examples.televiz_cameras import config


def test_shape_config_carries_the_equirect_heading():
    shape, _, _, _, yaw = config._shape_for(
        "sky", {"sky": {"shape": "equirect", "equirect_yaw_deg": -90.0}}
    )
    assert (shape, yaw) == ("equirect", -90.0)
    assert config._shape_for("cam", {})[4] == 0.0


def test_a_curved_shape_is_refused_before_the_runtime_starts():
    """Also pins the shape-config tuple against its callers: an extra field
    once slipped past a positional unpack here."""
    cfg = {
        "cameras": [{"name": "sky", "enabled": True}],
        "display": {"placements": {"sky": {"shape": "equirect"}}},
    }
    config.check_shapes_are_displayable(cfg, "xr")
    with pytest.raises(SystemExit, match="requires XR mode"):
        config.check_shapes_are_displayable(cfg, "window")


@pytest.mark.parametrize("value", ["builtin", "televiz"])
def test_the_built_in_compositor_goes_by_either_name(value):
    assert config._shape_for("cam", {"cam": {"compositor": value}})[1] == "builtin"
    with pytest.raises(ValueError, match="compositor: builtin only applies to"):
        config._shape_for("cam", {"cam": {"compositor": value, "shape": "cylinder"}})


def test_an_unknown_compositor_is_refused_with_the_names_that_work():
    with pytest.raises(ValueError, match=r"must be openxr\|builtin, got 'vulkan'"):
        config._shape_for("cam", {"cam": {"compositor": "vulkan"}})
