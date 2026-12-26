# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise both tactile CLIs without starting an OpenXR runtime."""

import pytest

from isaaccapture.deviceio_trackers import TactileLayoutTracker, TactileTracker
from isaaccapture.schema import SomaHandSide, SomaLod, TactileLayoutMetadata
from isaaccapture.soma import SOMA_HAND_SHA256, SOMA_VERSION
from isaaccapture_examples.tactile import feeder, printer


def test_implicit_hand_skeleton_matches_explicit_mode():
    options = ["--joints", "8", "--taxels", "7"]
    args, encoded = feeder.parse_args(options)
    assert args.mode == "hand-skeleton"
    assert args.tracker_type is TactileTracker
    assert printer.parse_args([]).tracker_type is TactileTracker
    assert encoded == feeder.parse_args(["hand-skeleton", *options])[1]
    assert printer.parse_args(["hand-skeleton"]).tracker_type is TactileTracker


def test_soma_defaults_need_no_asset_or_metadata_file():
    args, encoded = feeder.parse_args(["soma"])
    assert args.tracker_type is TactileLayoutTracker
    assert printer.parse_args(["soma"]).tracker_type is TactileLayoutTracker
    layout = TactileLayoutMetadata.from_bytes(encoded).mesh
    assert layout.asset.version == SOMA_VERSION
    assert layout.asset.geometry_sha256 == SOMA_HAND_SHA256
    assert layout.asset.lod == SomaLod.MID
    assert layout.asset.hand_side == SomaHandSide.RIGHT
    assert args.taxels == feeder.DEFAULT_NUM_TAXELS
    assert [row.binding.triangle_index for row in layout.taxels] == list(
        range(args.taxels)
    )
    assert layout.taxels[0].binding.barycentric_uv == pytest.approx((1 / 3, 1 / 3))


def test_soma_force_order_and_calibration():
    args, encoded = feeder.parse_args(
        "soma --side left --triangles 42 7 42 --barycentric-uv 0.25 0.5 "
        "--tangent-coefficients 0.6 0.8 --footprint-mm 6 3".split()
    )
    metadata = TactileLayoutMetadata.from_bytes(encoded)
    assert metadata.mesh.asset.hand_side == SomaHandSide.LEFT
    assert metadata.taxel_count == args.taxels == 3
    assert feeder.mock_forces(args.taxels, 0.0).shape == (3, 3)
    rows = metadata.mesh.taxels
    assert [row.binding.triangle_index for row in rows] == [42, 7, 42]
    for row in rows:
        assert row.binding.barycentric_uv == (0.25, 0.5)
        assert row.binding.tangent_coefficients == pytest.approx((0.6, 0.8))
        assert row.footprint.width_m == pytest.approx(0.006)
        assert row.footprint.height_m == pytest.approx(0.003)


@pytest.mark.parametrize(
    "command",
    [
        "hand-skeleton --side left",
        "soma --joints 8",
        f"soma --taxels {feeder.DEFAULT_NUM_TAXELS} --triangles 42",
        "soma --taxels 0",
        "soma --taxels 1000000",
        "soma --triangles -1",
        f"soma --triangles {feeder.SOMA_MID_FACE_COUNT}",
        "soma --barycentric-uv 0.8 0.8",
        "soma --tangent-coefficients 0 0",
        "soma --footprint-mm 4 0",
    ],
)
def test_bad_layout_fails_before_starting_runtime(command):
    with pytest.raises(SystemExit) as error:
        feeder.parse_args(command.split())
    assert error.value.code == 2
