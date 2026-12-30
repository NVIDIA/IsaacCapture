# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the SDK's OpenXR input and fitting contract without editor dependencies."""

import os
from unittest.mock import Mock

import numpy as np
import pytest

from isaaccapture.soma import SomaHandLoader
from isaaccapture.soma.fitting import FrameFitter, to_landmarks


@pytest.fixture
def hand():
    # A wrist and five non-collinear finger chains in OpenXR order, in meters.
    positions = np.zeros((26, 3))
    positions[2:6] = [[0.02 + 0.01 * i, -0.01, -0.03 - 0.015 * i] for i in range(4)]
    for i, x in enumerate((0.029, 0.01, -0.009, -0.028)):
        positions[6 + i * 5 : 11 + i * 5, 0] = x
        positions[6 + i * 5 : 11 + i * 5, 2] = [-0.03, -0.08, -0.116, -0.14, -0.16]
    return positions, np.tile([0.0, 0.0, 0.0, 1.0], (26, 1)), np.ones(26, bool)


def test_landmarks_are_wrist_local_and_in_finger_order(hand):
    positions, orientations, valid = hand
    positions[:] = [1.0, 2.0, 3.0]
    positions[:, 0] += np.arange(26) - 1
    orientations[1] = [0, 0, 2**-0.5, 2**-0.5]
    valid[7] = False
    positions[7] = np.nan
    points, weights, wrist = to_landmarks(*hand)
    assert points.shape == (21, 3) and weights.shape == (21,)
    np.testing.assert_allclose(points[[0, 1, 4, 5, 6, 20], 1], [0, -1, -4, 0, -7, -24])
    np.testing.assert_allclose(wrist[:3, 3], [1, 2, 3])
    np.testing.assert_allclose(
        wrist[:3, :3] @ points[6] + wrist[:3, 3], positions[8], atol=1e-12
    )
    assert weights[5] == 0 and weights.sum() == 20


@pytest.mark.parametrize("field", [0, 1, 2])
def test_openxr_rejects_short_arrays(hand, field):
    arrays = list(hand)
    arrays[field] = arrays[field][:-1]
    with pytest.raises(ValueError, match="26 OpenXR"):
        to_landmarks(*arrays)


def test_openxr_requires_a_valid_wrist_and_six_tracked_landmarks(hand):
    positions, _, valid = hand
    valid[1] = False
    with pytest.raises(ValueError, match="Wrist"):
        to_landmarks(*hand)
    valid[1] = True
    valid[8:] = False
    assert to_landmarks(*hand)[1].sum() == 6
    positions[7] = np.nan
    with pytest.raises(ValueError, match="Insufficient"):
        to_landmarks(*hand)


@pytest.mark.parametrize("invalid", [[0, 0, 0, 0], [0, 0, np.nan, 1], [0, 0, 0, 2]])
def test_invalid_wrist_quaternion_is_rejected(hand, invalid):
    hand[1][1] = invalid
    with pytest.raises(ValueError, match="wrist orientation"):
        to_landmarks(*hand)


def test_invalid_landmarks_return_an_error_without_geometry(hand):
    fitter = FrameFitter.from_model(Mock(hand_side="right"))
    points, weights, _ = to_landmarks(*hand)
    for i, (sample, confidence) in enumerate(
        [
            (points, np.r_[0, np.ones(20)]),
            (points, np.r_[np.ones(5), np.zeros(16)]),
            (np.zeros_like(points), weights),
            (points, weights * np.nan),
        ]
    ):
        result = fitter.fit(sample, confidence, "right", i)
        assert result.frame_id == i and result.error
        assert result.vertices_m is result.joints_m is result.faces is None


@pytest.fixture(scope="module")
def loader():
    root = os.getenv("SOMA_ASSETS")
    if not root:
        pytest.skip("Set SOMA_ASSETS to test the v0.3.1 hands")
    return SomaHandLoader(root)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("lod,vertices", [("mid", 2859), ("low", 718), ("xlo", 134)])
def test_streams_fit_independently_and_recover_after_tracking_loss(
    hand, side, lod, vertices, loader
):
    if side == "left":
        hand[0][:, 0] *= -1
    model = loader.load(side, lod=lod, global_scale=1.12)
    first = FrameFitter.from_model(model, steps=10)
    second = FrameFitter.from_model(model, steps=10)
    points, weights, _ = to_landmarks(*hand)
    initial = first.fit(points, weights, side, 1)
    assert initial.error is None
    assert initial.vertices_m.shape == (vertices, 3)
    assert initial.joints_m.shape == (25, 3)
    np.testing.assert_array_equal(initial.faces, model.faces)
    other = second.fit(points, weights, side, 2)
    np.testing.assert_allclose(other.vertices_m, initial.vertices_m, atol=1e-7)
    assert first.fit(points, np.zeros_like(weights), side, 3).error
    recovered = first.fit(points, weights, side, 4)
    np.testing.assert_allclose(recovered.vertices_m, initial.vertices_m, atol=1e-7)


def test_unobservable_tip_rotations_do_not_twist_the_pads(hand, loader, monkeypatch):
    solver = loader.load("right", global_scale=1.12).create_pose_optimizer(steps=10)
    points, weights, _ = to_landmarks(*hand)
    expected, _ = solver.solve(points, weights)
    solver.reset()
    decode = solver.model.decode

    def twist_tips(*args):
        rotations = decode(*args)
        # A half turn at each leaf changes the pad surface but no joint position.
        rotations[:, 4::5, :2] *= -1
        return rotations

    monkeypatch.setattr(solver.model, "decode", twist_tips)
    actual, _ = solver.solve(points, weights)
    np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_untracked_landmark_position_does_not_affect_the_fit(hand, loader):
    solver = loader.load("right", global_scale=1.12).create_pose_optimizer(steps=10)
    points, weights, _ = to_landmarks(*hand)
    weights[6] = 0  # Index PIP, between two tracked neighbors.
    expected, _ = solver.solve(points, weights)
    solver.reset()
    points[6] = [0.05, 0.02, 0.01]
    actual, _ = solver.solve(points, weights)
    np.testing.assert_allclose(actual, expected, atol=1e-7)
