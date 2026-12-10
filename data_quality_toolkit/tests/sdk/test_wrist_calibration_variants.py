# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wrist calibration variants: method selection, the two-matrix frame change and its use in the targets."""

from __future__ import annotations

import numpy as np
import pytest
from data_quality_toolkit.sdk.conversion.episode import Take, two_matrix_controller_from_wrist, wrist_method
from data_quality_toolkit.sdk.conversion.robot import SIDES, RobotProfile
from data_quality_toolkit.sdk.conversion.targets import C, compute_targets, invert, openxr_to_flu
from data_quality_toolkit.sdk.errors import EvidenceUnavailable

CLICK_ENTRY = {"hand_left_pico_rotation": np.eye(3).tolist(), "hand_right_pico_rotation": np.eye(3).tolist()}
TWO_ENTRY = {"T_controller_manus": np.eye(4).tolist(), "T_coil_wrist": np.eye(4).tolist()}


def offsets(entry: dict, **extra) -> dict:
    """A calibration record with ``entry`` on both sides."""
    return {"left": dict(entry), "right": dict(entry), **extra}


def rigid(rng: np.random.Generator) -> np.ndarray:
    """A random proper rigid 4x4 transform."""
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    pose = np.eye(4)
    pose[:3, :3] = q * np.sign(np.linalg.det(q))
    pose[:3, 3] = rng.normal(size=3)
    return pose


# ---- method selection ------------------------------------------------------------------------------


def test_click_is_the_default_only_when_click_keys_exist():
    assert wrist_method(offsets(CLICK_ENTRY)) == "click"
    assert wrist_method(offsets({})) == "click"
    assert wrist_method(offsets(CLICK_ENTRY, method="click")) == "click"


def test_two_matrix_requires_an_explicit_method():
    with pytest.raises(EvidenceUnavailable, match="no method"):
        wrist_method(offsets(TWO_ENTRY))
    assert wrist_method(offsets(TWO_ENTRY, method="two_matrix")) == "two_matrix"


def test_both_families_without_a_method_is_unavailable():
    with pytest.raises(EvidenceUnavailable, match="no method"):
        wrist_method(offsets({**CLICK_ENTRY, **TWO_ENTRY}))


def test_unsupported_method_is_unavailable():
    with pytest.raises(EvidenceUnavailable, match="unsupported"):
        wrist_method(offsets(CLICK_ENTRY, method="three_matrix"))


def test_click_method_with_only_two_matrix_keys_is_unavailable():
    with pytest.raises(EvidenceUnavailable, match="declares method click"):
        wrist_method(offsets(TWO_ENTRY, method="click"))


# ---- the two-matrix product ------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [np.full((4, 4), np.nan), np.full((4, 4), np.inf), np.eye(3)])
def test_malformed_two_matrix_entry_is_an_error(bad):
    entry = {"T_controller_manus": bad.tolist(), "T_coil_wrist": np.eye(4).tolist()}
    with pytest.raises((ValueError, TypeError)):
        two_matrix_controller_from_wrist(entry)


def test_flu_conjugation_is_the_axis_change_of_the_product():
    """flu(aim) @ result == flu(aim @ product), with the helper the converter applies to recorded poses."""
    rng = np.random.default_rng(3)
    aim, t_cm, t_cw = rigid(rng), rigid(rng), rigid(rng)
    result = two_matrix_controller_from_wrist({"T_controller_manus": t_cm, "T_coil_wrist": t_cw})
    np.testing.assert_allclose(openxr_to_flu(aim) @ result, openxr_to_flu(aim @ t_cm @ t_cw), atol=1e-12)
    np.testing.assert_allclose(result[:3, :3], C @ (t_cm @ t_cw)[:3, :3] @ C.T, atol=1e-12)


# ---- compute_targets -------------------------------------------------------------------------------


def synthetic_take(n: int, controller_from_wrist, rotation, translation) -> Take:
    """A minimal take: stationary head, a moving controller per side, a plausible hand skeleton."""
    rng = np.random.default_rng(5)
    head = np.broadcast_to(rigid(rng), (n, 4, 4)).copy()
    controller = {s: np.stack([rigid(rng) for _ in range(n)]) for s in SIDES}
    skeleton = np.broadcast_to(np.eye(4), (n, 25, 4, 4)).copy()
    skeleton[..., :3, 3] = rng.normal(size=(25, 3)) * 0.05
    return Take(
        times=np.arange(n) / 30.0,
        head=head,
        controller=controller,
        skeleton={s: skeleton for s in SIDES},
        skeleton_valid={s: np.ones((n, 25), bool) for s in SIDES},
        tracked={s: np.ones(n, bool) for s in SIDES},
        t_headset_camera=rigid(rng),
        wrist_rotation=rotation,
        wrist_translation=translation,
        calibration_ids={},
        controller_from_wrist=controller_from_wrist,
        wrist_method="click" if controller_from_wrist is None else "two_matrix",
    )


def robot() -> RobotProfile:
    """A profile with no gravity alignment or offset, so targets are the bare camera chain."""
    return RobotProfile(
        profile_id="t",
        urdf_path=None,
        base_link="base",
        tool_frames={},
        arm_joints={},
        hand_joints={},
        base_from_camera=rigid(np.random.default_rng(9)),
        align_gravity=False,
    )


def test_two_matrix_wrist_is_the_chain_through_the_converted_product():
    n = 4
    rng = np.random.default_rng(7)
    cfw = {
        s: two_matrix_controller_from_wrist({"T_controller_manus": rigid(rng), "T_coil_wrist": rigid(rng)})
        for s in SIDES
    }
    rot = {s: np.eye(3) for s in SIDES}
    trans = {s: np.zeros(3) for s in SIDES}
    take, profile = synthetic_take(n, cfw, rot, trans), robot()
    out = compute_targets(take, profile)
    chain = profile.base_from_camera @ invert(take.t_headset_camera) @ invert(openxr_to_flu(take.head)[0])
    click = compute_targets(synthetic_take(n, None, rot, trans), profile)
    for s in SIDES:
        np.testing.assert_allclose(out.wrist[s], chain @ openxr_to_flu(take.controller[s]) @ cfw[s], atol=1e-9)
        assert not np.allclose(out.wrist[s], click.wrist[s])
