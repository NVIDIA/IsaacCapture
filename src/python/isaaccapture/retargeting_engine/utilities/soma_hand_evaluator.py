# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal evaluation of transported SOMA hand controls."""

from importlib import import_module
from typing import Any

import numpy as np

from isaaccapture.soma.contract import pose_hand, resolve_soma_hand_contract, to_numpy

from .soma_body_evaluator import _dense_joint_rotations, _translation_input


class _SomaHandEvaluator:
    """Run upstream SOMA hand FK and expose its 25 evaluated joints."""

    def __init__(self, layer: Any, expected_hand_type: str) -> None:
        reference_pose = resolve_soma_hand_contract(layer, expected_hand_type)
        joint_names = tuple(str(name) for name in layer.rig_data["joint_names"])
        parent_ids = to_numpy(layer.joint_parent_ids).astype(np.int64)

        self.layer = layer
        self.reference_pose = reference_pose
        self.joint_names = joint_names
        self.parent_ids = tuple(int(parent) for parent in parent_ids)
        self.bones = tuple(
            (int(parent), child) for child, parent in enumerate(parent_ids[1:], 1)
        )

    def _joint_validity(
        self, control_valid: np.ndarray, translation_valid: bool
    ) -> np.ndarray:
        valid = np.zeros(25, dtype=np.uint8)
        valid[0] = translation_valid and control_valid[0]
        for child in range(1, 25):
            valid[child] = valid[self.parent_ids[child]] and control_valid[child]
        return valid

    @staticmethod
    def _pose_inputs(
        data: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        rotations, control_valid = _dense_joint_rotations(data.joint_rotations, 25)

        translation_xyz, translation_valid = _translation_input(data)
        return rotations, control_valid, translation_xyz, translation_valid

    def evaluate(self, data: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        torch = import_module("torch")
        transforms = import_module("soma.geometry.transforms")
        rotations, control_valid, translation_xyz, translation_valid = (
            self._pose_inputs(data)
        )

        with torch.no_grad():
            output = pose_hand(
                self.layer,
                transforms.quaternion_xyzw_to_matrix(
                    torch.from_numpy(rotations).unsqueeze(0)
                ),
                torch.from_numpy(translation_xyz).unsqueeze(0),
                self.reference_pose,
                fk_only=True,
            )
            orientations = transforms.matrix_to_quaternion_xyzw(
                output["transforms"][0, :, :3, :3]
            )
        return (
            to_numpy(output["joints"][0]).astype(np.float32, copy=False),
            to_numpy(orientations).astype(np.float32, copy=False),
            self._joint_validity(control_valid, translation_valid),
        )
