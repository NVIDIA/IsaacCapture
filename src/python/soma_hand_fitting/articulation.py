# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Bind-relative hand prior and observations for prepared SOMA-X layers."""

from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .landmarks import DEFAULT_JOINT_MAP, rotvec_matrix


class HandArticulation(nn.Module):
    """Evaluate an existing identity without reloading assets or changing its scale."""

    def __init__(
        self,
        layer,
        archive,
        *,
        components=32,
        mapping=None,
        wrist_source="landmark",
        lock=None,
    ):
        super().__init__()
        self.layer = layer
        self._lock = lock if lock is not None else nullcontext()
        device = layer.bind_pose_world.device
        side = layer.hand_type
        self.side, self.lod = side, layer.lod
        self.joint_names = list(self.layer.rig_data["joint_names"])
        self.register_buffer("faces", self.layer.faces.long())
        prefix = side + "_pose_"
        metadata = json.loads(str(archive["pose_pca_metadata"].item()))
        if metadata.get("rotation_repr") != "expmap" or not metadata.get(
            "identity_at_bind_pose"
        ):
            raise ValueError("Unsupported SOMA pose prior convention.")
        if (
            list(archive[prefix + "reference_joint_names"].astype(str))
            != self.joint_names
        ):
            raise ValueError("Pose prior/runtime joint ordering mismatch.")
        if not np.array_equal(
            archive[prefix + "reference_parent_ids"],
            self.layer.joint_parent_ids.cpu().numpy(),
        ):
            raise ValueError("Pose prior/runtime hierarchy mismatch.")
        orient = archive[prefix + "reference_orient"]
        if not np.allclose(
            orient, layer.bind_pose_world.cpu().numpy()[:, :3, :3], atol=1e-5
        ):
            raise ValueError("Pose prior/runtime bind frames mismatch.")
        if not 1 <= components <= 72:
            raise ValueError("Pose components must be in [1,72].")
        native_basis = archive[prefix + "components"]
        native_count = len(native_basis)
        n = min(components, native_count)
        pose_basis = native_basis[:n] * np.sqrt(
            archive[prefix + "eigenvalues"][:n, None]
        )
        if components > native_count:
            # Complete the native prior with orthogonal articulation directions.
            # This spans joint rotations that the truncated PCA cannot express;
            # no other model or reference supplies these directions.
            _, _, vh = np.linalg.svd(
                native_basis.astype(np.float64), full_matrices=True
            )
            residual = vh[native_count:components].astype(np.float32) * 0.25
            pose_basis = np.concatenate([pose_basis, residual], axis=0)
        self.npose = len(pose_basis)
        spec = json.loads(Path(mapping).read_text()) if mapping else {}
        if "_calibration" in spec:
            raise ValueError("Reference calibration is not accepted by this fitter.")
        spec = spec.get(side, spec)
        if wrist_source not in {"palm", "landmark"}:
            raise ValueError("wrist_source must be palm or landmark")
        self.wrist_source = wrist_source
        joint_map = spec.get("joint_indices", DEFAULT_JOINT_MAP)
        offsets = np.asarray(spec.get("local_offsets_m", np.zeros((21, 3))))
        # Source wrists can have a different anatomical convention. Use palm
        # MCPs to infer the root without adding calibration offsets.
        weights = np.ones(21, np.float32)
        weights[0] = 0.0 if wrist_source == "palm" else 4.0
        if wrist_source == "palm":
            weights[[1, 5, 9, 13, 17]] = 4.0
        weights = np.asarray(spec.get("weights", weights))
        if np.any(offsets != 0):
            raise ValueError(
                "Reference-free fitting requires zero local observation offsets."
            )
        if len(joint_map) != 21 or any(
            int(i) != i or i < 0 or i >= 25 for i in joint_map
        ):
            raise ValueError("joint_indices must contain 21 integers in [0,24].")
        if offsets.shape != (21, 3):
            raise ValueError("local_offsets_m must be finite (21,3).")
        if (
            weights.shape != (21,)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
        ):
            raise ValueError("weights must be nonnegative finite (21,).")
        for name, value in {
            "mean": archive[prefix + "mean"].reshape(72),
            "basis": pose_basis,
            "orient": orient,
            "parent_orient": archive[prefix + "reference_orient_parent"],
            "joint_map": joint_map,
            "offsets": offsets,
            "observation_weights": weights,
        }.items():
            dtype = torch.long if name == "joint_map" else torch.float32
            self.register_buffer(name, torch.tensor(value, dtype=dtype, device=device))
        for p in self.layer.parameters():
            p.requires_grad_(False)

    def decode(self, latent, root_rotvec):
        relative = rotvec_matrix((self.mean + latent @ self.basis).reshape(-1, 24, 3))
        eye = torch.eye(3, device=relative.device, dtype=relative.dtype).expand(
            len(latent), 1, 3, 3
        )
        relative = torch.cat((eye, relative), dim=1)
        absolute = self.parent_orient.transpose(-1, -2) @ relative @ self.orient
        root = rotvec_matrix(root_rotvec) @ absolute[:, 0]
        return torch.cat((root[:, None], absolute[:, 1:]), dim=1)

    def _pose_rotations(self, rotations, translation, *, fk_only):
        with self._lock:
            return self.layer.pose(
                rotations,
                pose2rot=False,
                absolute_pose=True,
                global_translation=translation,
                apply_correctives=False,
                fk_only=fk_only,
            )

    def pose_prepared(self, latent, root_rotvec, translation, *, fk_only=False):
        """Pose the currently prepared identity without rerunning its backend."""
        rotations = self.decode(latent, root_rotvec)
        output = self._pose_rotations(rotations, translation, fk_only=fk_only)
        transforms = output["transforms"][:, self.joint_map]
        observations = output["joints"][:, self.joint_map] + (
            transforms[:, :, :3, :3] @ self.offsets[None, :, :, None]
        ).squeeze(-1)
        vertices = None if fk_only else output["vertices"]
        return vertices, output["joints"], observations, rotations
