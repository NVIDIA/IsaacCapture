# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Native SOMA adapter and bind-relative articulation prior."""

from pathlib import Path
import json
import numpy as np
import torch
from soma_hand_fitting import HandArticulation
from .data import sha256_file


ASSET_FILES = (
    "SOMAHand.npz",
    "SOMA_neutral.npz",
    "SOMA_template_rig.usda",
    "SOMA_procedural_transforms.json",
)

MHR_ASSET_FILES = (
    "MHR/mhr_model_lod1.pt",
    "MHR/base_body_lod1.obj",
    "MHR/SOMA_wrap_lod1.obj",
)


def verify_assets(directory, files):
    """Reject assets whose SHA-256 differs from assets.json (SOMA-X v0.3.0)."""
    expected = json.loads(Path(__file__).with_name("assets.json").read_text())
    for name in files:
        if name not in expected:
            raise ValueError(f"No expected SHA-256 for native asset {name!r}.")
        actual = sha256_file(Path(directory) / name)
        if actual != expected[name]:
            raise ValueError(
                f"SHA-256 mismatch for native asset {name!r}: expected "
                f"{expected[name]}, got {actual}. Use SOMA-X v0.3.0 assets."
            )


def fetch_assets(destination, revision="v0.3.0", identity_backend="soma"):
    """Download the requested native identity assets; never download MANO assets."""
    from huggingface_hub import hf_hub_download

    if identity_backend not in {"soma", "mhr"}:
        raise ValueError("identity_backend must be 'soma' or 'mhr'.")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    files = ASSET_FILES + (MHR_ASSET_FILES if identity_backend == "mhr" else ())
    for name in files:
        hf_hub_download("nvidia/SOMA-X", name, revision=revision, local_dir=destination)
    verify_assets(destination, files)
    return destination


class NativeHand(HandArticulation):
    def __init__(
        self,
        assets,
        side,
        device="cpu",
        lod="low",
        components=32,
        mapping=None,
        identity_backend="soma",
        wrist_source="landmark",
    ):
        assets = Path(assets)
        if identity_backend not in {"soma", "mhr"}:
            raise ValueError("identity_backend must be 'soma' or 'mhr'.")
        self.asset_files = ASSET_FILES + (
            MHR_ASSET_FILES if identity_backend == "mhr" else ()
        )
        missing = [n for n in self.asset_files if not (assets / n).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing native assets: {missing}. Run the assets command first."
            )
        verify_assets(assets, self.asset_files)
        try:
            from soma import SOMAHandLayer
        except ImportError as e:
            raise ImportError(
                "Install dependencies with python -m pip install -r requirements.txt."
            ) from e
        layer = SOMAHandLayer(
            data_root=assets,
            hand_type=side,
            device=device,
            identity_model_type=identity_backend,
            mode="torch",
            lod=lod,
            correctives_model_path=None,
        )
        with np.load(assets / "SOMAHand.npz", allow_pickle=False) as archive:
            super().__init__(
                layer,
                archive,
                components=components,
                mapping=mapping,
                wrist_source=wrist_source,
            )
        self.identity_backend = identity_backend
        self.nshape = self.layer.num_shape_components
        identity_scales = self.layer.identity_model.num_scale_params
        self.nscale = int(
            identity_scales
            if identity_scales is not None
            else self.layer.NUM_BONE_SCALE_PARAMS
        )

    @torch.no_grad()
    def native_palm_ratios(self):
        """Native neutral palm radii divided by MCP width; no input wrist used."""
        device = self.basis.device
        self.prepare_identity(
            torch.zeros(1, self.nshape, device=device), torch.zeros(1, device=device)
        )
        output = self.layer.pose(
            torch.zeros(1, 25, 3, device=device),
            pose2rot=True,
            absolute_pose=False,
            apply_correctives=False,
            global_translation=torch.zeros(1, 3, device=device),
        )
        q = output["joints"][:, self.joint_map]
        width = torch.linalg.vector_norm(q[:, 5] - q[:, 17], dim=-1)
        radii = torch.linalg.vector_norm(
            q[:, [5, 9, 13, 17]] - output["joints"][:, :1], dim=-1
        )
        return (radii / width[:, None].clamp_min(1e-6))[0]

    def _scale_params(self, bone_log_scales):
        if bone_log_scales is None:
            return None
        # SOMA uses multiplicative bone scales; MHR exposes its native additive
        # scale vector, whose neutral value is zero.
        return (
            bone_log_scales + 0.0
            if self.identity_backend == "mhr"
            else bone_log_scales.exp()
        )

    def prepare_identity(self, beta, log_scale, bone_log_scales=None):
        """Prepare one fixed identity for any number of pose-only evaluations."""
        self.layer.prepare_identity(
            beta,
            scale_params=self._scale_params(bone_log_scales),
            repose_to_bind_pose=False,
            global_scale=log_scale.exp().reshape(-1),
        )

    def forward(
        self, beta, latent, root_rotvec, translation, log_scale, bone_log_scales=None
    ):
        # A trainable identity graph is prepared for this forward only. Pose-only
        # callers use prepare_identity() + pose_prepared() to reuse a detached cache.
        self.prepare_identity(beta, log_scale, bone_log_scales)
        return self.pose_prepared(latent, root_rotvec, translation)
