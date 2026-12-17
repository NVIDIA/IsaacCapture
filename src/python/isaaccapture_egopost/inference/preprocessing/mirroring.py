# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Right-hand to canonical-left mirroring of rasters, cameras and predictions."""

import cv2
import numpy as np
import torch

from egohand.utils.crop_transform import get_transform
from inference.preprocessing.crop import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    project_camera_points_to_crop_with_validity,
)


def mirror_full_image_camera_horizontal(
    bbx_xys: np.ndarray,
    K_fullimg: np.ndarray,
    image_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror a bbox and calibrated pinhole camera about pixel centers.

    A horizontal image flip maps full-image pixels as
    ``u' = (W - 1) - u``.  Canonicalizing a right hand for the left-hand
    model also mirrors camera-frame X, so the complete intrinsic transform is
    ``K' = F K M`` rather than only replacing the principal point.  The full
    matrix form remains exact for off-center cameras and nonzero skew.

    Args:
        bbx_xys: Square crop ``[center_x, center_y, size]`` in full-image
            pixels.
        K_fullimg: Calibrated ``3 x 3`` full-image intrinsic matrix.
        image_width: Full-image width in pixels.

    Returns:
        Independent float32 copies ``(mirrored_bbox, mirrored_K)``.
    """
    bbox = np.asarray(bbx_xys, dtype=np.float32)
    intrinsics = np.asarray(K_fullimg, dtype=np.float32)
    if bbox.shape != (3,):
        raise ValueError(f"bbx_xys must have shape (3,), got {bbox.shape}")
    if intrinsics.shape != (3, 3):
        raise ValueError(f"K_fullimg must have shape (3, 3), got {intrinsics.shape}")
    width = int(image_width)
    if width <= 0:
        raise ValueError("image_width must be positive")

    flip_limit = float(width - 1)
    mirrored_bbox = bbox.copy()
    mirrored_bbox[0] = flip_limit - mirrored_bbox[0]
    pixel_flip = np.array(
        [
            [-1.0, 0.0, flip_limit],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    camera_mirror = np.diag(np.array([-1.0, 1.0, 1.0], dtype=np.float32))
    mirrored_intrinsics = pixel_flip @ intrinsics @ camera_mirror
    return mirrored_bbox, mirrored_intrinsics


def mirror_legacy_crop_camera_horizontal(
    bbx_xys: np.ndarray,
    K_fullimg: np.ndarray,
    image_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Preserve the historical crop-then-flip camera convention.

    Legacy weak/perspective hand data crops the right hand first and flips the
    crop afterward. Its continuous-coordinate metadata uses ``W - x`` and
    changes only the principal point. This is intentionally different from
    :func:`mirror_full_image_camera_horizontal`; keep it for old checkpoints
    whose training distribution followed that convention.
    """
    bbox = np.asarray(bbx_xys, dtype=np.float32)
    intrinsics = np.asarray(K_fullimg, dtype=np.float32)
    if bbox.shape != (3,):
        raise ValueError(f"bbx_xys must have shape (3,), got {bbox.shape}")
    if intrinsics.shape != (3, 3):
        raise ValueError(f"K_fullimg must have shape (3, 3), got {intrinsics.shape}")
    width = int(image_width)
    if width <= 0:
        raise ValueError("image_width must be positive")

    mirrored_bbox = bbox.copy()
    mirrored_intrinsics = intrinsics.copy()
    mirrored_bbox[0] = float(width) - mirrored_bbox[0]
    mirrored_intrinsics[0, 2] = float(width) - mirrored_intrinsics[0, 2]
    return mirrored_bbox, mirrored_intrinsics


def _crop_mirrored_full_image_uint8(
    img_bgr: np.ndarray,
    mirrored_bbx_xys: np.ndarray,
) -> np.ndarray:
    """Crop the virtual full-image horizontal mirror without materializing it.

    Slices only the prefix ROI from ``(0, 0)`` to the mirrored affine's
    bottom-right support bound (with a 4-pixel bilinear margin) and flips that
    source suffix horizontally. Keeping origin ``(0, 0)`` preserves the exact
    ``cv2.warpAffine`` transform and bilinear quantization of a full-frame flip.
    BGR-to-RGB conversion runs on the 256x256 output crop, which is bit-exact
    with converting the full ROI before warping (``max_u8_diff == 0``).

    Args:
        img_bgr: Full input image in OpenCV BGR ``uint8`` layout ``(H, W, 3)``.
        mirrored_bbx_xys: Mirrored crop ``[center_x, center_y, size]`` in
            full-image pixels.

    Returns:
        RGB ``uint8`` crop of shape ``(IMG_SIZE, IMG_SIZE, 3)``.
    """
    image = np.asarray(img_bgr)
    if image.ndim != 3:
        raise ValueError(f"img_bgr must have shape (H, W, C), got {image.shape}")
    image_height, image_width = int(image.shape[0]), int(image.shape[1])
    cx, cy, size = (
        float(mirrored_bbx_xys[0]),
        float(mirrored_bbx_xys[1]),
        float(mirrored_bbx_xys[2]),
    )

    # The warp only reads the mirrored bbox plus bilinear support. Four source
    # pixels are a conservative margin for OpenCV's interpolation table.
    margin = 4
    required_x0 = int(np.floor(cx - size / 2.0)) - margin
    required_x1 = int(np.ceil(cx + size / 2.0)) + margin + 1
    required_y0 = int(np.floor(cy - size / 2.0)) - margin
    required_y1 = int(np.ceil(cy + size / 2.0)) + margin + 1
    intersects_image = (
        required_x1 > 0
        and required_x0 < image_width
        and required_y1 > 0
        and required_y0 < image_height
    )

    # A fully off-image bbox produces the same black crop as warpAffine's
    # default BORDER_CONSTANT behavior, without touching an empty ROI.
    if not intersects_image:
        return np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

    # Keep origin (0, 0) so the original transform remains bitwise intact.
    # Mirrored prefix [0:x1] is original suffix [W-x1:W] reversed.
    x1 = min(image_width, max(1, required_x1))
    y1 = min(image_height, max(1, required_y1))
    original_x0 = image_width - x1
    flipped_roi_bgr = np.ascontiguousarray(image[:y1, original_x0:image_width][:, ::-1])

    # The ROI begins at full mirrored-image (0, 0), so use the exact same
    # forward matrix and interpolation path as the full-frame reference.
    crop_from_mirrored = get_transform(
        center=np.array([cx, cy]),
        scale=size,
        res=(IMG_SIZE, IMG_SIZE),
        rot=0,
    )
    img_crop_bgr = cv2.warpAffine(
        flipped_roi_bgr,
        crop_from_mirrored,
        (IMG_SIZE, IMG_SIZE),
        flags=cv2.INTER_LINEAR,
    )
    return cv2.cvtColor(img_crop_bgr, cv2.COLOR_BGR2RGB)


def prepare_right_hand_model_input_uint8(
    img_bgr: np.ndarray,
    bbx_xys: np.ndarray,
    K_fullimg: np.ndarray,
    *,
    calibrated_full_image: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonicalize a right-hand raster (uint8 RGB) and camera for the left-hand model.

    The calibrated camera contract mirrors the full raster about pixel
    centers, transforms the complete camera, and only then crops at the
    mirrored bbox. Using :func:`_crop_mirrored_full_image_uint8` avoids
    materializing the full horizontally flipped frame while remaining bit-exact.
    Legacy checkpoints intentionally retain their historical crop-then-flip
    raster and ``W - x`` metadata contract.

    Returns:
        ``(rgb_crop_uint8, model_bbox, model_K)`` in the canonical-left
        model input frame.
    """
    image = np.asarray(img_bgr)
    if image.ndim != 3:
        raise ValueError(f"img_bgr must have shape (H, W, C), got {image.shape}")
    image_width = int(image.shape[1])
    if calibrated_full_image:
        model_bbox, model_K = mirror_full_image_camera_horizontal(
            bbx_xys,
            K_fullimg,
            image_width,
        )
        crop_rgb = _crop_mirrored_full_image_uint8(image, model_bbox)
    else:
        model_bbox, model_K = mirror_legacy_crop_camera_horizontal(
            bbx_xys,
            K_fullimg,
            image_width,
        )
        cx, cy, size = float(bbx_xys[0]), float(bbx_xys[1]), float(bbx_xys[2])
        trans = get_transform(
            center=np.array([cx, cy]),
            scale=size,
            res=(IMG_SIZE, IMG_SIZE),
            rot=0,
        )
        img_crop_bgr = cv2.warpAffine(
            image,
            trans,
            (IMG_SIZE, IMG_SIZE),
            flags=cv2.INTER_LINEAR,
        )
        crop_rgb = np.ascontiguousarray(
            cv2.cvtColor(img_crop_bgr, cv2.COLOR_BGR2RGB)[:, ::-1]
        )
    return crop_rgb, model_bbox, model_K


def prepare_right_hand_model_input(
    img_bgr: np.ndarray,
    bbx_xys: np.ndarray,
    K_fullimg: np.ndarray,
    *,
    calibrated_full_image: bool,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Canonicalize a right-hand raster and camera for the left-hand model.

    The calibrated camera contract mirrors the full raster about pixel
    centers, transforms the complete camera, and only then crops at the
    mirrored bbox.  Cropping first and flipping the resized crop differs by
    one output pixel under the affine sampling convention and would not match
    training.  Legacy checkpoints intentionally retain their historical
    crop-then-flip raster and ``W - x`` metadata contract.

    Returns:
        ``(normalized_crop, model_bbox, model_K)`` in the canonical-left
        model input frame.
    """
    crop_rgb, model_bbox, model_K = prepare_right_hand_model_input_uint8(
        img_bgr,
        bbx_xys,
        K_fullimg,
        calibrated_full_image=calibrated_full_image,
    )
    img_f = crop_rgb.astype(np.float32) / 255.0
    img_f = (img_f - IMAGENET_MEAN) / IMAGENET_STD
    crop_tensor = torch.from_numpy(img_f.transpose(2, 0, 1))
    return crop_tensor, model_bbox, model_K


def mirror_left_poses_to_right(
    left_layer,
    right_layer,
    poses: torch.Tensor,
    transl: torch.Tensor,
    *,
    pose_mirror=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror left-canonicalized SOMA hand rotations and wrist translation to right.

    Runs pure rotation-chain forward kinematics via
    ``left_layer.batched_skinning._forward_kinematics_impl`` with
    ``bind_world_transforms=left_layer.bind_pose_world``, ``bind_batched=False``,
    and zero non-root local translations. Because joint rotations and joint-0
    wrist translation are completely independent of bone lengths and identity
    shape, this skips ``prepare_identity``, MHR, skeleton transfer, and LBS
    while remaining bit-exact with the full FK mirror path.

    Args:
        left_layer: Left ``SOMAHandLayer``.
        right_layer: Right ``SOMAHandLayer``.
        poses: ``(B, 25, 3, 3)`` left-canonicalized SOMA hand rotations.
        transl: ``(B, 3)`` left-canonicalized camera translation in meters.
        pose_mirror: Optional cached ``PoseMirror_SOMA`` for the paired rig.

    Returns:
        ``(right_poses, right_transl)`` of shapes ``(B, 25, 3, 3)`` and ``(B, 3)``.
    """
    from soma.geometry.rig_utils import (
        PoseMirror_SOMA,
        joint_world_to_local,
        precompute_joint_orient,
        remove_joint_orient_local,
    )

    batch_size = poses.shape[0]
    skinning = left_layer.batched_skinning
    zero_local_t = torch.zeros(
        skinning.num_joints,
        3,
        dtype=skinning.dtype,
        device=skinning.device,
    )
    left_transforms = skinning._forward_kinematics_impl(
        local_rotations=poses.reshape(batch_size, skinning.num_joints, 3, 3),
        global_translation=transl,
        align_translation=None,
        absolute_pose=False,
        hips_translations=None,
        local_translations=zero_local_t,
        num_joints=skinning.num_joints,
        bind_world_transforms=left_layer.bind_pose_world,
        bind_batched=False,
        default_local_translations=zero_local_t,
        global_translation_joint_idx=skinning.global_translation_joint_idx,
        levels=skinning._levels,
        joint_orient=skinning.joint_orient,
        orient_parent_T=skinning._orient_parent_T,
    )  # (B, 25, 4, 4)

    # Apply the left<->right paired mirror once for the entire sub-batch.
    if pose_mirror is None:
        left_joint_names = list(left_layer.rig_data["joint_names"])
        right_joint_names = list(right_layer.rig_data["joint_names"])
        paired_names = ["Root"] + left_joint_names + right_joint_names
        pose_mirror = PoseMirror_SOMA(paired_names, root_name="Root")
    num_joints = left_transforms.shape[1]
    paired_transforms = (
        torch.eye(
            4,
            device=left_transforms.device,
            dtype=left_transforms.dtype,
        )
        .expand(batch_size, num_joints * 2 + 1, 4, 4)
        .clone()
    )
    paired_transforms[:, 1 : 1 + num_joints] = left_transforms
    right_transforms = pose_mirror(paired_transforms)[
        :, 1 + num_joints :
    ]  # (B, 25, 4, 4)

    # Decompose mirrored cam-space transforms back into local rotations + wrist
    # translation.
    right_local = joint_world_to_local(right_transforms, right_layer.joint_parent_ids)
    right_transl = right_transforms[
        :, 0, :3, 3
    ].clone()  # wrist (joint 0) world translation
    t_pose_world = right_layer.t_pose_world
    orient, orient_parent_T = precompute_joint_orient(
        t_pose_world, right_layer.joint_parent_ids
    )
    right_poses = remove_joint_orient_local(
        right_local[:, :, :3, :3], orient, orient_parent_T
    )
    return right_poses, right_transl


def mirror_left_prediction_to_right(
    model,
    poses,
    transl,
    identity_coeffs,
    global_scale,
    K_fullimg,
    bbx_xys,
    scale_params=None,
    pose_mirror=None,
):
    """Convert left-canonicalized right-hand predictions back to right hands (batched).

    All inputs share a leading batch dim B over the right-hand samples in the
    current EgoHand forward pass.

    Args:
        model: Loaded EgoHand model with left and right SOMAHand layers.
        poses: (B, 25, 3, 3) left-canonicalized SOMA hand rotations.
        transl: (B, 3) left-canonicalized camera translation in meters.
        identity_coeffs: (B, K) SOMAHand identity coefficients.
        global_scale: (B,) per-sample uniform scale.
        K_fullimg: (B, 3, 3) full-image camera intrinsics.
        bbx_xys: (B, 3) per-sample bbox as ``[center_x, center_y, size]``.
        scale_params: Optional (B, S) per-sample MHR hand scale parameters.
        pose_mirror: Optional pre-constructed ``PoseMirror_SOMA`` matching the
            paired ``["Root"] + left_joint_names + right_joint_names`` rig.
            The predictor caches this once at init so subsequent batches do
            not pay the per-call setup. When ``None``, a fresh instance is
            built on each call (correct, but slower).

    Returns:
        Dict of right-hand predictions matching EgoHand's saved schema, all with
        leading batch dim B: ``pred_vertices`` ``(B, V, 3)``, ``transl``
        ``(B, 3)``, ``pred_keypoints_3d`` ``(B, 25, 3)``, ``pred_keypoints_2d``
        ``(B, 25, 2)`` (bbox-relative, normalized by bbox size), ``poses``
        ``(B, 25, 3, 3)``.
    """
    right_poses, right_transl = mirror_left_poses_to_right(
        model.soma_hand.left,
        model.soma_hand.right,
        poses,
        transl,
        pose_mirror=pose_mirror,
    )

    # Run the right SOMAHand forward and project.
    right_out = model.soma_hand(
        poses=right_poses,
        identity_coeffs=identity_coeffs,
        hand_type="right",
        transl=None,
        pose2rot=False,
        global_scale=global_scale,
        scale_params=scale_params,
    )
    joints_full = right_out["joints"] + right_transl.unsqueeze(1)
    keypoints_2d, projection_valid = project_camera_points_to_crop_with_validity(
        joints_full,
        K_fullimg,
        bbx_xys,
        min_depth=float(getattr(model, "kp2d_min_depth", 1e-4)),
    )
    return {
        "pred_vertices": right_out["vertices"],
        "transl": right_transl,
        "pred_keypoints_3d": right_out["joints"],
        "pred_keypoints_2d": keypoints_2d,
        "pred_projection_valid": projection_valid,
        "poses": right_poses,
    }
