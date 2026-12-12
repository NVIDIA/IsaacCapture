# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Hand-crop preprocessing and crop-frame projection helpers."""

import logging

import cv2
import numpy as np
import torch

from egohand.utils.cam_utils import perspective_projection
from egohand.utils.crop_transform import get_transform

log = logging.getLogger("isaaccapture.egopost.crop")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_SIZE = 256


def crop_uint8(img_bgr, bbx_xys):
    """Return the ``IMG_SIZE`` x ``IMG_SIZE`` uint8 RGB crop of ``crop_and_preprocess``.

    Warps the BGR source first and converts only the 256x256 output to RGB.
    ``cv2.warpAffine(..., flags=cv2.INTER_LINEAR)`` interpolates each channel
    independently with zero border padding, so performing BGR->RGB after the
    warp is bit-exact while avoiding a full-frame color conversion copy.
    """
    cx, cy, size = float(bbx_xys[0]), float(bbx_xys[1]), float(bbx_xys[2])
    trans = get_transform(
        center=np.array([cx, cy]), scale=size, res=(IMG_SIZE, IMG_SIZE), rot=0
    )
    img_crop_bgr = cv2.warpAffine(
        img_bgr, trans, (IMG_SIZE, IMG_SIZE), flags=cv2.INTER_LINEAR
    )
    return cv2.cvtColor(img_crop_bgr, cv2.COLOR_BGR2RGB)


def normalize_crop(img_crop):
    """Normalize a uint8 ``HWC`` RGB crop to the model's float32 ``CHW`` input.

    Matches the normalization of ``crop_and_preprocess`` elementwise.
    """
    img_f = img_crop.astype(np.float32) / 255.0
    img_f = (img_f - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(img_f.transpose(2, 0, 1))


def crop_and_preprocess(img_bgr, bbx_xys):
    """Crop a hand bbox and normalize it for EgoHand inference.

    Args:
        img_bgr: Full image loaded by OpenCV in BGR channel order.
        bbx_xys: Bbox as ``[center_x, center_y, size]`` in full-image pixels.

    Returns:
        Normalized ``CHW`` tensor and the unnormalized RGB crop.
    """
    img_crop = crop_uint8(img_bgr, bbx_xys)
    return normalize_crop(img_crop), img_crop


def build_crop_record(job, *, use_perspective_cropping: bool, camera_mode: str):
    """Build a uint8 RGB hand crop and its model/output camera metadata.

    Return ``(image_id, hand, record)`` with a canonical HWC ``crop_u8`` for
    ``normalize_crop``, or ``None`` in place of the record for an invalid ROI.
    """
    # Mirroring imports the projection helper from this module.
    from inference.preprocessing.mirroring import (
        mirror_full_image_camera_horizontal,
        prepare_right_hand_model_input_uint8,
    )

    image_id, hand, image_bgr, bbx_array, source_camera = job
    if use_perspective_cropping:
        from inference.camera.perspective_crop import perspective_crop_uint8

        try:
            crop_u8, K_virtual, bbox_virtual, crop_to_source_rotation = (
                perspective_crop_uint8(image_bgr, bbx_array, source_camera, IMG_SIZE)
            )
        except (FloatingPointError, ValueError) as exc:
            log.warning(
                "[Skip] %s %s: perspective cropping failed: %s", image_id, hand, exc
            )
            return image_id, hand, None
        model_bbx_xys = bbox_virtual
        model_K = K_virtual
        # Only the model sees the mirrored view; the output camera stays unmirrored.
        if hand == "right":
            crop_u8 = np.ascontiguousarray(crop_u8[:, ::-1])
            model_bbx_xys, model_K = mirror_full_image_camera_horizontal(
                model_bbx_xys, model_K, crop_u8.shape[1]
            )
        return (
            image_id,
            hand,
            {
                "image_id": image_id,
                "real_hand_side": hand,
                "crop_u8": crop_u8,
                "model_bbx_xys": model_bbx_xys,
                "model_K": model_K,
                "model_img_size": np.array(
                    [crop_u8.shape[1], crop_u8.shape[0]], dtype=np.float32
                ),
                "output_bbx_xys": bbox_virtual,
                "output_K": K_virtual,
                "crop_to_source_camera_rotation": crop_to_source_rotation,
            },
        )
    K_fullimg = np.asarray(source_camera, dtype=np.float32)
    image_width = image_bgr.shape[1]
    image_height = image_bgr.shape[0]
    model_bbx_xys = bbx_array.copy()
    model_K = K_fullimg.copy()
    if hand == "right":
        crop_u8, model_bbx_xys, model_K = prepare_right_hand_model_input_uint8(
            image_bgr,
            model_bbx_xys,
            model_K,
            calibrated_full_image=camera_mode == "sam3db_perspective",
        )
    else:
        crop_u8 = crop_uint8(image_bgr, bbx_array)
    return (
        image_id,
        hand,
        {
            "image_id": image_id,
            "real_hand_side": hand,
            "crop_u8": crop_u8,
            "model_bbx_xys": model_bbx_xys,
            "model_K": model_K,
            "model_img_size": np.array([image_width, image_height], dtype=np.float32),
            "output_bbx_xys": bbx_array,
            "output_K": K_fullimg,
        },
    )


def project_camera_points_to_crop_with_validity(
    camera_points: torch.Tensor,
    K_fullimg: torch.Tensor,
    bbx_xys: torch.Tensor,
    *,
    min_depth: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project camera-frame points without publishing inert placeholders.

    Projection arithmetic uses finite positive-depth placeholders internally,
    then exposes every invalid or non-finite projected point as ``NaN`` plus
    an explicit boolean validity mask. This prevents a behind-camera joint
    from silently appearing at the camera principal point.
    """
    with torch.autocast(
        device_type=camera_points.device.type,
        enabled=False,
    ):
        camera_points_f = camera_points.float()
        projection_valid = torch.isfinite(camera_points_f).all(dim=-1) & (
            camera_points_f[..., 2] > float(min_depth)
        )
        inert_points = torch.zeros_like(camera_points_f)
        inert_points[..., 2] = 1.0
        safe_camera_points = torch.where(
            projection_valid.unsqueeze(-1),
            camera_points_f,
            inert_points,
        )
        pixels = perspective_projection(
            safe_camera_points,
            K_fullimg.float(),
        )
        keypoints_2d = (pixels - bbx_xys[:, None, :2].float()) / bbx_xys[
            :, None, 2:3
        ].float()
        projection_valid = projection_valid & torch.isfinite(keypoints_2d).all(dim=-1)
        keypoints_2d = keypoints_2d.masked_fill(
            ~projection_valid.unsqueeze(-1),
            float("nan"),
        )
    return keypoints_2d, projection_valid.detach()
