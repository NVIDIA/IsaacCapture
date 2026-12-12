# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Build an RT-DETRv2 hand bbox detector for ``detector_backend: rtdetr``.

Paired with ``rtdetr.yaml`` / ``rtdetr_docker.yaml`` in this directory.
"""

import dataclasses


def _parse_rtdetr_config(data: dict | None):
    """Validate the YAML without resolving weights or constructing an ORT session."""
    from inference.hand_detector_2d.rtdetr import RTDetrConfig

    if data is not None and not isinstance(data, dict):
        raise ValueError("rtdetr_config must be a YAML mapping")
    data = dict(data or {})
    rtdetr_hf_weights_path = data.pop("rtdetr_hf_weights", "hand_detector.onnx")
    return RTDetrConfig.from_dict(data), rtdetr_hf_weights_path


def validate(cfg: dict, videos=()):
    config, _ = _parse_rtdetr_config(cfg.get("rtdetr_config"))
    inputs = [config.weights] if config.weights else []
    tracking = cfg.get("tracking", False)
    if not isinstance(tracking, bool):
        raise ValueError("tracking must be a boolean")
    if config.bbox_smoothing and not tracking:
        raise ValueError("BBox smoothing requires tracking: true")
    if cfg.get("track_cleanup") is not None:
        try:
            from inference.hand_detector_2d.rtdetr.track_cleanup.config import (
                TrackCleanupConfig,
            )
        except ModuleNotFoundError as exc:
            raise ValueError("track_cleanup is unavailable in this build") from exc
        cleanup = TrackCleanupConfig.from_dict(cfg["track_cleanup"])
        if cleanup.any_rule and not tracking:
            raise ValueError("track_cleanup requires tracking: true")
        if cleanup.any_rule and config.drop_gap_filled:
            raise ValueError("track_cleanup requires drop_gap_filled: false")
        if cleanup.mediapipe_check:
            if not cleanup.mediapipe_weights:
                raise ValueError(
                    "mediapipe_check needs track_cleanup.mediapipe_weights"
                )
            from inference.hand_detector_2d.rtdetr.track_cleanup.mediapipe_check import (
                check_weights,
            )

            check_weights(cleanup.mediapipe_weights)
            inputs.append(cleanup.mediapipe_weights)
    return inputs


def _rtdetr_config(data: dict | None):
    """Resolve the HF fallback only when the detector is actually built."""
    config, rtdetr_hf_weights_path = _parse_rtdetr_config(data)
    if not config.weights:
        from inference.assets import RTDETR_HF_REPO, hf_download

        weights = hf_download(rtdetr_hf_weights_path, repo_id=RTDETR_HF_REPO)
        print(
            f"[rtdetr] weights not given, resolved via HF ({RTDETR_HF_REPO}/"
            f"{rtdetr_hf_weights_path}): {weights}"
        )
        config = dataclasses.replace(config, weights=weights)
    return config


def build(cfg: dict, device: str, batch_size: int, tracking: bool):
    return _rtdetr_config(cfg.get("rtdetr_config")).build(
        device=device, tracking=tracking
    )
