# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Build an RT-DETRv2 hand bbox detector for ``detector_backend: rtdetr``.

Paired with ``rtdetr.yaml`` / ``rtdetr_docker.yaml`` in this directory. An optional
``track_cleanup:`` mapping (see ``rtdetr_track_cleanup.yaml``) turns on cleanup rules
for the whole-clip tracks; without it the detector is unchanged.
"""

import dataclasses


def _rtdetr_config(data: dict | None):
    """Build an RTDetrConfig from the ``rtdetr_config:`` YAML mapping and apply
    the HF download fallback when weights are unset or empty. An explicit
    non-empty path is passed to the detector, which fails if it cannot load it.

    ``rtdetr_hf_weights`` is a pseudo-field, popped out before ``RTDetrConfig.from_dict``
    (which rejects unknown keys) rather than a real ``RTDetrConfig`` field -- it
    only controls what ``weights`` defaults to when unset, it isn't consulted
    once an explicit ``weights`` path is given.
    """
    from inference.hand_detector_2d.rtdetr import RTDetrConfig

    data = dict(data or {})
    rtdetr_hf_weights_path = data.pop("rtdetr_hf_weights", "hand_detector.onnx")
    config = RTDetrConfig.from_dict(data)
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
    raw_cleanup = cfg.get("track_cleanup")
    cleanup = None
    if raw_cleanup is not None:
        from inference.hand_detector_2d.rtdetr.track_cleanup import TrackCleanupConfig

        # Validate track_cleanup before resolving RT-DETR weights from HF.
        cleanup = TrackCleanupConfig.from_dict(raw_cleanup)
        if cleanup.any_rule and not tracking:
            raise ValueError(
                "track_cleanup works on whole-clip tracks; set tracking: true"
            )
    config = _rtdetr_config(cfg.get("rtdetr_config"))
    if cleanup is None or not cleanup.any_rule:
        return config.build(device=device, tracking=tracking)
    from inference.hand_detector_2d.rtdetr.track_cleanup import build_detector

    return build_detector(config, cleanup, device=device, tracking=tracking)
