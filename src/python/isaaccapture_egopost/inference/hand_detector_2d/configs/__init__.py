# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Detector builders shared by the single-video and queue entrypoints.

Each backend supplies ``build(cfg, device, batch_size, tracking)``. Optional
``validate(cfg, videos)`` checks settings and returns read-only inputs that
queue reports must not overwrite. It must not download weights or start ORT.
"""

import importlib


class DetectorConfigError(ValueError):
    """A detector config that cannot be loaded or names no known backend."""


def _backend(cfg: dict):
    name = cfg.get("detector_backend")
    if isinstance(name, str) and name.isidentifier():
        module_name = f"{__name__}.{name}"
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != module_name:
                raise
        else:
            if callable(getattr(module, "build", None)):
                return module
    raise DetectorConfigError(
        f"Unknown detector_backend {name!r} in the detector config; see "
        "inference/hand_detector_2d/configs/ for the available backends"
    ) from None


def validate_detector_config(cfg: dict, videos=()):
    validate = getattr(_backend(cfg), "validate", None)
    if validate is None:
        return ()
    try:
        return validate(cfg, videos)
    except (ValueError, TypeError, FileNotFoundError) as exc:
        raise DetectorConfigError(
            f"Invalid {cfg['detector_backend']} detector config: {exc}"
        ) from exc


def build_detector(cfg: dict, device: str, batch_size: int):
    validate_detector_config(cfg)
    module = _backend(cfg)
    try:
        return module.build(cfg, device, batch_size, cfg.get("tracking", False))
    except ValueError as exc:
        raise DetectorConfigError(
            f"Invalid {cfg['detector_backend']} detector config: {exc}"
        ) from exc
