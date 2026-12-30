# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exceptions of the SDK's public API."""

from __future__ import annotations


class SdkError(Exception):
    """Base class of every error the SDK raises on purpose."""


class ValidationError(SdkError, ValueError):
    """An invalid request: missing or unknown identifiers, an ambiguous episode or an unsupported selection.

    Raised before any evaluation starts, so a bad request never produces a partial result.
    """


class UnevenCadenceError(ValidationError):
    """A take is not sampled at its declared rate, so a fixed-rate export cannot represent it."""


class EvidenceUnavailable(SdkError):
    """The episode lacks evidence a criterion requires; the result is ``unavailable``, not an error."""


class AcquisitionEvidenceError(SdkError):
    """The shard's acquisition evidence is present but damaged; a criterion that needs it ends in ``error``."""


class StaleReference(SdkError):
    """A reference names evidence that has changed or moved since it was frozen; discover the dataset again."""
