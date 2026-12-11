# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exceptions an acquisition adapter raises when its underlying SDK
(real or :mod:`capture_server.mock`) fails. These are plain, SDK-agnostic
exception types -- not tied to any particular adapter shape -- so
``_Session`` can map them onto :class:`capture_server.protocol.StopReason`
the same way regardless of which concrete adapter raised them."""

from __future__ import annotations

__all__ = ["SourceError", "SourceExited"]


class SourceError(Exception):
    """A startup/operation failure from an acquisition adapter, mapped to
    ``StopReason.IC_ERROR``."""


class SourceExited(SourceError):
    """The underlying acquisition process/runtime exited on its own mid
    capture, mapped to ``StopReason.IC_EXITED``."""
