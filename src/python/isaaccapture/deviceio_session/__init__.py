# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isaac Teleop DeviceIO Session — session management for device I/O."""

import sys

from ._deviceio_session import (
    DeviceIOSession,
    McapRecordingConfig,
    McapReplayConfig,
    ReplaySession,
    TrackerVendor,
    VendorConfig,
)

# The remote session classes are built on Linux only, as the remote link is. Elsewhere the names are None.
if sys.platform == "linux":
    from ._deviceio_session import (
        RemoteConnection,
        RemotePeerClosedError,
        RemoteSession,
        RemoteSessionHost,
        RemoteSessionListener,
    )
else:
    RemoteConnection = None
    RemotePeerClosedError = None
    RemoteSession = None
    RemoteSessionHost = None
    RemoteSessionListener = None

__all__ = [
    "DeviceIOSession",
    "McapRecordingConfig",
    "McapReplayConfig",
    "RemoteConnection",
    "RemotePeerClosedError",
    "RemoteSession",
    "RemoteSessionHost",
    "RemoteSessionListener",
    "ReplaySession",
    "TrackerVendor",
    "VendorConfig",
]
