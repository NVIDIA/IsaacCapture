# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""``Acquisition``: the one concrete object ``_Session`` holds for its
acquisition source -- one optional :class:`IsaacCaptureAdapter` (``None``
when the request selects no tracking, which must never construct an IC
session). Video is never acquired here: cameras reach the PC through
LiveKit, so this server only carries tracking.

``_Session`` calls it directly --
``enter``/``next_tracking_sample``/``status``/``close``.
``next_tracking_sample`` takes no ``t``/``tick`` argument: the adapter
paces and times itself -- see its own docstring.
"""

from __future__ import annotations

from dataclasses import dataclass

from capture_server import protocol as p

from .isaac_capture import IsaacCaptureAdapter

__all__ = ["Acquisition"]


@dataclass
class Acquisition:
    tracking: IsaacCaptureAdapter | None

    @property
    def mock_sources(self) -> frozenset[p.SourceType]:
        """The requested tracking sources this session generates (synthetic or replayed)."""
        return frozenset() if self.tracking is None else self.tracking.mock_sources

    async def enter(self) -> None:
        """Start tracking when it was requested; its startup failure is fatal and propagates."""
        if self.tracking is not None:
            await self.tracking.enter()

    async def next_tracking_sample(self) -> tuple[int, dict]:
        """The next tracking sample; only valid when tracking was requested."""
        assert self.tracking is not None
        return await self.tracking.next_tracking_sample()

    async def status(self, updated_at_ns: int) -> p.StatusSnapshot:
        """The native provider and device status; empty when no tracking session was entered."""
        if self.tracking is None:
            # No tracking request never entered IC/OpenXR -- native providers/devices are empty outright.
            return p.StatusSnapshot(updated_at_ns=updated_at_ns)
        snapshot = await self.tracking.status(updated_at_ns)
        return p.StatusSnapshot(
            updated_at_ns=updated_at_ns,
            providers=snapshot.providers,
            devices=snapshot.devices,
        )

    async def close(self) -> bool:
        """Release the tracking adapter; ``False`` when release could not be confirmed within its bound,
        so a failure is reported and never assumed successful."""
        if self.tracking is None:
            return True
        return await self.tracking.close()
