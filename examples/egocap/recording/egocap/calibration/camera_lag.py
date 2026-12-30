# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""How far a take's camera pictures lag its tracking: the one rule for every program that pairs the two.

The headset calibration finds the lag of the head camera's pictures against the tracking times of its own take
and stores it in the head camera's extrinsics record, with the latency the recorder had taken off those
tracking times when the take stated it. A station can change that latency, and every tracking time moves with
it, so the lag of another take is the stored one moved by what the latency has changed by. A positive lag
means a picture is that much older than its recorded time says: it comes off the camera's times.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .board import CalibrationError
from .files import HEAD_EXTRINSICS
from .take import MAX_TRACKING_LATENCY_S

__all__ = [
    "CAMERA_LAG_KEY",
    "LATENCY_UNKNOWN",
    "MAX_CAMERA_LAG_S",
    "TRACKING_LATENCY_KEY",
    "CameraLag",
    "CameraLagError",
    "camera_lag_of_take",
]

logger = logging.getLogger("isaaccapture.egocap.camera_lag")

#: Where the head-camera extrinsics record states how far the camera's pictures lag the head tracking, and the
#: largest lag believed: a camera lags by tens of milliseconds, so more than this is a damaged value, and
#: shifting pictures by it would pair them with the poses of another moment.
CAMERA_LAG_KEY = "camera_latency_s"
MAX_CAMERA_LAG_S = 1.0
#: Where the same record states the latency the recorder had taken off the tracking times that lag was measured
#: against, in seconds. The lag holds for takes recorded under that latency and no other.
TRACKING_LATENCY_KEY = "tracking_latency_s"

#: Why a stored lag is not carried over to a take, in words for an operator.
LATENCY_UNKNOWN = (
    "The take does not say which tracking latency it was recorded under, so the camera lag stored with the "
    "headset calibration cannot be applied to it. Record the take again."
)


class CameraLagError(CalibrationError):
    """A stored camera lag that cannot be carried over to a take; the message is a sentence for an operator."""


@dataclass(frozen=True)
class CameraLag:
    """How far one take's camera pictures lag its tracking, with what the figure was made from."""

    #: Seconds to take off the take's camera times before they are paired with tracking; zero when the
    #: extrinsics record states no lag.
    seconds: float
    #: The lag as the extrinsics record states it; None when it states none, or none that is believed.
    stored_s: float | None = None
    #: The tracking latency the record says its lag was measured under; None when it does not say, and the
    #: lag is then used as stored.
    solved_under_s: float | None = None
    #: The tracking latency the take was recorded under, as the caller read it from the take; None when the
    #: take does not say.
    recorded_under_s: float | None = None

    @property
    def stated(self) -> bool:
        """Whether the record states a lag at all. Without one nothing is known to take off, which a reader
        of derived data must be able to tell from a measured lag of zero."""
        return self.stored_s is not None


def _seconds(value: Any, low: float, high: float) -> float | None:
    """A JSON value as seconds when it is a number from ``low`` to ``high``, else None; a bool is not a number."""
    # The range also rejects NaN and the infinities, which compare false, and whole numbers no float can hold.
    return float(value) if type(value) in (int, float) and low <= value <= high else None


def _stored_lag_s(extrinsics: Mapping[str, Any]) -> float | None:
    """The lag the head camera's extrinsics record states, in seconds; None when it states none, or none that
    is plausible."""
    stated = extrinsics.get(CAMERA_LAG_KEY)
    lag = _seconds(stated, -MAX_CAMERA_LAG_S, MAX_CAMERA_LAG_S)
    # Said in the log: pairing still works without the lag, only less well, and nothing else would show why.
    # A file made before the lag was measured, or by another tool, states none and has nothing wrong with it.
    if lag is None and stated is not None:
        logger.warning(
            "%s states no usable %s; pictures are paired with tracking unshifted", HEAD_EXTRINSICS, CAMERA_LAG_KEY
        )
    return lag


def camera_lag_of_take(extrinsics: Mapping[str, Any], recorded_under_s: float | None) -> CameraLag:
    """How far a take's camera pictures lag its tracking, from the head camera's extrinsics record.

    ``recorded_under_s`` is the latency the recorder took off the take's tracking times
    (``CalibrationTake.tracking_latency_s()``), None when the take does not say. A record that states no lag
    gives zero seconds. A lag stored with the latency it was measured under is moved by what the latency has
    changed by, and is a ``CameraLagError`` for a take that does not say its own; a lag stored without it is
    used as it is.
    """
    stored_s = _stored_lag_s(extrinsics)
    # With no lag to move, pictures are paired with tracking as they are stamped, whatever the take says.
    if stored_s is None:
        return CameraLag(0.0)
    solved_under_s = _seconds(extrinsics.get(TRACKING_LATENCY_KEY), 0.0, MAX_TRACKING_LATENCY_S)
    # A record that does not say what its lag was measured against cannot be held against the take: the lag
    # is taken as it is, which is right as long as the station's tracking latency has not been changed.
    if solved_under_s is None:
        logger.info(
            "%s does not state the %s its camera lag was measured under; the lag is used as stored",
            HEAD_EXTRINSICS,
            TRACKING_LATENCY_KEY,
        )
        return CameraLag(stored_s, stored_s, None, recorded_under_s)
    # Guessing that the take was recorded under the same latency would pair its pictures with the poses of
    # another moment whenever the guess is wrong, and nothing would show it.
    if recorded_under_s is None:
        raise CameraLagError(LATENCY_UNKNOWN)
    # Tracking times moved earlier by a latency leave the camera's times that much later against them.
    return CameraLag(stored_s + (recorded_under_s - solved_under_s), stored_s, solved_under_s, recorded_under_s)
