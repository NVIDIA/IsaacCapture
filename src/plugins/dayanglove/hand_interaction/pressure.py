# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert simulated normal contact forces to an explicitly assumed pad pressure."""

from dataclasses import dataclass
import math

import numpy as np

from .layout import PALM_CHANNELS, link_channels


@dataclass(frozen=True)
class ContactAreas:
    """Effective contact patch areas in square metres, not atlas pixel sizes."""

    phalanx_m2: float = 0.00012
    palm_m2: float = 0.0012

    def __post_init__(self):
        for value in (self.phalanx_m2, self.palm_m2):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Contact areas must be finite and positive")


class ContactPressureMap:
    """Average link pressure on the matching physical sensor sites.

    kPa = normal_force_N / effective_contact_area_m2 / 1000. These are simulated
    area averages, not calibrated glove readings or resolved taxel contacts.
    """

    def __init__(self, areas=None):
        self.areas = areas or ContactAreas()
        self.groups = link_channels()
        self.channel_area_m2 = np.zeros(210)
        for channels in self.groups.values():
            if channels:
                self.channel_area_m2[list(channels)] = self.areas.phalanx_m2 / len(
                    channels
                )
        self.channel_area_m2[list(PALM_CHANNELS)] = self.areas.palm_m2 / len(
            PALM_CHANNELS
        )

    def project(self, normal_forces_n, palm_force_n=0.0):
        forces = np.asarray(normal_forces_n, dtype=float)
        if forces.shape != (5, 3) or not np.isfinite(forces).all():
            raise ValueError("Expected finite (5, 3) normal contact forces")
        if np.any(forces < 0) or not math.isfinite(palm_force_n) or palm_force_n < 0:
            raise ValueError("Normal contact forces must be nonnegative")
        pressure = np.zeros(210)
        for (finger, segment), channels in self.groups.items():
            pressure[list(channels)] = (
                forces[finger, segment] / self.areas.phalanx_m2 / 1000
            )
        pressure[list(PALM_CHANNELS)] = palm_force_n / self.areas.palm_m2 / 1000
        return pressure
