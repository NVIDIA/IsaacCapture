# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DAYAN right-palm channel atlas, with schematic normalized coordinates.

Channel registration follows GloveStudio's supplied 1008 sensor diagram.
The geometry follows the existing Isaac Capture glove visualization; it is
not a millimetre measurement or a calibrated contact footprint.
"""

from dataclasses import dataclass
from functools import lru_cache

FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
NO_SENSOR_CHANNELS = (16, 30, 44, 72, 86, 114, 128, 156, 172, 173, 186, 187, 200, 201)
FINGER_ROW_FRACTIONS = (0, 0.065, 0.13, 0.195, 0.35, 0.73)
REGION_ROWS = {
    "little": (
        (13, 27, 41),
        (0, 14, 28),
        (12, 26, 40),
        (1, 15, 29),
        (11, 25, 39),
        (2,),
    ),
    "ring": (
        (55, 69, 83),
        (42, 56, 70),
        (54, 68, 82),
        (43, 57, 71),
        (53, 67, 81),
        (58,),
    ),
    "middle": (
        (97, 111, 125),
        (84, 98, 112),
        (96, 110, 124),
        (85, 99, 113),
        (95, 109, 123),
        (100,),
    ),
    "index": (
        (139, 153, 167),
        (126, 140, 154),
        (138, 152, 166),
        (127, 141, 155),
        (137, 151, 165),
        (142,),
    ),
    "thumb": (
        (181, 195, 209),
        (168, 182, 196),
        (180, 194, 208),
        (169, 183, 197),
        (179, 193, 207),
        (170, 184, 198),
        (178, 192, 206),
        (177, 191, 205),
        (176, 190, 204),
        (175, 189, 203),
        (174, 188, 202),
        (171, 185, 199),
    ),
    "palm": (
        (10, 24, 38, 52, 66, 80, 94, 108, 122, 136, 150, 164),
        (9, 23, 37, 51, 65, 79, 93, 107, 121, 135, 149, 163),
        (8, 22, 36, 50, 64, 78, 92, 106, 120, 134, 148, 162),
        (7, 21, 35, 49, 63, 77, 91, 105, 119, 133, 147, 161),
        (6, 20, 34, 48, 62, 76, 90, 104, 118, 132, 146, 160),
        (5, 19, 33, 47, 61, 75, 89, 103, 117, 131, 145, 159),
        (4, 18, 32, 46, 60, 74, 88, 102, 116, 130, 144, 158),
        (3, 17, 31, 45, 59, 73, 87, 101, 115, 129, 143, 157),
    ),
}
PALM_CHANNELS = tuple(channel for row in REGION_ROWS["palm"] for channel in row)


@dataclass(frozen=True)
class Taxel:
    channel: int
    x: float
    y: float
    width: float
    height: float
    finger: int
    segment: int


@lru_cache(maxsize=1)
def sensor_layout() -> tuple[Taxel, ...]:
    """Return physical sites; no-sensor ADC channels deliberately have no pad."""
    result = []
    for region, rows in REGION_ROWS.items():
        for row_index, row in enumerate(rows):
            for column, channel in enumerate(row):
                if region == "palm":
                    x, y = 0.14 + column * 0.044, 0.56 + row_index * 0.041
                    width = height = 0.029
                    finger = segment = -1
                elif region == "thumb":
                    x = 0.87 - row_index * 0.017 + (column - 1) * 0.032
                    y = 0.36 + row_index * 0.033 + (column - 1) * 0.016
                    width = height = 0.029
                    finger, segment = 0, 2 - row_index // 4
                else:
                    visual_finger = ("little", "ring", "middle", "index").index(region)
                    top = (0.24, 0.09, 0.04, 0.12)[visual_finger]
                    x = (
                        0.14
                        + visual_finger * 0.145
                        + (column - (len(row) - 1) / 2) * 0.036
                    )
                    y = top + FINGER_ROW_FRACTIONS[row_index] * (0.49 - top)
                    width, height = (
                        (0.018, (0.49 - top) * 0.26)
                        if len(row) == 1
                        else (0.029, (0.49 - top) * 0.065 * 0.72)
                    )
                    finger = FINGER_NAMES.index(region)
                    segment = 2 if row_index < 4 else 5 - row_index
                result.append(Taxel(channel, x, y, width, height, finger, segment))
    return tuple(result)


@lru_cache(maxsize=1)
def link_channels() -> dict[tuple[int, int], tuple[int, ...]]:
    """Map (finger, proximal/middle/distal segment) to original ADC indices."""
    return {
        (finger, segment): tuple(
            site.channel
            for site in sensor_layout()
            if site.finger == finger and site.segment == segment
        )
        for finger in range(5)
        for segment in range(3)
    }
