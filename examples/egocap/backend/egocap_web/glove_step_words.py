# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The station's own names for steps of the glove maker's guided calibration.

The glove software names each step and words its instruction, and the page shows both as given. Where a name
it gives sends operators to the wrong pose, this table gives the step the station's own name instead: the page
then titles the step with it wherever the step is named and leads the step with it, with the glove software's
own instruction under it, marked as the software's. A step that is not listed is shown as the software gives it.

To reword another step, add one line to ``STATION_STEP_TITLES``: the name the glove software gives the step,
then the name the station gives it.
"""

from __future__ import annotations

#: The station's name for a step, by the name the glove software gives that step.
STATION_STEP_TITLES: dict[str, str] = {
    "Touch your knuckles with your thumb": "Touch your inner knuckle with your thumb",
}


def _key(title: str) -> str:
    """A step's name as it is looked up: the glove software's spacing, capitals and closing full stop are not
    part of which step it is, and a new version of the software must not undo a rewording by changing them."""
    return " ".join(title.split()).rstrip(".").casefold()


_BY_KEY = {_key(software): station for software, station in STATION_STEP_TITLES.items()}


def station_title(software_title: str) -> str | None:
    """The station's own name for the step the glove software calls ``software_title``, or None when the
    station has none and the software's name stands."""
    return _BY_KEY.get(_key(software_title))
