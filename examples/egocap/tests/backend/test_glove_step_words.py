# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The station's own names for steps of the glove maker's calibration."""

from __future__ import annotations

import pytest

from egocap_web import glove_step_words as words

SOFTWARE = "Touch your knuckles with your thumb"
STATION = "Touch your inner knuckle with your thumb"


def test_the_knuckle_step_is_named_in_the_stations_words():
    assert words.STATION_STEP_TITLES == {SOFTWARE: STATION}
    assert words.station_title(SOFTWARE) == STATION


@pytest.mark.parametrize(
    "written",
    [
        "touch your knuckles with your thumb",
        "Touch your knuckles with your thumb.",
        "  Touch  your knuckles\twith your thumb ",
        "TOUCH YOUR KNUCKLES WITH YOUR THUMB",
    ],
)
def test_the_softwares_spacing_capitals_and_full_stop_do_not_undo_a_renaming(written):
    assert words.station_title(written) == STATION


@pytest.mark.parametrize(
    "other",
    ["", "Flat hand", "Touch your knuckles", "Touch your knuckles with your thumbs", STATION],
)
def test_a_step_the_station_has_no_name_for_keeps_the_softwares(other):
    assert words.station_title(other) is None


def test_another_step_is_renamed_by_one_line_in_the_table(monkeypatch):
    # The lookup is built from the table once; a line added to the table is all a renaming takes.
    table = {**words.STATION_STEP_TITLES, "Make a fist": "Close your hand"}
    monkeypatch.setattr(words, "_BY_KEY", {words._key(software): station for software, station in table.items()})
    assert words.station_title("make a fist.") == "Close your hand"
    assert words.station_title(SOFTWARE) == STATION
