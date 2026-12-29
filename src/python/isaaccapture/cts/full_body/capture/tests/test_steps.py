# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The step loop, driven with a fake clock."""

from __future__ import annotations

import pytest

from steps import KEYBOARD, TRIGGER, Phase, Press, Sound, Take

# label, hold seconds, spoken cue.
SCRIPT = [
    ("a_pose_still", 4.0, "Arms down. Stand still."),
    ("left_arm_raise", 3.0, "Left arm up, overhead."),
]
CUE_S = {"a_pose_still": 1.0, "left_arm_raise": 2.0}
END_TONE_S = 0.5


def at(seconds: float) -> int:
    return round(seconds * 1e9)


def take() -> Take:
    return Take(cue_seconds=CUE_S, end_tone_s=END_TONE_S, steps=SCRIPT)


def test_nothing_happens_before_the_first_frame():
    loop = take()
    assert loop.phase is Phase.IDLE
    assert loop.advance(at(0.0)) is None
    assert loop.press(at(0.0), TRIGGER) is Press.IGNORED
    assert loop.windows == ()


def test_the_first_cue_waits_for_start():
    loop = take()
    assert loop.start(at(10.0)) is Sound.CUE
    assert loop.phase is Phase.CUEING
    # Called twice -- a second valid frame must not re-speak the cue.
    assert loop.start(at(10.5)) is None


def test_a_press_during_the_cue_only_cuts_it_short():
    loop = take()
    loop.start(at(0.0))
    assert loop.press(at(0.4), TRIGGER) is Press.CUT_CUE
    assert loop.phase is Phase.WAITING
    assert loop.windows == (), "cutting the cue must not open a window"


def test_the_cue_gives_way_to_waiting_on_its_own_length():
    loop = take()
    loop.start(at(0.0))
    assert loop.advance(at(0.9)) is None
    assert loop.phase is Phase.CUEING
    assert loop.advance(at(1.0)) is None
    assert loop.phase is Phase.WAITING


def test_an_accepted_press_opens_the_window_at_its_own_time():
    loop = take()
    loop.start(at(0.0))
    loop.advance(at(1.0))
    assert loop.press(at(2.0), TRIGGER) is Press.ACCEPTED
    assert loop.phase is Phase.HOLDING
    assert loop.remaining_s(at(2.0)) == pytest.approx(4.0)
    loop.advance(at(6.0))
    assert loop.windows[0].start_ns == at(2.0)
    assert loop.windows[0].end_ns == at(6.0)


@pytest.mark.parametrize("source", [TRIGGER, KEYBOARD])
def test_every_press_after_the_accepted_one_is_swallowed(source):
    """The hard requirement: no tone, no window, and the caller is told nothing."""
    loop = take()
    loop.start(at(0.0))
    loop.advance(at(1.0))
    loop.press(at(2.0), source)

    for when in (2.1, 3.0, 5.9):
        assert loop.press(at(when), source) is Press.IGNORED
    assert loop.advance(at(6.0)) is Sound.END

    # Still swallowed while the end tone sounds, and the window already closed at 6.0.
    assert loop.phase is Phase.CLOSING
    assert loop.press(at(6.1), source) is Press.IGNORED
    assert [(w.start_ns, w.end_ns) for w in loop.windows] == [(at(2.0), at(6.0))]


def test_a_press_is_accepted_again_once_the_next_cue_has_been_spoken():
    loop = take()
    loop.start(at(0.0))
    loop.advance(at(1.0))
    loop.press(at(2.0), TRIGGER)
    loop.advance(at(6.0))
    assert loop.advance(at(6.5)) is Sound.CUE
    assert (loop.phase, loop.index, loop.label) == (
        Phase.CUEING,
        1,
        "left_arm_raise",
    )
    loop.advance(at(8.5))
    assert loop.phase is Phase.WAITING
    assert loop.press(at(9.0), KEYBOARD) is Press.ACCEPTED


def test_the_source_of_each_boundary_is_recorded():
    """A trigger is in the recording's controllers channel; a key press is nowhere."""
    loop = take()
    loop.start(at(0.0))
    loop.advance(at(1.0))
    loop.press(at(2.0), TRIGGER)
    loop.advance(at(6.0))
    loop.advance(at(6.5))
    loop.advance(at(8.5))
    loop.press(at(9.0), KEYBOARD)
    loop.advance(at(12.0))
    assert [window.source for window in loop.windows] == [TRIGGER, KEYBOARD]


def test_the_take_ends_on_the_last_window_not_on_a_tone():
    loop = take()
    loop.start(at(0.0))
    loop.advance(at(1.0))
    loop.press(at(2.0), TRIGGER)
    loop.advance(at(6.0))
    loop.advance(at(6.5))
    loop.advance(at(8.5))
    loop.press(at(9.0), TRIGGER)
    assert loop.advance(at(12.0)) is Sound.END
    assert loop.phase is Phase.DONE
    assert loop.advance(at(99.0)) is None
    assert len(loop.windows) == len(SCRIPT)


def test_still_windows_are_marked_from_the_script():
    loop = take()
    loop.start(at(0.0))
    loop.advance(at(1.0))
    loop.press(at(2.0), TRIGGER)
    loop.advance(at(6.0))
    assert loop.windows[0].is_still_window


def test_a_step_with_no_spoken_length_is_refused():
    with pytest.raises(ValueError, match="left_arm_raise"):
        Take(cue_seconds={"a_pose_still": 1.0}, end_tone_s=END_TONE_S, steps=SCRIPT)


def test_the_hold_countdown_is_this_pose_not_the_next():
    loop = take()
    loop.start(at(0.0))
    loop.advance(at(1.0))
    loop.press(at(2.0), TRIGGER)
    assert loop.remaining_s(at(4.0)) == pytest.approx(2.0)
    assert loop.elapsed_fraction(at(4.0)) == pytest.approx(0.5)
    loop.advance(at(6.0))
    assert loop.remaining_s(at(6.0)) is None
