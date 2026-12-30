# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator actions: the fixed set the app responds to, and the one
stream every input path posts them to.

An action is a named operator command. The set is the same on every rig;
what differs is the binding, the controller input a config assigns to an
action (the ``bindings`` section).

Each input path turns its raw input into an action event and posts it
here: the controllers through the bindings (render/controller_actions.py),
and the space key of the run terminal (app.py) and of the desktop window
(render/window_view.py). A consumer never looks at buttons; it reads the
events posted since it last looked. A stick held off centre is no event:
it sets an axis, which a consumer reads every frame.

Automatic triggers are not operator actions and do not come through here
(render/recenter.py).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List


class Action(str, Enum):
    """Every operator action. The values are the names used in a config's
    ``bindings`` section and in the log."""

    #: Put the view back in front of the operator.
    RECENTER = "recenter"
    #: Change how the picture follows the operator, to the next lock mode.
    LOCK_MODE = "lock_mode"
    #: Show both eyes the left image, or each eye its own again.
    MONO_STEREO = "mono_stereo"
    #: Put the view back to the config's: lock mode, size, height, gap
    #: and stereo, with the stabilization on.
    RESET = "reset"
    #: Stop the picture turning with the camera, or let it again.
    STABILIZATION = "stabilization"


class Axis(str, Enum):
    """Every setting a stick changes for as long as it is held off centre.
    The values are the names used in a config's ``bindings`` section."""

    #: The picture's size (placement.size).
    SIZE = "size"
    #: Its height (placement.offset_y).
    HEIGHT = "height"
    #: The gap between the two eyes' planes, which sets how far away the
    #: scene reads (placement.stereo_plane_distance_cm).
    STEREO_GAP = "stereo_gap"


#: Who posted an action. The values are render/recenter.py's source labels,
#: so an operator's recenter is counted there under its own name.
SOURCE_CONTROLLER = "chord"
SOURCE_TTY_KEY = "tty-key"
SOURCE_WINDOW_KEY = "window-key"


@dataclass(frozen=True)
class ActionEvent:
    action: Action
    source: str


class ActionStream:
    """The stream of action events. Any thread may post: posting is one
    ``deque.append`` and takes no lock. It keeps the newest ``keep``
    events.

    Each consumer takes its own :meth:`reader`, which sees every event
    posted after it was created, once and in order.
    """

    def __init__(self, keep: int = 64) -> None:
        self._events: deque = deque(maxlen=keep)

    def post(self, action: Action, source: str) -> None:
        self._events.append(ActionEvent(Action(action), source))

    def reader(self) -> "ActionReader":
        return ActionReader(self._events)


class ActionReader:
    """One consumer's place in an :class:`ActionStream`."""

    def __init__(self, events: deque) -> None:
        self._events = events
        # Start at the end: a new consumer never acts on an event posted
        # before it existed.
        self._last = events[-1] if events else None

    def poll(self) -> List[ActionEvent]:
        """The events posted since the last poll, oldest first. A reader that
        fell more than the stream's ``keep`` behind gets the kept ones."""
        events = tuple(self._events)  # one C call: a consistent snapshot
        if not events or events[-1] is self._last:
            return []
        start = 0
        for i in range(len(events) - 1, -1, -1):
            if events[i] is self._last:  # identity: equal events are distinct
                start = i + 1
                break
        self._last = events[-1]
        return list(events[start:])


#: The process-wide stream, for input paths that hold no reference to a
#: consumer.
ACTIONS = ActionStream()


#: An axis nobody has set for this long is at rest: an input path that
#: stops, with its stick still pushed, must not go on changing a setting.
AXIS_GOES_STALE_S = 0.25


class AxisValues:
    """Where each axis stands, from -1 to 1, with 0 at rest. An input path
    sets it once per frame and the view stage reads it once per frame."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._values = dict.fromkeys(Axis, (0.0, 0.0))  # value, when it was set

    def set(self, axis: Axis, value: float) -> None:
        pushed = min(1.0, max(-1.0, float(value)))
        self._values[Axis(axis)] = (pushed, self._clock())

    def get(self, axis: Axis) -> float:
        value, since = self._values[Axis(axis)]
        return value if self._clock() - since <= AXIS_GOES_STALE_S else 0.0


AXES = AxisValues()


# -- controller inputs a binding can name --------------------------------------

#: name -> (hand, ControllerInputState field). Buttons are clicks; squeeze
#: and trigger are analog and count as held past
#: render/controller_actions.py's threshold.
#:
#: The face buttons are named by their OpenXR role, not by the letter
#: printed on them: primary is A (right) and X (left) on most controllers,
#: and the letters are swapped on some. The right controller's menu button
#: is not offered: runtimes keep it for themselves.
CONTROLLER_INPUTS = {
    "left_squeeze": ("left", "squeeze_value"),
    "right_squeeze": ("right", "squeeze_value"),
    "left_trigger": ("left", "trigger_value"),
    "right_trigger": ("right", "trigger_value"),
    "left_primary": ("left", "primary_click"),
    "left_secondary": ("left", "secondary_click"),
    "right_primary": ("right", "primary_click"),
    "right_secondary": ("right", "secondary_click"),
    "left_menu": ("left", "menu_click"),
    "left_thumbstick": ("left", "thumbstick_click"),
    "right_thumbstick": ("right", "thumbstick_click"),
}

#: name -> (hand, ControllerInputState field), for an axis.
CONTROLLER_AXES = {
    "left_thumbstick_x": ("left", "thumbstick_x"),
    "left_thumbstick_y": ("left", "thumbstick_y"),
    "right_thumbstick_x": ("right", "thumbstick_x"),
    "right_thumbstick_y": ("right", "thumbstick_y"),
}

#: A binding's value that leaves its action or axis without a controller
#: input, and the hold's that asks for none.
UNBOUND = "none"
