# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""XR controller input: turns button presses into operator actions.

A deviceio ControllerTracker shares the display's OpenXR session, so no
second session is opened. ``update()`` runs once per XR frame on the view
stage's frame loop; the Viewpoint calls it.

Which input triggers which action is the config's ``bindings`` section.
Left out, nothing is bound and this module posts nothing. An action fires
on the press of its button, the frame it goes from up to down, while the
hold input is held, so a stray press does nothing. What leaves this module
is an action event on the action stream (pipeline/actions.py).

Without deviceio, without controllers, or on a runtime that lacks the
extensions, no action is posted and the app runs as it does without
controllers. The session must be created with
``required_extensions_for_controllers()`` already set.
"""

from __future__ import annotations

import logging

from ..pipeline.actions import (
    ACTIONS,
    CONTROLLER_INPUTS,
    SOURCE_CONTROLLER,
    UNBOUND,
    Action,
    ActionStream,
)
from ..pipeline.config import BindingsConfig

log = logging.getLogger("isaaccapture.televiz.render.controller_actions")

# Thresholds for the analog inputs (squeeze, trigger): down past the gate,
# up again only below the release. Without the gap, a squeeze resting near
# one threshold reads as a stream of presses. 0.5 is a firm but not full
# grip; at 0.7 a normal squeeze on some controllers reads as not held.
SQUEEZE_GATE_THRESHOLD = 0.5
SQUEEZE_RELEASE_THRESHOLD = 0.4


def required_extensions_for_controllers():
    """OpenXR extensions the display session must be created with. Empty
    when deviceio is unavailable; the app then runs without controllers."""
    try:
        import isaaccapture.deviceio as deviceio

        return deviceio.DeviceIOSession.get_required_extensions(
            [deviceio.ControllerTracker()]
        )
    except Exception as exc:  # noqa: BLE001 — soft degrade by contract
        log.info("controller input unavailable (%s); running without", exc)
        return []


class ControllerActions:
    """Posts an action event for every bound button pressed while the hold
    input is held. Construction raises on failure, and the app then runs
    without controller input."""

    def __init__(
        self, viz_session, bindings: BindingsConfig, stream: ActionStream = ACTIONS
    ) -> None:
        import isaaccapture.deviceio as deviceio

        self._tracker = deviceio.ControllerTracker()
        handles = deviceio.OpenXRSessionHandles(*viz_session.get_oxr_handles())
        self._session = deviceio.DeviceIOSession.run([self._tracker], handles)
        self._stream = stream
        self._hold = bindings.hold
        #: action -> the input it is bound to (unbound actions left out).
        self._buttons = {
            action: getattr(bindings, action.value)
            for action in Action
            if getattr(bindings, action.value) != UNBOUND
        }
        self._down = dict.fromkeys(self._buttons, False)
        self._analog_down: dict = {}  # analog input name -> down (the hysteresis memory)
        self._warned = False
        self._seen_controller = False
        if self._buttons:
            log.info(
                "controller input: shared-session tracker attached (hold %s, then %s)",
                self._hold,
                ", ".join(
                    f"{button} = {action.value}"
                    for action, button in self._buttons.items()
                ),
            )
        else:
            log.info(
                "controller input: shared-session tracker attached; the config binds "
                "no controller action, so controller buttons do nothing in televiz"
            )

    # -- per-frame, on the view stage's frame loop ----------------------------

    def update(self) -> None:
        """Sync the controllers, then post the actions pressed this frame.
        Never raises: a tracker error must not end the frame loop."""
        try:
            self._session.update()
            inputs = {
                "left": self._inputs(self._tracker.get_left_controller(self._session)),
                "right": self._inputs(
                    self._tracker.get_right_controller(self._session)
                ),
            }
            hold = self._held(inputs, self._hold)
            down = {
                action: self._held(inputs, button)
                for action, button in self._buttons.items()
            }
        except Exception:  # noqa: BLE001
            if not self._warned:
                self._warned = True
                log.exception("controller input: update failed (disabled until fixed)")
            # Nothing was read, so nothing changed: a button still down
            # when updates resume is not a new press.
            return
        # Enough to trace a "buttons do nothing" report from the log: the
        # first controller sighting and every fired action at INFO, every
        # button edge at DEBUG.
        if not self._seen_controller and any(v is not None for v in inputs.values()):
            self._seen_controller = True
            log.info(
                "controller input: first controller data (left=%s right=%s)",
                inputs["left"] is not None,
                inputs["right"] is not None,
            )
        for action, is_down in down.items():
            if is_down == self._down[action]:
                continue
            self._down[action] = is_down
            fires = is_down and hold  # a press, while the hold input is held
            log.log(
                logging.INFO if fires else logging.DEBUG,
                "controller input: %s %s%s",
                self._buttons[action],
                "pressed" if is_down else "released",
                f" while holding {self._hold} = {action.value}" if fires else "",
            )
            if fires:
                self._stream.post(action, SOURCE_CONTROLLER)

    def _held(self, inputs_by_hand: dict, name: str) -> bool:
        """Is the controller input ``name`` down right now? False while its
        controller is inactive."""
        hand, field = CONTROLLER_INPUTS[name]
        inputs = inputs_by_hand[hand]
        if inputs is None:
            self._analog_down.pop(name, None)
            return False
        value = getattr(inputs, field)
        if not field.endswith("_value"):
            return bool(value)
        was_down = self._analog_down.get(name, False)
        down = float(value) > (
            SQUEEZE_RELEASE_THRESHOLD if was_down else SQUEEZE_GATE_THRESHOLD
        )
        self._analog_down[name] = down
        return down

    @staticmethod
    def _inputs(snapshot):
        """A controller's input state, or None while it is inactive.

        The tracker returns the ControllerSnapshot itself, or None. A
        snapshot without ``inputs`` raises, and update() reports it once,
        so a change in the binding's shape cannot go unnoticed."""
        return None if snapshot is None else snapshot.inputs

    def close(self) -> None:
        try:
            self._session.close()
        except Exception:  # noqa: BLE001 — teardown must not raise
            log.debug("controller input: close failed", exc_info=True)
