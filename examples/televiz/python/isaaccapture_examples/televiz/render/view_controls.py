# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The operator's live changes to the view, as the camera package has
them: the lock mode, mono or stereo, the picture's size and height, the gap
between the two eyes' planes, and back to the config's values. One is this
example's own: the stabilization, off and on again.

They arrive as actions and axes (pipeline/actions.py), whoever posts them,
and nothing is written back to the config. What a change does to a size, a
height or a gap is the camera package's own code, and so is the panel that shows
it in the headset.

Used on the frame loop's thread only.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from typing import Callable, Optional

from .. import cameras
from ..pipeline.actions import ACTIONS, AXES, Action, ActionStream, Axis, AxisValues
from ..pipeline.config import LOCK_MODES, ControlsConfig, PlacementConfig
from .placement import CameraPlacement
from .recenter import RecenterSource
from .viewpoint import request_recenter

log = logging.getLogger("isaaccapture.televiz.render.view_controls")

#: How often a stick held off centre is logged, in seconds.
_LOG_EVERY_S = 0.25
#: The longest time one step of a held stick counts for: a frame loop that
#: stood still must not turn into one large change.
_LONGEST_STEP_S = 0.1
#: How often a message that stays up is shown again. The panel takes a
#: message down by itself after its hold, which is longer than this.
_SHOW_AGAIN_S = 1.0
#: How far a reading of the eyes' distance must move to be taken, as in
#: the camera package: each frame's would flicker a gap that sits at its limit.
_IPD_STEP_MM = 0.1


def camera_package_controls():
    """The camera package's controls, or None where they cannot be loaded: its
    panel draws with Pillow, which comes with isaaccapture's cloudxr extra."""
    try:
        controls = cameras.controls()
    except ImportError as exc:
        log.warning("the controls of the camera package cannot be loaded: %s", exc)
        return None
    return controls


class _Target:
    """What the camera package's stick control changes: the placement's tuning."""

    name = "picture"

    def __init__(self, placement: CameraPlacement) -> None:
        self._placement = placement

    @property
    def placement_config(self):
        return self._placement.config

    @placement_config.setter
    def placement_config(self, config) -> None:
        self._placement.retune(config)


class ViewControls:
    """Applies the actions and axes to one picture's placement and layer."""

    def __init__(
        self,
        settings: PlacementConfig,
        controls: Optional[ControlsConfig] = None,
        *,
        stereo: bool = False,  # the picture has an image for each eye
        actions: Optional[ActionStream] = None,  # None: the process-wide stream
        axes: AxisValues = AXES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._config = controls or ControlsConfig()
        self._stereo = bool(stereo)
        self._events = (ACTIONS if actions is None else actions).reader()
        self._axes = axes
        self._clock = clock
        self._then: Optional[float] = None
        self._camera_package = camera_package_controls()
        self._tuning = None  # the camera package's ControlsConfig: rates and limits
        if self._camera_package is not None:
            self._tuning = self._camera_package.ControlsConfig(
                deadzone=self._config.deadzone,
                size_rate_m_per_s=self._config.size_rate_m_per_s,
                offset_rate_m_per_s=self._config.offset_rate_m_per_s,
                plane_distance_rate_cm_per_s=self._config.plane_distance_rate_cm_per_s,
            )
        self._first_tuning = None  # the placement's, as the config gave it
        self._mono = False
        self._gap_cm = float(settings.stereo_plane_distance_cm)
        self._gap_layer = None  # the layer the gap was handed to
        self._gap_applied: Optional[float] = None  # what that layer has, in cm
        self._ipd_mm: Optional[float] = None
        self._gap_held_said = False
        self._hud = None
        self._hud_failed = False
        self._standing: Optional[str] = None  # the message that stays up
        self._stood_at: Optional[float] = None  # when it was last shown
        self._logged: dict = {}
        #: The last change, in words.
        self.last_event = ""

    @property
    def mono(self) -> bool:
        """Both eyes are to be shown the left image."""
        return self._mono

    @property
    def wants_hud(self) -> bool:
        return (
            self._config.hud
            and self._camera_package is not None
            and not self._hud_failed
        )

    def attach_hud(self, session) -> None:
        """Make the panel that shows a change in the headset, in place of
        any earlier one. It adds a layer, so not inside a frame, and after
        the picture's layer, which a layer added later is drawn over."""
        old, self._hud = self._hud, None
        try:
            if old is not None:
                old.remove(session)
            self._hud = self._camera_package.make_hud(session, True)
        except Exception as exc:  # noqa: BLE001 - the view runs without it
            log.warning("no readout in the headset: %s", exc)
        self._stood_at = None  # a message that stays up goes on the new panel

    def keep_saying(self, message: Optional[str]) -> None:
        """Keep ``message`` on the panel until None takes it down. It is
        logged once."""
        if message == self._standing:
            return
        self._standing, self._stood_at = message, None
        if message is None:
            self._on_panel(lambda hud: hud.hide())
        else:
            self.last_event = message
            log.info("view: %s", message)

    def new_layer(self) -> None:
        """The picture's layer was built anew, so it has no gap yet. The
        stage says so: a new layer can come back as the same Python object
        as the one it replaces."""
        self._gap_layer = self._gap_applied = None

    def placed_for(self, tuning) -> None:
        """The placement was sized anew, for a camera model: ``tuning`` is
        what a reset now goes back to, and the sticks' limits make room for
        it."""
        self._first_tuning = tuning
        if self._tuning is None:
            return
        low, high = self._camera_package.ControlsConfig().size_range_m
        width = tuning.size_meters[0]
        low_y, high_y = self._camera_package.ControlsConfig().offset_y_range_m
        self._tuning = dataclasses.replace(
            self._tuning,
            size_range_m=(min(low, width), max(high, width)),
            offset_y_range_m=(
                min(low_y, tuning.offset_y),
                max(high_y, tuning.offset_y),
            ),
        )

    def step(
        self,
        placement: Optional[CameraPlacement],
        layer,
        *,
        ipd_mm: Optional[float] = None,
        head_pose=None,
    ) -> None:
        """Once per frame, before it: apply what was pressed and where the
        sticks stand. ``placement`` and ``layer`` are None until the first
        image has been placed."""
        now = self._clock()
        dt = 0.0 if self._then is None else max(0.0, now - self._then)
        self._then = now
        held = min(dt, _LONGEST_STEP_S)
        if ipd_mm is not None and (
            self._ipd_mm is None or abs(ipd_mm - self._ipd_mm) > _IPD_STEP_MM
        ):
            self._ipd_mm = ipd_mm
        events = self._events.poll()
        if placement is None:
            # Presses made before there is a picture are dropped.
            self._apply_gap(layer)  # the first image is sent with its gap
        else:
            self._act(events, placement)
            self._resize(placement, held)
            self._widen(held)
            self._apply_gap(layer)
        if head_pose is not None:  # the panel is placed by it
            self._stand(now)
        self._on_panel(lambda hud: hud.step(dt, head_pose))

    def _act(self, events, placement: CameraPlacement) -> None:
        """Apply what was pressed since the last frame."""
        if self._first_tuning is None:
            self._first_tuning = placement.config
        for event in events:
            if event.action is Action.LOCK_MODE:
                self._next_lock_mode(placement)
            elif event.action is Action.MONO_STEREO:
                self._toggle_mono()
            elif event.action is Action.RESET:
                self._reset(placement)
            elif event.action is Action.STABILIZATION:
                self._stabilize(placement, not placement.stabilized)
                state = "on" if placement.stabilized else "off"
                self._say(f"stabilization: {state}")
            elif event.action is Action.RECENTER:
                # Tracking starts over with it (stages/pose_cuvslam.py).
                self._say("recenter: keep the camera still")

    # -- the actions ---------------------------------------------------------

    def _next_lock_mode(self, placement: CameraPlacement) -> None:
        index = LOCK_MODES.index(placement.lock_mode)
        placement.set_lock_mode(LOCK_MODES[(index + 1) % len(LOCK_MODES)])
        self._say(f"lock mode: {placement.lock_mode}")

    def _toggle_mono(self) -> None:
        if not self._stereo:
            self._say("mono/stereo: the picture has one image")
            return
        self._mono = not self._mono
        self._say("eyes: mono" if self._mono else "eyes: stereo")

    def _reset(self, placement: CameraPlacement) -> None:
        self._mono = False
        self._gap_cm = float(self._settings.stereo_plane_distance_cm)
        placement.retune(self._first_tuning)
        placement.set_lock_mode(self._settings.lock_mode)  # and seats it anew
        self._stabilize(placement, True)
        self._say("reset to the config's values")

    def _stabilize(self, placement: CameraPlacement, on: bool) -> None:
        """Switch the stabilization. Back on, the view is recentered: the
        camera may have turned away while the picture did not follow it."""
        if on == placement.stabilized:
            return
        placement.set_stabilized(on)
        if on:
            request_recenter(RecenterSource.STABILIZATION)

    # -- the axes ------------------------------------------------------------

    def _resize(self, placement: CameraPlacement, dt: float) -> None:
        across, up = self._axes.get(Axis.SIZE), self._axes.get(Axis.HEIGHT)
        if self._tuning is None or (across == 0.0 and up == 0.0):
            return
        changed = self._camera_package.shapes.for_shape("quad").adjust(
            _Target(placement), self._tuning, None, across, up, dt
        )
        if changed:
            self._say("   ".join(changed), held="resize")

    def _widen(self, dt: float) -> None:
        pushed = self._axes.get(Axis.STEREO_GAP)
        if self._tuning is None or pushed == 0.0 or not self._stereo or self._mono:
            return
        stereo = self._camera_package.stereo
        limits = (
            self._tuning.plane_distance_min_cm,
            self._tuning.plane_distance_max_cm,
        )
        gap = self._gap_cm + pushed * self._tuning.plane_distance_rate_cm_per_s * dt
        gap = stereo.clamp_gap_cm(gap, self._ipd_mm or stereo.DEFAULT_IPD_MM, limits)
        stepped = stereo.step(gap) != stereo.step(self._gap_cm)
        self._gap_cm = gap
        if stepped:
            self._say(f"stereo planes: {stereo.step(gap):.1f} cm", held="gap")

    def _apply_gap(self, layer) -> None:
        """Hand a stereo layer the gap it is to show: none while mono, and
        never more than the eyes can take. A layer of one image has no
        second plane to move."""
        if not self._stereo or layer is None:
            return
        if layer is not self._gap_layer:  # a new layer starts without a gap
            self._gap_layer, self._gap_applied = layer, None
        # No gap without the camera package's bound on it: one wider than the eyes
        # are apart would have them diverge.
        gap = 0.0
        if self._tuning is not None:
            stereo = self._camera_package.stereo
            limits = (
                self._tuning.plane_distance_min_cm,
                self._tuning.plane_distance_max_cm,
            )
            ipd_mm = self._ipd_mm or stereo.DEFAULT_IPD_MM
            held = stereo.clamp_gap_cm(self._gap_cm, ipd_mm, limits)
            if abs(held - self._gap_cm) > 1e-6 and not self._gap_held_said:
                self._gap_held_said = True
                log.info(
                    "view: the gap between the eyes' planes is held at %.1f cm "
                    "of the %.1f cm asked for, which eyes %.0f mm apart cannot "
                    "take",
                    held,
                    self._gap_cm,
                    ipd_mm,
                )
            if self._ipd_mm is not None:
                # Kept, or eyes read farther apart later would widen the
                # gap with no one asking.
                self._gap_cm = held
            if not self._mono:
                gap = stereo.step(held)
        if gap == self._gap_applied:
            return
        setter = getattr(layer, "set_stereo_baseline_mm", None)
        if setter is None:
            if gap != 0.0 and self._gap_applied is None:
                log.warning(
                    "this isaaccapture has no Layer.set_stereo_baseline_mm: the "
                    "gap between the eyes' planes stays 0"
                )
        else:
            setter(gap * 10.0)
        self._gap_applied = gap

    # -- saying what changed -------------------------------------------------

    def _say(self, message: str, held: Optional[str] = None) -> None:
        """To the log and to the panel in the headset. ``held`` names a
        stick whose changes are logged at intervals; the panel shows each."""
        self.last_event = message
        now = self._clock()
        if held is None or now - self._logged.get(held, -1e9) >= _LOG_EVERY_S:
            if held is not None:
                self._logged[held] = now
            log.info("view: %s", message)
        self._on_panel(
            lambda hud: hud.show(self._camera_package.split_message(message))
        )

    def _stand(self, now: float) -> None:
        """Show the message that stays up, again before the panel hides it."""
        if self._standing is None or self._hud is None:
            return
        if self._stood_at is not None and now - self._stood_at < _SHOW_AGAIN_S:
            return
        self._stood_at = now
        lines = self._camera_package.split_message(self._standing)
        self._on_panel(lambda hud: hud.show(lines))

    def _on_panel(self, use) -> None:
        """Run ``use`` on the panel, if there is one. A panel that fails is
        given up: the view runs without it."""
        if self._hud is None:
            return
        try:
            use(self._hud)
        except Exception as exc:  # noqa: BLE001 - the view runs without it
            log.warning("the readout in the headset failed and is off: %s", exc)
            failed, self._hud, self._hud_failed = self._hud, None, True
            try:  # not left on display with its last message
                failed.hide()
            except Exception:  # noqa: BLE001 - the layer may be what failed
                pass
