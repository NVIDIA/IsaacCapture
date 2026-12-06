# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera-fixed tactile atlas and WASD movement controls for Isaac Sim."""

import math
import time

import numpy as np

from .layout import sensor_layout

# Palette and open-palm registration follow the existing Apache-2.0 glove demo.
_PALETTE = np.array(
    [
        (0.025, 0.10, 0.32),
        (0.02, 0.42, 0.95),
        (0.02, 0.95, 0.80),
        (1.0, 0.78, 0.12),
        (1.0, 0.13, 0.09),
    ]
)
_OUTLINE = np.array(
    [
        (0.09, 0.93),
        (0.08, 0.28),
        (0.10, 0.21),
        (0.18, 0.21),
        (0.20, 0.28),
        (0.21, 0.52),
        (0.23, 0.13),
        (0.25, 0.06),
        (0.32, 0.06),
        (0.35, 0.13),
        (0.36, 0.50),
        (0.37, 0.07),
        (0.40, 0.01),
        (0.47, 0.01),
        (0.49, 0.07),
        (0.50, 0.50),
        (0.52, 0.15),
        (0.54, 0.09),
        (0.61, 0.09),
        (0.64, 0.15),
        (0.65, 0.58),
        (0.84, 0.31),
        (0.91, 0.30),
        (0.96, 0.36),
        (0.94, 0.43),
        (0.73, 0.78),
        (0.67, 0.93),
    ]
)


def _channels(values, *, adc=False):
    result = np.asarray(values, dtype=float)
    if result.shape != (210,) or not np.isfinite(result).all():
        raise ValueError("Expected 210 finite tactile channels")
    if np.any(result < 0) or (adc and np.any(result > 4095)):
        raise ValueError("Tactile channels are outside their declared range")
    return result


def pressure_colors(values, maximum, *, logarithmic=False):
    """Return fixed-scale RGB colors without altering the pressure readings."""
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("maximum must be finite and positive")
    level = np.clip(np.asarray(values, dtype=float) / maximum, 0, 1)
    if logarithmic:
        # Match DGlove's fixed light-contact contrast without rescaling the data.
        level = np.log1p(99 * level) / np.log(100)
    stops = np.linspace(0, 1, len(_PALETTE))
    return np.stack([np.interp(level, stops, color) for color in _PALETTE.T], axis=-1)


class TactileRaster:
    """Draw a fixed open right palm without importing a GUI or MANO assets."""

    def __init__(self, size=384):
        if not isinstance(size, int) or size < 64:
            raise ValueError("size must be an integer >= 64")
        self.size = size
        yy, xx = np.mgrid[:size, :size] / (size - 1)
        inside = np.zeros((size, size), dtype=bool)
        border_distance = np.full((size, size), np.inf)
        for start, end in zip(_OUTLINE, np.roll(_OUTLINE, -1, axis=0)):
            dx, dy = end - start
            crossing = (start[1] > yy) != (end[1] > yy)
            if dy:
                inside ^= crossing & (xx < start[0] + dx * (yy - start[1]) / dy)
            t = np.clip(
                ((xx - start[0]) * dx + (yy - start[1]) * dy) / (dx * dx + dy * dy),
                0,
                1,
            )
            distance = np.hypot(xx - start[0] - t * dx, yy - start[1] - t * dy)
            border_distance = np.minimum(border_distance, distance)
        self._background = np.zeros((size, size, 4), dtype=np.uint8)
        self._background[:] = (13, 23, 36, 255)
        self._background[inside] = (27, 44, 58, 255)
        self._background[border_distance < 0.0028] = (104, 133, 154, 255)
        self._pads = []
        for site in sensor_layout():
            radius = min(site.width, site.height) * 0.22
            dx = np.maximum(np.abs(xx - site.x) - site.width / 2 + radius, 0)
            dy = np.maximum(np.abs(yy - site.y) - site.height / 2 + radius, 0)
            self._pads.append(
                (site.channel, np.flatnonzero(dx * dx + dy * dy <= radius * radius))
            )

    def render(self, values, maximum=80.0, *, signal_valid=True, logarithmic=False):
        readings = _channels(values)
        colors = np.rint(
            pressure_colors(readings, maximum, logarithmic=logarithmic) * 255
        ).astype(np.uint8)
        image = self._background.copy()
        pixels = image.reshape(-1, 4)
        for channel, indices in self._pads:
            pixels[indices, :3] = colors[channel] if signal_valid else (35, 48, 62)
        return image


def _input_name(value):
    # Carb adapters expose input names as either enums or strings.
    name = getattr(value, "name", value)
    return name.strip().rsplit(".", 1)[-1].upper() if isinstance(name, str) else ""


class MovementInput:
    """Combine keyboard and on-screen holds; clear on focus loss or shutdown."""

    def __init__(self, speed=0.12, *, bind_keyboard=True):
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("speed must be finite and positive")
        self.speed = speed
        self._keys = set()
        self._mouse_keys = set()
        self._reset_requested = False
        self._reset_key_down = False
        self._upright_requested = False
        self._upright_key_down = False
        self._input = self._keyboard = self._mouse = self._window = None
        self._keyboard_sub = self._mouse_sub = self._focus_sub = None
        if bind_keyboard:
            self.attach()

    def attach(self):
        if self._input is not None:
            return
        import carb.input
        import omni.appwindow

        self._window = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._window.get_keyboard()
        self._mouse = self._window.get_mouse()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard, self._on_keyboard
        )
        self._mouse_sub = self._input.subscribe_to_mouse_events(
            self._mouse, self._on_mouse
        )
        self._focus_sub = (
            self._window.get_window_focus_event_stream().create_subscription_to_pop(
                self._on_focus, name="isaaccapture.dayanglove.contact.focus"
            )
        )

    def _on_keyboard(self, event):
        name = _input_name(getattr(event, "input", None))
        kind = _input_name(getattr(event, "type", None))
        if name in ("W", "A", "S", "D"):
            if kind in ("KEY_PRESS", "KEY_REPEAT"):
                self._keys.add(name)
            elif kind == "KEY_RELEASE":
                self._keys.discard(name)
        elif name == "R":
            if kind == "KEY_PRESS":
                if not self._reset_key_down:
                    self.request_reset()
                self._reset_key_down = True
            elif kind == "KEY_RELEASE":
                self._reset_key_down = False
        elif name == "U":
            if kind == "KEY_PRESS":
                if not self._upright_key_down:
                    self.request_upright()
                self._upright_key_down = True
            elif kind == "KEY_RELEASE":
                self._upright_key_down = False
        return True

    def _on_mouse(self, event):
        # A release outside the original button must stop the hold as well.
        if _input_name(getattr(event, "type", None)) == "LEFT_BUTTON_UP":
            self._mouse_keys.clear()
        return True

    def _on_focus(self, _event):
        self.clear()

    def set_key(self, key, down, *, mouse=False):
        key = str(key).upper()
        if key not in ("W", "A", "S", "D"):
            raise ValueError("Movement key must be W, A, S, or D")
        keys = self._mouse_keys if mouse else self._keys
        keys.add(key) if down else keys.discard(key)

    @property
    def pressed(self):
        if self._window is not None and not self._window.is_focused():
            self.clear()
        return frozenset(self._keys | self._mouse_keys)

    def velocity(self):
        keys = self.pressed
        direction = np.array(
            [
                int("D" in keys) - int("A" in keys),
                0.0,
                int("W" in keys) - int("S" in keys),
            ]
        )
        length = np.linalg.norm(direction)
        return direction * (self.speed / max(length, 1.0))

    def request_reset(self):
        """Queue a reset for the simulation owner to apply between physics steps."""
        self._reset_requested = True

    def consume_reset_request(self):
        requested = self._reset_requested
        self._reset_requested = False
        return requested

    def request_upright(self):
        """Queue operator assistance for the simulation owner to validate and apply."""
        self._upright_requested = True

    def consume_upright_request(self):
        requested = self._upright_requested
        self._upright_requested = False
        return requested

    def clear(self):
        self._keys.clear()
        self._mouse_keys.clear()
        self._reset_requested = False
        self._reset_key_down = False
        self._upright_requested = False
        self._upright_key_down = False

    def close(self):
        self.clear()
        if self._input is not None:
            if self._keyboard_sub is not None:
                self._input.unsubscribe_to_keyboard_events(
                    self._keyboard, self._keyboard_sub
                )
            if self._mouse_sub is not None:
                self._input.unsubscribe_to_mouse_events(self._mouse, self._mouse_sub)
        self._keyboard_sub = self._mouse_sub = self._focus_sub = None
        self._input = self._keyboard = self._mouse = self._window = None


class ContactHud:
    """Viewport overlay: simulated kPa and incoming raw ADC remain distinct."""

    def __init__(
        self, movement=None, maximum_kpa=80.0, *, viewport_window=None, width=300
    ):
        if not math.isfinite(maximum_kpa) or maximum_kpa <= 0:
            raise ValueError("maximum_kpa must be finite and positive")
        import omni.ui as ui
        from omni.kit.viewport.utility import get_active_viewport_window

        viewport_window = viewport_window or get_active_viewport_window()
        if viewport_window is None:
            raise RuntimeError("ContactHud requires an active viewport")
        self._ui = ui
        self.movement = (
            movement if movement is not None else MovementInput(bind_keyboard=False)
        )
        self._owns_movement = movement is None
        self.maximum_kpa = maximum_kpa
        self._mode = "kPa"
        self._baseline = None
        self._baseline_requested_ns = None
        self._raster = TactileRaster()
        self._provider = ui.ByteImageProvider()
        # Omni UI rejects immutable bytes here; use its typed NumPy upload API.
        self._provider.set_data_array(
            self._raster.render(np.zeros(210)),
            [self._raster.size, self._raster.size],
        )
        self._frame = viewport_window.get_frame(
            f"isaaccapture.dayanglove.contact.{id(self)}"
        )
        self._buttons = {}
        self._mode_buttons = {}
        try:
            self._build_overlay(width)
            if self._owns_movement:
                self.movement.attach()
        except Exception:
            if self._owns_movement:
                self.movement.close()
            self._frame.clear()
            raise

    def _build_overlay(self, width):
        ui = self._ui
        with self._frame:
            with ui.ZStack():
                with ui.HStack():
                    ui.Spacer()
                    with ui.VStack(width=width + 24, spacing=4):
                        ui.Spacer(height=16)
                        with ui.ZStack(height=width + 312):
                            ui.Rectangle(
                                style={
                                    "background_color": 0xD91B140D,
                                    "border_radius": 12,
                                }
                            )
                            with ui.VStack(spacing=5):
                                ui.Spacer(height=8)
                                ui.Label(
                                    "RIGHT HAND  /  CONTACT",
                                    height=22,
                                    alignment=ui.Alignment.CENTER,
                                    style={"font_size": 17, "color": 0xFFF5E6D2},
                                )
                                with ui.HStack(height=25):
                                    ui.Spacer(width=10)
                                    for mode, label in (
                                        ("kPa", "Simulated kPa"),
                                        ("ADC", "Glove ADC"),
                                        ("ADC Δ", "Delta ADC"),
                                    ):
                                        self._mode_buttons[mode] = ui.Button(
                                            label,
                                            clicked_fn=lambda mode=mode: self._set_mode(
                                                mode
                                            ),
                                            style=self._button_style(
                                                mode == self._mode
                                            ),
                                        )
                                    ui.Spacer(width=10)
                                ui.Button(
                                    "Set ADC baseline (unloaded hand)",
                                    height=25,
                                    clicked_fn=self.request_baseline,
                                    tooltip="Release physical contact, then capture a baseline from the next valid ADC frame.",
                                )
                                self._baseline_label = ui.Label(
                                    "Unload hand, then set baseline for delta ADC",
                                    height=18,
                                    alignment=ui.Alignment.CENTER,
                                    style={"font_size": 11, "color": 0xFFBDA592},
                                )
                                self._unit_label = ui.Label(
                                    "Simulated normal contact pressure (kPa)",
                                    height=20,
                                    alignment=ui.Alignment.CENTER,
                                )
                                with ui.HStack(height=width):
                                    ui.Spacer()
                                    ui.ImageWithProvider(
                                        self._provider, width=width, height=width
                                    )
                                    ui.Spacer()
                                with ui.HStack(height=10):
                                    ui.Spacer(width=14)
                                    for color in _PALETTE:
                                        ui.Rectangle(
                                            style={
                                                "background_color": self._color(color)
                                            }
                                        )
                                    ui.Spacer(width=14)
                                self._scale_label = ui.Label(
                                    f"0                         {self.maximum_kpa:g} kPa",
                                    height=18,
                                    alignment=ui.Alignment.CENTER,
                                )
                                self._pressure_label = ui.Label(
                                    "Peak 0.00 kPa",
                                    height=20,
                                    alignment=ui.Alignment.CENTER,
                                )
                                self._adc_label = ui.Label(
                                    "Incoming ADC: waiting",
                                    height=18,
                                    alignment=ui.Alignment.CENTER,
                                    style={"color": 0xFFBDA592, "font_size": 12},
                                )
                                self._status_label = ui.Label(
                                    "Waiting for right glove",
                                    height=32,
                                    word_wrap=True,
                                    alignment=ui.Alignment.CENTER,
                                    style={"color": 0xFF7DDDEB, "font_size": 12},
                                )
                                ui.Label(
                                    "196 physical sites / 210 transmitted channels",
                                    height=18,
                                    alignment=ui.Alignment.CENTER,
                                    style={"color": 0xFFAD9680, "font_size": 10},
                                )
                                ui.Spacer(height=5)
                        ui.Spacer()
                    ui.Spacer(width=16)
                with ui.VStack():
                    ui.Spacer()
                    with ui.HStack(height=274):
                        ui.Spacer(width=64)
                        with ui.VStack(width=180, spacing=6):
                            ui.Label(
                                "MOVE HAND",
                                height=20,
                                alignment=ui.Alignment.CENTER,
                                style={"color": 0xFFE5D8C5, "font_size": 13},
                            )
                            with ui.HStack(height=48, spacing=6):
                                ui.Spacer(width=54)
                                self._key_button("W", "+Z")
                                ui.Spacer(width=54)
                            with ui.HStack(height=48, spacing=6):
                                self._key_button("A", "-X")
                                self._key_button("S", "-Z")
                                self._key_button("D", "+X")
                            ui.Button(
                                "R  Reset scene",
                                height=30,
                                clicked_fn=self.movement.request_reset,
                                style=self._button_style(False),
                            )
                            ui.Button(
                                "U  Upright bottle",
                                height=30,
                                clicked_fn=self.movement.request_upright,
                                tooltip="Request assisted upright rotation while the hand contacts the bottle.",
                                style=self._button_style(False),
                            )
                            self._upright_status_label = ui.Label(
                                "U: contact required",
                                height=32,
                                word_wrap=True,
                                alignment=ui.Alignment.CENTER,
                                style={"font_size": 11, "color": 0xFFBDA592},
                            )
                            ui.Spacer(height=8)
                        ui.Spacer()

    @staticmethod
    def _color(rgb):
        red, green, blue = np.rint(np.asarray(rgb) * 255).astype(int)
        return int(red | (green << 8) | (blue << 16) | (255 << 24))

    @property
    def mode(self):
        return self._mode

    def set_upright_status(self, text):
        """Display assistance progress independently of glove and pressure status."""
        self._upright_status_label.text = str(text)

    def _set_mode(self, mode):
        if mode not in ("kPa", "ADC", "ADC Δ"):
            raise ValueError("Display mode must be kPa, ADC, or ADC Δ")
        self._mode = mode

    def request_baseline(self):
        """Explicitly capture the next fresh ADC frame after unloading the glove."""
        self._baseline_requested_ns = time.monotonic_ns()

    def clear_baseline(self):
        """Invalidate the manual baseline when the glove or sender session changes."""
        self._baseline = None
        self._baseline_requested_ns = None

    def _key_button(self, key, axis):
        ui = self._ui
        self._buttons[key] = ui.Button(
            f"{key}\n{axis}",
            width=48,
            height=48,
            mouse_pressed_fn=lambda _x, _y, button, _modifiers, key=key: (
                self.movement.set_key(key, True, mouse=True) if button == 0 else None
            ),
            mouse_released_fn=lambda _x, _y, button, _modifiers, key=key: (
                self.movement.set_key(key, False, mouse=True) if button == 0 else None
            ),
            style=self._button_style(False),
        )

    @staticmethod
    def _button_style(active):
        return {
            "Button": {
                "background_color": 0xE096BC21 if active else 0x803A2B1C,
                "border_radius": 8,
                "border_width": 1,
                "border_color": 0xFFB6E767 if active else 0x907A6650,
            },
            "Button.Label": {
                "color": 0xFFFCFFF5 if active else 0xFFE5D8C5,
                "font_size": 14,
            },
        }

    def update(
        self,
        pressure_kpa,
        raw_adc=None,
        status="",
        *,
        signal_valid=True,
        received_ns=None,
    ):
        pressure = _channels(pressure_kpa)
        raw = None if raw_adc is None else _channels(raw_adc, adc=True)
        # An expired stream clears both the displayed force and raw measurements.
        if not signal_valid:
            pressure = np.zeros(210)
            raw = None
        if (
            self._baseline_requested_ns is not None
            and raw is not None
            and received_ns is not None
            and received_ns > self._baseline_requested_ns
        ):
            self._baseline = raw.copy()
            self._baseline_requested_ns = None
            self._mode = "ADC Δ"
        use_adc = self._mode == "ADC"
        use_delta = self._mode == "ADC Δ"
        delta_ready = raw is not None and self._baseline is not None
        if use_delta:
            values = (
                np.maximum(raw - self._baseline, 0) if delta_ready else np.zeros(210)
            )
            maximum = 300.0
        elif use_adc:
            values = np.zeros(210) if raw is None else raw
            maximum = 4095.0
        else:
            values = pressure
            maximum = self.maximum_kpa
        image = self._raster.render(
            values,
            maximum,
            signal_valid=signal_valid
            and (delta_ready if use_delta else raw is not None if use_adc else True),
            logarithmic=use_adc or use_delta,
        )
        self._provider.set_data_array(image, [self._raster.size, self._raster.size])
        self._unit_label.text = (
            "Glove change from manual baseline (delta ADC)"
            if use_delta
            else "Incoming raw glove channels (ADC)"
            if use_adc
            else "Simulated normal contact pressure (kPa)"
        )
        suffix = "delta ADC" if use_delta else "ADC" if use_adc else "kPa"
        self._scale_label.text = f"0                         {maximum:g} {suffix}"
        if use_adc or use_delta:
            self._scale_label.text += " | fixed log colors"
        self._baseline_label.text = (
            "Waiting for valid unloaded ADC frame"
            if self._baseline_requested_ns is not None
            else f"delta ADC peak {np.max(values):.0f} | baseline set"
            if use_delta and delta_ready
            else "Unload hand, then set baseline for delta ADC"
            if self._baseline is None
            else "Manual ADC baseline set"
        )
        for mode, button in self._mode_buttons.items():
            button.style = self._button_style(mode == self._mode)
        physical = [site.channel for site in sensor_layout()]
        peak = float(np.max(pressure[physical]))
        self._pressure_label.text = f"Simulated peak {peak:.2f} kPa"
        self._adc_label.text = (
            "Incoming ADC: waiting"
            if raw is None
            else f"Incoming ADC: peak {np.max(raw):.0f} / 4095"
        )
        self._status_label.text = status or (
            "Right glove active"
            if signal_valid
            else "Right glove stale — pressures cleared"
        )
        for key, button in self._buttons.items():
            button.style = self._button_style(key in self.movement.pressed)

    def close(self):
        self._frame.clear()
        self.movement.clear()
        if self._owns_movement:
            self.movement.close()
        self._buttons.clear()
        self._provider = None
