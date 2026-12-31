# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from enum import Enum
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from dayanglove.hand_interaction.hud import (
    ContactHud,
    MovementInput,
    TactileRaster,
    pressure_colors,
)
from dayanglove.hand_interaction.layout import NO_SENSOR_CHANNELS, sensor_layout


@pytest.mark.parametrize(
    "key,expected",
    [("W", [0, 0, 1]), ("S", [0, 0, -1]), ("A", [-1, 0, 0]), ("D", [1, 0, 0])],
)
def test_movement_axes_match_display_labels(key, expected):
    movement = MovementInput(speed=0.08, bind_keyboard=False)
    movement.set_key(key, True)
    np.testing.assert_allclose(movement.velocity(), np.asarray(expected) * 0.08)
    movement.set_key(key, False)
    np.testing.assert_array_equal(movement.velocity(), 0)


def test_diagonal_speed_and_opposite_keys_do_not_accumulate_motion():
    movement = MovementInput(speed=0.12, bind_keyboard=False)
    for key in ("W", "D"):
        movement.set_key(key, True)
    np.testing.assert_allclose(
        movement.velocity(), np.array([1, 0, 1]) * 0.12 / np.sqrt(2)
    )
    for key in ("S", "A"):
        movement.set_key(key, True)
    np.testing.assert_array_equal(movement.velocity(), 0)
    movement.close()
    assert not movement.pressed


def test_keyboard_and_mouse_holds_are_independent_and_global_release_clears_mouse():
    movement = MovementInput(bind_keyboard=False)
    movement.set_key("W", True)
    movement.set_key("W", True, mouse=True)
    movement.set_key("W", False)
    assert movement.pressed == {"W"}
    movement.set_key("D", True)
    movement._on_mouse(SimpleNamespace(type=SimpleNamespace(name="LEFT_BUTTON_UP")))
    assert movement.pressed == {"D"}
    movement._on_focus(None)
    assert not movement.pressed


def test_focus_loss_stops_motion_without_waiting_for_a_key_release():
    movement = MovementInput(bind_keyboard=False)
    movement._window = SimpleNamespace(is_focused=lambda: False)
    movement.set_key("W", True)
    movement.set_key("A", True, mouse=True)
    np.testing.assert_array_equal(movement.velocity(), 0)
    assert not movement.pressed
    movement.close()


def test_raster_does_not_invent_sites_for_no_sensor_channels():
    raster = TactileRaster(size=96)
    values = np.zeros(210)
    baseline = raster.render(values)
    values[list(NO_SENSOR_CHANNELS)] = 100
    np.testing.assert_array_equal(raster.render(values), baseline)
    original = values.copy()
    channel = next(
        site.channel
        for site in sensor_layout()
        if site.finger == 1 and site.segment == 2
    )
    values[channel] = 40
    changed = raster.render(values)
    assert changed.shape == (96, 96, 4) and changed.dtype == np.uint8
    assert np.any(changed != baseline)
    site = next(site for site in sensor_layout() if site.channel == channel)
    yy, xx = np.mgrid[:96, :96] / 95
    changed_pixels = np.any(changed != baseline, axis=-1)
    assert np.all(np.abs(xx[changed_pixels] - site.x) <= site.width / 2)
    assert np.all(np.abs(yy[changed_pixels] - site.y) <= site.height / 2)
    values[channel] = original[channel]
    np.testing.assert_array_equal(values, original)


def test_display_scale_clips_colors_without_modifying_pressure_data():
    values = np.array([0.0, 40.0, 80.0, 160.0])
    original = values.copy()
    colors = pressure_colors(values, maximum=80)
    np.testing.assert_array_equal(colors[2], colors[3])
    assert np.all(colors >= 0) and np.all(colors <= 1)
    np.testing.assert_array_equal(values, original)
    assert np.any(colors[0] != colors[1])


class ArrayProvider:
    def set_data_array(self, image, _size):
        self.image = image.copy()


@pytest.fixture
def hud_viewport(monkeypatch):
    ui = ModuleType("omni.ui")
    ui.ByteImageProvider = ArrayProvider
    utility = ModuleType("omni.kit.viewport.utility")
    utility.get_active_viewport_window = lambda: None
    omni = ModuleType("omni")
    omni.ui = ui
    for module in (omni, ui, utility):
        monkeypatch.setitem(sys.modules, module.__name__, module)


def test_missing_hud_viewport_never_creates_input(hud_viewport, monkeypatch):
    def unexpected_input(**_):
        pytest.fail("Input allocated without an active viewport")

    monkeypatch.setattr(
        "dayanglove.hand_interaction.hud.MovementInput", unexpected_input
    )
    with pytest.raises(RuntimeError, match="requires an active viewport"):
        ContactHud()


def test_hud_cleans_up_owned_input_after_failed_attachment(hud_viewport, monkeypatch):
    cleared = []
    frame = SimpleNamespace(clear=lambda: cleared.append("frame"))
    viewport = SimpleNamespace(get_frame=lambda _: frame)

    def fail_attach():
        raise RuntimeError("Mouse subscription failed")

    def make_input(*, bind_keyboard):
        assert not bind_keyboard
        return SimpleNamespace(
            attach=fail_attach, close=lambda: cleared.append("input")
        )

    monkeypatch.setattr(ContactHud, "_build_overlay", lambda *_: None)
    monkeypatch.setattr("dayanglove.hand_interaction.hud.MovementInput", make_input)
    with pytest.raises(RuntimeError, match="Mouse subscription failed"):
        ContactHud(viewport_window=viewport)
    assert cleared == ["input", "frame"]


def make_headless_hud(mode="kPa"):
    # Exercise readout/state behavior without importing or emulating Omni UI.
    hud = ContactHud.__new__(ContactHud)
    hud._mode = mode
    hud._baseline = None
    hud._baseline_requested_ns = None
    hud._mode_buttons = {}
    hud.maximum_kpa = 80.0
    hud._raster = TactileRaster(size=96)
    hud._provider = ArrayProvider()
    hud.movement = MovementInput(bind_keyboard=False)
    hud._buttons = {}
    for field in (
        "_unit_label",
        "_scale_label",
        "_pressure_label",
        "_adc_label",
        "_status_label",
        "_baseline_label",
    ):
        setattr(hud, field, SimpleNamespace(text=""))
    return hud


def test_stale_stream_clears_adc_and_simulated_pressure_readouts():
    hud = make_headless_hud()
    force_pressure, raw_adc = np.full(210, 25.0), np.arange(210)
    hud.update(force_pressure, raw_adc, signal_valid=True)
    assert hud._pressure_label.text == "Simulated peak 25.00 kPa"
    assert "209" in hud._adc_label.text
    hud.update(force_pressure, raw_adc, signal_valid=False)
    assert hud._pressure_label.text == "Simulated peak 0.00 kPa"
    assert hud._adc_label.text == "Incoming ADC: waiting"
    np.testing.assert_array_equal(
        hud._provider.image, hud._raster.render(np.zeros(210), signal_valid=False)
    )
    np.testing.assert_array_equal(force_pressure, 25)
    np.testing.assert_array_equal(raw_adc, np.arange(210))


def test_fresh_tactile_only_stream_keeps_raw_adc_while_contact_pressure_is_zero():
    hud = make_headless_hud(mode="ADC")
    raw_adc = np.full(210, 1200)
    hud.update(
        np.zeros(210), raw_adc, "Tactile received; pose invalid", signal_valid=True
    )
    assert hud._pressure_label.text == "Simulated peak 0.00 kPa"
    assert hud._adc_label.text == "Incoming ADC: peak 1200 / 4095"
    assert "ADC" in hud._unit_label.text and "kPa" not in hud._unit_label.text
    np.testing.assert_array_equal(
        hud._provider.image, hud._raster.render(raw_adc, 4095, logarithmic=True)
    )


class KeyboardName(Enum):
    W = 1
    R = 2
    U = 3


class KeyboardKind(Enum):
    KEY_PRESS = 0
    KEY_REPEAT = 1
    KEY_RELEASE = 2
    CHAR = 3


class MouseKind(Enum):
    LEFT_BUTTON_UP = 1


@pytest.mark.parametrize(
    "key", ["w", "KeyboardInput.W", KeyboardName.W, SimpleNamespace(name="W")]
)
@pytest.mark.parametrize("kind_style", ["bare", "qualified", "enum", "named"])
def test_keyboard_callbacks_accept_string_and_enum_adapters(key, kind_style):
    def kind(name):
        if kind_style == "qualified":
            return f"KeyboardEventType.{name}"
        if kind_style == "enum":
            return KeyboardKind[name]
        if kind_style == "named":
            return SimpleNamespace(name=name)
        return name.lower()

    movement = MovementInput(speed=0.08, bind_keyboard=False)
    for name in ("KEY_PRESS", "KEY_REPEAT"):
        assert movement._on_keyboard(SimpleNamespace(input=key, type=kind(name)))
        np.testing.assert_allclose(movement.velocity(), [0, 0, 0.08])
    assert movement._on_keyboard(SimpleNamespace(input=key, type=kind("KEY_RELEASE")))
    np.testing.assert_array_equal(movement.velocity(), 0)


@pytest.mark.parametrize(
    "kind",
    [
        "left_button_up",
        "MouseEventType.LEFT_BUTTON_UP",
        MouseKind.LEFT_BUTTON_UP,
        SimpleNamespace(name="LEFT_BUTTON_UP"),
    ],
)
def test_global_mouse_release_accepts_string_and_enum_adapters(kind):
    movement = MovementInput(bind_keyboard=False)
    movement.set_key("W", True, mouse=True)
    movement.set_key("A", True)
    assert movement._on_mouse(SimpleNamespace(type=kind))
    assert movement.pressed == {"A"}


@pytest.mark.parametrize(
    "event",
    [
        SimpleNamespace(),
        SimpleNamespace(input=None, type=None),
        SimpleNamespace(input=99, type=0),
        SimpleNamespace(input="W", type="CHAR"),
    ],
)
def test_unknown_callback_shapes_are_ignored_without_stopping_input(event):
    movement = MovementInput(bind_keyboard=False)
    movement.set_key("D", True)
    assert movement._on_keyboard(event)
    assert movement._on_mouse(event)
    assert movement.pressed == {"D"}
    assert not movement.consume_reset_request()


@pytest.mark.parametrize("key", ["r", "KeyboardInput.R", KeyboardName.R])
def test_reset_key_requests_once_per_press_without_auto_repeat(key):
    movement = MovementInput(bind_keyboard=False)
    assert not movement.consume_reset_request()
    movement._on_keyboard(SimpleNamespace(input=key, type="KEY_REPEAT"))
    assert not movement.consume_reset_request()
    movement._on_keyboard(SimpleNamespace(input=key, type="KEY_PRESS"))
    assert movement.consume_reset_request()
    assert not movement.consume_reset_request()
    for kind in (
        KeyboardKind.KEY_REPEAT,
        "KeyboardEventType.KEY_PRESS",
        KeyboardKind.CHAR,
    ):
        movement._on_keyboard(SimpleNamespace(input=key, type=kind))
        assert not movement.consume_reset_request()
    movement._on_keyboard(SimpleNamespace(input=key, type=KeyboardKind.KEY_RELEASE))
    movement._on_keyboard(SimpleNamespace(input=key, type=KeyboardKind.KEY_PRESS))
    assert movement.consume_reset_request()
    assert not movement.pressed


def test_button_reset_requests_coalesce_and_focus_loss_discards_pending_reset():
    movement = MovementInput(bind_keyboard=False)
    movement.request_reset()
    movement.request_reset()
    assert movement.consume_reset_request()
    assert not movement.consume_reset_request()
    movement._on_keyboard(SimpleNamespace(input="R", type="KEY_PRESS"))
    movement._on_focus(None)
    assert not movement.consume_reset_request()
    movement._on_keyboard(SimpleNamespace(input="R", type="KEY_PRESS"))
    assert movement.consume_reset_request()
    movement.request_reset()
    movement.close()
    assert not movement.consume_reset_request()


@pytest.mark.parametrize("mode", ["kPa", "ADC", "ADC Δ"])
def test_all_tactile_mode_callbacks_select_public_read_only_mode(mode):
    hud = make_headless_hud()
    hud._set_mode(mode)
    assert hud.mode == mode
    with pytest.raises(AttributeError):
        hud.mode = "ADC"


def test_delta_adc_requires_explicit_fresh_baseline_and_detects_light_touch(
    monkeypatch,
):
    hud = make_headless_hud(mode="ADC Δ")
    raw = np.full(210, 1000.0)
    hud.update(np.zeros(210), raw + 100, received_ns=10)
    assert hud._baseline is None
    assert "set baseline" in hud._baseline_label.text
    monkeypatch.setattr("time.monotonic_ns", lambda: 20)
    hud.request_baseline()
    hud.update(np.zeros(210), raw, signal_valid=False)
    hud.update(np.zeros(210), raw + 100, received_ns=10)
    assert hud._baseline is None and hud._baseline_requested_ns == 20
    hud.update(np.zeros(210), raw, received_ns=21)
    assert hud.mode == "ADC Δ" and hud._baseline_requested_ns is None
    np.testing.assert_array_equal(hud._baseline, 1000)
    baseline_image = hud._provider.image.copy()
    channel = next(site.channel for site in sensor_layout() if site.finger == 1)
    raw[channel] += 30
    hud.update(np.zeros(210), raw, signal_valid=True)
    changed = np.any(hud._provider.image != baseline_image, axis=-1)
    assert changed.any()
    assert (
        np.max(np.abs(hud._provider.image.astype(float) - baseline_image.astype(float)))
        > 100
    )
    assert "delta ADC peak 30" in hud._baseline_label.text
    assert "1030" in hud._adc_label.text
    assert "300 delta ADC" in hud._scale_label.text
    np.testing.assert_array_equal(hud._baseline, 1000)
    assert raw[channel] == 1030
    raw[channel] = 1100
    hud.update(np.zeros(210), raw, signal_valid=True)
    assert "delta ADC peak 100" in hud._baseline_label.text


def test_delta_baseline_is_owned_and_stale_display_clears_without_mutating_it():
    hud = make_headless_hud()
    raw = np.full(210, 1200.0)
    hud.request_baseline()
    hud.update(np.zeros(210), raw, received_ns=hud._baseline_requested_ns + 1)
    raw += 50
    assert not np.shares_memory(raw, hud._baseline)
    hud.update(np.zeros(210), raw, signal_valid=True)
    assert "delta ADC peak 50" in hud._baseline_label.text
    hud.update(np.zeros(210), raw, signal_valid=False)
    assert hud._adc_label.text == "Incoming ADC: waiting"
    np.testing.assert_array_equal(
        hud._provider.image,
        hud._raster.render(np.zeros(210), 300, signal_valid=False, logarithmic=True),
    )
    np.testing.assert_array_equal(hud._baseline, 1200)
    np.testing.assert_array_equal(raw, 1250)
    hud.clear_baseline()
    assert hud._baseline is None and hud._baseline_requested_ns is None
    hud.update(np.zeros(210), raw, signal_valid=True)
    assert "set baseline" in hud._baseline_label.text


def test_delta_adc_is_positive_raw_difference_not_physical_pressure():
    hud = make_headless_hud()
    baseline = np.full(210, 1000.0)
    hud.request_baseline()
    hud.update(np.zeros(210), baseline, received_ns=hud._baseline_requested_ns + 1)
    lighter = np.full(210, 900.0)
    hud.update(np.zeros(210), lighter)
    assert "delta ADC peak 0" in hud._baseline_label.text
    assert "900" in hud._adc_label.text
    assert "delta ADC" in hud._unit_label.text and "kPa" not in hud._unit_label.text
    assert hud._pressure_label.text == "Simulated peak 0.00 kPa"


@pytest.mark.parametrize(
    "key", ["u", "KeyboardInput.U", KeyboardName.U, SimpleNamespace(name="U")]
)
def test_upright_key_queues_once_until_released_with_string_and_enum_events(key):
    movement = MovementInput(bind_keyboard=False)
    movement._on_keyboard(SimpleNamespace(input=key, type="KEY_REPEAT"))
    assert not movement.consume_upright_request()
    movement._on_keyboard(SimpleNamespace(input=key, type=KeyboardKind.KEY_PRESS))
    assert movement.consume_upright_request()
    assert not movement.consume_upright_request()
    for kind in ("KEY_REPEAT", "KeyboardEventType.KEY_PRESS", KeyboardKind.CHAR):
        movement._on_keyboard(SimpleNamespace(input=key, type=kind))
        assert not movement.consume_upright_request()
    movement._on_keyboard(SimpleNamespace(input=key, type="KEY_RELEASE"))
    movement._on_keyboard(SimpleNamespace(input=key, type="KEY_PRESS"))
    assert movement.consume_upright_request()
    assert not movement.pressed
    assert not movement.consume_reset_request()


def test_upright_requests_coalesce_and_focus_loss_clears_pending_actions():
    movement = MovementInput(bind_keyboard=False)
    movement.request_upright()
    movement.request_upright()
    assert movement.consume_upright_request()
    assert not movement.consume_upright_request()
    movement._on_keyboard(SimpleNamespace(input="U", type="KEY_PRESS"))
    movement.request_reset()
    movement._on_focus(None)
    assert not movement.consume_upright_request()
    assert not movement.consume_reset_request()
    movement._on_keyboard(SimpleNamespace(input="U", type="KEY_PRESS"))
    assert movement.consume_upright_request()
    movement.request_upright()
    movement.close()
    assert not movement.consume_upright_request()


def test_upright_status_is_independent_of_source_and_tactile_updates():
    hud = make_headless_hud()
    hud._upright_status_label = SimpleNamespace(text="")
    hud.set_upright_status("U: rotating 40%")
    hud.update(np.zeros(210), np.full(210, 1000), "Right glove active")
    assert hud._upright_status_label.text == "U: rotating 40%"
    hud.set_upright_status("U: cancelled - contact lost")
    hud.update(np.zeros(210), None, "Glove stale", signal_valid=False)
    assert hud._upright_status_label.text == "U: cancelled - contact lost"
    assert hud._status_label.text == "Glove stale"
