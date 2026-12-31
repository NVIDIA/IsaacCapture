# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the tuning controls and Save All without opening a GUI window."""

import json
from types import SimpleNamespace

import pytest

from isaaccapture.retargeting_engine.interface import (
    BoolParameter,
    FloatParameter,
    IntParameter,
    ParameterState,
    VectorParameter,
)
from isaaccapture.retargeting_engine_ui import multi_retargeter_tuning_ui as ui_module


@pytest.fixture
def imgui(monkeypatch):
    monkeypatch.setattr(
        ui_module.MultiRetargeterTuningUIImGui, "_start", lambda self: None
    )
    monkeypatch.setattr(ui_module.glfw, "get_window_size", lambda window: (800, 600))
    imgui = ui_module.imgui
    context = imgui.create_context()
    try:
        io = imgui.get_io()
        io.display_size = (800, 600)
        io.set_ini_filename(None)
        # Let ImGui queue font texture uploads without a GPU backend.
        io.backend_flags |= imgui.BackendFlags_.renderer_has_textures
        yield imgui
    finally:
        imgui.destroy_context(context)


@pytest.mark.parametrize("layout", list(ui_module.LayoutModeImGui))
def test_draw_tuning_controls(imgui, layout):
    state = ParameterState(
        "arm",
        [
            BoolParameter("enabled", "Enabled"),
            FloatParameter("gain", "Gain", min_value=0, max_value=1),
            IntParameter("count", "Count", min_value=0, max_value=5),
            VectorParameter("offset", "Offset", element_names=["x", "y"]),
        ],
    )
    ui = ui_module.MultiRetargeterTuningUIImGui(
        [SimpleNamespace(_name="arm", get_parameter_state=lambda: state)],
        layout_mode=layout,
    )
    # The first frame sizes new windows. The second produces draw commands.
    for _ in range(2):
        imgui.new_frame()
        ui._render_ui()
        imgui.render()
    assert imgui.get_draw_data().total_vtx_count > 0


@pytest.mark.parametrize("layout", ["TABS", "FLOATING"])
@pytest.mark.parametrize(
    "scenario, failed",
    [
        ("all", []),
        ("none", ["left", "right"]),
        ("left_missing", ["left"]),
        ("right_missing", ["right"]),
        ("left_write_failure", ["left"]),
    ],
)
def test_save_all_reports_failures_and_still_saves_other_states(
    imgui, monkeypatch, tmp_path, layout, scenario, failed
):
    paths = {name: tmp_path / f"{name}.json" for name in ("left", "right")}
    if scenario == "left_write_failure":
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory")
        paths["left"] = blocker / "left.json"
    states = {}
    for name in paths:
        missing = scenario == "none" or scenario == f"{name}_missing"
        states[name] = ParameterState(
            name,
            [BoolParameter("enabled", "Enabled", default_value=True)],
            config_file=None if missing else str(paths[name]),
        )
    retargeters = [
        SimpleNamespace(_name=name, get_parameter_state=lambda state=state: state)
        for name, state in states.items()
    ]
    ui = ui_module.MultiRetargeterTuningUIImGui(
        retargeters, layout_mode=getattr(ui_module.LayoutModeImGui, layout)
    )
    monkeypatch.setattr(imgui, "button", lambda label, **kwargs: label == "Save All")
    imgui.new_frame()
    ui._render_ui()
    imgui.render()

    assert ui._status_success is (not failed)
    if failed:
        assert ui._status_message == f"✗ Failed to save: {', '.join(failed)}"
    else:
        assert ui._status_message == "✓ All configurations saved successfully!"
    for name, path in paths.items():
        if name not in failed:
            assert json.loads(path.read_text()) == {"enabled": True}
        else:
            assert not path.is_file()
