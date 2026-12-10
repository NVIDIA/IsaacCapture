# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""On a Jetson Orin the CloudXR runtime cannot show a plane it composites
itself: a headset run asks for the built-in compositor, and is refused
before the runtime is started."""

import pytest
from _app import ZED_SOURCE

from isaaccapture_examples.televiz import app as televiz
from isaaccapture_examples.televiz.pipeline import plan
from isaaccapture_examples.televiz.pipeline.config import AppConfig

#: The app's own answer, before the tests' stand-in replaces it.
ON_THIS_MACHINE = televiz._on_jetson_orin


@pytest.fixture()
def app(monkeypatch, tmp_path):
    """televiz.main on a Jetson Orin, with a stand-in for the runtime.
    ``app.run(composition, *args)`` is the exit code; ``app.started`` holds
    one entry for each time the runtime was asked for."""
    started = []

    def runtime(args):
        started.append(args)
        raise RuntimeError("the stand-in runtime does not start")

    monkeypatch.setattr(televiz, "_on_jetson_orin", lambda: True)
    monkeypatch.setattr(televiz, "_cloudxr_runtime", runtime)
    monkeypatch.setattr(televiz, "_configure_logging", lambda verbose: None)

    def run(composition, *args):
        config = tmp_path / "app.yaml"
        render = (
            "" if composition is None else f"render:\n  composition: {composition}\n"
        )
        config.write_text(ZED_SOURCE + render)  # display.mode is xr
        return televiz.main([str(config), *args])

    app = type("App", (), {})()
    app.run, app.started = run, started
    return app


@pytest.mark.parametrize("composition", [None, "openxr"])
def test_the_runtimes_own_composition_is_refused_before_the_runtime_starts(
    app, composition, caplog
):
    assert app.run(composition) == 2
    assert app.started == []
    message = caplog.text
    assert "render.composition must be builtin on a Jetson Orin" in message
    assert "select H.264 as Video Codec" in message


def test_the_check_reports_it_too(app, caplog):
    assert app.run(None, "--check") == 2
    assert "render.composition must be builtin" in caplog.text


def test_the_built_in_compositor_goes_on_to_the_runtime(app):
    assert app.run("builtin") == 1  # the stand-in runtime does not start
    assert len(app.started) == 1


def test_the_shipped_orin_config_passes_the_check_on_an_orin(app, capsys):
    from _app import EXAMPLE_DIR

    configs = EXAMPLE_DIR / "configs" / "stabilized"
    assert televiz.main([str(configs / "synthetic_orin.yaml"), "--check"]) == 0
    assert "check ok" in capsys.readouterr().out
    assert televiz.main([str(configs / "synthetic.yaml"), "--check"]) == 2


def test_the_shipped_orin_config_is_synthetic_yaml_with_the_built_in_compositor():
    import yaml
    from _app import EXAMPLE_DIR

    configs = EXAMPLE_DIR / "configs" / "stabilized"
    orin = yaml.safe_load((configs / "synthetic_orin.yaml").read_text())
    composition = orin["render"].pop("composition")
    assert composition == "builtin"
    assert orin == yaml.safe_load((configs / "synthetic.yaml").read_text())


@pytest.mark.parametrize("mode", ["none", "window"])
def test_without_a_headset_nothing_is_asked_for(app, tmp_path, mode):
    config = tmp_path / "app.yaml"
    config.write_text(ZED_SOURCE)
    loaded = AppConfig.load(config, display_mode=mode)
    televiz._check_composition(loaded, config)  # does not raise


def test_another_machine_keeps_the_runtimes_own_composition(app, monkeypatch):
    monkeypatch.setattr(televiz, "_on_jetson_orin", lambda: False)
    assert app.run(None) == 1  # the stand-in runtime does not start
    assert len(app.started) == 1


@pytest.mark.parametrize("orin", [True, False])
def test_the_board_is_told_by_the_cloudxr_runtime(monkeypatch, orin):
    from isaaccapture.cloudxr import runtime

    monkeypatch.setattr(runtime, "_is_tegra_t234", lambda: orin)
    assert ON_THIS_MACHINE() is orin


def test_a_tracked_camera_list_is_told_its_own_key(monkeypatch, tmp_path, caplog):
    from _app import EXAMPLE_DIR

    monkeypatch.setattr(televiz, "_on_jetson_orin", lambda: True)
    monkeypatch.setattr(televiz, "_configure_logging", lambda verbose: None)
    monkeypatch.setattr(
        plan, "tracker_installed", lambda: True
    )  # so the list is tracked
    shipped = EXAMPLE_DIR / "configs" / "fixed" / "synthetic_room.yaml"
    # The shipped file turns tracking off; without that line it is tracked.
    listed = tmp_path / "synthetic_room.yaml"
    listed.write_text(shipped.read_text().replace("\npose: {type: none}\n", "\n"))
    assert televiz.main([str(listed), "--check"]) == 2
    assert "display.placements.room.compositor must be builtin" in caplog.text
