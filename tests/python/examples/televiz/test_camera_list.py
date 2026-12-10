# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A config written as a camera list, the camera package's form: which
camera is tracked, and what shows the list when none is."""

from __future__ import annotations

import importlib
import logging
import os
import signal
import sys
import time
from types import SimpleNamespace

import pytest
import yaml
from _app import EXAMPLE_DIR

from isaaccapture_examples.televiz import app as televiz
from isaaccapture_examples.televiz import cameras
from isaaccapture_examples.televiz.pipeline.config import (
    VIEWER_LAYOUT,
    AppConfig,
    ConfigError,
)
from isaaccapture_examples.televiz.pipeline.plan import plan_run, tracker_installed

CAMERA_PACKAGE_CONFIGS = EXAMPLE_DIR / "configs" / "fixed"

ZED = {"name": "zed", "type": "zed", "stereo": True, "width": 1280, "height": 720}
MONO = {"name": "cam", "type": "v4l2", "device": "/dev/video0"}


def write(tmp_path, config) -> str:
    path = tmp_path / "list.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


def plan(tmp_path, config, **options):
    options.setdefault("has_tracker", lambda: True)
    return plan_run(write(tmp_path, config), **options)


# -- the camera package's own configs -------------------------------------


#: Every config of the camera package: whether its camera is tracked
#: here, and the reason given.
CAMERA_PACKAGE_PLANS = [
    ("zed.yaml", False, "tracking is off (pose.type: none)"),
    ("synthetic_room.yaml", False, "tracking is off (pose.type: none)"),
    ("multi_camera.yaml", False, "2 cameras are enabled"),
    ("synthetic_xr_3up.yaml", False, "3 cameras are enabled"),
    ("oakd.yaml", False, "camera 'oakd' is not a stereo camera"),
    ("v4l2.yaml", False, "camera 'cam' is not a stereo camera"),
    ("realsense.yaml", False, "camera 'cam' is not a stereo camera"),
    ("replay.yaml", False, "camera 'replay' is not a stereo camera"),
    ("synthetic.yaml", False, "camera 'synth' is not a stereo camera"),
    ("synthetic_orin.yaml", False, "camera 'synth' is not a stereo camera"),
    ("synthetic_stereo.yaml", False, "camera 'synth' is not a stereo camera"),
    ("argus_shw5g.yaml", False, "camera 'shw5g' is not a stereo camera"),
]


@pytest.mark.parametrize("name, tracked, why", CAMERA_PACKAGE_PLANS)
def test_every_config_of_the_camera_package_has_a_plan(name, tracked, why):
    made = plan_run(CAMERA_PACKAGE_CONFIGS / name, has_tracker=lambda: True)
    assert (made.tracked is not None) is tracked
    assert why in made.reason
    assert made.listed is not None  # the file as read, for the viewer


@pytest.mark.parametrize(
    "name, why",
    [
        ("zed.yaml", "camera 'zed' is tracked"),
        ("synthetic_room.yaml", "camera 'room' is tracked"),
    ],
)
def test_a_shipped_stereo_list_is_tracked_without_its_pose_line(tmp_path, name, why):
    shipped = (CAMERA_PACKAGE_CONFIGS / name).read_text()
    assert "\npose: {type: none}\n" in shipped
    path = tmp_path / name
    path.write_text(shipped.replace("\npose: {type: none}\n", "\n"))
    made = plan_run(path, has_tracker=lambda: True)
    assert made.tracked is not None and why in made.reason


def test_no_config_of_the_camera_package_is_left_out():
    listed = {name for name, _tracked, _why in CAMERA_PACKAGE_PLANS}
    assert listed == {path.name for path in CAMERA_PACKAGE_CONFIGS.glob("*.yaml")}


# -- the two forms -------------------------------------------------------------


def test_this_example_s_own_form_is_planned_as_before():
    made = plan_run(EXAMPLE_DIR / "configs" / "stabilized" / "zed.yaml")
    assert made.tracked == AppConfig.load(
        EXAMPLE_DIR / "configs" / "stabilized" / "zed.yaml"
    )
    assert made.listed is None


@pytest.mark.parametrize(
    "extra, named",
    [
        ({"placement": {"distance": 3.0}}, "placement"),
        ({"render": {"stereo": True}}, "render"),
        ({"source": {"camera": ZED}}, "source"),
    ],
)
def test_a_file_is_in_one_form_or_the_other(tmp_path, extra, named):
    with pytest.raises(ConfigError, match=f"own {named}, not both"):
        plan(tmp_path, {"cameras": [ZED], **extra})


def test_a_camera_list_s_own_keys_are_left_to_the_camera_package(tmp_path):
    """Its loader reads what it knows and ignores the rest; so does this."""
    made = plan(
        tmp_path,
        {"cameras": [MONO], "source": "local", "encoder": {}, "streaming": {"x": 1}},
    )
    assert made.tracked is None


@pytest.mark.parametrize("listed", [[ZED], [MONO], [ZED, MONO]])
def test_a_tracker_section_in_a_camera_list_is_checked_as_strictly(tmp_path, listed):
    """Whether or not the list comes to be tracked."""
    with pytest.raises(ConfigError, match=r"list.yaml: pose: unknown key\(s\)"):
        plan(tmp_path, {"cameras": listed, "pose": {"typo": 1}})
    with pytest.raises(ConfigError, match="corrections: unknown key"):
        plan(tmp_path, {"cameras": listed, "corrections": {"typo": 1}})
    with pytest.raises(ConfigError, match=r"pipeline\.max_runtime_s takes a number"):
        plan(tmp_path, {"cameras": listed, "pipeline": {"max_runtime_s": "x"}})


def test_a_misspelt_tracker_section_is_not_passed_over(tmp_path):
    """The camera package's loader ignores a key it does not know."""
    with pytest.raises(ConfigError, match="unknown key 'poes': did you mean 'pose'"):
        plan(tmp_path, {"cameras": [ZED], "poes": {"type": "none"}})
    # Its own keys, and any other, are still its business.
    assert (
        plan(tmp_path, {"cameras": [MONO], "encoder": {}, "notes": 1}).tracked is None
    )


@pytest.mark.parametrize(
    "config, complaint",
    [
        ({"cameras": None}, "cameras must be a list of camera entries"),
        ({"cameras": {"zed": ZED}}, "cameras must be a list of camera entries"),
        ({"cameras": [ZED, "x"]}, "cameras must be a list of camera entries"),
        ({"cameras": [{"type": "zed"}]}, "a camera of the list has no name"),
        ({"cameras": [ZED], "display": ["xr"]}, "display must be a mapping, got list"),
        ({"cameras": [ZED], "display": "xr"}, "display must be a mapping, got str"),
        (
            {"cameras": [ZED], "display": {"placements": ["zed"]}},
            r"display\.placements must be a mapping",
        ),
        (
            {"cameras": [ZED], "display": {"placements": {"zed": "far"}}},
            r"display\.placements\.zed must be a mapping",
        ),
        (
            {"cameras": [ZED], "display": {"controls": ["x"]}},
            r"display\.controls must be a mapping",
        ),
    ],
)
def test_a_list_of_the_wrong_shape_is_refused_in_words(tmp_path, config, complaint):
    with pytest.raises(ConfigError, match=complaint):
        plan(tmp_path, config)


def test_without_the_camera_package_a_list_names_the_install_step(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, cameras.PACKAGE, None)
    monkeypatch.setitem(sys.modules, f"{cameras.PACKAGE}.sources", None)
    with pytest.raises(ConfigError, match="cannot be imported here") as refused:
        plan(tmp_path, {"cameras": [ZED]})
    assert cameras.INSTALL in str(refused.value)


# -- which camera is tracked -----------------------------------------------------


def test_a_single_stereo_camera_is_tracked_with_what_its_entry_says(tmp_path):
    made = plan(
        tmp_path,
        {
            "cameras": [ZED],
            "display": {
                "mode": "window",
                "window": {"width": 800, "height": 600},
                "placements": {
                    "zed": {
                        "lock_mode": "lazy",
                        "distance": 1.5,
                        "size": [2.0, 1.0],
                        "offset_y": 0.2,
                        "stereo_plane_distance_cm": 1.0,
                        "compositor": "builtin",
                    }
                },
                "controls": {"deadzone": 0.3, "hud": False, "shape_switching": True},
            },
        },
    ).tracked
    assert made.source.camera == ZED
    assert (made.display.mode, made.display.window_width) == ("window", 800)
    placement = made.placement
    assert (placement.lock_mode, placement.distance) == ("lazy", 1.5)
    assert (placement.size, placement.offset_y) == ([2.0, 1.0], 0.2)
    assert placement.stereo_plane_distance_cm == 1.0
    assert (made.render.stereo, made.render.composition) == (True, "builtin")
    # The stick settings the two share; shape switching is the viewer's alone.
    assert (made.controls.deadzone, made.controls.hud) == (0.3, False)
    assert made.pose.type == "cuvslam"


def test_what_its_entry_leaves_out_is_this_example_s_default(tmp_path):
    made = plan(tmp_path, {"cameras": [ZED]}).tracked
    own = AppConfig()
    assert made.placement == own.placement  # gimbal, the camera's field of view
    assert made.display.mode == "xr"
    assert made.render.composition == "openxr"


def test_the_built_in_compositor_s_earlier_name_is_taken_too(tmp_path):
    placements = {"zed": {"compositor": "televiz"}}
    made = plan(tmp_path, {"cameras": [ZED], "display": {"placements": placements}})
    assert made.tracked.render.composition == "builtin"


def test_a_tracked_camera_of_a_list_gets_the_camera_package_controller_layout(tmp_path):
    bound = plan(tmp_path, {"cameras": [ZED]}).tracked.bindings
    assert {k: getattr(bound, k) for k in VIEWER_LAYOUT} == VIEWER_LAYOUT
    shipped = AppConfig.load(
        EXAMPLE_DIR / "configs" / "stabilized" / "zed.yaml"
    ).bindings
    assert bound == shipped  # the layout the shipped configs write out


def test_a_list_binds_its_own_inputs_or_none(tmp_path):
    own = plan(tmp_path, {"cameras": [ZED], "bindings": {"recenter": "left_menu"}})
    assert own.tracked.bindings.recenter == "left_menu"
    assert own.tracked.bindings.lock_mode == "none"
    off = {"cameras": [ZED], "display": {"controls": {"enabled": False}}}
    assert not plan(tmp_path, off).tracked.bindings.any_bound


def test_a_camera_shown_as_one_picture_is_not_shown_in_stereo(tmp_path):
    oakd = yaml.safe_load(
        (EXAMPLE_DIR / "configs" / "stabilized" / "oakd.yaml").read_text()
    )
    entry = {**oakd["source"]["camera"], "stereo": True}
    made = plan(tmp_path, {"cameras": [entry]}).tracked
    assert made.render.stereo is False


def test_a_tracked_camera_is_shown_in_stereo_whatever_its_stereo_key_says(tmp_path):
    """It has both eyes, or it would not be tracked: an OAK-D's mono pair
    is asked for by its mode alone."""
    pair = {"name": "oakd", "type": "oakd", "mode": "stereo", "width": 640}
    made = plan(tmp_path, {"cameras": [{**pair, "height": 400}]}).tracked
    assert made.render.stereo is True


def test_the_viewer_s_spelling_of_a_lock_mode_is_taken(tmp_path):
    placements = {"zed": {"lock_mode": "WORLD"}}
    made = plan(tmp_path, {"cameras": [ZED], "display": {"placements": placements}})
    assert made.tracked.placement.lock_mode == "world"


def test_a_wrong_value_of_a_tracked_camera_says_which_key_it_was_read_as(tmp_path):
    placements = {"zed": {"distance": "far"}}
    with pytest.raises(ConfigError) as refused:
        plan(tmp_path, {"cameras": [ZED], "display": {"placements": placements}})
    assert "placement.distance takes a number" in str(refused.value)
    assert "display.placements.<name> is `placement`" in str(refused.value)


def test_what_only_the_viewer_reads_is_named_when_the_camera_is_tracked(
    tmp_path, caplog
):
    display = {
        "xr": {"system_wait_seconds": 5},
        "clear_color": [0, 0, 0, 0],
        "controls": {"shape_switching": True, "deadzone": 0.1},
    }
    with caplog.at_level(logging.WARNING, logger="isaaccapture.televiz"):
        made = plan(tmp_path, {"cameras": [ZED], "display": display})
    assert made.tracked.controls.deadzone == 0.1
    assert (
        "display.xr, display.clear_color, display.controls.shape_switching are "
        "read by the fixed view alone: not used (--xr-wait sets the wait"
    ) in caplog.text


def test_the_mode_on_the_command_line_replaces_the_list_s(tmp_path):
    listed = {"cameras": [ZED], "display": {"mode": "window"}}
    assert plan(tmp_path, listed, display_mode="none").tracked.display.mode == "none"


def test_a_camera_that_is_switched_off_does_not_count(tmp_path):
    made = plan(tmp_path, {"cameras": [ZED, {**MONO, "enabled": False}]})
    assert (
        made.tracked is not None
        and "stabilized view: camera 'zed' is tracked" == made.reason
    )


@pytest.mark.parametrize(
    "config, why",
    [
        ({"cameras": [ZED, MONO]}, "2 cameras are enabled"),
        ({"cameras": [MONO]}, "camera 'cam' is not a stereo camera"),
        ({"cameras": [ZED], "source": "rtp"}, "camera 'zed' arrives by rtp"),
        (
            {
                "cameras": [ZED],
                "display": {"placements": {"zed": {"shape": "cylinder"}}},
            },
            "camera 'zed' is shown on a cylinder",
        ),
        ({"cameras": []}, "0 cameras are enabled"),
    ],
)
def test_a_list_that_cannot_be_tracked_is_shown_as_it_is(tmp_path, config, why):
    made = plan(tmp_path, config)
    assert made.tracked is None and why in made.reason
    assert made.listed == config
    # Asked for, by any of the tracker's sections, the same list is an
    # error that says the same.
    with pytest.raises(ConfigError, match="the file's pose asks for tracking"):
        plan(tmp_path, {**config, "pose": {"mode": "vo"}})
    with pytest.raises(ConfigError, match="the file's corrections asks for tracking"):
        plan(tmp_path, {**config, "corrections": {}})
    # A limit on the run asks for nothing, and holds for the viewer too.
    limited = plan(tmp_path, {**config, "pipeline": {"max_runtime_s": 30}})
    assert limited.tracked is None and limited.max_runtime_s == 30


def test_tracking_is_switched_off_in_the_list(tmp_path):
    made = plan(tmp_path, {"cameras": [ZED], "pose": {"type": "none"}})
    assert made.tracked is None and "pose.type: none" in made.reason
    # The tracker's other sections may stay in the file; one of them also
    # limits a run of the viewer.
    off = {
        "cameras": [ZED, MONO],
        "pose": {"type": "none"},
        "corrections": {"gravity_align_s": 1.0},
        "pipeline": {"max_runtime_s": 30},
    }
    made = plan(tmp_path, off)
    assert made.tracked is None and made.max_runtime_s == 30


def test_without_cuvslam_a_list_is_shown_untracked_and_the_log_says_so(
    tmp_path, caplog
):
    with caplog.at_level(logging.WARNING, logger="isaaccapture.televiz"):
        made = plan(tmp_path, {"cameras": [ZED]}, has_tracker=lambda: False)
    assert made.tracked is None and made.reason == "cuVSLAM is not installed"
    assert "fetch_cuvslam --accept-license" in caplog.text
    # Asked for, it is planned: the app then says what is missing.
    asked = {"cameras": [ZED], "pose": {"mode": "slam"}}
    assert plan(tmp_path, asked, has_tracker=lambda: False).tracked is not None


def test_the_camera_to_track_can_be_named(tmp_path):
    made = plan(tmp_path, {"cameras": [ZED], "pose": {"camera": "zed"}})
    assert made.tracked.pose.camera == "zed"
    with pytest.raises(ConfigError, match="names 'head', which is not an enabled"):
        plan(tmp_path, {"cameras": [ZED], "pose": {"camera": "head"}})
    with pytest.raises(ConfigError, match=r"picks one of 2 cameras.*not supported yet"):
        plan(tmp_path, {"cameras": [ZED, MONO], "pose": {"camera": "zed"}})


def test_in_this_example_s_own_form_the_key_names_its_one_camera_or_nothing(
    tmp_path,
):
    own = {"display": {"mode": "none"}, "source": {"camera": ZED}}
    assert plan(tmp_path, {**own, "pose": {"camera": "zed"}}).tracked is not None
    with pytest.raises(ConfigError, match=r"pose\.camera names 'head'.*is 'zed'"):
        plan(tmp_path, {**own, "pose": {"camera": "head"}})


# -- the app --------------------------------------------------------------------


# -- a tracked list is read as the viewer reads it ---------------------------


def test_a_misspelt_stick_setting_of_a_tracked_list_is_refused_as_the_viewer_does(
    tmp_path,
):
    listed = {"cameras": [ZED], "display": {"controls": {"deadzon": 0.1}}}
    with pytest.raises(ConfigError, match=r"display\.controls: unknown key\(s\)"):
        plan(tmp_path, listed)


def test_a_misspelt_placement_key_of_a_tracked_list_gets_the_viewer_s_warning(
    tmp_path, capsys
):
    listed = {"cameras": [ZED], "display": {"placements": {"zed": {"distnce": 3.0}}}}
    assert plan(tmp_path, listed).tracked is not None
    warned = capsys.readouterr().err
    assert "placements.zed: unknown key 'distnce' (did you mean 'distance'?)" in warned


def test_a_compositor_the_viewer_does_not_know_is_named_by_the_list_s_key(tmp_path):
    listed = {
        "cameras": [ZED],
        "display": {"placements": {"zed": {"compositor": "vulkan"}}},
    }
    with pytest.raises(ConfigError, match=r"placements\.zed\.compositor must be"):
        plan(tmp_path, listed)


@pytest.mark.parametrize(
    "extra, complaint",
    [
        ({"display": {"mode": None}}, r"display\.mode must be a word, got nothing"),
        (
            {"display": {"placements": {"zed": {"shape": None}}}},
            r"display\.placements\.zed\.shape must be a word, got nothing",
        ),
        ({"display": None}, r"display must be a mapping, got nothing"),
        (
            {"display": {"placements": None}},
            r"display\.placements must be a mapping, got nothing",
        ),
        (
            {"display": {"controls": None}},
            r"display\.controls must be a mapping, got nothing",
        ),
        ({"source": None}, r"source must be a word, got nothing"),
        ({"source": "usb"}, r"source must be local\|rtp, got 'usb'"),
        ({"source": "usb", "pose": {}}, r"source must be local\|rtp, got 'usb'"),
    ],
)
@pytest.mark.parametrize("listed", [[ZED], [ZED, MONO]])
def test_a_key_without_a_value_is_not_read_as_a_word_or_as_defaults(
    tmp_path, listed, extra, complaint
):
    """Tracked or not: ``mode:`` with nothing after it is not the mode
    ``none``, and the viewer cannot read an empty ``display``."""
    with pytest.raises(ConfigError, match=complaint):
        plan(tmp_path, {"cameras": listed, **extra})


def test_a_placement_entry_without_keys_is_the_defaults(tmp_path):
    listed = {"cameras": [ZED], "display": {"placements": {"zed": None}}}
    assert plan(tmp_path, listed).tracked.placement.lock_mode == "gimbal"


def test_a_controls_section_sets_its_keys_over_the_list_s_stick_settings(tmp_path):
    listed = {
        "cameras": [ZED],
        "display": {"controls": {"deadzone": 0.3, "size_rate_m_per_s": 1.5}},
        "controls": {"deadzone": 0.1},
    }
    controls = plan(tmp_path, listed).tracked.controls
    assert (controls.deadzone, controls.size_rate_m_per_s) == (0.1, 1.5)


@pytest.fixture
def viewer(monkeypatch):
    """In place of the camera package's viewer: records what it was run with."""
    ran = SimpleNamespace(argv=None, code=0)

    def main(argv):
        ran.argv = list(argv)
        return ran.code

    monkeypatch.setattr(cameras, "viewer", lambda: SimpleNamespace(main=main))
    return ran


def test_the_app_looks_up_whether_the_tracker_is_installed(
    tmp_path, viewer, monkeypatch, capsys
):
    """A list that does not ask for tracking, run on a machine with and
    without cuVSLAM."""
    from isaaccapture_examples.televiz.pipeline import plan as planner

    path = write(tmp_path, {"cameras": [ZED]})
    monkeypatch.setattr(planner, "tracker_installed", lambda: True)
    assert televiz.main([path, "--check", "--mode", "none"]) == 0
    out = capsys.readouterr().out
    assert "stabilized view: camera 'zed' is tracked" in out
    assert "pipeline stages" in out
    monkeypatch.setattr(planner, "tracker_installed", lambda: False)
    assert televiz.main([path, "--check"]) == 0
    assert "fixed view: cuVSLAM is not installed" in capsys.readouterr().out


def test_a_stabilized_config_without_cuvslam_fails_the_check_and_the_run(
    tmp_path, monkeypatch, capsys, caplog
):
    """The run would stop when the tracker starts; the check says so, and
    names the command that installs cuVSLAM."""
    from isaaccapture_examples.televiz.pipeline import plan as planner

    shipped = str(EXAMPLE_DIR / "configs" / "stabilized" / "synthetic.yaml")
    monkeypatch.setattr(planner, "tracker_installed", lambda: False)
    with caplog.at_level("ERROR"):
        assert televiz.main([shipped, "--mode", "none", "--check"]) == 2
    assert "cuVSLAM is not installed" in caplog.text
    assert "fetch_cuvslam" in caplog.text
    assert "check ok" not in capsys.readouterr().out
    # A camera list that asks for tracking is refused the same way, and so
    # is the run: it does not start a headset session first.
    asked = write(tmp_path, {"cameras": [ZED], "pose": {"mode": "vo"}})
    assert televiz.main([asked, "--mode", "none", "--check"]) == 2
    assert televiz.main([shipped, "--mode", "none", "--max-runtime", "0"]) == 2
    monkeypatch.setattr(planner, "tracker_installed", lambda: True)
    assert televiz.main([shipped, "--mode", "none", "--check"]) == 0


def test_a_folder_named_cuvslam_is_not_an_installed_cuvslam(tmp_path, monkeypatch):
    """Python finds a bare folder on its path as a package with no file.
    The downloads of fetch_cuvslam are in such a folder, ~/cuvslam, and the
    working directory is on the path of ``python -m``.

    ``tracker_installed`` is the lookup itself, imported above: conftest.py
    replaces the module's name, not this one."""

    def installed() -> bool:
        importlib.invalidate_caches()
        return tracker_installed()

    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    monkeypatch.delitem(sys.modules, "cuvslam", raising=False)
    assert not installed()
    (tmp_path / "cuvslam").mkdir()
    assert not installed()
    (tmp_path / "cuvslam" / "__init__.py").write_text("")
    assert installed()


def test_a_test_cannot_start_the_camera_package_s_viewer(tmp_path):
    """The guard of conftest.py, which every test here runs under."""
    with pytest.raises(AssertionError, match="started the camera package's viewer"):
        televiz.main([write(tmp_path, {"cameras": [MONO]})])


def test_an_untracked_list_is_run_by_the_camera_package_s_viewer(tmp_path, viewer):
    path = write(tmp_path, {"cameras": [MONO]})
    viewer.code = 7
    code = televiz.main(
        [path, "--mode", "window", "--stats", "5", "--xr-wait", "3", "--verbose"]
    )
    # Its own options and nothing of this example's; its answer is the run's.
    assert viewer.argv == [path, "--mode", "window", "--xr-wait", "3"]
    assert code == 7


@pytest.fixture
def timers(monkeypatch):
    """The timers the app starts, in place of real ones."""
    made = []

    class Timer:
        def __init__(self, interval, function, args):
            made.append((interval, function, args, self))

        def start(self):
            self.started = True

        def cancel(self):
            self.cancelled = True

    monkeypatch.setattr(televiz.threading, "Timer", Timer)
    return made


@pytest.mark.parametrize("given, limit", [("2.5", 2.5), ("0", 0.0)])
def test_the_run_time_limit_of_an_untracked_list_is_a_ctrl_c(
    tmp_path, viewer, timers, given, limit
):
    """A limit of 0 included: it stops the run at once, as a tracked one."""
    televiz.main([write(tmp_path, {"cameras": [MONO]}), "--max-runtime", given])
    ((interval, function, args, timer),) = timers
    assert (interval, function) == (limit, os.kill)
    assert args == (os.getpid(), signal.SIGINT)
    assert timer.started and timer.daemon
    assert timer.cancelled  # once the viewer has ended, whatever ended it
    assert "--max-runtime" not in viewer.argv


def test_a_limit_of_zero_stops_an_untracked_list_at_once(tmp_path, monkeypatch):
    """With a real timer: its Ctrl-C can arrive before it has started."""

    def main(argv):
        time.sleep(5.0)
        return 9  # not reached: the limit interrupts the wait

    monkeypatch.setattr(cameras, "viewer", lambda: SimpleNamespace(main=main))
    path = write(tmp_path, {"cameras": [MONO]})
    try:
        for _ in range(20):
            assert televiz.main([path, "--max-runtime", "0"]) == 0
    except KeyboardInterrupt:
        # Fail this test; do not let it end the whole test run.
        raise AssertionError("the limit's Ctrl-C escaped the app") from None


def test_the_limit_also_stops_a_run_that_ignores_ctrl_c(tmp_path, monkeypatch):
    """As a job that a script starts in the background does."""

    def main(argv):
        time.sleep(5.0)
        return 9  # not reached: the limit interrupts the wait

    monkeypatch.setattr(cameras, "viewer", lambda: SimpleNamespace(main=main))
    path = write(tmp_path, {"cameras": [MONO]})
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        assert televiz.main([path, "--max-runtime", "0"]) == 0
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN  # as it was found
    finally:
        signal.signal(signal.SIGINT, before)


def test_a_viewer_that_ends_before_the_limit_gets_no_ctrl_c_afterwards(
    tmp_path, viewer
):
    """With a real timer: the limit is called off when the viewer returns."""
    arrived = []
    before = signal.signal(signal.SIGINT, lambda *_: arrived.append(time.monotonic()))
    try:
        path = write(tmp_path, {"cameras": [MONO]})
        assert televiz.main([path, "--mode", "window", "--max-runtime", "0.2"]) == 0
        time.sleep(0.5)
    finally:
        signal.signal(signal.SIGINT, before)
    assert arrived == []


def test_the_list_s_own_run_time_limit_applies_unless_the_command_line_gives_one(
    tmp_path, viewer, timers
):
    listed = {"cameras": [MONO, ZED], "pipeline": {"max_runtime_s": 30}}
    televiz.main([write(tmp_path, listed)])
    televiz.main([write(tmp_path, listed), "--max-runtime", "4"])
    assert [interval for interval, *_ in timers] == [30, 4.0]
    timers.clear()
    televiz.main([write(tmp_path, {"cameras": [MONO]})])
    assert timers == []  # and no limit is no timer


def test_a_ctrl_c_before_the_viewer_takes_it_over_ends_the_run_quietly(
    tmp_path, monkeypatch
):
    def main(argv):
        raise KeyboardInterrupt

    monkeypatch.setattr(cameras, "viewer", lambda: SimpleNamespace(main=main))
    assert televiz.main([write(tmp_path, {"cameras": [MONO]})]) == 0


def test_the_viewer_s_word_on_the_config_is_an_error_line_not_a_traceback(
    tmp_path, monkeypatch, caplog
):
    def main(argv):
        raise ValueError(f"{cameras.MESSAGE_PREFIX} camera 'cam' missing rtp.port")

    monkeypatch.setattr(cameras, "viewer", lambda: SimpleNamespace(main=main))
    path = write(tmp_path, {"cameras": [MONO]})
    with caplog.at_level(logging.ERROR, logger="isaaccapture.televiz"):
        assert televiz.main([path]) == 2
    assert "missing rtp.port" in caplog.text

    def broken(argv):
        raise ValueError("math domain error")

    monkeypatch.setattr(cameras, "viewer", lambda: SimpleNamespace(main=broken))
    with pytest.raises(ValueError, match="math domain error"):
        televiz.main([path])  # a fault of the viewer keeps its traceback


def test_the_options_handed_on_are_ones_the_viewer_takes():
    """With the camera package's own parser, not a stand-in."""
    pytest.importorskip("isaaccapture.cloudxr")
    argv = televiz._viewer_arguments(
        ["list.yaml", "--mode", "window", "--stats", "5", "--xr-wait", "3", "--check"]
    )
    args = cameras.viewer()._parse_args(argv)
    assert (str(args.config), args.mode, args.xr_wait) == ("list.yaml", "window", 3)


def test_without_the_camera_package_an_untracked_list_names_the_install_step(
    tmp_path, monkeypatch, caplog
):
    path = write(tmp_path, {"cameras": [MONO, ZED]})
    for part in ("", ".viewer", ".config", ".controls"):
        monkeypatch.setitem(sys.modules, f"{cameras.PACKAGE}{part}", None)
    with caplog.at_level(logging.ERROR, logger="isaaccapture.televiz"):
        assert televiz.main([path, "--check"]) == 2
    assert cameras.INSTALL in caplog.text


def test_an_untracked_list_needs_a_display(tmp_path, viewer, caplog):
    path = write(tmp_path, {"cameras": [MONO]})
    with caplog.at_level(logging.ERROR, logger="isaaccapture.televiz"):
        assert televiz.main([path, "--mode", "none"]) == 2
    assert "takes a display: --mode xr or window" in caplog.text
    assert viewer.argv is None


def test_check_says_what_shows_an_untracked_list_and_opens_nothing(
    tmp_path, viewer, capsys
):
    path = write(tmp_path, {"cameras": [ZED, MONO]})
    assert televiz.main([path, "--check"]) == 0
    out = capsys.readouterr().out
    assert "fixed view: 2 cameras are enabled" in out
    assert "check ok (the viewer checks each camera's entry when it opens it)" in out
    assert viewer.argv is None


def test_check_takes_the_viewer_s_word_for_what_it_cannot_show(
    tmp_path, viewer, caplog
):
    placements = {"cam": {"shape": "cylinder"}}
    path = write(tmp_path, {"cameras": [MONO], "display": {"placements": placements}})
    with caplog.at_level(logging.ERROR, logger="isaaccapture.televiz"):
        assert televiz.main([path, "--check", "--mode", "window"]) == 2
    assert "requires XR mode" in caplog.text


def test_the_shipped_orin_list_passes_the_check_on_an_orin(viewer, capsys, monkeypatch):
    monkeypatch.setattr(televiz, "_on_jetson_orin", lambda: True)
    shipped = str(CAMERA_PACKAGE_CONFIGS / "synthetic_orin.yaml")
    assert televiz.main([shipped, "--check"]) == 0
    assert "check ok" in capsys.readouterr().out
    assert (
        televiz.main([str(CAMERA_PACKAGE_CONFIGS / "synthetic.yaml"), "--check"]) == 2
    )


def test_on_an_orin_check_refuses_an_untracked_list_as_the_run_would(
    tmp_path, viewer, caplog, capsys, monkeypatch
):
    monkeypatch.setattr(televiz, "_on_jetson_orin", lambda: True)
    path = write(tmp_path, {"cameras": [MONO]})
    with caplog.at_level(logging.ERROR, logger="isaaccapture.televiz"):
        assert televiz.main([path, "--check"]) == 2
    assert "placements.cam.compositor must be builtin on Jetson Orin" in caplog.text
    # The window is composited here, and the built-in compositor is allowed.
    assert televiz.main([path, "--check", "--mode", "window"]) == 0
    placements = {"cam": {"compositor": "builtin"}}
    path = write(tmp_path, {"cameras": [MONO], "display": {"placements": placements}})
    assert televiz.main([path, "--check"]) == 0
    assert viewer.argv is None


@pytest.mark.parametrize(
    "extra, complaint",
    [
        ({"source": "usb"}, "source must be local|rtp, got 'usb'"),
        ({"display": {"mode": "vr"}}, "display.mode must be xr|window, got 'vr'"),
        ({"display": {"controls": {"deadzon": 0.1}}}, "display.controls: unknown key"),
        (
            {"display": {"cloudxr": {"XR_RUNTIME_JSON": "x.json"}}},
            "XR_RUNTIME_JSON is computed by the CloudXR launcher",
        ),
    ],
)
def test_check_refuses_what_the_viewer_would_refuse_before_opening_a_camera(
    tmp_path, viewer, caplog, extra, complaint
):
    path = write(tmp_path, {"cameras": [MONO], **extra})
    with caplog.at_level(logging.ERROR, logger="isaaccapture.televiz"):
        assert televiz.main([path, "--check"]) == 2
        assert televiz.main([path]) == 2  # and so does the run
    assert complaint in caplog.text
    assert viewer.argv is None


def test_a_bug_in_the_viewer_s_checks_is_not_reported_as_a_config_mistake(
    tmp_path, viewer, monkeypatch
):
    def broken(listed, mode, **how):
        raise AttributeError("'NoneType' object has no attribute 'get'")

    monkeypatch.setattr(cameras, "check_display", broken)
    path = write(tmp_path, {"cameras": [MONO]})
    with pytest.raises(AttributeError):
        televiz.main([path, "--check"])


def test_a_tracked_list_runs_this_example_s_pipeline(tmp_path, viewer, capsys):
    path = write(tmp_path, {"cameras": [ZED], "pose": {"mode": "vo"}})
    assert televiz.main([path, "--check", "--mode", "none"]) == 0
    out = capsys.readouterr().out
    assert "pipeline stages: camera:zed -> pose:cuvslam" in out
    assert viewer.argv is None


def test_a_list_that_asks_for_what_cannot_be_tracked_fails_the_check(
    tmp_path, viewer, caplog
):
    path = write(tmp_path, {"cameras": [MONO], "pose": {}})
    with caplog.at_level(logging.ERROR, logger="isaaccapture.televiz"):
        assert televiz.main([path, "--check"]) == 2
    assert "camera 'cam' is not a stereo camera" in caplog.text
