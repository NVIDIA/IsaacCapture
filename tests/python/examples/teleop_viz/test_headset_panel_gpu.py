# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The headset panel on a real GPU, drawn offscreen instead of in a headset.

Skips where isaaccapture.viz or cupy is not installed, or no Vulkan and CUDA
GPU is reachable.
"""

import numpy as np
import pytest

import session_support as support
from isaaccapture_examples.teleop_viz.pipelines.hand import HandView
from isaaccapture_examples.teleop_viz.render.headset_panel import (
    HeadsetPanel,
    HeadsetUnavailable,
    PanelConfig,
    cupy_upload,
    load_viz,
)
from isaaccapture_examples.teleop_viz.render.panel_image import (
    BACKGROUND,
    PANEL_SIZE,
    FollowCamera,
    fit,
    render_scene,
)


def _gpu_stack():
    """(viz, upload) when a picture can be uploaded and rendered here, else None."""
    try:
        viz, upload = load_viz(), cupy_upload()
    except HeadsetUnavailable:
        return None
    config = viz.VizSessionConfig()
    config.mode = viz.DisplayMode.kOffscreen
    config.window_width = config.window_height = 64
    try:
        viz.VizSession.create(config).destroy()
    except RuntimeError:
        return None
    return viz, upload


_STACK = _gpu_stack()
pytestmark = pytest.mark.skipif(
    _STACK is None, reason="no Vulkan/CUDA GPU, or isaaccapture.viz or cupy missing"
)


@pytest.fixture
def panel():
    viz, upload = _STACK
    config = PanelConfig(
        head_locked=True, distance=0.9, width=0.6, xr_wait=0, size=PANEL_SIZE
    )
    panel = HeadsetPanel(
        config, viz=viz, upload=upload, mode=viz.DisplayMode.kOffscreen
    )
    panel.start()
    yield panel
    panel.destroy()


def hand_scene(offset=(0.0, 0.0, 0.0)):
    result = support.hand_result(
        left=support.hand(support.hand_positions(offset)),
        controller_left=support.controller(trigger=0.42),
    )
    return HandView(input_name="optical", plugins=[]).step(result, 0.0).scene


def rendered(panel) -> np.ndarray:
    return np.asarray(panel.session.readback_to_host())


def assert_shows(panel, picture: np.ndarray) -> None:
    """The offscreen target has the panel's resolution, so the quad covers it
    one to one: every pixel of the readback is compared with the picture. The
    tolerance allows one rounding step in the GPU's sampling."""
    frame = rendered(panel)
    assert frame.shape == picture.shape
    assert np.abs(frame.astype(int) - picture.astype(int)).max() <= 2


def test_presented_picture_is_what_the_gpu_renders(panel):
    scene = hand_scene()
    picture = render_scene(scene, fit(scene))
    assert (picture[..., :3] != BACKGROUND).any(axis=-1).sum() > 1000

    panel.present(picture)

    assert_shows(panel, picture)


def test_show_renders_each_scene_in_turn(panel):
    here, there = hand_scene(), hand_scene((0.3, 0.1, 0.0))
    camera = FollowCamera()
    first = render_scene(here, camera.follow(here))
    second = render_scene(there, camera.follow(there))
    assert not np.array_equal(first, second)

    panel.show(here)
    assert_shows(panel, first)
    panel.show(there)
    assert_shows(panel, second)


def test_destroy_twice_is_safe_on_the_real_session(panel):
    panel.present(render_scene(hand_scene(), fit(hand_scene())))

    panel.destroy()
    panel.destroy()
