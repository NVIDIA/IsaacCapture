# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The view stage's join thread: when it fails, the stage fails."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from isaaccapture_examples.televiz.pipeline.mailbox import Mailbox
from isaaccapture_examples.televiz.pipeline.pipeline import Pipeline
from isaaccapture_examples.televiz.render.quad_stage import QuadRenderStage
from isaaccapture_examples.televiz.render.viewpoint import Viewpoint

#: Bounds a run that should have ended by itself.
GIVE_UP_S = 5.0


class IdleSession:
    """In place of the display session: it grants every frame at once and
    asks for none to be rendered, as before the headset is worn."""

    def is_xr_mode(self) -> bool:
        return True

    def begin_frame(self):
        time.sleep(0.002)
        return SimpleNamespace(should_render=False, views=[])

    def end_frame(self) -> None:
        pass

    def should_close(self) -> bool:
        return False


class Unreadable:
    """A frame mailbox the join cannot read."""

    def wait_newer(self, version, timeout=None):
        raise ValueError("unreadable frame")


def test_a_failed_join_is_a_failure_of_the_view_stage():
    stage = QuadRenderStage(IdleSession(), Unreadable(), Mailbox("pose"), Viewpoint())
    pipeline = Pipeline([stage])
    assert pipeline.run_until_interrupt(
        stop_event=threading.Event(), max_runtime_s=GIVE_UP_S
    )
    assert pipeline.failed_stage is stage
    assert isinstance(stage.error.__cause__, ValueError)
    assert "unreadable frame" in str(stage.error)
