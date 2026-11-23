# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stand-ins for ``isaaccapture.viz`` and the GPU upload, with no GPU or headset."""

from types import SimpleNamespace

OXR_HANDLES = (11, 22, 33, 44)


class GpuArray:
    """What the stand-in upload returns: the host picture, marked as on the GPU."""

    def __init__(self, host) -> None:
        self.__cuda_array_interface__ = {"version": 3}
        self.host = host
        self.shape = host.shape


class FakeLayer:
    def __init__(self, viz: "FakeViz", config) -> None:
        self._viz = viz
        self.config = config
        self.placement = config.placement
        # One entry per submitted frame: the array and the placement it had.
        self.submitted: list[SimpleNamespace] = []

    def set_placement(self, placement) -> None:
        self.placement = placement

    def submit(self, array) -> None:
        if not hasattr(array, "__cuda_array_interface__"):
            raise TypeError("submit() takes a CUDA array")
        width, height = self.config.resolution
        if array.shape != (height, width, 4):
            raise ValueError(f"shape {array.shape} does not match the layer")
        self.submitted.append(SimpleNamespace(array=array, placement=self.placement))
        self._viz.events.append("submit")


class FakeVizSession:
    def __init__(self, viz: "FakeViz", config) -> None:
        self._viz = viz
        self.config = config
        self.layers: list[FakeLayer] = []
        self.renders = 0
        self.head_pose_calls = 0
        self.destroyed = 0

    def get_oxr_handles(self):
        return OXR_HANDLES if self.config.mode == FakeViz.DisplayMode.kXr else None

    def add_quad_layer(self, config) -> FakeLayer:
        self.layers.append(FakeLayer(self._viz, config))
        return self.layers[-1]

    def head_pose_now(self):
        if self.config.mode != FakeViz.DisplayMode.kXr:
            raise RuntimeError("head_pose_now: only valid in kXr mode")
        poses = self._viz.head_poses
        pose = poses[min(self.head_pose_calls, len(poses) - 1)] if poses else None
        self.head_pose_calls += 1
        return None if pose is None else self._viz.Pose3D(*pose)

    def render(self):
        for layer in self.layers:
            if layer.submitted and layer.placement is None:
                raise RuntimeError("XR mode requires a placement")
        self.renders += 1
        if self.renders == self._viz.render_fails_on:
            raise RuntimeError("device lost")
        self._viz.events.append("render")
        answers = self._viz.should_render
        return SimpleNamespace(
            should_render=answers[min(self.renders - 1, len(answers) - 1)]
        )

    def should_close(self) -> bool:
        return self.renders == self._viz.closes_after

    def destroy(self) -> None:
        self.destroyed += 1
        self._viz.events.append("viz.destroy")


class FakeViz:
    """Stands in for the ``isaaccapture.viz`` module.

    ``head_poses`` are (position, wxyz) or None, one per frame, the last one
    repeating. ``events`` logs what a run did, in order.
    """

    DisplayMode = SimpleNamespace(kXr="xr", kOffscreen="offscreen")
    PixelFormat = SimpleNamespace(kRGBA8="rgba8")

    def __init__(
        self,
        events: list[str] | None = None,
        *,
        head_poses=(),
        should_render=(True,),
        closes_after: int | None = None,
        create_fails: bool = False,
        render_fails_on: int | None = None,
    ) -> None:
        self.events = [] if events is None else events
        self.head_poses = head_poses
        self.should_render = should_render
        self.closes_after = closes_after
        self.create_fails = create_fails
        self.render_fails_on = render_fails_on
        self.sessions: list[FakeVizSession] = []
        self.VizSession = SimpleNamespace(create=self._create)

    def _create(self, config) -> FakeVizSession:
        if self.create_fails:
            raise RuntimeError("xrGetSystem: no headset")
        self.sessions.append(FakeVizSession(self, config))
        self.events.append("viz.create")
        return self.sessions[-1]

    @property
    def layer(self) -> FakeLayer:
        """The one panel layer of the one session."""
        (session,) = self.sessions
        (layer,) = session.layers
        return layer

    @staticmethod
    def VizSessionConfig() -> SimpleNamespace:
        return SimpleNamespace(
            mode=None,
            app_name="",
            window_width=0,
            window_height=0,
            xr_system_wait_seconds=0,
            required_extensions=[],
        )

    @staticmethod
    def QuadLayerConfig() -> SimpleNamespace:
        return SimpleNamespace(
            name="",
            resolution=None,
            format=None,
            placement=None,
            alpha_blend=False,
            generate_mipmaps=True,
            stereo=False,
        )

    @staticmethod
    def Resolution(width: int, height: int) -> tuple[int, int]:
        return (width, height)

    @staticmethod
    def Pose3D(position, orientation) -> SimpleNamespace:
        return SimpleNamespace(position=tuple(position), orientation=tuple(orientation))

    @staticmethod
    def QuadLayerPlacement(pose, size_meters) -> SimpleNamespace:
        return SimpleNamespace(pose=pose, size_meters=tuple(size_meters))
