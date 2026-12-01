# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The desktop window: the scene around the headset, seen from outside.

A virtual headset stands still where a real one would. The plane is placed
for it exactly as for a real headset (QuadRenderStage._plane), so rotating
the camera swings the picture around it. An orbit camera, moved with the
mouse, looks at the two of them.

- ``OrbitCamera`` is the window's camera.
- ``WindowQuadStage`` draws the scene for it, on its own thread.
- ``DesktopWindow`` owns the GLFW window, on the main thread.
"""

from __future__ import annotations

import logging
import math
import threading
from types import SimpleNamespace

import numpy as np

from ..pipeline.actions import ACTIONS, SOURCE_WINDOW_KEY, Action
from ..pipeline.mailbox import Mailbox
from .quad_stage import QuadRenderStage, _texture_model
from .viewpoint import quat_wxyz

log = logging.getLogger("isaaccapture.televiz.render.window_view")

ORBIT_RAD_PER_PIXEL = 0.008
ZOOM_PER_TICK = 0.9  # distance factor per scroll step
MIN_DISTANCE_M, MAX_DISTANCE_M = 0.1, 50.0
MAX_PITCH_RAD = math.radians(85.0)

#: The virtual headset stands here, level, looking along -z. An identity
#: pose at (0, 1.6, 0) is what a runtime reports before a headset connects,
#: and the Viewpoint ignores it. It is higher above the floor than a person,
#: so that a picture below the head has room before it reaches the floor.
HEAD_POSITION = (0.0, 3.5, 0.0)
#: Its two eyes are this far apart: the Viewpoint anchors, recenters and
#: lazy-locks on a stereo head only.
EYE_SEPARATION_M = 0.064
HEAD_MARKER_RADIUS_M = 0.09

#: Where the camera starts: behind the headset and a little above it,
#: looking past it at the picture.
HOME_TARGET = (0.0, HEAD_POSITION[1], -1.0)
HOME_DISTANCE_M = 3.5
HOME_PITCH_RAD = 0.35

#: The stage looks for a camera move this often while no image arrives.
REDRAW_S = 1.0 / 60.0

#: How long the window waits for events when it has nothing to show.
EVENT_WAIT_S = 0.005


def _head_pose() -> np.ndarray:
    head = np.eye(4)
    head[:3, 3] = HEAD_POSITION
    return head


class OrbitCamera:
    """The window's camera: it looks at a target from a distance. The mouse
    orbits it around the target, moves the target and changes the distance.

    The window's callbacks write it on the main thread and the view stage
    reads it. Axes are OpenXR's: x right, y up, the headset looks along -z."""

    def __init__(
        self,
        width: int,
        height: int,
        fov_deg: float,
        target=HOME_TARGET,
        distance: float = HOME_DISTANCE_M,
        pitch: float = HOME_PITCH_RAD,
    ) -> None:
        self._lock = threading.Lock()
        self._tan_half_fov = math.tan(math.radians(fov_deg) * 0.5)
        self._size = (int(width), int(height))
        self._home = (np.array(target, dtype=np.float64), float(distance), float(pitch))
        self.reset()

    def reset(self) -> None:
        with self._lock:
            target, self._distance, self._pitch = self._home
            self._target = target.copy()
            self._yaw = 0.0

    def orbit(self, dx: float, dy: float) -> None:
        """The scene turns with the pointer, around the target."""
        with self._lock:
            self._yaw -= dx * ORBIT_RAD_PER_PIXEL
            pitch = self._pitch + dy * ORBIT_RAD_PER_PIXEL
            self._pitch = min(MAX_PITCH_RAD, max(-MAX_PITCH_RAD, pitch))

    def pan(self, dx: float, dy: float) -> None:
        """The scene moves with the pointer: the target shifts in the view
        plane."""
        with self._lock:
            R = self._rotation()
            # Metres per pixel at the target's distance.
            step = 2.0 * self._tan_half_fov * self._distance / self._size[1]
            self._target = self._target + (R[:, 1] * dy - R[:, 0] * dx) * step

    def zoom(self, ticks: float) -> None:
        with self._lock:
            distance = self._distance * ZOOM_PER_TICK**ticks
            self._distance = min(MAX_DISTANCE_M, max(MIN_DISTANCE_M, distance))

    def resize(self, width: int, height: int) -> None:
        if width > 0 and height > 0:
            with self._lock:
                self._size = (int(width), int(height))

    def _rotation(self) -> np.ndarray:
        """Camera axes as columns (right, up, back): yaw about +y, then a
        tilt down by the pitch. The caller holds the lock."""
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        return np.array(
            [[cy, -sy * sp, sy * cp], [0.0, cp, sp], [-sy, -cy * sp, cy * cp]]
        )

    def snapshot(self):
        """``(T_xrworld_from_camera, tan(vertical fov / 2), (width, height))``."""
        with self._lock:
            camera = np.eye(4)
            camera[:3, :3] = self._rotation()
            camera[:3, 3] = self._target + camera[:3, 2] * self._distance
            return camera, self._tan_half_fov, self._size


# One thread per window pixel: its ray from the camera, and the nearest of
# the floor, the plane and the headset marker along that ray.
_DRAW_SCENE_KERNEL_SRC = r"""
#define FLOOR_OVER 0.35f  // how much of the floor shows over a picture under it

extern "C" __global__ void draw_scene(
        const unsigned char* __restrict__ tex,  // RGBA8 rows of tex_stride bytes
        const long long tex_stride, const int TW, const int TH,  // TW 0: no image
        const float* __restrict__ cam,    // rotation, row-major, then position
        const float tan_half_fov,
        const float* __restrict__ plane,  // rotation, row-major, centre, size
        const float* __restrict__ head,   // position, forward, radius (0: none)
        unsigned char* __restrict__ out, const int W, const int H) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float vx = (2.0f * (x + 0.5f) / W - 1.0f) * tan_half_fov * W / H;
    const float vy = (1.0f - 2.0f * (y + 0.5f) / H) * tan_half_fov;
    float dx = cam[0] * vx + cam[1] * vy - cam[2];
    float dy = cam[3] * vx + cam[4] * vy - cam[5];
    float dz = cam[6] * vx + cam[7] * vy - cam[8];
    const float inv = rsqrtf(dx * dx + dy * dy + dz * dz);
    dx *= inv; dy *= inv; dz *= inv;
    const float ex = cam[9], ey = cam[10], ez = cam[11];

    // Sky, or the floor (y = 0) with a line every half metre. The floor is
    // drawn from below too, darker, so a camera under it still sees it. It
    // is a reference, not a wall: a picture under it shows through.
    float r = 46.0f, g = 46.0f, b = 56.0f;
    float nearest = 1e30f;
    const float t_floor = fabsf(dy) > 1e-6f ? -ey / dy : -1.0f;
    if (t_floor > 0.0f) {
        const float t = t_floor;
        const float line = 0.012f + 0.0015f * t;  // far lines stay visible
        const bool on_line = fabsf(remainderf(ex + t * dx, 0.5f)) < line
                          || fabsf(remainderf(ez + t * dz, 0.5f)) < line;
        const float lit = ey > 0.0f ? 1.0f : 0.5f;
        r = g = b = 26.0f + lit * (on_line ? 34.0f : 6.0f) / (1.0f + 0.004f * t * t);
        nearest = t;
    } else if (ey > 0.0f && dy <= 0.0f) {
        r = g = b = 26.0f;  // along the horizon
    }

    const float nx = plane[2], ny = plane[5], nz = plane[8];  // the plane's +z
    const float denom = nx * dx + ny * dy + nz * dz;
    if (TW > 0 && fabsf(denom) > 1e-6f) {
        const float ox = plane[9] - ex, oy = plane[10] - ey, oz = plane[11] - ez;
        const float t = (nx * ox + ny * oy + nz * oz) / denom;
        if (t > 0.0f) {
            const float px = t * dx - ox, py = t * dy - oy, pz = t * dz - oz;
            const float u = (plane[0] * px + plane[3] * py + plane[6] * pz) / plane[12] + 0.5f;
            const float v = 0.5f - (plane[1] * px + plane[4] * py + plane[7] * pz) / plane[13];
            if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f) {
                const float fx = fminf(fmaxf(u * TW - 0.5f, 0.0f), TW - 1.0f);
                const float fy = fminf(fmaxf(v * TH - 0.5f, 0.0f), TH - 1.0f);
                const int x0 = (int)fx, y0 = (int)fy;
                const int x1 = min(x0 + 1, TW - 1), y1 = min(y0 + 1, TH - 1);
                const float ax = fx - x0, ay = fy - y0;
                const unsigned char* r0 = tex + (long long)y0 * tex_stride;
                const unsigned char* r1 = tex + (long long)y1 * tex_stride;
                // Seen from behind, the picture is mirrored: dim it.
                const float gain = denom < 0.0f ? 1.0f : 0.45f;
                float c[3];
                for (int k = 0; k < 3; ++k) {
                    const float top = r0[4 * x0 + k] * (1.0f - ax) + r0[4 * x1 + k] * ax;
                    const float bot = r1[4 * x0 + k] * (1.0f - ax) + r1[4 * x1 + k] * ax;
                    c[k] = gain * (top * (1.0f - ay) + bot * ay);
                }
                if (t < nearest) {
                    r = c[0]; g = c[1]; b = c[2];
                    nearest = t;
                } else {  // through the floor: its grid stays over the picture
                    r = FLOOR_OVER * r + (1.0f - FLOOR_OVER) * c[0];
                    g = FLOOR_OVER * g + (1.0f - FLOOR_OVER) * c[1];
                    b = FLOOR_OVER * b + (1.0f - FLOOR_OVER) * c[2];
                }
            }
        }
    }

    // The headset: a ball, and three smaller ones the way it faces. A
    // ball right in front of the camera is left out.
    const float R = head[6];
    const float hx = ex - head[0], hy = ey - head[1], hz = ez - head[2];
    if (R > 0.0f) {
        for (int k = 0; k < 4; ++k) {
            const float along = k == 0 ? 0.0f : R * (1.0f + 0.9f * k);
            const float rad = k == 0 ? R : R * (0.45f - 0.07f * k);
            const float cx = hx - along * head[3], cy = hy - along * head[4],
                        cz = hz - along * head[5];
            const float half_b = cx * dx + cy * dy + cz * dz;
            const float disc = half_b * half_b - (cx * cx + cy * cy + cz * cz - rad * rad);
            if (disc <= 0.0f) continue;
            const float t = -half_b - sqrtf(disc);
            if (t <= 4.0f * R || t >= nearest) continue;  // too near to read
            // Lit from the camera: brightest where the surface faces it.
            const float facing = -((cx + t * dx) * dx + (cy + t * dy) * dy + (cz + t * dz) * dz) / rad;
            r = g = b = 70.0f + 150.0f * fmaxf(facing, 0.0f);
            nearest = t;
        }
    }
    unsigned char* o = out + 4 * ((long long)y * W + x);
    o[0] = (unsigned char)(r + 0.5f);
    o[1] = (unsigned char)(g + 0.5f);
    o[2] = (unsigned char)(b + 0.5f);
    o[3] = 255;
}
"""


class SceneRaycaster:
    """Draws the floor, the plane and the headset marker, as the camera
    sees them, into an RGBA8 image."""

    def __init__(self) -> None:
        import cupy as cp

        self._cp = cp
        self._kernel = cp.RawKernel(_DRAW_SCENE_KERNEL_SRC, "draw_scene")
        self._out = None
        self._out_key = None

    def own(self, color, stream: int):
        """A copy of the camera image for this stage to keep. The camera
        reuses its buffers, and the window redraws between images. The copy
        runs on the producer's stream, after its writes."""
        cp = self._cp
        with color.device:
            producer = (
                cp.cuda.ExternalStream(stream, color.device.id)
                if stream
                else cp.cuda.Stream.null
            )
            with producer:
                owned = color.copy()
            producer.synchronize()
        return owned

    def draw(self, texture, plane, camera, tan_half_fov, size, head=None) -> np.ndarray:
        """``texture`` is an (H, W, 4) uint8 device array and ``plane`` is
        ``(centre, rotation, size_meters)``; both None leaves the plane out.
        ``head`` is the headset's pose, for its marker. Returns a host
        image, top row first."""
        cp = self._cp
        width, height = size
        cam32 = np.concatenate([camera[:3, :3].ravel(), camera[:3, 3]])
        head32 = np.zeros(7)
        if head is not None:
            head32[:3], head32[3:6] = head[:3, 3], -head[:3, 2]
            head32[6] = HEAD_MARKER_RADIUS_M
        # Everything runs on the image's GPU: a kernel launched on another
        # one would read memory that GPU cannot reach.
        with cp.cuda.Device() if texture is None else texture.device:
            key = (cp.cuda.Device().id, height, width)
            if self._out_key != key:
                self._out = cp.empty((height, width, 4), dtype=cp.uint8)
                self._out_key = key
            if texture is None or plane is None:
                texture = cp.zeros((1, 1, 4), dtype=cp.uint8)
                plane32 = np.zeros(14)
                tex_w = tex_h = 0
            else:
                centre, rotation, size_meters = plane
                plane32 = np.concatenate(
                    [np.asarray(rotation).ravel(), centre, size_meters]
                )
                tex_h, tex_w = texture.shape[:2]
            self._kernel(
                ((width + 15) // 16, (height + 15) // 16, 1),
                (16, 16, 1),
                (
                    texture,
                    np.int64(texture.strides[0]),
                    np.int32(tex_w),
                    np.int32(tex_h),
                    cp.asarray(cam32, dtype=cp.float32),
                    np.float32(tan_half_fov),
                    cp.asarray(plane32, dtype=cp.float32),
                    cp.asarray(head32, dtype=cp.float32),
                    self._out,
                    np.int32(width),
                    np.int32(height),
                ),
            )
            return cp.asnumpy(self._out)


def _eye_views(head: np.ndarray) -> list:
    """The virtual headset's two eyes, as an OpenXR runtime reports views."""
    orientation = quat_wxyz(head[:3, :3])
    half = 0.5 * EYE_SEPARATION_M * head[:3, 0]
    return [
        SimpleNamespace(
            pose=SimpleNamespace(
                position=tuple(head[:3, 3] + side * half), orientation=orientation
            )
        )
        for side in (-1.0, 1.0)
    ]


_NO_SESSION = SimpleNamespace(is_xr_mode=lambda: False)


class WindowQuadStage(QuadRenderStage):
    """QuadRenderStage for the desktop window: the same join and the same
    plane, placed for the virtual headset, drawn here for the orbit camera
    and handed to the window."""

    def __init__(
        self,
        frames_in: Mailbox,
        pose_in: Mailbox,
        viewpoint,
        camera: OrbitCamera,
        images_out: Mailbox,  # host RGBA8 images for DesktopWindow
        *,
        distance_m: float = 2.0,
        anchor_eye: str = "left",
    ) -> None:
        super().__init__(
            _NO_SESSION,
            frames_in,
            pose_in,
            viewpoint,
            distance_m=distance_m,
            anchor_eye=anchor_eye,
        )
        self._camera = camera
        self._head = _head_pose()
        self._images_out = images_out
        self._raycaster = None
        self._texture = None  # this stage's copy of the newest camera image
        self._drawn = None  # what the last published image was drawn from

    def setup(self) -> None:
        super().setup()
        self._raycaster = SceneRaycaster()

    def step(self) -> bool:
        self._joined.wait_newer(self._joined_version, timeout=REDRAW_S)
        self.mark_work_start()
        self._take_join()
        camera, tan_half_fov, size = self._camera.snapshot()
        views = self._resolve_views(_eye_views(self._head))
        fresh = self._unsubmitted
        plane = None
        if self._pending is not None:
            frame, T_map_from_cam, *_ = self._pending
            if fresh:
                self._texture = self._raycaster.own(frame.color, frame.stream)
            plane = self._plane(views, _texture_model(frame), T_map_from_cam)
        drawn = (
            self._joined_version,
            camera.tobytes(),
            tan_half_fov,
            size,
            None if plane is None else np.concatenate(plane, axis=None).tobytes(),
        )
        if drawn != self._drawn:
            # Nothing is drawn while the image, the camera and the plane rest.
            self._drawn = drawn
            self._images_out.publish(
                self._raycaster.draw(
                    self._texture, plane, camera, tan_half_fov, size, self._head
                )
            )
        if not fresh:
            return False  # the same camera image, redrawn or not
        self._unsubmitted = False
        self.last_timestamp_ns = frame.timestamp_ns
        self.last_host_recv_ns = frame.host_recv_ns
        return True

    def stats_extra(self):
        return self._join_stats()


_GL_COLOR_BUFFER_BIT = 0x4000
_GL_UNPACK_ALIGNMENT = 0x0CF5
_GL_RGBA = 0x1908
_GL_UNSIGNED_BYTE = 0x1401


def _load_gl():
    """The system OpenGL library, with the few calls that show an image."""
    import ctypes
    import ctypes.util

    gl = ctypes.CDLL(ctypes.util.find_library("GL") or "libGL.so.1")
    gl.glViewport.argtypes = (ctypes.c_int,) * 4
    gl.glClear.argtypes = (ctypes.c_uint,)
    gl.glPixelStorei.argtypes = (ctypes.c_uint, ctypes.c_int)
    gl.glRasterPos2f.argtypes = (ctypes.c_float, ctypes.c_float)
    gl.glPixelZoom.argtypes = (ctypes.c_float, ctypes.c_float)
    gl.glDrawPixels.argtypes = (
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
    )
    gl.glGetError.restype = ctypes.c_uint
    return gl


class DesktopWindow:
    """The GLFW window. Every method runs on the main thread, as GLFW
    requires: ``open``, then ``tick`` repeatedly, then ``close``."""

    def __init__(
        self,
        camera: OrbitCamera,
        images_in: Mailbox,
        title: str = "televiz",
        egl_only: bool = False,
    ):
        """``egl_only``: take no window whose context is not from EGL, as a
        camera that draws with an EGL context of its own needs."""
        self.camera = camera
        self.images = images_in
        self._title = title
        self._egl_only = egl_only
        self._glfw = None
        self._gl = None
        self._window = None
        self._seen = 0
        self._image = None  # the last image shown, for a repaint
        self._gesture = None  # the camera move the held button makes
        self._last_xy = None
        self._gl_checked = False

    def open(self) -> None:
        """Raises RuntimeError, with nothing left open, if there is no
        window to be had."""
        try:
            import glfw
        except ImportError as exc:
            raise RuntimeError("display.mode window needs the glfw package") from exc
        if not glfw.init():
            raise RuntimeError("display.mode window needs a desktop session")
        self._glfw = glfw
        try:
            self._open_window(glfw)
        except Exception as exc:
            self.close()
            if isinstance(exc, OSError):  # no libGL to load
                raise RuntimeError(
                    f"display.mode window needs the system OpenGL library: {exc}"
                ) from exc
            raise

    def _open_window(self, glfw) -> None:
        _, _, (width, height) = self.camera.snapshot()
        # glDrawPixels needs a context of the old fixed-function kind.
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
        # From EGL first, where a drawn camera's renderer takes its own
        # context: libglvnd refuses an EGL context while a GLX one of
        # NVIDIA's driver is current, on any thread. So a drawn camera gets
        # no window from GLX.
        apis = [glfw.EGL_CONTEXT_API]
        if not self._egl_only:
            apis.append(glfw.NATIVE_CONTEXT_API)
        for api in apis:
            glfw.window_hint(glfw.CONTEXT_CREATION_API, api)
            self._window = glfw.create_window(width, height, self._title, None, None)
            if self._window:
                break
        if not self._window:
            if self._egl_only:
                raise RuntimeError(
                    "display.mode window could not create a window with an EGL "
                    "context, the only kind a drawn camera can run beside"
                )
            raise RuntimeError("display.mode window could not create a window")
        glfw.make_context_current(self._window)
        # The view stage paces the images. Waiting for the display here
        # could block on a hidden window and stop the main loop.
        glfw.swap_interval(0)
        self._gl = _load_gl()
        self.camera.resize(*glfw.get_framebuffer_size(self._window))
        glfw.set_framebuffer_size_callback(
            self._window, lambda _w, width, height: self.camera.resize(width, height)
        )
        glfw.set_mouse_button_callback(self._window, self._on_button)
        glfw.set_cursor_pos_callback(self._window, self._on_cursor)
        glfw.set_scroll_callback(self._window, lambda _w, _dx, dy: self.camera.zoom(dy))
        glfw.set_key_callback(self._window, self._on_key)
        # Uncovered or restored: the window system asks for a repaint.
        glfw.set_window_refresh_callback(self._window, lambda _w: self._show())
        glfw.set_window_focus_callback(self._window, self._on_focus)
        log.info(
            "window: left-drag orbits, right-drag pans, scroll zooms, R or the "
            "middle button resets the view, space recenters"
        )

    def tick(self) -> bool:
        """Handle input and show the newest image. False once the window is
        closed."""
        glfw = self._glfw
        glfw.wait_events_timeout(EVENT_WAIT_S)
        if glfw.window_should_close(self._window):
            return False
        got = self.images.latest()
        if got is not None and got[1] != self._seen:
            self._image, self._seen = got
            self._show()
        return True

    def close(self) -> None:
        if self._glfw is None:
            return
        if self._window:
            self._glfw.destroy_window(self._window)
        self._glfw.terminate()
        self._glfw = self._window = None

    def _show(self) -> None:
        image = self._image
        gl = self._gl
        fb_w, fb_h = self._glfw.get_framebuffer_size(self._window)
        if image is None or fb_w <= 0 or fb_h <= 0:
            return  # nothing yet, or minimized: repainted when restored
        height, width = image.shape[:2]
        # OpenGL's rows start at the bottom. The zoom covers the frames
        # drawn for the previous size while the window is being resized.
        flipped = np.ascontiguousarray(image[::-1])
        gl.glViewport(0, 0, fb_w, fb_h)
        gl.glClear(_GL_COLOR_BUFFER_BIT)
        gl.glPixelStorei(_GL_UNPACK_ALIGNMENT, 1)
        gl.glRasterPos2f(-1.0, -1.0)
        gl.glPixelZoom(fb_w / width, fb_h / height)
        gl.glDrawPixels(width, height, _GL_RGBA, _GL_UNSIGNED_BYTE, flipped.ctypes.data)
        if not self._gl_checked:
            self._gl_checked = True
            error = gl.glGetError()
            if error:
                log.warning("window: OpenGL reported error 0x%04x drawing", error)
        self._glfw.swap_buffers(self._window)

    def _on_button(self, _window, button, action, _mods) -> None:
        glfw = self._glfw
        if button == glfw.MOUSE_BUTTON_MIDDLE:
            if action == glfw.PRESS:
                self.camera.reset()
            return
        gestures = {
            glfw.MOUSE_BUTTON_LEFT: self.camera.orbit,
            glfw.MOUSE_BUTTON_RIGHT: self._pan,
        }
        if button not in gestures:
            return
        if action == glfw.PRESS:
            self._gesture = gestures[button]
        else:
            # The other button may still be held: its move goes on.
            held = [
                move
                for other, move in gestures.items()
                if other != button
                and glfw.get_mouse_button(self._window, other) == glfw.PRESS
            ]
            self._gesture = held[0] if held else None
        self._last_xy = None

    def _pan(self, dx: float, dy: float) -> None:
        """Pan by a pointer move. GLFW gives the move in screen coordinates
        and the camera pans in the framebuffer's pixels, which a scaled
        display has more of."""
        glfw = self._glfw
        window_height = glfw.get_window_size(self._window)[1]
        pixels_high = glfw.get_framebuffer_size(self._window)[1]
        scale = pixels_high / window_height if window_height > 0 else 1.0
        self.camera.pan(dx * scale, dy * scale)

    def _on_focus(self, _window, focused) -> None:
        if not focused:
            # A release outside the window is never seen.
            self._gesture = None
            self._last_xy = None

    def _on_cursor(self, _window, x, y) -> None:
        if self._gesture is None:
            return
        if self._last_xy is not None:
            self._gesture(x - self._last_xy[0], y - self._last_xy[1])
        self._last_xy = (x, y)

    def _on_key(self, _window, key, _scancode, action, _mods) -> None:
        glfw = self._glfw
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_SPACE:
            ACTIONS.post(Action.RECENTER, SOURCE_WINDOW_KEY)
        elif key == glfw.KEY_R:
            self.camera.reset()
