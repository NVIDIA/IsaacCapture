# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Bit-exact GPU/CPU perspective cropping for FISHEYE624, KB4, PINHOLE, and RATIONAL_POLYNOMIAL cameras.

Provides batched FP64 inverse distortion (``fisheye_unproject_torch``,
``rational_unproject_torch``), batched virtual-camera geometry computation
(``compute_perspective_crop_params_batch``), fused Warp kernels
(``_fisheye_perspective_crop_u8_kernel``, ``_rational_perspective_crop_u8_kernel``)
plus pure-PyTorch fallbacks implementing exact OpenCV 5-bit fixed-point bilinear
interpolation with fused BGR-to-RGB conversion and fused right-hand horizontal
flip, and a chunked high-level entry point (``crop_chunk_gpu``).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from inference.camera.camera_models import (
    CameraModel,
    _FISHEYE624_TOLERANCE,
    _KB4_MAX_PIXEL_ERROR,
    _MAX_INVERSE_ITERATIONS,
    _FisheyeCamera,
    _PerspectiveCamera,
    create_perspective_remap,
)
from inference.preprocessing.crop import IMG_SIZE
from inference.preprocessing.mirroring import mirror_full_image_camera_horizontal

try:
    import warp as wp
except ImportError:  # pragma: no cover - warp is optional in CPU-only builds
    wp = None

log = logging.getLogger(__name__)

_CAMERA_MODEL_PINHOLE = 0
_CAMERA_MODEL_KB4 = 1
_CAMERA_MODEL_FISHEYE624 = 2
_CAMERA_MODEL_RATIONAL_POLYNOMIAL = 3

_FAST_CAMERA_MODEL_IDS = {
    "PINHOLE": _CAMERA_MODEL_PINHOLE,
    "KB4": _CAMERA_MODEL_KB4,
    "FISHEYE624": _CAMERA_MODEL_FISHEYE624,
    "RATIONAL_POLYNOMIAL": _CAMERA_MODEL_RATIONAL_POLYNOMIAL,
}

# Tighter internal Newton step thresholds than CPU tolerances so both solvers
# reach machine-precision roots (< 1e-12 agreement with scipy.optimize.newton).
_TANGENTIAL_STEP_EPS = 1e-12
_RADIAL_STEP_EPS = 1e-13
_RATIONAL_ACCEPT_TOL_PX = 1e-6
_RATIONAL_TIGHT_TOL_PX = 1e-12
_RATIONAL_LINESEARCH_ITERS = 20
_F64_EPS = float(np.finfo(np.float64).eps)

# Cap per-batch tensor memory in the pure-PyTorch fallback.
_TORCH_CROP_SUBBATCH = 64


if wp is not None:
    _WP_CAMERA_MODEL_PINHOLE = wp.constant(_CAMERA_MODEL_PINHOLE)
    _WP_MAX_INVERSE_ITERATIONS = wp.constant(_MAX_INVERSE_ITERATIONS)
    _WP_RATIONAL_LINESEARCH_ITERS = wp.constant(_RATIONAL_LINESEARCH_ITERS)
    _WP_RATIONAL_ACCEPT_TOL = wp.constant(wp.float64(_RATIONAL_ACCEPT_TOL_PX))
    _WP_RATIONAL_TIGHT_TOL = wp.constant(wp.float64(_RATIONAL_TIGHT_TOL_PX))
    _WP_F64_EPS = wp.constant(wp.float64(_F64_EPS))
    _WP_RATIONAL_DISK_SHRINK = wp.constant(wp.float64(0.9))
    _WP_TILT_EPS = wp.constant(wp.float64(1e-12))

    @wp.func
    def _perspective_crop_ray(
        rotations: wp.array3d(dtype=wp.float64),
        focal_lengths: wp.array(dtype=wp.float64),
        flip_x: wp.array(dtype=wp.int32),
        job_idx: wp.int32,
        out_y: wp.int32,
        out_x: wp.int32,
        side: wp.int32,
    ) -> wp.vec3d:
        """Compute rotated source-camera ray for one crop pixel with optional horizontal flip."""
        gx = out_x
        if flip_x[job_idx] != 0:
            gx = side - 1 - out_x
        center = wp.float64(side - 1) / wp.float64(2.0)
        focal_length = focal_lengths[job_idx]
        cx = (wp.float64(gx) - center) / focal_length
        cy = (wp.float64(out_y) - center) / focal_length
        rx = (
            cx * rotations[job_idx, 0, 0]
            + cy * rotations[job_idx, 0, 1]
            + rotations[job_idx, 0, 2]
        )
        ry = (
            cx * rotations[job_idx, 1, 0]
            + cy * rotations[job_idx, 1, 1]
            + rotations[job_idx, 1, 2]
        )
        rz = (
            cx * rotations[job_idx, 2, 0]
            + cy * rotations[job_idx, 2, 1]
            + rotations[job_idx, 2, 2]
        )
        return wp.vec3d(rx, ry, rz)

    @wp.func
    def _sample_bgr_to_rgb_q5(
        src_images: wp.array4d(dtype=wp.uint8),
        frame_idx: wp.int32,
        src_h: wp.int32,
        src_w: wp.int32,
        u: wp.float64,
        v: wp.float64,
    ) -> wp.vec3i:
        """Clean-room Q.5 fixed-point bilinear BGR->RGB sample matching cv2.remap(INTER_LINEAR)."""
        # Match create_perspective_remap's float32 cast before OpenCV remap.
        uf = wp.float32(u)
        vf = wp.float32(v)
        if (
            not wp.isfinite(uf)
            or not wp.isfinite(vf)
            or uf < wp.float32(-2.0)
            or uf > wp.float32(src_w + 2)
            or vf < wp.float32(-2.0)
            or vf > wp.float32(src_h + 2)
        ):
            return wp.vec3i(0, 0, 0)

        iu = wp.int32(wp.rint(uf * wp.float32(32.0)))
        iv = wp.int32(wp.rint(vf * wp.float32(32.0)))
        x0 = iu >> 5
        y0 = iv >> 5
        fx_i = iu & 31
        fy_i = iv & 31
        x1 = x0 + 1
        y1 = y0 + 1

        w00 = (32 - fx_i) * (32 - fy_i)
        w01 = fx_i * (32 - fy_i)
        w10 = (32 - fx_i) * fy_i
        w11 = fx_i * fy_i

        in_x0 = x0 >= 0 and x0 < src_w
        in_x1 = x1 >= 0 and x1 < src_w
        in_y0 = y0 >= 0 and y0 < src_h
        in_y1 = y1 >= 0 and y1 < src_h

        r00 = wp.int32(0)
        g00 = wp.int32(0)
        b00 = wp.int32(0)
        if in_y0 and in_x0:
            b00 = wp.int32(src_images[frame_idx, y0, x0, 0])
            g00 = wp.int32(src_images[frame_idx, y0, x0, 1])
            r00 = wp.int32(src_images[frame_idx, y0, x0, 2])

        r01 = wp.int32(0)
        g01 = wp.int32(0)
        b01 = wp.int32(0)
        if in_y0 and in_x1:
            b01 = wp.int32(src_images[frame_idx, y0, x1, 0])
            g01 = wp.int32(src_images[frame_idx, y0, x1, 1])
            r01 = wp.int32(src_images[frame_idx, y0, x1, 2])

        r10 = wp.int32(0)
        g10 = wp.int32(0)
        b10 = wp.int32(0)
        if in_y1 and in_x0:
            b10 = wp.int32(src_images[frame_idx, y1, x0, 0])
            g10 = wp.int32(src_images[frame_idx, y1, x0, 1])
            r10 = wp.int32(src_images[frame_idx, y1, x0, 2])

        r11 = wp.int32(0)
        g11 = wp.int32(0)
        b11 = wp.int32(0)
        if in_y1 and in_x1:
            b11 = wp.int32(src_images[frame_idx, y1, x1, 0])
            g11 = wp.int32(src_images[frame_idx, y1, x1, 1])
            r11 = wp.int32(src_images[frame_idx, y1, x1, 2])

        out_r = (r00 * w00 + r01 * w01 + r10 * w10 + r11 * w11 + 512) >> 10
        out_g = (g00 * w00 + g01 * w01 + g10 * w10 + g11 * w11 + 512) >> 10
        out_b = (b00 * w00 + b01 * w01 + b10 * w10 + b11 * w11 + 512) >> 10
        return wp.vec3i(out_r, out_g, out_b)

    @wp.func
    def _rational_distort_xy(
        x: wp.float64,
        y: wp.float64,
        c0: wp.vec4d,
        c1: wp.vec4d,
        c2: wp.vec4d,
    ) -> wp.vec4d:
        """Compute OpenCV rational+tangential+prism (xd, yd, radial, radial_derivative)."""
        one = wp.float64(1.0)
        two = wp.float64(2.0)
        three = wp.float64(3.0)
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r2 * r2 * r2
        k1, k2, p1, p2 = c0[0], c0[1], c0[2], c0[3]
        k3, k4, k5, k6 = c1[0], c1[1], c1[2], c1[3]
        s1, s2, s3, s4 = c2[0], c2[1], c2[2], c2[3]
        numerator = one + k1 * r2 + k2 * r4 + k3 * r6
        denominator = one + k4 * r2 + k5 * r4 + k6 * r6
        if denominator == wp.float64(0.0) or not wp.isfinite(denominator):
            nan64 = wp.float64(wp.nan)
            return wp.vec4d(nan64, nan64, nan64, nan64)
        radial = numerator / denominator
        radial_derivative = (
            (k1 + two * k2 * r2 + three * k3 * r4) * denominator
            - numerator * (k4 + two * k5 * r2 + three * k6 * r4)
        ) / (denominator * denominator)
        xd = x * radial + two * p1 * x * y + p2 * (r2 + two * x * x) + s1 * r2 + s2 * r4
        yd = y * radial + p1 * (r2 + two * y * y) + two * p2 * x * y + s3 * r2 + s4 * r4
        return wp.vec4d(xd, yd, radial, radial_derivative)

    @wp.func
    def _rational_distort_jacobian(
        x: wp.float64,
        y: wp.float64,
        r2: wp.float64,
        radial: wp.float64,
        radial_derivative: wp.float64,
        c0: wp.vec4d,
        c2: wp.vec4d,
    ) -> wp.vec4d:
        """Compute analytic 2x2 distortion Jacobian (jxx, jxy, jyx, jyy)."""
        two = wp.float64(2.0)
        four = wp.float64(4.0)
        six = wp.float64(6.0)
        p1, p2 = c0[2], c0[3]
        s1, s2, s3, s4 = c2[0], c2[1], c2[2], c2[3]
        cross = two * x * y * radial_derivative + two * p1 * x + two * p2 * y
        prism_x = two * s1 + four * s2 * r2
        prism_y = two * s3 + four * s4 * r2
        jxx = (
            radial
            + two * x * x * radial_derivative
            + two * p1 * y
            + six * p2 * x
            + prism_x * x
        )
        jxy = cross + prism_x * y
        jyx = cross + prism_y * x
        jyy = (
            radial
            + two * y * y * radial_derivative
            + six * p1 * y
            + two * p2 * x
            + prism_y * y
        )
        return wp.vec4d(jxx, jxy, jyx, jyy)

    @wp.func
    def _project_rational_ray_vec(
        ray_x: wp.float64,
        ray_y: wp.float64,
        z: wp.float64,
        intrinsics: wp.vec4d,
        c0: wp.vec4d,
        c1: wp.vec4d,
        c2: wp.vec4d,
        tilt: wp.vec4d,
        max_radius_squared: wp.float64,
    ) -> wp.vec2d:
        """Project one ray through OpenCV's 14-term rational model, matching camera_models._project_rational_ray."""
        zero = wp.float64(0.0)
        invalid = wp.vec2d(wp.float64(wp.nan), wp.float64(wp.nan))
        if (
            not wp.isfinite(ray_x)
            or not wp.isfinite(ray_y)
            or not wp.isfinite(z)
            or z <= zero
        ):
            return invalid
        x = ray_x / z
        y = ray_y / z
        r2 = x * x + y * y
        if wp.isfinite(max_radius_squared) and not (r2 < max_radius_squared):
            return invalid
        dist = _rational_distort_xy(x, y, c0, c1, c2)
        xd, yd, radial, radial_derivative = dist[0], dist[1], dist[2], dist[3]
        if not wp.isfinite(xd) or not wp.isfinite(yd):
            return invalid
        jac = _rational_distort_jacobian(x, y, r2, radial, radial_derivative, c0, c2)
        jxx, jxy, jyx, jyy = jac[0], jac[1], jac[2], jac[3]
        sin_x, sin_y, cos_x, cos_y = tilt[0], tilt[1], tilt[2], tilt[3]
        fx, fy, cx, cy = intrinsics[0], intrinsics[1], intrinsics[2], intrinsics[3]
        tilt_z = sin_y * xd - cos_y * sin_x * yd + cos_y * cos_x
        if tilt_z == zero:
            return invalid
        u = (cos_x * xd / tilt_z) * fx + cx
        v = ((cos_y * yd - sin_x * sin_y * xd) / tilt_z) * fy + cy
        determinant = (
            (jxx * jyy - jxy * jyx)
            * ((cos_x * cos_y) * (cos_x * cos_y))
            / (tilt_z * tilt_z * tilt_z)
            * (fx / z)
            * (fy / z)
        )
        if (
            not wp.isfinite(determinant)
            or determinant <= zero
            or not wp.isfinite(u)
            or not wp.isfinite(v)
        ):
            return invalid
        return wp.vec2d(u, v)

    @wp.func
    def _rational_newton_attempt(
        x_init: wp.float64,
        y_init: wp.float64,
        target_u: wp.float64,
        target_v: wp.float64,
        intrinsics: wp.vec4d,
        c0: wp.vec4d,
        c1: wp.vec4d,
        c2: wp.vec4d,
        tilt: wp.vec4d,
        max_radius_squared: wp.float64,
    ) -> wp.vec3d:
        """Damped 2x2 Newton solver for rational unprojection; returns (x, y, err)."""
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        half = wp.float64(0.5)
        sin_x, sin_y, cos_x, cos_y = tilt[0], tilt[1], tilt[2], tilt[3]
        fx, fy, cx, cy = intrinsics[0], intrinsics[1], intrinsics[2], intrinsics[3]

        x = x_init
        y = y_init

        for _ in range(_WP_MAX_INVERSE_ITERATIONS):
            r2 = x * x + y * y
            if not wp.isfinite(r2) or (
                wp.isfinite(max_radius_squared) and not (r2 < max_radius_squared)
            ):
                break
            dist = _rational_distort_xy(x, y, c0, c1, c2)
            xd, yd, radial, radial_derivative = dist[0], dist[1], dist[2], dist[3]
            if not wp.isfinite(xd) or not wp.isfinite(yd):
                break
            tilt_z = sin_y * xd - cos_y * sin_x * yd + cos_y * cos_x
            if tilt_z == zero or not wp.isfinite(tilt_z):
                break
            tx = cos_x * xd / tilt_z
            ty = (cos_y * yd - sin_x * sin_y * xd) / tilt_z
            u = tx * fx + cx
            v = ty * fy + cy
            res_u = u - target_u
            res_v = v - target_v
            if not wp.isfinite(res_u) or not wp.isfinite(res_v):
                break
            err = wp.max(wp.abs(res_u), wp.abs(res_v))
            if err <= _WP_RATIONAL_TIGHT_TOL:
                break

            jac = _rational_distort_jacobian(
                x, y, r2, radial, radial_derivative, c0, c2
            )
            jxx, jxy, jyx, jyy = jac[0], jac[1], jac[2], jac[3]
            t_xx = (cos_x - tx * sin_y) / tilt_z
            t_xy = (tx * cos_y * sin_x) / tilt_z
            t_yx = (-sin_x * sin_y - ty * sin_y) / tilt_z
            t_yy = (cos_y + ty * cos_y * sin_x) / tilt_z
            ju_x = fx * (t_xx * jxx + t_xy * jyx)
            ju_y = fx * (t_xx * jxy + t_xy * jyy)
            jv_x = fy * (t_yx * jxx + t_yy * jyx)
            jv_y = fy * (t_yx * jxy + t_yy * jyy)
            det = ju_x * jv_y - ju_y * jv_x
            if not wp.isfinite(det) or det <= _WP_F64_EPS:
                break

            step_x = (jv_y * res_u - ju_y * res_v) / det
            step_y = (ju_x * res_v - jv_x * res_u) / det
            if not wp.isfinite(step_x) or not wp.isfinite(step_y):
                break

            scale = one
            improved = wp.int32(0)
            for _ in range(_WP_RATIONAL_LINESEARCH_ITERS):
                cand_x = x - step_x * scale
                cand_y = y - step_y * scale
                trial = _project_rational_ray_vec(
                    cand_x,
                    cand_y,
                    one,
                    intrinsics,
                    c0,
                    c1,
                    c2,
                    tilt,
                    max_radius_squared,
                )
                if wp.isfinite(trial[0]) and wp.isfinite(trial[1]):
                    trial_err = wp.max(
                        wp.abs(trial[0] - target_u), wp.abs(trial[1] - target_v)
                    )
                    if trial_err < err:
                        x = cand_x
                        y = cand_y
                        improved = wp.int32(1)
                        break
                scale = scale * half

            if improved == wp.int32(0):
                break

        # Validate the final point through _project_rational_ray_vec so a folded
        # branch (det <= 0) or out-of-domain ray never suppresses Attempt 2.
        chk = _project_rational_ray_vec(
            x, y, one, intrinsics, c0, c1, c2, tilt, max_radius_squared
        )
        if not wp.isfinite(chk[0]) or not wp.isfinite(chk[1]):
            return wp.vec3d(x, y, wp.float64(wp.nan))
        final_err = wp.max(wp.abs(chk[0] - target_u), wp.abs(chk[1] - target_v))
        return wp.vec3d(x, y, final_err)

    @wp.kernel(enable_backward=False)
    def _rational_unproject_kernel(
        pixels: wp.array2d(dtype=wp.float64),
        intrinsics: wp.vec4d,
        c0: wp.vec4d,
        c1: wp.vec4d,
        c2: wp.vec4d,
        tilt: wp.vec4d,
        max_radius_squared: wp.float64,
        max_inverse_radius: wp.float64,
        out_rays: wp.array2d(dtype=wp.float64),
    ):
        """Batched FP64 inverse rational projection matching _PerspectiveCamera.unproject."""
        i = wp.tid()
        nan64 = wp.float64(wp.nan)
        one = wp.float64(1.0)
        zero = wp.float64(0.0)

        u = pixels[i, 0]
        v = pixels[i, 1]
        if not wp.isfinite(u) or not wp.isfinite(v):
            out_rays[i, 0] = nan64
            out_rays[i, 1] = nan64
            out_rays[i, 2] = nan64
            return

        fx, fy, cx, cy = intrinsics[0], intrinsics[1], intrinsics[2], intrinsics[3]
        tx = (u - cx) / fx
        ty = (v - cy) / fy
        norm_r = wp.sqrt(tx * tx + ty * ty)
        if not wp.isfinite(norm_r) or (
            wp.isfinite(max_inverse_radius) and norm_r > max_inverse_radius
        ):
            out_rays[i, 0] = nan64
            out_rays[i, 1] = nan64
            out_rays[i, 2] = nan64
            return

        # Attempt 1: closed-form tilt-inverted pinhole start clamped inside physical disk.
        # Because w_inv * tilt_z = cos_x * cos_y and valid rays require tilt_z > 0,
        # w_inv must match sign(cos_x * cos_y).
        sin_x, sin_y, cos_x, cos_y = tilt[0], tilt[1], tilt[2], tilt[3]
        cos_xy = cos_x * cos_y
        w_inv = -cos_x * sin_y * tx + sin_x * ty + one
        if (
            wp.isfinite(w_inv)
            and wp.abs(w_inv) > _WP_TILT_EPS
            and (w_inv * cos_xy) > zero
        ):
            x0 = (cos_y * tx) / w_inv
            y0 = (sin_x * sin_y * tx + cos_x * ty) / w_inv
        else:
            x0 = tx
            y0 = ty
        r2_0 = x0 * x0 + y0 * y0
        if not wp.isfinite(r2_0):
            x0 = zero
            y0 = zero
        elif wp.isfinite(max_radius_squared) and r2_0 >= max_radius_squared:
            shrink = wp.sqrt(_WP_RATIONAL_DISK_SHRINK * max_radius_squared / r2_0)
            x0 = x0 * shrink
            y0 = y0 * shrink

        sol = _rational_newton_attempt(
            x0, y0, u, v, intrinsics, c0, c1, c2, tilt, max_radius_squared
        )
        x = sol[0]
        y = sol[1]
        err = sol[2]

        # Attempt 2: restart from (0, 0) when cos_x * cos_y > 0 (where tilt_z > 0
        # and det > 0), or disk-clamped pinhole (tx, ty) otherwise.
        if not wp.isfinite(err) or err > _WP_RATIONAL_ACCEPT_TOL:
            if cos_xy > zero:
                x_alt = zero
                y_alt = zero
            else:
                x_alt = tx
                y_alt = ty
                r2_alt = x_alt * x_alt + y_alt * y_alt
                if not wp.isfinite(r2_alt):
                    x_alt = zero
                    y_alt = zero
                elif wp.isfinite(max_radius_squared) and r2_alt >= max_radius_squared:
                    shrink_alt = wp.sqrt(
                        _WP_RATIONAL_DISK_SHRINK * max_radius_squared / r2_alt
                    )
                    x_alt = x_alt * shrink_alt
                    y_alt = y_alt * shrink_alt
            sol2 = _rational_newton_attempt(
                x_alt, y_alt, u, v, intrinsics, c0, c1, c2, tilt, max_radius_squared
            )
            if wp.isfinite(sol2[2]) and (not wp.isfinite(err) or sol2[2] < err):
                x = sol2[0]
                y = sol2[1]
                err = sol2[2]

        if not wp.isfinite(err) or err > _WP_RATIONAL_ACCEPT_TOL:
            out_rays[i, 0] = nan64
            out_rays[i, 1] = nan64
            out_rays[i, 2] = nan64
            return

        max_abs = wp.max(wp.max(wp.abs(x), wp.abs(y)), one)
        sx = x / max_abs
        sy = y / max_abs
        sz = one / max_abs
        norm = wp.sqrt(sx * sx + sy * sy + sz * sz)
        out_rays[i, 0] = sx / norm
        out_rays[i, 1] = sy / norm
        out_rays[i, 2] = sz / norm

    @wp.kernel(enable_backward=False)
    def _rational_perspective_crop_u8_kernel(
        src_images: wp.array4d(dtype=wp.uint8),
        frame_indices: wp.array(dtype=wp.int32),
        rotations: wp.array3d(dtype=wp.float64),
        focal_lengths: wp.array(dtype=wp.float64),
        flip_x: wp.array(dtype=wp.int32),
        side: wp.int32,
        src_h: wp.int32,
        src_w: wp.int32,
        intrinsics: wp.vec4d,
        c0: wp.vec4d,
        c1: wp.vec4d,
        c2: wp.vec4d,
        tilt: wp.vec4d,
        max_radius_squared: wp.float64,
        out_crops: wp.array4d(dtype=wp.uint8),
    ):
        """Fused perspective ray generation, FP64 rational projection, right-hand
        horizontal flip, OpenCV 5-bit fixed-point bilinear remap, and BGR-to-RGB swap.
        """
        job_idx, out_y, out_x = wp.tid()
        ray = _perspective_crop_ray(
            rotations, focal_lengths, flip_x, job_idx, out_y, out_x, side
        )
        projected = _project_rational_ray_vec(
            ray[0], ray[1], ray[2], intrinsics, c0, c1, c2, tilt, max_radius_squared
        )
        rgb = _sample_bgr_to_rgb_q5(
            src_images,
            frame_indices[job_idx],
            src_h,
            src_w,
            projected[0],
            projected[1],
        )
        out_crops[job_idx, out_y, out_x, 0] = wp.uint8(rgb[0])
        out_crops[job_idx, out_y, out_x, 1] = wp.uint8(rgb[1])
        out_crops[job_idx, out_y, out_x, 2] = wp.uint8(rgb[2])

    @wp.kernel(enable_backward=False)
    def _fisheye_perspective_crop_u8_kernel(
        src_images: wp.array4d(dtype=wp.uint8),
        frame_indices: wp.array(dtype=wp.int32),
        rotations: wp.array3d(dtype=wp.float64),
        focal_lengths: wp.array(dtype=wp.float64),
        flip_x: wp.array(dtype=wp.int32),
        side: wp.int32,
        src_h: wp.int32,
        src_w: wp.int32,
        camera_model_id: wp.int32,
        has_tangential_prism: wp.int32,
        intrinsics: wp.vec4d,
        radial_012: wp.vec3d,
        radial_345: wp.vec3d,
        tan_prism_0: wp.vec3d,
        tan_prism_1: wp.vec3d,
        out_crops: wp.array4d(dtype=wp.uint8),
    ):
        """Fused perspective ray generation, FP64 fisheye/pinhole projection,
        right-hand horizontal flip, OpenCV 5-bit fixed-point bilinear remap,
        and BGR-to-RGB channel swap.
        """
        job_idx, out_y, out_x = wp.tid()

        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        two = wp.float64(2.0)
        three = wp.float64(3.0)

        ray = _perspective_crop_ray(
            rotations, focal_lengths, flip_x, job_idx, out_y, out_x, side
        )
        rx, ry, rz = ray[0], ray[1], ray[2]

        if (
            not wp.isfinite(rx)
            or not wp.isfinite(ry)
            or not wp.isfinite(rz)
            or rz <= zero
        ):
            out_crops[job_idx, out_y, out_x, 0] = wp.uint8(0)
            out_crops[job_idx, out_y, out_x, 1] = wp.uint8(0)
            out_crops[job_idx, out_y, out_x, 2] = wp.uint8(0)
            return

        fx = intrinsics[0]
        fy = intrinsics[1]
        k_cx = intrinsics[2]
        k_cy = intrinsics[3]

        u = wp.float64(0.0)
        v = wp.float64(0.0)

        if camera_model_id == _WP_CAMERA_MODEL_PINHOLE:
            u = (rx / rz) * fx + k_cx
            v = (ry / rz) * fy + k_cy
        else:
            ray_xy_norm = wp.sqrt(rx * rx + ry * ry)
            if not wp.isfinite(ray_xy_norm):
                out_crops[job_idx, out_y, out_x, 0] = wp.uint8(0)
                out_crops[job_idx, out_y, out_x, 1] = wp.uint8(0)
                out_crops[job_idx, out_y, out_x, 2] = wp.uint8(0)
                return

            theta = wp.atan2(ray_xy_norm, rz)
            theta2 = theta * theta

            poly = radial_345[2]
            poly = poly * theta2 + radial_345[1]
            poly = poly * theta2 + radial_345[0]
            poly = poly * theta2 + radial_012[2]
            poly = poly * theta2 + radial_012[1]
            poly = poly * theta2 + radial_012[0]
            poly = poly * theta2 + one
            distorted_r = theta * poly

            xd = zero
            yd = zero
            if ray_xy_norm > zero:
                xd = (rx / ray_xy_norm) * distorted_r
                yd = (ry / ray_xy_norm) * distorted_r

            if has_tangential_prism != 0:
                p0 = tan_prism_0[0]
                p1 = tan_prism_0[1]
                s0 = tan_prism_0[2]
                s1 = tan_prism_1[0]
                s2 = tan_prism_1[1]
                s3 = tan_prism_1[2]
                x2 = xd * xd
                y2 = yd * yd
                r2 = x2 + y2
                r4 = r2 * r2
                dx = p0 * (three * x2 + y2) + two * p1 * xd * yd + s0 * r2 + s1 * r4
                dy = p1 * (x2 + three * y2) + two * p0 * xd * yd + s2 * r2 + s3 * r4
                xd = xd + dx
                yd = yd + dy

            u = xd * fx + k_cx
            v = yd * fy + k_cy

        rgb = _sample_bgr_to_rgb_q5(
            src_images,
            frame_indices[job_idx],
            src_h,
            src_w,
            u,
            v,
        )
        out_crops[job_idx, out_y, out_x, 0] = wp.uint8(rgb[0])
        out_crops[job_idx, out_y, out_x, 1] = wp.uint8(rgb[1])
        out_crops[job_idx, out_y, out_x, 2] = wp.uint8(rgb[2])

    # Preserve strict IEEE float64 operation order without fast-math or FMA fusion.
    wp.set_module_options({"fast_math": False, "fuse_fp": False})


def _horner_torch(x: torch.Tensor, coeffs: Sequence[float]) -> torch.Tensor:
    """Evaluate polynomial sum_i coeffs[i] * x^i via Horner's method."""
    acc = torch.full_like(x, float(coeffs[-1]))
    for coeff in reversed(coeffs[:-1]):
        acc = acc * x + float(coeff)
    return acc


def _fisheye624_tangential_prism_offsets_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    p0: float,
    p1: float,
    s0: float,
    s1: float,
    s2: float,
    s3: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FISHEYE624 tangential and thin-prism offsets in normalized coordinates."""
    x2 = x * x
    y2 = y * y
    r2 = x2 + y2
    r4 = r2 * r2
    two_xy = 2.0 * x * y
    dx = p0 * (3.0 * x2 + y2) + p1 * two_xy + s0 * r2 + s1 * r4
    dy = p1 * (x2 + 3.0 * y2) + p0 * two_xy + s2 * r2 + s3 * r4
    return dx, dy


@torch.no_grad()
def fisheye_unproject_torch(
    pixels: torch.Tensor,
    camera: _FisheyeCamera,
) -> torch.Tensor:
    """Batched FP64 Newton inverse matching ``_FisheyeCamera.unproject``.

    Supports both ``FISHEYE624`` (6 radial, 2 tangential, 4 thin-prism terms)
    and ``KB4`` (4 radial terms) on CPU or CUDA tensors, matching
    ``_FisheyeCamera.unproject`` to better than ``1e-12``.

    Args:
        pixels: Source image coordinates shaped ``(..., 2)`` on CPU or CUDA.
        camera: A ``_FisheyeCamera`` (``FISHEYE624`` or ``KB4``).

    Returns:
        Unit forward rays shaped ``(..., 3)`` in ``torch.float64`` on
        ``pixels.device``, with ``NaN`` for invalid inversions.
    """
    if not isinstance(camera, _FisheyeCamera):
        raise TypeError(
            f"fisheye_unproject_torch requires a FISHEYE624 or KB4 camera, "
            f"got {type(camera).__name__} ({getattr(camera, 'model_name', 'unknown')})"
        )
    if pixels.ndim == 0 or pixels.shape[-1] != 2:
        raise ValueError(f"pixels must have shape (..., 2), got {tuple(pixels.shape)}")

    orig_shape = pixels.shape[:-1]
    device = pixels.device
    flat_pixels = pixels.to(dtype=torch.float64).reshape(-1, 2)
    n_pts = flat_pixels.shape[0]
    if n_pts == 0:
        return torch.empty((*orig_shape, 3), dtype=torch.float64, device=device)

    fx = float(camera.K[0, 0])
    fy = float(camera.K[1, 1])
    cx = float(camera.K[0, 2])
    cy = float(camera.K[1, 2])

    valid_pixels = torch.isfinite(flat_pixels).all(dim=1)
    principal = torch.tensor([cx, cy], dtype=torch.float64, device=device)
    focal = torch.tensor([fx, fy], dtype=torch.float64, device=device)

    distorted_normalized = (
        torch.where(valid_pixels[:, None], flat_pixels, principal) - principal
    ) / focal
    rx = distorted_normalized[:, 0].clone()
    ry = distorted_normalized[:, 1].clone()
    is_cpu = device.type == "cpu"

    if np.any(camera.tangential_prism):
        p0, p1, s0, s1, s2, s3 = (float(c) for c in camera.tangential_prism)
        target_x = distorted_normalized[:, 0]
        target_y = distorted_normalized[:, 1]
        active = valid_pixels.clone()
        zeros = torch.zeros_like(rx)
        ones = torch.ones_like(rx)

        for it in range(_MAX_INVERSE_ITERATIONS):
            off_x, off_y = _fisheye624_tangential_prism_offsets_torch(
                rx, ry, p0, p1, s0, s1, s2, s3
            )
            res_x = target_x - rx - off_x
            res_y = target_y - ry - off_y

            r2 = rx * rx + ry * ry
            jxx = (
                1.0 + 6.0 * p0 * rx + 2.0 * p1 * ry + 2.0 * s0 * rx + 4.0 * s1 * r2 * rx
            )
            jxy = 2.0 * p0 * ry + 2.0 * p1 * rx + 2.0 * s0 * ry + 4.0 * s1 * r2 * ry
            jyx = 2.0 * p1 * rx + 2.0 * p0 * ry + 2.0 * s2 * rx + 4.0 * s3 * r2 * rx
            jyy = (
                1.0 + 6.0 * p1 * ry + 2.0 * p0 * rx + 2.0 * s2 * ry + 4.0 * s3 * r2 * ry
            )

            det = jxx * jyy - jxy * jyx
            num_x = jyy * res_x - jxy * res_y
            num_y = jxx * res_y - jyx * res_x

            solvable = active & (det != 0.0) & torch.isfinite(det)
            safe_det = torch.where(solvable, det, ones)
            step_x = torch.where(solvable, num_x / safe_det, zeros)
            step_y = torch.where(solvable, num_y / safe_det, zeros)

            rx = rx + step_x
            ry = ry + step_y

            active = (
                solvable
                & torch.isfinite(step_x)
                & torch.isfinite(step_y)
                & (
                    (step_x.abs() >= _TANGENTIAL_STEP_EPS)
                    | (step_y.abs() >= _TANGENTIAL_STEP_EPS)
                )
            )
            if is_cpu:
                if not bool(active.any()):
                    break
            elif it in (5, 11, 23) and not bool(active.any()):
                break

        off_x, off_y = _fisheye624_tangential_prism_offsets_torch(
            rx, ry, p0, p1, s0, s1, s2, s3
        )
        final_res_x = rx + off_x - target_x
        final_res_y = ry + off_y - target_y
        max_res = torch.maximum(final_res_x.abs(), final_res_y.abs())
        valid_pixels = (
            valid_pixels & torch.isfinite(max_res) & (max_res < _FISHEYE624_TOLERANCE)
        )

    distorted_radii = torch.hypot(rx, ry)
    half_pi = math.pi / 2.0
    radial_poly = [float(c) for c in camera._radial_polynomial]
    radial_deriv = [float(c) for c in camera._radial_derivative]
    max_distorted_radius = half_pi * float(
        np.polynomial.polynomial.polyval(half_pi * half_pi, camera._radial_polynomial)
    )
    valid_pixels = (
        valid_pixels
        & torch.isfinite(distorted_radii)
        & (distorted_radii < max_distorted_radius)
    )

    zeros = torch.zeros_like(distorted_radii)
    ones = torch.ones_like(distorted_radii)
    target_radii = torch.where(valid_pixels, distorted_radii, zeros)
    theta = torch.clamp(target_radii, max=half_pi)
    active = valid_pixels.clone()
    failed_newton = torch.zeros_like(valid_pixels)

    for it in range(_MAX_INVERSE_ITERATIONS):
        theta2 = theta * theta
        f_val = theta * _horner_torch(theta2, radial_poly) - target_radii
        f_der = _horner_torch(theta2, radial_deriv)
        bad = active & (
            (f_der == 0.0) | (~torch.isfinite(f_der)) | (~torch.isfinite(f_val))
        )
        failed_newton = failed_newton | bad
        step_active = active & (~bad)
        safe_der = torch.where(step_active, f_der, ones)
        step = torch.where(step_active, f_val / safe_der, zeros)
        theta = theta - step
        active = step_active & (step.abs() >= _RADIAL_STEP_EPS)
        if is_cpu:
            if not bool(active.any()):
                break
        elif it in (7, 15, 31) and not bool(active.any()):
            break

    theta = torch.where(failed_newton, torch.full_like(theta, float("nan")), theta)
    radius_residual = theta * _horner_torch(theta * theta, radial_poly) - target_radii
    if camera.model_name == "KB4":
        radius_tolerance = _KB4_MAX_PIXEL_ERROR / max(fx, fy)
    else:
        radius_tolerance = _FISHEYE624_TOLERANCE

    valid_pixels = (
        valid_pixels
        & torch.isfinite(theta)
        & (theta >= 0.0)
        & (theta < half_pi)
        & torch.isfinite(radius_residual)
        & (radius_residual.abs() < radius_tolerance)
    )

    nonzero_r = distorted_radii > 0.0
    safe_r = torch.where(nonzero_r, distorted_radii, ones)
    dir_x = torch.where(nonzero_r, rx / safe_r, zeros)
    dir_y = torch.where(nonzero_r, ry / safe_r, zeros)
    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)
    rays = torch.stack((dir_x * sin_theta, dir_y * sin_theta, cos_theta), dim=1)
    rays = torch.where(valid_pixels[:, None], rays, torch.full_like(rays, float("nan")))
    return rays.reshape(*orig_shape, 3)


class _RationalParams(NamedTuple):
    """Unpacked scalar calibration for a distorted ``RATIONAL_POLYNOMIAL`` camera."""

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    p1: float
    p2: float
    k3: float
    k4: float
    k5: float
    k6: float
    s1: float
    s2: float
    s3: float
    s4: float
    sin_x: float
    sin_y: float
    cos_x: float
    cos_y: float
    max_r2: float
    max_inv_r: float


def _is_distorted_rational(camera: CameraModel) -> bool:
    """Return True when ``camera`` is a distorted ``RATIONAL_POLYNOMIAL`` camera."""
    return (
        isinstance(camera, _PerspectiveCamera)
        and camera._projection_parameters is not None
    )


def _unpack_rational_params(camera: _PerspectiveCamera) -> _RationalParams:
    """Unpack ``_PerspectiveCamera`` scalars once per batch call."""
    K = camera.K
    d = [float(v) for v in camera.distortion_coefficients]
    return _RationalParams(
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        k1=d[0],
        k2=d[1],
        p1=d[2],
        p2=d[3],
        k3=d[4],
        k4=d[5],
        k5=d[6],
        k6=d[7],
        s1=d[8],
        s2=d[9],
        s3=d[10],
        s4=d[11],
        sin_x=math.sin(d[12]),
        sin_y=math.sin(d[13]),
        cos_x=math.cos(d[12]),
        cos_y=math.cos(d[13]),
        max_r2=float(camera._max_radius_squared),
        max_inv_r=float(camera._max_inverse_radius),
    )


def _warp_device_and_stream(device: torch.device):
    """Resolve matching Warp device and stream for a Torch device."""
    if device.type == "cuda":
        return (
            wp.device_from_torch(device),
            wp.stream_from_torch(torch.cuda.current_stream(device)),
        )
    return "cpu", None


def _extract_rational_kernel_args(camera: _PerspectiveCamera):
    """Pack distorted ``RATIONAL_POLYNOMIAL`` calibration into Warp scalar vector args."""
    p = _unpack_rational_params(camera)
    return (
        wp.vec4d(p.fx, p.fy, p.cx, p.cy),
        wp.vec4d(p.k1, p.k2, p.p1, p.p2),
        wp.vec4d(p.k3, p.k4, p.k5, p.k6),
        wp.vec4d(p.s1, p.s2, p.s3, p.s4),
        wp.vec4d(p.sin_x, p.sin_y, p.cos_x, p.cos_y),
        wp.float64(p.max_r2),
    )


def _rational_distort_xy_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    r2: torch.Tensor,
    p: _RationalParams,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute rational+tangential+prism distortion and denominator validity in FP64."""
    r4 = r2 * r2
    r6 = r2 * r2 * r2
    num = 1.0 + p.k1 * r2 + p.k2 * r4 + p.k3 * r6
    den = 1.0 + p.k4 * r2 + p.k5 * r4 + p.k6 * r6
    den_ok = torch.isfinite(den) & (den != 0.0)
    safe_den = torch.where(den_ok, den, torch.ones_like(den))
    radial = num / safe_den
    radial_deriv = (
        (p.k1 + 2.0 * p.k2 * r2 + 3.0 * p.k3 * r4) * safe_den
        - num * (p.k4 + 2.0 * p.k5 * r2 + 3.0 * p.k6 * r4)
    ) / (safe_den * safe_den)
    xd = (
        x * radial
        + 2.0 * p.p1 * x * y
        + p.p2 * (r2 + 2.0 * x * x)
        + p.s1 * r2
        + p.s2 * r4
    )
    yd = (
        y * radial
        + p.p1 * (r2 + 2.0 * y * y)
        + 2.0 * p.p2 * x * y
        + p.s3 * r2
        + p.s4 * r4
    )
    return xd, yd, radial, radial_deriv, den_ok


def _rational_distort_jacobian_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    r2: torch.Tensor,
    radial: torch.Tensor,
    radial_deriv: torch.Tensor,
    p: _RationalParams,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute analytic 2x2 distortion Jacobian ``(jxx, jxy, jyx, jyy)`` in FP64."""
    cross = 2.0 * x * y * radial_deriv + 2.0 * p.p1 * x + 2.0 * p.p2 * y
    prism_x = 2.0 * p.s1 + 4.0 * p.s2 * r2
    prism_y = 2.0 * p.s3 + 4.0 * p.s4 * r2
    jxx = (
        radial
        + 2.0 * x * x * radial_deriv
        + 2.0 * p.p1 * y
        + 6.0 * p.p2 * x
        + prism_x * x
    )
    jxy = cross + prism_x * y
    jyx = cross + prism_y * x
    jyy = (
        radial
        + 2.0 * y * y * radial_deriv
        + 6.0 * p.p1 * y
        + 2.0 * p.p2 * x
        + prism_y * y
    )
    return jxx, jxy, jyx, jyy


def _project_rational_rays_torch(
    rx: torch.Tensor,
    ry: torch.Tensor,
    rz: torch.Tensor,
    params: _RationalParams,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project rays through OpenCV's 14-term rational model in pure PyTorch FP64."""
    valid = torch.isfinite(rx) & torch.isfinite(ry) & torch.isfinite(rz) & (rz > 0.0)
    ones = torch.ones_like(rz)
    zeros = torch.zeros_like(rz)
    safe_z = torch.where(valid, rz, ones)
    x = torch.where(valid, rx / safe_z, zeros)
    y = torch.where(valid, ry / safe_z, zeros)
    r2 = x * x + y * y
    if math.isfinite(params.max_r2):
        valid = valid & (r2 < params.max_r2)
    x = torch.where(valid, x, zeros)
    y = torch.where(valid, y, zeros)
    r2 = torch.where(valid, r2, zeros)

    xd, yd, radial, radial_deriv, den_ok = _rational_distort_xy_torch(x, y, r2, params)
    valid = valid & den_ok
    jxx, jxy, jyx, jyy = _rational_distort_jacobian_torch(
        x, y, r2, radial, radial_deriv, params
    )

    tilt_z = (
        params.sin_y * xd
        - params.cos_y * params.sin_x * yd
        + params.cos_y * params.cos_x
    )
    valid = valid & torch.isfinite(tilt_z) & (tilt_z != 0.0)
    safe_tz = torch.where(valid, tilt_z, ones)
    u = (params.cos_x * xd / safe_tz) * params.fx + params.cx
    v = (
        (params.cos_y * yd - params.sin_x * params.sin_y * xd) / safe_tz
    ) * params.fy + params.cy
    cos_xy = params.cos_x * params.cos_y
    det = (
        (jxx * jyy - jxy * jyx)
        * (cos_xy * cos_xy)
        / (safe_tz * safe_tz * safe_tz)
        * (params.fx / safe_z)
        * (params.fy / safe_z)
    )
    valid = (
        valid
        & torch.isfinite(det)
        & (det > 0.0)
        & torch.isfinite(u)
        & torch.isfinite(v)
    )
    nan_t = torch.full_like(u, float("nan"))
    return torch.where(valid, u, nan_t), torch.where(valid, v, nan_t), valid


def _rational_newton_attempt_torch(
    x_init: torch.Tensor,
    y_init: torch.Tensor,
    target_u: torch.Tensor,
    target_v: torch.Tensor,
    active_mask: torch.Tensor,
    params: _RationalParams,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch damped 2x2 Newton attempt for rational unprojection."""
    x = x_init.clone()
    y = y_init.clone()
    ones = torch.ones_like(x)
    zeros = torch.zeros_like(x)
    inf_t = torch.full_like(x, float("inf"))
    active = active_mask.clone()

    for _ in range(_MAX_INVERSE_ITERATIONS):
        r2 = x * x + y * y
        in_dom = active & torch.isfinite(r2)
        if math.isfinite(params.max_r2):
            in_dom = in_dom & (r2 < params.max_r2)
        sx = torch.where(in_dom, x, zeros)
        sy = torch.where(in_dom, y, zeros)
        sr2 = torch.where(in_dom, r2, zeros)
        xd, yd, rad, rad_d, den_ok = _rational_distort_xy_torch(sx, sy, sr2, params)
        in_dom = in_dom & den_ok
        tz = (
            params.sin_y * xd
            - params.cos_y * params.sin_x * yd
            + params.cos_y * params.cos_x
        )
        in_dom = in_dom & torch.isfinite(tz) & (tz != 0.0)
        safe_tz = torch.where(in_dom, tz, ones)
        tx = params.cos_x * xd / safe_tz
        ty = (params.cos_y * yd - params.sin_x * params.sin_y * xd) / safe_tz
        res_u = (tx * params.fx + params.cx) - target_u
        res_v = (ty * params.fy + params.cy) - target_v
        err = torch.maximum(res_u.abs(), res_v.abs())
        in_dom = in_dom & torch.isfinite(err)

        need_step = in_dom & (err > _RATIONAL_TIGHT_TOL_PX)
        if not bool(need_step.any()):
            break

        jxx, jxy, jyx, jyy = _rational_distort_jacobian_torch(
            sx, sy, sr2, rad, rad_d, params
        )
        t_xx = (params.cos_x - tx * params.sin_y) / safe_tz
        t_xy = (tx * params.cos_y * params.sin_x) / safe_tz
        t_yx = (-params.sin_x * params.sin_y - ty * params.sin_y) / safe_tz
        t_yy = (params.cos_y + ty * params.cos_y * params.sin_x) / safe_tz
        ju_x = params.fx * (t_xx * jxx + t_xy * jyx)
        ju_y = params.fx * (t_xx * jxy + t_xy * jyy)
        jv_x = params.fy * (t_yx * jxx + t_yy * jyx)
        jv_y = params.fy * (t_yx * jxy + t_yy * jyy)
        det = ju_x * jv_y - ju_y * jv_x

        solvable = need_step & torch.isfinite(det) & (det > _F64_EPS)
        safe_det = torch.where(solvable, det, ones)
        step_x = torch.where(solvable, (jv_y * res_u - ju_y * res_v) / safe_det, zeros)
        step_y = torch.where(solvable, (ju_x * res_v - jv_x * res_u) / safe_det, zeros)
        solvable = solvable & torch.isfinite(step_x) & torch.isfinite(step_y)
        if not bool(solvable.any()):
            break

        # Compact backtracking line search only on the active subset.
        idx = torch.nonzero(solvable, as_tuple=False).squeeze(-1)
        sub_x = x[idx]
        sub_y = y[idx]
        sub_sx = step_x[idx]
        sub_sy = step_y[idx]
        sub_tu = target_u[idx]
        sub_tv = target_v[idx]
        sub_err = err[idx]
        sub_ones = torch.ones_like(sub_x)
        sub_scale = torch.ones_like(sub_x)
        sub_imp = torch.zeros(idx.shape[0], dtype=torch.bool, device=x.device)
        best_x = sub_x.clone()
        best_y = sub_y.clone()
        for _ in range(_RATIONAL_LINESEARCH_ITERS):
            cand_x = sub_x - sub_sx * sub_scale
            cand_y = sub_y - sub_sy * sub_scale
            tu, tv, tv_ok = _project_rational_rays_torch(
                cand_x, cand_y, sub_ones, params
            )
            t_err = torch.where(
                tv_ok,
                torch.maximum((tu - sub_tu).abs(), (tv - sub_tv).abs()),
                torch.full_like(sub_err, float("inf")),
            )
            newly_imp = (~sub_imp) & tv_ok & (t_err < sub_err)
            best_x = torch.where(newly_imp, cand_x, best_x)
            best_y = torch.where(newly_imp, cand_y, best_y)
            sub_imp = sub_imp | newly_imp
            if bool(sub_imp.all()):
                break
            sub_scale = torch.where(sub_imp, sub_scale, sub_scale * 0.5)

        x[idx] = best_x
        y[idx] = best_y
        active = torch.zeros_like(active)
        active[idx[sub_imp]] = True
        if not bool(active.any()):
            break

    u_chk, v_chk, ok_chk = _project_rational_rays_torch(x, y, ones, params)
    final_err = torch.where(
        ok_chk,
        torch.maximum((u_chk - target_u).abs(), (v_chk - target_v).abs()),
        inf_t,
    )
    return x, y, final_err


@torch.no_grad()
def rational_unproject_torch(
    pixels: torch.Tensor,
    camera: _PerspectiveCamera,
    *,
    use_warp: bool | None = None,
) -> torch.Tensor:
    """Batched FP64 inverse matching ``_PerspectiveCamera.unproject`` for ``RATIONAL_POLYNOMIAL``.

    Args:
        pixels: Source image coordinates shaped ``(..., 2)`` on CPU or CUDA.
        camera: A ``_PerspectiveCamera`` (``RATIONAL_POLYNOMIAL`` or ``PINHOLE``).
        use_warp: Override backend selection (``None`` uses Warp on CUDA when
            installed and pure-PyTorch on CPU).

    Returns:
        Unit forward rays shaped ``(..., 3)`` in ``torch.float64`` on
        ``pixels.device``, with ``NaN`` for invalid inversions.
    """
    if not isinstance(camera, _PerspectiveCamera):
        raise TypeError(
            f"rational_unproject_torch requires a _PerspectiveCamera, "
            f"got {type(camera).__name__} ({getattr(camera, 'model_name', 'unknown')})"
        )
    if pixels.ndim == 0 or pixels.shape[-1] != 2:
        raise ValueError(f"pixels must have shape (..., 2), got {tuple(pixels.shape)}")
    if camera._projection_parameters is None:
        return _pinhole_unproject_torch(pixels, camera)

    orig_shape = pixels.shape[:-1]
    device = pixels.device
    flat = pixels.detach().to(dtype=torch.float64).reshape(-1, 2).contiguous()
    n_pts = flat.shape[0]
    if n_pts == 0:
        return torch.empty((*orig_shape, 3), dtype=torch.float64, device=device)

    should_use_warp = (
        (device.type == "cuda" and wp is not None)
        if use_warp is None
        else bool(use_warp)
    )
    if should_use_warp:
        if wp is None:
            raise RuntimeError("use_warp=True requested, but warp is not installed")
        wp.init()
        out_rays = torch.empty((n_pts, 3), dtype=torch.float64, device=device)
        wp_device, wp_stream = _warp_device_and_stream(device)
        rat_args = _extract_rational_kernel_args(camera)
        wp.launch(
            _rational_unproject_kernel,
            dim=n_pts,
            inputs=[
                wp.from_torch(flat, dtype=wp.float64, requires_grad=False),
                *rat_args,
                wp.float64(float(camera._max_inverse_radius)),
            ],
            outputs=[wp.from_torch(out_rays, dtype=wp.float64, requires_grad=False)],
            device=wp_device,
            stream=wp_stream,
            record_tape=False,
        )
        return out_rays.reshape(*orig_shape, 3)

    # Pure-PyTorch FP64 path.
    p = _unpack_rational_params(camera)
    u = flat[:, 0]
    v = flat[:, 1]
    valid = torch.isfinite(u) & torch.isfinite(v)
    zeros = torch.zeros_like(u)
    safe_u = torch.where(valid, u, torch.full_like(u, p.cx))
    safe_v = torch.where(valid, v, torch.full_like(v, p.cy))
    tx = (safe_u - p.cx) / p.fx
    ty = (safe_v - p.cy) / p.fy
    norm_r = torch.hypot(tx, ty)
    valid = valid & torch.isfinite(norm_r)
    if math.isfinite(p.max_inv_r):
        valid = valid & (norm_r <= p.max_inv_r)

    def _clamp_disk(
        cand_x: torch.Tensor, cand_y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r2_c = cand_x * cand_x + cand_y * cand_y
        fin = torch.isfinite(r2_c)
        cx_out = torch.where(fin, cand_x, zeros)
        cy_out = torch.where(fin, cand_y, zeros)
        if math.isfinite(p.max_r2):
            r2_safe = torch.where(fin, r2_c, zeros)
            outside = r2_safe >= p.max_r2
            denom = torch.where(outside, r2_safe, torch.ones_like(r2_safe))
            shrink = torch.sqrt(0.9 * p.max_r2 / denom)
            cx_out = torch.where(outside, cx_out * shrink, cx_out)
            cy_out = torch.where(outside, cy_out * shrink, cy_out)
        return cx_out, cy_out

    cos_xy = p.cos_x * p.cos_y
    w_inv = -p.cos_x * p.sin_y * tx + p.sin_x * ty + 1.0
    tilt_ok = torch.isfinite(w_inv) & (w_inv.abs() > 1e-12) & ((w_inv * cos_xy) > 0.0)
    safe_w = torch.where(tilt_ok, w_inv, torch.ones_like(w_inv))
    x0 = torch.where(tilt_ok, (p.cos_y * tx) / safe_w, tx)
    y0 = torch.where(tilt_ok, (p.sin_x * p.sin_y * tx + p.cos_x * ty) / safe_w, ty)
    x0, y0 = _clamp_disk(x0, y0)

    x, y, err = _rational_newton_attempt_torch(x0, y0, safe_u, safe_v, valid, p)
    retry = valid & (~torch.isfinite(err) | (err > _RATIONAL_ACCEPT_TOL_PX))
    if bool(retry.any()):
        x_alt, y_alt = (zeros, zeros) if cos_xy > 0.0 else _clamp_disk(tx, ty)
        x2, y2, err2 = _rational_newton_attempt_torch(
            x_alt, y_alt, safe_u, safe_v, retry, p
        )
        take2 = retry & torch.isfinite(err2) & ((~torch.isfinite(err)) | (err2 < err))
        x = torch.where(take2, x2, x)
        y = torch.where(take2, y2, y)
        err = torch.where(take2, err2, err)

    ok = valid & torch.isfinite(err) & (err <= _RATIONAL_ACCEPT_TOL_PX)
    forward = torch.stack((x, y, torch.ones_like(x)), dim=1)
    max_abs = forward.abs().amax(dim=1, keepdim=True).clamp(min=1e-30)
    forward = forward / max_abs
    forward = forward / torch.linalg.norm(forward, dim=1, keepdim=True)
    ok = ok & torch.isfinite(forward).all(dim=1)
    rays = torch.where(ok[:, None], forward, torch.full_like(forward, float("nan")))
    return rays.reshape(*orig_shape, 3)


def _pinhole_unproject_torch(
    pixels: torch.Tensor,
    camera: CameraModel,
) -> torch.Tensor:
    """Closed-form batched FP64 unprojection matching ``_PerspectiveCamera.unproject``."""
    orig_shape = pixels.shape[:-1]
    device = pixels.device
    flat = pixels.to(dtype=torch.float64).reshape(-1, 2)
    if flat.shape[0] == 0:
        return torch.empty((*orig_shape, 3), dtype=torch.float64, device=device)

    fx = float(camera.K[0, 0])
    fy = float(camera.K[1, 1])
    cx = float(camera.K[0, 2])
    cy = float(camera.K[1, 2])
    principal = torch.tensor([cx, cy], dtype=torch.float64, device=device)
    focal = torch.tensor([fx, fy], dtype=torch.float64, device=device)

    finite = torch.isfinite(flat).all(dim=1)
    safe_flat = torch.where(finite[:, None], flat, principal)
    xy = (safe_flat - principal) / focal
    forward = torch.cat(
        (xy, torch.ones((flat.shape[0], 1), dtype=torch.float64, device=device)),
        dim=1,
    )
    # Match _PerspectiveCamera.unproject scaling to prevent overflow on extreme coords.
    max_abs = forward.abs().amax(dim=1, keepdim=True)
    forward = forward / max_abs
    forward = forward / torch.linalg.norm(forward, dim=1, keepdim=True)
    finite = finite & torch.isfinite(forward).all(dim=1)
    forward = torch.where(
        finite[:, None], forward, torch.full_like(forward, float("nan"))
    )
    return forward.reshape(*orig_shape, 3)


def _shortest_arc_from_z_torch(center_rays: torch.Tensor) -> torch.Tensor:
    """Compute shortest-arc rotations sending ``[0, 0, 1]`` to ``center_rays``.

    Matches ``scipy.spatial.transform.Rotation.align_vectors(ray, [0, 0, 1])``
    for all forward unit rays (``z > 0``) to machine precision.
    """
    norms = torch.linalg.norm(center_rays, dim=1, keepdim=True)
    safe_norms = torch.where(norms > 0.0, norms, torch.ones_like(norms))
    unit = center_rays / safe_norms
    ax = unit[:, 0]
    ay = unit[:, 1]
    az = unit[:, 2]

    denom = 1.0 + az
    safe_denom = torch.where(denom > 1e-12, denom, torch.ones_like(denom))
    inv_1pz = 1.0 / safe_denom

    r00 = 1.0 - ax * ax * inv_1pz
    r01 = -ax * ay * inv_1pz
    r02 = ax
    r10 = r01
    r11 = 1.0 - ay * ay * inv_1pz
    r12 = ay
    r20 = -ax
    r21 = -ay
    r22 = az

    row0 = torch.stack((r00, r01, r02), dim=1)
    row1 = torch.stack((r10, r11, r12), dim=1)
    row2 = torch.stack((r20, r21, r22), dim=1)
    rotations = torch.stack((row0, row1, row2), dim=1)

    # Rare antipodal fallback (cannot happen for valid forward rays z > 0).
    antipodal = denom <= 1e-12
    if bool(antipodal.any()):
        unit_np = unit.detach().cpu().numpy()
        anti_idx = torch.nonzero(antipodal, as_tuple=False).squeeze(-1).cpu().tolist()
        for idx in anti_idx:
            if np.isfinite(unit_np[idx]).all() and np.linalg.norm(unit_np[idx]) > 0.0:
                rot_mat = Rotation.align_vectors(unit_np[idx], [0.0, 0.0, 1.0])[
                    0
                ].as_matrix()
                rotations[idx] = torch.from_numpy(rot_mat).to(
                    device=rotations.device, dtype=torch.float64
                )
    return rotations


def _build_perimeter_sample_pixels(
    bboxes_f64: np.ndarray,
    crop_side_pixels: int,
    device: torch.device,
) -> torch.Tensor:
    """Build exact ``1 + 4 * (4 * side + 1)`` sample pixels per bbox matching perspective_crop."""
    edge_sample_count = 4 * crop_side_pixels + 1
    bboxes_t = torch.from_numpy(np.ascontiguousarray(bboxes_f64)).to(
        device=device, dtype=torch.float64
    )
    cx = bboxes_t[:, 0]
    cy = bboxes_t[:, 1]
    half = bboxes_t[:, 2] / 2.0
    left = cx - half
    right = cx + half
    top = cy - half
    bottom = cy + half

    # Match np.linspace(start, stop, edge_sample_count) bit-for-bit.
    steps = torch.arange(edge_sample_count, dtype=torch.float64, device=device)
    denom = float(edge_sample_count - 1)
    xs = left[:, None] + ((right - left) / denom)[:, None] * steps[None, :]
    xs[:, -1] = right
    ys = top[:, None] + ((bottom - top) / denom)[:, None] * steps[None, :]
    ys[:, -1] = bottom

    center_pt = torch.stack((cx, cy), dim=-1)[:, None, :]
    top_edge = torch.stack((xs, top[:, None].expand_as(xs)), dim=-1)
    bottom_edge = torch.stack((xs, bottom[:, None].expand_as(xs)), dim=-1)
    left_edge = torch.stack((left[:, None].expand_as(ys), ys), dim=-1)
    right_edge = torch.stack((right[:, None].expand_as(ys), ys), dim=-1)

    return torch.cat((center_pt, top_edge, bottom_edge, left_edge, right_edge), dim=1)


@torch.no_grad()
def compute_perspective_crop_params_batch(
    bboxes: np.ndarray,
    hands: Sequence[str],
    camera: CameraModel,
    crop_side_pixels: int,
    device: str | torch.device = "cpu",
    *,
    use_warp: bool | None = None,
) -> tuple[
    list[dict[str, Any] | None],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Compute batched virtual-camera parameters for perspective hand crops.

    Generates the exact ``4 * crop_side_pixels + 1`` samples along each bbox
    edge plus the bbox center, runs batched unprojection (FP64 on ``device``
    for ``FISHEYE624``, ``KB4``, ``PINHOLE``, and ``RATIONAL_POLYNOMIAL``, and
    CPU fallback for custom models), computes the
    exact shortest-arc ``crop_to_source_rotation``, applies the identical ROI
    failure checks as :func:`inference.camera.perspective_crop.perspective_crop`,
    and mirrors right-hand virtual cameras via
    :func:`mirror_full_image_camera_horizontal`.

    Args:
        bboxes: ``(N, 3)`` array of ``[center_x, center_y, side_length]`` boxes.
        hands: Sequence of length ``N`` with ``"left"`` or ``"right"``.
        camera: Source ``CameraModel``.
        crop_side_pixels: Side length of the square crop in pixels.
        device: Torch device used for batched FP64 unprojection and geometry.
        use_warp: Optional backend override passed to ``rational_unproject_torch``
            (``None`` uses Warp on CUDA when installed and pure-PyTorch on CPU).

    Returns:
        Five-tuple ``(params_list, valid_indices, rotations, focal_lengths, flip_x)``:
        - ``params_list``: Length-``N`` list of parameter dicts (or ``None`` for
          failed ROIs). Each valid dict carries ``focal_length``,
          ``crop_to_source_rotation``, ``K_virtual``, ``bbox_virtual``,
          ``model_bbx_xys``, ``model_K``, ``output_bbx_xys``, ``output_K``,
          ``model_img_size``, and ``is_right``.
        - ``valid_indices``: ``(M,)`` ``int64`` indices of valid entries.
        - ``rotations``: ``(M, 3, 3)`` ``float64`` crop-to-source rotations.
        - ``focal_lengths``: ``(M,)`` ``float64`` virtual pinhole focals.
        - ``flip_x``: ``(M,)`` ``int32`` horizontal-flip flags (``1`` for right
          hand, ``0`` for left hand).
    """
    if (
        isinstance(crop_side_pixels, bool)
        or not isinstance(crop_side_pixels, int)
        or crop_side_pixels <= 0
    ):
        raise ValueError("crop_side_pixels must be a positive integer")
    bboxes_arr = np.asarray(bboxes, dtype=np.float64)
    if bboxes_arr.size == 0:
        bboxes_arr = bboxes_arr.reshape(0, 3)
    if bboxes_arr.ndim != 2 or bboxes_arr.shape[1] != 3:
        raise ValueError(f"bboxes must have shape (N, 3), got {bboxes_arr.shape}")
    n_jobs = len(bboxes_arr)
    if len(hands) != n_jobs:
        raise ValueError(f"len(hands)={len(hands)} does not match len(bboxes)={n_jobs}")
    if n_jobs == 0:
        return (
            [],
            np.empty(0, dtype=np.int64),
            np.empty((0, 3, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
        )

    torch_device = torch.device(device)
    sample_pixels = _build_perimeter_sample_pixels(
        bboxes_arr, crop_side_pixels, torch_device
    )

    if isinstance(camera, _FisheyeCamera):
        sample_rays = fisheye_unproject_torch(sample_pixels, camera)
    elif _is_distorted_rational(camera):
        sample_rays = rational_unproject_torch(sample_pixels, camera, use_warp=use_warp)
    elif (
        isinstance(camera, _PerspectiveCamera) and camera._projection_parameters is None
    ) or getattr(camera, "model_name", None) == "PINHOLE":
        sample_rays = _pinhole_unproject_torch(sample_pixels, camera)
    else:
        # CPU fallback for any custom CameraModel wrapper.
        sample_rays_np = camera.unproject(sample_pixels.detach().cpu().numpy())
        sample_rays = torch.from_numpy(np.ascontiguousarray(sample_rays_np)).to(
            device=torch_device, dtype=torch.float64
        )

    center_rays = sample_rays[:, 0, :]
    perim_rays = sample_rays[:, 1:, :]

    center_valid = torch.isfinite(center_rays).all(dim=1)
    perim_valid = torch.isfinite(perim_rays).all(dim=2)
    has_perim = perim_valid.any(dim=1)

    z_axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=torch_device)
    safe_center = torch.where(center_valid[:, None], center_rays, z_axis[None, :])
    rotations_t = _shortest_arc_from_z_torch(safe_center)

    safe_perim = torch.where(perim_valid[:, :, None], perim_rays, z_axis[None, None, :])
    virtual_perim = torch.bmm(safe_perim, rotations_t)

    behind_camera = (perim_valid & (virtual_perim[:, :, 2] <= 0.0)).any(dim=1)
    positive_z = perim_valid & (virtual_perim[:, :, 2] > 0.0)
    safe_z = torch.where(
        positive_z, virtual_perim[:, :, 2], torch.ones_like(virtual_perim[:, :, 2])
    )
    normalized_perim = virtual_perim[:, :, :2] / safe_z[:, :, None]
    abs_norm = torch.where(
        positive_z[:, :, None],
        normalized_perim.abs(),
        torch.zeros_like(normalized_perim),
    )
    max_extent = abs_norm.amax(dim=(1, 2))

    job_valid = (
        center_valid
        & has_perim
        & (~behind_camera)
        & torch.isfinite(max_extent)
        & (max_extent > 0.0)
    )
    safe_extent = torch.where(job_valid, max_extent, torch.ones_like(max_extent))
    focal_lengths_t = (crop_side_pixels / 2.0) / safe_extent
    job_valid = job_valid & torch.isfinite(focal_lengths_t) & (focal_lengths_t > 0.0)

    valid_np = job_valid.detach().cpu().numpy()
    rotations_np = rotations_t.detach().cpu().numpy()
    focals_np = focal_lengths_t.detach().cpu().numpy()

    crop_center = (crop_side_pixels - 1) / 2.0
    params_list: list[dict[str, Any] | None] = [None] * n_jobs
    valid_indices_list: list[int] = []
    flip_x_list: list[int] = []

    for idx in range(n_jobs):
        if not valid_np[idx]:
            continue
        focal = float(focals_np[idx])
        rot = np.array(rotations_np[idx], dtype=np.float64, copy=True)
        K_virtual = np.array(
            [
                [focal, 0.0, crop_center],
                [0.0, focal, crop_center],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        bbox_virtual = np.array(
            [crop_center, crop_center, crop_side_pixels],
            dtype=np.float64,
        )
        is_right = hands[idx] == "right"
        if is_right:
            model_bbx_xys, model_K = mirror_full_image_camera_horizontal(
                bbox_virtual, K_virtual, crop_side_pixels
            )
        else:
            model_bbx_xys = bbox_virtual
            model_K = K_virtual
        params_list[idx] = {
            "focal_length": focal,
            "crop_to_source_rotation": rot,
            "K_virtual": K_virtual,
            "bbox_virtual": bbox_virtual,
            "model_bbx_xys": model_bbx_xys,
            "model_K": model_K,
            "output_bbx_xys": bbox_virtual,
            "output_K": K_virtual,
            "model_img_size": np.array(
                [crop_side_pixels, crop_side_pixels], dtype=np.float32
            ),
            "is_right": is_right,
        }
        valid_indices_list.append(idx)
        flip_x_list.append(1 if is_right else 0)

    valid_indices = np.asarray(valid_indices_list, dtype=np.int64)
    if len(valid_indices):
        valid_rotations = np.ascontiguousarray(
            rotations_np[valid_indices], dtype=np.float64
        )
        valid_focals = np.ascontiguousarray(focals_np[valid_indices], dtype=np.float64)
    else:
        valid_rotations = np.empty((0, 3, 3), dtype=np.float64)
        valid_focals = np.empty(0, dtype=np.float64)
    flip_x = np.asarray(flip_x_list, dtype=np.int32)
    return params_list, valid_indices, valid_rotations, valid_focals, flip_x


def _extract_camera_kernel_args(camera: CameraModel):
    """Pack PINHOLE (including zero-distortion RATIONAL_POLYNOMIAL) / KB4 / FISHEYE624 args."""
    model_id = (
        _CAMERA_MODEL_PINHOLE
        if isinstance(camera, _PerspectiveCamera)
        and camera._projection_parameters is None
        else _FAST_CAMERA_MODEL_IDS[camera.model_name]
    )
    K = camera.K
    intrinsics = wp.vec4d(
        float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    )
    if isinstance(camera, _FisheyeCamera):
        radial = np.zeros(6, dtype=np.float64)
        radial[: len(camera.radial)] = camera.radial
        tan_prism = np.asarray(camera.tangential_prism, dtype=np.float64)
        has_tp = 1 if np.any(tan_prism) else 0
    else:
        radial = np.zeros(6, dtype=np.float64)
        tan_prism = np.zeros(6, dtype=np.float64)
        has_tp = 0
    return (
        wp.int32(model_id),
        wp.int32(has_tp),
        intrinsics,
        wp.vec3d(float(radial[0]), float(radial[1]), float(radial[2])),
        wp.vec3d(float(radial[3]), float(radial[4]), float(radial[5])),
        wp.vec3d(float(tan_prism[0]), float(tan_prism[1]), float(tan_prism[2])),
        wp.vec3d(float(tan_prism[3]), float(tan_prism[4]), float(tan_prism[5])),
    )


def _launch_warp_perspective_crop(
    src_images: torch.Tensor,
    frame_indices: torch.Tensor,
    rotations: torch.Tensor,
    focal_lengths: torch.Tensor,
    flip_x: torch.Tensor,
    camera: CameraModel,
    crop_side_pixels: int,
) -> torch.Tensor:
    """Launch the Warp perspective-crop kernel (fisheye/pinhole or rational) on CPU or CUDA."""
    if wp is None:
        raise RuntimeError("warp is not installed")
    wp.init()

    device = src_images.device
    m_jobs = int(frame_indices.shape[0])
    src_h = int(src_images.shape[1])
    src_w = int(src_images.shape[2])

    src_images_c = src_images.detach().contiguous()
    frame_indices_c = (
        frame_indices.detach().to(device=device, dtype=torch.int32).contiguous()
    )
    rotations_c = rotations.detach().to(device=device, dtype=torch.float64).contiguous()
    focal_lengths_c = (
        focal_lengths.detach().to(device=device, dtype=torch.float64).contiguous()
    )
    flip_x_c = flip_x.detach().to(device=device, dtype=torch.int32).contiguous()

    out_crops = torch.empty(
        (m_jobs, crop_side_pixels, crop_side_pixels, 3),
        dtype=torch.uint8,
        device=device,
    )
    wp_device, wp_stream = _warp_device_and_stream(device)
    if _is_distorted_rational(camera):
        kernel = _rational_perspective_crop_u8_kernel
        cam_args = _extract_rational_kernel_args(camera)
    else:
        kernel = _fisheye_perspective_crop_u8_kernel
        cam_args = _extract_camera_kernel_args(camera)

    wp.launch(
        kernel,
        dim=(m_jobs, crop_side_pixels, crop_side_pixels),
        inputs=[
            wp.from_torch(src_images_c, dtype=wp.uint8, requires_grad=False),
            wp.from_torch(frame_indices_c, dtype=wp.int32, requires_grad=False),
            wp.from_torch(rotations_c, dtype=wp.float64, requires_grad=False),
            wp.from_torch(focal_lengths_c, dtype=wp.float64, requires_grad=False),
            wp.from_torch(flip_x_c, dtype=wp.int32, requires_grad=False),
            wp.int32(crop_side_pixels),
            wp.int32(src_h),
            wp.int32(src_w),
            *cam_args,
        ],
        outputs=[wp.from_torch(out_crops, dtype=wp.uint8, requires_grad=False)],
        device=wp_device,
        stream=wp_stream,
        record_tape=False,
    )
    return out_crops


@torch.no_grad()
def _perspective_crop_u8_torch(
    src_images: torch.Tensor,
    frame_indices: torch.Tensor,
    rotations: torch.Tensor,
    focal_lengths: torch.Tensor,
    flip_x: torch.Tensor,
    camera: CameraModel,
    crop_side_pixels: int,
) -> torch.Tensor:
    """Pure-PyTorch fallback matching the Warp perspective-crop kernels bit-for-bit."""
    device = src_images.device
    m_jobs = int(frame_indices.shape[0])
    src_h = int(src_images.shape[1])
    src_w = int(src_images.shape[2])

    out_crops = torch.empty(
        (m_jobs, crop_side_pixels, crop_side_pixels, 3),
        dtype=torch.uint8,
        device=device,
    )
    if m_jobs == 0:
        return out_crops

    model_id = _FAST_CAMERA_MODEL_IDS[camera.model_name]
    fx = float(camera.K[0, 0])
    fy = float(camera.K[1, 1])
    k_cx = float(camera.K[0, 2])
    k_cy = float(camera.K[1, 2])
    rational_params = (
        _unpack_rational_params(camera) if _is_distorted_rational(camera) else None
    )
    tp_coeffs: tuple[float, float, float, float, float, float] | None = None
    if isinstance(camera, _FisheyeCamera):
        radial_poly = [float(c) for c in camera._radial_polynomial]
        if bool(np.any(camera.tangential_prism)):
            c0, c1, c2, c3, c4, c5 = (float(c) for c in camera.tangential_prism)
            tp_coeffs = (c0, c1, c2, c3, c4, c5)
    else:
        radial_poly = [1.0]

    coords = torch.arange(crop_side_pixels, dtype=torch.float64, device=device)
    flipped_coords = float(crop_side_pixels - 1) - coords
    center = (crop_side_pixels - 1) / 2.0

    frame_indices_l = frame_indices.to(device=device, dtype=torch.int64)
    rotations_d = rotations.to(device=device, dtype=torch.float64)
    focals_d = focal_lengths.to(device=device, dtype=torch.float64)
    flip_bool = flip_x.to(device=device) != 0

    for start in range(0, m_jobs, _TORCH_CROP_SUBBATCH):
        end = min(start + _TORCH_CROP_SUBBATCH, m_jobs)
        b = end - start
        f_sub = frame_indices_l[start:end]
        r_sub = rotations_d[start:end]
        foc_sub = focals_d[start:end]
        flp_sub = flip_bool[start:end]

        gx = torch.where(
            flp_sub[:, None],
            flipped_coords[None, :].expand(b, crop_side_pixels),
            coords[None, :].expand(b, crop_side_pixels),
        )
        cx = (gx[:, None, :] - center) / foc_sub[:, None, None]
        cy = (coords[None, :, None] - center) / foc_sub[:, None, None]

        rx = (
            cx * r_sub[:, 0, 0, None, None]
            + cy * r_sub[:, 0, 1, None, None]
            + r_sub[:, 0, 2, None, None]
        )
        ry = (
            cx * r_sub[:, 1, 0, None, None]
            + cy * r_sub[:, 1, 1, None, None]
            + r_sub[:, 1, 2, None, None]
        )
        rz = (
            cx * r_sub[:, 2, 0, None, None]
            + cy * r_sub[:, 2, 1, None, None]
            + r_sub[:, 2, 2, None, None]
        )

        valid_ray = (
            torch.isfinite(rx) & torch.isfinite(ry) & torch.isfinite(rz) & (rz > 0.0)
        )

        if rational_params is not None:
            u, v, rat_valid = _project_rational_rays_torch(rx, ry, rz, rational_params)
            valid_ray = valid_ray & rat_valid
        elif (
            model_id == _CAMERA_MODEL_PINHOLE
            or model_id == _CAMERA_MODEL_RATIONAL_POLYNOMIAL
        ):
            safe_rz = torch.where(valid_ray, rz, torch.ones_like(rz))
            u = (rx / safe_rz) * fx + k_cx
            v = (ry / safe_rz) * fy + k_cy
        else:
            ray_xy_norm = torch.hypot(rx, ry)
            valid_ray = valid_ray & torch.isfinite(ray_xy_norm)
            theta = torch.atan2(ray_xy_norm, rz)
            distorted_r = theta * _horner_torch(theta * theta, radial_poly)
            nonzero = ray_xy_norm > 0.0
            safe_norm = torch.where(nonzero, ray_xy_norm, torch.ones_like(ray_xy_norm))
            xd = torch.where(
                nonzero, (rx / safe_norm) * distorted_r, torch.zeros_like(rx)
            )
            yd = torch.where(
                nonzero, (ry / safe_norm) * distorted_r, torch.zeros_like(ry)
            )
            if tp_coeffs is not None:
                dx, dy = _fisheye624_tangential_prism_offsets_torch(xd, yd, *tp_coeffs)
                xd = xd + dx
                yd = yd + dy
            u = xd * fx + k_cx
            v = yd * fy + k_cy

        uf = u.to(torch.float32)
        vf = v.to(torch.float32)
        in_range = (
            valid_ray
            & torch.isfinite(uf)
            & torch.isfinite(vf)
            & (uf >= -2.0)
            & (uf <= float(src_w + 2))
            & (vf >= -2.0)
            & (vf <= float(src_h + 2))
        )
        sentinel = torch.full_like(uf, -2.0)
        uf = torch.where(in_range, uf, sentinel)
        vf = torch.where(in_range, vf, sentinel)

        # Independent clean-room Q.5 fixed-point bilinear formula: torch.round
        # uses IEEE round-to-nearest-even, matching wp.rint / 5-bit subpixel precision.
        iu = torch.round(uf * 32.0).to(torch.int64)
        iv = torch.round(vf * 32.0).to(torch.int64)
        x0 = iu >> 5
        y0 = iv >> 5
        fx_i = (iu & 31).to(torch.int32)
        fy_i = (iv & 31).to(torch.int32)
        x1 = x0 + 1
        y1 = y0 + 1

        in_x0 = (x0 >= 0) & (x0 < src_w)
        in_x1 = (x1 >= 0) & (x1 < src_w)
        in_y0 = (y0 >= 0) & (y0 < src_h)
        in_y1 = (y1 >= 0) & (y1 < src_h)

        x0c = x0.clamp(0, src_w - 1)
        x1c = x1.clamp(0, src_w - 1)
        y0c = y0.clamp(0, src_h - 1)
        y1c = y1.clamp(0, src_h - 1)

        f_idx = f_sub[:, None, None]
        zeros_pix = torch.zeros(
            (b, crop_side_pixels, crop_side_pixels, 3),
            dtype=torch.int32,
            device=device,
        )

        p00 = torch.where(
            (in_y0 & in_x0)[..., None],
            src_images[f_idx, y0c, x0c].to(torch.int32),
            zeros_pix,
        )
        p01 = torch.where(
            (in_y0 & in_x1)[..., None],
            src_images[f_idx, y0c, x1c].to(torch.int32),
            zeros_pix,
        )
        p10 = torch.where(
            (in_y1 & in_x0)[..., None],
            src_images[f_idx, y1c, x0c].to(torch.int32),
            zeros_pix,
        )
        p11 = torch.where(
            (in_y1 & in_x1)[..., None],
            src_images[f_idx, y1c, x1c].to(torch.int32),
            zeros_pix,
        )

        w00 = ((32 - fx_i) * (32 - fy_i))[..., None]
        w01 = (fx_i * (32 - fy_i))[..., None]
        w10 = ((32 - fx_i) * fy_i)[..., None]
        w11 = (fx_i * fy_i)[..., None]

        bgr = ((p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 512) >> 10).to(
            torch.uint8
        )
        out_crops[start:end] = bgr[..., [2, 1, 0]]

    return out_crops


def _crop_fallback_opencv(
    images_bgr_chunk: Sequence[np.ndarray] | Mapping[Any, np.ndarray] | None,
    images_bgr_gpu: torch.Tensor | None,
    raw_frame_indices: list[Any],
    valid_indices: np.ndarray,
    params_list: list[dict[str, Any] | None],
    camera: CameraModel,
    crop_side_pixels: int,
) -> list[np.ndarray]:
    """CPU OpenCV fallback for custom CameraModel wrappers and non-fast camera models."""
    crops: list[np.ndarray] = []
    for job_i in valid_indices:
        params = params_list[int(job_i)]
        assert params is not None
        f_idx = raw_frame_indices[int(job_i)]
        if images_bgr_chunk is not None:
            image_bgr = images_bgr_chunk[f_idx]
        else:
            assert images_bgr_gpu is not None
            image_bgr = images_bgr_gpu[int(f_idx)].detach().cpu().numpy()
        remap_pixels = create_perspective_remap(
            camera,
            params["crop_to_source_rotation"],
            params["focal_length"],
            crop_side_pixels,
        )
        crop_bgr = cv2.remap(
            image_bgr,
            remap_pixels,
            None,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        if params["is_right"]:
            crop_rgb = np.ascontiguousarray(crop_rgb[:, ::-1])
        crops.append(crop_rgb)
    return crops


def _unpack_crop_job(
    job: tuple[Any, str, str, np.ndarray] | Mapping[str, Any],
) -> tuple[Any, str, str, np.ndarray]:
    """Normalize a crop job tuple or dict to ``(frame_idx, image_id, hand, bbox)``."""
    if isinstance(job, Mapping):
        frame_idx = job["frame_idx"]
        image_id = job["image_id"]
        hand = job.get("hand", job.get("real_hand_side"))
        bbox = job.get("bbox", job.get("bbx_xys"))
        if hand is None or bbox is None:
            raise ValueError("Crop job dict must provide 'hand' and 'bbox'")
        return frame_idx, image_id, str(hand), np.asarray(bbox, dtype=np.float64)
    if len(job) != 4:
        raise ValueError(
            "Each crop job must be a 4-tuple (frame_idx, image_id, hand, bbox) or dict"
        )
    frame_idx, image_id, hand, bbox = job
    return frame_idx, image_id, str(hand), np.asarray(bbox, dtype=np.float64)


def crop_chunk_gpu(
    images_bgr_chunk: Sequence[np.ndarray] | Mapping[Any, np.ndarray] | None,
    crop_jobs_in_chunk: Sequence[tuple[Any, str, str, np.ndarray] | Mapping[str, Any]],
    camera: CameraModel,
    crop_side_pixels: int = IMG_SIZE,
    *,
    camera_mode: str = "sam3db_perspective",
    device: str | torch.device = "cuda",
    images_bgr_gpu: torch.Tensor | None = None,
    return_gpu_crops: bool = False,
    use_warp: bool | None = None,
) -> tuple[list[dict[str, Any]], list[np.ndarray] | torch.Tensor, int]:
    """Produce perspective RGB uint8 hand crops and metadata records for a frame chunk.

    Uploads each unique active frame in the chunk at most once (or reuses
    ``images_bgr_gpu`` when already uploaded on ``device``), computes batched
    virtual-camera geometry, executes the fused Warp kernel (on CUDA) or
    bit-exact pure-PyTorch fallback (on CPU), and returns ``(records, crops_u8,
    num_failed)`` with metadata matching ``EgoHandPredictor``'s perspective
    crop record schema.

    Args:
        images_bgr_chunk: Sequence (or mapping) of ``(H, W, 3)`` uint8 BGR
            frames for the chunk. May be ``None`` when ``images_bgr_gpu`` is
            supplied and ``camera`` is PINHOLE, KB4, FISHEYE624, or RATIONAL_POLYNOMIAL.
        crop_jobs_in_chunk: Sequence of ``(frame_idx, image_id, hand, bbox)``
            tuples (or dicts with those keys) in model job order.
        camera: Source ``CameraModel`` shared across the chunk.
        crop_side_pixels: Square output crop side length in pixels.
        camera_mode: Checkpoint camera parameterization (accepted for API
            parity with ``build_crop_record``).
        device: Torch device (``"cuda"`` or ``"cpu"``).
        images_bgr_gpu: Optional pre-uploaded ``(T, H, W, 3)`` uint8 BGR tensor
            on ``device`` indexed by each job's ``frame_idx``.
        return_gpu_crops: If ``True``, return the ``(M, side, side, 3)`` uint8
            RGB tensor on ``device`` directly instead of copying to CPU numpy.
        use_warp: Override backend selection. ``None`` uses Warp on CUDA (when
            installed) and pure-PyTorch on CPU; ``True`` forces Warp; ``False``
            forces pure-PyTorch.

    Returns:
        Tuple ``(records, crops_u8, num_failed)`` where:
        - ``records``: Valid crop metadata dicts in job order (matching
          ``build_crop_record`` without ``crop_tensor``).
        - ``crops_u8``: List of ``(side, side, 3)`` uint8 RGB numpy arrays (or
          a ``(M, side, side, 3)`` uint8 torch tensor when ``return_gpu_crops``
          is ``True``).
        - ``num_failed``: Count of jobs rejected by perspective-crop validity
          checks.
    """
    _ = camera_mode  # Perspective cropping always mirrors with full-image horizontal flip.
    torch_device = torch.device(device)
    n_jobs = len(crop_jobs_in_chunk)
    if n_jobs == 0:
        empty_crops: list[np.ndarray] | torch.Tensor = (
            torch.empty(
                (0, crop_side_pixels, crop_side_pixels, 3),
                dtype=torch.uint8,
                device=torch_device,
            )
            if return_gpu_crops
            else []
        )
        return [], empty_crops, 0

    raw_frame_indices: list[Any] = []
    image_ids: list[str] = []
    hands: list[str] = []
    bboxes_list: list[np.ndarray] = []
    for job in crop_jobs_in_chunk:
        f_idx, img_id, hand, bbox = _unpack_crop_job(job)
        raw_frame_indices.append(f_idx)
        image_ids.append(img_id)
        hands.append(hand)
        bboxes_list.append(bbox)
    bboxes_arr = np.stack(bboxes_list, axis=0)

    (
        params_list,
        valid_indices,
        valid_rotations,
        valid_focals,
        flip_x_np,
    ) = compute_perspective_crop_params_batch(
        bboxes_arr, hands, camera, crop_side_pixels, torch_device, use_warp=use_warp
    )

    m_valid = len(valid_indices)
    num_failed = n_jobs - m_valid
    if num_failed > 0:
        for idx, params in enumerate(params_list):
            if params is None:
                log.warning(
                    "[Skip] %s %s: perspective cropping failed (invalid ROI)",
                    image_ids[idx],
                    hands[idx],
                )

    if m_valid == 0:
        empty_crops = (
            torch.empty(
                (0, crop_side_pixels, crop_side_pixels, 3),
                dtype=torch.uint8,
                device=torch_device,
            )
            if return_gpu_crops
            else []
        )
        return [], empty_crops, num_failed

    records: list[dict[str, Any]] = []
    for job_i in valid_indices:
        idx = int(job_i)
        params = params_list[idx]
        assert params is not None
        records.append(
            {
                "image_id": image_ids[idx],
                "real_hand_side": hands[idx],
                "model_bbx_xys": params["model_bbx_xys"],
                "model_K": params["model_K"],
                "model_img_size": params["model_img_size"],
                "output_bbx_xys": params["output_bbx_xys"],
                "output_K": params["output_K"],
                "crop_to_source_camera_rotation": params["crop_to_source_rotation"],
            }
        )

    if (
        not isinstance(camera, (_FisheyeCamera, _PerspectiveCamera))
        or getattr(camera, "model_name", None) not in _FAST_CAMERA_MODEL_IDS
    ):
        crops_list = _crop_fallback_opencv(
            images_bgr_chunk,
            images_bgr_gpu,
            raw_frame_indices,
            valid_indices,
            params_list,
            camera,
            crop_side_pixels,
        )
        if return_gpu_crops:
            crops_tensor = torch.from_numpy(np.stack(crops_list, axis=0)).to(
                device=torch_device, dtype=torch.uint8
            )
            return records, crops_tensor, num_failed
        return records, crops_list, num_failed

    if images_bgr_gpu is not None:
        if (
            images_bgr_gpu.ndim != 4
            or images_bgr_gpu.shape[-1] != 3
            or images_bgr_gpu.dtype != torch.uint8
        ):
            raise ValueError(
                "images_bgr_gpu must be a (T, H, W, 3) uint8 tensor, "
                f"got shape={tuple(images_bgr_gpu.shape)} dtype={images_bgr_gpu.dtype}"
            )
        num_gpu_frames = int(images_bgr_gpu.shape[0])
        kernel_frame_indices_np = np.asarray(
            [int(raw_frame_indices[int(job_i)]) for job_i in valid_indices],
            dtype=np.int32,
        )
        if kernel_frame_indices_np.size and (
            int(kernel_frame_indices_np.min()) < 0
            or int(kernel_frame_indices_np.max()) >= num_gpu_frames
        ):
            raise IndexError(
                f"frame_idx out of bounds for images_bgr_gpu with {num_gpu_frames} frame(s)"
            )
        src_images_t = images_bgr_gpu.to(device=torch_device).contiguous()
    else:
        if images_bgr_chunk is None:
            raise ValueError(
                "Either images_bgr_chunk or images_bgr_gpu must be provided"
            )
        unique_frame_map: dict[Any, int] = {}
        unique_frames: list[np.ndarray] = []
        kernel_frame_indices_np = np.empty(m_valid, dtype=np.int32)
        for k, job_i in enumerate(valid_indices):
            f_idx = raw_frame_indices[int(job_i)]
            u_idx = unique_frame_map.get(f_idx)
            if u_idx is None:
                u_idx = len(unique_frames)
                unique_frame_map[f_idx] = u_idx
                unique_frames.append(np.ascontiguousarray(images_bgr_chunk[f_idx]))
            kernel_frame_indices_np[k] = u_idx
        stacked_np = np.stack(unique_frames, axis=0)
        src_images_t = torch.from_numpy(stacked_np)
        if torch_device.type == "cuda":
            src_images_t = src_images_t.to(device=torch_device, non_blocking=True)
        else:
            src_images_t = src_images_t.to(device=torch_device)

    frame_indices_t = torch.from_numpy(kernel_frame_indices_np).to(device=torch_device)
    rotations_t = torch.from_numpy(valid_rotations).to(device=torch_device)
    focals_t = torch.from_numpy(valid_focals).to(device=torch_device)
    flip_x_t = torch.from_numpy(flip_x_np).to(device=torch_device)

    should_use_warp = (
        (torch_device.type == "cuda" and wp is not None)
        if use_warp is None
        else bool(use_warp)
    )
    if should_use_warp:
        if wp is None:
            raise RuntimeError("use_warp=True requested, but warp is not installed")
        crops_tensor = _launch_warp_perspective_crop(
            src_images_t,
            frame_indices_t,
            rotations_t,
            focals_t,
            flip_x_t,
            camera,
            crop_side_pixels,
        )
    else:
        crops_tensor = _perspective_crop_u8_torch(
            src_images_t,
            frame_indices_t,
            rotations_t,
            focals_t,
            flip_x_t,
            camera,
            crop_side_pixels,
        )

    if return_gpu_crops:
        return records, crops_tensor, num_failed

    crops_cpu = crops_tensor.detach().cpu().numpy()
    crops_list = [crops_cpu[i] for i in range(m_valid)]
    return records, crops_list, num_failed


def supports_gpu_perspective_crop(camera_model_name: str | None) -> bool:
    """Return True when ``camera_model_name`` is accelerated by ``crop_chunk_gpu``."""
    return camera_model_name in _FAST_CAMERA_MODEL_IDS


__all__ = [
    "compute_perspective_crop_params_batch",
    "crop_chunk_gpu",
    "fisheye_unproject_torch",
    "rational_unproject_torch",
    "supports_gpu_perspective_crop",
]
