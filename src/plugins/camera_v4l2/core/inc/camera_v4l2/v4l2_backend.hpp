// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/camera_source.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

struct v4l2_pix_format; // <linux/videodev2.h>

namespace plugins::camera_v4l2
{

/**
 * @brief Cameras the Linux kernel has a video capture driver for, read through V4L2. Options:
 * `device` (the video node, /dev/video0 by default), `format` (`grey`, `yuyv` for colour, or
 * `y8i` for a stereo camera that delivers its left and right image in one frame), `width`
 * and `height`, and `fps`.
 *
 * A `grey` camera publishes one gray8 stream and a `yuyv` camera one yuyv stream. A `y8i`
 * camera publishes two gray8 streams, left and right, as one frame set: both come out of one
 * buffer of the driver, so they are one capture.
 */
core::camera::Backend v4l2_backend();

/**
 * @brief Splits an image of pixel pairs, each the left image's byte followed by the right
 * image's, into the two images.
 * @param pairs `height` rows, `pair_stride` bytes from the start of one to the start of the
 * next, each beginning with `width` pairs.
 * @param left, right `width * height` bytes each, rows without padding.
 */
void split_pixel_pairs(std::span<const std::byte> pairs,
                       std::size_t pair_stride,
                       std::uint32_t width,
                       std::uint32_t height,
                       std::span<std::byte> left,
                       std::span<std::byte> right);

/**
 * @brief What a driver's format says of a luma and chroma image's values: the matrix that
 * takes them to RGB, and their range. A field the driver leaves at its default, or does not
 * carry, is the colour space's default as V4L2 defines it; a driver that names no colour
 * space says nothing, and both are unknown.
 */
core::camera::ColorMatrix color_matrix_of(const v4l2_pix_format& format);
core::camera::ColorRange color_range_of(const v4l2_pix_format& format);

} // namespace plugins::camera_v4l2
