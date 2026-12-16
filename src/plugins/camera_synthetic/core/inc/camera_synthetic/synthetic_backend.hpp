// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <camera/camera_source.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace plugins::camera_synthetic
{

/**
 * @brief A camera that needs no hardware. Options: `width`, `height`, `fps`, `streams`,
 * `format` (bgra8, rgba8, gray8, nv12 or yuyv) and `imu`, the rate of an inertial sensor.
 *
 * Frame n of stream s starts with n as eight little-endian bytes; every other byte of the
 * image is synthetic_fill(n, s). A reader can therefore check that it got the whole of the
 * frame it was told about. The image's device time is n frame periods, the clock of a sensor
 * that started with its first capture. Reading n of the inertial sensor is
 * synthetic_imu_sample(n, rate), with its time on the host's clock added.
 */
core::camera::Backend synthetic_backend();

// The value of every byte of a synthetic image after its first eight.
constexpr std::byte synthetic_fill(std::uint64_t frame, std::size_t stream)
{
    return static_cast<std::byte>((frame + 17 * stream) & 0xff);
}

// The frame number a synthetic image starts with.
std::uint64_t synthetic_frame_number(std::span<const std::byte> image);

// Sample `number` of a synthetic inertial sensor of `rate` samples per second, without its
// time on the host's clock: the sensor's own time is the sample's place in the sequence, the
// sensor is at rest, and it turns about its z axis at a speed that says which sample it is.
core::camera::ImuSample synthetic_imu_sample(std::uint64_t number, std::uint32_t rate);

} // namespace plugins::camera_synthetic
