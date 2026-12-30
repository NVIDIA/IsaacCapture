// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace plugins::camera_replay
{

// The video formats whose Annex-B byte streams are split.
enum class Codec
{
    H264,
    HEVC,
};

// One access unit of a byte stream: a coded picture, with the parameter sets and the SEI
// that precede it. It is what a decoder takes at a time.
struct AccessUnit
{
    std::size_t offset = 0; // of its first start code, the zero bytes before it included
    std::size_t size = 0; // up to the next access unit, or to the end of the stream
    bool keyframe = false; // an IDR picture (H.264) or an IRAP picture (HEVC)
};

/**
 * @brief Splits an Annex-B byte stream, with start codes of three or four bytes, into its
 * access units. One begins at the first delimiter, parameter set or SEI after a picture, or
 * at the first slice of the next picture. Units after the last picture are left out.
 * Nothing is decoded: a slice is told by its type and by the first bit of its header.
 * @throws std::invalid_argument, with the reason as a phrase that follows the stream's name,
 * for a stream that is empty, has no start code first, no picture, no keyframe first, or
 * units of a further layer or view (MVC, SVC, MV-HEVC).
 */
std::vector<AccessUnit> split_access_units(std::span<const std::uint8_t> stream, Codec codec);

} // namespace plugins::camera_replay
