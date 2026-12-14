// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <media_transport/transport.hpp>

#include <stdexcept>

enum class StereoMatch
{
    Pair,
    DropLeft,
    DropRight,
    DropBoth
};
inline StereoMatch stereo_match(const isaaccapture::media_transport::DecodedFrame& left,
                                const isaaccapture::media_transport::DecodedFrame& right)
{
    if (!left.frame_id || !right.frame_id || !left.sender_timestamp_us || !right.sender_timestamp_us)
        throw std::runtime_error("Stereo pairing requires frame IDs and sender timestamps on both tracks");
    if (*left.sender_timestamp_us < *right.sender_timestamp_us)
        return StereoMatch::DropLeft;
    if (*right.sender_timestamp_us < *left.sender_timestamp_us)
        return StereoMatch::DropRight;
    // Exact group timestamps and sequence IDs survive network reordering and skipped frames.
    return left.frame_id == right.frame_id ? StereoMatch::Pair : StereoMatch::DropBoth;
}
