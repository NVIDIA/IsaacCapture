// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "inc/media_transport/streams.hpp"

#include <stdexcept>
namespace isaaccapture::media_transport
{
void validate_stream_config(const StreamConfig& c)
{
    auto valid = [](const std::string& s, std::size_t limit)
    { return !s.empty() && s.size() <= limit && s.find('\0') == std::string::npos; };
    if (!valid(c.name, 256) || !valid(c.format.media_type, 64) || !valid(c.format.encoding, 128) ||
        !c.format.sample_rate || c.format.sample_rate > 1000000000 || !c.format.channels || c.format.channels > 65536 ||
        !c.capacity || c.capacity > 4096 || !c.max_queue_bytes || c.max_queue_bytes > 64 * 1024 * 1024 ||
        (c.overflow != StreamOverflow::RejectNewest && c.overflow != StreamOverflow::DropOldest))
        throw std::invalid_argument("Invalid continuous stream format or queue bounds");
}
void validate_stream_block(const StreamBlock& b)
{
    if (b.data.empty() || b.data.size() > max_stream_block_bytes || !b.sample_count || !b.capture_ns || !b.duration_ns)
        throw std::invalid_argument("Stream blocks require bounded payload, samples, capture time and duration");
}
}
