// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/kavana_plugin/emg_ring.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace plugins
{
namespace kavana
{

EmgRing::EmgRing(std::size_t capacity_samples) : capacity_(capacity_samples), data_(capacity_samples * kModelChannels)
{
    if (capacity_samples == 0)
        throw std::invalid_argument("EmgRing: capacity must be positive");
}

void EmgRing::reset(float scale, int bits)
{
    std::lock_guard lock(mutex_);
    written_ = 0;
    ++stream_;
    newest_ns_ = 0;
    first_ns_ = 0;
    scale_ = scale;
    bits_ = bits;
}

void EmgRing::push(std::span<const float> channel_major,
                   std::size_t samples_per_channel,
                   std::int64_t newest_ns,
                   std::size_t missing)
{
    if (channel_major.size() != samples_per_channel * kModelChannels)
        throw std::invalid_argument("EmgRing: a frame needs 8 channels of samples_per_channel values");
    std::lock_guard lock(mutex_);
    if (missing > 0 && written_ > 0 && samples_per_channel > 0)
    {
        std::array<float, kModelChannels> before{};
        std::copy_n(data_.data() + ((written_ - 1) % capacity_) * kModelChannels, kModelChannels, before.begin());
        for (std::size_t i = 0; i < missing; ++i)
        {
            const float t = static_cast<float>(i + 1) / static_cast<float>(missing + 1);
            float* row = data_.data() + ((written_ + i) % capacity_) * kModelChannels;
            for (std::size_t c = 0; c < kModelChannels; ++c)
                row[c] = before[c] + t * (channel_major[c * samples_per_channel] - before[c]);
        }
        written_ += missing;
    }
    for (std::size_t i = 0; i < samples_per_channel; ++i)
    {
        float* row = data_.data() + ((written_ + i) % capacity_) * kModelChannels;
        for (std::size_t c = 0; c < kModelChannels; ++c)
            row[c] = channel_major[c * samples_per_channel + i];
    }
    if (written_ == 0)
        first_ns_ = newest_ns;
    written_ += samples_per_channel;
    newest_ns_ = newest_ns;
}

bool EmgRing::snapshot(std::size_t count, Snapshot& out) const
{
    if (count > capacity_)
        throw std::invalid_argument("EmgRing: snapshot longer than the ring");
    std::lock_guard lock(mutex_);
    out.stream = stream_;
    out.written = written_;
    out.newest_ns = newest_ns_;
    out.first_ns = first_ns_;
    out.scale = scale_;
    out.bits = bits_;
    if (written_ < count)
    {
        out.samples.clear();
        return false;
    }
    out.samples.resize(count * kModelChannels);
    const std::uint64_t start = written_ - count;
    for (std::size_t s = 0; s < count; ++s)
    {
        const float* row = data_.data() + ((start + s) % capacity_) * kModelChannels;
        std::copy(row, row + kModelChannels, out.samples.data() + s * kModelChannels);
    }
    return true;
}

std::uint64_t EmgRing::written() const
{
    std::lock_guard lock(mutex_);
    return written_;
}

std::uint64_t EmgRing::stream() const
{
    std::lock_guard lock(mutex_);
    return stream_;
}

} // namespace kavana
} // namespace plugins
