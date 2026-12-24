// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sidecar.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <vector>

namespace plugins
{
namespace kavana
{

//! The last samples of one band's EMG, band channel order. One writer (the band's reader thread) pushes SDK frames;
//! one reader (the hand's model thread) takes snapshots. A stream is a run of EMG with no long gap: reset() begins
//! the next, and a snapshot says which stream it came from, so the reader can restart what depends on continuity.
class EmgRing
{
public:
    explicit EmgRing(std::size_t capacity_samples);

    //! Starts a new stream: drops every sample, sets the scale and resolution its values carry.
    void reset(float scale, int bits);

    //! Appends one SDK frame: `channel_major[c * samples_per_channel + i]`, 8 channels. `newest_ns` is the
    //! CLOCK_MONOTONIC time of the frame's last sample. `missing` samples were lost just before the frame: they are
    //! filled with a straight line per channel, so the samples around them keep their distance in time.
    void push(std::span<const float> channel_major,
              std::size_t samples_per_channel,
              std::int64_t newest_ns,
              std::size_t missing = 0);

    struct Snapshot
    {
        std::vector<float> samples; //!< sample-major, `samples[s * 8 + band_channel]`, oldest first
        std::uint64_t stream = 0; //!< increments with each reset()
        std::uint64_t written = 0; //!< samples in this stream, filled ones included; a new snapshot has a larger one
        std::int64_t newest_ns = 0; //!< time of the newest sample
        std::int64_t first_ns = 0; //!< time of the stream's first frame's last sample
        float scale = 0;
        int bits = 0;
    };

    //! Copies the last `count` samples into `out` (reusing its storage). False, with `out`'s counters still set and
    //! `out.samples` empty, while the stream holds fewer than `count`.
    bool snapshot(std::size_t count, Snapshot& out) const;

    std::uint64_t written() const;
    //! The current stream, as Snapshot::stream.
    std::uint64_t stream() const;
    std::size_t capacity() const
    {
        return capacity_;
    }

private:
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::vector<float> data_; //!< capacity_ × 8, sample-major
    std::uint64_t written_ = 0;
    std::uint64_t stream_ = 0;
    std::int64_t newest_ns_ = 0;
    std::int64_t first_ns_ = 0;
    float scale_ = 0;
    int bits_ = 0;
};

} // namespace kavana
} // namespace plugins
