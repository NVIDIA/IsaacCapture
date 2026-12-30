// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <kavana_plugin/emg_ring.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <kavana.h>
#include <mutex>
#include <string>
#include <thread>

namespace plugins
{
namespace kavana
{

//! Totals since the plugin started, over every reconnect. Written by the band's thread, read from any.
struct BandCounters
{
    std::atomic<std::uint64_t> frames{ 0 };
    std::atomic<std::uint64_t> samples{ 0 };
    std::atomic<std::uint64_t> gap_frames{ 0 }; //!< frames flagged KAVANA_FRAME_GAP_BEFORE
    std::atomic<std::uint64_t> lost_samples{ 0 }; //!< samples missing before them, from the band clock
    std::atomic<std::uint64_t> drop_frames{ 0 }; //!< frames flagged KAVANA_FRAME_DROPPED_BEFORE
    std::atomic<std::uint64_t> opens{ 0 }; //!< EMG streams started
    std::atomic<std::int64_t> first_emg_ns{ 0 }; //!< CLOCK_MONOTONIC when EMG first started; 0 until then
};

//! One band on its own thread: opens it by name, starts EMG at `odr_hz` and 24 bits, and drains every frame into
//! `ring` (a new stream per EMG start and after a long gap; short gaps are filled). When the band is lost or refuses,
//! the thread closes the handle and opens it again after a pause. The thread is the band's only reader, so nothing
//! reads a handle being closed.
class Band
{
public:
    Band(kavana_context* context, std::string side, std::string name, int odr_hz, EmgRing& ring);
    ~Band();
    Band(const Band&) = delete;
    Band& operator=(const Band&) = delete;

    //! Asks the thread to close the band and end; join() waits for it (closing takes about 2 s).
    void request_stop();
    void join();

    const std::string& name() const
    {
        return name_;
    }
    const BandCounters& counters() const
    {
        return counters_;
    }
    //! "opening", "streaming", "licence refused", ...
    std::string state() const;

private:
    void run();
    //! Opens the band and starts EMG; nullptr (after logging why) if it did not work.
    kavana_device* open_and_start();
    void read_until_lost(kavana_device* device);
    void set_state(std::string state);
    //! Sleeps up to `duration`; false when a stop came meanwhile.
    bool pause(std::chrono::milliseconds duration);

    kavana_context* context_;
    std::string side_;
    std::string name_;
    int odr_hz_;
    EmgRing& ring_;
    BandCounters counters_;
    bool refused_ = false; //!< the last EMG start was refused by the licence or the link

    std::atomic<bool> stop_{ false };
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::string state_ = "starting";
    std::thread thread_;
};

} // namespace kavana
} // namespace plugins
