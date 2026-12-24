// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "band.hpp"

#include <kavana_plugin/emg_ring.hpp>
#include <kavana_plugin/fk.hpp>
#include <kavana_plugin/hold.hpp>
#include <kavana_plugin/pipeline.hpp>

#include <array>
#include <condition_variable>
#include <cstdint>
#include <kavana.h>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace plugins
{
namespace kavana
{

struct HandConfig
{
    std::string band; //!< the band's name (or the end of it), or its Bluetooth address
    std::string model; //!< trained .onnx with its .json sidecar next to it; empty = the built-in toy
};

struct KavanaPluginConfig
{
    std::optional<HandConfig> left;
    std::optional<HandConfig> right;
    std::string bluetooth_adapter; //!< e.g. "hci1"; empty = BlueZ's default
};

//! KAVANA_BAND_LEFT / _RIGHT, KAVANA_MODEL_LEFT / _RIGHT, KAVANA_BLUETOOTH_ADAPTER. Throws std::invalid_argument
//! when no band is set, or both sides name the same band.
KavanaPluginConfig config_from_environment();

//! One hand: its band, the ring between them, and a model thread that turns the last window into angles every hop.
class Hand
{
public:
    Hand(kavana_context* context, std::string side, const HandConfig& config, std::int64_t start_ns);
    ~Hand();
    Hand(const Hand&) = delete;
    Hand& operator=(const Hand&) = delete;

    void request_stop();
    void join();

    //! What the model thread has produced, with the counts since the previous call of take_interval().
    struct Interval
    {
        std::optional<AnglePipeline::Result> last; //!< the latest angles, if any yet
        std::optional<std::int64_t> last_angles_ns; //!< when their window of new EMG was taken (CLOCK_MONOTONIC)
        std::optional<std::int64_t> last_emg_ns; //!< the time of the newest sample behind them
        std::uint64_t runs = 0;
        double model_ms_sum = 0;
        double model_ms_max = 0;
        double fill = 0; //!< share of the first window collected, while the stream has fewer samples than it needs
    };
    Interval take_interval();

    //! The latest angles and when their EMG window was taken, without touching take_interval()'s counts.
    struct Latest
    {
        std::optional<Angles> angles;
        std::optional<std::int64_t> angles_ns; //!< CLOCK_MONOTONIC
        std::optional<std::int64_t> emg_ns; //!< the newest sample behind them
    };
    Latest latest();

    //! What the start-up hold counts from: when the band's EMG first started, or start_ns() until it has.
    std::int64_t hold_start_ns() const;

    const std::string& side() const
    {
        return side_;
    }
    const Band& band() const
    {
        return *band_;
    }
    const AnglePipeline& pipeline() const
    {
        return pipeline_;
    }
    std::int64_t start_ns() const
    {
        return start_ns_;
    }
    bool is_left() const
    {
        return side_ == "left";
    }
    //! The model's own hand geometry when its sidecar has one, else the built-in generic hand.
    const HandGeometry& geometry() const
    {
        return geometry_;
    }

private:
    void run_model();

    std::string side_;
    std::int64_t start_ns_;
    AnglePipeline pipeline_;
    HandGeometry geometry_;
    EmgRing ring_;
    std::unique_ptr<Band> band_;

    std::mutex mutex_;
    std::condition_variable wake_;
    bool stop_ = false;
    Interval interval_;
    std::thread model_thread_;
};

//! The Kavana C SDK context (signed in when a session is stored) and the configured hands.
class KavanaPlugin
{
public:
    explicit KavanaPlugin(const KavanaPluginConfig& config);
    ~KavanaPlugin();
    KavanaPlugin(const KavanaPlugin&) = delete;
    KavanaPlugin& operator=(const KavanaPlugin&) = delete;

    //! The hand for side 0 (left) or 1 (right); nullptr when that side has no band.
    Hand* hand(std::size_t side)
    {
        return hands_[side].get();
    }

    //! Logs one line per hand: hold state, EMG rate and lost samples. With `band_check`, everything for a band's setup
    //! instead: rates, gaps, drops, model time, hold state, angles, process CPU (otherwise at debug level).
    void log_summary(std::int64_t now_ns, double seconds, double cpu_percent, bool band_check);

private:
    struct Previous
    {
        std::uint64_t frames = 0;
        std::uint64_t samples = 0;
        std::uint64_t gap_frames = 0;
        std::uint64_t lost_samples = 0;
        std::uint64_t drop_frames = 0;
    };

    kavana_context* context_ = nullptr;
    std::array<std::unique_ptr<Hand>, 2> hands_;
    std::array<Previous, 2> previous_{};
};

//! CLOCK_MONOTONIC in nanoseconds: the clock of the SDK's frame times.
std::int64_t monotonic_now_ns();

} // namespace kavana
} // namespace plugins
