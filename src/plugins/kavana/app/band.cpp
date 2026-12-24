// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "band.hpp"

#include <kavana_plugin/log_text.hpp>
#include <log_bridge/logger.hpp>

#include <cmath>
#include <ctime>
#include <span>
#include <utility>
#include <vector>

namespace plugins
{
namespace kavana
{
namespace
{

constexpr std::uint32_t kOpenTimeoutMs = 20'000;
constexpr std::uint32_t kReadTimeoutMs = 200;
constexpr std::uint32_t kResolutionBits = 24;
//! A longer gap in the EMG starts a new stream; a shorter one is filled.
constexpr double kMaxFilledGapUs = 50'000;
constexpr std::chrono::seconds kReopenDelay{ 3 };
//! A refused EMG start waits longer: a licence renewal or a sign-in elsewhere may lift it.
constexpr std::chrono::seconds kRefusedDelay{ 30 };

std::shared_ptr<spdlog::logger> logger()
{
    return isaaccapture::Logger::get("isaaccapture.plugins.kavana.Band");
}

const char* tier_name(kavana_tier tier)
{
    switch (tier)
    {
    case KAVANA_TIER_FREE:
        return "FREE";
    case KAVANA_TIER_PLUS:
        return "PLUS";
    case KAVANA_TIER_PRO:
        return "PRO";
    default:
        return "unknown";
    }
}

} // namespace

Band::Band(kavana_context* context, std::string side, std::string name, int odr_hz, EmgRing& ring)
    : context_(context), side_(std::move(side)), name_(std::move(name)), odr_hz_(odr_hz), ring_(ring)
{
    thread_ = std::thread([this] { run(); });
}

Band::~Band()
{
    request_stop();
    join();
}

void Band::request_stop()
{
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    wake_.notify_all();
}

void Band::join()
{
    if (thread_.joinable())
        thread_.join();
}

std::string Band::state() const
{
    std::lock_guard lock(mutex_);
    return state_;
}

void Band::set_state(std::string state)
{
    std::lock_guard lock(mutex_);
    state_ = std::move(state);
}

bool Band::pause(std::chrono::milliseconds duration)
{
    std::unique_lock lock(mutex_);
    return !wake_.wait_for(lock, duration, [this] { return stop_.load(); });
}

void Band::run()
{
    while (!stop_)
    {
        kavana_device* device = open_and_start();
        if (device)
        {
            set_state("streaming");
            read_until_lost(device);
            set_state("closing");
            kavana_device_close(device); // EMG off, then the link; about 2 s
        }
        if (stop_)
            break;
        const auto delay = refused_ ? kRefusedDelay : kReopenDelay;
        set_state(refused_ ? "licence refused, retrying" : "waiting to reopen");
        logger()->info("{} band: opening again in {} s", side_, delay.count());
        if (!pause(delay))
            break;
    }
    set_state("stopped");
}

kavana_device* Band::open_and_start()
{
    set_state("opening");
    refused_ = false;
    kavana_device_options options;
    kavana_device_options_init(&options);
    options.name = name_.c_str();
    options.timeout_ms = kOpenTimeoutMs;
    kavana_device* device = nullptr;
    kavana_result result = kavana_device_open(context_, &options, &device);
    if (result != KAVANA_OK)
    {
        logger()->warn("{} band: open failed: {}: {}", side_, kavana_result_str(result), log_text(kavana_last_error()));
        return nullptr;
    }

    kavana_device_info info;
    kavana_device_info_init(&info);
    if (kavana_device_get_info(device, &info) == KAVANA_OK)
        logger()->debug("{} band: opened {} ({}), firmware {}", side_, info.name, info.address, info.firmware);
    kavana_license license;
    kavana_license_init(&license);
    if (kavana_device_get_license(device, 0, &license) == KAVANA_OK)
    {
        if (!license.valid)
            logger()->warn("{} band: the licence is not valid", side_);
        logger()->debug("{} band: licence {}", side_, tier_name(license.tier));
    }

    kavana_emg_config config;
    kavana_emg_config_init(&config);
    config.odr_hz = static_cast<std::uint32_t>(odr_hz_);
    config.resolution_bits = kResolutionBits;
    result = kavana_emg_start(device, &config);
    if (result != KAVANA_OK)
    {
        refused_ = result == KAVANA_E_LICENSE || result == KAVANA_E_LINK_RATE;
        // The SDK's text says what the band's tier allows and whether the SDK is signed in.
        logger()->error("{} band: EMG at {} Hz {}-bit refused: {}: {}", side_, odr_hz_, kResolutionBits,
                        kavana_result_str(result), log_text(kavana_last_error()));
        set_state("closing");
        kavana_device_close(device);
        return nullptr;
    }
    if (counters_.opens++ == 0)
    {
        timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        counters_.first_emg_ns = static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
    }
    logger()->info("{} band: connected, EMG on", side_);
    return device;
}

void Band::read_until_lost(kavana_device* device)
{
    std::vector<float> buffer(KAVANA_MAX_FRAME_VALUES);
    bool first = true;
    float scale = 0;
    std::uint32_t bits = 0;
    std::uint64_t next_device_us = 0;
    while (!stop_)
    {
        kavana_emg_frame frame;
        kavana_emg_frame_init(&frame);
        const kavana_result result = kavana_emg_read(device, &frame, buffer.data(), buffer.size(), kReadTimeoutMs);
        if (result == KAVANA_E_TIMEOUT)
        {
            if (kavana_device_get_state(device) == KAVANA_DEVICE_DISCONNECTED)
            {
                logger()->warn("{} band: disconnected", side_);
                return;
            }
            continue;
        }
        if (result != KAVANA_OK)
        {
            logger()->warn(
                "{} band: EMG read ended: {}: {}", side_, kavana_result_str(result), log_text(kavana_last_error()));
            return;
        }
        if (frame.channels != kModelChannels || frame.samples_per_channel == 0)
        {
            logger()->error(
                "{} band: EMG frame with {} channels, the models need {}", side_, frame.channels, kModelChannels);
            return;
        }
        std::size_t missing = 0; // samples to fill in before this frame
        if (first || frame.scale != scale || frame.resolution_bits != bits)
        {
            // A new stream for the models: its own scale, and no samples from before.
            scale = frame.scale;
            bits = frame.resolution_bits;
            ring_.reset(scale, static_cast<int>(bits));
            first = false;
        }
        else
        {
            const bool gap = frame.flags & KAVANA_FRAME_GAP_BEFORE;
            const bool dropped = frame.flags & KAVANA_FRAME_DROPPED_BEFORE;
            if (gap || dropped)
            {
                const double period_us = static_cast<double>(frame.sample_period_ns) * 1e-3;
                const double gap_us = frame.device_time_us > next_device_us ?
                                          static_cast<double>(frame.device_time_us - next_device_us) :
                                          0;
                if (period_us > 0)
                    missing = static_cast<std::size_t>(std::llround(gap_us / period_us));
                if (gap)
                {
                    ++counters_.gap_frames;
                    counters_.lost_samples += missing;
                }
                if (dropped)
                    ++counters_.drop_frames;
                // Too long to fill, or of unknown length: no window may join the samples on its two sides.
                if (missing == 0 || gap_us > kMaxFilledGapUs)
                {
                    ring_.reset(scale, static_cast<int>(bits));
                    missing = 0;
                }
            }
        }
        const std::size_t n = frame.samples_per_channel;
        next_device_us = frame.device_time_us +
                         static_cast<std::uint64_t>(std::llround(static_cast<double>(n * frame.sample_period_ns) * 1e-3));
        const std::int64_t newest_ns = frame.host_time_ns + static_cast<std::int64_t>(n - 1) * frame.sample_period_ns;
        ring_.push(std::span<const float>(buffer.data(), n * kModelChannels), n, newest_ns, missing);
        ++counters_.frames;
        counters_.samples += n;
    }
}

} // namespace kavana
} // namespace plugins
