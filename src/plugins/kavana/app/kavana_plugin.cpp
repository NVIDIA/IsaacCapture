// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "kavana_plugin.hpp"

#include <kavana_plugin/log_text.hpp>
#include <log_bridge/logger.hpp>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <stdexcept>
#include <utility>

namespace plugins
{
namespace kavana
{
namespace
{

constexpr int kOrtThreadsPerHand = 2;
constexpr std::size_t kRingSeconds = 4;

std::shared_ptr<spdlog::logger> logger()
{
    return isaaccapture::Logger::get("isaaccapture.plugins.kavana.KavanaPlugin");
}

std::string env(const char* name)
{
    const char* value = std::getenv(name);
    return value ? std::string(value) : std::string();
}

spdlog::level::level_enum to_spdlog(kavana_log_level level)
{
    switch (level)
    {
    case KAVANA_LOG_ERROR:
        return spdlog::level::err;
    case KAVANA_LOG_WARN:
        return spdlog::level::warn;
    case KAVANA_LOG_INFO:
        return spdlog::level::info;
    default:
        return spdlog::level::debug;
    }
}

// Called on the SDK's threads: only hands the message to the logger.
void sdk_log(void*, kavana_log_level level, const char* message)
{
    static const auto sdk = isaaccapture::Logger::get("isaaccapture.plugins.kavana.sdk");
    sdk->log(to_spdlog(level), "{}", log_text(message));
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

void sign_in(kavana_context* context)
{
    kavana_account account;
    kavana_account_init(&account);
    const kavana_result result = kavana_sign_in_stored(context, &account);
    if (result == KAVANA_OK)
    {
        logger()->info("signed in to the Mudra cloud");
        logger()->debug("account tier {}", tier_name(account.tier));
    }
    else if (result == KAVANA_E_NOT_SIGNED_IN)
        logger()->warn(
            "not signed in to the Mudra cloud: a band keeps only the licence it already holds, and 2 kHz "
            "EMG needs PLUS or PRO. Sign in once with `kavana-cli signin <email>`.");
    else
        logger()->warn(
            "not signed in to the Mudra cloud: the stored Mudra session did not resume ({}: {}). Sign in again with "
            "`kavana-cli signin <email>`.",
            kavana_result_str(result), log_text(kavana_last_error()));
}

LoadedModel load_hand_model(const std::string& side, const HandConfig& config)
{
    LoadedModel loaded = load_model(config.model, kOrtThreadsPerHand);
    if (loaded.sidecar.builtin)
        loaded.sidecar.hand = side;
    else if (loaded.sidecar.hand != side)
        logger()->warn("{} hand: the model was trained on the {} hand", side, loaded.sidecar.hand);
    const int fs = loaded.sidecar.fs_hz;
    if (fs != 500 && fs != 1000 && fs != 2000 && fs != 4000)
        throw std::invalid_argument(side + " hand: the model's fs_hz " + std::to_string(fs) +
                                    " is not a band EMG rate (500, 1000, 2000, 4000)");
    logger()->info("{} hand: {} model", side, loaded.sidecar.builtin ? "toy" : "trained");
    logger()->debug("{} hand: band {}, model: {}", side, config.band, loaded.model->description());
    return loaded;
}

HandGeometry hand_geometry(const std::string& side, const Sidecar& sidecar)
{
    if (sidecar.hand_geometry_json.empty())
    {
        logger()->debug("{} hand: hand geometry: generic (built in)", side);
        return generic_hand();
    }
    std::string error;
    std::optional<HandGeometry> geometry = hand_geometry_from_json(sidecar.hand_geometry_json, &error);
    if (!geometry)
        throw std::invalid_argument(side + " hand: the model's hand_geometry: " + error);
    // Only where it came from: the sidecar's own description of the hand stays out of the logs.
    logger()->debug("{} hand: hand geometry: from the model", side);
    return *geometry;
}

std::string brief_angles(const Angles& angles)
{
    static constexpr const char* kFingers[] = { "thumb", "index", "middle", "ring", "pinky" };
    std::string out;
    for (std::size_t f = 0; f < 5; ++f)
    {
        out += (f ? "  " : "") + std::string(kFingers[f]);
        for (std::size_t j = 0; j < 4; ++j)
        {
            const double a = angles[f * 4 + j];
            out += ' ' + (std::isfinite(a) ? std::to_string(std::lround(a)) : std::string("nan"));
        }
    }
    return out;
}

} // namespace

std::int64_t monotonic_now_ns()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

KavanaPluginConfig config_from_environment()
{
    KavanaPluginConfig config;
    if (std::string band = env("KAVANA_BAND_LEFT"); !band.empty())
        config.left = HandConfig{ band, env("KAVANA_MODEL_LEFT") };
    if (std::string band = env("KAVANA_BAND_RIGHT"); !band.empty())
        config.right = HandConfig{ band, env("KAVANA_MODEL_RIGHT") };
    config.bluetooth_adapter = env("KAVANA_BLUETOOTH_ADAPTER");
    if (!config.left && !config.right)
        throw std::invalid_argument("set KAVANA_BAND_LEFT and/or KAVANA_BAND_RIGHT to a band's name or Bluetooth address");
    if (config.left && config.right && config.left->band == config.right->band)
        throw std::invalid_argument("KAVANA_BAND_LEFT and KAVANA_BAND_RIGHT name the same band");
    return config;
}

// ---------------------------------------------------------------------------------------------------------------- Hand

Hand::Hand(kavana_context* context, std::string side, const HandConfig& config, std::int64_t start_ns)
    : side_(std::move(side)),
      start_ns_(start_ns),
      pipeline_(load_hand_model(side_, config)),
      geometry_(hand_geometry(side_, pipeline_.sidecar())),
      ring_(std::max(pipeline_.sidecar().samples_needed() * 2,
                     kRingSeconds * static_cast<std::size_t>(pipeline_.sidecar().fs_hz))),
      band_(std::make_unique<Band>(context, side_, config.band, pipeline_.sidecar().fs_hz, ring_)),
      model_thread_([this] { run_model(); })
{
}

Hand::~Hand()
{
    request_stop();
    join();
}

void Hand::request_stop()
{
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    wake_.notify_all();
    band_->request_stop();
}

void Hand::join()
{
    if (model_thread_.joinable())
        model_thread_.join();
    band_->join();
}

Hand::Interval Hand::take_interval()
{
    std::lock_guard lock(mutex_);
    Interval out = interval_;
    interval_.runs = 0;
    interval_.model_ms_sum = 0;
    interval_.model_ms_max = 0;
    return out;
}

Hand::Latest Hand::latest()
{
    std::lock_guard lock(mutex_);
    Latest out;
    if (interval_.last)
        out.angles = interval_.last->angles;
    out.angles_ns = interval_.last_angles_ns;
    out.emg_ns = interval_.last_emg_ns;
    return out;
}

std::int64_t Hand::hold_start_ns() const
{
    const std::int64_t first = band_->counters().first_emg_ns.load();
    return first != 0 ? first : start_ns_;
}

void Hand::run_model()
{
    const Sidecar& sidecar = pipeline_.sidecar();
    const auto hop =
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(sidecar.hop_s));
    const std::size_t need = sidecar.samples_needed();
    EmgRing::Snapshot snapshot;
    AnglePipeline::Result result;
    std::uint64_t last_stream = 0;
    std::uint64_t last_written = 0;
    auto next = std::chrono::steady_clock::now();
    for (;;)
    {
        next += hop;
        const auto now = std::chrono::steady_clock::now();
        if (next < now - hop)
            next = now; // fell behind (a slow inference): no burst to catch up
        {
            std::unique_lock lock(mutex_);
            if (wake_.wait_until(lock, next, [this] { return stop_; }))
                return;
        }
        const bool full = ring_.snapshot(need, snapshot);
        if (!full)
        {
            std::lock_guard lock(mutex_);
            interval_.fill = static_cast<double>(snapshot.written) / static_cast<double>(need);
            continue;
        }
        if (snapshot.stream == last_stream && snapshot.written == last_written)
            continue; // no new EMG since the last window
        last_stream = snapshot.stream;
        last_written = snapshot.written;
        const std::int64_t taken_ns = monotonic_now_ns();
        try
        {
            pipeline_.run(snapshot, result);
        }
        catch (const std::exception& e)
        {
            logger()->error("{} hand: inference failed", side_);
            logger()->debug("{} hand: {}", side_, e.what()); // the runtime's text describes the model
            continue;
        }
        if (ring_.stream() != snapshot.stream)
            continue; // the EMG was interrupted meanwhile: these angles are from before
        std::lock_guard lock(mutex_);
        interval_.last = result;
        interval_.last_angles_ns = taken_ns; // not when inference ended: a slow one must not renew the hold
        interval_.last_emg_ns = snapshot.newest_ns;
        interval_.fill = 1.0;
        ++interval_.runs;
        interval_.model_ms_sum += result.model_ms;
        interval_.model_ms_max = std::max(interval_.model_ms_max, result.model_ms);
    }
}

// -------------------------------------------------------------------------------------------------------- KavanaPlugin

KavanaPlugin::KavanaPlugin(const KavanaPluginConfig& config)
{
    kavana_context_options options;
    kavana_context_options_init(&options);
    options.bluetooth_adapter = config.bluetooth_adapter.empty() ? nullptr : config.bluetooth_adapter.c_str();
    options.log_fn = sdk_log;
    const kavana_result result = kavana_context_create(&options, &context_);
    if (result != KAVANA_OK)
        throw std::runtime_error(std::string("Kavana C SDK: ") + kavana_result_str(result) + ": " +
                                 log_text(kavana_last_error()));
    logger()->info("Kavana C SDK {}", kavana_version());
    if (!config.bluetooth_adapter.empty())
        logger()->debug("Bluetooth adapter {}", config.bluetooth_adapter);
    sign_in(context_);

    const std::int64_t start = monotonic_now_ns();
    try
    {
        if (config.left)
            hands_[0] = std::make_unique<Hand>(context_, "left", *config.left, start);
        if (config.right)
            hands_[1] = std::make_unique<Hand>(context_, "right", *config.right, start);
    }
    catch (...)
    {
        hands_ = {};
        kavana_context_destroy(context_);
        throw;
    }
}

KavanaPlugin::~KavanaPlugin()
{
    // Every band closes on its own thread, so they close together.
    for (auto& hand : hands_)
        if (hand)
            hand->request_stop();
    for (auto& hand : hands_)
        if (hand)
            hand->join();
    hands_ = {};
    kavana_context_destroy(context_);
}

void KavanaPlugin::log_summary(std::int64_t now_ns, double seconds, double cpu_percent, bool band_check)
{
    static const auto out = isaaccapture::Logger::get("isaaccapture.plugins.kavana.band_check");
    for (std::size_t h = 0; h < hands_.size(); ++h)
    {
        if (!hands_[h])
            continue;
        Hand& hand = *hands_[h];
        const BandCounters& c = hand.band().counters();
        Previous now{ c.frames, c.samples, c.gap_frames, c.lost_samples, c.drop_frames };
        Previous& before = previous_[h];
        const Hand::Interval interval = hand.take_interval();
        const HandHold hold = decide_hold(now_ns, interval.last_angles_ns, hand.hold_start_ns());

        std::string model = "filling " + std::to_string(std::lround(100 * interval.fill)) + "%";
        if (interval.runs > 0)
            model = fmt::format("{} runs, {:.2f} ms avg, {:.2f} max", interval.runs,
                                interval.model_ms_sum / static_cast<double>(interval.runs), interval.model_ms_max);
        else if (interval.last)
            model = "no new EMG";
        // How old the newest sample behind the angles is now: radio delay plus up to one hop.
        const std::string age = interval.last_emg_ns ?
                                    fmt::format(" (EMG age {} ms)", (now_ns - *interval.last_emg_ns) / 1'000'000) :
                                    std::string();
        if (!band_check)
            logger()->info("{} hand: {}, EMG {:.0f} samples/s, {} lost", hand.side(), hand_hold_name(hold),
                           static_cast<double>(now.samples - before.samples) / seconds,
                           now.lost_samples - before.lost_samples);
        out->log(band_check ? spdlog::level::info : spdlog::level::debug,
                 "{} {} {} | {:.0f} samples/s {:.0f} frames/s | gaps +{} ({} samples lost) total {} | drops +{} "
                 "total {} | model {} | {}{} | {} | cpu {:.1f}%",
                 hand.side(), hand.band().name(), hand.band().state(),
                 static_cast<double>(now.samples - before.samples) / seconds,
                 static_cast<double>(now.frames - before.frames) / seconds, now.gap_frames - before.gap_frames,
                 now.lost_samples - before.lost_samples, now.gap_frames, now.drop_frames - before.drop_frames,
                 now.drop_frames, model, hand_hold_name(hold), age,
                 interval.last ? brief_angles(interval.last->angles) : std::string("no angles yet"), cpu_percent);
        before = now;
    }
}

} // namespace kavana
} // namespace plugins
