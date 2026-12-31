// SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <omniglove/omniglove.h>
#include <oxr_utils/os_time.hpp>
#include <oxr_utils/oxr_session_handles.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <vector>

namespace plugins::omniglove
{

inline constexpr size_t kTaxelCount = 746;

struct TactileFrame
{
    std::array<uint8_t, kTaxelCount> taxels{};
    int64_t sample_ns = 0;
    int64_t raw_ns = 0;
    uint64_t generation = 0;
    uint64_t sequence = 0;
    uint64_t source_gaps = 0;
};

// Copies borrowed region buffers in SDK wire order; never retain SDK pointers.
bool copy_tactile_sample(const omniglove_stream_sample_t& sample, bool is_left, TactileFrame& frame);
std::vector<uint8_t> encode_tactile_forces(const TactileFrame& frame, float newtons_per_lsb, int normal_sign);
void validate_tactile_metadata(const std::vector<uint8_t>& bytes);

struct TactileConfig
{
    std::string device_token;
    std::string calibration_id;
    std::vector<uint8_t> metadata;
    std::vector<uint8_t> bone;
    float newtons_per_lsb = 0.0F;
    int normal_sign = -1;

    static TactileConfig load(const std::string& path, bool is_left);
};

class TactileSource
{
public:
    enum class State
    {
        NoCurrentData,
        Publishing,
        Error,
    };

    TactileSource(TactileConfig config,
                  bool is_left,
                  const std::string& collection_id,
                  std::mutex& collection_creation_mutex,
                  std::function<int64_t()> clock = core::os_monotonic_now_ns);
    ~TactileSource();
    // Returns false if the BONE read needs a retry. Confirmed mismatches throw.
    bool check_device(omniglove_device_t* device) const;
    void on_sample(const omniglove_stream_sample_t& sample);
    void run(std::stop_token stop,
             const core::OpenXRSessionHandles& handles,
             omniglove_device_t* device,
             std::chrono::milliseconds interval,
             std::chrono::milliseconds timeout);
    void pump(const core::OpenXRSessionHandles& handles, omniglove_device_t* device);
    bool stop();
    bool active() const noexcept
    {
        return state() == State::Publishing;
    }
    State state() const noexcept
    {
        return m_state.load(std::memory_order_acquire);
    }

private:
    class Collection;

    static void stream_callback(const omniglove_stream_sample_t* sample, void* user_data) noexcept;

    static constexpr size_t kCapacity = 64;
    std::atomic<State> m_state{ State::NoCurrentData };
    TactileConfig m_config;
    bool m_is_left;
    std::string m_collection_id;
    std::mutex& m_collection_creation_mutex;
    const std::function<int64_t()> m_clock;
    std::mutex m_mutex;
    std::array<TactileFrame, kCapacity> m_frames{};
    size_t m_head = 0;
    size_t m_size = 0;
    bool m_invalidated = false;
    uint64_t m_dropped = 0;
    uint64_t m_invalid = 0;
    uint64_t m_reported_invalid = 0;
    uint64_t m_reported_dropped = 0;
    uint64_t m_generation = 0;
    uint64_t m_last_sequence = 0;
    int64_t m_last_sample_ns = 0;
    int64_t m_last_metadata_ns = 0;
    int64_t m_next_device_check_ns = 0;
    int64_t m_next_retry_ns = 0;
    bool m_have_generation = false;
    bool m_device_verified = false;
    bool m_withdraw_pending = false;
    std::unique_ptr<Collection> m_data_pusher;
    std::unique_ptr<Collection> m_metadata_pusher;
};

} // namespace plugins::omniglove
