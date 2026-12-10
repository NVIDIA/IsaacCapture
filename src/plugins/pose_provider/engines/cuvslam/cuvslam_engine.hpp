// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// In-process adapter for cuVSLAM stereo visual odometry on packed host Gray8 images. One worker thread calls
// Odometry::Track() per accepted group in admission order; CuvslamTrust decides what each result reports.
#pragma once

#include <cuvslam/cuvslam2.h>
#include <pose_engine_api/pose_engine.hpp>
#include <pose_engine_cuvslam_trust/cuvslam_trust.hpp>

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace pose_provider
{

/**
 * @brief Settings parsed from ResolvedPoseSetup::engine_settings: `key=value` entries separated by `;` or
 * newlines. An empty payload keeps every default.
 */
struct CuvslamSettings
{
    std::size_t image_capacity = 2; //!< Accepted image groups not yet finished, including the one in flight.
    std::size_t pose_capacity = 16; //!< Queued estimates.
};

/** @brief Parses @p text into @p out; returns the reason on failure. */
std::string parse_cuvslam_settings(const std::string& text, CuvslamSettings& out);

class CuvslamPoseEngine final : public IPoseEngine
{
public:
    CuvslamPoseEngine();
    ~CuvslamPoseEngine() override;

    CuvslamPoseEngine(const CuvslamPoseEngine&) = delete;
    CuvslamPoseEngine& operator=(const CuvslamPoseEngine&) = delete;

    EngineCapabilities capabilities() const override;
    EngineIdentity identity() const override;
    std::string validate_configuration(const ResolvedPoseSetup& setup) const override;
    void initialize(const ResolvedPoseSetup& setup) override;
    void start() override;
    EnqueueResult on_image_group(EngineImageGroup group) override;
    EnqueueResult on_imu(const EngineImuSample& sample) override;
    void finish_input() override;
    bool input_drained() const override;
    bool try_get_next_pose(EnginePose& out) override;
    EngineHealth health() const override;
    int wait_fd() const override;
    void stop() override;

private:
    enum class State
    {
        Uninitialized,
        Initialized,
        Running,
        Draining,
        Stopped,
    };

    bool admitting() const;
    bool matches_setup(const EngineImageGroup& group) const;
    // Both under mutex_. update_wake() keeps wait_fd() readable exactly while the consumer has something to take.
    bool drained() const;
    void update_wake();
    void run_worker();
    // Tracks one group; on failure leaves the result empty and sets @p failure.
    std::optional<EnginePose> track(const EngineImageGroup& group, std::string& failure);

    // Written before start() and read-only afterwards.
    ResolvedPoseSetup setup_;
    CuvslamSettings settings_;

    // Worker thread only, after start().
    std::unique_ptr<cuvslam::Odometry> odometry_;
    CuvslamTrust trust_;
    Transform T_cuvslamworld_slamworld_; // Body at the first Tracking pose, in cuVSLAM's world.

    mutable std::mutex mutex_;
    std::condition_variable input_ready_;
    std::condition_variable pose_space_;
    State state_ = State::Uninitialized;
    bool stopping_ = false;
    std::deque<EngineImageGroup> inputs_;
    std::size_t images_pending_ = 0;
    bool worker_busy_ = false;
    bool input_discarded_ = false; // Accepted input left unprocessed by a fatal error or stop().
    std::deque<EnginePose> poses_;
    EngineHealth health_;
    bool wake_signaled_ = false;

    std::thread worker_;

    // An eventfd, readable while wake_signaled_. Declared last, so it opens after every member that can throw.
    const int wake_fd_;
};

} // namespace pose_provider
