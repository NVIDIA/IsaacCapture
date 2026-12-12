// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// In-process adapter for cuVSLAM stereo visual odometry, optionally with SLAM, on packed host Gray8 images. One worker
// thread calls Odometry::Track() per accepted group in admission order, and in SLAM mode passes each tracked group to
// Slam; CuvslamTrust decides what each result reports.
#pragma once

#include <cuvslam/cuvslam2.h>
#include <pose_engine_api/pose_engine.hpp>
#include <pose_engine_cuvslam_trust/cuvslam_settings.hpp>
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
    std::string resolved_settings(const ResolvedPoseSetup& setup) const override;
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
    std::unique_ptr<cuvslam::Slam> slam_; // SLAM mode only; after odometry_, so that it is destroyed first.
    bool slam_has_keyframe_ = false; // Whether the current Slam has taken a keyframe.
    CuvslamTrust trust_;
    CuvslamMapCorrections corrections_;
    Transform T_cuvslamworld_slamworld_; // Body at the first Tracking pose, in cuVSLAM's world (SLAM's in SLAM mode).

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
