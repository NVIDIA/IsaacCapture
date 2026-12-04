// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuvslam_engine.hpp"

#include "cuvslam_calibration.hpp"

#include <sys/eventfd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace pose_provider
{
namespace
{

// @p ns in milliseconds, to one decimal.
std::string milliseconds(int64_t ns)
{
    std::array<char, 32> text{};
    std::snprintf(text.data(), text.size(), "%.1f", double(ns) * 1e-6);
    return text.data();
}

bool finite_positive(double value)
{
    return std::isfinite(value) && value > 0.0;
}

bool rigid(const Transform& transform)
{
    double norm_squared = 0.0;
    for (double v : transform.rotation_xyzw)
    {
        norm_squared += v * v;
    }
    const auto& t = transform.translation_m;
    return std::isfinite(t[0]) && std::isfinite(t[1]) && std::isfinite(t[2]) && std::isfinite(norm_squared) &&
           std::abs(norm_squared - 1.0) < 1e-6;
}

std::string check_stream(const StreamSetup& stream)
{
    const std::string name = "stream " + std::to_string(stream.id.value) + ": ";
    const ImageLayout& layout = stream.layout;
    if (!canonical_size_bytes(layout) || layout.format != PixelFormat::Gray8 || layout.stride_bytes != layout.width)
    {
        return name + "cuVSLAM host input needs packed Gray8 (stride equal to width)";
    }
    if (!finite_positive(stream.rate_hz))
    {
        return name + "rate must be positive";
    }
    const CameraCalibration& calibration = stream.calibration;
    if (!finite_positive(calibration.fx) || !finite_positive(calibration.fy) || !std::isfinite(calibration.cx) ||
        !std::isfinite(calibration.cy))
    {
        return name + "invalid intrinsics";
    }
    if (!cuvslam_supports(calibration.distortion))
    {
        return name + "unsupported distortion model";
    }
    if (calibration.coefficients.size() != coefficient_count(calibration.distortion) ||
        !std::all_of(calibration.coefficients.begin(), calibration.coefficients.end(),
                     [](double v) { return std::isfinite(v); }))
    {
        return name + "distortion coefficients are not finite or do not match the model";
    }
    if (!rigid(calibration.T_body_camera))
    {
        return name + "camera extrinsic is not a rigid transform";
    }
    return {};
}

// cuVSLAM's odometry for @p setup, with the landmark export that the trust rules count; GetLastLandmarks() throws
// without it. In SLAM mode Slam::Track() takes Odometry::GetState(), which also needs the observation export.
// Exports copy tracks out and leave the poses unchanged.
std::unique_ptr<cuvslam::Odometry> make_odometry(const ResolvedPoseSetup& setup, CuvslamMode mode)
{
    cuvslam::Odometry::Config config = cuvslam::Odometry::GetDefaultConfig();
    config.enable_observations_export = mode == CuvslamMode::Slam;
    config.enable_landmarks_export = true;
    return std::make_unique<cuvslam::Odometry>(make_cuvslam_rig(setup), config);
}

// SLAM fed by @p odometry, or none in odometry mode. It closes loops on its own thread and keeps its map in memory.
std::unique_ptr<cuvslam::Slam> make_slam(const ResolvedPoseSetup& setup, CuvslamMode mode, const cuvslam::Odometry& odometry)
{
    if (mode != CuvslamMode::Slam)
    {
        return nullptr;
    }
    cuvslam::Slam::Config config = cuvslam::Slam::GetDefaultConfig();
    // In 17.0.1, GetPose(), and Track() on a keyframe, wait while SLAM's thread closes a loop and optimizes its pose
    // graph, which takes longer the larger the graph. Merging spares the newest 20 keyframes and repeats until the
    // graph fits, so a limit near 20 can leave it nothing to merge, and it never returns.
    config.max_map_size = 40;
    // At most one loop closure a second, the value cuVSLAM documents for real-time mapping: each stalls tracking as
    // above and moves the published pose in one step.
    config.throttling_time_ms = 1000;
    return std::make_unique<cuvslam::Slam>(make_cuvslam_rig(setup), odometry.GetPrimaryCameras(), config);
}

} // namespace

std::unique_ptr<IPoseEngine> make_pose_engine()
{
    return std::make_unique<CuvslamPoseEngine>();
}

CuvslamPoseEngine::CuvslamPoseEngine() : wake_fd_(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK))
{
    if (wake_fd_ < 0)
    {
        throw std::system_error(errno, std::generic_category(), "eventfd");
    }
}

CuvslamPoseEngine::~CuvslamPoseEngine()
{
    stop();
    ::close(wake_fd_);
}

EngineCapabilities CuvslamPoseEngine::capabilities() const
{
    // None only, so setup undistorts every other lens. RadTan5 and Rational8 have exact cuVSLAM forms
    // (cuvslam_calibration.cpp); list each only with a test that tracks through such a lens, since a wrong coefficient
    // order tracks badly rather than failing.
    return EngineCapabilities{
        { InputMode::Stereo },
        { MemoryKind::Host },
        { PixelFormat::Gray8 },
        { DistortionModel::None },
    };
}

EngineIdentity CuvslamPoseEngine::identity() const
{
    return EngineIdentity{ "pose_engine_cuvslam", "3", "cuVSLAM",
                           std::string(cuvslam::GetVersion(nullptr, nullptr, nullptr)) };
}

std::string CuvslamPoseEngine::validate_configuration(const ResolvedPoseSetup& setup) const
{
    if (setup.input_mode != InputMode::Stereo || setup.imu)
    {
        return "the cuVSLAM adapter supports Stereo mode without IMU only";
    }
    if (setup.memory_kind != MemoryKind::Host)
    {
        return "unsupported memory kind";
    }
    if (setup.engine_identity != identity())
    {
        return "the setup was resolved for a different engine";
    }
    if (setup.body_frame.empty())
    {
        return "the Body frame is not named";
    }
    if (setup.streams.size() != 2)
    {
        return "stereo input needs exactly two streams";
    }
    if (setup.streams[0].id == setup.streams[1].id)
    {
        return "stream IDs must differ";
    }
    for (const StreamSetup& stream : setup.streams)
    {
        if (std::string error = check_stream(stream); !error.empty())
        {
            return error;
        }
    }
    CuvslamSettings settings;
    return parse_cuvslam_settings(setup.engine_settings, settings);
}

void CuvslamPoseEngine::initialize(const ResolvedPoseSetup& setup)
{
    {
        std::lock_guard lock(mutex_);
        if (state_ != State::Uninitialized)
        {
            throw std::logic_error("CuvslamPoseEngine::initialize() needs an uninitialized engine");
        }
    }
    if (std::string error = validate_configuration(setup); !error.empty())
    {
        throw std::invalid_argument(error);
    }
    CuvslamSettings settings;
    parse_cuvslam_settings(setup.engine_settings, settings);
    // Built here so that a CUDA or rig error fails initialize(), and outside the lock because CUDA start-up is slow
    // and health() must not block. The caller serializes lifecycle calls, so the state cannot change meanwhile.
    auto odometry = make_odometry(setup, settings.mode);
    auto slam = make_slam(setup, settings.mode, *odometry);
    std::lock_guard lock(mutex_);
    odometry_ = std::move(odometry);
    slam_ = std::move(slam);
    settings_ = settings;
    setup_ = setup;
    state_ = State::Initialized;
}

void CuvslamPoseEngine::start()
{
    std::lock_guard lock(mutex_);
    if (state_ != State::Initialized)
    {
        throw std::logic_error("CuvslamPoseEngine::start() needs an initialized engine");
    }
    // The worker waits for this lock, so it sees Running; if the thread cannot start, the state stays Initialized.
    worker_ = std::thread(&CuvslamPoseEngine::run_worker, this);
    state_ = State::Running;
}

bool CuvslamPoseEngine::admitting() const
{
    return state_ == State::Running && !stopping_;
}

bool CuvslamPoseEngine::matches_setup(const EngineImageGroup& group) const
{
    if (group.images.size() != setup_.streams.size())
    {
        return false;
    }
    std::set<StreamId> seen;
    for (const EngineImage& image : group.images)
    {
        const auto stream = std::find_if(setup_.streams.begin(), setup_.streams.end(),
                                         [&](const StreamSetup& candidate) { return candidate.id == image.stream; });
        if (stream == setup_.streams.end() || !seen.insert(image.stream).second)
        {
            return false;
        }
        const HostImage* host = std::get_if<HostImage>(&image.storage);
        if (host == nullptr || host->layout != stream->layout || host->data == nullptr || !host->hold ||
            host->size_bytes < canonical_size_bytes(stream->layout).value_or(0))
        {
            return false;
        }
    }
    return true;
}

// A rejected or dropped group's holds are released after this returns, outside the lock.
EnqueueResult CuvslamPoseEngine::on_image_group(EngineImageGroup group)
{
    std::lock_guard lock(mutex_);
    if (!admitting())
    {
        ++health_.not_running_rejections;
        return EnqueueResult::RejectedNotRunning;
    }
    if (!matches_setup(group))
    {
        ++health_.invalid_input_rejections;
        return EnqueueResult::RejectedInvalidInput;
    }
    if (images_pending_ >= settings_.image_capacity)
    {
        ++health_.dropped_image_groups;
        return EnqueueResult::DroppedBackpressure;
    }
    ++images_pending_;
    inputs_.push_back(std::move(group));
    input_ready_.notify_one();
    return EnqueueResult::Accepted;
}

EnqueueResult CuvslamPoseEngine::on_imu(const EngineImuSample&)
{
    std::lock_guard lock(mutex_);
    if (!admitting())
    {
        ++health_.not_running_rejections;
        return EnqueueResult::RejectedNotRunning;
    }
    ++health_.invalid_input_rejections; // Stereo mode only.
    return EnqueueResult::RejectedInvalidInput;
}

void CuvslamPoseEngine::finish_input()
{
    std::lock_guard lock(mutex_);
    if (state_ == State::Uninitialized || state_ == State::Initialized)
    {
        throw std::logic_error("CuvslamPoseEngine::finish_input() needs a started engine");
    }
    if (state_ == State::Running)
    {
        state_ = State::Draining;
        update_wake();
    }
}

bool CuvslamPoseEngine::input_drained() const
{
    std::lock_guard lock(mutex_);
    return drained();
}

bool CuvslamPoseEngine::drained() const
{
    const bool finished = state_ == State::Draining || state_ == State::Stopped;
    return finished && inputs_.empty() && !worker_busy_ && !input_discarded_;
}

void CuvslamPoseEngine::update_wake()
{
    const bool pending = !poses_.empty() || health_.fatal_error || drained();
    if (pending == wake_signaled_)
    {
        return;
    }
    // The count only moves between 0 and 1, so neither call fails.
    uint64_t count = 1;
    [[maybe_unused]] const ssize_t done =
        pending ? ::write(wake_fd_, &count, sizeof(count)) : ::read(wake_fd_, &count, sizeof(count));
    wake_signaled_ = pending;
}

bool CuvslamPoseEngine::try_get_next_pose(EnginePose& out)
{
    std::lock_guard lock(mutex_);
    if (poses_.empty())
    {
        return false;
    }
    out = poses_.front();
    poses_.pop_front();
    update_wake();
    pose_space_.notify_one();
    return true;
}

EngineHealth CuvslamPoseEngine::health() const
{
    std::lock_guard lock(mutex_);
    return health_;
}

int CuvslamPoseEngine::wait_fd() const
{
    return wake_fd_;
}

void CuvslamPoseEngine::stop()
{
    {
        std::lock_guard lock(mutex_);
        if (state_ == State::Stopped)
        {
            return;
        }
        stopping_ = true;
    }
    input_ready_.notify_all();
    pose_space_.notify_all();
    if (worker_.joinable())
    {
        worker_.join();
    }
    // The worker has exited: nothing reads `abandoned`, and SLAM's thread, then the odometry's own threads, end here.
    slam_.reset();
    odometry_.reset();
    std::deque<EngineImageGroup> abandoned;
    {
        std::lock_guard lock(mutex_);
        input_discarded_ = input_discarded_ || !inputs_.empty();
        abandoned.swap(inputs_);
        images_pending_ = 0;
        state_ = State::Stopped;
        update_wake();
    }
}

std::optional<EnginePose> CuvslamPoseEngine::track(const EngineImageGroup& group, std::string& failure)
{
    cuvslam::Odometry::ImageSet images;
    for (const EngineImage& image : group.images)
    {
        const auto index = std::find_if(setup_.streams.begin(), setup_.streams.end(),
                                        [&](const StreamSetup& stream) { return stream.id == image.stream; }) -
                           setup_.streams.begin();
        const HostImage& host = std::get<HostImage>(image.storage);
        cuvslam::Image input{};
        input.pixels = host.data;
        input.width = int32_t(host.layout.width);
        input.height = int32_t(host.layout.height);
        input.pitch = int32_t(host.layout.stride_bytes);
        input.encoding = cuvslam::ImageData::Encoding::MONO;
        input.data_type = cuvslam::ImageData::DataType::UINT8;
        input.is_gpu_mem = false;
        input.timestamp_ns = group.fusion_time_ns;
        input.camera_index = uint32_t(index);
        images.push_back(input);
    }
    // Track() is synchronous: it has finished reading the host pixels when it returns.
    const cuvslam::PoseEstimate estimate = odometry_->Track(images);
    const Transform pose = estimate.world_from_rig ? from_cuvslam(estimate.world_from_rig->pose) : Transform{};
    // Without a pose the export can still hold an earlier group's landmarks; the trust rules do not read the count
    // then.
    const std::size_t landmarks = estimate.world_from_rig ? odometry_->GetLastLandmarks().size() : 0;
    std::optional<Transform> slam_pose;
    if (slam_ && estimate.world_from_rig)
    {
        // SLAM chains the odometry's per-frame steps, so it takes every group the odometry tracked, in order.
        cuvslam::Odometry::State state;
        odometry_->GetState(state);
        slam_->Track(state);
        slam_has_keyframe_ = slam_has_keyframe_ || state.keyframe;
        slam_pose = from_cuvslam(slam_->GetPose());
    }
    switch (trust_.next(estimate.world_from_rig ? &estimate.world_from_rig->covariance_xyz_rpy : nullptr, pose,
                        group.fusion_time_ns, landmarks, slam_pose ? &*slam_pose : nullptr))
    {
    case CuvslamTrustStep::Restart:
        // cuVSLAM 17.0.1 has no reset call: a new Odometry tracks the next group in a new world, and SLAM, which keys
        // its frames by the odometry's frame numbers, starts over with it, destroyed first as cuVSLAM's example does.
        // A rebuild that throws ends the run: the fatal error discards every later group.
        slam_.reset();
        odometry_.reset();
        slam_has_keyframe_ = false;
        try
        {
            odometry_ = make_odometry(setup_, settings_.mode);
            slam_ = make_slam(setup_, settings_.mode, *odometry_);
        }
        catch (const std::exception& e)
        {
            failure = "cuVSLAM could not restart after image group " + std::to_string(group.group_id) + ": " + e.what();
            return std::nullopt;
        }
        catch (...)
        {
            failure = "cuVSLAM could not restart after image group " + std::to_string(group.group_id) +
                      " with an unknown exception";
            return std::nullopt;
        }
        return EnginePose{ group.group_id, group.anchor, Transform{}, TrackingState::Initializing };
    case CuvslamTrustStep::Hold:
        return EnginePose{ group.group_id, group.anchor, Transform{}, TrackingState::Initializing };
    case CuvslamTrustStep::Fail:
        failure = "cuVSLAM lost tracking at image group " + std::to_string(group.group_id) +
                  "; its odometry may continue in a new world frame";
        return std::nullopt;
    case CuvslamTrustStep::FailZeroCovariance:
        failure = "cuVSLAM lost tracking at image group " + std::to_string(group.group_id) +
                  "; its pose covariance is all zero, as cuVSLAM reports for an empty map";
        return std::nullopt;
    case CuvslamTrustStep::FailNonFinitePose:
        failure = "cuVSLAM returned a pose that is not finite at image group " + std::to_string(group.group_id);
        return std::nullopt;
    case CuvslamTrustStep::FailJump:
        failure = "cuVSLAM's pose at image group " + std::to_string(group.group_id) +
                  " jumped farther from the previous one than a camera can move in that time";
        return std::nullopt;
    case CuvslamTrustStep::FailGap:
        failure = "cuVSLAM lost tracking at image group " + std::to_string(group.group_id) + ": it came " +
                  milliseconds(group.fusion_time_ns - trust_.last_time_ns()) +
                  " ms after the previous group, more than the " +
                  std::to_string(CuvslamTrust::kMaxStepNs / 1'000'000) + " ms its odometry can bridge";
        return std::nullopt;
    case CuvslamTrustStep::FailNoLandmarks:
        failure = "cuVSLAM lost tracking at image group " + std::to_string(group.group_id) +
                  ": it found no landmarks, as in a view with nothing to track, such as covered lenses, a blank surface "
                  "or an over-exposed image";
        return std::nullopt;
    case CuvslamTrustStep::Anchor:
        if (slam_ && !slam_has_keyframe_)
        {
            failure = "cuVSLAM SLAM had no keyframe by image group " + std::to_string(group.group_id);
            return std::nullopt;
        }
        T_cuvslamworld_slamworld_ = slam_pose.value_or(pose);
        break;
    case CuvslamTrustStep::Track:
        break;
    }
    // Restarts come only before the Anchor group, the correction check's first call, so the check is never reset.
    return EnginePose{ group.group_id, group.anchor,
                       cuvslam_detail::relative(T_cuvslamworld_slamworld_, slam_pose.value_or(pose)),
                       TrackingState::Tracking, slam_pose ? corrections_.next(pose, *slam_pose) : std::nullopt };
}

void CuvslamPoseEngine::run_worker()
{
    std::unique_lock lock(mutex_);
    while (true)
    {
        input_ready_.wait(lock, [this] { return stopping_ || !inputs_.empty(); });
        if (stopping_)
        {
            return;
        }
        EngineImageGroup group = std::move(inputs_.front());
        inputs_.pop_front();
        worker_busy_ = true;
        const bool discard = health_.fatal_error;
        lock.unlock();

        std::optional<EnginePose> pose;
        std::string failure;
        if (!discard)
        {
            try
            {
                pose = track(group, failure);
            }
            catch (const std::exception& e)
            {
                failure = std::string("cuVSLAM Track() failed: ") + e.what();
            }
            catch (...)
            {
                failure = "cuVSLAM Track() failed with an unknown exception";
            }
        }
        // Releases the group's storage after its last read, before the pose is published.
        group = EngineImageGroup{};

        lock.lock();
        if (discard)
        {
            input_discarded_ = true;
        }
        else if (!failure.empty())
        {
            health_.fatal_error = true;
            health_.fatal_reason = failure;
        }
        if (pose)
        {
            if (poses_.size() >= settings_.pose_capacity)
            {
                ++health_.output_stalls;
                pose_space_.wait(lock, [this] { return stopping_ || poses_.size() < settings_.pose_capacity; });
            }
            if (stopping_)
            {
                input_discarded_ = true;
                worker_busy_ = false;
                return;
            }
            poses_.push_back(*pose);
        }
        --images_pending_;
        worker_busy_ = false;
        update_wake();
    }
}

} // namespace pose_provider
