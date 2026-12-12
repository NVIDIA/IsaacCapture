// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// PoseProvider with the cuVSLAM adapter on a scripted camera input: a stereo camera moving right and down in front of
// a synthetic textured plane, with a recording plugin session in place of OpenXR. Needs a GPU.

#include <camera/types.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <flatbuffers/flatbuffers.h>
#include <log_bridge/logger.hpp>
#include <pose_engine_api/pose_engine.hpp>
#include <pose_provider/pose_provider.hpp>
#include <pose_provider_testing/fake_camera_input.hpp>
#include <pusherio/plugin_session.hpp>
#include <pusherio/schema_push_channel.hpp>
#include <schema/se3_tracker_generated.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <poll.h>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace pose_provider;
using namespace pose_provider::testing;

namespace
{

using Clock = std::chrono::steady_clock;

constexpr uint32_t kWidth = 640;
constexpr uint32_t kHeight = 400;
constexpr double kFocalPx = 400.0;
constexpr double kPlaneDepthM = 2.0;
constexpr double kBaselineM = 0.075;
constexpr double kStepM = 0.005; // Camera motion along +X per frame, one pixel on the plane; half that along +Y.
constexpr int kCellPx = 4; // Texture lattice spacing.
constexpr double kPositionToleranceM = 0.02;
constexpr double kRotationToleranceRad = 0.01;
constexpr std::ptrdiff_t kInitializingGroups = 14; // The adapter reports Tracking from its 15th trusted group.
constexpr std::chrono::seconds kRunDeadline{ 30 }; // A hang guard; a run takes about a second.
constexpr const char* kPoseCollection = "pose/cuvslam";

double ms(Clock::duration duration)
{
    return std::chrono::duration<double, std::milli>(duration).count();
}

// Random levels on a kCellPx lattice, read bilinearly: a smooth texture with corners to track. The lattice spans the
// image plus 256 pixels of shift each way down and right, more than any camera position here reaches.
constexpr std::size_t kLatticeColumns = (kWidth + 256) / kCellPx;
constexpr std::size_t kLatticeRows = (kHeight + 256) / kCellPx;

std::vector<double> make_lattice()
{
    std::vector<double> lattice(kLatticeColumns * kLatticeRows);
    std::mt19937 random(7);
    std::uniform_real_distribution<double> level(0.0, 255.0);
    for (double& value : lattice)
    {
        value = level(random);
    }
    return lattice;
}

// The texture at (u, v), in pixels on the plane as the cameras see it.
double sample(const std::vector<double>& lattice, double u, double v)
{
    const auto column = static_cast<std::size_t>(u / kCellPx);
    const auto row = static_cast<std::size_t>(v / kCellPx);
    const double a = u / kCellPx - static_cast<double>(column);
    const double b = v / kCellPx - static_cast<double>(row);
    const std::size_t top = row * kLatticeColumns + column;
    const std::size_t bottom = top + kLatticeColumns;
    return (1 - b) * ((1 - a) * lattice[top] + a * lattice[top + 1]) +
           b * ((1 - a) * lattice[bottom] + a * lattice[bottom + 1]);
}

// One eye's image of the plane, kPlaneDepthM ahead, from a camera at (camera_x, camera_y).
std::vector<std::byte> render(const std::vector<double>& lattice, double camera_x, double camera_y)
{
    const double shift_u = kFocalPx * camera_x / kPlaneDepthM;
    const double shift_v = kFocalPx * camera_y / kPlaneDepthM;
    std::vector<std::byte> image(std::size_t{ kWidth } * kHeight);
    for (uint32_t y = 0; y < kHeight; ++y)
    {
        for (uint32_t x = 0; x < kWidth; ++x)
        {
            image[y * kWidth + x] = static_cast<std::byte>(std::lround(sample(lattice, x + shift_u, y + shift_v)));
        }
    }
    return image;
}

// fake_stereo_description() at kWidth x kHeight, without distortion.
SourceDescription plane_description()
{
    SourceDescription description = fake_stereo_description();
    for (core::camera::StreamDescription* stream : { &description.left, &description.right })
    {
        stream->width = kWidth;
        stream->height = kHeight;
        stream->intrinsics = core::camera::Intrinsics{
            kFocalPx, kFocalPx, (kWidth - 1) / 2.0, (kHeight - 1) / 2.0, core::camera::DistortionModel::NONE, {}
        };
    }
    description.right.pose->position = { kBaselineM, 0.0, 0.0 };
    return description;
}

// Frames 1 to count of the camera moving kStepM per frame; from blank_from on, both images are one flat gray.
std::vector<FakeFrame> plane_frames(uint64_t count, uint64_t blank_from)
{
    const std::vector<double> lattice = make_lattice();
    const std::vector<std::byte> gray(std::size_t{ kWidth } * kHeight, std::byte{ 128 });
    std::vector<FakeFrame> frames;
    for (uint64_t sequence = 1; sequence <= count; ++sequence)
    {
        FakeFrame frame = fake_frame(sequence);
        frame.left.layout = ImageLayout{ kWidth, kHeight, PixelFormat::Gray8, kWidth };
        frame.right.layout = frame.left.layout;
        const double camera_x = static_cast<double>(sequence - 1) * kStepM;
        const double camera_y = camera_x / 2;
        frame.left_bytes = sequence < blank_from ? render(lattice, camera_x, camera_y) : gray;
        frame.right_bytes = sequence < blank_from ? render(lattice, camera_x + kBaselineM, camera_y) : gray;
        frames.push_back(std::move(frame));
    }
    return frames;
}

struct PublishedPose
{
    std::array<double, 3> position{};
    std::array<double, 4> orientation{}; // x, y, z, w
    bool valid = false;
    int64_t common_clock_ns = 0;
    int64_t device_clock_ns = 0;
    Clock::time_point published;
};

bool all_finite(const PublishedPose& pose)
{
    const auto finite = [](double value) { return std::isfinite(value); };
    return std::all_of(pose.position.begin(), pose.position.end(), finite) &&
           std::all_of(pose.orientation.begin(), pose.orientation.end(), finite);
}

// One run on the plane frames: what it published, and its timings on the control thread.
struct PlaneRun
{
    std::shared_ptr<FakeCameraSource> camera = std::make_shared<FakeCameraSource>();
    std::vector<PublishedPose> published;
    Clock::duration initialize{}; // The adapter's initialize() and stop().
    Clock::duration stop{};
    int stops = 0;
    std::vector<Clock::time_point> queued_at; // When each frame was queued.
    Clock::duration running_updates{}; // Total and longest update() that stayed in Running.
    Clock::duration longest_running_update{};
    std::size_t running_update_count = 0;
    std::optional<bool> readable_at_fatal; // Whether wait_fd() was readable when health() first reported a fatal error.
    std::string resolved_settings; // What the adapter's resolved_settings() returned.
    std::size_t corrected_estimates = 0; // Estimates whose map_correction is set.
};

class RecordingChannel final : public core::ISchemaPushChannel
{
public:
    explicit RecordingChannel(std::vector<PublishedPose>& published) : published_(published)
    {
    }

    void push_buffer(const uint8_t* data, std::size_t size, int64_t common_clock_ns, int64_t device_clock_ns) override
    {
        flatbuffers::Verifier verifier(data, size);
        REQUIRE(verifier.VerifyBuffer<core::Se3TrackerPose>(nullptr));
        const auto* sample = flatbuffers::GetRoot<core::Se3TrackerPose>(data);
        const core::Point& p = sample->pose()->position();
        const core::Quaternion& q = sample->pose()->orientation();
        published_.push_back({ { p.x(), p.y(), p.z() },
                               { q.x(), q.y(), q.z(), q.w() },
                               sample->is_valid(),
                               common_clock_ns,
                               device_clock_ns,
                               Clock::now() });
    }

private:
    std::vector<PublishedPose>& published_;
};

class RecordingSession final : public core::IPluginSession
{
public:
    explicit RecordingSession(std::vector<PublishedPose>& published) : published_(published)
    {
    }

    core::IPluginPullChannel& pull_channel() override
    {
        throw std::logic_error("RecordingSession has no pull channel");
    }

    std::unique_ptr<core::ISchemaPushChannel> create_schema_push_channel(const core::SchemaPusherConfig& config) override
    {
        CHECK(config.collection_id == kPoseCollection);
        return std::make_unique<RecordingChannel>(published_);
    }

    std::unique_ptr<core::IHandTrackingPushChannel> create_hand_tracking_push_channel(XrHandEXT) override
    {
        throw std::logic_error("RecordingSession has no hand tracking push");
    }

private:
    std::vector<PublishedPose>& published_;
};

// The adapter, timing initialize() and stop(), counting stop() calls and corrected estimates, keeping what
// resolved_settings() returns and checking wait_fd() at the first fatal error. Every call is forwarded, those with a
// default too, so the adapter's own versions run.
class TimedEngine final : public IPoseEngine
{
public:
    explicit TimedEngine(PlaneRun& run) : engine_(make_pose_engine()), run_(run)
    {
    }

    EngineCapabilities capabilities() const override
    {
        return engine_->capabilities();
    }
    EngineIdentity identity() const override
    {
        return engine_->identity();
    }
    std::string validate_configuration(const ResolvedPoseSetup& setup) const override
    {
        return engine_->validate_configuration(setup);
    }
    void initialize(const ResolvedPoseSetup& setup) override
    {
        const auto start = Clock::now();
        engine_->initialize(setup);
        run_.initialize = Clock::now() - start;
    }
    std::string resolved_settings(const ResolvedPoseSetup& setup) const override
    {
        run_.resolved_settings = engine_->resolved_settings(setup);
        return run_.resolved_settings;
    }
    void start() override
    {
        engine_->start();
    }
    EnqueueResult on_image_group(EngineImageGroup group) override
    {
        return engine_->on_image_group(std::move(group));
    }
    EnqueueResult on_imu(const EngineImuSample& sample) override
    {
        return engine_->on_imu(sample);
    }
    void finish_input() override
    {
        engine_->finish_input();
    }
    bool input_drained() const override
    {
        return engine_->input_drained();
    }
    bool try_get_next_pose(EnginePose& out) override
    {
        const bool got = engine_->try_get_next_pose(out);
        run_.corrected_estimates += got && out.map_correction ? 1 : 0;
        return got;
    }
    EngineHealth health() const override
    {
        EngineHealth health = engine_->health();
        if (health.fatal_error && !run_.readable_at_fatal)
        {
            pollfd entry{ engine_->wait_fd(), POLLIN, 0 };
            run_.readable_at_fatal = ::poll(&entry, 1, 0) == 1;
        }
        return health;
    }
    int wait_fd() const override
    {
        return engine_->wait_fd();
    }
    void stop() override
    {
        const auto start = Clock::now();
        engine_->stop();
        run_.stop = Clock::now() - start;
        ++run_.stops;
    }

private:
    std::unique_ptr<IPoseEngine> engine_;
    PlaneRun& run_;
};

// Drives the run as the plugin's main() does: update(), then poll() on both descriptors for wait_timeout(), except
// that a finish request goes straight to the next update(). Each frame is queued once the previous one's estimate is
// published, so no frame waits behind another. The finish is requested once the last frame is taken, so the run drains
// with its estimate pending.
ProviderStatus drive(PlaneRun& run, std::vector<FakeFrame> frames, const std::string& engine_settings)
{
    run.camera->push(plane_description());
    ProviderConfig config;
    config.output_collection = kPoseCollection;
    config.engine_settings = engine_settings;
    PoseProvider provider(config, std::make_unique<TimedEngine>(run), std::make_unique<FakeCameraInput>(run.camera),
                          [&run](const core::PluginSessionRequirements&, std::vector<std::shared_ptr<core::ITracker>>)
                          { return std::make_unique<RecordingSession>(run.published); });
    provider.request_start();
    std::size_t queued = 0;
    const auto deadline = Clock::now() + kRunDeadline;
    while (!provider.finished() && Clock::now() < deadline)
    {
        const bool was_running = provider.status().state == ProviderState::Running;
        const auto start = Clock::now();
        provider.update();
        const Clock::duration took = Clock::now() - start;
        const bool running = provider.status().state == ProviderState::Running;
        if (was_running && running)
        {
            run.running_updates += took;
            run.longest_running_update = std::max(run.longest_running_update, took);
            ++run.running_update_count;
        }
        if (running && queued == frames.size() && run.camera->frames_delivered() == queued)
        {
            provider.request_finish();
            continue;
        }
        else if (running && run.published.size() == queued && queued < frames.size())
        {
            run.queued_at.push_back(Clock::now());
            run.camera->push(std::move(frames[queued++]));
        }
        if (!provider.finished())
        {
            pollfd entries[] = { { provider.wait_fd(), POLLIN, 0 }, { provider.engine_wait_fd(), POLLIN, 0 } };
            ::poll(entries, std::size(entries), static_cast<int>(provider.wait_timeout().count()));
        }
    }
    INFO("queued " << queued << ", published " << run.published.size());
    REQUIRE(provider.finished());
    return provider.status();
}

constexpr const char* kLoggerName = "isaaccapture.tests.pose_provider.CuvslamRun";

void log_timings(const PlaneRun& run, const std::string& name)
{
    const auto tracking =
        std::find_if(run.published.begin(), run.published.end(), [](const PublishedPose& pose) { return pose.valid; });
    const double first_tracking =
        tracking == run.published.end() ? -1.0 : ms(tracking->published - run.queued_at.front());
    const double mean_update =
        run.running_update_count == 0 ? 0.0 : ms(run.running_updates) / static_cast<double>(run.running_update_count);
    // Each estimate is its frame's: a frame is queued only once the previous estimate is published.
    Clock::duration frame_to_estimate{};
    Clock::duration longest_frame_to_estimate{};
    const std::size_t estimated = std::min(run.queued_at.size(), run.published.size());
    for (std::size_t i = 0; i < estimated; ++i)
    {
        frame_to_estimate += run.published[i].published - run.queued_at[i];
        longest_frame_to_estimate = std::max(longest_frame_to_estimate, run.published[i].published - run.queued_at[i]);
    }
    const double mean_frame_to_estimate = estimated == 0 ? 0.0 : ms(frame_to_estimate) / static_cast<double>(estimated);
    isaaccapture::Logger::get(kLoggerName)
        ->info(
            "{}: initialize() {:.1f} ms, stop() {:.1f} ms, first frame to first Tracking pose {:.1f} ms, update() "
            "in Running {:.3f} ms mean, {:.3f} ms max over {} calls; frame queued to estimate published {:.2f} ms "
            "mean, {:.2f} ms max over {} frames",
            name, ms(run.initialize), ms(run.stop), first_tracking, mean_update, ms(run.longest_running_update),
            run.running_update_count, mean_frame_to_estimate, ms(longest_frame_to_estimate), estimated);
}

} // namespace

TEST_CASE("PoseProvider publishes the cuVSLAM adapter's track of a moving stereo camera", "[gpu][pose_provider]")
{
    const std::string settings = GENERATE(std::string(), std::string("mode=slam"));
    INFO("engine settings '" << settings << "'");
    const std::string name = "tracking run, engine settings '" + settings + "'";
    constexpr uint64_t kFrames = 60;
    PlaneRun run;
    const ProviderStatus status = drive(run, plane_frames(kFrames, kFrames + 1), settings);
    log_timings(run, name);

    INFO(status.failure_reason);
    CHECK_FALSE(status.failed);
    CHECK(status.frames_dropped == 0);
    CHECK(status.engine_health.dropped_image_groups == 0);
    CHECK(run.stops == 1);
    CHECK(run.camera->input_destroyed());
    CHECK(run.camera->frames_released() == kFrames);
    const std::string slam =
        "mode=slam;image_capacity=2;pose_capacity=16;slam_execution=async;max_map_size=40;"
        "throttling_time_ms=1000";
    CHECK(run.resolved_settings == (settings.empty() ? "mode=odometry;image_capacity=2;pose_capacity=16" : slam));
    // Odometry never sets map_correction. Whether SLAM corrects these frames is cuVSLAM's behavior, not checked here.
    if (settings.empty())
    {
        CHECK(run.corrected_estimates == 0);
    }

    // One estimate per frame, in order, at its frame's times. The first kInitializingGroups are Initializing, SlamWorld
    // is Body at the first Tracking pose, and every later one is Tracking.
    REQUIRE(run.published.size() == kFrames);
    for (std::size_t i = 0; i < kFrames; ++i)
    {
        const FakeFrame frame = fake_frame(i + 1);
        CHECK(run.published[i].common_clock_ns == *frame.left.local_common_clock_ns);
        CHECK(run.published[i].device_clock_ns == *frame.left.raw_device_clock_ns);
    }
    const auto first =
        std::find_if(run.published.begin(), run.published.end(), [](const PublishedPose& pose) { return pose.valid; });
    REQUIRE(first != run.published.end());
    CHECK(first - run.published.begin() == kInitializingGroups);
    CHECK(std::hypot(first->position[0], first->position[1], first->position[2]) < 1e-6);
    CHECK(std::hypot(first->orientation[0], first->orientation[1], first->orientation[2]) < 1e-6);
    double worst_position = 0.0;
    double worst_rotation = 0.0;
    for (auto pose = first; pose != run.published.end(); ++pose)
    {
        CHECK(pose->valid);
        CHECK(all_finite(*pose));
        const double expected_x = static_cast<double>(pose - first) * kStepM;
        const auto& p = pose->position;
        worst_position = std::max(worst_position, std::hypot(p[0] - expected_x, p[1] - expected_x / 2, p[2]));
        worst_rotation = std::max(worst_rotation, 2.0 * std::acos(std::min(1.0, std::abs(pose->orientation[3]))));
    }
    isaaccapture::Logger::get(kLoggerName)
        ->info("{}: largest error {:.4f} m, {:.4f} rad over {} Tracking poses", name, worst_position, worst_rotation,
               run.published.end() - first);
    CHECK(worst_position < kPositionToleranceM);
    CHECK(worst_rotation < kRotationToleranceRad);
}

TEST_CASE("Lost tracking under the cuVSLAM adapter fails the run with Engine and releases everything",
          "[gpu][pose_provider]")
{
    const std::string settings = GENERATE(std::string(), std::string("mode=slam"));
    INFO("engine settings '" << settings << "'");
    constexpr uint64_t kTextured = 20; // More than the adapter's 15-group start-up.
    PlaneRun run;
    const ProviderStatus status = drive(run, plane_frames(kTextured + 10, kTextured + 1), settings);
    log_timings(run, "lost-tracking run, engine settings '" + settings + "'");

    REQUIRE(status.failed);
    CHECK(status.failed_component == ProviderComponent::Engine);
    CHECK(status.failure_reason.find("cuVSLAM lost tracking") != std::string::npos);
    REQUIRE(run.readable_at_fatal.has_value());
    CHECK(*run.readable_at_fatal);
    CHECK(std::any_of(run.published.begin(), run.published.end(), [](const PublishedPose& pose) { return pose.valid; }));
    CHECK(run.stops == 1);
    CHECK(run.camera->input_destroyed());
    CHECK(run.camera->frames_delivered() > kTextured);
    CHECK(run.camera->frames_released() == run.camera->frames_delivered());
}
