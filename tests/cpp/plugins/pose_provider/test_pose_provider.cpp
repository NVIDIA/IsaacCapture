// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// PoseProvider tests on a scripted camera input: the stub adapter for a live run, and a scripted engine for call
// order, setup resolution, failures, the output and the run log, with a recording plugin session in place of OpenXR.

#include <camera/types.hpp>
#include <camera/unique_fd.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <flatbuffers/flatbuffers.h>
#include <mcap/reader.hpp>
#include <pose_camera_input/camera_input.hpp>
#include <pose_engine_api/pose_engine.hpp>
#include <pose_provider/pose_provider.hpp>
#include <pose_provider_testing/fake_camera_input.hpp>
#include <pose_undistort/undistort.hpp>
#include <pusherio/plugin_session.hpp>
#include <pusherio/schema_push_channel.hpp>
#include <schema/plugin_device_status_generated.h>
#include <schema/se3_tracker_generated.h>
#include <sys/eventfd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

using namespace pose_provider;
using namespace pose_provider::testing;
using namespace std::chrono_literals;
using Catch::Matchers::WithinAbs;

namespace
{

constexpr auto kShortTimeout = 50ms;
// Leaves a slow runner time for the first update before the deadline; the tests sleep twice as long to pass it.
constexpr auto kStartupTimeout = 200ms;

// Held by shared_ptr so that a test can read it after PoseProvider has destroyed the engine.
struct Script
{
    EngineCapabilities capabilities{
        { InputMode::Stereo }, { MemoryKind::Host }, { PixelFormat::Gray8 }, { DistortionModel::None }
    };
    std::string validation_error;
    std::string resolved_settings; // What resolved_settings() returns.
    std::set<std::string> throwing;
    std::string fatal_reason;
    bool drains = true;
    std::chrono::milliseconds initialize_time{ 0 };
    std::deque<uint64_t> estimates; // Group IDs of the estimates try_get_next_pose() returns, in order.
    // Each estimate carries this state, pose and map correction, and its group's anchor.
    TrackingState tracking_state = TrackingState::Initializing;
    Transform pose;
    std::optional<MapCorrection> map_correction;
    std::optional<uint64_t> estimate_when_drained; // Queued as input_drained() first returns true.
    int estimates_taken = 0;
    EnqueueResult admission = EnqueueResult::Accepted; // What on_image_group() returns.
    int wait_fd = -1; // What wait_fd() returns.
    std::vector<EngineImageGroup> offered; // An accepted group keeps its holds until stop() or release().
    std::vector<std::string> calls; // Lifecycle calls, in order.
    std::optional<ResolvedPoseSetup> initialized; // The setup initialize() received.
};

// Drops the group's holds, as an engine does after its last read.
void release(EngineImageGroup& group)
{
    for (EngineImage& image : group.images)
    {
        std::get<HostImage>(image.storage).hold.reset();
    }
}

class FakeEngine final : public IPoseEngine
{
public:
    explicit FakeEngine(std::shared_ptr<Script> script) : script_(std::move(script))
    {
    }

    EngineCapabilities capabilities() const override
    {
        throw_if_scripted("capabilities");
        return script_->capabilities;
    }

    EngineIdentity identity() const override
    {
        return EngineIdentity{ "fake", "1", "none", "none" };
    }

    std::string validate_configuration(const ResolvedPoseSetup&) const override
    {
        record("validate_configuration");
        return script_->validation_error;
    }

    void initialize(const ResolvedPoseSetup& setup) override
    {
        std::this_thread::sleep_for(script_->initialize_time);
        record("initialize");
        script_->initialized = setup;
    }

    std::string resolved_settings(const ResolvedPoseSetup&) const override
    {
        record("resolved_settings");
        return script_->resolved_settings;
    }

    void start() override
    {
        record("start");
    }

    EnqueueResult on_image_group(EngineImageGroup group) override
    {
        throw_if_scripted("on_image_group");
        if (script_->admission != EnqueueResult::Accepted)
        {
            release(group);
        }
        script_->offered.push_back(std::move(group));
        return script_->admission;
    }

    EnqueueResult on_imu(const EngineImuSample&) override
    {
        return EnqueueResult::RejectedNotRunning;
    }

    void finish_input() override
    {
        record("finish_input");
        finish_called_ = true;
    }

    bool input_drained() const override
    {
        throw_if_scripted("input_drained");
        const bool drained = script_->drains && finish_called_;
        if (drained && script_->estimate_when_drained)
        {
            script_->estimates.push_back(*script_->estimate_when_drained);
            script_->estimate_when_drained.reset();
        }
        return drained;
    }

    bool try_get_next_pose(EnginePose& out) override
    {
        throw_if_scripted("try_get_next_pose");
        if (script_->estimates.empty())
        {
            return false;
        }
        out =
            EnginePose{ script_->estimates.front(), {}, script_->pose, script_->tracking_state, script_->map_correction };
        for (const EngineImageGroup& group : script_->offered)
        {
            if (group.group_id == out.group_id)
            {
                out.anchor = group.anchor;
            }
        }
        script_->estimates.pop_front();
        ++script_->estimates_taken;
        return true;
    }

    EngineHealth health() const override
    {
        throw_if_scripted("health");
        EngineHealth health;
        health.fatal_error = !script_->fatal_reason.empty();
        health.fatal_reason = script_->fatal_reason;
        return health;
    }

    int wait_fd() const override
    {
        throw_if_scripted("wait_fd");
        return script_->wait_fd;
    }

    void stop() override
    {
        for (EngineImageGroup& group : script_->offered)
        {
            release(group);
        }
        record("stop");
    }

private:
    void record(const std::string& call) const
    {
        script_->calls.push_back(call);
        throw_if_scripted(call);
    }

    void throw_if_scripted(const std::string& call) const
    {
        if (script_->throwing.contains(call))
        {
            throw std::runtime_error(call + " failed");
        }
    }

    std::shared_ptr<Script> script_;
    bool finish_called_ = false;
};

std::unique_ptr<IPoseEngine> fake_engine(const std::shared_ptr<Script>& script)
{
    return std::make_unique<FakeEngine>(script);
}

constexpr const char* kPoseCollection = "pose/run";
constexpr const char* kStatusCollection = "pose_root/device_status";

ProviderConfig output_config()
{
    ProviderConfig config;
    config.output_collection = kPoseCollection;
    config.plugin_root_id = "pose_root";
    return config;
}

struct PublishedPose
{
    std::array<float, 3> position{};
    std::array<float, 4> orientation{}; // x, y, z, w
    bool valid = false;
    AnchorTimes times;
};

struct PublishedStatus
{
    std::string path;
    core::PluginDeviceState state = core::PluginDeviceState_UNKNOWN;
    core::PluginDeviceReason reason = core::PluginDeviceReason_NONE;
    std::string error;
};

// Stands in for OpenXR. Records each collection's opening and closing in the script's calls, marking a closing before
// the camera input's release or after its session's, and decodes exactly the bytes pushed. With failing_session,
// opening the session throws, and with null_session the factory returns none; opening a collection in failing_open, or
// pushing to one in failing_push, throws.
struct FakeOutput
{
    std::shared_ptr<Script> script;
    std::shared_ptr<FakeCameraSource> camera;
    std::vector<PublishedPose> poses;
    std::vector<PublishedStatus> statuses;
    bool failing_session = false;
    bool null_session = false;
    bool session_open = false;
    std::set<std::string> failing_open;
    std::set<std::string> failing_push;

    std::unique_ptr<core::ISchemaPushChannel> open(const core::SchemaPusherConfig& config);

    void push(const std::string& collection_id, const uint8_t* pushed, std::size_t size, AnchorTimes times)
    {
        if (failing_push.contains(collection_id))
        {
            throw std::runtime_error("cannot push to " + collection_id);
        }
        const std::vector<uint8_t> buffer(pushed, pushed + size);
        const uint8_t* data = buffer.data();
        flatbuffers::Verifier verifier(data, size);
        if (collection_id == kPoseCollection)
        {
            REQUIRE(verifier.VerifyBuffer<core::Se3TrackerPose>(nullptr));
            const auto* sample = flatbuffers::GetRoot<core::Se3TrackerPose>(data);
            const core::Point& p = sample->pose()->position();
            const core::Quaternion& q = sample->pose()->orientation();
            poses.push_back({ { p.x(), p.y(), p.z() }, { q.x(), q.y(), q.z(), q.w() }, sample->is_valid(), times });
            return;
        }
        if (collection_id != kStatusCollection)
        {
            FAIL_CHECK("push to an unexpected collection '" << collection_id << "'");
            return;
        }
        REQUIRE(verifier.VerifyBuffer<core::PluginDeviceStatusSnapshot>(nullptr));
        const auto* snapshot = flatbuffers::GetRoot<core::PluginDeviceStatusSnapshot>(data);
        CHECK(snapshot->devices()->size() == 1);
        const core::PluginDeviceStatus* device = snapshot->devices()->Get(0);
        statuses.push_back({ device->path()->str(), device->state(), device->reason(),
                             device->error() != nullptr ? device->error()->str() : std::string() });
    }

    void close(const std::string& collection_id)
    {
        script->calls.push_back("close " + collection_id +
                                (camera->input_destroyed() ? "" : " before the camera input's release") +
                                (session_open ? "" : " after its session's close"));
    }
};

// One collection of a FakeOutput, closed when the provider destroys it.
class FakeChannel final : public core::ISchemaPushChannel
{
public:
    FakeChannel(FakeOutput& output, std::string collection_id)
        : output_(output), collection_id_(std::move(collection_id))
    {
    }
    ~FakeChannel() override
    {
        output_.close(collection_id_);
    }

    void push_buffer(const uint8_t* data, std::size_t size, int64_t common, int64_t device) override
    {
        output_.push(collection_id_, data, size, AnchorTimes{ common, device });
    }

private:
    FakeOutput& output_;
    std::string collection_id_;
};

// A FakeOutput as the provider's plugin session.
class FakeSession final : public core::IPluginSession
{
public:
    explicit FakeSession(std::shared_ptr<FakeOutput> output) : output_(std::move(output))
    {
        output_->session_open = true;
    }
    ~FakeSession() override
    {
        output_->session_open = false;
    }

    core::IPluginPullChannel& pull_channel() override
    {
        throw std::logic_error("FakeSession has no pull channel");
    }

    std::unique_ptr<core::ISchemaPushChannel> create_schema_push_channel(const core::SchemaPusherConfig& config) override
    {
        return output_->open(config);
    }

    std::unique_ptr<core::IHandTrackingPushChannel> create_hand_tracking_push_channel(XrHandEXT) override
    {
        throw std::logic_error("FakeSession has no hand tracking push");
    }

private:
    std::shared_ptr<FakeOutput> output_;
};

std::unique_ptr<core::ISchemaPushChannel> FakeOutput::open(const core::SchemaPusherConfig& config)
{
    if (failing_open.contains(config.collection_id))
    {
        throw std::runtime_error("cannot open " + config.collection_id);
    }
    if (config.collection_id == kPoseCollection)
    {
        // What an Se3Tracker reader on the collection expects.
        CHECK(config.tensor_identifier == "se3_tracker");
        CHECK(config.max_flatbuffer_size == 256);
    }
    script->calls.push_back("open " + config.collection_id);
    return std::make_unique<FakeChannel>(*this, config.collection_id);
}

std::shared_ptr<FakeOutput> fake_output(const std::shared_ptr<Script>& script,
                                        const std::shared_ptr<FakeCameraSource>& camera)
{
    auto output = std::make_shared<FakeOutput>();
    output->script = script;
    output->camera = camera;
    return output;
}

std::unique_ptr<core::IPluginSession> open_fake_session(const std::shared_ptr<FakeOutput>& output,
                                                        const core::PluginSessionRequirements& requirements,
                                                        const std::vector<std::shared_ptr<core::ITracker>>& trackers)
{
    CHECK(requirements.schema_push);
    CHECK_FALSE(requirements.hand_tracking_push);
    CHECK_FALSE(requirements.wrist_tracking_pull.has_value());
    CHECK(trackers.empty());
    if (output->failing_session)
    {
        throw std::runtime_error("cannot open the plugin session");
    }
    if (output->null_session)
    {
        return nullptr;
    }
    return std::make_unique<FakeSession>(output);
}

core::PluginSessionFactory open_on(const std::shared_ptr<FakeOutput>& output)
{
    return [output](const core::PluginSessionRequirements& requirements,
                    std::vector<std::shared_ptr<core::ITracker>> trackers)
    { return open_fake_session(output, requirements, trackers); };
}

// The common clock, CLOCK_MONOTONIC, which steady_clock reads on Linux.
int64_t now_ns()
{
    return std::chrono::nanoseconds(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string read_file(const char* path)
{
    std::ifstream file(path);
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

void check_status(const PublishedStatus& status,
                  core::PluginDeviceState state,
                  core::PluginDeviceReason reason,
                  const std::string& error = "")
{
    CHECK(status.path == "/se3_tracker/pose_provider");
    CHECK(status.state == state);
    CHECK(status.reason == reason);
    CHECK(status.error == error);
}

// An input whose source description is already waiting.
std::unique_ptr<ICameraInput> ready_input(const std::shared_ptr<FakeCameraSource>& camera,
                                          SourceDescription description = fake_stereo_description())
{
    camera->push(std::move(description));
    return std::make_unique<FakeCameraInput>(camera);
}

long stop_calls(const Script& script)
{
    return std::count(script.calls.begin(), script.calls.end(), std::string("stop"));
}

bool update_until_finished(PoseProvider& provider)
{
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    provider.update();
    while (!provider.finished() && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(1ms);
        provider.update();
    }
    return provider.finished();
}

void check_transform(const Transform& actual, const Transform& expected)
{
    for (std::size_t i = 0; i < 3; ++i)
    {
        CHECK_THAT(actual.translation_m[i], WithinAbs(expected.translation_m[i], 1e-12));
    }
    for (std::size_t i = 0; i < 4; ++i)
    {
        CHECK_THAT(actual.rotation_xyzw[i], WithinAbs(expected.rotation_xyzw[i], 1e-12));
    }
}

using Calls = std::vector<std::string>;

// A change to a description the profile accepts, and the Setup failure reason it must produce.
struct SetupRejection
{
    std::function<void(SourceDescription&, Script&)> change;
    std::string reason;
};

// A change to the frame after fake_frame(1), or events queued before it, and the InputPreparation failure reason.
struct FrameRejection
{
    std::function<void(FakeCameraSource&, FakeFrame&)> change;
    std::string reason;
    std::size_t offered = 1; // Groups offered before the failure.
};

// After the finish request, with an accepted group still in the engine: Draining ends the engine's input once the
// camera input's last event is taken, then finishes cleanly when the engine drains.
void check_clean_finish(PoseProvider& provider, Script& script)
{
    provider.update();
    CHECK(provider.status().state == ProviderState::Draining);
    CHECK_FALSE(provider.status().failed);
    CHECK(script.calls.back() == "finish_input");
    CHECK(provider.wait_fd() == -1);
    script.drains = true;
    provider.update();
    CHECK(provider.finished());
    CHECK_FALSE(provider.status().failed);
}

constexpr uint32_t kPaddedStride = 11;

// 8x4 Gray8 rows kPaddedStride bytes apart at level base + 9 x + 20 y, with every padding byte at 255. The bytes end
// with the last row's pixels, where a camera's plane may end.
std::vector<std::byte> padded_ramp(int base)
{
    std::vector<std::byte> bytes(kPaddedStride * 3 + 8, std::byte{ 255 });
    for (uint32_t y = 0; y < 4; ++y)
    {
        for (uint32_t x = 0; x < 8; ++x)
        {
            bytes[y * kPaddedStride + x] = static_cast<std::byte>(base + 9 * x + 20 * y);
        }
    }
    return bytes;
}

// fake_frame(sequence) with padded ramps that differ per frame, and right-eye times 5 ns after the left eye's.
FakeFrame padded_frame(uint64_t sequence)
{
    FakeFrame frame = fake_frame(sequence);
    frame.left.layout.stride_bytes = kPaddedStride;
    frame.right.layout.stride_bytes = kPaddedStride;
    frame.left_bytes = padded_ramp(10 + static_cast<int>(sequence));
    frame.right_bytes = padded_ramp(100 + static_cast<int>(sequence));
    *frame.right.local_common_clock_ns += 5;
    *frame.right.raw_device_clock_ns += 5;
    return frame;
}

std::vector<int> levels(const std::byte* data, std::size_t size)
{
    std::vector<int> out;
    for (std::size_t i = 0; i < size; ++i)
    {
        out.push_back(std::to_integer<int>(data[i]));
    }
    return out;
}

std::vector<std::byte> bytes_of(const std::vector<int>& values)
{
    std::vector<std::byte> out;
    for (const int level : values)
    {
        out.push_back(static_cast<std::byte>(level));
    }
    return out;
}

// @p row repeated @p count times.
std::vector<int> repeated(const std::vector<int>& row, int count)
{
    std::vector<int> out;
    for (int i = 0; i < count; ++i)
    {
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

constexpr uint32_t kColorStride = 36;

// 8x4 RGBA8 or BGRA8 rows kColorStride bytes apart, each the same eight pixels, with every padding byte at 255. The
// plane ends with the last row's pixels.
std::vector<std::byte> color_bytes()
{
    constexpr std::array<std::array<int, 4>, 8> kPixels{ { { 255, 0, 0, 255 },
                                                           { 0, 255, 0, 0 },
                                                           { 0, 0, 255, 255 },
                                                           { 255, 255, 255, 0 },
                                                           { 0, 0, 0, 255 },
                                                           { 128, 128, 128, 7 },
                                                           { 0, 1, 0, 0 },
                                                           { 10, 20, 30, 255 } } };
    std::vector<std::byte> bytes(kColorStride * 3 + 4 * 8, std::byte{ 255 });
    for (uint32_t y = 0; y < 4; ++y)
    {
        for (uint32_t x = 0; x < 8; ++x)
        {
            for (uint32_t c = 0; c < 4; ++c)
            {
                bytes[y * kColorStride + 4 * x + c] = static_cast<std::byte>(kPixels[x][c]);
            }
        }
    }
    return bytes;
}

// fake_frame(sequence) with color_bytes() on both eyes, in @p left and @p right.
FakeFrame color_frame(uint64_t sequence, PixelFormat left, PixelFormat right)
{
    FakeFrame frame = fake_frame(sequence);
    frame.left.layout = ImageLayout{ 8, 4, left, kColorStride };
    frame.right.layout = ImageLayout{ 8, 4, right, kColorStride };
    frame.left_bytes = color_bytes();
    frame.right_bytes = color_bytes();
    return frame;
}

// @p size bytes over the whole 0-255 range, from a fixed linear congruential sequence.
std::vector<std::byte> noise_bytes(std::size_t size, uint32_t seed)
{
    std::vector<std::byte> bytes(size);
    uint32_t state = seed;
    for (std::byte& byte : bytes)
    {
        state = state * 1664525U + 1013904223U;
        byte = static_cast<std::byte>(state >> 24);
    }
    return bytes;
}

// The Gray8 level of pixel (@p x, @p y) of @p bytes: as delivered, or (77 R + 150 G + 29 B + 128) >> 8.
int scalar_gray(const ImageLayout& layout, const std::vector<std::byte>& bytes, uint32_t x, uint32_t y)
{
    const std::byte* row = bytes.data() + std::size_t{ y } * layout.stride_bytes;
    if (layout.format == PixelFormat::Gray8)
    {
        return std::to_integer<int>(row[x]);
    }
    const std::byte* pixel = row + std::size_t{ x } * 4;
    const bool bgra = layout.format == PixelFormat::BGRA8;
    const int red = std::to_integer<int>(pixel[bgra ? 2 : 0]);
    const int blue = std::to_integer<int>(pixel[bgra ? 0 : 2]);
    return (77 * red + 150 * std::to_integer<int>(pixel[1]) + 29 * blue + 128) >> 8;
}

// The engine's pixels for @p bytes downscaled by @p factor, one pixel at a time: each factor x factor block of
// scalar_gray() levels as (sum + factor^2 / 2) / factor^2, without the columns and rows past the last whole block.
std::vector<int> scalar_prepared(const ImageLayout& layout, const std::vector<std::byte>& bytes, uint32_t factor)
{
    const int area = static_cast<int>(factor * factor);
    std::vector<int> out;
    for (uint32_t y = 0; y < layout.height / factor; ++y)
    {
        for (uint32_t x = 0; x < layout.width / factor; ++x)
        {
            int sum = area / 2;
            for (uint32_t dy = 0; dy < factor; ++dy)
            {
                for (uint32_t dx = 0; dx < factor; ++dx)
                {
                    sum += scalar_gray(layout, bytes, x * factor + dx, y * factor + dy);
                }
            }
            out.push_back(sum / area);
        }
    }
    return out;
}

// Both eyes' Gray8 frame, downscaled by factor to 2x1, and what the engine receives.
struct BoxAverageCase
{
    uint32_t factor = 1;
    ImageLayout layout; // Of the delivered frame.
    std::vector<std::vector<int>> rows; // Padding included.
    std::vector<int> averaged;
    std::array<double, 4> lens{}; // fx, fy, cx, cy of fake_stereo_description()'s lens, scaled.
};

// The prepared image of @p stream in @p group.
const HostImage& image_of(const EngineImageGroup& group, StreamId stream)
{
    const auto image = std::find_if(group.images.begin(), group.images.end(),
                                    [&](const EngineImage& candidate) { return candidate.stream == stream; });
    REQUIRE(image != group.images.end());
    return std::get<HostImage>(image->storage);
}

// A new empty directory, removed with its contents on destruction.
class TempDirectory
{
public:
    TempDirectory()
    {
        std::string name = (std::filesystem::temp_directory_path() / "pose_provider_test_XXXXXX").string();
        if (::mkdtemp(name.data()) == nullptr)
        {
            throw std::system_error(errno, std::generic_category(), "mkdtemp");
        }
        path_ = name;
    }
    ~TempDirectory()
    {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TempDirectory(const TempDirectory&) = delete;
    TempDirectory& operator=(const TempDirectory&) = delete;

    const std::filesystem::path& path() const
    {
        return path_;
    }

private:
    std::filesystem::path path_;
};

struct RunLogRecord
{
    std::string topic;
    std::string json;
    int64_t log_time = 0;
};

// The run log in @p directory, in write order. A file the run log did not finish has no summary section and fails.
std::vector<RunLogRecord> read_run_log(const std::filesystem::path& directory)
{
    mcap::McapReader reader;
    REQUIRE(reader.open((directory / kRunLogFileName).string()).ok());
    REQUIRE(reader.readSummary(mcap::ReadSummaryMethod::NoFallbackScan).ok());
    std::vector<RunLogRecord> records;
    uint32_t sequence = 0;
    for (const mcap::MessageView& view : reader.readMessages())
    {
        CHECK(view.channel->messageEncoding == "json");
        CHECK(view.message.sequence == sequence++);
        records.push_back({ view.channel->topic,
                            std::string(reinterpret_cast<const char*>(view.message.data), view.message.dataSize),
                            static_cast<int64_t>(view.message.logTime) });
    }
    return records;
}

std::string json_number(const std::optional<int64_t>& value)
{
    return value ? std::to_string(*value) : "null";
}

std::string times_record(const StreamImage& image)
{
    return "{\"local_common_clock_ns\":" + json_number(image.local_common_clock_ns) +
           ",\"raw_device_clock_ns\":" + json_number(image.raw_device_clock_ns) + "}";
}

// The frame record the run log writes for @p frame.
std::string frame_record(const FakeFrame& frame, uint64_t lost_before, std::optional<uint64_t> group_id)
{
    const std::string group = group_id ? std::to_string(*group_id) : "null";
    const std::string fusion = group_id ? json_number(frame.left.local_common_clock_ns) : "null";
    return "{\"sequence\":" + std::to_string(frame.sequence) + ",\"left\":" + times_record(frame.left) +
           ",\"right\":" + times_record(frame.right) + ",\"lost_before\":" + std::to_string(lost_before) +
           ",\"group_id\":" + group + ",\"fusion_time_ns\":" + fusion + "}";
}

// The integer that follows "key": in @p json.
int64_t number_after(const std::string& json, const std::string& key)
{
    const std::size_t at = json.find("\"" + key + "\":");
    REQUIRE(at != std::string::npos);
    return std::stoll(json.substr(at + key.size() + 3));
}

// Points this process's open descriptor for @p file at @p device: every later write to /dev/full fails with ENOSPC,
// and /dev/null takes every write but cannot be synced.
void point_at_device(const std::filesystem::path& file, const char* device)
{
    const std::filesystem::path target = std::filesystem::canonical(file);
    int descriptor = -1;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator("/proc/self/fd"))
    {
        std::error_code ignored;
        if (std::filesystem::read_symlink(entry.path(), ignored) == target)
        {
            descriptor = std::stoi(entry.path().filename().string());
        }
    }
    REQUIRE(descriptor >= 0);
    const int opened = ::open(device, O_WRONLY | O_CLOEXEC);
    REQUIRE(opened >= 0);
    CHECK(::dup2(opened, descriptor) == descriptor);
    ::close(opened);
}

} // namespace

TEST_CASE("PoseProvider runs the stub engine through a live run", "[unit][pose_provider]")
{
    auto camera = std::make_shared<FakeCameraSource>();
    auto output = fake_output(std::make_shared<Script>(), camera);
    PoseProvider provider(
        output_config(), make_pose_engine(), std::make_unique<FakeCameraInput>(camera), open_on(output));

    SECTION("start requested after Ready")
    {
        camera->push(fake_stereo_description());
        CHECK(provider.status().state == ProviderState::Preparing);
        provider.update();
        CHECK(provider.status().state == ProviderState::Ready);
        provider.update();
        CHECK(provider.status().state == ProviderState::Ready);
        provider.request_start();
        provider.update();
        CHECK(provider.status().state == ProviderState::Running);
    }
    SECTION("start requested before the camera input is ready")
    {
        provider.request_start();
        provider.update();
        CHECK(provider.status().state == ProviderState::Preparing);
        CHECK_FALSE(provider.status().failed);
        camera->push(fake_stereo_description());
        provider.update();
        CHECK(provider.status().state == ProviderState::Running);
    }

    // The stub checks each group against the setup and returns one estimate per group, in order.
    std::vector<FakeFrame> frames;
    for (uint64_t sequence = 1; sequence <= 3; ++sequence)
    {
        frames.push_back(fake_frame(sequence));
        camera->push(frames.back());
    }
    provider.update();
    provider.request_finish();
    provider.request_finish();
    CHECK(update_until_finished(provider));
    REQUIRE(output->poses.size() == frames.size());
    for (std::size_t i = 0; i < frames.size(); ++i)
    {
        CHECK(output->poses[i].times.local_common_clock_ns == *frames[i].left.local_common_clock_ns);
        CHECK(output->poses[i].times.raw_device_clock_ns == *frames[i].left.raw_device_clock_ns);
    }
    const ProviderStatus status = provider.status();
    CHECK(status.state == ProviderState::Finished);
    CHECK_FALSE(status.failed);
    CHECK(status.engine_health.dropped_image_groups == 0);
    CHECK(status.frames_dropped == 0);
    CHECK(status.failure_reason.empty());
    CHECK_FALSE(status.failed_component.has_value());
    CHECK_FALSE(status.engine_health.fatal_error);
    CHECK(status.engine_health.not_running_rejections == 0);
    CHECK(status.engine_health.invalid_input_rejections == 0);
    CHECK(status.startup_timeout == ProviderConfig{}.startup_timeout);
    CHECK(status.drain_timeout == ProviderConfig{}.drain_timeout);
    CHECK(camera->input_destroyed());
    CHECK(provider.wait_fd() == -1);

    provider.update();
    provider.request_start();
    provider.request_finish();
    provider.abort();
    CHECK(provider.status().state == ProviderState::Finished);
    CHECK_FALSE(provider.status().failed);
}

TEST_CASE("Every path calls the engine in contract order and stops it exactly once", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();

    SECTION("normal finish")
    {
        PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider.request_start();
        provider.update();
        CHECK(provider.status().state == ProviderState::Running);
        provider.request_finish();
        provider.update();
        CHECK(provider.finished());
        CHECK_FALSE(provider.status().failed);
        CHECK(script->calls ==
              Calls{ "validate_configuration", "initialize", "resolved_settings", "start", "finish_input", "stop" });
        CHECK(camera->input_destroyed());
    }
    SECTION("finish while Preparing")
    {
        PoseProvider provider(ProviderConfig{}, fake_engine(script), std::make_unique<FakeCameraInput>(camera));
        provider.request_finish();
        provider.update();
        CHECK(provider.finished());
        CHECK_FALSE(provider.status().failed);
        CHECK(script->calls == Calls{ "stop" });
        CHECK(camera->input_destroyed());
    }
    SECTION("health() is not read from an engine that was never initialized")
    {
        script->throwing = { "health" };
        PoseProvider provider(ProviderConfig{}, fake_engine(script), std::make_unique<FakeCameraInput>(camera));
        provider.request_finish();
        provider.update();
        CHECK(provider.finished());
        CHECK_FALSE(provider.status().failed);
        CHECK(script->calls == Calls{ "stop" });
        CHECK(camera->input_destroyed());
    }
    SECTION("finish while Ready, with a start pending")
    {
        PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider.update();
        CHECK(provider.status().state == ProviderState::Ready);
        provider.request_start();
        provider.request_finish();
        provider.update();
        CHECK(provider.finished());
        CHECK_FALSE(provider.status().failed);
        CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "stop" });
        CHECK(camera->input_destroyed());
    }
    SECTION("finish while Ready, requested after the startup timeout")
    {
        ProviderConfig config;
        config.startup_timeout = kStartupTimeout;
        PoseProvider provider(config, fake_engine(script), ready_input(camera));
        provider.update();
        CHECK(provider.status().state == ProviderState::Ready);
        std::this_thread::sleep_for(2 * kStartupTimeout);
        provider.request_finish();
        provider.update();
        CHECK(provider.finished());
        CHECK_FALSE(provider.status().failed);
        CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "stop" });
        CHECK(camera->input_destroyed());
    }
    SECTION("abort() while Running")
    {
        PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider.request_start();
        provider.update();
        CHECK_FALSE(camera->input_destroyed());
        provider.abort();
        const ProviderStatus status = provider.status();
        CHECK(status.state == ProviderState::Finished);
        CHECK(status.failed);
        CHECK(status.failed_component == ProviderComponent::Provider);
        CHECK(status.failure_reason == "aborted");
        CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "start", "stop" });
        CHECK(camera->input_destroyed());
        provider.abort();
        CHECK(provider.status().failure_reason == "aborted");
        CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "start", "stop" });
    }
    SECTION("abort() after a clean finish")
    {
        PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider.request_start();
        provider.update();
        provider.request_finish();
        provider.update();
        const Calls before = script->calls;
        provider.abort();
        CHECK_FALSE(provider.status().failed);
        CHECK(script->calls == before);
        CHECK(camera->input_destroyed());
    }
    SECTION("stop() throws on a clean finish")
    {
        script->throwing = { "stop" };
        PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider.request_start();
        provider.update();
        provider.request_finish();
        provider.update();
        const ProviderStatus status = provider.status();
        CHECK(status.state == ProviderState::Finished);
        CHECK(status.failed);
        CHECK(status.failed_component == ProviderComponent::Engine);
        CHECK(status.failure_reason.starts_with("stop:"));
        CHECK(stop_calls(*script) == 1);
        CHECK(camera->input_destroyed());
    }
    SECTION("destroyed before any update()")
    {
        {
            PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
        }
        CHECK(script->calls == Calls{ "stop" });
        CHECK(camera->input_destroyed());
    }
    SECTION("destroyed while Running")
    {
        {
            PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
            provider.request_start();
            provider.update();
        }
        CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "start", "stop" });
        CHECK(camera->input_destroyed());
    }
}

TEST_CASE("Startup failures end the run with the failing component", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig short_startup;
    short_startup.startup_timeout = kShortTimeout;
    ProviderConfig timed_startup;
    timed_startup.startup_timeout = kStartupTimeout;
    std::optional<PoseProvider> provider;
    std::optional<ProviderComponent> component;
    std::string reason;
    std::optional<Calls> calls;

    SECTION("no camera input within the startup timeout")
    {
        provider.emplace(short_startup, fake_engine(script));
        CHECK(provider->wait_fd() == -1);
        CHECK(update_until_finished(*provider));
        component = ProviderComponent::CameraInput;
        reason = "startup timeout";
        calls = Calls{ "stop" };
    }
    SECTION("the camera input fails before it is ready")
    {
        camera->push(InputFailed{ "no such device" });
        provider.emplace(ProviderConfig{}, fake_engine(script), std::make_unique<FakeCameraInput>(camera));
        provider->update();
        component = ProviderComponent::CameraInput;
        reason = "no such device";
        calls = Calls{ "stop" };
    }
    SECTION("capabilities() throws")
    {
        script->throwing = { "capabilities" };
        provider.emplace(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider->update();
        component = ProviderComponent::Engine;
        reason = "capabilities:";
        calls = Calls{ "stop" };
    }
    SECTION("the engine rejects the setup")
    {
        script->validation_error = "bad setup";
        provider.emplace(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider->update();
        component = ProviderComponent::Setup;
        reason = "bad setup";
        calls = Calls{ "validate_configuration", "stop" };
    }
    SECTION("initialize() throws")
    {
        script->throwing = { "initialize" };
        provider.emplace(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider->update();
        component = ProviderComponent::Engine;
        reason = "initialize:";
        calls = Calls{ "validate_configuration", "initialize", "stop" };
    }
    SECTION("wait_fd() throws")
    {
        script->throwing = { "wait_fd" };
        script->fatal_reason = "tracker diverged";
        provider.emplace(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider->update();
        // initialize() succeeded, so the engine's health is read.
        CHECK(provider->status().engine_health.fatal_error);
        component = ProviderComponent::Engine;
        reason = "wait_fd:";
        calls = Calls{ "validate_configuration", "initialize", "stop" };
    }
    SECTION("resolved_settings() throws")
    {
        script->throwing = { "resolved_settings" };
        script->fatal_reason = "tracker diverged";
        provider.emplace(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider->request_start();
        provider->update();
        // initialize() succeeded, so the engine's health is read.
        CHECK(provider->status().engine_health.fatal_error);
        component = ProviderComponent::Engine;
        reason = "resolved_settings:";
        calls = Calls{ "validate_configuration", "initialize", "resolved_settings", "stop" };
    }
    SECTION("start() throws")
    {
        script->throwing = { "start" };
        provider.emplace(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider->request_start();
        provider->update();
        component = ProviderComponent::Engine;
        reason = "start:";
        calls = Calls{ "validate_configuration", "initialize", "resolved_settings", "start", "stop" };
    }
    SECTION("not started within the startup timeout")
    {
        provider.emplace(short_startup, fake_engine(script), ready_input(camera));
        CHECK(update_until_finished(*provider));
        component = ProviderComponent::Provider;
        reason = "startup timeout";
        calls = Calls{ "validate_configuration", "initialize", "resolved_settings", "stop" };
    }
    SECTION("initialize() returns after the startup timeout, with a start requested")
    {
        script->initialize_time = 2 * kStartupTimeout;
        provider.emplace(timed_startup, fake_engine(script), ready_input(camera));
        provider->request_start();
        provider->update();
        component = ProviderComponent::Provider;
        reason = "not started within the startup timeout";
        calls = Calls{ "validate_configuration", "initialize", "resolved_settings", "stop" };
    }
    SECTION("the camera source description arrives after the startup timeout")
    {
        provider.emplace(timed_startup, fake_engine(script), std::make_unique<FakeCameraInput>(camera));
        provider->update();
        CHECK(provider->status().state == ProviderState::Preparing);
        std::this_thread::sleep_for(2 * kStartupTimeout);
        camera->push(fake_stereo_description());
        provider->update();
        component = ProviderComponent::CameraInput;
        reason = "the camera source description arrived after the startup timeout";
        calls = Calls{ "stop" };
    }
    SECTION("start requested after the startup timeout")
    {
        provider.emplace(timed_startup, fake_engine(script), ready_input(camera));
        provider->update();
        CHECK(provider->status().state == ProviderState::Ready);
        std::this_thread::sleep_for(2 * kStartupTimeout);
        // A backlog does not hold off the deadline.
        for (uint64_t sequence = 1; sequence <= 40; ++sequence)
        {
            camera->push(FrameLoss{ sequence, 1 });
        }
        provider->request_start();
        provider->update();
        component = ProviderComponent::Provider;
        reason = "not started within the startup timeout (200 ms)";
        calls = Calls{ "validate_configuration", "initialize", "resolved_settings", "stop" };
    }
    SECTION("the camera input fails while Ready, after the startup timeout")
    {
        provider.emplace(timed_startup, fake_engine(script), ready_input(camera));
        provider->update();
        CHECK(provider->status().state == ProviderState::Ready);
        std::this_thread::sleep_for(2 * kStartupTimeout);
        camera->push(InputFailed{ "transport lost" });
        provider->update();
        // The camera events are taken before the deadline is checked.
        component = ProviderComponent::CameraInput;
        reason = "the camera input failed: transport lost";
        calls = Calls{ "validate_configuration", "initialize", "resolved_settings", "stop" };
    }

    const ProviderStatus status = provider->status();
    CHECK(status.state == ProviderState::Finished);
    CHECK(status.failed);
    CHECK(status.failed_component == component);
    CHECK(status.failure_reason.find(reason) != std::string::npos);
    CHECK(script->calls == *calls);
    CHECK(provider->wait_fd() == -1);
    CHECK(provider->wait_timeout() == 0ms);
}

TEST_CASE("Without an input, the first update creates one from the camera source through the factory",
          "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig config;
    config.camera_source = "head:left=head/a,right=head/b";
    std::vector<std::string> requested;
    std::optional<PoseProvider> provider;

    SECTION("the input it creates is used from then on")
    {
        provider.emplace(config, fake_engine(script), nullptr, nullptr,
                         [&](const std::string& source)
                         {
                             requested.push_back(source);
                             return std::make_unique<FakeCameraInput>(camera);
                         });
        provider->update();
        provider->update();
        CHECK(provider->status().state == ProviderState::Preparing);
        camera->push(fake_stereo_description());
        provider->update();
        CHECK(provider->status().state == ProviderState::Ready);
        provider->abort();
        CHECK(camera->input_destroyed());
    }
    SECTION("a factory that throws fails the run")
    {
        auto output = fake_output(script, camera);
        config.output_collection = kPoseCollection;
        config.plugin_root_id = "pose_root";
        provider.emplace(config, fake_engine(script), nullptr, open_on(output),
                         [&](const std::string& source) -> std::unique_ptr<ICameraInput>
                         {
                             requested.push_back(source);
                             throw std::invalid_argument("bad source");
                         });
        provider->update();
        CHECK(provider->status().failed_component == ProviderComponent::CameraInput);
        CHECK(provider->status().failure_reason == "the camera input could not be created: bad source");
        REQUIRE_FALSE(output->statuses.empty());
        check_status(output->statuses.back(), core::PluginDeviceState_FAILED, core::PluginDeviceReason_DEVICE_ERROR,
                     "CameraInput: the camera input could not be created: bad source");
    }
    SECTION("a factory that returns no input fails the run")
    {
        provider.emplace(config, fake_engine(script), nullptr, nullptr,
                         [&](const std::string& source) -> std::unique_ptr<ICameraInput>
                         {
                             requested.push_back(source);
                             return nullptr;
                         });
        provider->update();
        CHECK(provider->status().failed_component == ProviderComponent::CameraInput);
        CHECK(provider->status().failure_reason == "the camera input factory returned no input");
    }

    CHECK(provider->status().state == ProviderState::Finished);
    CHECK(requested == std::vector<std::string>{ config.camera_source });
}

TEST_CASE("The setup is resolved from the camera's description", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    SourceDescription description = fake_stereo_description();
    // The rig's reference is not the left eye. The eyes turn about different axes, and neither rotation is quite unit
    // length.
    const double scale = 1 + 1e-4;
    const double half = std::sqrt(0.5) * scale;
    description.left.pose =
        core::camera::Pose{ { 0.01, 0.02, 0.03 }, { 0.5 * scale, 0.5 * scale, 0.5 * scale, 0.5 * scale } };
    description.right.pose = core::camera::Pose{ { 0.012, 0.095, 0.031 }, { half, half, 0.0, 0.0 } };
    description.right.intrinsics = core::camera::Intrinsics{
        101.0, 102.0, 3.25, 1.75, core::camera::DistortionModel::OPENCV, { -0.2, 0.05, 1e-3, -1e-3, 0.01 }
    };
    description.right.frame_rate = 60.0;
    description.right.capture_moment = core::camera::CaptureMoment::READOUT_END;
    // The profile applies to any backend.
    description.backend = "other";
    ProviderConfig config;
    config.engine_settings = "image_capacity=8;pose_capacity=32";
    PoseProvider provider(config, fake_engine(script), ready_input(camera, description));
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Ready);
    REQUIRE(script->initialized.has_value());
    const ResolvedPoseSetup& setup = *script->initialized;

    CHECK(setup.input_mode == InputMode::Stereo);
    CHECK(setup.memory_kind == MemoryKind::Host);
    CHECK_FALSE(setup.imu.has_value());
    CHECK(setup.body_frame == "left_optical");
    CHECK(setup.engine_identity == EngineIdentity{ "fake", "1", "none", "none" });
    CHECK(setup.engine_settings == config.engine_settings);
    REQUIRE(setup.streams.size() == 2);
    const StreamSetup& left = setup.streams[0];
    const StreamSetup& right = setup.streams[1];
    CHECK(left.id == StreamId{ 0 });
    CHECK(right.id == StreamId{ 1 });
    CHECK(left.rate_hz == 30.0);
    CHECK(right.rate_hz == 60.0);
    for (const StreamSetup* stream : { &left, &right })
    {
        CHECK(stream->layout == ImageLayout{ 8, 4, PixelFormat::Gray8, 8 });
        CHECK(stream->calibration.distortion == DistortionModel::None);
        CHECK(stream->calibration.coefficients.empty());
    }

    // The left lens has no distortion and is kept; the right lens, RadTan5, which the engine does not take, is
    // undistorted at the delivered size, with the principal point used as given.
    const CameraCalibration right_expected = widest_undistorted_calibration(
        CameraCalibration{ 101.0, 102.0, 3.25, 1.75, DistortionModel::RadTan5, { -0.2, 0.05, 1e-3, -1e-3, 0.01 }, {} },
        8, 4);
    CHECK(left.calibration.fx == 100.0);
    CHECK(left.calibration.fy == 100.0);
    CHECK(right.calibration.fx == right_expected.fx);
    CHECK(right.calibration.fy == right_expected.fy);
    CHECK(right.calibration.fx != description.right.intrinsics->fx);
    CHECK(left.calibration.cx == 3.5);
    CHECK(left.calibration.cy == 1.5);
    CHECK(right.calibration.cx == 3.25);
    CHECK(right.calibration.cy == 1.75);

    // Body is the left eye's optical frame, so the right eye sits about one baseline along its x axis.
    check_transform(left.calibration.T_body_camera, Transform{});
    check_transform(right.calibration.T_body_camera,
                    Transform{ { 0.075, 0.001, 0.002 }, { std::sqrt(0.5), 0.0, 0.0, std::sqrt(0.5) } });
}

TEST_CASE("A description the camera profile cannot use fails the setup, naming the source and the eye",
          "[unit][pose_provider]")
{
    const SetupRejection rows[] = {
        { [](SourceDescription& d, Script&)
          {
              d.backend.clear();
              d.device_id.clear();
              d.left.frame_rate = 0.0;
          },
          "streams 'fake/left' and 'fake/right': left eye 'fake/left' has no positive nominal rate" },
        { [](SourceDescription& d, Script& s)
          {
              d.left.pixel_format = core::camera::PixelFormat::NV12;
              s.capabilities.pixel_formats.clear();
          },
          "oak device 'fake-device': the engine does not take Stereo host Gray8 images" },
        { [](SourceDescription&, Script& s) { s.capabilities.distortion_models = { DistortionModel::RadTan5 }; },
          "oak device 'fake-device': left eye 'fake/left': the engine does not take None distortion" },
        { [](SourceDescription& d, Script& s)
          {
              d.left.intrinsics->distortion_model = core::camera::DistortionModel::OPENCV;
              d.left.intrinsics->distortion = { -0.2, 0.05, 1e-3, -1e-3, 0.01 };
              s.capabilities.distortion_models = { DistortionModel::Rational8 };
          },
          "oak device 'fake-device': left eye 'fake/left': the engine does not take RadTan5 or None distortion" },
        { [](SourceDescription& d, Script&) { d.left.width = 0; },
          "oak device 'fake-device': left eye 'fake/left' has a zero width or height" },
        { [](SourceDescription& d, Script&) { d.right.height = 0; },
          "oak device 'fake-device': right eye 'fake/right' has a zero width or height" },
        { [](SourceDescription& d, Script&) { d.left.pixel_format = core::camera::PixelFormat::NV12; },
          "oak device 'fake-device': left eye 'fake/left' is not GRAY8, RGBA8 or BGRA8" },
        { [](SourceDescription& d, Script&) { d.left.frame_rate = 0.0; },
          "oak device 'fake-device': left eye 'fake/left' has no positive nominal rate" },
        { [](SourceDescription& d, Script&) { d.right.frame_rate = -30.0; },
          "oak device 'fake-device': right eye 'fake/right' has no positive nominal rate" },
        { [](SourceDescription& d, Script&) { d.right.intrinsics.reset(); },
          "oak device 'fake-device': right eye 'fake/right' has no intrinsics" },
        { [](SourceDescription& d, Script&) { d.left.pose.reset(); },
          "oak device 'fake-device': left eye 'fake/left' has no pose in the rig" },
        { [](SourceDescription& d, Script&) {
             d.right.pose->orientation = { 0.0, 0.0, 0.0, 0.99 };
         },
          "oak device 'fake-device': right eye 'fake/right' has a pose in the rig that is not a rigid transform" },
        { [](SourceDescription& d, Script&)
          {
              d.right.intrinsics->distortion_model = core::camera::DistortionModel::OPENCV;
              d.right.intrinsics->distortion = { std::nan(""), 0.0, 0.0, 0.0, 0.0 };
          },
          "oak device 'fake-device': right eye 'fake/right': source calibration needs one finite coefficient per term "
          "of its distortion model" },
        // A lens the engine takes as delivered is checked too.
        { [](SourceDescription& d, Script& s)
          {
              d.left.intrinsics->distortion_model = core::camera::DistortionModel::OPENCV;
              d.left.intrinsics->distortion = { std::nan(""), 0.0, 0.0, 0.0, 0.0 };
              s.capabilities.distortion_models = { DistortionModel::None, DistortionModel::RadTan5 };
          },
          "oak device 'fake-device': left eye 'fake/left': source calibration needs one finite coefficient per term "
          "of its distortion model" },
        { [](SourceDescription& d, Script&)
          {
              d.right.intrinsics->distortion_model = core::camera::DistortionModel::FISHEYE;
              d.right.intrinsics->distortion = { 0.1, 0.2, 0.3, 0.4 };
          },
          "oak device 'fake-device': right eye 'fake/right' has OpenCV's fisheye lens model, which has no form here" },
        { [](SourceDescription& d, Script&)
          { d.left.intrinsics->distortion_model = core::camera::DistortionModel::UNKNOWN; },
          "oak device 'fake-device': left eye 'fake/left' has a lens model that the camera interface does not name" },
    };
    for (const SetupRejection& row : rows)
    {
        INFO(row.reason);
        auto script = std::make_shared<Script>();
        auto camera = std::make_shared<FakeCameraSource>();
        SourceDescription description = fake_stereo_description();
        row.change(description, *script);
        PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera, description));
        provider.update();
        const ProviderStatus status = provider.status();
        CHECK(status.state == ProviderState::Finished);
        CHECK(status.failed_component == ProviderComponent::Setup);
        CHECK(status.failure_reason == row.reason);
        CHECK(script->calls == Calls{ "stop" });
    }
}

TEST_CASE("An OpenCV lens takes the engine's model for its coefficient count", "[unit][pose_provider]")
{
    const auto [count, model] = GENERATE(table<std::size_t, DistortionModel>({ { 4, DistortionModel::RadTan5 },
                                                                               { 5, DistortionModel::RadTan5 },
                                                                               { 8, DistortionModel::Rational8 },
                                                                               { 12, DistortionModel::ThinPrism12 },
                                                                               { 14, DistortionModel::Tilted14 } }));
    std::vector<double> coefficients(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        coefficients[i] = 0.01 * static_cast<double>(i + 1);
    }
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    SourceDescription description = fake_stereo_description();
    description.right.intrinsics =
        core::camera::Intrinsics{ 6.0, 6.06, 3.25, 1.75, core::camera::DistortionModel::OPENCV, coefficients };
    PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera, description));
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Ready);

    // The applied lens is the widest undistorted one of the engine model, with k3 = 0 appended to four coefficients.
    coefficients.resize(coefficient_count(model), 0.0);
    const CameraCalibration expected =
        widest_undistorted_calibration(CameraCalibration{ 6.0, 6.06, 3.25, 1.75, model, coefficients, {} }, 8, 4);
    const CameraCalibration& applied = script->initialized->streams[1].calibration;
    CHECK(applied.fx == expected.fx);
    CHECK(applied.fy == expected.fy);
}

TEST_CASE("An OpenCV lens with a coefficient count of none of its forms fails the setup", "[unit][pose_provider]")
{
    const std::size_t count = GENERATE(as<std::size_t>{}, 0, 1, 2, 3, 6, 7, 9, 10, 11, 13);
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    SourceDescription description = fake_stereo_description();
    description.right.intrinsics->distortion_model = core::camera::DistortionModel::OPENCV;
    description.right.intrinsics->distortion.assign(count, 0.01);
    PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera, description));
    provider.update();
    const ProviderStatus status = provider.status();
    CHECK(status.state == ProviderState::Finished);
    CHECK(status.failed_component == ProviderComponent::Setup);
    CHECK(status.failure_reason == "oak device 'fake-device': right eye 'fake/right' has " + std::to_string(count) +
                                       " OpenCV distortion coefficients, which have no exact form here");
}

TEST_CASE("A last camera event fails the run only before a finish request", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    script->drains = false;
    auto camera = std::make_shared<FakeCameraSource>();
    PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
    provider.request_start();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);
    // The engine holds an accepted group and has not drained.
    camera->push(fake_frame(1));
    provider.update();
    REQUIRE(script->offered.size() == 1);
    camera->push(fake_frame(2));

    SECTION("the source ends while Running")
    {
        camera->push_end();
        provider.update();
        const ProviderStatus status = provider.status();
        CHECK(status.state == ProviderState::Finished);
        CHECK(status.failed_component == ProviderComponent::CameraInput);
        CHECK(status.failure_reason == "the camera input ended");
        CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "start", "stop" });
        CHECK(script->offered.size() == 2);
    }
    // Frame 2 follows the finish request in these sections, so it is released without being offered.
    SECTION("the input fails after the finish request")
    {
        camera->push(InputFailed{ "transport lost" });
        provider.request_finish();
        check_clean_finish(provider, *script);
        CHECK(script->offered.size() == 1);
    }
    SECTION("the source ends after the finish request")
    {
        camera->push_end();
        provider.request_finish();
        check_clean_finish(provider, *script);
        CHECK(script->offered.size() == 1);
    }
    CHECK(camera->input_destroyed());
    CHECK(camera->frames_released() == camera->frames_delivered());
}

TEST_CASE("update() takes waiting camera events, and the wait timeout follows the state", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    script->drains = false;
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig config;
    config.startup_timeout = kMaxProviderTimeout;
    PoseProvider provider(config, fake_engine(script), std::make_unique<FakeCameraInput>(camera));
    const int fd = provider.wait_fd();
    REQUIRE(fd >= 0);

    provider.update();
    CHECK(provider.status().state == ProviderState::Preparing);
    // Nothing needs polling until the camera input is ready.
    CHECK(provider.wait_timeout() > 1min);

    camera->push(fake_stereo_description());
    for (uint64_t sequence = 60; sequence < 100; ++sequence)
    {
        camera->push(FrameLoss{ sequence, 1 });
    }
    camera->push(fake_frame(1));
    provider.update();
    CHECK(provider.status().state == ProviderState::Ready);
    for (int i = 0; i < 40 && readable(fd); ++i)
    {
        provider.update();
    }
    CHECK_FALSE(readable(fd));
    // The engine has no wake handle, so it is polled long before the startup deadline.
    CHECK(provider.wait_timeout() < 1s);

    camera->push(fake_frame(2));
    provider.update();
    CHECK(provider.status().state == ProviderState::Ready);
    CHECK_FALSE(readable(fd));

    // An update takes a start request while a backlog waits, and leaves the rest of the backlog to later updates.
    for (uint64_t sequence = 100; sequence < 140; ++sequence)
    {
        camera->push(FrameLoss{ sequence, 1 });
    }
    provider.request_start();
    provider.update();
    CHECK(provider.status().state == ProviderState::Running);
    CHECK(readable(fd));
    for (int i = 0; i < 40 && readable(fd); ++i)
    {
        provider.update();
    }
    CHECK_FALSE(readable(fd));

    camera->push(fake_frame(3));
    camera->push(FrameLoss{ 4, 1 });
    camera->push(fake_frame(5));
    provider.update();
    CHECK(provider.status().state == ProviderState::Running);
    CHECK_FALSE(readable(fd));
    CHECK(provider.wait_timeout() < 1s);
    CHECK(camera->frames_delivered() == 4);
    CHECK(camera->frames_released() == 4);

    camera->push(fake_frame(6));
    for (uint64_t sequence = 7; sequence < 47; ++sequence)
    {
        camera->push(FrameLoss{ sequence, 1 });
    }
    provider.request_finish();
    provider.update();
    // Engine input ends only once the backlog, and then the input's end, are taken.
    CHECK(readable(fd));
    CHECK(script->calls.back() == "start");
    for (int i = 0; i < 40 && readable(fd); ++i)
    {
        provider.update();
    }
    CHECK(provider.status().state == ProviderState::Draining);
    CHECK_FALSE(readable(fd));
    CHECK(script->calls.back() == "finish_input");
    CHECK(camera->frames_released() == 5);
    CHECK(provider.wait_timeout() > 0ms);
    CHECK(provider.wait_timeout() < 1s);
}

TEST_CASE("An engine's wait descriptor is waited on in place of the engine poll", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    script->drains = false;
    const core::camera::UniqueFd engine_fd(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK));
    REQUIRE(engine_fd.get() >= 0);
    script->wait_fd = engine_fd.get();
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig config;
    config.startup_timeout = kMaxProviderTimeout;
    config.drain_timeout = 500ms;
    PoseProvider provider(config, fake_engine(script), std::make_unique<FakeCameraInput>(camera));
    provider.update();
    CHECK(provider.status().state == ProviderState::Preparing);
    CHECK(provider.engine_wait_fd() == -1);

    camera->push(fake_stereo_description());
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Ready);
    CHECK(provider.engine_wait_fd() == -1);

    provider.request_start();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);
    CHECK(provider.engine_wait_fd() == engine_fd.get());
    // Only the status heartbeat is timed.
    CHECK(provider.wait_timeout() > 100ms);
    CHECK(provider.wait_timeout() <= 1s);

    provider.request_finish();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Draining);
    CHECK(provider.engine_wait_fd() == engine_fd.get());
    CHECK(provider.wait_timeout() > 100ms);
    CHECK(provider.wait_timeout() <= 500ms);

    script->drains = true;
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Finished);
    CHECK_FALSE(provider.status().failed);
    CHECK(provider.engine_wait_fd() == -1);
}

TEST_CASE("Draining under a camera input with a long backlog ends at the drain timeout", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    script->drains = false;
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig config;
    config.drain_timeout = kShortTimeout;
    PoseProvider provider(config, fake_engine(script), ready_input(camera));
    const int fd = provider.wait_fd();
    provider.request_start();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);
    // Far more events than the updates before the drain deadline take.
    for (uint64_t sequence = 1; sequence <= 5000; ++sequence)
    {
        camera->push(FrameLoss{ sequence, 1 });
    }
    provider.request_finish();
    REQUIRE(update_until_finished(provider));
    CHECK(provider.status().failure_reason.ends_with("within the drain timeout (50 ms)"));
    CHECK(readable(fd));
}

TEST_CASE("Failures after startup keep the first reason and stop the engine once", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    script->throwing = { "stop" };
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig config;
    std::optional<PoseProvider> provider;
    const auto start_provider = [&] { provider.emplace(config, fake_engine(script), ready_input(camera)); };
    std::string reason;

    SECTION("fatal error while Ready")
    {
        start_provider();
        provider->update();
        REQUIRE(provider->status().state == ProviderState::Ready);
        script->fatal_reason = "tracker diverged";
        provider->update();
        CHECK(provider->status().engine_health.fatal_error);
        CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "stop" });
        reason = "tracker diverged";
    }
    SECTION("fatal error while Running")
    {
        start_provider();
        provider->request_start();
        provider->update();
        REQUIRE(provider->status().state == ProviderState::Running);
        script->fatal_reason = "tracker diverged";
        provider->update();
        reason = "tracker diverged";
    }
    SECTION("fatal error while Draining")
    {
        start_provider();
        script->drains = false;
        provider->request_start();
        provider->update();
        provider->request_finish();
        provider->update();
        REQUIRE(provider->status().state == ProviderState::Draining);
        script->fatal_reason = "tracker diverged";
        provider->update();
        reason = "tracker diverged";
    }
    SECTION("fatal error while the camera input drains")
    {
        start_provider();
        provider->request_start();
        provider->update();
        camera->withhold_end(true);
        provider->request_finish();
        provider->update();
        REQUIRE(provider->status().state == ProviderState::Draining);
        script->fatal_reason = "tracker diverged";
        provider->update();
        CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "start", "stop" });
        reason = "tracker diverged";
    }
    SECTION("finish_input() throws")
    {
        start_provider();
        script->throwing.insert("finish_input");
        provider->request_start();
        provider->update();
        provider->request_finish();
        provider->update();
        CHECK(provider->status().failure_reason.starts_with("finish_input:"));
        reason = "finish_input:";
    }
    SECTION("try_get_next_pose() throws")
    {
        start_provider();
        script->throwing.insert("try_get_next_pose");
        provider->request_start();
        provider->update();
        CHECK(provider->status().failure_reason.starts_with("try_get_next_pose:"));
        CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "start", "stop" });
        reason = "try_get_next_pose:";
    }
    SECTION("an estimate for an image group never accepted")
    {
        start_provider();
        provider->request_start();
        provider->update();
        script->estimates = { 7 };
        provider->update();
        reason = "image group 7, which is not an accepted group";
    }
    SECTION("the engine rejects an image group as invalid input")
    {
        start_provider();
        script->admission = EnqueueResult::RejectedInvalidInput;
        provider->request_start();
        provider->update();
        camera->push(fake_frame(1));
        provider->update();
        reason = "rejected image group 1 as invalid input";
    }
    SECTION("the engine rejects an image group as not running")
    {
        start_provider();
        script->admission = EnqueueResult::RejectedNotRunning;
        provider->request_start();
        provider->update();
        camera->push(fake_frame(1));
        provider->update();
        reason = "rejected image group 1 as not running";
    }
    SECTION("the engine returns an unknown admission result")
    {
        start_provider();
        script->admission = static_cast<EnqueueResult>(99);
        provider->request_start();
        provider->update();
        camera->push(fake_frame(1));
        provider->update();
        reason = "rejected image group 1 with an unknown result";
    }
    SECTION("on_image_group() throws")
    {
        start_provider();
        script->throwing.insert("on_image_group");
        provider->request_start();
        provider->update();
        camera->push(fake_frame(1));
        provider->update();
        reason = "on_image_group: on_image_group failed";
    }
    SECTION("not drained within the drain timeout")
    {
        config.drain_timeout = kShortTimeout;
        start_provider();
        script->drains = false;
        provider->request_start();
        provider->update();
        provider->request_finish();
        provider->update();
        CHECK(provider->status().state == ProviderState::Draining);
        CHECK_FALSE(provider->status().failed);
        provider->request_finish();
        CHECK(update_until_finished(*provider));
        CHECK(std::count(script->calls.begin(), script->calls.end(), std::string("finish_input")) == 1);
        reason = "drain timeout";
    }
    SECTION("health() keeps throwing")
    {
        start_provider();
        provider->request_start();
        provider->update();
        script->throwing.insert("health");
        provider->update();
        CHECK(provider->status().failure_reason.starts_with("health:"));
        reason = "health:";
    }

    const auto check_first_failure = [&]
    {
        const ProviderStatus status = provider->status();
        CHECK(status.state == ProviderState::Finished);
        CHECK(status.failed);
        CHECK(status.failed_component == ProviderComponent::Engine);
        CHECK(status.failure_reason.find(reason) != std::string::npos);
        CHECK(status.failure_reason.find("stop:") == std::string::npos);
        CHECK(stop_calls(*script) == 1);
        CHECK(camera->input_destroyed());
    };
    check_first_failure();
    const std::string first_reason = provider->status().failure_reason;
    provider->request_finish();
    provider->update();
    provider->abort();
    check_first_failure();
    CHECK(provider->status().failure_reason == first_reason);
}

TEST_CASE("Draining takes an estimate queued as the engine reports drained", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    script->estimate_when_drained = 1;
    auto camera = std::make_shared<FakeCameraSource>();
    auto output = fake_output(script, camera);
    PoseProvider provider(output_config(), fake_engine(script), ready_input(camera), open_on(output));
    provider.request_start();
    provider.update();
    camera->push(fake_frame(1));
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);
    provider.request_finish();
    provider.update();

    CHECK(provider.finished());
    // A provider that polled before reading input_drained() would finish with the estimate still queued.
    CHECK(script->estimates_taken == 1);
    CHECK(output->poses.size() == 1);
    CHECK_FALSE(provider.status().failed);
}

TEST_CASE("The constructor rejects a null engine, and timeouts and a downscale factor out of range",
          "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    CHECK_THROWS_AS(PoseProvider(ProviderConfig{}, nullptr), std::invalid_argument);

    ProviderConfig config;
    config.startup_timeout = 0ms;
    CHECK_THROWS_AS(PoseProvider(config, fake_engine(script)), std::invalid_argument);

    config = ProviderConfig{};
    config.drain_timeout = -1ms;
    CHECK_THROWS_AS(PoseProvider(config, fake_engine(script)), std::invalid_argument);

    config = ProviderConfig{};
    config.output_collection = std::string(kMaxOutputCollectionBytes + 1, 'c');
    CHECK_THROWS_AS(PoseProvider(config, fake_engine(script)), std::invalid_argument);
    config.output_collection.pop_back();
    CHECK_NOTHROW(PoseProvider(config, fake_engine(script)));

    config = ProviderConfig{};
    config.startup_timeout = kMaxProviderTimeout + 1ms;
    CHECK_THROWS_AS(PoseProvider(config, fake_engine(script)), std::invalid_argument);

    config = ProviderConfig{};
    config.downscale = 0;
    CHECK_THROWS_AS(PoseProvider(config, fake_engine(script)), std::invalid_argument);
    config.downscale = kMaxDownscale + 1;
    CHECK_THROWS_AS(PoseProvider(config, fake_engine(script)), std::invalid_argument);
    config.downscale = kMaxDownscale;
    CHECK_NOTHROW(PoseProvider(config, fake_engine(script)));
}

TEST_CASE("Running prepares each frame into packed storage and offers it with the anchor's times", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    SourceDescription description = fake_stereo_description();
    // Wide enough that its map moves samples by a visible fraction of a pixel at 8x4.
    description.right.intrinsics = core::camera::Intrinsics{
        6.0, 6.06, 3.25, 1.75, core::camera::DistortionModel::OPENCV, { -0.3, 0.05, 1e-3, -1e-3, 0.01 }
    };
    PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera, description));
    provider.request_start();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);
    const std::array<FakeFrame, 2> frames{ padded_frame(1), padded_frame(2) };
    for (const FakeFrame& frame : frames)
    {
        camera->push(frame);
    }
    provider.update();

    // Both leases end in the update that took them, while the engine still holds the prepared storage.
    CHECK(camera->frames_released() == 2);
    REQUIRE(script->offered.size() == 2);
    CHECK(script->offered[0].group_id != 0);
    CHECK(script->offered[1].group_id > script->offered[0].group_id);

    // Each group keeps its own frame's pixels while the engine holds both.
    // The delivered lenses in the engine's form.
    const std::array<CameraCalibration, 2> lenses{
        CameraCalibration{ 100.0, 100.0, 3.5, 1.5, DistortionModel::None, {}, {} },
        CameraCalibration{ 6.0, 6.06, 3.25, 1.75, DistortionModel::RadTan5, { -0.3, 0.05, 1e-3, -1e-3, 0.01 }, {} }
    };
    for (std::size_t g = 0; g < frames.size(); ++g)
    {
        CAPTURE(g);
        const EngineImageGroup& group = script->offered[g];
        const FakeFrame& frame = frames[g];
        CHECK(group.anchor.local_common_clock_ns == *frame.left.local_common_clock_ns);
        CHECK(group.anchor.raw_device_clock_ns == *frame.left.raw_device_clock_ns);
        CHECK(group.fusion_time_ns == *frame.left.local_common_clock_ns);
        CHECK(group.images.size() == 2);
        const std::array<const std::vector<std::byte>*, 2> delivered{ &frame.left_bytes, &frame.right_bytes };
        for (uint32_t i = 0; i < 2; ++i)
        {
            CAPTURE(i);
            const HostImage& image = image_of(group, StreamId{ i });
            CHECK(image.layout == ImageLayout{ 8, 4, PixelFormat::Gray8, 8 });
            CHECK(image.size_bytes == 32);
            const UndistortMap map = make_undistort_map(lenses[i], script->initialized->streams[i].calibration, 8, 4);
            std::vector<std::byte> expected(32);
            remap_gray8(map, delivered[i]->data(), kPaddedStride, expected.data());
            CHECK(levels(image.data, 32) == levels(expected.data(), 32));
        }
    }
    // The right lens has distortion, so its prepared pixels are not a copy of the delivered ones.
    CHECK(levels(image_of(script->offered[0], StreamId{ 1 }).data, 8) != levels(frames[0].right_bytes.data(), 8));
}

TEST_CASE("A stream whose distortion model the engine takes keeps its lens and is copied", "[unit][pose_provider]")
{
    TempDirectory directory;
    auto script = std::make_shared<Script>();
    // The right lens's model is listed, but not last.
    script->capabilities.distortion_models = { DistortionModel::None, DistortionModel::Rational8,
                                               DistortionModel::ThinPrism12 };
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig config;
    config.episode_dir = directory.path();
    SourceDescription description = fake_stereo_description();
    const std::vector<double> rational{ -0.3, 0.05, 1e-3, -1e-3, 0.01, 0, 0, 0 };
    description.right.intrinsics =
        core::camera::Intrinsics{ 6.0, 6.06, 3.25, 1.75, core::camera::DistortionModel::OPENCV, rational };
    // Exactly representable as Rational8, but its fourteen coefficients make it Tilted14.
    std::vector<double> tilted = rational;
    tilted.resize(14, 0.0);
    description.left.intrinsics =
        core::camera::Intrinsics{ 6.0, 6.06, 3.25, 1.75, core::camera::DistortionModel::OPENCV, tilted };
    PoseProvider provider(config, fake_engine(script), ready_input(camera, description));
    provider.request_start();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);

    const CameraCalibration& left = script->initialized->streams[0].calibration;
    const CameraCalibration& right = script->initialized->streams[1].calibration;
    CHECK(right.fx == 6.0);
    CHECK(right.fy == 6.06);
    CHECK(right.cx == 3.25);
    CHECK(right.cy == 1.75);
    CHECK(right.distortion == DistortionModel::Rational8);
    CHECK(right.coefficients == rational);
    CHECK(left.distortion == DistortionModel::None);
    CHECK(left.fx != 6.0);

    const FakeFrame frame = padded_frame(1);
    camera->push(frame);
    provider.update();
    REQUIRE(script->offered.size() == 1);
    const std::array<const std::vector<std::byte>*, 2> delivered{ &frame.left_bytes, &frame.right_bytes };
    std::array<std::vector<int>, 2> packed;
    for (uint32_t i = 0; i < 2; ++i)
    {
        for (uint32_t y = 0; y < 4; ++y)
        {
            const std::vector<int> row = levels(delivered[i]->data() + y * kPaddedStride, 8);
            packed[i].insert(packed[i].end(), row.begin(), row.end());
        }
    }
    CHECK(levels(image_of(script->offered[0], StreamId{ 1 }).data, 32) == packed[1]);
    CHECK(levels(image_of(script->offered[0], StreamId{ 0 }).data, 32) != packed[0]);

    provider.request_finish();
    provider.update();
    REQUIRE(provider.finished());
    const std::vector<RunLogRecord> records = read_run_log(directory.path());
    REQUIRE_FALSE(records.empty());
    CHECK_THAT(records[0].json, Catch::Matchers::ContainsSubstring("\"preparation\":\"Undistort\""));
    CHECK_THAT(records[0].json, Catch::Matchers::ContainsSubstring(
                                    "\"preparation\":\"Copy\",\"undistortion_factor\":1,\"field_of_view_deg\":null"));
}

TEST_CASE("RGBA8 and BGRA8 streams reach the engine as integer BT.601 luma", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    SourceDescription description = fake_stereo_description();
    description.left.pixel_format = core::camera::PixelFormat::RGBA8;
    description.right.pixel_format = core::camera::PixelFormat::BGRA8;
    PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera, description));
    provider.request_start();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);
    camera->push(color_frame(1, PixelFormat::RGBA8, PixelFormat::BGRA8));
    provider.update();
    REQUIRE(script->offered.size() == 1);

    // (77 R + 150 G + 29 B + 128) >> 8 of each pixel of color_bytes(), in each eye's channel order.
    const std::array<std::vector<int>, 2> rows{ std::vector<int>{ 77, 149, 29, 255, 0, 128, 1, 18 },
                                                std::vector<int>{ 29, 149, 77, 255, 0, 128, 1, 22 } };
    for (uint32_t i = 0; i < 2; ++i)
    {
        CAPTURE(i);
        const HostImage& image = image_of(script->offered[0], StreamId{ i });
        CHECK(image.layout == ImageLayout{ 8, 4, PixelFormat::Gray8, 8 });
        CHECK(levels(image.data, 32) == repeated(rows[i], 4));
    }

    FakeFrame short_plane = color_frame(2, PixelFormat::RGBA8, PixelFormat::BGRA8);
    short_plane.left_bytes.pop_back();
    camera->push(std::move(short_plane));
    provider.update();
    CHECK(provider.status().failed_component == ProviderComponent::InputPreparation);
    CHECK(provider.status().failure_reason == "left eye 'fake/left': frame has 139 readable bytes; its layout needs 140");
}

TEST_CASE(
    "Downscaling averages each K x K block, rounded half up, and drops the columns and rows "
    "past the last whole block",
    "[unit][pose_provider]")
{
    const BoxAverageCase cases[] = {
        { 2,
          { 5, 3, PixelFormat::Gray8, 6 },
          {
              { 0, 1, 2, 3, 255, 255 },
              { 4, 5, 9, 9, 255, 255 },
              { 255, 255, 255, 255, 255, 255 },
          },
          { 3, 6 },
          { 50.0, 50.0, 1.5, 0.5 } },
        { 3,
          { 7, 4, PixelFormat::Gray8, 8 },
          {
              { 0, 0, 0, 9, 9, 9, 255, 255 },
              { 0, 0, 0, 9, 9, 9, 255, 255 },
              { 0, 0, 5, 9, 9, 13, 255, 255 },
              { 255, 255, 255, 255, 255, 255, 255, 255 },
          },
          { 1, 9 },
          { 100.0 / 3, 100.0 / 3, 5.0 / 6, 1.0 / 6 } },
        { 4,
          { 9, 5, PixelFormat::Gray8, 10 },
          {
              { 8, 0, 0, 0, 9, 9, 9, 9, 255, 255 },
              { 0, 0, 0, 0, 9, 9, 9, 9, 255, 255 },
              { 0, 0, 0, 0, 9, 9, 9, 9, 255, 255 },
              { 0, 0, 0, 0, 9, 9, 9, 16, 255, 255 },
              { 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
          },
          { 1, 9 },
          { 25.0, 25.0, 0.5, 0.0 } },
    };
    for (const BoxAverageCase& c : cases)
    {
        CAPTURE(c.factor);
        auto script = std::make_shared<Script>();
        auto camera = std::make_shared<FakeCameraSource>();
        SourceDescription description = fake_stereo_description();
        for (core::camera::StreamDescription* eye : { &description.left, &description.right })
        {
            eye->width = c.layout.width;
            eye->height = c.layout.height;
        }
        ProviderConfig config;
        config.downscale = c.factor;
        PoseProvider provider(config, fake_engine(script), ready_input(camera, description));
        provider.request_start();
        provider.update();
        REQUIRE(provider.status().state == ProviderState::Running);
        std::vector<int> delivered;
        for (const std::vector<int>& row : c.rows)
        {
            delivered.insert(delivered.end(), row.begin(), row.end());
        }
        FakeFrame frame = fake_frame(1);
        frame.left.layout = c.layout;
        frame.right.layout = c.layout;
        frame.left_bytes = bytes_of(delivered);
        frame.right_bytes = frame.left_bytes;
        camera->push(frame);
        provider.update();
        REQUIRE(script->offered.size() == 1);

        for (uint32_t i = 0; i < 2; ++i)
        {
            CAPTURE(i);
            const HostImage& image = image_of(script->offered[0], StreamId{ i });
            CHECK(image.layout == ImageLayout{ 2, 1, PixelFormat::Gray8, 2 });
            CHECK(levels(image.data, image.size_bytes) == c.averaged);
        }
        const CameraCalibration& left = script->initialized->streams[0].calibration;
        CHECK_THAT(left.fx, WithinAbs(c.lens[0], 1e-12));
        CHECK_THAT(left.fy, WithinAbs(c.lens[1], 1e-12));
        CHECK_THAT(left.cx, WithinAbs(c.lens[2], 1e-12));
        CHECK_THAT(left.cy, WithinAbs(c.lens[3], 1e-12));
    }
}

TEST_CASE("Wide images reach the engine as the per-pixel luma and box-average formulas give", "[unit][pose_provider]")
{
    // Wide enough for whole vector iterations, with a remainder at every factor; the row padding holds noise too.
    constexpr uint32_t kWidth = 263;
    constexpr uint32_t kHeight = 13;
    constexpr uint32_t kPaddingBytes = 12;
    static_assert(kMaxDownscale == 4, "a new downscale factor needs a case here");
    const uint32_t factor = GENERATE(as<uint32_t>{}, 1, 2, 3, 4);
    const bool color = GENERATE(true, false);
    CAPTURE(factor, color);
    const std::array<PixelFormat, 2> formats = color ? std::array{ PixelFormat::RGBA8, PixelFormat::BGRA8 } :
                                                       std::array{ PixelFormat::Gray8, PixelFormat::Gray8 };
    const std::array<core::camera::PixelFormat, 2> described =
        color ? std::array{ core::camera::PixelFormat::RGBA8, core::camera::PixelFormat::BGRA8 } :
                std::array{ core::camera::PixelFormat::GRAY8, core::camera::PixelFormat::GRAY8 };
    const uint32_t pixel_bytes = color ? 4 : 1;

    SourceDescription description = fake_stereo_description();
    FakeFrame frame = fake_frame(1);
    const std::array<core::camera::StreamDescription*, 2> eyes{ &description.left, &description.right };
    const std::array<StreamImage*, 2> images{ &frame.left, &frame.right };
    const std::array<std::vector<std::byte>*, 2> planes{ &frame.left_bytes, &frame.right_bytes };
    for (uint32_t i = 0; i < 2; ++i)
    {
        eyes[i]->width = kWidth;
        eyes[i]->height = kHeight;
        eyes[i]->pixel_format = described[i];
        images[i]->layout = ImageLayout{ kWidth, kHeight, formats[i], kWidth * pixel_bytes + kPaddingBytes };
        *planes[i] =
            noise_bytes(std::size_t{ images[i]->layout.stride_bytes } * (kHeight - 1) + kWidth * pixel_bytes, i + 1);
    }
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig config;
    config.downscale = factor;
    PoseProvider provider(config, fake_engine(script), ready_input(camera, description));
    provider.request_start();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);
    camera->push(frame);
    provider.update();
    REQUIRE(script->offered.size() == 1);

    for (uint32_t i = 0; i < 2; ++i)
    {
        CAPTURE(i);
        const HostImage& image = image_of(script->offered[0], StreamId{ i });
        CHECK(image.layout == ImageLayout{ kWidth / factor, kHeight / factor, PixelFormat::Gray8, kWidth / factor });
        CHECK(levels(image.data, image.size_bytes) == scalar_prepared(images[i]->layout, *planes[i], factor));
    }
}

TEST_CASE("Downscaling scales each lens to the prepared size, and an undistorted stream is remapped there",
          "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    SourceDescription description = fake_stereo_description();
    const std::vector<double> coefficients{ -0.3, 0.05, 1e-3, -1e-3, 0.01 };
    description.right.intrinsics =
        core::camera::Intrinsics{ 6.0, 6.06, 3.25, 1.75, core::camera::DistortionModel::OPENCV, coefficients };
    ProviderConfig config;
    config.downscale = 2;
    PoseProvider provider(config, fake_engine(script), ready_input(camera, description));
    provider.request_start();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);
    camera->push(padded_frame(1));
    provider.update();
    REQUIRE(script->offered.size() == 1);

    // The right lens at 4x2, its distortion kept. The engine does not take RadTan5, so it is undistorted at that size.
    const CameraCalibration scaled{ 3.0, 3.03, 1.375, 0.625, DistortionModel::RadTan5, coefficients, {} };
    const CameraCalibration expected = widest_undistorted_calibration(scaled, 4, 2);
    const CameraCalibration& right = script->initialized->streams[1].calibration;
    CHECK(right.fx == expected.fx);
    CHECK(right.fy == expected.fy);
    CHECK(right.cx == 1.375);
    CHECK(right.cy == 0.625);

    // The 2x2 means of padded_frame(1)'s ramps; the right one's then remapped.
    const HostImage& left_image = image_of(script->offered[0], StreamId{ 0 });
    CHECK(left_image.layout == ImageLayout{ 4, 2, PixelFormat::Gray8, 4 });
    CHECK(levels(left_image.data, 8) == std::vector<int>{ 26, 44, 62, 80, 66, 84, 102, 120 });
    const std::vector<std::byte> averaged = bytes_of({ 116, 134, 152, 170, 156, 174, 192, 210 });
    std::vector<std::byte> remapped(8);
    remap_gray8(make_undistort_map(scaled, expected, 4, 2), averaged.data(), 4, remapped.data());
    const HostImage& right_image = image_of(script->offered[0], StreamId{ 1 });
    CHECK(right_image.layout == ImageLayout{ 4, 2, PixelFormat::Gray8, 4 });
    CHECK(levels(right_image.data, 8) == levels(remapped.data(), 8));
    CHECK(levels(right_image.data, 8) != levels(averaged.data(), 8));
}

TEST_CASE(
    "A stream on a GPU with a rolling or an unstated shutter and no stated capture moment is accepted, converted to "
    "gray, then downscaled, and the run log records it as stated and staged to host memory",
    "[unit][pose_provider]")
{
    // As a ZED Mini states its streams by default, or a camera that does not say its shutter.
    const auto [shutter, spelling] = GENERATE(table<core::camera::Shutter, std::string>(
        { { core::camera::Shutter::ROLLING, "ROLLING" }, { core::camera::Shutter::UNKNOWN, "UNKNOWN" } }));
    TempDirectory directory;
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    SourceDescription description = fake_stereo_description();
    for (core::camera::StreamDescription* eye : { &description.left, &description.right })
    {
        eye->pixel_format = core::camera::PixelFormat::BGRA8;
        eye->memory = core::camera::MemoryKind::CUDA;
        eye->shutter = shutter;
        eye->capture_moment = core::camera::CaptureMoment::UNKNOWN;
    }
    ProviderConfig config;
    config.downscale = 2;
    config.episode_dir = directory.path();
    PoseProvider provider(config, fake_engine(script), ready_input(camera, description));
    provider.request_start();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);
    camera->push(color_frame(1, PixelFormat::BGRA8, PixelFormat::BGRA8));
    provider.update();
    REQUIRE(script->offered.size() == 1);

    // The 2x2 means of the gray row { 29, 149, 77, 255, 0, 128, 1, 22 }.
    for (uint32_t i = 0; i < 2; ++i)
    {
        CAPTURE(i);
        const HostImage& image = image_of(script->offered[0], StreamId{ i });
        CHECK(image.layout == ImageLayout{ 4, 2, PixelFormat::Gray8, 4 });
        CHECK(levels(image.data, 8) == std::vector<int>{ 89, 166, 64, 12, 89, 166, 64, 12 });
    }

    provider.request_finish();
    REQUIRE(update_until_finished(provider));
    CHECK_FALSE(provider.status().failed);
    const std::vector<RunLogRecord> records = read_run_log(directory.path());
    REQUIRE_FALSE(records.empty());
    for (const std::string id : { "fake/left", "fake/right" })
    {
        CHECK_THAT(records[0].json,
                   Catch::Matchers::ContainsSubstring("{\"id\":\"" + id +
                                                      "\",\"width\":8,\"height\":4,\"pixel_format\":\"BGRA8\","
                                                      "\"memory\":\"CUDA\",\"frame_rate\":30,\"shutter\":\"" +
                                                      spelling + "\",\"capture_moment\":\"UNKNOWN\""));
    }
    // A copied stream's factor is 1 at any downscale: its applied lens is the delivered one scaled.
    CHECK_THAT(
        records[0].json, Catch::Matchers::ContainsSubstring("\"staged_to_host\":true,\"conversion\":\"Bt601Luma\","
                                                            "\"preparation\":\"Copy\",\"undistortion_factor\":1,"));
    CHECK_THAT(records[0].json, Catch::Matchers::ContainsSubstring("\"prepared_image_groups\":8,\"downscale\":2"));
}

TEST_CASE("Only the left stream's times are checked", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
    provider.request_start();
    provider.update();
    // The first frame's device time is 0. The right stream's times go back, then are absent and negative.
    std::array<FakeFrame, 3> frames{ fake_frame(0), fake_frame(1), fake_frame(2) };
    frames[1].right.local_common_clock_ns = 5;
    frames[1].right.raw_device_clock_ns = 5;
    frames[2].right.local_common_clock_ns.reset();
    frames[2].right.raw_device_clock_ns = -1;
    for (const FakeFrame& frame : frames)
    {
        camera->push(frame);
    }
    provider.update();

    CHECK_FALSE(provider.status().failed);
    REQUIRE(script->offered.size() == 3);
    for (std::size_t i = 0; i < frames.size(); ++i)
    {
        CHECK(script->offered[i].anchor.local_common_clock_ns == *frames[i].left.local_common_clock_ns);
        CHECK(script->offered[i].anchor.raw_device_clock_ns == *frames[i].left.raw_device_clock_ns);
    }
}

TEST_CASE("A hold keeps its prepared storage after the provider is destroyed", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    std::optional<HostImage> kept;
    std::vector<int> prepared;
    {
        PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider.request_start();
        provider.update();
        camera->push(fake_frame(1));
        provider.update();
        REQUIRE(script->offered.size() == 1);
        kept = std::get<HostImage>(script->offered[0].images[0].storage);
        prepared = levels(kept->data, kept->size_bytes);
    }
    // A hold that does not own its storage reads freed memory here.
    CHECK(levels(kept->data, kept->size_bytes) == prepared);
    kept.reset();
}

TEST_CASE("A frame that cannot be prepared fails the run with InputPreparation, naming the stream",
          "[unit][pose_provider]")
{
    const FrameRejection rows[] = {
        { [](FakeCameraSource&, FakeFrame& f) { f.left.layout.format = PixelFormat::RGBA8; },
          "left eye 'fake/left': frame is not Gray8" },
        { [](FakeCameraSource&, FakeFrame& f) { f.left.layout.width = 4; },
          "left eye 'fake/left': frame is 4x4 with stride 8, not 8x4 with stride at least 8" },
        { [](FakeCameraSource&, FakeFrame& f) { f.right.layout.height = 3; },
          "right eye 'fake/right': frame is 8x3 with stride 8, not 8x4 with stride at least 8" },
        { [](FakeCameraSource&, FakeFrame& f) { f.left.layout.stride_bytes = 7; },
          "left eye 'fake/left': frame is 8x4 with stride 7, not 8x4 with stride at least 8" },
        { [](FakeCameraSource&, FakeFrame& f) { f.right_bytes.resize(31); },
          "right eye 'fake/right': frame has 31 readable bytes; its layout needs 32" },
        { [](FakeCameraSource&, FakeFrame& f)
          {
              f = padded_frame(2);
              f.left_bytes.pop_back();
          },
          "left eye 'fake/left': frame has 40 readable bytes; its layout needs 41" },
        { [](FakeCameraSource&, FakeFrame& f) { f.left.local_common_clock_ns.reset(); },
          "left eye 'fake/left': frame lacks a common-clock or device-clock time" },
        { [](FakeCameraSource&, FakeFrame& f) { f.left.raw_device_clock_ns.reset(); },
          "left eye 'fake/left': frame lacks a common-clock or device-clock time" },
        { [](FakeCameraSource&, FakeFrame& f) { f.left.raw_device_clock_ns = -1; },
          "left eye 'fake/left': device-clock time -1 ns is negative" },
        { [](FakeCameraSource&, FakeFrame& f) { f.left.local_common_clock_ns = 1'033'333'333; },
          "left eye 'fake/left': frame times (common 1033333333 ns, device 66666666 ns) do not both follow the "
          "previous frame's (1033333333 ns, 33333333 ns)" },
        { [](FakeCameraSource&, FakeFrame& f) { f.left.raw_device_clock_ns = 33'333'333; },
          "left eye 'fake/left': frame times (common 1066666666 ns, device 33333333 ns) do not both follow the "
          "previous frame's (1033333333 ns, 33333333 ns)" },
        { [](FakeCameraSource& c, FakeFrame& f)
          {
              c.push(fake_frame(2));
              f.sequence = 3;
          },
          "left eye 'fake/left': frame times (common 1066666666 ns, device 66666666 ns) do not both follow the "
          "previous frame's (1066666666 ns, 66666666 ns)",
          2 },
        { [](FakeCameraSource&, FakeFrame& f) { f.sequence = 1; },
          "frame at capture number 1 does not follow the previous capture: expected 2 or later" },
        { [](FakeCameraSource&, FakeFrame& f) { f.sequence = 0; },
          "frame at capture number 0 does not follow the previous capture: expected 2 or later" },
        { [](FakeCameraSource& c, FakeFrame&) {
             c.push(FrameLoss{ 1, 2 });
         },
          "loss report at capture number 1 does not follow the previous capture: expected 2 or later" },
    };
    for (const FrameRejection& row : rows)
    {
        INFO(row.reason);
        auto script = std::make_shared<Script>();
        auto camera = std::make_shared<FakeCameraSource>();
        PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
        provider.request_start();
        provider.update();
        camera->push(fake_frame(1));
        FakeFrame second = fake_frame(2);
        row.change(*camera, second);
        camera->push(std::move(second));
        provider.update();
        const ProviderStatus status = provider.status();
        CHECK(status.state == ProviderState::Finished);
        CHECK(status.failed_component == ProviderComponent::InputPreparation);
        CHECK(status.failure_reason == row.reason);
        CHECK(script->offered.size() == row.offered);
        CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "start", "stop" });
        CHECK(camera->frames_released() == camera->frames_delivered());
    }
}

TEST_CASE("Lost captures count from the first frame taken while Running, reported or not", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
    // Before admission opens.
    camera->push(FrameLoss{ 1, 2 });
    camera->push(fake_frame(3));
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Ready);
    provider.request_start();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);

    // Skipped while the engine was initializing, so reported before the first frame taken while Running.
    camera->push(FrameLoss{ 4, 5 });
    camera->push(fake_frame(9));
    camera->push(FrameLoss{ 11, 1 }); // 10 is lost without a report.
    camera->push(fake_frame(12));
    camera->push(fake_frame(14)); // 13 is lost without a report.
    camera->push(FrameLoss{ 15, 1 });
    provider.update();
    CHECK(provider.status().state == ProviderState::Running);
    CHECK(provider.status().frames_lost == 4);
    CHECK(script->offered.size() == 3);

    // After the finish request, neither a loss nor a gap counts.
    camera->push(FrameLoss{ 16, 3 });
    camera->push(fake_frame(20));
    provider.request_finish();
    provider.update();
    const ProviderStatus status = provider.status();
    CHECK(status.state == ProviderState::Finished);
    CHECK_FALSE(status.failed);
    CHECK(status.frames_lost == 4);
    CHECK(script->offered.size() == 3);
}

TEST_CASE("Full prepared storage drops whole frames until the engine releases a group", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
    const std::size_t capacity = provider.status().prepared_image_groups;
    REQUIRE(capacity > 0);
    provider.request_start();
    provider.update();
    uint64_t sequence = 0;

    // A group the engine drops returns its storage when the call returns.
    script->admission = EnqueueResult::DroppedBackpressure;
    for (std::size_t i = 0; i <= capacity; ++i)
    {
        camera->push(fake_frame(++sequence));
    }
    provider.update();
    CHECK(script->offered.size() == capacity + 1);
    CHECK(provider.status().frames_dropped == 0);

    // The scripted engine holds accepted storage until it is released.
    script->admission = EnqueueResult::Accepted;
    for (std::size_t i = 0; i <= capacity; ++i)
    {
        camera->push(fake_frame(++sequence));
    }
    provider.update();
    CHECK(script->offered.size() == 2 * capacity + 1);
    CHECK(provider.status().frames_dropped == 1);
    std::set<const std::byte*> held;
    for (std::size_t i = capacity + 1; i < script->offered.size(); ++i)
    {
        for (const EngineImage& image : script->offered[i].images)
        {
            held.insert(std::get<HostImage>(image.storage).data);
        }
    }
    CHECK(held.size() == 2 * capacity);

    release(script->offered[capacity + 1]);
    camera->push(fake_frame(++sequence));
    provider.update();
    CHECK(script->offered.size() == 2 * capacity + 2);
    CHECK(provider.status().frames_dropped == 1);
    CHECK(provider.status().frames_lost == 0);
    CHECK_FALSE(provider.status().failed);
    CHECK(camera->frames_released() == camera->frames_delivered());
}

TEST_CASE("Estimates follow accepted-group order, at most one per accepted group", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    auto output = fake_output(script, camera);
    PoseProvider provider(output_config(), fake_engine(script), ready_input(camera), open_on(output));
    provider.request_start();
    provider.update();
    // The first and last groups are accepted; the engine drops the middle one.
    for (const EnqueueResult admission :
         { EnqueueResult::Accepted, EnqueueResult::DroppedBackpressure, EnqueueResult::Accepted })
    {
        script->admission = admission;
        camera->push(fake_frame(script->offered.size() + 1));
        provider.update();
    }
    REQUIRE(script->offered.size() == 3);
    const uint64_t first = script->offered[0].group_id;
    const uint64_t dropped = script->offered[1].group_id;
    const uint64_t last = script->offered[2].group_id;
    std::optional<uint64_t> breaks; // The group whose estimate breaks the order.
    std::size_t published = 1; // Estimates published before any break.

    SECTION("an estimate for each accepted group")
    {
        script->estimates = { first, last };
        published = 2;
    }
    SECTION("an accepted group without an estimate")
    {
        script->estimates = { last };
    }
    SECTION("the dropped group")
    {
        script->estimates = { dropped };
        breaks = dropped;
        published = 0;
    }
    SECTION("a repeated group")
    {
        script->estimates = { first, first };
        breaks = first;
    }
    SECTION("an earlier group after a later one")
    {
        script->estimates = { last, first };
        breaks = first;
    }
    provider.update();

    const ProviderStatus status = provider.status();
    CHECK(script->estimates.empty());
    CHECK(output->poses.size() == published);
    CHECK(status.failed == breaks.has_value());
    if (breaks)
    {
        CHECK(status.failed_component == ProviderComponent::Engine);
        CHECK(status.failure_reason == "estimate for image group " + std::to_string(*breaks) +
                                           ", which is not an accepted group awaiting its estimate");
    }
}

TEST_CASE("Draining admits nothing after the finish request and ends engine input after the camera input's end",
          "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    PoseProvider provider(ProviderConfig{}, fake_engine(script), ready_input(camera));
    provider.request_start();
    provider.update();
    camera->push(fake_frame(1));
    provider.update();
    REQUIRE(script->offered.size() == 1);
    camera->withhold_end(true);
    camera->push(fake_frame(2));
    provider.request_finish();
    provider.update();

    CHECK(provider.status().state == ProviderState::Draining);
    CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "start" });
    CHECK(script->offered.size() == 1);
    CHECK(camera->frames_released() == 2);
    // Estimates are still taken while the camera input drains.
    script->estimates = { script->offered[0].group_id };
    provider.update();
    CHECK(script->estimates_taken == 1);
    CHECK(provider.status().state == ProviderState::Draining);
    CHECK_FALSE(provider.status().failed);

    camera->withhold_end(false);
    provider.update();
    CHECK(provider.finished());
    CHECK_FALSE(provider.status().failed);
    CHECK(script->calls ==
          Calls{ "validate_configuration", "initialize", "resolved_settings", "start", "finish_input", "stop" });
    CHECK(camera->detach_calls() == 1);
}

TEST_CASE("A camera input that does not end within the drain timeout fails the run", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig config;
    config.drain_timeout = kShortTimeout;
    PoseProvider provider(config, fake_engine(script), ready_input(camera));
    provider.request_start();
    provider.update();
    camera->withhold_end(true);
    provider.request_finish();
    CHECK(update_until_finished(provider));

    const ProviderStatus status = provider.status();
    CHECK(status.failed_component == ProviderComponent::CameraInput);
    CHECK(status.failure_reason == "the camera input did not end within the drain timeout (50 ms)");
    CHECK(script->calls == Calls{ "validate_configuration", "initialize", "resolved_settings", "start", "stop" });
}

TEST_CASE("Each estimate is published with its anchor's times, valid only while tracking", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    auto output = fake_output(script, camera);
    PoseProvider provider(output_config(), fake_engine(script), ready_input(camera), open_on(output));
    provider.request_start();
    provider.update();
    for (uint64_t sequence = 1; sequence <= 3; ++sequence)
    {
        camera->push(fake_frame(sequence));
        provider.update();
    }
    REQUIRE(script->offered.size() == 3);
    CHECK_FALSE(provider.status().latest_tracking_state.has_value());

    // A rotation whose components all differ, so that any reordering of x, y, z, w shows.
    script->pose = Transform{ { 1.5, -2.0, 0.25 }, { 0.1, 0.3, 0.5, std::sqrt(1.0 - 0.35) } };
    const std::array<TrackingState, 3> states{ TrackingState::Initializing, TrackingState::Tracking, TrackingState::Lost };
    int64_t before_last = 0;
    for (std::size_t i = 0; i < states.size(); ++i)
    {
        script->tracking_state = states[i];
        script->estimates = { script->offered[i].group_id };
        before_last = now_ns();
        provider.update();
    }
    const int64_t after_last = now_ns();

    REQUIRE(output->poses.size() == 3);
    for (std::size_t i = 0; i < states.size(); ++i)
    {
        const PublishedPose& sample = output->poses[i];
        const bool tracking = states[i] == TrackingState::Tracking;
        CHECK(sample.valid == tracking);
        CHECK(sample.times.local_common_clock_ns == script->offered[i].anchor.local_common_clock_ns);
        CHECK(sample.times.raw_device_clock_ns == script->offered[i].anchor.raw_device_clock_ns);
        const Transform expected = tracking ? script->pose : Transform{};
        for (std::size_t k = 0; k < 3; ++k)
        {
            CHECK(sample.position[k] == static_cast<float>(expected.translation_m[k]));
        }
        for (std::size_t k = 0; k < 4; ++k)
        {
            CHECK(sample.orientation[k] == static_cast<float>(expected.rotation_xyzw[k]));
        }
    }
    const ProviderStatus status = provider.status();
    CHECK_FALSE(status.failed);
    CHECK(status.latest_tracking_state == TrackingState::Lost);
    CHECK(status.last_valid_measurement_time_ns == script->offered[1].anchor.local_common_clock_ns);
    REQUIRE(status.last_publication_time_ns.has_value());
    CHECK(*status.last_publication_time_ns >= before_last);
    CHECK(*status.last_publication_time_ns <= after_last);
}

TEST_CASE("The output opens around the engine's initialization and closes after the camera input's release",
          "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    auto output = fake_output(script, camera);
    ProviderConfig config = output_config();
    Calls calls{ "open pose_root/device_status",
                 "validate_configuration",
                 "initialize",
                 "resolved_settings",
                 "open pose/run",
                 "start",
                 "finish_input",
                 "stop",
                 "close pose/run",
                 "close pose_root/device_status" };
    bool aborts = false;

    SECTION("with a plugin root ID, the device status opens first and closes last")
    {
    }
    SECTION("an abort closes both")
    {
        aborts = true;
        calls = { "open pose_root/device_status",
                  "validate_configuration",
                  "initialize",
                  "resolved_settings",
                  "open pose/run",
                  "start",
                  "stop",
                  "close pose/run",
                  "close pose_root/device_status" };
    }
    SECTION("without a plugin root ID, no device status")
    {
        config.plugin_root_id.clear();
        calls = { "validate_configuration", "initialize", "resolved_settings", "open pose/run", "start",
                  "finish_input",           "stop",       "close pose/run" };
    }
    SECTION("without an output collection, nothing opens")
    {
        config.output_collection.clear();
        calls = { "validate_configuration", "initialize", "resolved_settings", "start", "finish_input", "stop" };
    }
    PoseProvider provider(config, fake_engine(script), ready_input(camera), open_on(output));
    provider.request_start();
    provider.update();
    camera->push(fake_frame(1));
    provider.update();
    script->tracking_state = TrackingState::Tracking;
    script->estimates = { script->offered.at(0).group_id };
    provider.update();
    if (aborts)
    {
        provider.abort();
    }
    else
    {
        provider.request_finish();
        CHECK(update_until_finished(provider));
    }

    const bool publishes = !config.output_collection.empty();
    CHECK(provider.finished());
    CHECK(provider.status().failed == aborts);
    CHECK(script->calls == calls);
    CHECK(output->poses.size() == (publishes ? 1u : 0u));
    CHECK(provider.status().latest_tracking_state.has_value() == publishes);
}

TEST_CASE("An output that cannot open or publish fails the run with Output; the device status never does",
          "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    auto output = fake_output(script, camera);
    std::string reason;
    Calls calls{ "open pose_root/device_status",
                 "validate_configuration",
                 "initialize",
                 "resolved_settings",
                 "open pose/run",
                 "start",
                 "finish_input",
                 "stop",
                 "close pose/run",
                 "close pose_root/device_status" };
    int taken = 2; // Estimates taken from the engine.
    bool reports_failure = true; // The final device status names the failure.

    SECTION("the plugin session cannot open")
    {
        output->failing_session = true;
        reason = "the plugin session or the device status could not open: cannot open the plugin session";
        calls = { "stop" };
        taken = 0;
        reports_failure = false;
    }
    SECTION("the plugin session factory returns no session")
    {
        output->null_session = true;
        reason = "the plugin session or the device status could not open: the plugin session factory returned no session";
        calls = { "stop" };
        taken = 0;
        reports_failure = false;
    }
    SECTION("the device status cannot open")
    {
        output->failing_open = { kStatusCollection };
        reason = "the plugin session or the device status could not open: cannot open pose_root/device_status";
        calls = { "stop" };
        taken = 0;
        reports_failure = false;
    }
    SECTION("the pose collection cannot open")
    {
        output->failing_open = { kPoseCollection };
        reason = "output collection 'pose/run' could not open: cannot open pose/run";
        calls = { "open pose_root/device_status", "validate_configuration", "initialize", "resolved_settings", "stop",
                  "close pose_root/device_status" };
        taken = 0;
    }
    SECTION("an estimate cannot be published")
    {
        output->failing_push = { kPoseCollection };
        reason = "estimate for image group 1 not published: cannot push to pose/run";
        calls = { "open pose_root/device_status",
                  "validate_configuration",
                  "initialize",
                  "resolved_settings",
                  "open pose/run",
                  "start",
                  "stop",
                  "close pose/run",
                  "close pose_root/device_status" };
        taken = 1;
    }
    SECTION("the device status cannot be published")
    {
        output->failing_push = { kStatusCollection };
        // Dropping the status publisher closes its collection at once.
        calls = { "open pose_root/device_status",
                  "validate_configuration",
                  "initialize",
                  "resolved_settings",
                  "open pose/run",
                  "start",
                  "close pose_root/device_status before the camera input's release",
                  "finish_input",
                  "stop",
                  "close pose/run" };
    }
    PoseProvider provider(output_config(), fake_engine(script), ready_input(camera), open_on(output));
    provider.request_start();
    provider.update();
    camera->push(fake_frame(1));
    camera->push(fake_frame(2));
    provider.update();
    script->tracking_state = TrackingState::Tracking;
    script->estimates = { 1, 2 };
    provider.update();
    provider.request_finish();
    CHECK(update_until_finished(provider));

    const ProviderStatus status = provider.status();
    CHECK(status.failed == !reason.empty());
    CHECK(script->calls == calls);
    CHECK(script->estimates_taken == taken);
    CHECK(camera->input_destroyed());
    if (status.failed)
    {
        CHECK(status.failed_component == ProviderComponent::Output);
        CHECK(status.failure_reason == reason);
        // Nothing is recorded for an estimate that was not published.
        CHECK(output->poses.empty());
        CHECK_FALSE(status.latest_tracking_state.has_value());
        CHECK_FALSE(status.last_publication_time_ns.has_value());
        if (reports_failure)
        {
            REQUIRE_FALSE(output->statuses.empty());
            check_status(output->statuses.back(), core::PluginDeviceState_FAILED, core::PluginDeviceReason_DEVICE_ERROR,
                         "Output: " + reason);
        }
        else
        {
            CHECK(output->statuses.empty());
        }
    }
    else
    {
        CHECK(output->poses.size() == 2);
        CHECK(output->statuses.empty());
    }
}

TEST_CASE("The device status follows the run under the manifest's device path", "[unit][pose_provider]")
{
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    auto output = fake_output(script, camera);
    PoseProvider provider(
        output_config(), fake_engine(script), std::make_unique<FakeCameraInput>(camera), open_on(output));
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Preparing);
    REQUIRE(output->statuses.size() == 1);
    check_status(output->statuses[0], core::PluginDeviceState_UNKNOWN, core::PluginDeviceReason_NO_CURRENT_DATA);
    // The status reader rejects a report whose path the manifest does not declare.
    CHECK(read_file(POSE_PROVIDER_MANIFEST).find("path: \"/se3_tracker/pose_provider\"") != std::string::npos);
    // While the run waits for the camera input, an update() at least every heartbeat period keeps the report current.
    CHECK(provider.wait_timeout() > 0ms);
    CHECK(provider.wait_timeout() <= 1s);

    camera->push(fake_stereo_description());
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Ready);
    check_status(output->statuses.back(), core::PluginDeviceState_CONNECTED, core::PluginDeviceReason_NONE);
    provider.request_start();
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);
    check_status(output->statuses.back(), core::PluginDeviceState_CONNECTED, core::PluginDeviceReason_NONE);

    SECTION("a finished run")
    {
        script->drains = false;
        provider.request_finish();
        provider.update();
        REQUIRE(provider.status().state == ProviderState::Draining);
        check_status(output->statuses.back(), core::PluginDeviceState_CONNECTED, core::PluginDeviceReason_NONE);
        script->drains = true;
        CHECK(update_until_finished(provider));
        check_status(output->statuses.back(), core::PluginDeviceState_UNKNOWN, core::PluginDeviceReason_NO_CURRENT_DATA);
    }
    SECTION("a failed run")
    {
        script->fatal_reason = "tracker diverged";
        provider.update();
        REQUIRE(provider.finished());
        check_status(output->statuses.back(), core::PluginDeviceState_FAILED, core::PluginDeviceReason_DEVICE_ERROR,
                     "Engine: engine fatal error: tracker diverged");
    }
}

TEST_CASE("The run log records the setup, every input decision, each published estimate and the summary",
          "[unit][pose_provider]")
{
    TempDirectory directory;
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    auto output = fake_output(script, camera);
    ProviderConfig config = output_config();
    config.episode_dir = directory.path();
    config.camera_source = "fake:instance=bench";
    config.engine_settings = "retries=3";
    // In the engine's own text, which the run log records as it is.
    script->resolved_settings = "mode = fast;\nretries=3 ";
    PoseProvider provider(config, fake_engine(script), std::make_unique<FakeCameraInput>(camera), open_on(output));
    provider.request_start();
    // The description arrives after the first update, as from a camera that is still opening. The right lens has four
    // OpenCV coefficients, which the engine takes as five.
    provider.update();
    SourceDescription description = fake_stereo_description();
    description.right.intrinsics->distortion_model = core::camera::DistortionModel::OPENCV;
    description.right.intrinsics->distortion = { -0.01, 0.0, 0.0, 0.0 };
    camera->push(description);
    provider.update();
    REQUIRE(provider.status().state == ProviderState::Running);

    // Each eye's times differ, and the right eye's may be absent.
    FakeFrame first = fake_frame(3);
    *first.right.local_common_clock_ns += 7;
    *first.right.raw_device_clock_ns += 5;
    FakeFrame gap = fake_frame(5);
    FakeFrame untimed = fake_frame(8);
    untimed.right.local_common_clock_ns.reset();
    untimed.right.raw_device_clock_ns.reset();
    std::vector<std::string> topics{ "setup" };
    std::vector<std::string> frames{ frame_record(first, 0, 1), frame_record(gap, 1, 2), frame_record(untimed, 0, 3) };

    camera->push(FrameLoss{ 1, 2 }); // Before the first frame, so not counted.
    camera->push(first);
    provider.update();
    script->admission = EnqueueResult::DroppedBackpressure;
    camera->push(gap);
    provider.update();
    script->admission = EnqueueResult::Accepted;
    camera->push(FrameLoss{ 6, 2 });
    camera->push(untimed);
    // Six more accepted groups fill the prepared storage with groups 1 and 3, so the last frame is dropped.
    for (uint64_t sequence = 9; sequence <= 15; ++sequence)
    {
        camera->push(fake_frame(sequence));
        frames.push_back(
            frame_record(fake_frame(sequence), 0, sequence < 15 ? std::optional(sequence - 5) : std::nullopt));
    }
    provider.update();
    topics.insert(topics.end(), { "loss", "frame", "admission", "frame", "admission", "loss", "frame", "admission" });
    for (int i = 0; i < 6; ++i)
    {
        topics.insert(topics.end(), { "frame", "admission" });
    }
    topics.push_back("frame");

    script->tracking_state = TrackingState::Tracking;
    script->map_correction = MapCorrection{ 0.25, 1.5 };
    script->estimates = { 1 };
    const int64_t before = now_ns();
    provider.update();
    const int64_t after = now_ns();
    // Published in Draining, as the engine reports drained.
    script->tracking_state = TrackingState::Lost;
    script->map_correction.reset();
    script->estimate_when_drained = 3;
    provider.request_finish();
    camera->push(fake_frame(16)); // After the cutoff: counted, not recorded.
    provider.update();
    REQUIRE(provider.finished());
    CHECK_FALSE(provider.status().failed);
    topics.insert(topics.end(), { "estimate", "estimate", "summary" });
    REQUIRE(output->poses.size() == 2);

    const std::vector<RunLogRecord> records = read_run_log(directory.path());
    std::vector<std::string> read_topics;
    for (const RunLogRecord& record : records)
    {
        read_topics.push_back(record.topic);
    }
    REQUIRE(read_topics == topics);

    const std::string& setup = records[0].json;
    CHECK_THAT(setup, Catch::Matchers::ContainsSubstring(
                          "\"source\":{\"camera_source\":\"fake:instance=bench\",\"session_id\":\"fake-session\","
                          "\"streams\":[{\"id\":\"fake/left\",\"width\":8,\"height\":4,\"pixel_format\":\"GRAY8\","
                          "\"memory\":\"HOST\",\"frame_rate\":30,\"shutter\":\"GLOBAL\","
                          "\"capture_moment\":\"EXPOSURE_MIDDLE\","
                          "\"intrinsics\":{\"fx\":100,\"fy\":100,\"cx\":3.5,\"cy\":1.5,\"distortion_model\":\"NONE\","
                          "\"distortion\":[]},\"pose\":{\"position\":[0,0,0],\"orientation\":[0,0,0,1]}},"
                          "{\"id\":\"fake/right\""));
    CHECK_THAT(
        setup, Catch::Matchers::ContainsSubstring("\"distortion_model\":\"OPENCV\",\"distortion\":[-0.01,0,0,0]},"
                                                  "\"pose\":{\"position\":[0.075,0,0],\"orientation\":[0,0,0,1]}}]}"));
    CHECK_THAT(setup, Catch::Matchers::ContainsSubstring(R"("engine_settings":"retries=3",)"
                                                         R"("engine_resolved_settings":"mode = fast;\u000aretries=3 ",)"
                                                         R"("streams":[)"));
    CHECK_THAT(setup, Catch::Matchers::ContainsSubstring("\"T_body_camera\":{\"translation_m\":[0.075,0,0]"));
    CHECK_THAT(setup, Catch::Matchers::ContainsSubstring("\"staged_to_host\":false,\"conversion\":\"None\","
                                                         "\"preparation\":\"Copy\",\"undistortion_factor\":1,"
                                                         "\"field_of_view_deg\":[4.581"));
    CHECK_THAT(setup, Catch::Matchers::ContainsSubstring(
                          "\"engine\":{\"adapter\":\"fake\",\"adapter_version\":\"1\",\"engine_library\":\"none\","
                          "\"engine_library_version\":\"none\",\"input_modes\":[\"Stereo\"],\"memory_kinds\":[\"Host\"],"
                          "\"pixel_formats\":[\"Gray8\"],\"distortion_models\":[\"None\"]},\"prepared_image_groups\":8,"
                          "\"downscale\":1,\"output_collection\":\"pose/run\",\"startup_timeout_ms\":30000,"
                          "\"drain_timeout_ms\":5000}"));

    std::vector<std::string> read_frames;
    std::vector<std::string> admissions;
    std::vector<std::string> estimates;
    for (const RunLogRecord& record : records)
    {
        if (record.topic == "frame")
        {
            read_frames.push_back(record.json);
        }
        else if (record.topic == "admission")
        {
            admissions.push_back(record.json);
        }
        else if (record.topic == "estimate")
        {
            estimates.push_back(record.json);
        }
    }
    CHECK(read_frames == frames);
    CHECK(records[1].json == "{\"first_sequence\":1,\"count\":2,\"counted\":0}");
    CHECK(records[6].json == "{\"first_sequence\":6,\"count\":2,\"counted\":2}");
    REQUIRE(admissions.size() == 9);
    CHECK(admissions[0] == "{\"group_id\":1,\"result\":\"Accepted\"}");
    CHECK(admissions[1] == "{\"group_id\":2,\"result\":\"DroppedBackpressure\"}");

    REQUIRE(estimates.size() == 2);
    CHECK_THAT(estimates[0], Catch::Matchers::StartsWith("{\"group_id\":1,\"tracking_state\":\"Tracking\","
                                                         "\"local_common_clock_ns\":1099999999,"
                                                         "\"raw_device_clock_ns\":99999999,\"publication_time_ns\":"));
    CHECK_THAT(
        estimates[0], Catch::Matchers::EndsWith("\"map_correction\":{\"translation_m\":0.25,\"rotation_deg\":1.5}}"));
    CHECK(number_after(estimates[0], "publication_time_ns") >= before);
    CHECK(number_after(estimates[0], "publication_time_ns") <= after);
    const RunLogRecord& first_estimate = records[std::find(topics.begin(), topics.end(), "estimate") - topics.begin()];
    CHECK(first_estimate.log_time >= number_after(estimates[0], "publication_time_ns"));
    CHECK(first_estimate.log_time <= after);
    CHECK_THAT(estimates[1], Catch::Matchers::StartsWith("{\"group_id\":3,\"tracking_state\":\"Lost\","
                                                         "\"local_common_clock_ns\":1266666664,"
                                                         "\"raw_device_clock_ns\":266666664,"));
    CHECK_THAT(estimates[1], Catch::Matchers::EndsWith("\"map_correction\":null}"));
    CHECK(records.back().json ==
          "{\"outcome\":\"finished\",\"finish_requested\":true,\"failed_component\":null,\"failure_reason\":null,"
          "\"published_estimates\":2,\"map_corrections\":1,\"last_published\":{\"group_id\":3,"
          "\"local_common_clock_ns\":1266666664,"
          "\"raw_device_clock_ns\":266666664},\"frames_lost\":3,\"frames_dropped\":1,\"next_sequence\":16,"
          "\"frames_after_cutoff\":1,\"engine_health\":{\"dropped_image_groups\":0,\"dropped_imu_samples\":0,"
          "\"imu_gaps\":0,\"invalid_input_rejections\":0,\"not_running_rejections\":0,\"output_stalls\":0,"
          "\"fatal_error\":false,\"fatal_reason\":\"\"}}");
}

TEST_CASE("The run log's summary has the run's final outcome", "[unit][pose_provider]")
{
    TempDirectory directory;
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig config;
    config.episode_dir = directory.path();
    std::string summary_start;

    SECTION("a setup the engine rejects leaves only the summary, its reason escaped")
    {
        script->validation_error = "unsupported \"rate\" \\ 30\nHz";
        PoseProvider provider(config, fake_engine(script), ready_input(camera));
        provider.request_start();
        provider.update();
        REQUIRE(provider.finished());
        summary_start =
            R"({"outcome":"failed","finish_requested":false,"failed_component":"Setup",)"
            R"("failure_reason":"the engine rejected the setup: unsupported \"rate\" \\ 30\u000aHz",)"
            R"("published_estimates":0,"map_corrections":0,"last_published":null,"frames_lost":0,"frames_dropped":0,)"
            R"("next_sequence":null,)";
    }
    SECTION("an initialize() that throws leaves no setup record, only the summary")
    {
        script->throwing = { "initialize" };
        PoseProvider provider(config, fake_engine(script), ready_input(camera));
        provider.request_start();
        provider.update();
        REQUIRE(provider.finished());
        summary_start = R"({"outcome":"failed","finish_requested":false,"failed_component":"Engine",)"
                        R"("failure_reason":"initialize: initialize failed",)";
    }
    SECTION("a plugin session that cannot open")
    {
        auto output = fake_output(script, camera);
        output->failing_session = true;
        config.output_collection = kPoseCollection;
        PoseProvider provider(config, fake_engine(script), ready_input(camera), open_on(output));
        provider.update();
        REQUIRE(provider.finished());
        summary_start = R"({"outcome":"failed","finish_requested":false,"failed_component":"Output",)"
                        R"("failure_reason":"the plugin session or the device status could not open: )"
                        R"(cannot open the plugin session",)";
    }
    SECTION("a camera input that fails while running, read after the engine turned fatal")
    {
        PoseProvider provider(config, fake_engine(script), ready_input(camera));
        provider.request_start();
        provider.update();
        script->fatal_reason = "tracker diverged";
        camera->push(InputFailed{ "no such device" });
        provider.update();
        REQUIRE(provider.finished());
        summary_start = R"({"outcome":"failed","finish_requested":false,"failed_component":"CameraInput",)"
                        R"("failure_reason":"the camera input failed: no such device",)"
                        R"("published_estimates":0,"map_corrections":0,"last_published":null,"frames_lost":0,)"
                        R"("frames_dropped":0,"next_sequence":null,"frames_after_cutoff":0,)"
                        R"("engine_health":{"dropped_image_groups":0,)"
                        R"("dropped_imu_samples":0,"imu_gaps":0,"invalid_input_rejections":0,"not_running_rejections":0,)"
                        R"("output_stalls":0,"fatal_error":true,"fatal_reason":"tracker diverged"}})";
    }
    SECTION("a stop() that throws after a clean drain")
    {
        script->throwing = { "stop" };
        PoseProvider provider(config, fake_engine(script), ready_input(camera));
        provider.request_start();
        provider.update();
        provider.request_finish();
        provider.update();
        REQUIRE(provider.finished());
        summary_start = R"({"outcome":"failed","finish_requested":true,"failed_component":"Engine",)"
                        R"("failure_reason":"stop: stop failed",)";
    }

    const std::vector<RunLogRecord> records = read_run_log(directory.path());
    REQUIRE_FALSE(records.empty());
    CHECK(records.size() == (script->initialized ? 2 : 1));
    CHECK(records.back().topic == "summary");
    CHECK_THAT(records.back().json, Catch::Matchers::StartsWith(summary_start));
}

TEST_CASE("A run log that cannot be created or written fails the run with RunLog; published poses stand",
          "[unit][pose_provider]")
{
    TempDirectory directory;
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    auto output = fake_output(script, camera);
    ProviderConfig config = output_config();
    config.episode_dir = directory.path();
    const std::string file = (directory.path() / kRunLogFileName).string();

    SECTION("the directory does not exist")
    {
        config.episode_dir = directory.path() / "missing";
        PoseProvider provider(config, fake_engine(script), std::make_unique<FakeCameraInput>(camera), open_on(output));
        provider.update();
        const std::string reason = "run log '" + (directory.path() / "missing" / kRunLogFileName).string() +
                                   "' could not be created: No such file or directory";
        CHECK(provider.status().failed_component == ProviderComponent::RunLog);
        CHECK(provider.status().failure_reason == reason);
        // Before the session and the engine, so no device status reports it.
        CHECK(script->calls == Calls{ "stop" });
        CHECK(output->statuses.empty());
        CHECK_FALSE(std::filesystem::exists(directory.path() / "missing"));
    }
    SECTION("an earlier run log is there")
    {
        std::ofstream(file) << "an earlier run";
        PoseProvider provider(config, fake_engine(script), std::make_unique<FakeCameraInput>(camera), open_on(output));
        provider.update();
        CHECK(provider.status().failed_component == ProviderComponent::RunLog);
        CHECK(provider.status().failure_reason == "run log '" + file + "' could not be created: File exists");
        CHECK(read_file(file.c_str()) == "an earlier run");
    }
    SECTION("writing fails at the close")
    {
        PoseProvider provider(config, fake_engine(script), ready_input(camera), open_on(output));
        provider.request_start();
        provider.update();
        point_at_device(file, "/dev/full");
        camera->push(fake_frame(1));
        provider.update();
        script->tracking_state = TrackingState::Tracking;
        script->estimates = { 1 };
        provider.update();
        provider.request_finish();
        provider.update();
        REQUIRE(provider.finished());
        CHECK(provider.status().failed_component == ProviderComponent::RunLog);
        CHECK(provider.status().failure_reason == "run log '" + file + "' could not be written: No space left on device");
        CHECK(output->poses.size() == 1);
        REQUIRE_FALSE(output->statuses.empty());
        check_status(output->statuses.back(), core::PluginDeviceState_FAILED, core::PluginDeviceReason_DEVICE_ERROR,
                     "RunLog: " + provider.status().failure_reason);
        CHECK(script->calls.back() == "close pose_root/device_status");
        CHECK(stop_calls(*script) == 1);
    }
    SECTION("syncing fails at the close")
    {
        PoseProvider provider(config, fake_engine(script), ready_input(camera), open_on(output));
        provider.request_start();
        provider.update();
        point_at_device(file, "/dev/null");
        provider.request_finish();
        provider.update();
        REQUIRE(provider.finished());
        CHECK(provider.status().failure_reason == "run log '" + file + "' could not be written: Invalid argument");
    }
    SECTION("writing fails while running")
    {
        PoseProvider provider(config, fake_engine(script), ready_input(camera), open_on(output));
        provider.request_start();
        provider.update();
        point_at_device(file, "/dev/full");
        // Frames the engine drops hold no storage. The first full chunk of records reaches the file and fails.
        script->admission = EnqueueResult::DroppedBackpressure;
        uint64_t sequence = 0;
        while (!provider.finished() && sequence < 100'000)
        {
            camera->push(fake_frame(++sequence));
            provider.update();
        }
        REQUIRE(provider.finished());
        CHECK(provider.status().failed_component == ProviderComponent::RunLog);
        CHECK(provider.status().failure_reason == "run log '" + file + "' could not be written: No space left on device");
        CHECK(stop_calls(*script) == 1);
        CHECK(camera->frames_released() == camera->frames_delivered());
    }
}

TEST_CASE("The run log records the image group a run fails on", "[unit][pose_provider]")
{
    TempDirectory directory;
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig config;
    config.episode_dir = directory.path();
    std::vector<std::string> topics{ "setup", "frame" };
    SECTION("rejected by the engine")
    {
        script->admission = EnqueueResult::RejectedInvalidInput;
        topics.push_back("admission");
    }
    SECTION("offered to an engine that throws")
    {
        script->throwing = { "on_image_group" };
    }
    topics.push_back("summary");
    PoseProvider provider(config, fake_engine(script), ready_input(camera));
    provider.request_start();
    provider.update();
    camera->push(fake_frame(1));
    provider.update();
    REQUIRE(provider.finished());
    std::vector<std::string> read_topics;
    for (const RunLogRecord& record : read_run_log(directory.path()))
    {
        read_topics.push_back(record.topic);
    }
    CHECK(read_topics == topics);
}

TEST_CASE("A finish requested before the first update opens no run log", "[unit][pose_provider]")
{
    TempDirectory directory;
    auto script = std::make_shared<Script>();
    auto camera = std::make_shared<FakeCameraSource>();
    ProviderConfig config;
    config.episode_dir = directory.path();
    PoseProvider provider(config, fake_engine(script), ready_input(camera));
    provider.request_finish();
    provider.update();
    REQUIRE(provider.finished());
    CHECK_FALSE(std::filesystem::exists(directory.path() / kRunLogFileName));
}
