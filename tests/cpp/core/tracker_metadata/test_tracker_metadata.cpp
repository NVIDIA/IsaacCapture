// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The metadata half of a generated tracker: SchemaMetadataTracker's helpers, when live publishes
// and records the data, and how replay reads the recording back. The tracker is generated from
// trackers.toml next to this file; on timespec platforms, a fake tensor runtime stands in for OpenXR.

#if defined(XR_USE_TIMESPEC)
#    include "fake_tensor_runtime.hpp"
#endif
#include "live_metadata_test_tracker_impl.hpp"
#include "mcap_test_support.hpp"
#include "replay_metadata_test_tracker_impl.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <live_trackers/live_tactile_tracker_impl.hpp>
#include <live_trackers/schema_metadata_tracker.hpp>
#include <live_trackers/schema_tracker.hpp>
#include <mcap/reader.hpp>
#include <mcap/recording_traits.hpp>
#include <mcap/writer.hpp>
#include <oxr_utils/os_time.hpp>
#include <replay_trackers/replay_tactile_tracker_impl.hpp>
#include <schema/metadata_validation.hpp>
#include <schema/pedals_generated.h>
#include <schema/soma_body_joint_poses_generated.h>
#include <schema/soma_body_joint_rotations_generated.h>
#include <schema/tactile_array_generated.h>
#include <schema/tactile_metadata_generated.h>
#include <schema/test_tracker_metadata_generated.h>
#include <schema/tracker_metadata.hpp>

#include <XR_NVX1_tensor_data.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace
{

using namespace mcap_test;

constexpr std::string_view BASE_NAME = "pedals";

core::Serialized<core::TestTrackerMetadata> make_metadata(const std::string& label)
{
    core::TestTrackerMetadataT native;
    native.label = label;
    return core::pack<core::TestTrackerMetadata>(native);
}

core::Serialized<core::Generic3AxisPedalOutputRecord> make_record(float left_pedal, int64_t time_ns)
{
    core::Generic3AxisPedalOutputT native;
    native.left_pedal = left_pedal;
    return core::pack_record<core::Generic3AxisPedalOutputRecord>(
        &native, core::DeviceDataTimestamp(time_ns, time_ns, time_ns));
}

std::unique_ptr<mcap::McapWriter> open_writer(const std::string& path)
{
    auto writer = std::make_unique<mcap::McapWriter>();
    mcap::McapWriterOptions options("teleop-test");
    options.compression = mcap::Compression::None;
    REQUIRE(writer->open(path, options).ok());
    return writer;
}

//! Writes what a live session of the tracker records: the metadata, when there is one, then one
//! sample on the tracked channel replay reads.
void write_recording(const std::string& path, const core::Serialized<core::TestTrackerMetadata>& metadata)
{
    auto writer = open_writer(path);
    auto channels = core::LiveMetadataTestTrackerImpl::create_mcap_channels(*writer, BASE_NAME);
    if (metadata)
    {
        channels->metadata.write(0, metadata, 5);
    }
    channels->data.write(1, make_record(0.25f, 10));
    writer->close();
}

//! Builds the replay impl the way the replay factory does.
std::unique_ptr<core::ReplayMetadataTestTrackerImpl> open_replay(const std::string& path)
{
    const auto recorded = recorded_schemas(path);
    auto metadata = core::ReplayMetadataTestTrackerImpl::read_metadata(open_reader(path), BASE_NAME, recorded);
    return std::make_unique<core::ReplayMetadataTestTrackerImpl>(
        open_reader(path), BASE_NAME, recorded, std::move(metadata));
}

#if defined(XR_USE_TIMESPEC)

using tracker_metadata_test::FakeTensorRuntime;

//! The left pedal of what `get_data()` publishes, or nullopt when it publishes nothing.
std::optional<float> published(const core::Serialized<core::Generic3AxisPedalOutput>& data)
{
    return data ? std::optional<float>(data->left_pedal()) : std::nullopt;
}

//! Every message recorded on `sub_channel`, in order.
template <typename RootT>
std::vector<core::Serialized<RootT>> read_channel(const std::string& path, std::string_view sub_channel)
{
    const auto recorded = recorded_schemas(path);
    core::McapTrackerViewers<RootT> viewers(open_reader(path), BASE_NAME, { std::string(sub_channel) }, recorded);
    std::vector<core::Serialized<RootT>> messages;
    while (auto message = viewers.read(0))
    {
        messages.push_back(std::move(message));
    }
    return messages;
}

std::vector<float> recorded_left_pedals(const std::string& path, std::string_view sub_channel)
{
    std::vector<float> values;
    for (const auto& record : read_channel<core::Generic3AxisPedalOutputRecord>(path, sub_channel))
    {
        values.push_back(record->data()->left_pedal());
    }
    return values;
}

const std::string DATA_COLLECTION = "pedals";
const std::string METADATA_COLLECTION = core::tracker_metadata_collection_id(DATA_COLLECTION);

//! A producer and the live impl reading it, with the fake runtime between them.
struct LiveSession
{
    FakeTensorRuntime runtime;
    std::shared_ptr<core::MetadataTestTracker> tracker = std::make_shared<core::MetadataTestTracker>(DATA_COLLECTION);
    std::unique_ptr<mcap::McapWriter> writer;
    std::unique_ptr<core::LiveMetadataTestTrackerImpl> impl;
    int64_t now_ns = 0;

    //! Records to `recording_path` unless it is empty.
    explicit LiveSession(const std::string& recording_path = {})
    {
        std::unique_ptr<core::MetadataTestTrackerMcapChannels> channels;
        if (!recording_path.empty())
        {
            writer = open_writer(recording_path);
            channels = core::LiveMetadataTestTrackerImpl::create_mcap_channels(*writer, BASE_NAME);
        }
        impl = std::make_unique<core::LiveMetadataTestTrackerImpl>(runtime.handles(), tracker.get(), std::move(channels));
    }

    void start_data()
    {
        runtime.create(DATA_COLLECTION, static_cast<uint32_t>(tracker->max_flatbuffer_size()), "metadata_test");
    }

    void start_metadata(uint32_t sample_size = core::TRACKER_METADATA_MAX_SIZE)
    {
        runtime.create(METADATA_COLLECTION, sample_size, std::string(core::TRACKER_METADATA_TENSOR_IDENTIFIER));
    }

    void push_data(float left_pedal)
    {
        core::Generic3AxisPedalOutputT native;
        native.left_pedal = left_pedal;
        runtime.push(DATA_COLLECTION, core::pack<core::Generic3AxisPedalOutput>(native).buffer(), ++now_ns);
    }

    void push_metadata(const core::Serialized<core::TestTrackerMetadata>& metadata)
    {
        runtime.push(METADATA_COLLECTION, metadata.buffer(), ++now_ns);
    }

    //! Runs one tick and returns what it published.
    std::optional<float> step()
    {
        impl->update(++now_ns);
        return published(impl->get_data());
    }

    void finish_recording()
    {
        impl.reset();
        writer->close();
    }
};

#endif

} // namespace

TEST_CASE("The metadata of a collection is read from <collection>/metadata", "[unit][tracker_metadata]")
{
    const auto config = core::schema_metadata_tracker_config("tactile");
    CHECK(config.collection_id == core::tracker_metadata_collection_id("tactile"));
    CHECK(config.collection_id == "tactile/metadata");
    CHECK(config.tensor_identifier == core::TRACKER_METADATA_TENSOR_IDENTIFIER);
    CHECK(config.max_flatbuffer_size == core::TRACKER_METADATA_MAX_SIZE);

    const std::string longest(XR_MAX_TENSOR_IDENTIFIER_SIZE - 1 - std::string_view("/metadata").size(), 'c');
    CHECK_NOTHROW(core::schema_metadata_tracker_config(longest));
    CHECK_THROWS_AS(core::schema_metadata_tracker_config(longest + "c"), std::invalid_argument);
}

TEST_CASE("Metadata samples compare equal up to their zero padding", "[unit][tracker_metadata]")
{
    const std::vector<uint8_t> table{ 4, 0, 7, 9 };
    std::vector<uint8_t> padded = table;
    padded.resize(16, 0);

    CHECK(core::same_tracker_metadata(table, table));
    CHECK(core::same_tracker_metadata(table, padded));
    CHECK(core::same_tracker_metadata(padded, table));

    std::vector<uint8_t> other_padding = padded;
    other_padding.back() = 1;
    CHECK_FALSE(core::same_tracker_metadata(table, other_padding));

    std::vector<uint8_t> other_table = table;
    other_table[2] = 8;
    CHECK_FALSE(core::same_tracker_metadata(table, other_table));
}

TEST_CASE("A metadata table is recorded at the log time it is given", "[unit][tracker_metadata]")
{
    const auto path = temp_mcap_path("test_tracker_metadata");
    const TempFileCleanup cleanup(path);
    write_recording(path, make_metadata("glove"));

    auto reader = open_reader(path);
    const auto on_problem = [](const mcap::Status& status) { FAIL(status.message); };
    int metadata_messages = 0;
    for (const auto& view : reader->readMessages(on_problem))
    {
        if (view.channel->topic != core::mcap_topic(BASE_NAME, core::MetadataTestRecordingTraits::metadata_channels[0]))
        {
            continue;
        }
        ++metadata_messages;
        CHECK(view.schema->name == core::TestTrackerMetadata::GetFullyQualifiedName());
        CHECK(view.message.logTime == 5);
    }
    CHECK(metadata_messages == 1);
}

TEST_CASE("Replay publishes the data with the metadata it was recorded with", "[unit][tracker_metadata]")
{
    const auto path = temp_mcap_path("test_tracker_metadata");
    const TempFileCleanup cleanup(path);
    write_recording(path, make_metadata("glove"));

    auto replay = open_replay(path);
    REQUIRE(replay->get_metadata());
    CHECK(replay->get_metadata()->label()->str() == "glove");

    replay->update(0);
    REQUIRE(replay->get_data());
    CHECK(replay->get_data()->left_pedal() == 0.25f);
}

TEST_CASE("Replay withholds data recorded without metadata", "[unit][tracker_metadata]")
{
    const auto path = temp_mcap_path("test_tracker_metadata");
    const TempFileCleanup cleanup(path);
    write_recording(path, core::Serialized<core::TestTrackerMetadata>());

    auto replay = open_replay(path);
    CHECK_FALSE(replay->get_metadata());

    replay->update(0);
    CHECK_FALSE(replay->get_data());
}

TEST_CASE("Replay tactile metadata is semantically verified before force data is published", "[unit][tracker_metadata]")
{
    constexpr std::string_view base_name = "tactile";
    const auto path = temp_mcap_path("test_tactile_replay_metadata");
    const TempFileCleanup cleanup(path);
    std::array<uint32_t, 4> indices{};
    std::array<float, 4> weights{ 1.0f, 0.0f, 0.0f, 0.0f };
    std::string reason;
    SECTION("valid metadata")
    {
    }
    SECTION("segment index outside the single segment")
    {
        indices[0] = 7;
        reason = "taxel_segment_indices[0][0]: segment index 7 is outside segment_bind_poses (size 1)";
    }
    SECTION("all four weights are zero")
    {
        weights = {};
        reason = "taxel_segment_weights[0]: weights must sum to one";
    }

    core::HandSkeletonRefT hand;
    hand.joint_ids = { core::HandJoint_WRIST };
    core::LBST lbs;
    lbs.segment_bind_poses.emplace_back(core::Point(0, 0, 0), core::Quaternion(0, 0, 0, 1));
    lbs.taxel_bind_poses = lbs.segment_bind_poses;
    lbs.taxel_segment_indices.emplace_back(flatbuffers::span<const uint32_t, 4>(indices.data(), 4));
    lbs.taxel_segment_weights.emplace_back(flatbuffers::span<const float, 4>(weights.data(), 4));
    core::TactileMetadataT native;
    native.geometry_mapping.Set(std::move(lbs));
    native.segment_source.Set(std::move(hand));
    const auto metadata = core::pack<core::TactileMetadata>(native);
    flatbuffers::Verifier verifier(metadata.buffer().data(), metadata.buffer().size());
    REQUIRE(core::VerifyTactileMetadataBuffer(verifier));

    auto writer = open_writer(path);
    auto channels = core::LiveTactileTrackerImpl::create_mcap_channels(*writer, base_name);
    channels->metadata.write(0, metadata, 5);
    core::TactileDataArrayT forces;
    forces.taxel_forces.emplace_back(0.0f, 0.0f, 1.0f);
    channels->data.write(
        1, core::pack_record<core::TactileDataArrayRecord>(&forces, core::DeviceDataTimestamp(10, 10, 10)));
    writer->close();

    const auto recorded = recorded_schemas(path);
    if (!reason.empty())
    {
        REQUIRE_THROWS_WITH(core::verify_metadata(*metadata), Catch::Matchers::ContainsSubstring(reason));
        CHECK_THROWS_WITH(core::ReplayTactileTrackerImpl::read_metadata(open_reader(path), base_name, recorded),
                          Catch::Matchers::StartsWith(std::string(base_name) + ": TactileMetadata." + reason));
        return;
    }

    REQUIRE_NOTHROW(core::verify_metadata(*metadata));
    auto loaded = core::ReplayTactileTrackerImpl::read_metadata(open_reader(path), base_name, recorded);
    core::ReplayTactileTrackerImpl replay(open_reader(path), base_name, recorded, std::move(loaded));
    REQUIRE(replay.get_metadata());
    replay.update(0);
    REQUIRE(replay.get_data());
    REQUIRE(replay.get_data()->taxel_forces()->size() == 1);
    CHECK(replay.get_data()->taxel_forces()->Get(0)->z() == 1.0f);
}

#if defined(XR_USE_TIMESPEC)

TEST_CASE("Schema trackers reject a different tensor before decoding or recording", "[unit][tracker_metadata]")
{
    constexpr std::string_view collection = "soma_body_demo";
    constexpr std::string_view expected = "soma_body_joint_poses";
    constexpr std::string_view actual = "soma_body_joint_rotations";
    FakeTensorRuntime runtime;
    const auto path = temp_mcap_path("test_soma_tensor_identifier");
    const TempFileCleanup cleanup(path);
    auto writer = open_writer(path);
    core::McapTrackerChannels<core::SomaBodyJointPosesRecord> channels(*writer, BASE_NAME, { "poses" });
    core::SchemaTrackerConfig config{ .collection_id = std::string(collection),
                                      .max_flatbuffer_size = 4096,
                                      .tensor_identifier = std::string(expected),
                                      .localized_name = "SOMA body poses" };
    core::McapTrackerChannels<core::SomaBodyJointPosesRecord>* recording = nullptr;
    SECTION("live")
    {
    }
    SECTION("recording")
    {
        recording = &channels;
    }
    core::SchemaTracker<core::SomaBodyJointPosesRecord, core::SomaBodyJointPoses> tracker(
        runtime.handles(), config, recording);
    core::Serialized<core::SomaBodyJointPoses> output;

    core::SomaBodyJointPosesT poses;
    poses.joint_poses.emplace_back(
        core::SomaBodyJoint_HIPS, core::Pose(core::Point(1, 2, 3), core::Quaternion(0, 0, 0, 1)));
    const auto pose_bytes = core::pack<core::SomaBodyJointPoses>(poses);
    runtime.create(std::string(collection), 4096, std::string(expected));
    runtime.push(std::string(collection), pose_bytes.buffer(), 1);
    tracker.update(output);
    REQUIRE(output);
    CHECK(output->joint_poses()->size() == 1);

    runtime.destroy(std::string(collection));
    runtime.create(std::string(collection), 2048, std::string(actual));
    core::SomaBodyJointRotationsT rotations;
    for (int joint = 0; joint < 77; ++joint)
    {
        rotations.joint_rotations.emplace_back(static_cast<core::SomaBodyJoint>(joint), core::Quaternion(0, 0, 0, 1));
    }
    const auto rotation_bytes = core::pack<core::SomaBodyJointRotations>(rotations);
    runtime.push(std::string(collection), rotation_bytes.buffer(), 2);
    for (int attempt = 0; attempt < 2; ++attempt)
    {
        CHECK_THROWS_WITH(tracker.update(output), Catch::Matchers::ContainsSubstring(std::string(actual)) &&
                                                      Catch::Matchers::ContainsSubstring(std::string(expected)));
    }

    runtime.destroy(std::string(collection));
    runtime.create(std::string(collection), 4096, std::string(expected));
    runtime.push(std::string(collection), pose_bytes.buffer(), 3);
    CHECK_NOTHROW(tracker.update(output));
    REQUIRE(output);
    CHECK(output->joint_poses()->size() == 1);
    writer->close();

    if (recording)
    {
        const auto records = read_channel<core::SomaBodyJointPosesRecord>(path, "poses");
        CHECK(records.size() == 2);
    }
}

TEST_CASE("Live tactile metadata is semantically verified before adoption and recording", "[unit][tracker_metadata]")
{
    const auto path = temp_mcap_path("test_tactile_metadata");
    const TempFileCleanup cleanup(path);
    {
        FakeTensorRuntime runtime;
        auto writer = open_writer(path);
        core::McapTrackerChannels<core::TactileMetadata> channels(*writer, BASE_NAME, { "metadata" });
        core::SchemaMetadataTracker<core::TactileMetadata> tracker(runtime.handles(), DATA_COLLECTION, &channels);
        runtime.create(METADATA_COLLECTION, core::TRACKER_METADATA_MAX_SIZE,
                       std::string(core::TRACKER_METADATA_TENSOR_IDENTIFIER));

        core::HandSkeletonRefT hand;
        hand.joint_ids = { core::HandJoint_WRIST };
        core::LBST lbs;
        lbs.segment_bind_poses.emplace_back(core::Point(0, 0, 0), core::Quaternion(0, 0, 0, 1));
        lbs.taxel_bind_poses = lbs.segment_bind_poses;
        const std::array<uint32_t, 4> indices{};
        const std::array<float, 4> zero_weights{};
        lbs.taxel_segment_indices.emplace_back(flatbuffers::span<const uint32_t, 4>(indices.data(), 4));
        lbs.taxel_segment_weights.emplace_back(flatbuffers::span<const float, 4>(zero_weights.data(), 4));
        core::TactileMetadataT native;
        native.geometry_mapping.Set(std::move(lbs));
        native.segment_source.Set(std::move(hand));
        const auto invalid = core::pack<core::TactileMetadata>(native);
        flatbuffers::Verifier verifier(invalid.buffer().data(), invalid.buffer().size());
        REQUIRE(core::VerifyTactileMetadataBuffer(verifier));

        runtime.push(METADATA_COLLECTION, invalid.buffer(), 1);
        CHECK_THROWS_WITH(tracker.update(),
                          Catch::Matchers::StartsWith(METADATA_COLLECTION + ": TactileMetadata.") &&
                              Catch::Matchers::ContainsSubstring("taxel_segment_weights[0]: weights must sum to one"));
        CHECK_FALSE(tracker.get());

        const std::array<float, 4> weights = { 1.0f, 0.0f, 0.0f, 0.0f };
        native.geometry_mapping.AsLBS()->taxel_segment_weights[0] =
            core::Float4(flatbuffers::span<const float, 4>(weights.data(), 4));
        const auto valid = core::pack<core::TactileMetadata>(native);
        runtime.push(METADATA_COLLECTION, valid.buffer(), 2);
        CHECK(tracker.update());
        REQUIRE(tracker.get());
        CHECK(tracker.get()->geometry_mapping_as_LBS()->taxel_segment_weights()->Get(0)->values()->Get(0) == 1.0f);
        writer->close();
    }
    CHECK(read_channel<core::TactileMetadata>(path, "metadata").size() == 1);
}

TEST_CASE("Live tactile forces expire even when the runtime keeps both collections", "[unit][tracker_metadata]")
{
    using namespace std::chrono_literals;
    constexpr int64_t age_ns = std::chrono::nanoseconds(200ms).count();
    const std::string collection = "/glove/omniglove_left";
    FakeTensorRuntime runtime;
    const core::TactileTracker tracker(collection);
    const core::TactileTracker unlimited(DATA_COLLECTION);
    CHECK(core::TactileTracker("/glove/omniglove_right").max_sample_age() == 200ms);
    CHECK(core::TactileTracker(collection, core::TactileTracker::DEFAULT_MAX_FLATBUFFER_SIZE, 50ms).max_sample_age() ==
          50ms);
    core::LiveTactileTrackerImpl live(runtime.handles(), &tracker, nullptr);
    core::LiveTactileTrackerImpl legacy(runtime.handles(), &unlimited, nullptr);

    core::HandSkeletonRefT hand;
    hand.joint_ids = { core::HandJoint_WRIST };
    core::LBST lbs;
    lbs.segment_bind_poses.emplace_back(core::Point(0, 0, 0), core::Quaternion(0, 0, 0, 1));
    lbs.taxel_bind_poses = lbs.segment_bind_poses;
    const std::array<uint32_t, 4> indices{};
    const std::array<float, 4> weights{ 1.0f, 0.0f, 0.0f, 0.0f };
    lbs.taxel_segment_indices.emplace_back(flatbuffers::span<const uint32_t, 4>(indices.data(), 4));
    lbs.taxel_segment_weights.emplace_back(flatbuffers::span<const float, 4>(weights.data(), 4));
    core::TactileMetadataT metadata;
    metadata.geometry_mapping.Set(std::move(lbs));
    metadata.segment_source.Set(std::move(hand));
    core::TactileDataArrayT forces;
    forces.taxel_forces.emplace_back(0.0f, 0.0f, 1.0f);
    const auto bytes = core::pack<core::TactileDataArray>(forces);
    const auto metadata_bytes = core::pack<core::TactileMetadata>(metadata);
    const int64_t now_ns = core::os_monotonic_now_ns();
    for (const std::string& id : { collection, DATA_COLLECTION })
    {
        const auto companion = core::tracker_metadata_collection_id(id);
        runtime.create(companion, core::TRACKER_METADATA_MAX_SIZE, std::string(core::TRACKER_METADATA_TENSOR_IDENTIFIER));
        runtime.push(companion, metadata_bytes.buffer(), 1);
        runtime.create(id, static_cast<uint32_t>(tracker.max_flatbuffer_size()), "tactile");
        runtime.push(id, bytes.buffer(), now_ns);
    }
    live.update(now_ns);
    legacy.update(now_ns);
    REQUIRE(live.get_data());
    REQUIRE(legacy.get_data());
    std::this_thread::sleep_for(200ms);
    live.update(core::os_monotonic_now_ns());
    legacy.update(core::os_monotonic_now_ns());
    CHECK_FALSE(live.get_data());
    CHECK(live.get_metadata());
    CHECK(legacy.get_data());

    const int64_t latest_ns = core::os_monotonic_now_ns();
    constexpr int64_t future_offset_ns = std::chrono::nanoseconds(1min).count();
    const std::array bad_capture_times = { latest_ns - age_ns, latest_ns + future_offset_ns,
                                           std::numeric_limits<int64_t>::max(), int64_t{ 0 } };
    for (const int64_t bad_time : bad_capture_times)
    {
        runtime.push(collection, bytes.buffer(), bad_time, latest_ns);
        live.update(latest_ns);
        CHECK_FALSE(live.get_data());
    }
    runtime.push(collection, bytes.buffer(), 0, 0);
    live.update(latest_ns);
    CHECK_FALSE(live.get_data());
    const int64_t valid_capture_ns = core::os_monotonic_now_ns();
    runtime.push(collection, bytes.buffer(), valid_capture_ns);
    live.update(valid_capture_ns - 1);
    CHECK(live.get_data());

    runtime.destroy(collection);
    runtime.create(collection, static_cast<uint32_t>(tracker.max_flatbuffer_size()), "tactile");
    live.update(core::os_monotonic_now_ns());
    CHECK_FALSE(live.get_data());
}

TEST_CASE("Live publishes and records data only once the producer's metadata arrives", "[unit][tracker_metadata]")
{
    const auto path = temp_mcap_path("test_tracker_metadata");
    const TempFileCleanup cleanup(path);
    {
        LiveSession live(path);
        live.start_data();
        live.push_data(0.1f);
        CHECK_FALSE(live.step());
        CHECK_FALSE(live.impl->get_metadata());

        live.start_metadata();
        live.push_metadata(make_metadata("glove"));
        live.push_data(0.2f);
        CHECK(live.step() == 0.2f);
        REQUIRE(live.impl->get_metadata());
        CHECK(live.impl->get_metadata()->label()->str() == "glove");

        live.push_metadata(make_metadata("glove"));
        live.push_data(0.3f);
        CHECK(live.step() == 0.3f);
        live.finish_recording();
    }

    using Traits = core::MetadataTestRecordingTraits;
    const auto metadata = read_channel<core::TestTrackerMetadata>(path, Traits::metadata_channels[0]);
    REQUIRE(metadata.size() == 1);
    CHECK(metadata[0]->label()->str() == "glove");
    CHECK(recorded_left_pedals(path, Traits::recording_channels[0]) == std::vector<float>{ 0.2f, 0.3f });
    CHECK(recorded_left_pedals(path, Traits::recording_channels[1]) == std::vector<float>{ 0.2f, 0.3f });

    auto replay = open_replay(path);
    REQUIRE(replay->get_metadata());
    CHECK(replay->get_metadata()->label()->str() == "glove");
    replay->update(0);
    CHECK(published(replay->get_data()) == 0.2f);
    replay->update(0);
    CHECK(published(replay->get_data()) == 0.3f);
}

TEST_CASE("Metadata that arrives before the data collection lets its first sample through", "[unit][tracker_metadata]")
{
    LiveSession live;
    live.start_metadata();
    live.push_metadata(make_metadata("glove"));
    CHECK_FALSE(live.step());

    live.start_data();
    live.push_data(0.5f);
    CHECK(live.step() == 0.5f);
}

TEST_CASE("A restarted producer's data waits for its metadata, however it is padded", "[unit][tracker_metadata]")
{
    const auto metadata = make_metadata("glove");
    LiveSession live;
    live.start_metadata();
    live.start_data();
    live.push_metadata(metadata);
    live.push_data(0.1f);
    CHECK(live.step() == 0.1f);

    live.runtime.destroy(METADATA_COLLECTION);
    live.runtime.destroy(DATA_COLLECTION);
    CHECK_FALSE(live.step());

    live.start_data();
    live.push_data(0.2f);
    CHECK_FALSE(live.step());

    live.start_metadata(static_cast<uint32_t>(metadata.buffer().size()));
    live.push_metadata(metadata);
    live.push_data(0.3f);
    CHECK(live.step() == 0.3f);
}

TEST_CASE("A recreated metadata collection is rechecked at the same list index", "[unit][tracker_metadata]")
{
    LiveSession live;
    live.start_data();
    live.start_metadata();
    live.push_metadata(make_metadata("glove"));
    live.push_data(0.1f);
    REQUIRE(live.step() == 0.1f);
    const auto first = live.impl->get_metadata();

    // No polling between destruction and recreation: the list position is reused.
    live.runtime.destroy(METADATA_COLLECTION);
    live.start_metadata();
    live.push_data(0.2f);

    SECTION("the original metadata is accepted")
    {
        live.push_metadata(make_metadata("glove"));
        CHECK(live.step() == 0.2f);
        CHECK(live.impl->get_metadata().buffer().data() == first.buffer().data());
    }
    SECTION("data waits for the recreated collection's sample")
    {
        CHECK_FALSE(live.step());
        live.push_metadata(make_metadata("glove"));
        live.push_data(0.3f);
        CHECK(live.step() == 0.3f);
    }
    SECTION("different metadata is rejected")
    {
        live.push_metadata(make_metadata("other"));
        CHECK_THROWS_WITH(live.step(), Catch::Matchers::ContainsSubstring("differs"));
    }
}

TEST_CASE("Different metadata is an error naming its collection", "[unit][tracker_metadata]")
{
    using Catch::Matchers::ContainsSubstring;

    LiveSession live;
    live.start_metadata();
    live.start_data();
    live.push_metadata(make_metadata("glove"));
    live.push_data(0.1f);
    CHECK(live.step() == 0.1f);

    SECTION("in a tick of its own")
    {
        live.push_metadata(make_metadata("other"));
    }
    SECTION("followed by the adopted one in the same tick")
    {
        live.push_metadata(make_metadata("other"));
        live.push_metadata(make_metadata("glove"));
    }
    live.push_data(0.2f);
    CHECK_THROWS_WITH(live.step(), ContainsSubstring(METADATA_COLLECTION) && ContainsSubstring("differs"));
}

TEST_CASE("A metadata sample that is not a valid table is an error naming its collection", "[unit][tracker_metadata]")
{
    LiveSession live;
    live.start_metadata();
    const std::vector<uint8_t> garbage{ 0xff, 0xff, 0xff, 0x7f };
    live.runtime.push(METADATA_COLLECTION, garbage, 1);
    CHECK_THROWS_WITH(live.step(), Catch::Matchers::ContainsSubstring(METADATA_COLLECTION));
}

TEST_CASE("A metadata collection with samples over TRACKER_METADATA_MAX_SIZE is an error", "[unit][tracker_metadata]")
{
    LiveSession live;
    live.start_metadata(static_cast<uint32_t>(core::TRACKER_METADATA_MAX_SIZE) + 1);
    CHECK_THROWS_WITH(live.step(), Catch::Matchers::ContainsSubstring(METADATA_COLLECTION));
}

#endif
