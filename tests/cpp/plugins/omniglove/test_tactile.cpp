// SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <flatbuffers/flatbuffers.h>
#include <omniglove_plugin/omniglove_tactile.hpp>
#include <oxr_utils/os_time.hpp>
#include <schema/tactile_array_generated.h>
#include <schema/tactile_metadata_generated.h>

#include <XR_NVX1_push_tensor.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <semaphore>
#include <string>
#include <thread>
#include <vector>

using namespace plugins::omniglove;

namespace
{
struct Sample
{
    std::array<uint8_t, kTaxelCount> raw{};
    omniglove_pose_data_t pose{};
    omniglove_stream_sample_t sample{};
    Sample(bool left = true)
    {
        pose.mapped = 1;
        pose.components = OMNIGLOVE_POSE_COMPONENT_TACTILE;
        auto& t = pose.tactile;
        t.mapped = 1;
        t.count = kTaxelCount;
        const std::array regions = { &t.thumb.tip,  &t.thumb.pad,  &t.index.tip,    &t.index.pad,  &t.index.root,
                                     &t.middle.tip, &t.middle.pad, &t.middle.root,  &t.ring.tip,   &t.ring.pad,
                                     &t.ring.root,  &t.pinky.tip,  &t.pinky.middle, &t.pinky.root, &t.palm_surface };
        constexpr std::array<uint32_t, 15> counts = { 38, 28, 38, 28, 28, 37, 28, 28, 37, 28, 28, 39, 28, 25, 308 };
        size_t offset = 0;
        for (size_t i = 0; i < regions.size(); ++i)
        {
            regions[i]->count = counts[i];
            regions[i]->data = raw.data() + offset;
            offset += counts[i];
        }
        for (size_t i = 0; i < raw.size(); ++i)
            raw[i] = static_cast<uint8_t>(i % 256);
        sample.struct_size = sizeof(sample);
        sample.kind = OMNIGLOVE_STREAM_POSE_DATA;
        sample.hand = left ? OMNIGLOVE_HAND_LEFT : OMNIGLOVE_HAND_RIGHT;
        sample.layout_version = OMNIGLOVE_STREAM_LAYOUT_VERSION;
        sample.sample_monotonic_ns = static_cast<uint64_t>(core::os_monotonic_now_ns() - 1'000'000);
        sample.source_sequence = 1;
        sample.connection_generation = 1;
        sample.data.posedata = &pose;
    }
};

std::vector<uint8_t> layout(bool bad_wrist = false)
{
    core::HandSkeletonRefT hand;
    for (int id : { 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25 })
        hand.joint_ids.push_back(static_cast<core::HandJoint>(id));
    core::LBST lbs;
    const core::Pose identity(core::Point(0, 0, 0), core::Quaternion(0, 0, 0, 1));
    lbs.segment_bind_poses.assign(21, identity);
    if (bad_wrist)
        lbs.segment_bind_poses[0] = core::Pose(core::Point(1, 0, 0), core::Quaternion(0, 0, 0, 1));
    lbs.taxel_bind_poses.assign(kTaxelCount, identity);
    const std::array<uint32_t, 4> indices = { 0, 0, 0, 0 };
    const std::array<float, 4> weights = { 1, 0, 0, 0 };
    for (size_t i = 0; i < kTaxelCount; ++i)
    {
        lbs.taxel_segment_indices.emplace_back(flatbuffers::span<const uint32_t, 4>(indices.data(), 4));
        lbs.taxel_segment_weights.emplace_back(flatbuffers::span<const float, 4>(weights.data(), 4));
    }
    core::TactileMetadataT metadata;
    metadata.geometry_mapping.Set(std::move(lbs));
    metadata.segment_source.Set(std::move(hand));
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(core::TactileMetadata::Pack(builder, &metadata));
    return { builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize() };
}

TactileConfig config()
{
    TactileConfig result;
    result.device_token = "test-token";
    result.calibration_id = "test-calibration";
    result.metadata = layout();
    result.newtons_per_lsb = 0.01F;
    return result;
}

struct Push
{
    std::string collection;
    std::vector<uint8_t> bytes;
    int64_t time;
    uint64_t raw;
};
std::map<XrPushTensorCollectionNV, std::string> collections;
std::vector<Push> pushed;
std::mutex publication_mutex;
std::mutex collection_creation_mutex;
uintptr_t next_handle = 10;
std::string failing_create_id;
std::string failing_push_id;
std::string failing_destroy_id;
int failed_destroys = 0;
int destroy_failures_remaining = std::numeric_limits<int>::max();
std::string device_token = "test-token";
bool bone_matches = true;
size_t bone_reads = 0;
size_t bone_timeouts = 0;

struct TactileStartup
{
    int config_attempts = 0;
    int start_attempts = 0;
    int config_failures = 0;
    int start_failures = 0;
    omniglove_stream_callback_t callback = nullptr;
    void* callback_context = nullptr;
};
TactileStartup* left_startup = nullptr;

struct BlockedBoneRead
{
    std::binary_semaphore entered{ 0 };
    std::binary_semaphore release{ 0 };
    std::atomic<bool> finished{ false };
};
BlockedBoneRead* blocked_bone_read = nullptr;

struct CollectionCreationProbe
{
    std::atomic<int> in_flight{ 0 };
    std::atomic<bool> overlapped{ false };
};
CollectionCreationProbe* collection_creation_probe = nullptr;

XrResult XRAPI_PTR create_collection(XrSession,
                                     const XrPushTensorCollectionCreateInfoNV* info,
                                     XrPushTensorCollectionCreateResultNV*,
                                     XrPushTensorCollectionNV* output)
{
    if (auto* probe = collection_creation_probe)
    {
        if (probe->in_flight.fetch_add(1) != 0)
        {
            probe->overlapped.store(true);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        probe->in_flight.fetch_sub(1);
    }
    const std::lock_guard lock(publication_mutex);
    if (failing_create_id == info->data.identifier)
    {
        return XR_ERROR_RUNTIME_FAILURE;
    }
    *output = reinterpret_cast<XrPushTensorCollectionNV>(++next_handle);
    collections[*output] = info->data.identifier;
    return XR_SUCCESS;
}
XrResult XRAPI_PTR push(XrPushTensorCollectionNV handle, const XrPushTensorCollectionDataNV* data)
{
    const std::lock_guard lock(publication_mutex);
    const auto& id = collections.at(handle);
    if (failing_push_id == id)
    {
        return XR_ERROR_RUNTIME_FAILURE;
    }
    const auto* bytes = static_cast<const uint8_t*>(data->buffer);
    pushed.push_back({ id, { bytes, bytes + data->bufferSize }, data->timestamp, data->rawDeviceTimestamp });
    return XR_SUCCESS;
}
XrResult XRAPI_PTR destroy_collection(XrPushTensorCollectionNV handle)
{
    const std::lock_guard lock(publication_mutex);
    if (failing_destroy_id == collections.at(handle) && destroy_failures_remaining > 0)
    {
        --destroy_failures_remaining;
        ++failed_destroys;
        return XR_ERROR_RUNTIME_FAILURE;
    }
    collections.erase(handle);
    return XR_SUCCESS;
}
XrResult XRAPI_PTR to_time(XrInstance, const timespec* ts, XrTime* time)
{
    *time = ts->tv_sec * 1'000'000'000LL + ts->tv_nsec;
    return XR_SUCCESS;
}
XrResult XRAPI_PTR from_time(XrInstance, XrTime time, timespec* ts)
{
    ts->tv_sec = time / 1'000'000'000;
    ts->tv_nsec = time % 1'000'000'000;
    return XR_SUCCESS;
}
XrResult XRAPI_PTR get_proc(XrInstance, const char* name, PFN_xrVoidFunction* out)
{
    const std::map<std::string, PFN_xrVoidFunction> funcs = {
        { "xrCreatePushTensorCollectionNV", reinterpret_cast<PFN_xrVoidFunction>(create_collection) },
        { "xrPushTensorCollectionDataNV", reinterpret_cast<PFN_xrVoidFunction>(push) },
        { "xrDestroyPushTensorCollectionNV", reinterpret_cast<PFN_xrVoidFunction>(destroy_collection) },
        { "xrConvertTimespecTimeToTimeKHR", reinterpret_cast<PFN_xrVoidFunction>(to_time) },
        { "xrConvertTimeToTimespecTimeKHR", reinterpret_cast<PFN_xrVoidFunction>(from_time) }
    };
    const auto it = funcs.find(name);
    if (it == funcs.end())
        return XR_ERROR_FUNCTION_UNSUPPORTED;
    *out = it->second;
    return XR_SUCCESS;
}
core::OpenXRSessionHandles handles()
{
    core::OpenXRSessionHandles result{};
    result.instance = reinterpret_cast<XrInstance>(1);
    result.session = reinterpret_cast<XrSession>(2);
    result.xrGetInstanceProcAddr = get_proc;
    return result;
}
omniglove_device_t* device(bool left = true)
{
    return reinterpret_cast<omniglove_device_t*>(left ? 1 : 2);
}
} // namespace

// Executable-local SDK doubles: no USB access in these contract tests.
extern "C" omniglove_stream_error_t OMNIGLOVE_CALL omniglove_device_stream_configure(omniglove_device_t* glove,
                                                                                     const omniglove_stream_config_t* cfg)
{
    if (cfg->struct_size != sizeof(*cfg) || cfg->kind != OMNIGLOVE_STREAM_POSE_DATA ||
        cfg->pose_components != OMNIGLOVE_POSE_COMPONENT_TACTILE ||
        cfg->output_mode != OMNIGLOVE_STREAM_OUTPUT_DIRECT || !cfg->callback || cfg->source_timeout_ms != 200)
    {
        return OMNIGLOVE_STREAM_ERROR_INVALID_ARGUMENT;
    }
    if (glove == device() && left_startup)
    {
        auto& startup = *left_startup;
        ++startup.config_attempts;
        if (startup.config_attempts <= startup.config_failures)
        {
            return OMNIGLOVE_STREAM_ERROR_BUSY;
        }
        startup.callback = cfg->callback;
        startup.callback_context = cfg->callback_user_data;
    }
    return OMNIGLOVE_STREAM_ERROR_NONE;
}

extern "C" omniglove_stream_error_t OMNIGLOVE_CALL omniglove_device_stream_start(omniglove_device_t* glove, uint32_t kind)
{
    if (kind != OMNIGLOVE_STREAM_POSE_DATA)
    {
        return OMNIGLOVE_STREAM_ERROR_INVALID_ARGUMENT;
    }
    if (glove == device() && left_startup)
    {
        auto& startup = *left_startup;
        ++startup.start_attempts;
        if (startup.start_attempts <= startup.start_failures)
        {
            return OMNIGLOVE_STREAM_ERROR_SOURCE_START_FAILED;
        }
        const Sample first;
        startup.callback(&first.sample, startup.callback_context);
    }
    return OMNIGLOVE_STREAM_ERROR_NONE;
}

extern "C" size_t OMNIGLOVE_CALL omniglove_device_opaque_token(const omniglove_device_t*, char* out, size_t size)
{
    if (out && size)
    {
        std::strncpy(out, device_token.c_str(), size);
        out[size - 1] = '\0';
    }
    return device_token.size() + 1;
}
extern "C" omniglove_hand_t OMNIGLOVE_CALL omniglove_device_hand(const omniglove_device_t* glove)
{
    return glove == device() ? OMNIGLOVE_HAND_LEFT : OMNIGLOVE_HAND_RIGHT;
}
extern "C" omniglove_control_status_t OMNIGLOVE_CALL omniglove_device_bone_read(
    omniglove_device_t*, uint8_t* out, size_t, size_t* size, uint32_t timeout_ms, omniglove_control_result_t*)
{
    ++bone_reads;
    if (blocked_bone_read)
    {
        blocked_bone_read->entered.release();
        blocked_bone_read->release.try_acquire_for(std::chrono::milliseconds(timeout_ms));
        blocked_bone_read->finished.store(true);
        return OMNIGLOVE_CONTROL_TIMEOUT;
    }
    if (bone_timeouts > 0)
    {
        --bone_timeouts;
        return OMNIGLOVE_CONTROL_TIMEOUT;
    }
    std::fill_n(out, OMNIGLOVE_BONE_MAX_SIZE, bone_matches ? 7 : 8);
    *size = OMNIGLOVE_BONE_MAX_SIZE;
    return OMNIGLOVE_CONTROL_COMPLETE;
}

TEST_CASE("746 borrowed taxels preserve order and both hand signs", "[unit][omniglove]")
{
    for (bool left : { true, false })
    {
        Sample s(left);
        TactileFrame frame;
        REQUIRE(copy_tactile_sample(s.sample, left, frame));
        CHECK(frame.taxels == s.raw);
        s.raw.fill(0);
        CHECK(frame.taxels[255] == 255);
        const auto bytes = encode_tactile_forces(frame, 0.01F, -1);
        flatbuffers::Verifier verifier(bytes.data(), bytes.size());
        REQUIRE(verifier.VerifyBuffer<core::TactileDataArray>(nullptr));
        const auto* data = flatbuffers::GetRoot<core::TactileDataArray>(bytes.data());
        REQUIRE(data->taxel_forces()->size() == 746);
        CHECK(data->taxel_forces()->Get(255)->x() == 0);
        CHECK(data->taxel_forces()->Get(255)->y() == 0);
        CHECK(data->taxel_forces()->Get(255)->z() == -2.55F);
    }
}
TEST_CASE("malformed tactile samples and invalid clocks are rejected", "[unit][omniglove]")
{
    Sample s;
    TactileFrame frame;
    SECTION("wrong union member")
    {
        s.sample.kind = OMNIGLOVE_STREAM_POST_DATA;
        s.sample.data.postdata = reinterpret_cast<const omniglove_post_data_t*>(1);
    }
    SECTION("null payload")
    {
        s.sample.data.posedata = nullptr;
    }
    SECTION("hand")
    {
        s.sample.hand = OMNIGLOVE_HAND_RIGHT;
    }
    SECTION("truncated header")
    {
        s.sample.struct_size = 0;
    }
    SECTION("layout")
    {
        s.sample.layout_version = 4;
    }
    SECTION("missing component")
    {
        s.pose.components = 0;
    }
    SECTION("wrong region")
    {
        s.pose.tactile.pinky.middle.count = 0;
    }
    SECTION("null region")
    {
        s.pose.tactile.palm_surface.data = nullptr;
    }
    SECTION("unexpected region")
    {
        s.pose.tactile.pinky.pad.count = 28;
    }
    SECTION("unmapped")
    {
        s.pose.tactile.mapped = 0;
    }
    SECTION("zero clock")
    {
        s.sample.sample_monotonic_ns = 0;
    }
    SECTION("raw overflow")
    {
        s.sample.flags = OMNIGLOVE_STREAM_SAMPLE_DEVICE_TIME_VALID;
        s.sample.device_time_ms = UINT64_MAX;
    }
    SECTION("raw remainder")
    {
        s.sample.flags = OMNIGLOVE_STREAM_SAMPLE_DEVICE_TIME_VALID;
        s.sample.device_time_us = 1000;
    }
    CHECK_FALSE(copy_tactile_sample(s.sample, true, frame));
    CHECK_THROWS(encode_tactile_forces(frame, 0, -1));
    CHECK_THROWS(encode_tactile_forces(frame, std::numeric_limits<float>::infinity(), -1));
    CHECK_THROWS(encode_tactile_forces(frame, 1, 0));
}
TEST_CASE("metadata checks wire validity, exact joints and WRIST root", "[unit][omniglove]")
{
    CHECK_NOTHROW(validate_tactile_metadata(layout()));
    CHECK_THROWS(validate_tactile_metadata(layout(true)));
    CHECK_THROWS(validate_tactile_metadata({ 1, 2, 3 }));
}
TEST_CASE("publisher announces metadata, retains SDK times and expires on silence", "[unit][omniglove]")
{
    pushed.clear();
    collections.clear();
    device_token = "test-token";
    int64_t now = core::os_monotonic_now_ns();
    TactileSource source(config(), true, "/test/left", collection_creation_mutex, [&now] { return now; });
    Sample s;
    s.sample.sample_monotonic_ns = static_cast<uint64_t>(now - 1);
    s.sample.flags = OMNIGLOVE_STREAM_SAMPLE_DEVICE_TIME_VALID;
    s.sample.device_time_ms = 1'700'000'000'000;
    s.sample.device_time_us = 123;
    source.on_sample(s.sample);
    source.pump(handles(), device());
    REQUIRE(source.active());
    REQUIRE(pushed.size() == 2);
    CHECK(pushed[0].collection == "/test/left/metadata");
    CHECK(pushed[1].time == static_cast<int64_t>(s.sample.sample_monotonic_ns));
    CHECK(pushed[1].raw == 1'700'000'000'000'123'000ULL);
    source.on_sample(s.sample);
    source.pump(handles(), device());
    CHECK(pushed.size() == 2);
    now = static_cast<int64_t>(s.sample.sample_monotonic_ns) + 200'000'000;
    source.pump(handles(), device());
    CHECK(collections.empty());
    CHECK_FALSE(source.active());
    ++s.sample.source_sequence;
    s.sample.sample_monotonic_ns = static_cast<uint64_t>(++now);
    source.on_sample(s.sample);
    source.pump(handles(), device());
    REQUIRE(pushed.size() == 4);
    CHECK(pushed[2].collection == "/test/left/metadata");
}
TEST_CASE("invalid samples withdraw collections and reconnect checks BONE", "[unit][omniglove]")
{
    pushed.clear();
    collections.clear();
    device_token = "test-token";
    bone_matches = true;
    bone_reads = 0;
    auto cfg = config();
    cfg.bone.assign(OMNIGLOVE_BONE_MAX_SIZE, 7);
    TactileSource source(std::move(cfg), true, "/test/left", collection_creation_mutex);
    Sample s;
    source.on_sample(s.sample);
    source.pump(handles(), device());
    REQUIRE(source.active());
    REQUIRE(pushed.size() == 2);
    CHECK(bone_reads == 1);
    s.pose.mapped = 0;
    source.on_sample(s.sample);
    source.pump(handles(), device());
    CHECK(collections.empty());
    CHECK_FALSE(source.active());
    s.pose.mapped = 1;
    ++s.sample.source_sequence;
    s.sample.sample_monotonic_ns = static_cast<uint64_t>(core::os_monotonic_now_ns());
    source.on_sample(s.sample);
    source.pump(handles(), device());
    CHECK(source.active());
    CHECK(bone_reads == 1);
    ++s.sample.connection_generation;
    s.sample.sample_monotonic_ns = static_cast<uint64_t>(core::os_monotonic_now_ns());
    bone_matches = false;
    source.on_sample(s.sample);
    CHECK_THROWS(source.pump(handles(), device()));
    CHECK(bone_reads == 2);
    CHECK(pushed.size() == 4);
    device_token = "other-device";
    CHECK_THROWS(source.check_device(device()));
    device_token = "test-token";
}
TEST_CASE("a BONE read timeout withholds only the reconnecting tactile source", "[unit][omniglove]")
{
    pushed.clear();
    collections.clear();
    device_token = "test-token";
    bone_matches = true;
    bone_reads = 0;
    bone_timeouts = 0;
    auto cfg = config();
    cfg.bone.assign(OMNIGLOVE_BONE_MAX_SIZE, 7);
    TactileSource reconnecting(std::move(cfg), true, "/test/reconnecting", collection_creation_mutex);
    TactileSource unaffected(config(), true, "/test/unaffected", collection_creation_mutex);
    Sample input;
    auto& sample = input.sample;
    reconnecting.on_sample(sample);
    reconnecting.pump(handles(), device());
    REQUIRE(reconnecting.active());
    REQUIRE(bone_reads == 1);

    ++sample.connection_generation;
    sample.sample_monotonic_ns = static_cast<uint64_t>(core::os_monotonic_now_ns());
    bone_timeouts = 1;
    reconnecting.on_sample(sample);
    reconnecting.pump(handles(), device());
    CHECK_FALSE(reconnecting.active());
    CHECK(collections.empty());
    CHECK(pushed.size() == 2);

    ++sample.source_sequence;
    sample.sample_monotonic_ns = static_cast<uint64_t>(core::os_monotonic_now_ns());
    reconnecting.on_sample(sample);
    reconnecting.pump(handles(), device());
    CHECK(bone_reads == 2);
    unaffected.on_sample(sample);
    unaffected.pump(handles(), device());
    REQUIRE(unaffected.active());

    std::this_thread::sleep_for(std::chrono::seconds(1));
    ++sample.source_sequence;
    sample.sample_monotonic_ns = static_cast<uint64_t>(core::os_monotonic_now_ns());
    unaffected.on_sample(sample);
    unaffected.pump(handles(), device());
    reconnecting.on_sample(sample);
    reconnecting.pump(handles(), device());
    CHECK(bone_reads == 3);
    CHECK(reconnecting.active());
    CHECK(unaffected.active());
    REQUIRE(pushed.size() >= 2);
    CHECK(pushed[pushed.size() - 2].collection == "/test/reconnecting/metadata");
    CHECK(pushed.back().collection == "/test/reconnecting");
}
TEST_CASE("a blocked BONE read leaves the other tactile worker publishing", "[unit][omniglove]")
{
    using namespace std::chrono_literals;
    pushed.clear();
    collections.clear();
    device_token = "test-token";
    bone_matches = true;
    auto cfg = config();
    cfg.bone.assign(OMNIGLOVE_BONE_MAX_SIZE, 7);
    TactileSource reconnecting(std::move(cfg), true, "/test/reconnecting", collection_creation_mutex);
    TactileSource healthy(config(), false, "/test/healthy", collection_creation_mutex);
    const auto xr_handles = handles();
    Sample reconnect_sample;
    reconnecting.on_sample(reconnect_sample.sample);
    reconnecting.pump(xr_handles, device());
    REQUIRE(reconnecting.active());
    Sample healthy_sample(false);
    healthy.on_sample(healthy_sample.sample);
    healthy.pump(xr_handles, device(false));
    REQUIRE(healthy.active());

    BlockedBoneRead read;
    std::jthread reconnect_worker;
    // Restore the test double after joining, including when a check fails.
    struct ResetRead
    {
        BlockedBoneRead& read;
        std::jthread& worker;
        ~ResetRead()
        {
            if (worker.joinable())
            {
                worker.request_stop();
                read.release.release();
                worker.join();
            }
            blocked_bone_read = nullptr;
        }
    };
    const ResetRead reset_read{ read, reconnect_worker };
    blocked_bone_read = &read;
    // Queue the reconnect frame before the worker snapshots the monotonic clock.
    ++reconnect_sample.sample.connection_generation;
    reconnect_sample.sample.sample_monotonic_ns = static_cast<uint64_t>(core::os_monotonic_now_ns());
    reconnecting.on_sample(reconnect_sample.sample);
    reconnect_worker =
        std::jthread([&](std::stop_token stop) { reconnecting.run(stop, xr_handles, device(), 8ms, 200ms); });
    std::jthread healthy_worker([&](std::stop_token stop) { healthy.run(stop, xr_handles, device(false), 8ms, 200ms); });
    REQUIRE(read.entered.try_acquire_for(1s));

    const auto block_start = core::os_monotonic_now_ns();
    for (int i = 0; i < 30; ++i)
    {
        ++healthy_sample.sample.source_sequence;
        healthy_sample.sample.sample_monotonic_ns = static_cast<uint64_t>(core::os_monotonic_now_ns());
        healthy.on_sample(healthy_sample.sample);
        std::this_thread::sleep_for(10ms);
    }

    CHECK_FALSE(reconnecting.active());
    CHECK(healthy.active());
    {
        const std::lock_guard lock(publication_mutex);
        REQUIRE_FALSE(read.finished.load());
        const auto is_healthy_force = [block_start](const Push& entry)
        { return entry.collection == "/test/healthy" && entry.time >= block_start; };
        const auto first = std::find_if(pushed.begin(), pushed.end(), is_healthy_force);
        const auto last = std::find_if(pushed.rbegin(), pushed.rend(), is_healthy_force);
        REQUIRE(first != pushed.end());
        REQUIRE(last != pushed.rend());
        CHECK(last->time - first->time > 200'000'000);
        CHECK(std::count_if(pushed.begin(), pushed.end(),
                            [](const Push& entry) { return entry.collection == "/test/healthy/metadata"; }) == 1);
    }
}
TEST_CASE("tactile sources serialize collection creation on their shared session", "[unit][omniglove]")
{
    pushed.clear();
    collections.clear();
    device_token = "test-token";
    TactileSource left(config(), true, "/test/left", collection_creation_mutex);
    TactileSource right(config(), false, "/test/right", collection_creation_mutex);
    Sample left_sample;
    Sample right_sample(false);
    const auto xr_handles = handles();
    const auto publish_both = [&]
    {
        left_sample.sample.sample_monotonic_ns = static_cast<uint64_t>(core::os_monotonic_now_ns());
        right_sample.sample.sample_monotonic_ns = left_sample.sample.sample_monotonic_ns;
        left.on_sample(left_sample.sample);
        right.on_sample(right_sample.sample);
        std::barrier start(2);
        std::jthread left_worker(
            [&]
            {
                start.arrive_and_wait();
                left.pump(xr_handles, device());
            });
        start.arrive_and_wait();
        right.pump(xr_handles, device(false));
    };

    CollectionCreationProbe probe;
    collection_creation_probe = &probe;
    publish_both();
    ++left_sample.sample.connection_generation;
    ++right_sample.sample.connection_generation;
    publish_both();
    collection_creation_probe = nullptr;

    CHECK_FALSE(probe.overlapped.load());
    CHECK(left.active());
    CHECK(right.active());
    CHECK(collections.size() == 4);
    CHECK(pushed.size() == 8);
}
TEST_CASE("bounded queues, future frames, metadata refresh and dual collection isolation", "[unit][omniglove]")
{
    pushed.clear();
    collections.clear();
    device_token = "test-token";
    int64_t now = core::os_monotonic_now_ns();
    TactileSource first(config(), true, "/test/left", collection_creation_mutex, [&now] { return now; });
    Sample s;
    s.sample.sample_monotonic_ns = static_cast<uint64_t>(now - 1'000'000);
    for (uint64_t i = 0; i < 70; ++i)
    {
        s.sample.source_sequence = i + 1;
        ++s.sample.sample_monotonic_ns;
        first.on_sample(s.sample);
    }
    first.pump(handles(), device());
    REQUIRE(pushed.size() == 65);
    const auto base_time = now;
    s.sample.source_sequence = 100;
    s.sample.sample_monotonic_ns = static_cast<uint64_t>(now + 1'000'000'000);
    first.on_sample(s.sample);
    first.pump(handles(), device());
    CHECK(pushed.size() == 65);
    // Refresh metadata without withdrawing either collection during steady input.
    for (uint64_t i = 1; i <= 12; ++i)
    {
        s.sample.source_sequence = 100 + i;
        now = base_time + static_cast<int64_t>(i) * 100'000'000;
        s.sample.sample_monotonic_ns = static_cast<uint64_t>(now);
        first.on_sample(s.sample);
        first.pump(handles(), device());
    }
    REQUIRE(pushed.size() == 78);
    CHECK(std::count_if(pushed.begin(), pushed.end(),
                        [](const Push& entry) { return entry.collection == "/test/left/metadata"; }) == 2);
    TactileSource second(config(), true, "/test/other", collection_creation_mutex);
    s.sample.sample_monotonic_ns = static_cast<uint64_t>(core::os_monotonic_now_ns());
    second.on_sample(s.sample);
    second.pump(handles(), device());
    REQUIRE(collections.size() == 4);
    first.stop();
    REQUIRE(collections.size() == 2);
    for (const auto& entry : collections)
        CHECK(entry.second.starts_with("/test/other"));
}

TEST_CASE("a callback at the age check is published on the next pump", "[unit][omniglove]")
{
    pushed.clear();
    collections.clear();
    device_token = "test-token";
    int64_t now = core::os_monotonic_now_ns();
    Sample input;
    auto& sample = input.sample;
    TactileSource* callback_target = nullptr;
    TactileSource source(config(), true, "/test/left", collection_creation_mutex,
                         [&]
                         {
                             if (callback_target)
                             {
                                 sample.source_sequence = 3;
                                 sample.sample_monotonic_ns = static_cast<uint64_t>(now + 1);
                                 callback_target->on_sample(sample);
                                 callback_target = nullptr;
                             }
                             return now;
                         });
    const auto xr_handles = handles();
    sample.sample_monotonic_ns = static_cast<uint64_t>(now - 2);
    source.on_sample(sample);
    ++sample.source_sequence;
    ++sample.sample_monotonic_ns;
    source.on_sample(sample);

    callback_target = &source;
    source.pump(xr_handles, device());
    REQUIRE(pushed.size() == 3); // metadata and two force frames
    ++now;
    source.pump(xr_handles, device());
    REQUIRE(pushed.size() == 4);
    CHECK(pushed.back().collection == "/test/left");
    CHECK(pushed.back().time == now);
}

TEST_CASE("a frame that expires during collection creation is discarded", "[unit][omniglove]")
{
    pushed.clear();
    collections.clear();
    device_token = "test-token";
    int64_t now = core::os_monotonic_now_ns();
    bool delay_creation = true;
    TactileSource source(config(), true, "/test/left", collection_creation_mutex,
                         [&]
                         {
                             if (delay_creation && collections.size() == 2)
                             {
                                 now += 200'000'000;
                                 delay_creation = false;
                             }
                             return now;
                         });
    const auto xr_handles = handles();
    Sample input;
    auto& sample = input.sample;
    sample.sample_monotonic_ns = static_cast<uint64_t>(now);
    source.on_sample(sample);
    source.pump(xr_handles, device());
    CHECK_FALSE(source.active());
    CHECK(pushed.empty());
    CHECK(collections.empty());
    REQUIRE_FALSE(delay_creation);

    ++sample.source_sequence;
    sample.sample_monotonic_ns = static_cast<uint64_t>(now);
    source.on_sample(sample);
    source.pump(xr_handles, device());
    REQUIRE(source.active());
    REQUIRE(pushed.size() == 2);
    CHECK(pushed[0].collection == "/test/left/metadata");
    CHECK(pushed[1].collection == "/test/left");
    CHECK(pushed[1].time == now);
}

TEST_CASE("a tactile worker retries SDK configuration and startup independently", "[unit][omniglove]")
{
    using namespace std::chrono_literals;
    pushed.clear();
    collections.clear();
    device_token = "test-token";
    TactileStartup startup{ .config_failures = 1, .start_failures = 1 };
    struct ResetStartup
    {
        ~ResetStartup()
        {
            left_startup = nullptr;
        }
    };
    const ResetStartup reset;
    left_startup = &startup;
    TactileSource source(config(), true, "/test/left", collection_creation_mutex);
    TactileSource healthy(config(), false, "/test/right", collection_creation_mutex);
    const auto xr_handles = handles();
    std::jthread worker([&](std::stop_token stop) { source.run(stop, xr_handles, device(), 8ms, 200ms); });
    using State = TactileSource::State;
    const auto deadline = std::chrono::steady_clock::now() + 4s;
    while (source.state() != State::Error && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
    }
    REQUIRE(source.state() == State::Error);

    Sample unaffected(false);
    healthy.on_sample(unaffected.sample);
    healthy.pump(xr_handles, device(false));
    REQUIRE(healthy.active());
    {
        const std::lock_guard lock(publication_mutex);
        REQUIRE(pushed.size() == 2);
    }

    while (!source.active() && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
    }
    REQUIRE(source.active());
    worker.request_stop();
    worker.join();
    CHECK(startup.config_attempts == 2);
    CHECK(startup.start_attempts == 2);
    REQUIRE(pushed.size() == 4);
    CHECK(pushed[2].collection == "/test/left/metadata");
    CHECK(pushed[3].collection == "/test/left");
    CHECK(collections.size() == 2);
}

TEST_CASE("tactile worker failures stay local and transient OpenXR errors recover", "[unit][omniglove]")
{
    using namespace std::chrono_literals;
    pushed.clear();
    collections.clear();
    auto cfg = config();
    device_token = "test-token";
    bone_matches = true;
    std::string* failing_id = nullptr;
    SECTION("mismatched identity")
    {
        cfg.device_token = "other-device";
    }
    SECTION("mismatched BONE snapshot")
    {
        cfg.bone.assign(OMNIGLOVE_BONE_MAX_SIZE, 8);
    }
    SECTION("OpenXR collection creation fails after metadata creation")
    {
        failing_id = &failing_create_id;
        *failing_id = "/test/left";
    }
    SECTION("OpenXR force publication fails")
    {
        failing_id = &failing_push_id;
        *failing_id = "/test/left";
    }
    struct ResetFault
    {
        std::string* failing_id;
        ~ResetFault()
        {
            if (failing_id)
            {
                failing_id->clear();
            }
        }
    };
    const ResetFault reset{ failing_id };
    TactileSource healthy(config(), false, "/test/right", collection_creation_mutex);
    TactileSource source(std::move(cfg), true, "/test/left", collection_creation_mutex);
    auto xr_handles = handles();
    Sample affected;
    source.on_sample(affected.sample);
    std::jthread worker([&](std::stop_token stop) { source.run(stop, xr_handles, device(), 8ms, 200ms); });
    using State = TactileSource::State;
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    while (source.state() != State::Error && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(5ms);
    }
    REQUIRE(source.state() == State::Error);

    Sample unaffected(false);
    healthy.on_sample(unaffected.sample);
    healthy.pump(xr_handles, device(false));
    CHECK(healthy.active());

    if (failing_id)
    {
        size_t recovery_start;
        {
            const std::lock_guard lock(publication_mutex);
            recovery_start = pushed.size();
            failing_id->clear();
        }
        while (!source.active() && std::chrono::steady_clock::now() < deadline)
        {
            ++affected.sample.source_sequence;
            affected.sample.sample_monotonic_ns = static_cast<uint64_t>(core::os_monotonic_now_ns());
            source.on_sample(affected.sample);
            std::this_thread::sleep_for(8ms);
        }
        REQUIRE(source.active());
        const std::lock_guard lock(publication_mutex);
        REQUIRE(pushed.size() >= recovery_start + 2);
        CHECK(pushed[recovery_start].collection == "/test/left/metadata");
        CHECK(pushed[recovery_start + 1].collection == "/test/left");
    }

    worker.request_stop();
    worker.join();
    CHECK(collections.size() == 2);
    CHECK_FALSE(source.active());
}

TEST_CASE("tactile shutdown retries a failed collection close", "[unit][omniglove]")
{
    using namespace std::chrono_literals;
    pushed.clear();
    collections.clear();
    device_token = "test-token";
    failed_destroys = 0;
    TactileSource source(config(), true, "/test/left", collection_creation_mutex);
    Sample input;
    const auto xr_handles = handles();
    source.on_sample(input.sample);
    source.pump(xr_handles, device());
    REQUIRE(source.active());

    {
        const std::lock_guard lock(publication_mutex);
        failing_destroy_id = "/test/left";
        destroy_failures_remaining = 2;
    }
    // A stop already requested still runs the checked collection cleanup.
    std::stop_source stop;
    stop.request_stop();
    source.run(stop.get_token(), xr_handles, device(), 8ms, 200ms);
    failing_destroy_id.clear();
    destroy_failures_remaining = std::numeric_limits<int>::max();
    CHECK(failed_destroys == 2);
    CHECK(collections.empty());
    CHECK_FALSE(source.active());
}

TEST_CASE("failed tactile withdrawal retains the handle until cleanup succeeds", "[unit][omniglove]")
{
    pushed.clear();
    collections.clear();
    device_token = "test-token";
    failed_destroys = 0;
    int64_t now = core::os_monotonic_now_ns();
    TactileSource source(config(), true, "/test/left", collection_creation_mutex, [&now] { return now; });
    struct ResetDestroy
    {
        ~ResetDestroy()
        {
            failing_destroy_id.clear();
        }
    };
    const ResetDestroy reset;
    Sample input;
    auto& sample = input.sample;
    const auto xr_handles = handles();
    sample.sample_monotonic_ns = static_cast<uint64_t>(now);
    source.on_sample(sample);
    source.pump(xr_handles, device());
    REQUIRE(source.active());
    const auto old_force = std::find_if(
        collections.begin(), collections.end(), [](const auto& entry) { return entry.second == "/test/left"; });
    REQUIRE(old_force != collections.end());
    const auto old_handle = old_force->first;

    failing_destroy_id = "/test/left";
    input.pose.mapped = 0;
    source.on_sample(sample);
    source.pump(xr_handles, device());
    CHECK_FALSE(source.active());
    CHECK(source.state() == TactileSource::State::Error);
    CHECK(failed_destroys == 1);
    REQUIRE(collections.size() == 1);
    CHECK(collections.contains(old_handle));

    input.pose.mapped = 1;
    ++sample.source_sequence;
    sample.sample_monotonic_ns = static_cast<uint64_t>(now);
    source.on_sample(sample);
    source.pump(xr_handles, device());
    CHECK(failed_destroys == 1);
    CHECK(pushed.size() == 2);
    CHECK(collections.contains(old_handle));

    failing_destroy_id.clear();
    now += 2'000'000'000;
    source.pump(xr_handles, device());
    CHECK(collections.empty());
    CHECK(source.state() == TactileSource::State::NoCurrentData);
    REQUIRE(pushed.size() == 2);

    ++sample.source_sequence;
    sample.sample_monotonic_ns = static_cast<uint64_t>(now);
    source.on_sample(sample);
    source.pump(xr_handles, device());
    CHECK_FALSE(collections.contains(old_handle));
    CHECK(collections.size() == 2);
    CHECK(source.active());
    REQUIRE(pushed.size() == 4);
    CHECK(pushed[2].collection == "/test/left/metadata");
    CHECK(pushed[3].collection == "/test/left");
}

TEST_CASE("config rejects wrong hands, missing calibration policy and invalid metadata", "[unit][omniglove]")
{
    const auto directory =
        std::filesystem::temp_directory_path() / ("omniglove-config-" + std::to_string(core::os_monotonic_now_ns()));
    std::filesystem::create_directory(directory);
    struct Cleanup
    {
        std::filesystem::path path;
        ~Cleanup()
        {
            std::filesystem::remove_all(path);
        }
    } cleanup{ directory };
    const auto bytes = layout();
    std::ofstream binary(directory / "metadata.bin", std::ios::binary);
    binary.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    binary.close();
    const auto path = directory / "config.yaml";
    const std::string base =
        "version: 1\nhand: left\njoint_convention: omniglove-openxr-v2\n"
        "device_token: test-token\ncalibration_id: test-revision\nmetadata_file: metadata.bin\n"
        "newtons_per_lsb: 0.01\nnormal_sign: -1\ngeometry_verified: false\naxes_verified: false\n";
    const auto write = [&](const std::string& suffix) { std::ofstream(path) << base << suffix; };
    write("");
    CHECK_THROWS(TactileConfig::load(path.string(), true));
    write("allow_unverified_calibration: true\n");
    CHECK_THROWS(TactileConfig::load(path.string(), true));
    write("allow_unverified_calibration: true\nallow_estimated_layout: true\n");
    CHECK_NOTHROW(TactileConfig::load(path.string(), true));
    CHECK_THROWS(TactileConfig::load(path.string(), false));
    std::string old_config = base;
    old_config.replace(old_config.find("omniglove-openxr-v2"), 19, "omniglove-openxr-v1");
    std::ofstream(path) << old_config << "allow_unverified_calibration: true\nallow_estimated_layout: true\n";
    CHECK_THROWS(TactileConfig::load(path.string(), true));
    write("allow_unverified_calibration: true\nallow_estimated_layout: true\nbone_file: missing.bin\n");
    CHECK_THROWS(TactileConfig::load(path.string(), true));
    std::ofstream(directory / "metadata.bin", std::ios::binary | std::ios::trunc) << "bad";
    write("allow_unverified_calibration: true\nallow_estimated_layout: true\n");
    CHECK_THROWS(TactileConfig::load(path.string(), true));
}
