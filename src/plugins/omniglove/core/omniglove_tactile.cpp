// SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/omniglove_plugin/omniglove_tactile.hpp"

#include <flatbuffers/flatbuffers.h>
#include <log_bridge/logger.hpp>
#include <oxr_utils/oxr_funcs.hpp>
#include <oxr_utils/oxr_time.hpp>
#include <pusherio/schema_push_channel.hpp>
#include <schema/tactile_array_generated.h>
#include <schema/tactile_metadata_validation.hpp>
#include <schema/tracker_metadata.hpp>

#include <XR_NVX1_push_tensor.h>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>

#include <yaml-cpp/yaml.h>

namespace plugins::omniglove
{
namespace
{
constexpr int64_t kStaleNs = 200'000'000;
constexpr int64_t kMetadataPeriodNs = 1'000'000'000;
constexpr auto kRetryPeriod = std::chrono::seconds(1);
constexpr int64_t kRetryNs = std::chrono::duration_cast<std::chrono::nanoseconds>(kRetryPeriod).count();
constexpr int kShutdownCloseAttempts = 3;
constexpr auto kShutdownCloseInterval = std::chrono::milliseconds(20);

std::vector<uint8_t> read_bytes(const std::filesystem::path& path, size_t max_size)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() <= 0 || input.tellg() > static_cast<std::streamoff>(max_size))
    {
        throw std::runtime_error("invalid or oversized tactile input: " + path.string());
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(input.tellg()));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
    {
        throw std::runtime_error("cannot read tactile input: " + path.string());
    }
    return bytes;
}

void validate_scale(float scale, int sign)
{
    if (!std::isfinite(scale) || scale <= 0.0F || scale > std::numeric_limits<float>::max() / 255.0F ||
        (sign != -1 && sign != 1))
    {
        throw std::runtime_error("tactile scale must be finite and positive; normal_sign must be -1 or 1");
    }
}
} // namespace

bool copy_tactile_sample(const omniglove_stream_sample_t& sample, bool is_left, TactileFrame& frame)
{
    if (sample.struct_size < sizeof(sample) || sample.kind != OMNIGLOVE_STREAM_POSE_DATA ||
        sample.hand != (is_left ? OMNIGLOVE_HAND_LEFT : OMNIGLOVE_HAND_RIGHT) ||
        sample.layout_version != OMNIGLOVE_STREAM_LAYOUT_VERSION || sample.sample_monotonic_ns == 0 ||
        sample.sample_monotonic_ns > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
    {
        return false;
    }
    const auto* pose = sample.data.posedata;
    if (pose == nullptr || !pose->mapped || !(pose->components & OMNIGLOVE_POSE_COMPONENT_TACTILE))
    {
        return false;
    }
    const auto& t = pose->tactile;
    if (!t.mapped || t.count != kTaxelCount || t.thumb.middle.count || t.thumb.root.count || t.index.middle.count ||
        t.middle.middle.count || t.ring.middle.count || t.pinky.pad.count)
    {
        return false;
    }
    const std::array regions = { &t.thumb.tip,  &t.thumb.pad,  &t.index.tip,    &t.index.pad,  &t.index.root,
                                 &t.middle.tip, &t.middle.pad, &t.middle.root,  &t.ring.tip,   &t.ring.pad,
                                 &t.ring.root,  &t.pinky.tip,  &t.pinky.middle, &t.pinky.root, &t.palm_surface };
    constexpr std::array<size_t, 15> counts = { 38, 28, 38, 28, 28, 37, 28, 28, 37, 28, 28, 39, 28, 25, 308 };
    size_t offset = 0;
    TactileFrame copy;
    for (size_t i = 0; i < regions.size(); ++i)
    {
        if (regions[i]->count != counts[i] || regions[i]->data == nullptr)
        {
            return false;
        }
        std::copy_n(regions[i]->data, counts[i], copy.taxels.begin() + static_cast<std::ptrdiff_t>(offset));
        offset += counts[i];
    }
    copy.sample_ns = static_cast<int64_t>(sample.sample_monotonic_ns);
    copy.raw_ns = copy.sample_ns;
    if (sample.flags & OMNIGLOVE_STREAM_SAMPLE_DEVICE_TIME_VALID)
    {
        constexpr auto limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        if (sample.device_time_us >= 1000 || sample.device_time_ms > (limit - 999'000) / 1'000'000)
        {
            return false;
        }
        copy.raw_ns = static_cast<int64_t>(sample.device_time_ms * 1'000'000 + sample.device_time_us * 1000ULL);
    }
    copy.generation = sample.connection_generation;
    copy.sequence = sample.source_sequence;
    copy.source_gaps = sample.gap_count;
    frame = copy;
    return true;
}

std::vector<uint8_t> encode_tactile_forces(const TactileFrame& frame, float newtons_per_lsb, int normal_sign)
{
    validate_scale(newtons_per_lsb, normal_sign);
    std::vector<core::Point> forces;
    forces.reserve(kTaxelCount);
    for (auto raw : frame.taxels)
    {
        forces.emplace_back(0.0F, 0.0F, static_cast<float>(raw) * newtons_per_lsb * static_cast<float>(normal_sign));
    }
    flatbuffers::FlatBufferBuilder builder;
    const auto data = core::CreateTactileDataArrayDirect(builder, &forces);
    builder.Finish(data);
    return { builder.GetBufferPointer(), builder.GetBufferPointer() + builder.GetSize() };
}

void validate_tactile_metadata(const std::vector<uint8_t>& bytes)
{
    if (bytes.empty() || bytes.size() > core::TRACKER_METADATA_MAX_SIZE)
    {
        throw std::runtime_error("invalid tactile metadata size");
    }
    flatbuffers::Verifier verifier(bytes.data(), bytes.size());
    if (!core::VerifyTactileMetadataBuffer(verifier))
    {
        throw std::runtime_error("invalid TactileMetadata FlatBuffer");
    }
    const auto* metadata = core::GetTactileMetadata(bytes.data());
    core::verify_tactile_metadata(*metadata);
    const auto* lbs = metadata->geometry_mapping_as_LBS();
    const auto* joints = metadata->segment_source_as_HandSkeletonRef()->joint_ids();
    constexpr std::array<core::HandJoint, 21> required = { core::HandJoint_WRIST,
                                                           core::HandJoint_THUMB_METACARPAL,
                                                           core::HandJoint_THUMB_PROXIMAL,
                                                           core::HandJoint_THUMB_DISTAL,
                                                           core::HandJoint_THUMB_TIP,
                                                           core::HandJoint_INDEX_PROXIMAL,
                                                           core::HandJoint_INDEX_INTERMEDIATE,
                                                           core::HandJoint_INDEX_DISTAL,
                                                           core::HandJoint_INDEX_TIP,
                                                           core::HandJoint_MIDDLE_PROXIMAL,
                                                           core::HandJoint_MIDDLE_INTERMEDIATE,
                                                           core::HandJoint_MIDDLE_DISTAL,
                                                           core::HandJoint_MIDDLE_TIP,
                                                           core::HandJoint_RING_PROXIMAL,
                                                           core::HandJoint_RING_INTERMEDIATE,
                                                           core::HandJoint_RING_DISTAL,
                                                           core::HandJoint_RING_TIP,
                                                           core::HandJoint_LITTLE_PROXIMAL,
                                                           core::HandJoint_LITTLE_INTERMEDIATE,
                                                           core::HandJoint_LITTLE_DISTAL,
                                                           core::HandJoint_LITTLE_TIP };
    if (lbs->taxel_bind_poses()->size() != kTaxelCount || joints->size() != required.size() ||
        !std::equal(required.begin(), required.end(), joints->begin()))
    {
        throw std::runtime_error("tactile layout must have 746 taxels and the ordered 21 OmniGlove joints");
    }
    const auto* wrist = lbs->segment_bind_poses()->Get(0);
    const auto& p = wrist->position();
    const auto& q = wrist->orientation();
    if (std::abs(p.x()) > 1e-6F || std::abs(p.y()) > 1e-6F || std::abs(p.z()) > 1e-6F || std::abs(q.x()) > 1e-6F ||
        std::abs(q.y()) > 1e-6F || std::abs(q.z()) > 1e-6F || std::abs(std::abs(q.w()) - 1.0F) > 1e-6F)
    {
        throw std::runtime_error("tactile WRIST bind pose must be identity");
    }
}

TactileConfig TactileConfig::load(const std::string& path, bool is_left)
{
    const auto doc = YAML::LoadFile(path);
    if (doc["version"].as<int>() != 1 || doc["hand"].as<std::string>() != (is_left ? "left" : "right") ||
        doc["joint_convention"].as<std::string>() != "omniglove-openxr-v2")
    {
        throw std::runtime_error("unsupported tactile config version, hand or joint convention");
    }
    TactileConfig result;
    result.device_token = doc["device_token"].as<std::string>();
    result.calibration_id = doc["calibration_id"].as<std::string>();
    result.newtons_per_lsb = doc["newtons_per_lsb"].as<float>();
    result.normal_sign = doc["normal_sign"].as<int>();
    validate_scale(result.newtons_per_lsb, result.normal_sign);
    if (result.device_token.empty() || result.calibration_id.empty())
    {
        throw std::runtime_error("tactile device_token and calibration_id are required");
    }
    const auto base = std::filesystem::path(path).parent_path();
    result.metadata = read_bytes(base / doc["metadata_file"].as<std::string>(), core::TRACKER_METADATA_MAX_SIZE);
    validate_tactile_metadata(result.metadata);
    if (doc["bone_file"])
    {
        result.bone = read_bytes(base / doc["bone_file"].as<std::string>(), OMNIGLOVE_BONE_MAX_SIZE);
        if (result.bone.size() != OMNIGLOVE_BONE_MAX_SIZE)
        {
            throw std::runtime_error("tactile bone_file must contain the complete raw BONE v4 payload");
        }
    }
    else if (!doc["allow_unverified_calibration"].as<bool>(false))
    {
        throw std::runtime_error("tactile bone_file required unless allow_unverified_calibration is explicit");
    }
    if ((!doc["geometry_verified"].as<bool>() || !doc["axes_verified"].as<bool>()) &&
        !doc["allow_estimated_layout"].as<bool>(false))
    {
        throw std::runtime_error("estimated tactile layout requires allow_estimated_layout");
    }
    return result;
}

// Retain a collection handle when withdrawal fails so the worker can retry before reusing its ID.
class TactileSource::Collection
{
public:
    Collection(const core::OpenXRSessionHandles& handles, core::SchemaPusherConfig config)
        : m_id(std::move(config.collection_id)),
          m_time_converter(handles),
          m_buffer(config.max_flatbuffer_size),
          m_push(load<PFN_xrPushTensorCollectionDataNV>(handles, "xrPushTensorCollectionDataNV")),
          m_destroy(load<PFN_xrDestroyPushTensorCollectionNV>(handles, "xrDestroyPushTensorCollectionNV"))
    {
        const auto create = load<PFN_xrCreatePushTensorCollectionNV>(handles, "xrCreatePushTensorCollectionNV");
        XrPushTensorDlpackCreateInfoNV dlpack{};
        dlpack.type = XR_TYPE_PUSH_TENSOR_DLPACK_CREATE_INFO_NV;
        dlpack.data.versionMajor = 1;
        dlpack.data.dtype = (1 << 8) | 8; // DLPack uint8
        dlpack.data.ndim = 1;
        dlpack.data.shape[0] = static_cast<int64_t>(m_buffer.size());
        dlpack.data.strides[0] = sizeof(uint8_t);

        XrPushTensorCreateInfoNV tensor{};
        tensor.type = XR_TYPE_PUSH_TENSOR_CREATE_INFO_NV;
        tensor.next = &dlpack;
        tensor.properties.dataType = XR_TENSOR_DATA_TYPE_DLPACK_NV;
        tensor.properties.dataTypeSize = m_buffer.size();
        std::strncpy(
            tensor.properties.identifier, config.tensor_identifier.c_str(), sizeof(tensor.properties.identifier) - 1);

        XrPushTensorCollectionCreateInfoNV info{};
        info.type = XR_TYPE_PUSH_TENSOR_COLLECTION_CREATE_INFO_NV;
        info.tensors = &tensor;
        info.data.tensorCount = 1;
        info.data.totalSampleSize = m_buffer.size();
        std::strncpy(info.data.identifier, m_id.c_str(), sizeof(info.data.identifier) - 1);
        std::strncpy(info.data.localizedName, config.localized_name.c_str(), sizeof(info.data.localizedName) - 1);

        XrPushTensorCollectionCreateResultNV result{};
        result.type = XR_TYPE_PUSH_TENSOR_COLLECTION_CREATE_RESULT_NV;
        const XrResult status = create(handles.session, &info, &result, &m_handle);
        if (status != XR_SUCCESS)
        {
            throw std::runtime_error(m_id + ": could not create tactile collection, result=" + std::to_string(status));
        }
    }

    Collection(const Collection&) = delete;
    Collection& operator=(const Collection&) = delete;

    ~Collection()
    {
        const auto status = close();
        if (XR_FAILED(status))
        {
            isaaccapture::Logger::get("isaaccapture.plugins.omniglove.TactileSource")
                ->warn("{} final collection close failed (result {}); cleanup left to the OpenXR session", m_id,
                       static_cast<int>(status));
        }
    }

    const std::string& id() const noexcept
    {
        return m_id;
    }

    XrResult close() noexcept
    {
        if (m_handle == XR_NULL_HANDLE)
        {
            return XR_SUCCESS;
        }
        const auto status = m_destroy(m_handle);
        if (XR_SUCCEEDED(status))
        {
            m_handle = XR_NULL_HANDLE;
        }
        return status;
    }

    void push(const std::vector<uint8_t>& bytes, int64_t sample_ns, int64_t raw_ns)
    {
        if (bytes.size() > m_buffer.size())
        {
            throw std::runtime_error(m_id + ": tactile sample exceeds collection capacity");
        }
        std::fill(std::copy(bytes.begin(), bytes.end(), m_buffer.begin()), m_buffer.end(), uint8_t{ 0 });

        XrPushTensorCollectionDataNV data{};
        data.type = XR_TYPE_PUSH_TENSOR_COLLECTION_DATA_NV;
        data.timestamp = m_time_converter.convert_monotonic_ns_to_xrtime(sample_ns);
        data.rawDeviceTimestamp = static_cast<uint64_t>(raw_ns);
        data.buffer = m_buffer.data();
        data.bufferSize = static_cast<uint32_t>(m_buffer.size());
        const auto status = m_push(m_handle, &data);
        if (status != XR_SUCCESS)
        {
            throw std::runtime_error(m_id + ": could not push tactile sample, result=" + std::to_string(status));
        }
    }

private:
    template <typename Function>
    static Function load(const core::OpenXRSessionHandles& handles, const char* name)
    {
        PFN_xrVoidFunction function = nullptr;
        core::loadExtensionFunction(handles.instance, handles.xrGetInstanceProcAddr, name, &function);
        return reinterpret_cast<Function>(function);
    }

    std::string m_id;
    core::XrTimeConverter m_time_converter;
    std::vector<uint8_t> m_buffer;
    PFN_xrPushTensorCollectionDataNV m_push;
    PFN_xrDestroyPushTensorCollectionNV m_destroy;
    XrPushTensorCollectionNV m_handle = XR_NULL_HANDLE;
};

TactileSource::TactileSource(TactileConfig config,
                             bool is_left,
                             const std::string& collection_id,
                             std::mutex& collection_creation_mutex,
                             std::function<int64_t()> clock)
    : m_config(std::move(config)),
      m_is_left(is_left),
      m_collection_id(collection_id),
      m_collection_creation_mutex(collection_creation_mutex),
      m_clock(std::move(clock))
{
}

TactileSource::~TactileSource() = default;

bool TactileSource::check_device(omniglove_device_t* device) const
{
    const size_t size = omniglove_device_opaque_token(device, nullptr, 0);
    if (size < 2 || size > 4096 ||
        omniglove_device_hand(device) != (m_is_left ? OMNIGLOVE_HAND_LEFT : OMNIGLOVE_HAND_RIGHT))
    {
        throw std::runtime_error("tactile device identity unavailable or hand mismatch");
    }
    std::vector<char> token(size, '\0');
    if (omniglove_device_opaque_token(device, token.data(), size) != size ||
        std::string(token.data(), size - 1) != m_config.device_token)
    {
        throw std::runtime_error("tactile layout belongs to a different device");
    }
    if (!m_config.bone.empty())
    {
        std::array<uint8_t, OMNIGLOVE_BONE_MAX_SIZE> bone{};
        size_t length = 0;
        omniglove_control_result_t result{};
        result.struct_size = sizeof(result);
        const auto status = omniglove_device_bone_read(device, bone.data(), bone.size(), &length, 2000, &result);
        if (status != OMNIGLOVE_CONTROL_COMPLETE || result.return_code || result.device_error_code)
        {
            isaaccapture::Logger::get("isaaccapture.plugins.omniglove.TactileSource")
                ->warn("{} BONE read failed (status {}, return code {}, device error {}); will retry", m_collection_id,
                       static_cast<int>(status), result.return_code, result.device_error_code);
            return false;
        }
        if (length != m_config.bone.size() || !std::equal(bone.begin(), bone.end(), m_config.bone.begin()))
        {
            throw std::runtime_error("tactile BONE snapshot differs; rebuild the layout");
        }
    }
    return true;
}

void TactileSource::stream_callback(const omniglove_stream_sample_t* sample, void* user_data) noexcept
{
    if (!sample || !user_data)
    {
        return;
    }
    auto* source = static_cast<TactileSource*>(user_data);
    try
    {
        source->on_sample(*sample);
    }
    catch (const std::exception& error)
    {
        isaaccapture::Logger::get("isaaccapture.plugins.omniglove.TactileSource")
            ->error("{} could not queue tactile sample: {}", source->m_collection_id, error.what());
    }
}

void TactileSource::on_sample(const omniglove_stream_sample_t& sample)
{
    TactileFrame frame;
    const bool valid = copy_tactile_sample(sample, m_is_left, frame);
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!valid)
    {
        ++m_invalid;
        m_size = 0;
        m_invalidated = true;
        return;
    }
    if (m_size == kCapacity)
    {
        ++m_dropped;
        return;
    }
    m_frames[(m_head + m_size) % kCapacity] = frame;
    ++m_size;
}

void TactileSource::run(std::stop_token stop_token,
                        const core::OpenXRSessionHandles& handles,
                        omniglove_device_t* device,
                        std::chrono::milliseconds interval,
                        std::chrono::milliseconds timeout)
{
    const auto logger = isaaccapture::Logger::get("isaaccapture.plugins.omniglove.TactileSource");
    omniglove_stream_config_t config{};
    config.struct_size = sizeof(config);
    config.kind = OMNIGLOVE_STREAM_POSE_DATA;
    config.stream_mode = OMNIGLOVE_STREAM_MODE_DEFAULT;
    config.output_mode = OMNIGLOVE_STREAM_OUTPUT_DIRECT;
    config.source_interval_ms = static_cast<uint32_t>(interval.count());
    config.source_timeout_ms = static_cast<uint32_t>(timeout.count());
    config.pose_components = OMNIGLOVE_POSE_COMPONENT_TACTILE;
    config.callback = &TactileSource::stream_callback;
    config.callback_user_data = this;
    config.callback_queue_capacity = kCapacity;

    std::condition_variable_any retry;
    std::mutex retry_mutex;
    bool configured = false;
    while (!stop_token.stop_requested())
    {
        const auto configure_error =
            configured ? OMNIGLOVE_STREAM_ERROR_NONE : omniglove_device_stream_configure(device, &config);
        configured = configure_error == OMNIGLOVE_STREAM_ERROR_NONE;
        const auto error = configured ? omniglove_device_stream_start(device, config.kind) : configure_error;
        if (error == OMNIGLOVE_STREAM_ERROR_NONE)
        {
            m_state.store(State::NoCurrentData, std::memory_order_release);
            break;
        }
        m_state.store(State::Error, std::memory_order_release);
        logger->warn("{} tactile stream {} failed (error {}); will retry", m_collection_id,
                     configured ? "start" : "configuration", static_cast<unsigned>(error));
        if (error == OMNIGLOVE_STREAM_ERROR_NOT_CONFIGURED)
        {
            configured = false;
        }
        std::unique_lock lock(retry_mutex);
        retry.wait_for(lock, stop_token, kRetryPeriod, [] { return false; });
    }

    while (!stop_token.stop_requested())
    {
        try
        {
            pump(handles, device);
        }
        catch (const std::exception& error)
        {
            m_state.store(State::Error, std::memory_order_release);
            logger->error("{} tactile publication suspended: {}", m_collection_id, error.what());
            stop();
            m_device_verified = false;
            m_next_retry_ns = m_clock() + kRetryNs;
        }
        std::this_thread::sleep_for(interval);
    }
    for (int attempt = 1; attempt < kShutdownCloseAttempts; ++attempt)
    {
        if (stop())
        {
            return;
        }
        std::this_thread::sleep_for(kShutdownCloseInterval);
    }
    if (!stop())
    {
        logger->error("{} withdrawal unconfirmed after worker shutdown retries", m_collection_id);
    }
}

bool TactileSource::stop()
{
    const bool retrying_withdrawal = m_withdraw_pending;
    if (active())
    {
        m_state.store(State::NoCurrentData, std::memory_order_release);
    }
    m_withdraw_pending = false;
    for (auto* pusher : { &m_data_pusher, &m_metadata_pusher })
    {
        if (!*pusher)
        {
            continue;
        }
        const XrResult result = (*pusher)->close();
        if (XR_SUCCEEDED(result))
        {
            pusher->reset();
        }
        else
        {
            // Retain the handle and finish withdrawal before recreating these IDs.
            isaaccapture::Logger::get("isaaccapture.plugins.omniglove.TactileSource")
                ->warn("{} collection withdrawal failed (result {})", (*pusher)->id(), static_cast<int>(result));
            m_withdraw_pending = true;
        }
    }
    m_next_retry_ns = 0;
    if (m_withdraw_pending)
    {
        m_state.store(State::Error, std::memory_order_release);
        m_next_retry_ns = m_clock() + kRetryNs;
    }
    else if (retrying_withdrawal)
    {
        m_state.store(State::NoCurrentData, std::memory_order_release);
    }
    m_last_metadata_ns = 0;
    return !m_withdraw_pending;
}

void TactileSource::pump(const core::OpenXRSessionHandles& handles, omniglove_device_t* device)
{
    auto logger = isaaccapture::Logger::get("isaaccapture.plugins.omniglove.TactileSource");
    std::array<TactileFrame, kCapacity> frames;
    size_t count;
    bool invalidated;
    uint64_t dropped;
    uint64_t invalid;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        count = m_size;
        invalidated = m_invalidated;
        dropped = m_dropped;
        invalid = m_invalid;
        m_invalidated = false;
        for (size_t i = 0; i < count; ++i)
        {
            frames[i] = m_frames[(m_head + i) % kCapacity];
        }
        m_head = (m_head + count) % kCapacity;
        m_size = 0;
    }
    // The SDK can enqueue a newer sample until the worker takes the queue lock.
    auto now_ns = m_clock();
    if (invalid != m_reported_invalid)
    {
        logger->warn("{} rejected {} invalid tactile samples", m_collection_id, invalid - m_reported_invalid);
        m_reported_invalid = invalid;
    }
    if (dropped != m_reported_dropped)
    {
        logger->warn("{} tactile queue dropped {} samples", m_collection_id, dropped - m_reported_dropped);
        m_reported_dropped = dropped;
    }
    if (now_ns < m_next_retry_ns)
    {
        return;
    }
    if (m_withdraw_pending || invalidated || (m_last_sample_ns && now_ns - m_last_sample_ns >= kStaleNs))
    {
        if (m_data_pusher && !m_withdraw_pending)
        {
            logger->info("{} inactive: tactile frame stale or invalid", m_collection_id);
        }
        if (!stop())
        {
            return;
        }
    }
    const auto is_current = [&now_ns](const TactileFrame& frame)
    { return frame.sample_ns <= now_ns && now_ns - frame.sample_ns < kStaleNs; };
    for (size_t i = 0; i < count; ++i)
    {
        const auto& frame = frames[i];
        if (!is_current(frame))
        {
            continue;
        }
        const bool new_generation = !m_have_generation || frame.generation != m_generation;
        if (m_have_generation && frame.generation < m_generation)
        {
            continue;
        }
        if (new_generation)
        {
            if (!stop())
            {
                return;
            }
            m_last_sample_ns = 0;
            m_generation = frame.generation;
            m_have_generation = true;
            m_last_sequence = 0;
            m_device_verified = false;
            m_next_device_check_ns = 0;
        }
        if (!m_device_verified)
        {
            if (now_ns < m_next_device_check_ns)
            {
                continue;
            }
            m_device_verified = check_device(device);
            now_ns = m_clock();
            if (!m_device_verified)
            {
                m_next_device_check_ns = now_ns + kRetryNs;
                continue;
            }
        }
        if (!is_current(frame) ||
            (m_last_sample_ns && (frame.sample_ns <= m_last_sample_ns || frame.sequence <= m_last_sequence)))
        {
            continue;
        }
        if (!m_data_pusher)
        {
            {
                // Both workers create collections on the same XrSession. Keep USB reads
                // and writes to individual collection handles outside the session lock.
                const std::lock_guard lock(m_collection_creation_mutex);
                m_metadata_pusher = std::make_unique<Collection>(
                    handles,
                    core::SchemaPusherConfig{ .collection_id = core::tracker_metadata_collection_id(m_collection_id),
                                              .max_flatbuffer_size = m_config.metadata.size(),
                                              .tensor_identifier = std::string(core::TRACKER_METADATA_TENSOR_IDENTIFIER),
                                              .localized_name = "OmniGlove tactile layout" });
                m_data_pusher = std::make_unique<Collection>(
                    handles, core::SchemaPusherConfig{ .collection_id = m_collection_id,
                                                       .max_flatbuffer_size = 16384,
                                                       .tensor_identifier = "tactile",
                                                       .localized_name = "OmniGlove tactile forces" });
            }
            logger->info("{} created tactile collections: generation {}, calibration {}", m_collection_id, m_generation,
                         m_config.calibration_id);
            // Waiting for collection creation can use up the frame's remaining age budget.
            now_ns = m_clock();
            if (!is_current(frame))
            {
                continue;
            }
        }
        if (!m_last_metadata_ns || now_ns - m_last_metadata_ns >= kMetadataPeriodNs)
        {
            m_metadata_pusher->push(m_config.metadata, now_ns, now_ns);
            m_last_metadata_ns = now_ns;
        }
        if (frame.source_gaps || (m_last_sample_ns && frame.sequence - m_last_sequence > 1))
        {
            logger->warn("{} discontinuity: generation {}, sequence {}, SDK gaps {}", m_collection_id, frame.generation,
                         frame.sequence, frame.source_gaps);
        }
        const auto bytes = encode_tactile_forces(frame, m_config.newtons_per_lsb, m_config.normal_sign);
        m_data_pusher->push(bytes, frame.sample_ns, frame.raw_ns);
        m_last_sample_ns = frame.sample_ns;
        m_last_sequence = frame.sequence;
        m_state.store(State::Publishing, std::memory_order_release);
    }
    // Withdraw an empty pair when no frame survived the post-creation age check.
    if (m_data_pusher && !m_last_metadata_ns)
    {
        stop();
    }
}

} // namespace plugins::omniglove
