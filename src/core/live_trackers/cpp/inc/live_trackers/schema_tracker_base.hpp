// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <log_bridge/logger.hpp>
#include <oxr_utils/oxr_session_handles.hpp>
#include <oxr_utils/oxr_time.hpp>
#include <schema/timestamp_generated.h>

#include <XR_NVX1_tensor_data.h>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace core
{

/*!
 * @brief Configuration for OpenXR tensor-backed FlatBuffer readers (used by SchemaTracker).
 */
struct SchemaTrackerConfig
{
    //! Tensor collection identifier for discovery (e.g., "head_data").
    std::string collection_id;

    //! Maximum serialized FlatBuffer message size in bytes.
    size_t max_flatbuffer_size;

    //! Tensor name within the collection (e.g., "head_pose").
    std::string tensor_identifier;

    //! Human-readable description for debugging and runtime display.
    std::string localized_name;

    //! Optional live data freshness limit. Metadata readers retain their own publication policy.
    std::optional<std::chrono::nanoseconds> max_sample_age = std::nullopt;
};

/*!
 * @brief Utility class for reading FlatBuffer schema data via OpenXR tensor extensions.
 *
 * This class handles all the OpenXR tensor extension calls for reading data.
 * Use it via composition in live ITrackerImpl implementations.
 *
 * The caller is responsible for creating the OpenXR session with the required extensions
 * (XR_NVX1_TENSOR_DATA_EXTENSION_NAME).
 *
 * See LiveGeneric3AxisPedalTrackerImpl for a concrete usage example.
 */
class SchemaTrackerBase
{
public:
    /*!
     * @brief Constructs the tracker and initializes the OpenXR tensor list.
     * @param handles OpenXR session handles.
     * @param config Configuration for the tensor collection.
     * @throws std::runtime_error if initialization fails.
     */
    SchemaTrackerBase(const OpenXRSessionHandles& handles, SchemaTrackerConfig config);

    ~SchemaTrackerBase();

    SchemaTrackerBase(const SchemaTrackerBase&) = delete;
    SchemaTrackerBase& operator=(const SchemaTrackerBase&) = delete;
    SchemaTrackerBase(SchemaTrackerBase&&) = delete;
    SchemaTrackerBase& operator=(SchemaTrackerBase&&) = delete;

    /*!
     * @brief Get required OpenXR extensions for tensor data reading and time conversion.
     * @return Vector of required extension name strings.
     */
    static std::vector<std::string> get_required_extensions();

    /*!
     * @brief A single tensor sample with its data buffer and timestamps.
     *
     * The DeviceDataTimestamp fields are populated as follows:
     *   - available_time_local_common_clock: system monotonic nanoseconds when the runtime
     *     received the sample (converted from XrTime via xrConvertTimeToTimespecTimeKHR).
     *   - sample_time_local_common_clock: system monotonic nanoseconds when the sample was
     *     captured on the push side (converted from XrTime symmetrically with push_buffer).
     *   - sample_time_raw_device_clock: raw device clock nanoseconds, unchanged from what
     *     the pusher provided.
     */
    struct SampleResult
    {
        std::vector<uint8_t> buffer;
        DeviceDataTimestamp timestamp;
    };

    //! Prefer producer time for age checks, falling back to runtime arrival time.
    static bool timestamp_is_fresh(const DeviceDataTimestamp& timestamp,
                                   int64_t monotonic_time_ns,
                                   std::optional<std::chrono::nanoseconds> max_sample_age) noexcept;

    static bool sample_is_fresh(const SampleResult& sample,
                                int64_t monotonic_time_ns,
                                std::optional<std::chrono::nanoseconds> max_sample_age) noexcept;

    /*!
     * @brief Read ALL pending samples from the tensor collection.
     *
     * Drains every available sample since the last read, appending each to the
     * output vector with timestamps converted from XrTensorSampleMetadataNV:
     *   - available_time_local_common_clock = arrivalTimestamp → local monotonic nanoseconds
     *   - sample_time_local_common_clock    = timestamp → local monotonic nanoseconds
     *   - sample_time_raw_device_clock      = rawDeviceTimestamp (raw device clock, not converted)
     *
     * A @c false return does not imply that no samples were appended — use
     * @c samples.size() to determine how many were read. The return value only
     * indicates whether the target collection is currently reachable, which lets
     * callers distinguish between "tracker disappeared" (false) and "update called
     * before any new samples arrived" (true, zero appended).
     *
     * @param samples Output vector; new samples are appended (not cleared).
     * @return @c true if the target collection is present; @c false if it has not
     *         been discovered yet or has disappeared.
     */
    bool read_all_samples(std::vector<SampleResult>& samples);

    /*!
     * @brief Access the configuration.
     */
    const SchemaTrackerConfig& config() const;

protected:
    //! Runtime identity of the discovered collection, distinct from its reusable list index.
    std::optional<XrTensorCollectionIDNV> collection_instance_id() const
    {
        if (!m_target_collection)
        {
            return std::nullopt;
        }
        return m_target_collection->id;
    }

private:
    void initialize_tensor_data_functions();
    void create_tensor_list();
    bool ensure_collection();
    bool read_next_sample(SampleResult& out);

    OpenXRSessionHandles m_handles;
    SchemaTrackerConfig m_config;
    XrTimeConverter m_time_converter;
    std::shared_ptr<spdlog::logger> m_logger = isaaccapture::Logger::get("isaaccapture.core.SchemaTrackerBase");

    XrTensorListNV m_tensor_list{ XR_NULL_HANDLE };

    PFN_xrGetTensorListLatestGenerationNV m_get_latest_gen_fn{ nullptr };
    PFN_xrCreateTensorListNV m_create_list_fn{ nullptr };
    PFN_xrGetTensorListPropertiesNV m_get_list_props_fn{ nullptr };
    PFN_xrGetTensorCollectionPropertiesNV m_get_coll_props_fn{ nullptr };
    PFN_xrGetTensorPropertiesNV m_get_tensor_props_fn{ nullptr };
    PFN_xrGetTensorDataNV m_get_data_fn{ nullptr };
    PFN_xrUpdateTensorListNV m_update_list_fn{ nullptr };
    PFN_xrDestroyTensorListNV m_destroy_list_fn{ nullptr };

    struct TargetCollection
    {
        uint32_t index;
        XrTensorCollectionIDNV id;
    };
    std::optional<TargetCollection> m_target_collection;
    uint32_t m_sample_batch_stride{ 0 };
    uint32_t m_sample_size{ 0 };

    uint64_t m_cached_generation{ 0 };

    std::optional<int64_t> m_last_sample_index;
};

} // namespace core
