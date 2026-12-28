// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "schema_tracker_base.hpp"

#include <flatbuffers/flatbuffers.h>
#include <mcap/tracker_channels.hpp>
#include <schema/metadata_validation.hpp>
#include <schema/serialized.hpp>

#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace core
{

/**
 * @brief Typed SchemaTracker that optionally records to MCAP.
 *
 * Wraps SchemaTrackerBase with FlatBuffer type knowledge so that each sample
 * read from the tensor can be automatically written to an MCAP channel.
 *
 * @tparam RecordT    FlatBuffer record wrapper (e.g. Generic3AxisPedalOutputRecord).
 * @tparam DataTableT FlatBuffer data table (e.g. Generic3AxisPedalOutput). This is both
 *                    the wire type and the type published to consumers.
 */
template <typename RecordT, typename DataTableT>
class SchemaTracker : public SchemaTrackerBase
{
public:
    using NativeDataT = typename DataTableT::NativeTableType;
    using Channels = McapTrackerChannels<RecordT>;

    /**
     * @param mcap_channels Non-owning pointer to the MCAP channel writer. Must outlive
     *        this SchemaTracker. Owned by the live tracker impl that also owns this
     *        SchemaTracker instance. Null when recording is disabled.
     * @param mcap_channel_index 0-based sub-channel index within mcap_channels
     *        used for per-sample recording.
     * @param mcap_channel_tracked_index If set, an additional write of only the final
     *        sample per update() call is made to this sub-channel index within the
     *        same mcap_channels. Unset to disable.
     */
    SchemaTracker(const OpenXRSessionHandles& handles,
                  SchemaTrackerConfig config,
                  Channels* mcap_channels = nullptr,
                  size_t mcap_channel_index = 0,
                  std::optional<size_t> mcap_channel_tracked_index = std::nullopt)
        : SchemaTrackerBase(handles, std::move(config)),
          mcap_channels_(mcap_channels),
          mcap_channel_index_(mcap_channel_index),
          mcap_channel_tracked_index_(mcap_channel_tracked_index)
    {
    }

    /**
     * @brief Read all pending samples; write each to MCAP if channels are set.
     *
     * The wire already carries `DataTableT`, which is exactly what consumers read, so
     * the final sample is published by taking ownership of its buffer -- no unpack and
     * no re-encode. Recording is the only reason to materialise a native, so samples are
     * unpacked solely when MCAP channels are attached.
     *
     * @param out Receives the final sample of this tick when any were read; left
     *            untouched when the collection is present but produced nothing (the
     *            last-known sample is retained); emptied when the collection is absent.
     * @param record False suppresses MCAP writes without suppressing live output.
     * @throws std::runtime_error On critical OpenXR/tensor API failures.
     * @note Missing collection, temporary collection loss, and "no new sample"
     *       are treated as common non-fatal conditions and do not throw.
     */
    void update(Serialized<DataTableT>& out, bool record = true)
    {
        update_impl<void>(out, nullptr, record);
    }

    //! Validate the batch against the confirmed snapshot before publishing or recording.
    //! A null snapshot drains the collection and clears live output.
    template <typename MetadataT>
    void update(Serialized<DataTableT>& out, const MetadataT* metadata)
    {
        update_impl(out, metadata, true);
    }

private:
    template <typename MetadataT>
    void update_impl(Serialized<DataTableT>& out, const MetadataT* metadata, bool record)
    {
        samples_.clear();
        const bool present = read_all_samples(samples_);
        const bool confirmed = std::is_void_v<MetadataT> || metadata != nullptr;
        if (!confirmed || samples_.empty())
        {
            if (!confirmed || !present)
            {
                out.reset();
            }
            return;
        }

        if constexpr (!std::is_void_v<MetadataT>)
        {
            // MCAP receives every sample, but live readers see only the last one.
            // Validate the entire batch before either channel receives any of it.
            out.reset();
            for (const auto& sample : samples_)
            {
                flatbuffers::Verifier verifier(sample.buffer.data(), sample.buffer.size());
                if (!verifier.VerifyBuffer<DataTableT>())
                {
                    throw std::runtime_error(config().collection_id + ": invalid data sample");
                }
                verify_frame_against_metadata(
                    *metadata, *flatbuffers::GetRoot<DataTableT>(sample.buffer.data()), config().collection_id);
            }
        }
        if (mcap_channels_ && record)
        {
            Serialized<RecordT> last_record;
            for (const auto& sample : samples_)
            {
                auto fb = flatbuffers::GetRoot<DataTableT>(sample.buffer.data());
                if (!fb)
                {
                    continue;
                }

                NativeDataT latest;
                fb->UnPackTo(&latest);

                last_record = pack_record<RecordT>(&latest, sample.timestamp);
                mcap_channels_->write(mcap_channel_index_, last_record);
            }

            // The tracked channel marks the final sample of the tick, which is the record
            // just written: same payload, same timestamp, so the bytes are identical and
            // this is a second write rather than a second encode. Empty when every sample
            // failed to resolve a root, the one case where there is no final sample.
            if (mcap_channel_tracked_index_ && last_record)
            {
                mcap_channels_->write(*mcap_channel_tracked_index_, last_record);
            }
        }

        // Adopt the final sample's bytes rather than copying them: the wire type is the
        // published type. Each tick owns its own buffer, so a consumer still holding last
        // tick's handle keeps last tick's values.
        out = Serialized<DataTableT>::adopt(std::move(samples_.back().buffer));
    }

    Channels* mcap_channels_;
    size_t mcap_channel_index_;
    std::optional<size_t> mcap_channel_tracked_index_;
    std::vector<SampleResult> samples_;
};

} // namespace core
