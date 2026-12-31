// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "replay_keyboard_tracker_impl.hpp"

#include <deviceio_trackers/keyboard_tracker.hpp>
#include <flatbuffers/flatbuffers.h>
#include <mcap/recording_traits.hpp>
#include <schema/keyboard_bfbs_generated.h>
#include <schema/serialized.hpp>

#include <utility>
#include <vector>

namespace core
{

ReplayKeyboardTrackerImpl::ReplayKeyboardTrackerImpl(TrackerSampleSource source,
                                                     std::string_view base_name,
                                                     std::shared_ptr<KeyboardInputState> state)
    : mcap_viewers_(std::make_unique<KeyboardMcapViewers>(
          std::move(source),
          base_name,
          std::vector<std::string>(
              KeyboardRecordingTraits::replay_channels.begin(), KeyboardRecordingTraits::replay_channels.end()))),
      state_(std::move(state)),
      base_name_(base_name),
      logger_(isaaccapture::Logger::get("isaaccapture.core.ReplayKeyboardTrackerImpl"))
{
}

const Serialized<KeyboardOutput>& ReplayKeyboardTrackerImpl::get_data() const
{
    return tracked_;
}

void ReplayKeyboardTrackerImpl::update(int64_t /*monotonic_time_ns*/)
{
    // Live providers during replay are expected, not an error: a host keeps its input surfaces
    // attached when it swaps a live session for a replay one, without rebuilding the pipeline.
    // Draining keeps their input from piling up; replay reports only what was recorded.
    if (!state_->drain().events.empty() && !warned_live_input_)
    {
        logger_->warn("[{}] ignoring live keyboard provider input during replay", base_name_);
        warned_live_input_ = true;
    }

    auto record = mcap_viewers_->read(0);
    if (record)
    {
        warned_no_data_ = false;
        const auto* data = record->data();
        const uint64_t sequence = mcap_viewers_->stream_sequence(0);
        // A fresh tick after a stale gap can still carry the same keyboard record.
        if (sequence != 0 && sequence == last_sequence_ && data && flatbuffers::VectorLength(data->events()) != 0)
        {
            if (!held_only_)
            {
                KeyboardOutputT held;
                if (const auto* keys = data->held_keys())
                {
                    held.held_keys.assign(keys->begin(), keys->end());
                }
                held_only_ = pack<KeyboardOutput>(held);
            }
            tracked_ = held_only_;
        }
        else
        {
            tracked_ = record.narrow(data);
            last_sequence_ = sequence;
            held_only_.reset();
        }
    }
    else
    {
        if (!warned_no_data_)
        {
            logger_->warn("[{}] no data (EOF or gap)", base_name_);
            warned_no_data_ = true;
        }
        tracked_.reset();
    }
}

} // namespace core
