// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

namespace plugins
{
namespace kavana
{

//! What a hand shows at a moment.
enum class HandHold
{
    Live, //!< fresh angles
    HoldLast, //!< no new EMG for a moment: keep the last shape
    Invalid, //!< the hand exists with no valid joints
    Released, //!< not shown at all: no angles since start-up, for longer than the start-up hold
};

const char* hand_hold_name(HandHold hold);

struct HoldTimes
{
    std::int64_t fresh_ns = 250'000'000; //!< angles this recent are live (two and a half hops)
    std::int64_t stall_ns = 1'000'000'000; //!< the last shape is held this long after the last angles
    std::int64_t startup_ns = 5'000'000'000; //!< before the first angles, the hand is held invalid this long
};

//! `now_ns` and `last_angles_ns` (when the window of new EMG behind the last angles was taken, nullopt before the
//! first) on one clock; `start_ns` is when the hand was configured. Timing from there, not from the samples' own times,
//! keeps the radio's delay out of the stall budget. After the first angles a hand is never released: a stalled or
//! disconnected band leaves it invalid until angles come again.
HandHold decide_hold(std::int64_t now_ns,
                     std::optional<std::int64_t> last_angles_ns,
                     std::int64_t start_ns,
                     const HoldTimes& times = {});

//! A new finger shape waits this long for a new wrist pose.
inline constexpr std::int64_t kMaxShapeWaitNs = 50'000'000;

//! Whether a finger shape that has waited since `waiting_since_ns` is shown now. The headset gives wrist poses less
//! often than the hand is pushed; showing the shape with the next new pose changes the whole hand at once. A wrist
//! that gives nothing new delays the fingers by `max_wait_ns` at most.
bool shape_due(std::int64_t now_ns,
               std::int64_t waiting_since_ns,
               bool wrist_changed,
               std::int64_t max_wait_ns = kMaxShapeWaitNs);

} // namespace kavana
} // namespace plugins
