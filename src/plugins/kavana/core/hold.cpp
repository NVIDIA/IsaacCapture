// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/kavana_plugin/hold.hpp"

namespace plugins
{
namespace kavana
{

const char* hand_hold_name(HandHold hold)
{
    switch (hold)
    {
    case HandHold::Live:
        return "live";
    case HandHold::HoldLast:
        return "hold";
    case HandHold::Invalid:
        return "invalid";
    case HandHold::Released:
        return "released";
    }
    return "?";
}

HandHold decide_hold(std::int64_t now_ns,
                     std::optional<std::int64_t> last_angles_ns,
                     std::int64_t start_ns,
                     const HoldTimes& times)
{
    if (!last_angles_ns)
        return now_ns - start_ns < times.startup_ns ? HandHold::Invalid : HandHold::Released;
    const std::int64_t age = now_ns - *last_angles_ns;
    if (age <= times.fresh_ns)
        return HandHold::Live;
    if (age <= times.stall_ns)
        return HandHold::HoldLast;
    return HandHold::Invalid;
}

bool shape_due(std::int64_t now_ns, std::int64_t waiting_since_ns, bool wrist_changed, std::int64_t max_wait_ns)
{
    return wrist_changed || now_ns - waiting_since_ns >= max_wait_ns;
}

} // namespace kavana
} // namespace plugins
