// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "inc/remote_device_bridge/bridge_server.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace remote_device_bridge
{

//! Bridge client id owning each hand's push device (0 = free). Lives in a MAP_SHARED page created before any
//! fork, so every child sees the others' claims; the parent frees a crashed child's claims when it reaps it.
struct detail::HandOwners
{
    std::array<std::atomic<uint32_t>, 2> owner{};

    //! Empty when `client_id` now owns the hand, else the current owner.
    std::optional<uint32_t> claim(size_t hand, uint32_t client_id)
    {
        uint32_t expected = 0;
        if (owner[hand].compare_exchange_strong(expected, client_id))
        {
            return std::nullopt;
        }
        return expected;
    }

    void release(size_t hand, uint32_t client_id)
    {
        uint32_t expected = client_id;
        owner[hand].compare_exchange_strong(expected, 0);
    }
};
static_assert(std::atomic<uint32_t>::is_always_lock_free, "hand owners are shared across processes");

} // namespace remote_device_bridge
