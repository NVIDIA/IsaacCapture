// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ipc_client/cuda_ipc_client.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>

namespace camera_bridge
{

// A notice with its position in the stream of notices read so far, so how many came after it is known even once
// others have been dropped.
struct QueuedNotice
{
    FrameNotice notice;
    uint64_t ordinal;
};

// Adds a notice just read to `queue`, oldest first, and drops what it makes unusable: an entry whose slot it reuses,
// and entries too old to copy safely. A ring of more than two slots keeps one slot of headroom: the worker's check
// after a copy drops a picture once ring_slots notices have arrived since it, and one more notice normally arrives
// during the copy. Without the headroom a sustained backlog would reach the check on every pick and publish nothing.
// Late pictures are dropped, never queued behind newer ones. Returns how many entries were dropped.
inline std::size_t enqueue_notice(std::deque<QueuedNotice>& queue,
                                  uint64_t& total_read,
                                  std::size_t ring_slots,
                                  FrameNotice&& notice)
{
    std::size_t dropped = 0;
    const uint64_t ordinal = ++total_read;
    for (auto it = queue.begin(); it != queue.end();)
    {
        if (it->notice.slot == notice.slot && it->notice.slot_generation < notice.slot_generation)
        {
            it = queue.erase(it);
            ++dropped;
        }
        else
            ++it;
    }
    queue.push_back({ std::move(notice), ordinal });
    const std::size_t headroom = ring_slots > 2 ? 1 : 0;
    while (ring_slots > 1 && !queue.empty() && total_read - queue.front().ordinal + 1 >= ring_slots - headroom)
    {
        queue.pop_front();
        ++dropped;
    }
    return dropped;
}

} // namespace camera_bridge
