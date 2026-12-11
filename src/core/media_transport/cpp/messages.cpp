// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "inc/media_transport/messages.hpp"

#include <stdexcept>
#include <utility>
namespace isaaccapture::media_transport
{
void validate_payload(const std::vector<std::uint8_t>& payload, Delivery delivery)
{
    if (payload.empty() || payload.size() > max_message_bytes)
        throw std::invalid_argument("Messages require 1.." + std::to_string(max_message_bytes) + " payload bytes");
    if (delivery != Delivery::Reliable && delivery != Delivery::Lossy)
        throw std::invalid_argument("Invalid message delivery mode");
}
MessageInbox::MessageInbox(MessageConfig c) : config(std::move(c))
{
    if (config.peer.empty() || config.peer.size() > max_peer_bytes || config.topic.empty() ||
        config.topic.size() > max_topic_bytes || config.peer.find('\0') != std::string::npos ||
        config.topic.find('\0') != std::string::npos || !config.capacity || config.capacity > max_message_capacity)
        throw std::invalid_argument("Messages require nonempty peer/topic within configured byte limits and capacity 1.." +
                                    std::to_string(max_message_capacity));
}
void MessageInbox::push(const std::string& sender,
                        const std::string& topic,
                        const std::vector<std::uint8_t>& payload,
                        Delivery delivery)
{
    std::lock_guard lock(mutex);
    if (sender != config.peer || topic != config.topic)
    {
        ++counts.filtered;
        return;
    }
    if (payload.empty() || payload.size() > max_message_bytes || queue.size() == config.capacity ||
        (delivery != Delivery::Reliable && delivery != Delivery::Lossy))
    {
        ++counts.dropped;
        return;
    }
    queue.push_back({ payload, sender, topic, delivery });
    ++counts.accepted;
}
std::optional<Message> MessageInbox::take()
{
    std::lock_guard lock(mutex);
    if (queue.empty())
        return {};
    auto next = std::move(queue.front());
    queue.pop_front();
    return next;
}
MessageStats MessageInbox::stats()
{
    std::lock_guard lock(mutex);
    auto result = counts;
    result.queued = queue.size();
    return result;
}
}
