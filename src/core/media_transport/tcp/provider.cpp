// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "inc/media_transport/provider.hpp"
namespace isaaccapture::media_transport
{
Provider::Provider(const std::string& library)
{
    if (library.empty())
    {
        builtin = make_tcp_transport();
        description = tcp_capabilities();
    }
    else
        plugin = std::make_unique<Plugin>(library);
}
const std::optional<ProviderCapabilities>& Provider::capabilities() const noexcept
{
    return plugin ? plugin->capabilities() : description;
}
std::shared_ptr<Publisher> Provider::publisher(const Connection& c, const VideoConfig& v) const
{
    if (plugin)
        return plugin->publisher(c, v);
    return builtin->publisher(c, v);
}
std::shared_ptr<Subscriber> Provider::subscriber(const Connection& c, const std::string& p, const std::string& t) const
{
    if (plugin)
        return plugin->subscriber(c, p, t);
    return builtin->subscriber(c, p, t);
}
std::shared_ptr<MessageSession> Provider::messages(const Connection& c, const MessageConfig& m) const
{
    if (plugin)
        return plugin->messages(c, m);
    return builtin->messages(c, m);
}
std::shared_ptr<StreamPublisher> Provider::stream_publisher(const Connection& c, const StreamConfig& config) const
{
    if (plugin)
        return plugin->stream_publisher(c, config);
    return dynamic_cast<ContinuousTransport&>(*builtin).stream_publisher(c, config);
}
std::shared_ptr<StreamSubscriber> Provider::stream_subscriber(const Connection& c,
                                                              const std::string& peer,
                                                              const StreamConfig& config) const
{
    if (plugin)
        return plugin->stream_subscriber(c, peer, config);
    return dynamic_cast<ContinuousTransport&>(*builtin).stream_subscriber(c, peer, config);
}
}
