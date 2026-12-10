// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <media_transport/transport.hpp>

namespace isaaccapture::media_transport
{
// Empty library selects the built-in TCP provider. A library selects the existing
// plugin loader; endpoint syntax never silently changes the selected provider.
class Provider
{
public:
    explicit Provider(const std::string& library = {});
    const std::optional<ProviderCapabilities>& capabilities() const noexcept;
    std::shared_ptr<Publisher> publisher(const Connection&, const VideoConfig&) const;
    std::shared_ptr<Subscriber> subscriber(const Connection&, const std::string& publisher, const std::string& track) const;
    std::shared_ptr<MessageSession> messages(const Connection&, const MessageConfig&) const;
    std::shared_ptr<StreamPublisher> stream_publisher(const Connection&, const StreamConfig&) const;
    std::shared_ptr<StreamSubscriber> stream_subscriber(const Connection&, const std::string&, const StreamConfig&) const;

private:
    std::unique_ptr<Plugin> plugin;
    std::unique_ptr<Transport> builtin;
    std::optional<ProviderCapabilities> description;
};
// tcp-listen://numeric-address:port/identity serves publishers and message peers;
// tcp://numeric-address:port/identity connects subscribers and message peers.
// Trusted networks only: no encryption, authentication, relay, or automatic reconnect.
std::unique_ptr<Transport> make_tcp_transport();
ProviderCapabilities tcp_capabilities();
}
