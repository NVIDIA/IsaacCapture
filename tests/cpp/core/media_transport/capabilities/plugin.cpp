// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <media_transport/transport.hpp>

#include <cstdlib>
namespace mt = isaaccapture::media_transport;
class Messages final : public mt::MessageSession
{
public:
    void send(const std::vector<std::uint8_t>&, mt::Delivery) override
    {
    }
    std::optional<mt::Message> take() override
    {
        return {};
    }
    mt::MessageStats stats() override
    {
        return {};
    }
    bool finished() override
    {
        return false;
    }
};
class Provider final : public mt::Transport
{
public:
    std::unique_ptr<mt::Publisher> publisher(const mt::Connection&, const mt::VideoConfig&) override
    {
        return {};
    }
    std::unique_ptr<mt::Subscriber> subscriber(const mt::Connection&, const std::string&, const std::string&) override
    {
        return {};
    }
    std::unique_ptr<mt::MessageSession> messages(const mt::Connection&, const mt::MessageConfig&) override
    {
        return std::make_unique<Messages>();
    }
};
extern "C" const mt::PluginApi* isaac_media_transport_plugin_v5()
{
    static const mt::PluginApi api{ 5, []() -> mt::Transport* { return new Provider; },
                                    [](mt::Transport* p) { delete p; } };
    return &api;
}
extern "C" const mt::ProviderCapabilities* isaac_media_transport_capabilities_v1()
{
    static mt::ProviderCapabilities caps;
    caps.version = std::getenv("MOCK_BAD_CAPS") ? 99 : 1;
    caps.flags = static_cast<std::uint64_t>(mt::Capability::HostRgbaReceive);
    if (std::getenv("MOCK_RELIABLE_ONLY"))
        caps.flags |= static_cast<std::uint64_t>(mt::Capability::ReliableMessages);
    return &caps;
}
