// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <media_transport/transport.hpp>

#include <cstdlib>
namespace mt = isaaccapture::media_transport;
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
        return {};
    }
};
extern "C" const mt::PluginApi* isaac_media_transport_plugin_v4()
{
    static const mt::PluginApi api{ 4, []() -> mt::Transport* { return new Provider; },
                                    [](mt::Transport* p) { delete p; } };
    return &api;
}
extern "C" const mt::ProviderCapabilities* isaac_media_transport_capabilities_v1()
{
    static mt::ProviderCapabilities caps;
    caps.version = std::getenv("MOCK_BAD_CAPS") ? 99 : 1;
    caps.flags = static_cast<std::uint64_t>(mt::Capability::HostRgbaReceive);
    return &caps;
}
