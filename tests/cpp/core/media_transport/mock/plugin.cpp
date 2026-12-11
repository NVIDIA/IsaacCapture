// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <media_transport/transport.hpp>

#include <cstdlib>
#include <fstream>
namespace
{
class ProviderError final : public std::exception
{
public:
    const char* what() const noexcept override
    {
        return "mock provider failure";
    }
};
void fail_if_requested(const char* stage)
{
    if (std::getenv(stage))
    {
        if (std::getenv("MOCK_THROW_UNKNOWN"))
            throw 42;
        throw ProviderError{};
    }
}
}
namespace mt = isaaccapture::media_transport;
class Sub : public mt::Subscriber
{
public:
    std::optional<mt::DecodedFrame> take() override
    {
        fail_if_requested("MOCK_THROW_TAKE");
        mt::DecodedFrame f;
        f.width = f.height = 1;
        f.byte_size = std::getenv("MOCK_SHORT_FRAME") ? 3 : 4;
        auto p = std::shared_ptr<std::uint8_t>(new std::uint8_t[4]{ 42, 0, 0, 255 }, [](auto* p) { delete[] p; });
        f.pixels = p;
        return f;
    }
    bool finished() override
    {
        return false;
    }
    mt::ReceiveStats stats() override
    {
        return {};
    }
};
class Messages : public mt::MessageSession
{
public:
    void send(const std::vector<std::uint8_t>& data, mt::Delivery) override
    {
        payload = data;
    }
    std::optional<mt::Message> take() override
    {
        return mt::Message{ payload, "peer", "topic" };
    }
    mt::MessageStats stats() override
    {
        return {};
    }
    bool finished() override
    {
        return false;
    }

private:
    std::vector<std::uint8_t> payload;
};
class Transport : public mt::Transport
{
public:
    std::unique_ptr<mt::MessageSession> messages(const mt::Connection&, const mt::MessageConfig& c) override
    {
        if (c.peer.empty())
            return {};
        return std::make_unique<Messages>();
    }
    ~Transport()
    {
        std::ofstream(std::getenv("MOCK_DESTROYED")) << "destroyed\n";
    }
    std::unique_ptr<mt::Publisher> publisher(const mt::Connection&, const mt::VideoConfig&) override
    {
        return {};
    }
    std::unique_ptr<mt::Subscriber> subscriber(const mt::Connection&, const std::string&, const std::string&) override
    {
        return std::make_unique<Sub>();
    }
};
extern "C" const mt::PluginApi* isaac_media_transport_plugin_v4()
{
    fail_if_requested("MOCK_THROW_ENTRY");
    static mt::PluginApi api{ 4,
                              []() -> mt::Transport*
                              {
                                  fail_if_requested("MOCK_THROW_CREATE");
                                  return new Transport;
                              },
                              [](mt::Transport* p) { delete p; } };
    api.version = std::getenv("MOCK_BAD_ABI") ? 99 : 4;
    return &api;
}
