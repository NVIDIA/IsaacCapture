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
class StreamPub : public mt::StreamPublisher
{
public:
    bool publish(mt::StreamBlock) override
    {
        return true;
    }
    void close() override
    {
        closed = true;
    }
    bool finished() override
    {
        return closed;
    }
    mt::StreamStats stats() override
    {
        return {};
    }

private:
    bool closed = false;
};
class StreamSub : public mt::StreamSubscriber
{
public:
    std::optional<mt::StreamBlock> take() override
    {
        mt::StreamBlock b;
        b.data = { 0, 255, 42 };
        return b;
    }
    bool finished() override
    {
        return false;
    }
    mt::StreamStats stats() override
    {
        return {};
    }
};
class Transport : public mt::Transport, public mt::ContinuousTransport
{
public:
    std::unique_ptr<mt::StreamPublisher> stream_publisher(const mt::Connection&, const mt::StreamConfig&) override
    {
        return std::make_unique<StreamPub>();
    }
    std::unique_ptr<mt::StreamSubscriber> stream_subscriber(const mt::Connection&,
                                                            const std::string&,
                                                            const mt::StreamConfig&) override
    {
        return std::make_unique<StreamSub>();
    }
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
extern "C" const mt::PluginApi* isaac_media_transport_plugin_v5()
{
    fail_if_requested("MOCK_THROW_ENTRY");
    static mt::PluginApi api{ 5,
                              []() -> mt::Transport*
                              {
                                  fail_if_requested("MOCK_THROW_CREATE");
                                  return new Transport;
                              },
                              [](mt::Transport* p) { delete p; } };
    api.version = std::getenv("MOCK_BAD_ABI") ? 99 : 5;
    return &api;
}
extern "C" const mt::StreamPluginApi* isaac_media_transport_streams_v1()
{
    static mt::StreamPluginApi api{ 1, sizeof(mt::StreamPluginApi),
                                    [](mt::Transport* p) -> mt::ContinuousTransport*
                                    {
                                        fail_if_requested("MOCK_THROW_STREAM");
                                        return dynamic_cast<mt::ContinuousTransport*>(p);
                                    } };
    api.version = std::getenv("MOCK_BAD_STREAM_ABI") ? 99 : 1;
    return &api;
}
