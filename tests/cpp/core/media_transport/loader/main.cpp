// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <media_transport/transport.hpp>
#ifdef MEDIA_TRANSPORT_TEST_PROVIDER
#    include <media_transport/provider.hpp>
#endif

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
namespace mt = isaaccapture::media_transport;
void check(bool condition)
{
    if (!condition)
        throw std::runtime_error("Transport loader invariant failed");
}
template <class F>
void rejects(F f, const std::string& expected = "")
{
    bool rejected = false;
    try
    {
        f();
    }
    catch (const std::exception& error)
    {
        check(std::string(error.what()).find(expected) != std::string::npos);
        rejected = true;
    }
    check(rejected);
}
template <class Loader>
void exercise(char** argv)
{
    {
        Loader provider(argv[3]);
        check(provider.capabilities().has_value());
        check(provider.capabilities()->supports(mt::Capability::HostRgbaReceive));
        check(!provider.capabilities()->supports(mt::Capability::CudaNv12Receive));
        rejects([&] { provider.publisher({}, {}); }, "does not support h264 publishing");
        mt::VideoConfig hevc;
        hevc.codec = mt::VideoCodec::HEVC;
        rejects([&] { provider.publisher({}, hevc); }, "does not support hevc publishing");
        hevc.codec = mt::VideoCodec::AV1;
        rejects([&] { provider.publisher({}, hevc); }, "does not support av1 publishing");
        rejects([&] { provider.messages({}, {}); }, "does not support opaque messaging");
        mt::Connection gpu;
        gpu.gpu_decode = true;
        rejects([&] { provider.subscriber(gpu, "publisher", "track"); },
                "does not support the requested receive memory type");
    }
    check(setenv("MOCK_RELIABLE_ONLY", "1", 1) == 0);
    {
        Loader provider(argv[3]);
        auto session = provider.messages({}, { "peer", "topic" });
        session->send({ 1 }, mt::Delivery::Reliable);
        rejects([&] { session->send({ 1 }, mt::Delivery::Lossy); }, "delivery mode");
    }
    unsetenv("MOCK_RELIABLE_ONLY");
    check(setenv("MOCK_BAD_CAPS", "1", 1) == 0);
    rejects([&] { Loader invalid(argv[3]); });
    unsetenv("MOCK_BAD_CAPS");
    std::filesystem::remove(argv[2]);
    check(setenv("MOCK_DESTROYED", argv[2], 1) == 0);
    rejects([] { Loader invalid("relative.so"); });
    rejects([] { Loader invalid("/no/such/transport-plugin.so"); });
    check(setenv("MOCK_BAD_ABI", "1", 1) == 0);
    rejects([&] { Loader invalid(argv[1]); });
    unsetenv("MOCK_BAD_ABI");
    for (const char* stage : { "MOCK_THROW_ENTRY", "MOCK_THROW_CREATE" })
    {
        check(setenv(stage, "1", 1) == 0);
        for (const bool unknown : { false, true })
        {
            if (unknown)
                check(setenv("MOCK_THROW_UNKNOWN", "1", 1) == 0);
            bool translated = false;
            try
            {
                Loader invalid(argv[1]);
            }
            catch (const std::runtime_error& error)
            {
                const std::string text = error.what();
                translated = text.find(unknown ? "non-standard" : "mock provider failure") != std::string::npos;
            }
            check(translated);
            unsetenv("MOCK_THROW_UNKNOWN");
        }
        unsetenv(stage);
    }
    check(setenv("MOCK_BAD_STREAM_ABI", "1", 1) == 0);
    rejects([&] { Loader invalid(argv[1]); });
    unsetenv("MOCK_BAD_STREAM_ABI");
    check(setenv("MOCK_THROW_STREAM", "1", 1) == 0);
    rejects([&] { Loader invalid(argv[1]); });
    unsetenv("MOCK_THROW_STREAM");
    check(std::filesystem::exists(argv[2]));
    std::filesystem::remove(argv[2]);
    std::shared_ptr<mt::StreamPublisher> continuous_publisher;
    std::shared_ptr<mt::StreamSubscriber> continuous_subscriber;
    const mt::StreamConfig stream_config{ "audio", { "audio", "pcm_s16le", 48000, 2 } };
    {
        Loader provider(argv[1]);
        continuous_publisher = provider.stream_publisher({}, stream_config);
        continuous_subscriber = provider.stream_subscriber({}, "peer", stream_config);
    }
    check(!std::filesystem::exists(argv[2]));
    continuous_publisher->close();
    check(continuous_publisher->finished());
    auto sample = continuous_subscriber->take();
    continuous_publisher.reset();
    check(!std::filesystem::exists(argv[2]));
    continuous_subscriber.reset();
    check(std::filesystem::exists(argv[2]));
    check(sample->data == std::vector<std::uint8_t>({ 0, 255, 42 }));
    std::filesystem::remove(argv[2]);
    {
        Loader legacy(argv[3]);
        rejects([&] { legacy.stream_publisher({}, stream_config); });
    }
    std::shared_ptr<mt::MessageSession> messages;
    {
        Loader plugin(argv[1]);
        check(!plugin.capabilities());
        rejects([&] { plugin.messages({}, {}); });
        messages = plugin.messages({}, { "peer", "topic" });
    }
    check(!std::filesystem::exists(argv[2]));
    rejects([&] { messages->send({}, mt::Delivery::Reliable); });
    rejects([&] { messages->send(std::vector<std::uint8_t>(mt::max_message_bytes + 1), mt::Delivery::Reliable); });
    rejects([&] { messages->send({ 1 }, static_cast<mt::Delivery>(99)); });
    messages->send({ 0, 255, 42 }, mt::Delivery::Reliable);
    auto message = messages->take();
    std::weak_ptr<mt::MessageSession> observer = messages;
    messages.reset();
    check(std::filesystem::exists(argv[2]));
    check(observer.expired());
    observer.reset();
    check(message && message->payload == std::vector<std::uint8_t>({ 0, 255, 42 }));
    std::filesystem::remove(argv[2]);
    std::shared_ptr<mt::Subscriber> subscriber;
    {
        Loader plugin(argv[1]);
        check(!plugin.capabilities());
        rejects([&] { plugin.publisher({}, {}); });
        subscriber = plugin.subscriber({}, "publisher", "track");
    }
    check(!std::filesystem::exists(argv[2]));
    setenv("MOCK_SHORT_FRAME", "1", 1);
    rejects([&] { subscriber->take(); });
    unsetenv("MOCK_SHORT_FRAME");
    auto frame = subscriber->take();
    check(frame && frame->pixels.get()[0] == 42);
    subscriber.reset();
    check(!std::filesystem::exists(argv[2]));
    check(frame->pixels.get()[0] == 42);
    frame.reset();
    check(std::filesystem::exists(argv[2]));
    std::filesystem::remove(argv[2]);
}
int main(int argc, char** argv)
{
    try
    {
        check(argc == 4);
        exercise<mt::Plugin>(argv);
#ifdef MEDIA_TRANSPORT_TEST_PROVIDER
        exercise<mt::Provider>(argv);
        mt::Provider baseline;
        check(baseline.capabilities()->supports(mt::Capability::H264Publish));
        rejects([&] { baseline.publisher({ "wss://127.0.0.1:8443", {} }, {}); });
#endif
        std::cout << "Transport selection, capability checks and retained frame lifetime: passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
