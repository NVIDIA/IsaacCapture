// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <media_codec/encoder.hpp>
#include <media_profiling/video_timing.hpp>
#include <media_transport/provider.hpp>
#include <tcp/tcp_socket.hpp>

#include <chrono>
#include <iostream>
#include <thread>
namespace mt = isaaccapture::media_transport;
using namespace std::chrono_literals;
void check(bool condition, const char* reason)
{
    if (!condition)
        throw std::runtime_error(reason);
}
template <class F>
void rejects(F f)
{
    bool caught = false;
    try
    {
        f();
    }
    catch (const std::exception&)
    {
        caught = true;
    }
    check(caught, "Expected rejection");
}
template <class F>
void wait(F condition)
{
    const auto end = std::chrono::steady_clock::now() + 3s;
    while (!condition())
    {
        check(std::chrono::steady_clock::now() < end, "Timed out");
        std::this_thread::sleep_for(5ms);
    }
}
// A peer must announce a supported protocol and codec before any decoder is opened.
void reject_video_ack(std::uint8_t version, std::uint8_t codec)
{
    auto listener = core::TcpSocket::listen({ "127.0.0.1", 0 }, 1);
    const auto port = listener.local_port();
    std::exception_ptr worker_error;
    std::jthread worker(
        [&]
        {
            try
            {
                auto socket = listener.accept(2s);
                check(socket.valid(), "Test connection");
                std::uint8_t hello_header[12];
                check(socket.recv_all(hello_header, sizeof hello_header, 2s) == core::RecvResult::Ok, "Test hello");
                const auto length = (unsigned(hello_header[8]) << 24) | (unsigned(hello_header[9]) << 16) |
                                    (unsigned(hello_header[10]) << 8) | hello_header[11];
                check(length <= 1024, "Bounded hello");
                std::vector<std::uint8_t> hello(length);
                check(socket.recv_all(hello.data(), hello.size(), 2s) == core::RecvResult::Ok, "Test hello body");
                const std::uint8_t ack[] = { 'M', 'B', 'T', 'C', 0, version, 0, 4, 0, 0, 0, 1, codec };
                check(socket.send_all(ack, sizeof ack), "Test ack");
            }
            catch (...)
            {
                worker_error = std::current_exception();
            }
        });
    mt::Provider sink;
    rejects([&] { sink.subscriber({ "tcp://127.0.0.1:" + std::to_string(port) + "/viewer", {} }, "camera", "cam"); });
    worker.join();
    if (worker_error)
        std::rethrow_exception(worker_error);
}
int main(int argc, char** argv)
{
    try
    {
        reject_video_ack(1, 1);
        reject_video_ack(2, 255);
        auto reserve = core::TcpSocket::listen({ "127.0.0.1", 0 }, 8);
        const auto port = reserve.local_port();
        reserve.close();
        const std::string endpoint = "127.0.0.1:" + std::to_string(port);
        const mt::Connection server{ "tcp-listen://" + endpoint + "/camera", {} },
            client{ "tcp://" + endpoint + "/viewer", {} };
        mt::Provider source, sink;
        check(source.capabilities()->supports(mt::Capability::H264Publish), "Publishing capability");
        check(!source.capabilities()->supports(mt::Capability::LossyMessages), "No false lossy claim");
        rejects([&] { source.publisher({ "tcp://localhost:1/a", {} }, { "left", 64, 48 }); });
        rejects([&] { source.publisher({ server.url, "secret" }, { "left", 64, 48 }); });
        const auto codec = argc > 1 ? mt::parse_codec(argv[1]) : mt::VideoCodec::H264;
        rejects(
            [&] {
                source.publisher(server, { "invalid", 64, 48, 30, 1000000, static_cast<mt::VideoCodec>(255) });
            });
        auto left = source.publisher(server, { "left", 64, 48, 30, 1000000, codec });
        auto right = source.publisher({ "tcp-listen://127.0.0.1:0" + std::to_string(port) + "/camera", {} },
                                      { "right", 64, 48, 30, 1000000, codec });
        rejects([&] { source.publisher(server, { "left", 64, 48 }); });
        rejects([&] { sink.subscriber(client, "wrong-identity", "left"); });
        // An incomplete Hello must not serialize every subsequent handshake.
        auto idle_hello = core::TcpSocket::connect({ "127.0.0.1", port }, 1s);
        const std::uint8_t partial[]{ 'M' };
        idle_hello.send_all(partial, sizeof partial);
        const auto handshake_start = std::chrono::steady_clock::now();
        auto l = sink.subscriber(client, "camera", "left");
        check(std::chrono::steady_clock::now() - handshake_start < 1s, "Idle handshake blocked healthy viewer");
        idle_hello.close();
        auto r = sink.subscriber(client, "camera", "right");
        auto outbound = source.messages(server, { "viewer", "binary", 4 });
        auto inbound = sink.messages(client, { "camera", "binary", 4 });
        rejects([&] { inbound->send({ 1 }, mt::Delivery::Lossy); });
        const std::vector<std::uint8_t> payload{ 0, 255, 13, 10 };
        outbound->send(payload, mt::Delivery::Reliable);
        inbound->send(payload, mt::Delivery::Reliable);
        wait([&] { return inbound->stats().accepted == 1 && outbound->stats().accepted == 1; });
        check(inbound->take()->payload == payload && outbound->take()->payload == payload, "Binary roundtrip");
        core::camera::StreamDescription stream;
        stream.width = 64;
        stream.height = 48;
        stream.pixel_format = core::camera::PixelFormat::GRAY8;
        stream.plane_count = 1;
        stream.planes[0] = { 0, 64 };
        stream.slot_bytes = 64 * 48;
        std::vector<std::byte> pixels(64 * 48, std::byte{ 128 });
        core::camera::ImageView image;
        image.stream = &stream;
        image.data = pixels;
        EncoderOptions options;
        options.codec = codec;
        auto encoder = make_encoder("software", 64, 48, 30, 1000000, false, options);
        encoder->prepare_input(image);
        auto data = encoder->encode(1234, true);
        mt::EncodedFrame frame;
        frame.data = data;
        frame.keyframe = encoder->keyframe(data);
        check(frame.keyframe, "Encoder random-access frame");
        frame.frame_id = 7;
        frame.timestamp_us = 1234;
        const auto now = timing::now();
        frame.timing = mt::FrameTiming{ { now, now, now, now, now, now }, 99 };
        check(left->feedback().keyframe_requested && right->feedback().keyframe_requested, "Late join IDR request");
        check(left->publish(frame) && right->publish(frame), "Publish");
        std::optional<mt::DecodedFrame> a, b;
        wait(
            [&]
            {
                if (!a)
                    a = l->take();
                if (!b)
                    b = r->take();
                return a && b;
            });
        check(a->frame_id == 7 && b->frame_id == 7 && a->sender_timestamp_us == 1234, "Stereo identity");
        check(a->timing && a->timing->boot_id == 99 && a->timing->sender_ns[0] == now, "Timing preserved");
        check(a->width == 64 && a->height == 48 && a->pixels.get()[3] == 255, "Decoded RGBA");
        // Malformed/oversized handshake must not poison existing channels.
        {
            auto bad = core::TcpSocket::connect({ "127.0.0.1", port }, 1s);
            const std::uint8_t header[]{ 'M', 'B', 'T', 'C', 0, 2, 0, 1, 255, 255, 255, 255 };
            bad.send_all(header, sizeof header);
        }
        left->publish(frame);
        wait([&] { return l->stats().received >= 2; });
        // A replacement subscriber requests a fresh keyframe; the old session terminates.
        auto replacement = sink.subscriber(client, "camera", "left");
        check(left->feedback().keyframe_requested, "Reconnect IDR request");
        left->publish(frame);
        std::optional<mt::DecodedFrame> again;
        wait(
            [&]
            {
                again = replacement->take();
                return bool(again);
            });
        check(again->frame_id == 7, "Reconnect frame");
        auto slow = source.publisher(server, { "slow", 64, 48 });
        auto stalled = core::TcpSocket::connect({ "127.0.0.1", port }, 1s);
        std::vector<std::uint8_t> hello{ 1 };
        auto put32 = [](auto& out, std::uint32_t n)
        {
            for (int shift = 24; shift >= 0; shift -= 8)
                out.push_back(static_cast<std::uint8_t>(n >> shift));
        };
        for (const std::string name : { "slow-viewer", "camera", "slow" })
        {
            put32(hello, name.size());
            hello.insert(hello.end(), name.begin(), name.end());
        }
        std::vector<std::uint8_t> header{ 'M', 'B', 'T', 'C', 0, 2, 0, 1 };
        put32(header, hello.size());
        check(stalled.send_all(header.data(), header.size()) && stalled.send_all(hello.data(), hello.size()),
              "Slow handshake");
        std::uint8_t ack[12];
        check(stalled.recv_all(ack, sizeof ack, 1s) == core::RecvResult::Ok, "Slow handshake ack");
        check(slow->feedback().keyframe_requested, "Initial slow keyframe");
        auto large = frame;
        large.data.resize(8 * 1024 * 1024);
        const auto start = std::chrono::steady_clock::now();
        slow->publish(large);
        large.keyframe = false;
        for (int i = 0; i < 12; ++i)
            slow->publish(large);
        check(std::chrono::steady_clock::now() - start < 2s, "Slow receiver must not block publisher");
        check(slow->feedback().keyframe_requested, "Queue overflow requests IDR");
        check(!slow->publish(large), "Predictive drop must report local rejection");
        slow.reset();
        stalled.close();
        left.reset();
        wait([&] { return replacement->finished(); });
        while (replacement->take())
        {
        }
        replacement.reset();
        l.reset();
        r.reset();
        outbound.reset();
        inbound.reset();
        left.reset();
        right.reset();
        check(a->pixels.get()[3] == 255, "Retained frame lifetime");
        std::cout << "TCP stereo, messages, metadata, reconnect and malformed-record checks passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        if (argc > 1 && std::string(e.what()).starts_with("Software encoding requires FFmpeg with "))
            return 77;
        std::cerr << e.what() << '\n';
        return 1;
    }
}
