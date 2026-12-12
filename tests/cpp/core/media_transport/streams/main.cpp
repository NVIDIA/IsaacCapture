// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <media_transport/provider.hpp>
#include <tcp/tcp_socket.hpp>

#include <chrono>
#include <iostream>
#include <source_location>
#include <thread>
namespace mt = isaaccapture::media_transport;
using namespace std::chrono_literals;
void check(bool v, std::source_location where = std::source_location::current())
{
    if (!v)
        throw std::runtime_error("Stream invariant failed at line " + std::to_string(where.line()));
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
    check(caught);
}
template <class F>
void wait(F f)
{
    auto end = std::chrono::steady_clock::now() + 4s;
    while (!f())
    {
        check(std::chrono::steady_clock::now() < end);
        std::this_thread::sleep_for(2ms);
    }
}
mt::StreamBlock block(std::uint64_t seq, std::size_t size = 3840)
{
    mt::StreamBlock b;
    b.sequence = seq;
    b.capture_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    b.duration_ns = 20000000;
    b.sample_count = 960;
    b.data.assign(size, static_cast<unsigned char>(seq));
    return b;
}
void put(std::vector<std::uint8_t>& out, std::uint64_t value, unsigned bytes = 4)
{
    for (unsigned i = bytes; i; --i)
        out.push_back(value >> ((i - 1) * 8));
}
core::TcpSocket stalled_peer(unsigned port, const std::string& track)
{
    auto socket = core::TcpSocket::connect({ "127.0.0.1", static_cast<std::uint16_t>(port) }, 1s);
    std::vector<std::uint8_t> hello{ 3 };
    for (const auto& name : std::vector<std::string>{ "sink", "source", track })
    {
        put(hello, name.size());
        hello.insert(hello.end(), name.begin(), name.end());
    }
    // The protocol version covers every channel, not only video records.
    std::vector<std::uint8_t> header{ 'M', 'B', 'T', 'C' };
    put(header, 2, 2);
    put(header, 1, 2);
    put(header, hello.size());
    check(socket.send_all(header.data(), header.size()));
    check(socket.send_all(hello.data(), hello.size()));
    std::array<std::uint8_t, 12> reply{};
    check(socket.recv_all(reply.data(), reply.size(), 1s) == core::RecvResult::Ok);
    unsigned length = 0;
    for (unsigned i = 8; i < 12; ++i)
        length = (length << 8) | reply[i];
    check(length < 1024);
    std::vector<std::uint8_t> format(length);
    check(socket.recv_all(format.data(), format.size(), 1s) == core::RecvResult::Ok);
    header = { 'M', 'B', 'T', 'C' };
    put(header, 2, 2);
    put(header, 4, 2);
    put(header, 0);
    check(socket.send_all(header.data(), header.size()));
    check(socket.recv_all(reply.data(), reply.size(), 1s) == core::RecvResult::Ok);
    return socket;
}
int main()
{
    try
    {
        auto reserve = core::TcpSocket::listen({ "127.0.0.1", 0 }, 8);
        auto port = reserve.local_port();
        reserve.close();
        mt::Connection server{ "tcp-listen://127.0.0.1:" + std::to_string(port) + "/source", {} },
            client{ "tcp://127.0.0.1:" + std::to_string(port) + "/sink", {} };
        mt::Provider source, sink;
        mt::StreamConfig c{ "audio", { "audio", "pcm_s16le", 48000, 2 } };
        auto pub = source.stream_publisher(server, c);
        check(!pub->publish(block(1))); // Rejected admission must allow retrying this sequence.
        auto bad = c;
        bad.format.sample_rate = 44100;
        rejects([&] { sink.stream_subscriber(client, "source", bad); });
        auto sub = sink.stream_subscriber(client, "source", c);
        check(pub->publish(block(1)));
        wait([&] { return sub->stats().transferred == 1; });
        auto got = sub->take();
        check(got && got->data == block(1).data && got->sample_count == 960 && got->receive_ns >= got->publish_ns);
        rejects([&] { pub->publish(block(1)); });
        rejects([&] { pub->publish(block(2, mt::max_stream_block_bytes + 1)); });
        check(pub->publish(block(3)));
        wait([&] { return sub->stats().transferred == 2; });
        check(sub->stats().sequence_gaps == 1);
        pub->close();
        wait([&] { return pub->finished(); });
        check(!sub->finished());
        check(sub->take()->sequence == 3);
        wait([&] { return sub->finished(); });
        check(!sub->take());
        rejects([&] { pub->publish(block(4)); });
        pub.reset();
        sub.reset();
        check(got->data.size() == 3840);
        for (auto policy : { mt::StreamOverflow::RejectNewest, mt::StreamOverflow::DropOldest })
        {
            c.name = policy == mt::StreamOverflow::RejectNewest ? "reject" : "oldest";
            auto p = source.stream_publisher(server, c);
            auto bounded = c;
            bounded.capacity = 2;
            bounded.max_queue_bytes = 7680;
            bounded.overflow = policy;
            auto s = sink.stream_subscriber(client, "source", bounded);
            for (unsigned i = 0; i < 10; ++i)
            {
                check(p->publish(block(i)));
                wait([&] { return s->stats().transferred == i + 1; });
            }
            check(s->stats().queued == 2 && s->stats().queued_bytes == 7680 && s->stats().dropped == 8);
            check(s->take()->sequence == (policy == mt::StreamOverflow::RejectNewest ? 0 : 8));
            p->close();
            check(s->take().has_value());
            wait([&] { return s->finished(); });
        }
        c.name = "bytes";
        auto p = source.stream_publisher(server, c);
        auto bounded = c;
        bounded.max_queue_bytes = 10;
        auto s = sink.stream_subscriber(client, "source", bounded);
        check(p->publish(block(0)));
        wait([&] { return s->stats().transferred == 1; });
        check(s->stats().dropped == 1 && !s->take());
        p.reset();
        wait([&] { return s->finished(); });
        rejects([&] { s->take(); });
        bad = c;
        bad.capacity = 0;
        rejects([&] { source.stream_publisher(server, bad); });
        bad = c;
        bad.format.channels = 0;
        rejects([&] { source.stream_publisher(server, bad); });
        c.name = "stalled";
        c.capacity = 2;
        c.max_queue_bytes = 2 * mt::max_stream_block_bytes;
        c.overflow = mt::StreamOverflow::DropOldest;
        auto pressure = source.stream_publisher(server, c);
        auto slow = stalled_peer(port, c.name);
        std::this_thread::sleep_for(10ms);
        const auto begin = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < 80; ++i)
            pressure->publish(block(i, mt::max_stream_block_bytes));
        check(std::chrono::steady_clock::now() - begin < 5s);
        check(pressure->stats().dropped > 0 && pressure->stats().queued <= 2 &&
              pressure->stats().queued_bytes <= c.max_queue_bytes);
        slow.shutdown();
        pressure->close();
        bool failed = false;
        wait(
            [&]
            {
                try
                {
                    return pressure->finished();
                }
                catch (const std::exception&)
                {
                    failed = true;
                    return true;
                }
            });
        check(failed);
        std::cout << "Continuous stream roundtrip, formats, bounded overflow, EOS and disconnect: passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
