// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0
#include <media_transport/transport.hpp>
#include <tcp/tcp_socket.hpp>

#include <iostream>
#include <stdexcept>
#include <thread>
namespace mt = core::media_transport;
using namespace std::chrono_literals;

void require(bool value)
{
    if (!value)
    {
        throw std::runtime_error("Video transport contract failed");
    }
}

int main()
{
    try
    {
        auto reservation = core::TcpSocket::listen({ "127.0.0.1", 0 }, 1);
        const auto port = reservation.local_port();
        reservation.close();
        auto transport = mt::make_transport("tcp");
        const auto address = "127.0.0.1:" + std::to_string(port);
        const mt::Connection server{ "tcp-listen://" + address + "/camera", "" };
        const mt::Connection client{ "tcp://" + address + "/viewer", "" };
        for (auto codec : { mt::VideoCodec::H264, mt::VideoCodec::HEVC, mt::VideoCodec::AV1 })
        {
            const mt::VideoConfig config{ "left", 320, 240, 30, 4000000, codec };
            auto pub = transport->publisher(server, config);
            auto sub = transport->subscriber(client, "camera", "left");
            require(sub->config().codec == codec);
            require(!sub->next(1ms));
            require(pub->feedback().keyframe_requested);
            require(!pub->publish({ { 1, 2, 3 }, 123, 1, false }));
            require(pub->publish({ { 1, 2, 3 }, 123, 2, true }));
            const auto frame = sub->next(1s);
            require(frame && frame->sequence == 2 && frame->capture_ns == 123 &&
                    frame->data == std::vector<std::uint8_t>({ 1, 2, 3 }));
            mt::EncodedFrame reusable;
            bool recycled = false;
            for (unsigned i = 0; i < 32; ++i)
            {
                reusable.data.assign(65536, static_cast<std::uint8_t>(i));
                reusable.sequence = i + 3;
                reusable.generation = 123456;
                reusable.keyframe = true;
                require(pub->publish(std::move(reusable)));
                recycled = recycled || reusable.data.capacity() >= 65536;
                // Refill returned storage before reading: it must not alias an in-flight frame.
                reusable.data.assign(65536, 255);
                const auto received = sub->next(1s);
                require(received && received->generation == 123456 && received->sequence == i + 3 &&
                        received->data == std::vector<std::uint8_t>(65536, static_cast<std::uint8_t>(i)));
            }
            require(recycled);
            sub->request_keyframe();
            bool requested = false;
            for (int i = 0; i < 100 && !requested; ++i)
            {
                requested = pub->feedback().keyframe_requested;
                std::this_thread::sleep_for(5ms);
            }
            require(requested);
            pub.reset();
            bool disconnected = false;
            try
            {
                sub->next(1s);
            }
            catch (const std::exception&)
            {
                disconnected = true;
            }
            require(disconnected);
        }
        std::cout << "Encoded TCP handshake, payload, feedback and disconnect passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
