// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <media_transport/transport.hpp>
#include <sys/socket.h>
#include <sys/un.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <poll.h>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
void require(bool value)
{
    if (!value)
    {
        throw std::runtime_error("RTP subscriber test failed");
    }
}

void test(bool malformed)
{
    char directory[] = "/tmp/media-livekit-test-XXXXXX";
    require(mkdtemp(directory) != nullptr);
    const auto path = std::string(directory) + "/video.sock";
    const int listener = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    require(listener >= 0);

    struct Cleanup
    {
        int fd;
        std::string path;
        std::string directory;

        ~Cleanup()
        {
            close(fd);
            unlink(path.c_str());
            if (!directory.empty())
                rmdir(directory.c_str());
        }
    } cleanup{ listener, path, directory };

    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
    require(bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    require(listen(listener, 1) == 0);
    std::exception_ptr server_error;
    std::jthread server(
        [&]
        {
            try
            {
                pollfd ready{ listener, POLLIN, 0 };
                require(poll(&ready, 1, 3000) == 1);
                const int client = accept(listener, nullptr, nullptr);
                require(client >= 0);
                Cleanup connection{ client, "", "" };
                timeval timeout{ 3, 0 };
                setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
                std::string request;
                while (std::count(request.begin(), request.end(), '\n') < 2)
                {
                    char value;
                    require(recv(client, &value, 1, 0) == 1);
                    request += value;
                }
                require(request == "publisher\nhead/left\n");
                std::vector<std::uint8_t> wire(40 + 36 + 3);
                const auto put = [&](std::size_t offset, std::uint64_t value, unsigned bytes)
                {
                    for (unsigned i = 0; i < bytes; ++i)
                    {
                        wire[offset + i] = value >> (i * 8);
                    }
                };
                std::memcpy(wire.data(), "MBR1", 4);
                put(4, 3, 4);
                put(8, 5, 4);
                put(16, 123, 8);
                put(32, malformed ? 37 : 36, 4);
                std::memcpy(wire.data() + 40, "MVC2", 4);
                put(44, 640, 4);
                put(48, 480, 4);
                put(52, 30, 4);
                put(56, 15000000, 4);
                put(60, 0x100000002ULL, 8);
                put(68, 7654, 8);
                wire[76] = 1;
                wire[77] = 2;
                wire[78] = 3;
                require(send(client, wire.data(), wire.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(wire.size()));
                if (!malformed)
                {
                    char key;
                    require(recv(client, &key, 1, 0) == 1 && key == 'K');
                    put(60, 0x100000003ULL, 8);
                    put(68, 7655, 8);
                    require(send(client, wire.data(), wire.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(wire.size()));
                }
            }
            catch (...)
            {
                server_error = std::current_exception();
            }
        });
    auto transport = core::media_transport::make_transport("livekit");
    std::unique_ptr<core::media_transport::Subscriber> subscriber;
    core::media_transport::EncodedFrame frame;
    bool ready = false;
    bool rejected = false;
    try
    {
        subscriber = transport->subscriber({ "unix:" + path, "" }, "publisher", "head/left");
        ready = subscriber->next(frame, std::chrono::seconds(3));
    }
    catch (const std::runtime_error& error)
    {
        rejected = std::string(error.what()) == "Invalid RTP access unit or missing video descriptor";
    }
    if (!malformed)
    {
        require(!rejected);
        require(subscriber->config().width == 640 && subscriber->config().height == 480 &&
                subscriber->config().bitrate_bps == 15000000);
        require(ready && frame.generation == 7654 && frame.sequence == 0x100000002ULL && frame.capture_ns == 123000 &&
                frame.keyframe && frame.data == std::vector<std::uint8_t>({ 1, 2, 3 }));
        subscriber->request_keyframe();
        bool restarted = false;
        try
        {
            subscriber->next(frame, std::chrono::seconds(1));
        }
        catch (const std::runtime_error& error)
        {
            restarted = std::string(error.what()) == "LiveKit publication restarted; reconnect the camera group";
        }
        require(restarted);
    }
    server.join();
    if (server_error)
    {
        std::rethrow_exception(server_error);
    }
    require(rejected == malformed);
}
}

int main()
{
    test(false);
    test(true);
}
