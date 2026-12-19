// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <log_bridge/logger.hpp>
#include <media_transport/transport.hpp>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace mt = core::media_transport;
using namespace std::chrono_literals;

namespace
{
// Generated gray 320x240 Annex-B frames; encoder-info SEI omitted.
constexpr char fixture[] =
    "\x00\x00\x00\x01\x67\x42\xc0\x0d\xda\x05\x07\xec\x04\x40\x00\x00\x03\x00\x40\x00"
    "\x00\x0f\x23\xc5\x0a\xa8\x00\x00\x00\x01\x68\xce\x0f\xc8\x00\x00\x00\x01\x65\x88"
    "\x84\x3a\x26\x28\x0c\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c"
    "\x9c\x9c\x9c\x9d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5e\x00\x00\x00\x01\x65\x03\x28\x88\x43\xa2\x62\x80\xc9\xc9\xc9\xc9"
    "\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xe0\x00\x00\x00\x01"
    "\x65\x01\x92\x22\x10\xe8\x98\xa0\x32\x72\x72\x72\x72\x72\x72\x72\x72\x72\x72\x72"
    "\x72\x72\x72\x72\x72\x72\x72\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x78";
constexpr char delta[] =
    "\x00\x00\x00\x01\x41\x9a\x20\x26\x80\xcb\x00\x00\x00\x01\x41\x03\x29\xa2\x02\x68"
    "\x0c\xb0\x00\x00\x00\x01\x41\x01\x92\x68\x80\x9a\x03\x2c";

std::string token(const char* path)
{
    std::ifstream file(path);
    std::string value;
    if (!std::getline(file, value) || value.empty())
    {
        throw std::runtime_error("Cannot read integration token file");
    }
    return value;
}

void require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}
}

int main()
{
    const auto* url = std::getenv("MEDIA_LIVEKIT_TEST_URL");
    const auto* pub_file = std::getenv("MEDIA_LIVEKIT_TEST_PUBLISH_TOKEN_FILE");
    const auto* sub_file = std::getenv("MEDIA_LIVEKIT_TEST_SUBSCRIBE_TOKEN_FILE");
    if (!url || !pub_file || !sub_file)
    {
        return 77;
    }
    try
    {
        auto transport = mt::make_transport("livekit");
        const mt::Connection publishing{ url, token(pub_file) };
        const mt::Connection receiving{ url, token(sub_file) };
        const std::vector<std::uint8_t> expected(fixture, fixture + sizeof(fixture) - 1);
        // The complete AU is static: no camera, GPU or encoder is required by this test.
        for (std::uint64_t generation : { 7, 8 })
        {
            auto publisher = transport->publisher(publishing, { "head/left", 320, 240, 30, 1000000 });
            auto subscriber = transport->subscriber(receiving, "bridge-test-publisher", "head/left");
            mt::EncodedFrame output;
            require(!subscriber->next(output, 100ms), "Silent publisher unexpectedly produced video");
            bool rejected_empty = false;
            try
            {
                publisher->publish({});
            }
            catch (const std::invalid_argument&)
            {
                rejected_empty = true;
            }
            require(rejected_empty, "Publisher accepted an empty AU");
            subscriber->request_keyframe();
            unsigned received = 0;
            const auto deadline = std::chrono::steady_clock::now() + 20s;
            std::uint64_t previous = 0;
            std::uint64_t sequence = (1ULL << 32);
            for (; received < 10 && std::chrono::steady_clock::now() < deadline; ++sequence)
            {
                (void)publisher->feedback();
                mt::EncodedFrame frame;
                frame.data.assign(fixture, fixture + sizeof(fixture) - 1);
                frame.capture_ns = 123456000 + sequence * 1000;
                frame.sequence = sequence;
                frame.generation = generation;
                frame.keyframe = true;
                require(publisher->publish(std::move(frame)), "Publisher rejected a valid AU");
                if (subscriber->next(output, 33ms))
                {
                    require(output.keyframe, "Keyframe flag was lost");
                    require(output.sequence >= (1ULL << 32) && output.sequence > previous,
                            "Sequence was truncated or reordered");
                    require(output.capture_ns == 123456000 + output.sequence * 1000, "Capture timestamp was lost");
                    require(output.generation == generation, "Publication generation was lost");
                    require(subscriber->config().width == 320 && subscriber->config().height == 240,
                            "Publisher descriptor was lost");
                    require(output.data == expected, "Encoded payload changed across the SFU");
                    previous = output.sequence;
                    ++received;
                }
            }
            require(received == 10, "Timed out receiving published frames");
            // Repeated IDRs can suppress SFU PLI forwarding; keep sending predictive frames while checking feedback.
            (void)publisher->feedback(); // Drain startup requests before testing a fresh round trip.
            bool feedback_seen = false;
            subscriber->request_keyframe();
            const auto feedback_deadline = std::chrono::steady_clock::now() + 3s;
            while (!feedback_seen && std::chrono::steady_clock::now() < feedback_deadline)
            {
                feedback_seen = publisher->feedback().keyframe_requested;
                mt::EncodedFrame probe;
                probe.data.assign(delta, delta + sizeof(delta) - 1);
                probe.sequence = sequence++;
                probe.capture_ns = 123456000 + probe.sequence * 1000;
                probe.generation = generation;
                probe.keyframe = false;
                require(publisher->publish(std::move(probe)), "Publisher rejected feedback probe");
                subscriber->next(output, 33ms);
            }
            require(feedback_seen, "Subscriber keyframe feedback did not reach publisher");
        }
    }
    catch (const std::exception& error)
    {
        isaaccapture::Logger::get("isaaccapture.transport.livekit.integration_test")->error("{}", error.what());
        return 1;
    }
    return 0;
}
