// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <media_transport/messages.hpp>

#include <atomic>
#include <iostream>
#include <stdexcept>
#include <thread>
namespace mt = isaaccapture::media_transport;
void check(bool ok)
{
    if (!ok)
        throw std::runtime_error("Message contract check failed");
}
template <class F>
void rejects(F operation)
{
    bool rejected = false;
    try
    {
        operation();
    }
    catch (const std::invalid_argument&)
    {
        rejected = true;
    }
    check(rejected);
}
int main()
{
    try
    {
        rejects([] { mt::MessageInbox inbox({ "", "topic" }); });
        rejects([] { mt::MessageInbox inbox({ "peer", "topic", 0 }); });
        rejects([] { mt::MessageInbox inbox({ "peer", "topic", 1025 }); });
        rejects([] { mt::MessageInbox inbox({ std::string(257, 'x'), "topic" }); });
        rejects([] { mt::MessageInbox inbox({ "peer", std::string("a\0b", 3) }); });
        rejects([] { mt::validate_payload({}, mt::Delivery::Reliable); });
        rejects([] { mt::validate_payload(std::vector<std::uint8_t>(1025), mt::Delivery::Reliable); });
        rejects([] { mt::validate_payload({ 1 }, static_cast<mt::Delivery>(99)); });
        mt::validate_payload(std::vector<std::uint8_t>(1024), mt::Delivery::Lossy);
        mt::MessageInbox inbox({ "peer", "topic", 2 });
        std::vector<std::uint8_t> bytes{ 0, 255, 42 };
        inbox.push("other", "topic", bytes, mt::Delivery::Reliable);
        inbox.push("peer", "other", bytes, mt::Delivery::Reliable);
        inbox.push("peer", "topic", bytes, mt::Delivery::Reliable);
        bytes[0] = 19;
        inbox.push("peer", "topic", bytes, mt::Delivery::Lossy);
        inbox.push("peer", "topic", { 7 }, mt::Delivery::Reliable);
        auto stats = inbox.stats();
        check(stats.queued == 2 && stats.accepted == 2 && stats.dropped == 1 && stats.filtered == 2);
        auto first = inbox.take(), second = inbox.take();
        check(first && first->payload[0] == 0 && first->payload[1] == 255 && first->sender == "peer");
        check(second && second->payload[0] == 19 && second->delivery == mt::Delivery::Lossy);
        check(!inbox.take() && inbox.stats().queued == 0);
        inbox.push("peer", "topic", {}, mt::Delivery::Reliable);
        inbox.push("peer", "topic", std::vector<std::uint8_t>(1025), mt::Delivery::Reliable);
        check(inbox.stats().dropped == 3);
        std::atomic<bool> done = false;
        std::thread producer(
            [&]
            {
                for (int i = 0; i < 10000; ++i)
                    inbox.push("peer", "topic", { 42 }, mt::Delivery::Reliable);
                done = true;
            });
        std::size_t consumed = 0;
        while (!done || inbox.stats().queued)
        {
            if (inbox.take())
                ++consumed;
            std::this_thread::yield();
        }
        producer.join();
        stats = inbox.stats();
        check(stats.accepted - 2 == consumed && stats.accepted + stats.dropped == 10005);
        std::cout << "Message bounds, filtering, FIFO, binary ownership and concurrent delivery: passed\n";
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
