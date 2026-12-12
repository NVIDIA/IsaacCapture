// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <media_codec/decoder.hpp>
#include <media_codec/encoder.hpp>
#include <media_profiling/clock.hpp>
#include <media_profiling/video_timing.hpp>

#include <iostream>
#include <stdexcept>
namespace mt = isaaccapture::media_transport;
void check(bool value)
{
    if (!value)
        throw std::runtime_error("Shared codec/profiling invariant failed");
}
int main()
{
    try
    {
        using namespace isaaccapture::media_profiling;
        const std::vector<ClockSample> probes{ { 1000000000, 1002000000, 1011000000 },
                                               { 1100000000, 1102000000, 1111000000 } };
        const auto offset = qualify(probes, 1050000000);
        check(offset && offset->value == 10000000 && offset->uncertainty < 2000000);
        check(!qualify(probes, 1200000000)); // Never extrapolate without a later probe.
        auto with_invalid = probes;
        with_invalid.push_back({});
        check(qualify(with_invalid, 1050000000).has_value());
        auto bad = probes;
        bad[1].remote += 100000000;
        check(!qualify(bad, 1050000000));
        core::camera::StreamDescription stream;
        stream.width = 64;
        stream.height = 48;
        stream.pixel_format = core::camera::PixelFormat::GRAY8;
        // Synthetic ImageView fixtures must describe planes as well as dimensions.
        stream.plane_count = 1;
        stream.slot_bytes = 64 * 48;
        stream.planes[0] = { 0, 64 };
        std::vector<std::byte> pixels(64 * 48, std::byte{ 128 });
        core::camera::ImageView image;
        image.stream = &stream;
        image.data = pixels;
        auto encoder = make_encoder("software", 64, 48, 30, 1000000);
        std::shared_ptr<const std::uint8_t> retained;
        {
            EncodedDecoder decoder(false);
            for (unsigned i = 0; i < 4; ++i)
            {
                encoder->prepare_input(image);
                EncodedEvent event;
                event.encoded_payload = encoder->encode(1000 + i * 33333, i == 0);
                event.encoded_keyframe = i == 0;
                event.native_available_ns = timing::now();
                mt::FrameTiming marks{ { 1, 2, 3, 4, 5, 6 }, 42 };
                const auto bytes = timing::envelope(i, timing::pack(marks));
                check(timing::access_unit_sequence(bytes) == i);
                event.metadata = EncodedMetadata{ i, 1000 + i * 33333, bytes };
                mt::DecodedFrame frame;
                std::uint64_t begin = timing::now();
                check(decoder.decode(event, begin, frame));
                check(frame.width == 64 && frame.height == 48 && frame.memory == mt::DecodedFrame::Memory::HostRgba);
                // Decoder correlates metadata in event; the subscriber stamps the final delivery frame.
                check(event.metadata && event.metadata->frame_id == i &&
                      event.metadata->user_timestamp_us == 1000 + i * 33333);
                const auto decoded_marks = timing::unpack(*event.metadata->user_data);
                check(decoded_marks && decoded_marks->boot_id == 42 && decoded_marks->sender_ns == marks.sender_ns);
                check(begin >= event.native_available_ns);
                retained = frame.pixels;
            }
        }
        check(retained && retained.get()[3] == 255);
        check(!timing::unpack({ 'M', 'B', 'T', 1 }));
        std::cout << "Shared H264 roundtrip, retained pixels, timing and clock qualification passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
