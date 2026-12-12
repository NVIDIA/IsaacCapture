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
int main(int argc, char** argv)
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
        // NVDEC HEVC has a larger minimum width than the CPU decoder.
        stream.width = 320;
        stream.height = 240;
        stream.pixel_format = core::camera::PixelFormat::GRAY8;
        // Synthetic ImageView fixtures must describe planes as well as dimensions.
        stream.plane_count = 1;
        stream.slot_bytes = 320 * 240;
        stream.planes[0] = { 0, 320 };
        std::vector<std::byte> pixels(320 * 240, std::byte{ 128 });
        core::camera::ImageView image;
        image.stream = &stream;
        image.data = pixels;
        EncoderOptions options;
        options.codec = argc > 1 ? mt::parse_codec(argv[1]) : mt::VideoCodec::H264;
        const bool gpu = argc > 2 && std::string(argv[2]) == "gpu";
        auto encoder = make_encoder("software", 320, 240, 30, 1000000, false, options);
        std::shared_ptr<const std::uint8_t> retained;
        {
            EncodedDecoder decoder(gpu, options.codec);
            for (unsigned i = 0; i < 8; ++i)
            {
                encoder->prepare_input(image);
                EncodedEvent event;
                event.encoded_payload = encoder->encode(1000 + i * 33333, i == 0 || i == 4);
                event.encoded_keyframe = encoder->keyframe(event.encoded_payload);
                if (i == 0 || i == 4)
                    check(event.encoded_keyframe);
                if (i == 4)
                    event.discontinuity = true;
                event.native_available_ns = timing::now();
                mt::FrameTiming marks{ { 1, 2, 3, 4, 5, 6 }, 42 };
                const auto bytes = timing::envelope(i, timing::pack(marks));
                check(timing::access_unit_sequence(bytes) == i);
                event.metadata = EncodedMetadata{ i, 1000 + i * 33333, bytes };
                mt::DecodedFrame frame;
                std::uint64_t begin = timing::now();
                if (i == 4)
                {
                    EncodedDecoder late_join(gpu, options.codec);
                    auto copy = event;
                    mt::DecodedFrame joined;
                    auto joined_begin = begin;
                    check(late_join.decode(copy, joined_begin, joined));
                }
                check(decoder.decode(event, begin, frame));
                check(frame.width == 320 && frame.height == 240 &&
                      frame.memory == (gpu ? mt::DecodedFrame::Memory::CudaNv12 : mt::DecodedFrame::Memory::HostRgba));
                // Decoder correlates metadata in event; the subscriber stamps the final delivery frame.
                check(event.metadata && event.metadata->frame_id == i &&
                      event.metadata->user_timestamp_us == 1000 + i * 33333);
                const auto decoded_marks = timing::unpack(*event.metadata->user_data);
                check(decoded_marks && decoded_marks->boot_id == 42 && decoded_marks->sender_ns == marks.sender_ns);
                check(begin >= event.native_available_ns);
                retained = frame.pixels;
            }
        }
        check(retained && (gpu || retained.get()[3] == 255));
        check(!timing::unpack({ 'M', 'B', 'T', 1 }));
        std::cout << "Shared codec roundtrip, retained pixels, timing and clock qualification passed\n";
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
