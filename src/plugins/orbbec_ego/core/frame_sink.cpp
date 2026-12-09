// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "frame_sink.hpp"

#include "diagnostics.hpp"
#include "inc/ego_camera/ego_camera.hpp"
#include "metadata_sink.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace plugins::ego
{

namespace
{
struct CloseFile
{
    void operator()(std::FILE* file) const noexcept
    {
        std::fclose(file);
    }
};

std::invalid_argument existing_output(const std::string& path)
{
    return std::invalid_argument("Ego output already exists; refusing to overwrite: " + path);
}

void remove_empty_output(const std::filesystem::path& path, std::FILE* file) noexcept
{
    struct stat opened_file;
    struct stat current_entry;
    // Keep the descriptor open while checking that the output name still refers to this file.
    if (::fstat(::fileno(file), &opened_file) == 0 && ::lstat(path.c_str(), &current_entry) == 0 &&
        S_ISREG(current_entry.st_mode) && current_entry.st_size == 0 && current_entry.st_dev == opened_file.st_dev &&
        current_entry.st_ino == opened_file.st_ino)
    {
        ::unlink(path.c_str());
    }
}
} // namespace

void detail::validate_stereo_streams(const std::vector<StreamConfig>& streams)
{
    constexpr std::array eyes{ core::OrbbecEgoCameraStream_ColorLeft, core::OrbbecEgoCameraStream_ColorRight };
    if (!std::ranges::is_permutation(streams, eyes, {}, &StreamConfig::camera))
        throw std::invalid_argument("EGO stereo recording requires one ColorLeft stream and one ColorRight stream.");
}

void detail::validate_frame_outputs(const std::vector<StreamConfig>& streams)
{
    std::set<std::filesystem::path> outputs;
    for (const auto& stream : streams)
    {
        const auto& path = stream.output_path;
        if (path.empty())
            throw std::invalid_argument("Ego output path is empty");
        if (std::filesystem::exists(std::filesystem::symlink_status(path)))
            throw existing_output(path);
        if (!outputs.insert(std::filesystem::weakly_canonical(std::filesystem::absolute(path))).second)
            throw std::invalid_argument("Ego outputs refer to the same path: " + path);
    }
}

void validate_stream_config(const StreamConfig& stream, const CaptureConfig& config)
{
    static_cast<void>(config);
    switch (stream.pixel_format)
    {
    case core::OrbbecEgoPixelFormat_Mjpg:
    case core::OrbbecEgoPixelFormat_H264:
    case core::OrbbecEgoPixelFormat_H265:
        return;
    default:
        throw std::invalid_argument("Unsupported Ego pixel format");
    }
}

void validate_resolved_stream_config(const StreamConfig& stream, uint32_t resolved_fps)
{
    const bool encoded = stream.pixel_format == core::OrbbecEgoPixelFormat_H264 ||
                         stream.pixel_format == core::OrbbecEgoPixelFormat_H265;
    if (encoded && resolved_fps > 30)
    {
        throw std::invalid_argument("resolved encoded profile is " + std::to_string(resolved_fps) +
                                    " FPS, but this build certifies encoded recording only through 30 FPS; "
                                    "no profile fallback was attempted");
    }
}

class FrameSink::Impl
{
public:
    Impl(const std::vector<StreamConfig>& streams, std::unique_ptr<IMetadataSink> metadata_sink)
        : metadata_sink_(metadata_sink ? std::move(metadata_sink) : compose_metadata_sinks({}))
    {
        detail::validate_stereo_streams(streams);
        detail::validate_frame_outputs(streams);
        try
        {
            for (const auto& stream : streams)
            {
                auto& writer =
                    writers_.emplace(stream.camera, Writer{ stream.output_path, stream.pixel_format }).first->second;
                const auto parent = writer.output.parent_path();
                if (!parent.empty())
                    std::filesystem::create_directories(parent);

                // Another process may create the output after preflight.
                auto* file = std::fopen(writer.output.c_str(), "wbx");
                if (!file)
                {
                    const int open_error = errno;
                    if (open_error == EEXIST)
                        throw existing_output(stream.output_path);
                    throw std::system_error(
                        open_error, std::generic_category(), "Unable to open encoded output: " + stream.output_path);
                }
                writer.file.reset(file);
                detail::log_info() << "Add stream: " << core::EnumNameOrbbecEgoCameraStream(stream.camera) << " -> "
                                   << stream.output_path << std::endl;
            }
        }
        catch (...)
        {
            for (auto& [_, writer] : writers_)
            {
                if (writer.file)
                    remove_empty_output(writer.output, writer.file.get());
            }
            throw;
        }
    }

    void on_frame(const CapturedFrame& frame, const std::function<void(const CapturedFrame&)>& accepted_frame)
    {
        const auto it = writers_.find(frame.metadata.stream);
        if (it == writers_.end())
        {
            const std::string_view name = core::EnumNameOrbbecEgoCameraStream(frame.metadata.stream);
            throw std::invalid_argument("Ego frame received for unconfigured stream: " +
                                        (name.empty() ? std::to_string(frame.metadata.stream) : std::string(name)));
        }

        const bool sequence_gap =
            it->second.has_sequence && frame.metadata.sequence_number > it->second.last_sequence_number + 1;
        it->second.has_sequence = true;
        it->second.last_sequence_number = frame.metadata.sequence_number;
        auto encoded_data = it->second.remove_ego_timestamp_sei(frame.encoded_data);
        if (encoded_data.empty() || !it->second.accept(encoded_data, sequence_gap))
            return;

        auto* file = it->second.file.get();
        if (!file || std::fwrite(encoded_data.data(), 1, encoded_data.size(), file) != encoded_data.size() ||
            std::ferror(file) != 0)
            throw std::runtime_error("Failed while writing Ego encoded data");

        CapturedFrame recorded{ frame.metadata, std::move(encoded_data), frame.sample_time_local_common_clock_ns,
                                frame.sample_time_raw_device_clock_ns };
        recorded.metadata.encoded_bytes = recorded.encoded_data.size();
        metadata_sink_->on_frame_metadata(recorded);
        if (accepted_frame)
            accepted_frame(recorded);
    }

    void begin_capture_epoch()
    {
        for (auto& [_, writer] : writers_)
            writer.begin_capture_epoch();
    }

    IMetadataSink& metadata_sink()
    {
        return *metadata_sink_;
    }

    void close_media()
    {
        if (media_failed_)
            throw std::runtime_error("Ego media sidecar finalization previously failed");
        std::string failures;
        for (auto& [stream, writer] : writers_)
        {
            if (!writer.file)
                continue;
            auto* file = writer.file.release();
            const bool flush_failed = std::fflush(file) != 0 || std::ferror(file) != 0;
            const bool close_failed = std::fclose(file) != 0;
            if (flush_failed || close_failed)
            {
                if (!failures.empty())
                    failures += "; ";
                failures += std::string(core::EnumNameOrbbecEgoCameraStream(stream));
            }
        }
        if (!failures.empty())
        {
            media_failed_ = true;
            throw std::runtime_error("Failed while finalizing Ego media sidecars: " + failures);
        }
    }

private:
    struct Writer
    {
        std::filesystem::path output;
        core::OrbbecEgoPixelFormat format;
        std::unique_ptr<std::FILE, CloseFile> file{};
        bool parameter_sets_ready = false;
        bool has_vps = false;
        bool has_sps = false;
        bool has_pps = false;
        bool has_sequence = false;
        uint64_t last_sequence_number = 0;

        static size_t start_code_size(const std::vector<uint8_t>& bytes, size_t offset)
        {
            if (offset + 3 <= bytes.size() && bytes[offset] == 0 && bytes[offset + 1] == 0 && bytes[offset + 2] == 1)
                return 3;
            if (offset + 4 <= bytes.size() && bytes[offset] == 0 && bytes[offset + 1] == 0 && bytes[offset + 2] == 0 &&
                bytes[offset + 3] == 1)
                return 4;
            return 0;
        }

        static bool is_ego_timestamp_sei(const std::vector<uint8_t>& bytes,
                                         size_t payload_begin,
                                         size_t payload_end,
                                         core::OrbbecEgoPixelFormat format)
        {
            const auto begin = bytes.begin() + static_cast<std::ptrdiff_t>(payload_begin);
            const auto end = bytes.begin() + static_cast<std::ptrdiff_t>(payload_end);
            static constexpr std::array<uint8_t, 11> kLegacyMarker = { 'O', 'R', 'B', 'B', 'E', 'C',
                                                                       ',', 'E', 'G', 'O', '_' };
            if (std::search(begin, end, kLegacyMarker.begin(), kLegacyMarker.end()) != end)
                return true;

            static constexpr std::string_view kEgo = "EGO";
            static constexpr std::string_view kTimestamp = ",timestamp_us=";
            static constexpr std::string_view kH264Frame = ",frameId=";
            static constexpr std::string_view kH265Frame = ",frame_seq=";
            const auto matches = [&bytes, payload_end](size_t& offset, std::string_view text)
            {
                if (offset + text.size() > payload_end ||
                    !std::equal(text.begin(), text.end(), bytes.begin() + static_cast<std::ptrdiff_t>(offset)))
                {
                    return false;
                }
                offset += text.size();
                return true;
            };
            const auto consume_decimal = [&bytes, payload_end](size_t& offset)
            {
                const size_t first = offset;
                while (offset < payload_end && bytes[offset] >= '0' && bytes[offset] <= '9')
                    ++offset;
                return offset != first;
            };

            for (auto marker = std::search(begin, end, kEgo.begin(), kEgo.end()); marker != end;
                 marker = std::search(marker + 1, end, kEgo.begin(), kEgo.end()))
            {
                size_t offset = static_cast<size_t>(std::distance(bytes.begin(), marker));
                if (!matches(offset, kEgo))
                    continue;
                const size_t digits_begin = offset;
                if (!consume_decimal(offset) || offset - digits_begin != 10 || offset + 2 > payload_end ||
                    bytes[offset] != '_' || (bytes[offset + 1] != 'L' && bytes[offset + 1] != 'R'))
                {
                    continue;
                }
                offset += 2;
                if (!matches(offset, kTimestamp) || !consume_decimal(offset) ||
                    !matches(offset, format == core::OrbbecEgoPixelFormat_H264 ? kH264Frame : kH265Frame) ||
                    !consume_decimal(offset))
                {
                    continue;
                }
                if (offset + 1 == payload_end && bytes[offset] == 0x80)
                    return true;
            }
            return false;
        }

        std::vector<uint8_t> remove_ego_timestamp_sei(const std::vector<uint8_t>& bytes) const
        {
            if (format == core::OrbbecEgoPixelFormat_Mjpg)
                return bytes;

            std::vector<uint8_t> result;
            size_t current = 0;
            while (current < bytes.size())
            {
                const auto code_size = start_code_size(bytes, current);
                if (code_size == 0)
                    return bytes;
                const size_t nal_begin = current + code_size;
                if (nal_begin >= bytes.size())
                    break;
                size_t next = nal_begin;
                while (next < bytes.size() && start_code_size(bytes, next) == 0)
                    ++next;
                const uint8_t nal_type = format == core::OrbbecEgoPixelFormat_H264 ? bytes[nal_begin] & 0x1fU :
                                                                                     (bytes[nal_begin] >> 1U) & 0x3fU;
                const bool is_sei =
                    format == core::OrbbecEgoPixelFormat_H264 ? nal_type == 6 : nal_type == 39 || nal_type == 40;
                if (!is_sei || !is_ego_timestamp_sei(bytes, nal_begin + 1, next, format))
                    result.insert(result.end(), bytes.begin() + static_cast<std::ptrdiff_t>(current),
                                  bytes.begin() + static_cast<std::ptrdiff_t>(next));
                current = next;
            }
            return result;
        }

        bool accept(const std::vector<uint8_t>& bytes, bool sequence_gap)
        {
            if (format == core::OrbbecEgoPixelFormat_Mjpg)
                return true;

            if (sequence_gap)
            {
                // P frames after a missing access unit reference data that is no
                // longer in this elementary stream. Resume from a parameterized IDR.
                parameter_sets_ready = false;
                has_vps = false;
                has_sps = false;
                has_pps = false;
            }

            bool keyframe = false;
            bool picture = false;
            for (size_t offset = 0; offset + 4 < bytes.size();)
            {
                const auto code_size = start_code_size(bytes, offset);
                if (code_size == 0)
                {
                    ++offset;
                    continue;
                }
                const size_t nal_offset = offset + code_size;
                if (nal_offset >= bytes.size())
                    break;
                if (format == core::OrbbecEgoPixelFormat_H264)
                {
                    const uint8_t nal_type = bytes[nal_offset] & 0x1fU;
                    has_sps = has_sps || nal_type == 7;
                    has_pps = has_pps || nal_type == 8;
                    keyframe = keyframe || nal_type == 5;
                    picture = picture || (nal_type >= 1 && nal_type <= 5);
                }
                else
                {
                    const uint8_t nal_type = (bytes[nal_offset] >> 1U) & 0x3fU;
                    has_vps = has_vps || nal_type == 32;
                    has_sps = has_sps || nal_type == 33;
                    has_pps = has_pps || nal_type == 34;
                    keyframe = keyframe || nal_type == 19 || nal_type == 20 || nal_type == 21;
                    picture = picture || nal_type <= 31;
                }
                offset = nal_offset + 1;
            }
            if (!parameter_sets_ready)
                parameter_sets_ready =
                    keyframe && has_sps && has_pps && (format == core::OrbbecEgoPixelFormat_H264 || has_vps);
            // Ego emits a separate SEI-only frame that carries a device timestamp.
            // Timestamp metadata is recorded independently; a standalone SEI is not a
            // decodable elementary-video access unit and must not be appended to media.
            return parameter_sets_ready && picture;
        }

        void begin_capture_epoch()
        {
            parameter_sets_ready = false;
            has_vps = false;
            has_sps = false;
            has_pps = false;
            has_sequence = false;
        }
    };

    std::map<core::OrbbecEgoCameraStream, Writer> writers_;
    std::unique_ptr<IMetadataSink> metadata_sink_;
    bool media_failed_ = false;
};

FrameSink::FrameSink(const std::vector<StreamConfig>& streams, std::unique_ptr<IMetadataSink> metadata_sink)
    : impl_(std::make_unique<Impl>(streams, std::move(metadata_sink)))
{
}

FrameSink::~FrameSink() = default;

void FrameSink::on_frame(const CapturedFrame& frame, const std::function<void(const CapturedFrame&)>& accepted_frame)
{
    impl_->on_frame(frame, accepted_frame);
}

void FrameSink::begin_capture_epoch()
{
    impl_->begin_capture_epoch();
}

IMetadataSink& FrameSink::metadata_sink()
{
    return impl_->metadata_sink();
}

void FrameSink::close_media()
{
    impl_->close_media();
}

void FrameSink::close_metadata()
{
    impl_->metadata_sink().close();
}

std::string FrameSink::metadata_error() const
{
    return impl_->metadata_sink().error();
}

} // namespace plugins::ego
