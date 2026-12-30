// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/options.hpp>
#include <camera_replay_recording/recording.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <sys/stat.h>
#include <test_support/temporary_directory.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace core::camera;
using namespace plugins::camera_replay;
using Catch::Matchers::ContainsSubstring;

namespace
{

Wanted read(const std::string& argument)
{
    return read_options(parse_camera_argument(argument, "replay"));
}

std::string write(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes)
{
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    REQUIRE(file.good());
    return path.string();
}

// An H.264 stream as the access unit splitter sees one: parameter sets, a keyframe, and
// `frames - 1` frames after it. Nothing a decoder takes.
std::vector<std::uint8_t> stream_of(std::size_t frames)
{
    std::vector<std::uint8_t> stream = { 0, 0, 0, 1, 0x67, 0x64, 0, 0, 0, 1, 0x68, 0xeb, 0, 0, 0, 1, 0x65, 0x88, 0x84 };
    for (std::size_t frame = 1; frame < frames; ++frame)
    {
        stream.insert(stream.end(), { 0, 0, 0, 1, 0x41, 0x9a, 0x38 });
    }
    return stream;
}

} // namespace

TEST_CASE("a camera's options name one recording or a pair, a rate and what follows the last frame",
          "[unit][camera_replay]")
{
    const test_support::TemporaryDirectory directory;
    const std::string good = write(directory.path() / "good.h264", stream_of(3));
    const std::string other = write(directory.path() / "other.HEVC", { 0, 0, 1, 0x40, 0x01, 0, 0, 1, 0x26, 0x01, 0xaf });

    const Wanted one = read("head:file=" + good);
    REQUIRE(one.recordings.size() == 1);
    REQUIRE(one.recordings[0].name == "0");
    REQUIRE(one.recordings[0].path == good);
    REQUIRE(one.recordings[0].codec == Codec::H264);
    REQUIRE(one.recordings[0].units.size() == 3);
    REQUIRE(one.recordings[0].file.bytes().size() == stream_of(3).size());
    REQUIRE(one.fps == 30);
    REQUIRE(one.loop == Loop::ON);

    const Wanted pair = read("head:left=" + good + ",right=" + good + ",fps=120,loop=off");
    REQUIRE(pair.recordings.size() == 2);
    REQUIRE(pair.recordings[0].name == "left");
    REQUIRE(pair.recordings[1].name == "right");
    REQUIRE(pair.fps == 120);
    REQUIRE(pair.loop == Loop::OFF);

    // The name says the format, in either case.
    const Wanted hevc = read("head:file=" + other + ",loop=seamless");
    REQUIRE(hevc.recordings[0].codec == Codec::HEVC);
    REQUIRE(hevc.recordings[0].units.size() == 1);
    REQUIRE(hevc.loop == Loop::SEAMLESS);
}

TEST_CASE("options and recordings the replay backend does not accept are refused without a decoder",
          "[unit][camera_replay]")
{
    const test_support::TemporaryDirectory directory;
    const std::string good = write(directory.path() / "good.h264", stream_of(3));
    const std::string camera = "head:file=" + good + ",";

    REQUIRE_THROWS_WITH(read(camera + "speed=2"),
                        ContainsSubstring("camera 'head' (replay backend)") && ContainsSubstring("no option 'speed'"));
    REQUIRE_THROWS_WITH(read(camera + "fps=0"), ContainsSubstring("option 'fps'"));
    REQUIRE_THROWS_WITH(read(camera + "fps=29.97"), ContainsSubstring("whole number"));
    REQUIRE_THROWS_WITH(read(camera + "loop=1"), ContainsSubstring("on, off or seamless"));

    // One recording, or the two of a pair.
    const std::string which = "one recording is named with 'file', a pair of recordings with 'left' and 'right'";
    REQUIRE_THROWS_WITH(read("head"), ContainsSubstring(which));
    REQUIRE_THROWS_WITH(read("head:fps=30"), ContainsSubstring(which));
    REQUIRE_THROWS_WITH(read("head:left=" + good), ContainsSubstring(which));
    REQUIRE_THROWS_WITH(read(camera + "left=" + good + ",right=" + good), ContainsSubstring(which));

    // A recording is refused by name, with what is wrong with it.
    const std::string missing = (directory.path() / "missing.h264").string();
    REQUIRE_THROWS_WITH(read("head:file=" + missing), ContainsSubstring("camera 'head' (replay backend)") &&
                                                          ContainsSubstring(missing) &&
                                                          ContainsSubstring("cannot be read: No such file"));
    const std::string folder = (directory.path() / "folder.h264").string();
    std::filesystem::create_directory(folder);
    REQUIRE_THROWS_WITH(read("head:file=" + folder), ContainsSubstring(folder) && ContainsSubstring("cannot be read"));
    // A pipe nobody writes is refused at once: opening it must not wait for a writer.
    const std::string pipe = (directory.path() / "pipe.h264").string();
    REQUIRE(::mkfifo(pipe.c_str(), 0600) == 0);
    const auto asked = std::chrono::steady_clock::now();
    REQUIRE_THROWS_WITH(read("head:file=" + pipe), ContainsSubstring(pipe) && ContainsSubstring("cannot be read"));
    REQUIRE(std::chrono::steady_clock::now() - asked < std::chrono::seconds(2));
    const std::string container = write(directory.path() / "clip.mp4", stream_of(3));
    REQUIRE_THROWS_WITH(
        read("head:file=" + container), ContainsSubstring(container) && ContainsSubstring("raw H.264 stream"));
    const std::string empty = write(directory.path() / "empty.h264", {});
    REQUIRE_THROWS_WITH(read("head:file=" + empty), ContainsSubstring(empty) && ContainsSubstring("is empty"));
    const std::string boxed = write(directory.path() / "boxed.h265", { 0, 0, 0, 0x18, 'f', 't', 'y', 'p' });
    REQUIRE_THROWS_WITH(read("head:file=" + boxed), ContainsSubstring(boxed) && ContainsSubstring("Annex-B start code"));
    std::vector<std::uint8_t> late = stream_of(3);
    late[16] = 0x41; // the first picture is no keyframe
    const std::string midway = write(directory.path() / "midway.264", late);
    REQUIRE_THROWS_WITH(
        read("head:file=" + midway), ContainsSubstring(midway) && ContainsSubstring("does not begin with a keyframe"));
    // A second view's slices, as spatial video has them.
    const std::string layered =
        write(directory.path() / "spatial.hevc", { 0, 0, 1, 0x26, 0x01, 0xaf, 0, 0, 1, 0x26, 0x09, 0xaf });
    REQUIRE_THROWS_WITH(read("head:file=" + layered), ContainsSubstring(layered) && ContainsSubstring("layered HEVC"));

    // The frames of a pair are one frame set each, so both recordings have as many.
    const std::string shorter = write(directory.path() / "shorter.h264", stream_of(2));
    REQUIRE_THROWS_WITH(read("head:left=" + good + ",right=" + shorter),
                        ContainsSubstring(good + "' has 3 frame(s)") && ContainsSubstring(shorter + "' has 2"));
}
