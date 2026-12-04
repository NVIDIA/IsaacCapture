/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Config.h"
#include "TestHarness.h"

#include <cstdio>
#include <dirent.h>
#include <fstream>
#include <string>
#include <unistd.h>

namespace
{

// The shortest IDR period a shipped HEVC config may have.
constexpr uint32_t kMinShippedIdrPeriodSeconds = 5;

bool endsWith(const std::string& text, const std::string& suffix)
{
    return text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool loadText(const std::string& text, argus_sender::AppConfig* config, std::string* error)
{
    char path[] = "/tmp/argus_sender_config_XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0)
        return false;
    close(fd);
    {
        std::ofstream file(path);
        file << text;
    }
    const bool ok = argus_sender::loadConfigFile(path, config, error);
    std::remove(path);
    return ok;
}

const char* validConfig()
{
    return "version: 1\n"
           "network:\n"
           "  bind: 127.0.0.1\n"
           "  port: 55000\n"
           "runtime:\n"
           "  frames: 120\n"
           "  log_interval_s: 5\n"
           "alignment:\n"
           "  warmup_frames: 17\n"
           "  interval_frames: 29\n"
           "streams:\n"
           "  - id: front\n"
           "    type: stereo\n"
           "    capture: {mode: mailbox}\n"
           "    cameras:\n"
           "      - {device: 0, mode: 1}\n"
           "      - {device: 1, mode: 1}\n"
           "    output:\n"
           "      fps: 60\n"
           "      codec: hevc\n"
           "      width: 1280\n"
           "      resize_mode: center_crop\n"
           "      rotation: 180\n"
           "      bitrate_mbps: 25\n"
           "  - id: wrist\n"
           "    type: mono\n"
           "    cameras: [{device: 2, mode: 0}]\n"
           "    capture: {mode: fifo, fifo_length: 3}\n"
           "    output:\n"
           "      fps: 30\n"
           "      codec: raw_nv12\n";
}

} // namespace

int main()
{
    TestContext test("config");
    argus_sender::AppConfig config;
    std::string error;
    TEST_CHECK(test, loadText(validConfig(), &config, &error));
    TEST_CHECK_EQ(test, config.streams.size(), static_cast<size_t>(2));
    TEST_CHECK_EQ(test, config.alignment.warmupFrames, 17U);
    TEST_CHECK_EQ(test, config.alignment.intervalFrames, 29U);
    TEST_CHECK_EQ(test, config.runtime.logIntervalSeconds, 5U);
    TEST_CHECK_EQ(test, config.streams[0].type, argus_sender::STREAM_TYPE_STEREO);
    TEST_CHECK_EQ(test, config.streams[0].capture.mode, argus_sender::CAPTURE_MODE_MAILBOX);
    TEST_CHECK_EQ(test, config.streams[0].output.resizeMode, argus_sender::RESIZE_CENTER_CROP);
    TEST_CHECK_EQ(test, config.streams[0].output.height, static_cast<uint32_t>(0));
    TEST_CHECK_EQ(test, config.streams[1].output.codec, argus_sender::CODEC_RAW_NV12);
    TEST_CHECK_EQ(test, config.streams[1].output.fps, static_cast<uint32_t>(30));
    TEST_CHECK_EQ(test, config.streams[1].capture.mode, argus_sender::CAPTURE_MODE_FIFO);
    TEST_CHECK_EQ(test, config.streams[1].capture.fifoLength, 3U);

    {
        char program[] = "argus_sender";
        char configOption[] = "--config";
        char configPath[] = "configs/cameras.yaml";
        char verboseOption[] = "--verbose";
        char checkOption[] = "--check-config";
        char* arguments[] = { program, configOption, configPath, verboseOption, checkOption };
        argus_sender::CommandLine commandLine;
        TEST_CHECK(test, argus_sender::parseCommandLine(5, arguments, &commandLine));
        TEST_CHECK_EQ(test, commandLine.configPath, std::string("configs/cameras.yaml"));
        TEST_CHECK(test, commandLine.verbose);
        TEST_CHECK(test, commandLine.checkConfig);
    }

    {
        argus_sender::AppConfig net;
        const std::string streams =
            "streams:\n  - id: a\n    type: mono\n    cameras: [{device: 0, mode: 0}]\n    output: {fps: 30, codec: hevc, width: 1280}\n";
        TEST_CHECK(test, loadText("version: 1\n" + streams, &net, &error));
        TEST_CHECK_EQ(test, net.network.sendBufferKb, 0U);
        TEST_CHECK(test, loadText("version: 1\nnetwork: {send_buffer_kb: 128}\n" + streams, &net, &error));
        TEST_CHECK_EQ(test, net.network.sendBufferKb, 128U);
        argus_sender::AppConfig rejected;
        TEST_CHECK(test, !loadText("version: 1\nnetwork: {timing_extension: true}\n" + streams, &rejected, &error));
        TEST_CHECK(test, error.find("network has unknown key 'timing_extension'") != std::string::npos);
    }

    argus_sender::AppConfig invalid;
    TEST_CHECK(test, !loadText("version: 1\nstreams: []\nunknown: true\n", &invalid, &error));
    TEST_CHECK(test, error.find("unknown key") != std::string::npos);

    {
        argus_sender::AppConfig backend;
        const std::string streams =
            "streams:\n  - id: a\n    type: mono\n    cameras: [{device: 0, mode: 0}]\n    output: {fps: 30, codec: hevc, width: 1280}\n";
        TEST_CHECK(test, loadText("version: 1\n" + streams, &backend, &error));
        TEST_CHECK_EQ(
            test, static_cast<int>(backend.captureBackend), static_cast<int>(argus_sender::CAPTURE_BACKEND_AUTO));
        TEST_CHECK(test, !loadText("version: 1\ncapture_backend: sipl\n" + streams, &backend, &error));
        TEST_CHECK(test, error.find("platform_config_json") != std::string::npos);
        const std::string sipl =
            "sipl:\n  platform_config_json: /p.json\n  platform_config_name: RIG\n  link_masks: [3, 0]\n";
        TEST_CHECK(test, loadText("version: 1\ncapture_backend: sipl\n" + sipl + streams, &backend, &error));
        TEST_CHECK_EQ(
            test, static_cast<int>(backend.captureBackend), static_cast<int>(argus_sender::CAPTURE_BACKEND_SIPL));
        TEST_CHECK_EQ(test, backend.sipl.linkMasks.size(), static_cast<size_t>(2));
        TEST_CHECK_EQ(test, backend.sipl.platformConfigName, std::string("RIG"));
        TEST_CHECK(
            test,
            !loadText(
                "version: 1\ncapture_backend: sipl\n" + sipl +
                    "streams:\n  - id: a\n    type: stereo\n    cameras: [{device: 0, mode: 0}, {device: 1, mode: 0}]\n    output: {fps: 30, codec: hevc, width: 1280}\n",
                &backend, &error));
        TEST_CHECK(test, error.find("mono hevc") != std::string::npos);
        TEST_CHECK(test, !loadText("version: 1\ncapture_backend: gstreamer\n" + streams, &backend, &error));
        TEST_CHECK(test, error.find("capture_backend") != std::string::npos);
    }

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - {id: a, type: mono, cameras: [{device: 0}], output: {fps: 0}}\n"
                               "  - {id: b, type: mono, cameras: [{device: 1}], output: {fps: 30}}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("cannot be mixed") != std::string::npos);

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - {id: a, type: mono, cameras: [{device: 0}], output: {fps: 30}}\n"
                               "  - {id: b, type: mono, cameras: [{device: 0}], output: {fps: 30}}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("more than one stream") != std::string::npos);

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - id: bad_rotation\n"
                               "    type: mono\n"
                               "    cameras: [{device: 0}]\n"
                               "    output: {fps: 30, rotation: 90}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("must be 0 or 180") != std::string::npos);

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - id: bad_capture_mode\n"
                               "    type: mono\n"
                               "    cameras: [{device: 0}]\n"
                               "    capture: {mode: newest}\n"
                               "    output: {fps: 30}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("mailbox or fifo") != std::string::npos);

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - id: short_fifo\n"
                               "    type: mono\n"
                               "    cameras: [{device: 0}]\n"
                               "    capture: {mode: fifo, fifo_length: 2}\n"
                               "    output: {fps: 30}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("at least 3") != std::string::npos);

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - id: mailbox_fifo_length\n"
                               "    type: mono\n"
                               "    cameras: [{device: 0}]\n"
                               "    capture: {mode: mailbox, fifo_length: 3}\n"
                               "    output: {fps: 30}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("only valid") != std::string::npos);

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - id: nested_alignment\n"
                               "    type: mono\n"
                               "    cameras: [{device: 0}]\n"
                               "    output: {fps: 60}\n"
                               "    alignment: {warmup_frames: 1}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("unknown key") != std::string::npos);

    // Sender-side remap: happy path (relative file resolves against the
    // config file's directory, i.e. /tmp for these mkstemp configs).
    argus_sender::AppConfig remapConfig;
    TEST_CHECK(test, loadText("version: 1\n"
                              "streams:\n"
                              "  - id: wrist\n"
                              "    type: mono\n"
                              "    cameras: [{device: 4}]\n"
                              "    output:\n"
                              "      fps: 60\n"
                              "      codec: raw_nv12\n"
                              "      width: 640\n"
                              "      height: 480\n"
                              "      remap:\n"
                              "        file: ../remaps/cam4.remap\n"
                              "        capture_width: 2560\n"
                              "        capture_height: 1984\n",
                              &remapConfig, &error));
    TEST_CHECK(test, remapConfig.streams[0].output.remap.enabled());
    TEST_CHECK_EQ(test, remapConfig.streams[0].output.remap.file, std::string("/tmp/../remaps/cam4.remap"));
    TEST_CHECK_EQ(test, remapConfig.streams[0].output.remap.captureWidth, 2560U);
    TEST_CHECK_EQ(test, remapConfig.streams[0].output.remap.captureHeight, 1984U);

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - id: remap_needs_raw\n"
                               "    type: mono\n"
                               "    cameras: [{device: 4}]\n"
                               "    output:\n"
                               "      fps: 60\n"
                               "      codec: hevc\n"
                               "      width: 640\n"
                               "      height: 480\n"
                               "      remap: {file: m.remap, capture_width: 2560, capture_height: 1984}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("requires codec raw_nv12") != std::string::npos);

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - id: remap_needs_dims\n"
                               "    type: mono\n"
                               "    cameras: [{device: 4}]\n"
                               "    output:\n"
                               "      fps: 60\n"
                               "      codec: raw_nv12\n"
                               "      remap: {file: m.remap, capture_width: 2560, capture_height: 1984}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("explicit output width and height") != std::string::npos);

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - id: remap_needs_capture\n"
                               "    type: mono\n"
                               "    cameras: [{device: 4}]\n"
                               "    output:\n"
                               "      fps: 60\n"
                               "      codec: raw_nv12\n"
                               "      width: 640\n"
                               "      height: 480\n"
                               "      remap: {file: m.remap}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("capture_width/height") != std::string::npos);

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - id: remap_needs_file\n"
                               "    type: mono\n"
                               "    cameras: [{device: 4}]\n"
                               "    output:\n"
                               "      fps: 60\n"
                               "      codec: raw_nv12\n"
                               "      width: 640\n"
                               "      height: 480\n"
                               "      remap: {capture_width: 2560, capture_height: 1984}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("file is required") != std::string::npos);


    {
        const std::string monoStream =
            "streams:\n  - id: a\n    type: mono\n    cameras: [{device: 0, mode: 0}]\n    output: {fps: 30, codec: hevc, width: 1280}\n";
        argus_sender::AppConfig head;
        TEST_CHECK(test, loadText("version: 1\n" + monoStream, &head, &error));
        head.sipl.platformConfigJson = "/p.json";
        head.sipl.platformConfigName = "RIG";
        head.sipl.linkMasks = { 3, 0 };
        head.sipl.isp0Buffers = 2;
        TEST_CHECK(test, argus_sender::validateSiplConfig(head, &error));

        argus_sender::AppConfig bad = head;
        bad.streams[0].output.codec = argus_sender::CODEC_RAW_NV12;
        TEST_CHECK(test, !argus_sender::validateSiplConfig(bad, &error));
        TEST_CHECK(test, error.find("mono hevc") != std::string::npos);

        bad = head;
        bad.sipl.platformConfigName.clear();
        TEST_CHECK(test, !argus_sender::validateSiplConfig(bad, &error));
        TEST_CHECK(test, error.find("platform_config_json") != std::string::npos);
        bad = head;
        bad.sipl.platformConfigJson.clear();
        TEST_CHECK(test, !argus_sender::validateSiplConfig(bad, &error));
        TEST_CHECK(test, error.find("platform_config_json") != std::string::npos);

        bad = head;
        bad.sipl.linkMasks.clear();
        TEST_CHECK(test, !argus_sender::validateSiplConfig(bad, &error));
        TEST_CHECK(test, error.find("link_masks") != std::string::npos);

        bad = head;
        bad.sipl.isp0Buffers = 1;
        TEST_CHECK(test, !argus_sender::validateSiplConfig(bad, &error));
        TEST_CHECK(test, error.find("isp0_buffers must be at least 2") != std::string::npos);

        // Stereo stream: build it from the stereo config, then give it SIPL settings.
        argus_sender::AppConfig stereo;
        TEST_CHECK(test, loadText(validConfig(), &stereo, &error));
        stereo.sipl = head.sipl;
        TEST_CHECK(test, !argus_sender::validateSiplConfig(stereo, &error));
        TEST_CHECK(test, error.find("mono hevc") != std::string::npos);

        // An explicit sipl backend runs the same checks inside validateConfig.
        TEST_CHECK(test, argus_sender::validateConfig(head, &error));
        head.captureBackend = argus_sender::CAPTURE_BACKEND_SIPL;
        TEST_CHECK(test, argus_sender::validateConfig(head, &error));
        stereo.captureBackend = argus_sender::CAPTURE_BACKEND_SIPL;
        TEST_CHECK(test, !argus_sender::validateConfig(stereo, &error));
        TEST_CHECK(test, error.find("mono hevc") != std::string::npos);
        bad = head;
        bad.sipl.linkMasks.clear();
        TEST_CHECK(test, !argus_sender::validateConfig(bad, &error));
        TEST_CHECK(test, error.find("link_masks") != std::string::npos);
        bad = head;
        bad.sipl.isp0Buffers = 1;
        TEST_CHECK(test, !argus_sender::validateConfig(bad, &error));
        bad = head;
        bad.sipl.platformConfigJson.clear();
        TEST_CHECK(test, !argus_sender::validateConfig(bad, &error));
        TEST_CHECK(test, error.find("platform_config_json") != std::string::npos);

        // capture_backend auto skips the SIPL checks; SenderSession revalidates once auto resolves to SIPL.
        stereo.captureBackend = argus_sender::CAPTURE_BACKEND_AUTO;
        TEST_CHECK(test, argus_sender::validateConfig(stereo, &error));
        TEST_CHECK(test, !argus_sender::validateSiplConfig(stereo, &error));
        bad = head;
        bad.captureBackend = argus_sender::CAPTURE_BACKEND_AUTO;
        bad.sipl.linkMasks.clear();
        bad.sipl.isp0Buffers = 1;
        TEST_CHECK(test, argus_sender::validateConfig(bad, &error));
    }

    TEST_CHECK(test, !loadText("version: 1\n"
                               "streams:\n"
                               "  - id: remap_unknown_key\n"
                               "    type: mono\n"
                               "    cameras: [{device: 4}]\n"
                               "    output:\n"
                               "      fps: 60\n"
                               "      codec: raw_nv12\n"
                               "      width: 640\n"
                               "      height: 480\n"
                               "      remap: {file: m.remap, capture_width: 2560, capture_height: 1984, supersample: 2}\n",
                               &invalid, &error));
    TEST_CHECK(test, error.find("unknown key") != std::string::npos);

    {
        argus_sender::OutputConfig output;
        TEST_CHECK_EQ(test, argus_sender::effectiveGopFrames(output, 30), 300U);
        TEST_CHECK_EQ(test, argus_sender::effectiveGopFrames(output, 60), 600U);
        output.gop = 45;
        TEST_CHECK_EQ(test, argus_sender::effectiveGopFrames(output, 30), 45U);
    }

    {
        const std::string configDir = ARGUS_SENDER_CONFIG_DIR;
        DIR* dir = opendir(configDir.c_str());
        TEST_CHECK(test, dir != nullptr);
        size_t hevcStreams = 0;
        for (dirent* entry = dir ? readdir(dir) : nullptr; entry; entry = readdir(dir))
        {
            const std::string name = entry->d_name;
            if (!endsWith(name, ".yaml"))
                continue;
            argus_sender::AppConfig shipped;
            const bool loaded = argus_sender::loadConfigFile(configDir + "/" + name, &shipped, &error);
            if (!loaded)
                std::fprintf(stderr, "%s: %s\n", name.c_str(), error.c_str());
            TEST_CHECK(test, loaded);
            for (const argus_sender::StreamConfig& stream : shipped.streams)
            {
                if (stream.output.codec != argus_sender::CODEC_HEVC)
                    continue;
                ++hevcStreams;
                const uint32_t fps = stream.output.fps;
                const uint32_t gop = argus_sender::effectiveGopFrames(stream.output, fps);
                if (fps == 0 || gop < kMinShippedIdrPeriodSeconds * fps)
                    std::fprintf(stderr, "%s stream %s: gop %u at %u fps\n", name.c_str(), stream.id.c_str(), gop, fps);
                TEST_CHECK(test, fps > 0);
                TEST_CHECK(test, gop >= kMinShippedIdrPeriodSeconds * fps);
            }
        }
        if (dir)
            closedir(dir);
        TEST_CHECK(test, hevcStreams > 0);
    }
    return test.finish();
}
