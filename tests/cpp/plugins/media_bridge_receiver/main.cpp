// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <camera/camera_host.hpp>
#include <camera/camera_reader.hpp>
#include <camera_plugin_test_support/camera_plugin_process.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <media_transport/transport.hpp>

#include <array>
#include <chrono>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>
#include <unistd.h>

namespace plugins::media_bridge
{
core::camera::Backend receiver_backend();
}
namespace camera = core::camera;
namespace mt = core::media_transport;
using namespace std::chrono_literals;

// Generated gray 320x240 Annex-B IDR, with x264's encoder-info SEI removed.
constexpr char fixture[] =
    "\x00\x00\x00\x01\x67\x42\xc0\x0d\xda\x05\x07\xec"
    "\x04\x40\x00\x00\x03\x00\x40\x00"
    "\x00\x0f\x23\xc5\x0a\xa8\x00\x00\x00\x01\x68\xce"
    "\x0f\xc8\x00\x00\x01\x65\x88\x84"
    "\x3a\x26\x28\x0c\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c"
    "\x9c\x9c\x9c\x9c\x9c\x9c\x9c\x9c"
    "\x9c\x9c\x9d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5e\x00\x00\x01\x65\x03\x28\x88\x43\xa2"
    "\x62\x80\xc9\xc9\xc9\xc9\xc9\xc9"
    "\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9\xc9"
    "\xc9\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xe0\x00\x00\x01\x65\x01\x92"
    "\x22\x10\xe8\x98\xa0\x32\x72\x72\x72\x72\x72\x72"
    "\x72\x72\x72\x72\x72\x72\x72\x72"
    "\x72\x72\x72\x72\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75"
    "\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d\x75\xd7\x5d"
    "\x75\xd7\x5d\x75\xd7\x5d\x75\xd7"
    "\x5d\x75\xd7\x5d\x78";

TEST_CASE("TCP receiver owns published CUDA slots", "[gpu][media_bridge]")
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        SKIP("CUDA device unavailable");
    const bool delay_right = GENERATE(false, true);
    CAPTURE(delay_right);
    try
    {
        auto transport = mt::make_transport("tcp");
        std::vector<std::unique_ptr<mt::Publisher>> publishers;
        unsigned port = 0;
        for (unsigned attempt = 0; attempt < 40 && publishers.empty(); ++attempt)
        {
            port = 20000 + (getpid() + attempt) % 30000;
            try
            {
                for (const auto* track : { "head/left", "head/right" })
                    publishers.push_back(transport->publisher(
                        { "tcp-listen://127.0.0.1:" + std::to_string(port) + "/client-camera", {} },
                        { track, 320, 240, 30, 1000000 }));
            }
            catch (const std::exception&)
            {
                publishers.clear();
            }
        }
        if (publishers.size() != 2)
            throw std::runtime_error("Cannot bind test publisher");
        std::exception_ptr failure;
        std::jthread sender(
            [&](std::stop_token stop)
            {
                try
                {
                    for (std::uint64_t sequence = 0; !stop.stop_requested(); ++sequence)
                    {
                        for (std::size_t eye = 0; eye < publishers.size(); ++eye)
                        {
                            if (delay_right && eye == 1 && sequence % 50 >= 20 && sequence % 50 < 35)
                            {
                                continue;
                            }
                            auto& publisher = publishers[eye];
                            publisher->feedback();
                            mt::EncodedFrame frame;
                            frame.data.assign(fixture, std::end(fixture) - 1);
                            frame.sequence = sequence;
                            frame.capture_ns = 123456789;
                            frame.keyframe = true;
                            frame.generation = 1;
                            publisher->publish(std::move(frame));
                        }
                        std::this_thread::sleep_for(10ms);
                    }
                }
                catch (...)
                {
                    failure = std::current_exception();
                }
            });
        camera::CameraConfig config;
        config.id = "remote-head";
        config.backend = "media-bridge";
        config.options = { { "transport", "tcp" },
                           { "url", "tcp://127.0.0.1:" + std::to_string(port) + "/receiver" },
                           { "publisher", "client-camera" },
                           { "camera", "head" },
                           { "streams", "left,right" } };
        auto backend = plugins::media_bridge::receiver_backend();
        auto opened = backend.open(std::span(&config, 1));
        const auto open_deadline = std::chrono::steady_clock::now() + 5s;
        while (!opened[0].source && std::chrono::steady_clock::now() < open_deadline)
        {
            opened = backend.open(std::span(&config, 1));
        }
        if (!opened[0].source)
            throw std::runtime_error(opened[0].absent);
        const auto path = "/tmp/media-receiver-test-" + std::to_string(getpid()) + ".sock";
        camera::CameraHost host(path);
        host.add_camera(std::move(opened[0].source));
        host.start();
        // Keep the shutdown-lifetime frame while reading subsequent pairs.
        auto reader = camera::CameraReader::open("remote-head", { .window = 2 }, { path, {} });
        auto held = reader.next(2s);
        if (!held || held->image_count() != 2)
            throw std::runtime_error("No paired frame through CameraReader");
        for (unsigned i = 0; i < 2; ++i)
        {
            const auto view = held->image(i);
            const auto expected = i ? "remote-head/right" : "remote-head/left";
            if (view.stream->id != expected || view.info.device_time_ns != 123456789 ||
                view.info.device_frame_id != held->image(0).info.device_frame_id)
                throw std::runtime_error("Remote identity/timestamp/pairing mismatch");
            unsigned char value = 0;
            if (cudaMemcpy(&value, reinterpret_cast<void*>(view.cuda_plane(0)), 1, cudaMemcpyDeviceToHost) != cudaSuccess ||
                value < 120 || value > 135)
                throw std::runtime_error("Decoded camera pixel mismatch");
        }
        for (unsigned sample = 0; sample < 60; ++sample)
        {
            auto next = reader.next(2s);
            REQUIRE(next);
            REQUIRE(next->image_count() == 2);
            REQUIRE(next->image(0).info.device_frame_id == next->image(1).info.device_frame_id);
        }
        host.stop();
        unsigned char value = 0;
        if (cudaMemcpy(&value, reinterpret_cast<void*>(held->image(0).cuda_plane(0)), 1, cudaMemcpyDeviceToHost) !=
            cudaSuccess)
            throw std::runtime_error("Held camera slot invalidated at decoder shutdown");
        held.reset();
        sender.request_stop();
        sender.join();
        if (failure)
            std::rethrow_exception(failure);
        SUCCEED("TCP decode into CameraHost slots and retained-frame lifetime");
    }
    catch (const std::exception& error)
    {
        FAIL(error.what());
    }
}

#ifdef MEDIA_BRIDGE_SENDER_EXECUTABLE
namespace
{
class RuntimeDirectory
{
public:
    RuntimeDirectory()
    {
        if (const char* value = std::getenv("XDG_RUNTIME_DIR"))
            previous_ = value;
        std::string pattern = "/tmp/media-e2e-XXXXXX";
        if (!mkdtemp(pattern.data()))
            throw std::runtime_error("Cannot create private camera runtime");
        path = pattern;
        setenv("XDG_RUNTIME_DIR", path.c_str(), 1);
    }
    ~RuntimeDirectory()
    {
        if (previous_)
            setenv("XDG_RUNTIME_DIR", previous_->c_str(), 1);
        else
            unsetenv("XDG_RUNTIME_DIR");
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
    std::string path;

private:
    std::optional<std::string> previous_;
};
}

TEST_CASE("Synthetic GPU stereo survives actual sender and receiver", "[gpu][media_bridge]")
{
    using namespace camera_plugin_test_support;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        SKIP("CUDA device unavailable");
    const auto codec = GENERATE("h264", "hevc");
    CAPTURE(codec);
    RuntimeDirectory runtime;
    const auto source_endpoint = runtime.path + "/isaaccapture/camera-synthetic.sock";
    PluginProcess source(
        CAMERA_SYNTHETIC_EXECUTABLE, { "--camera=head:width=320,height=240,fps=30,streams=2,format=nv12,memory=gpu" });
    auto reference = open_when_ready(source_endpoint, "head");
    REQUIRE(reference);
    using Pixels = std::array<std::vector<std::byte>, 2>;
    std::map<std::int64_t, Pixels> originals;
    std::mutex mutex;
    std::exception_ptr reference_failure;
    std::jthread collect(
        [&](std::stop_token stop)
        {
            try
            {
                while (!stop.stop_requested())
                {
                    if (auto frame = reference->next(100ms))
                    {
                        Pixels pixels{ pixels_of(frame->image(0)), pixels_of(frame->image(1)) };
                        std::lock_guard lock(mutex);
                        originals.emplace(frame->timeline().capture_ns, std::move(pixels));
                        if (originals.size() > 300)
                            originals.erase(originals.begin());
                    }
                }
            }
            catch (...)
            {
                reference_failure = std::current_exception();
            }
        });
    const auto port = 20000 + getpid() % 30000;
    const auto sender_config = runtime.path + "/sender.yaml";
    std::ofstream(sender_config)
        << "backend: tcp\nurl: tcp-listen://127.0.0.1:" << port << "/client-camera\ncodec: " << codec
        << "\nbitrate: 15000000\nidr_frames: 30\ncameras:\n  - group: head\n";
    PluginProcess sender(MEDIA_BRIDGE_SENDER_EXECUTABLE, { "--config=" + sender_config });
    const auto receiver_config = runtime.path + "/receiver.yaml";
    std::ofstream(receiver_config)
        << "cameras:\n  remote-head:\n    backend: media-bridge\n    transport: tcp\n    url: tcp://127.0.0.1:" << port
        << "/receiver\n    publisher: client-camera\n    camera: head\n    streams: left,right\n";
    const auto endpoint = runtime.path + "/receiver.sock";
    PluginProcess receiver(MEDIA_BRIDGE_RECEIVER_EXECUTABLE, { "--config=" + receiver_config, "--endpoint=" + endpoint });
    auto output = open_when_ready(endpoint, "remote-head");
    REQUIRE(output);
    std::uint64_t previous = 0;
    unsigned compared = 0;
    const auto deadline = std::chrono::steady_clock::now() + 15s;
    while (compared < 30 && std::chrono::steady_clock::now() < deadline)
    {
        auto frame = output->next(1s);
        REQUIRE(frame);
        REQUIRE(frame->image_count() == 2);
        REQUIRE(frame->image(0).info.device_frame_id > previous);
        previous = frame->image(0).info.device_frame_id;
        REQUIRE(frame->image(1).info.device_frame_id == previous);
        REQUIRE(frame->image(0).info.device_time_ns == frame->image(1).info.device_time_ns);
        const auto capture = frame->image(0).info.device_time_ns;
        Pixels expected;
        bool found = false;
        for (unsigned retry = 0; retry < 20 && !found; ++retry)
        {
            {
                std::lock_guard lock(mutex);
                if (auto it = originals.find(capture); it != originals.end())
                {
                    expected = it->second;
                    found = true;
                }
            }
            if (!found)
                std::this_thread::sleep_for(5ms);
        }
        // A reference reader can miss a capture independently of the bridge.
        if (!found)
            continue;
        for (unsigned eye = 0; eye < 2; ++eye)
        {
            const auto actual = pixels_of(frame->image(eye));
            REQUIRE(actual.size() == expected[eye].size());
            double absolute_error = 0;
            std::size_t large_errors = 0;
            for (std::size_t i = 0; i < actual.size(); ++i)
            {
                const auto difference = std::abs(int(actual[i]) - int(expected[eye][i]));
                absolute_error += difference;
                large_errors += difference > 12;
            }
            INFO("eye=" << eye << " capture=" << capture);
            // Lossy H.264: compare every Y/UV byte, allowing localized ringing at the frame marker.
            REQUIRE(absolute_error / actual.size() < 3.0);
            REQUIRE(large_errors < actual.size() / 100);
        }
        ++compared;
    }
    REQUIRE(compared == 30);
    collect.request_stop();
    collect.join();
    if (reference_failure)
        std::rethrow_exception(reference_failure);
}
#endif

TEST_CASE("Camera discovery retains a silent TCP subscription", "[gpu][media_bridge]")
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
    {
        SKIP("CUDA device unavailable");
    }
    auto transport = mt::make_transport("tcp");
    std::unique_ptr<mt::Publisher> publisher;
    unsigned port = 0;
    for (unsigned attempt = 0; attempt < 40 && !publisher; ++attempt)
    {
        port = 20000 + (getpid() + attempt) % 30000;
        try
        {
            publisher = transport->publisher({ "tcp-listen://127.0.0.1:" + std::to_string(port) + "/client-camera", {} },
                                             { "head/left", 320, 240, 30, 1000000 });
        }
        catch (const std::exception&)
        {
        }
    }
    REQUIRE(publisher);
    camera::CameraConfig config;
    config.id = "remote-head";
    config.backend = "media-bridge";
    config.options = { { "transport", "tcp" },
                       { "url", "tcp://127.0.0.1:" + std::to_string(port) + "/receiver" },
                       { "publisher", "client-camera" },
                       { "camera", "head" },
                       { "streams", "left" } };
    auto backend = plugins::media_bridge::receiver_backend();
    auto opened = backend.open(std::span(&config, 1));
    REQUIRE_FALSE(opened[0].source);
    REQUIRE(opened[0].absent == "Waiting for decodable camera frames");
    REQUIRE(publisher->feedback().ready);
    // Exceed the former initial-frame deadline without new subscriptions/keyframe requests.
    const auto silent_until = std::chrono::steady_clock::now() + 6s;
    while (std::chrono::steady_clock::now() < silent_until)
    {
        opened = backend.open(std::span(&config, 1));
        REQUIRE_FALSE(opened[0].source);
        REQUIRE(opened[0].absent == "Waiting for decodable camera frames");
        const auto feedback = publisher->feedback();
        REQUIRE(feedback.ready);
        REQUIRE_FALSE(feedback.keyframe_requested);
    }
    mt::EncodedFrame frame;
    frame.data.assign(fixture, fixture + sizeof(fixture) - 1);
    frame.sequence = 1;
    frame.keyframe = true;
    REQUIRE(publisher->publish(std::move(frame)));
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    do
    {
        opened = backend.open(std::span(&config, 1));
    } while (!opened[0].source && std::chrono::steady_clock::now() < deadline);
    REQUIRE(opened[0].source);
    REQUIRE(opened[0].source->describe().streams.front().width == 320);
    opened.clear();
    const auto closed = std::chrono::steady_clock::now() + 2s;
    while (publisher->feedback().ready && std::chrono::steady_clock::now() < closed)
    {
        std::this_thread::sleep_for(10ms);
    }
    REQUIRE_FALSE(publisher->feedback().ready);
}
