// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "preview.hpp"

#include "diagnostics.hpp"

#include <SDL.h>
extern "C"
{
#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
}
#include <libobsensor/ObSensor.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace plugins::ego
{
namespace
{

struct RgbFrame
{
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> pixels;
    int64_t device_timestamp_ns = 0;
    uint32_t capture_epoch = 0;
};

using PreviewImages = std::map<core::OrbbecEgoCameraStream, RgbFrame>;

[[noreturn]] void throw_sdl_error(const char* operation)
{
    throw std::runtime_error(std::string(operation) + " failed: " + SDL_GetError());
}

void check_sdl(int result, const char* operation)
{
    if (result < 0)
        throw_sdl_error(operation);
}

class SdlVideo
{
public:
    SdlVideo()
    {
        check_sdl(SDL_InitSubSystem(SDL_INIT_VIDEO), "SDL_InitSubSystem(SDL_INIT_VIDEO)");
    }

    ~SdlVideo()
    {
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
    }

    SdlVideo(const SdlVideo&) = delete;
    SdlVideo& operator=(const SdlVideo&) = delete;
};

struct Texture
{
    std::unique_ptr<SDL_Texture, decltype(&SDL_DestroyTexture)> handle{ nullptr, SDL_DestroyTexture };
    uint32_t width = 0;
    uint32_t height = 0;

    void update(SDL_Renderer* renderer, const RgbFrame& image)
    {
        if (!handle || width != image.width || height != image.height)
        {
            auto* created = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STREAMING,
                                              static_cast<int>(image.width), static_cast<int>(image.height));
            if (!created)
                throw_sdl_error("SDL_CreateTexture");
            handle.reset(created);
            width = image.width;
            height = image.height;
        }
        check_sdl(SDL_UpdateTexture(handle.get(), nullptr, image.pixels.data(), static_cast<int>(image.width * 3)),
                  "SDL_UpdateTexture");
    }
};

class PreviewWindow
{
public:
    PreviewWindow()
    {
        window_.reset(SDL_CreateWindow(
            "EGO Preview", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, 1280, 520, SDL_WINDOW_RESIZABLE));
        if (!window_)
            throw_sdl_error("SDL_CreateWindow");
        renderer_.reset(SDL_CreateRenderer(window_.get(), -1, SDL_RENDERER_ACCELERATED));
        if (!renderer_)
            throw_sdl_error("SDL_CreateRenderer");
        window_id_ = SDL_GetWindowID(window_.get());
        if (window_id_ == 0)
            throw_sdl_error("SDL_GetWindowID");
    }

    bool poll_events(bool& redraw)
    {
        SDL_Event event;
        while (SDL_PollEvent(&event))
        {
            if (event.type == SDL_QUIT)
                return false;
            if (event.type == SDL_WINDOWEVENT && event.window.windowID == window_id_)
            {
                if (event.window.event == SDL_WINDOWEVENT_CLOSE)
                    return false;
                redraw |=
                    event.window.event == SDL_WINDOWEVENT_EXPOSED || event.window.event == SDL_WINDOWEVENT_SIZE_CHANGED;
            }
        }
        return true;
    }

    void render(const PreviewImages& images)
    {
        const auto left = images.find(core::OrbbecEgoCameraStream_ColorLeft);
        const auto right = images.find(core::OrbbecEgoCameraStream_ColorRight);
        if (left != images.end() && right != images.end() &&
            (left->second.capture_epoch != right->second.capture_epoch ||
             std::llabs(left->second.device_timestamp_ns - right->second.device_timestamp_ns) > 5'000'000))
            return;

        auto* renderer = renderer_.get();
        int width = 0;
        int height = 0;
        check_sdl(SDL_GetRendererOutputSize(renderer, &width, &height), "SDL_GetRendererOutputSize");
        if (width <= 0 || height <= 0)
            return;
        check_sdl(SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255), "SDL_SetRenderDrawColor");
        check_sdl(SDL_RenderClear(renderer), "SDL_RenderClear");
        int index = 0;
        const int count = static_cast<int>(images.size());
        for (const auto& [stream, image] : images)
        {
            auto& texture = textures_[stream];
            texture.update(renderer, image);
            const SDL_Rect target{ index * width / count, 0, width / count, height };
            check_sdl(SDL_RenderCopy(renderer, texture.handle.get(), nullptr, &target), "SDL_RenderCopy");
            ++index;
        }
        SDL_RenderPresent(renderer);
    }

private:
    SdlVideo video_;
    std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> window_{ nullptr, SDL_DestroyWindow };
    std::unique_ptr<SDL_Renderer, decltype(&SDL_DestroyRenderer)> renderer_{ nullptr, SDL_DestroyRenderer };
    std::map<core::OrbbecEgoCameraStream, Texture> textures_;
    Uint32 window_id_ = 0;
};

template <typename T, void (*Free)(T**)>
struct AvDeleter
{
    void operator()(T* value) const noexcept
    {
        Free(&value);
    }
};

class Decoder
{
public:
    explicit Decoder(core::OrbbecEgoPixelFormat format) : format_(format)
    {
        if (format_ == core::OrbbecEgoPixelFormat_Mjpg)
        {
            converter_ = std::make_unique<ob::FormatConvertFilter>();
            converter_->setFormatConvertType(FORMAT_MJPG_TO_RGB);
            return;
        }
        const auto codec_id = format_ == core::OrbbecEgoPixelFormat_H264 ? AV_CODEC_ID_H264 : AV_CODEC_ID_HEVC;
        const AVCodec* codec = avcodec_find_decoder(codec_id);
        if (!codec)
            throw std::runtime_error("FFmpeg decoder unavailable for Ego preview");
        codec_.reset(avcodec_alloc_context3(codec));
        if (!codec_)
            throw std::runtime_error("Unable to allocate FFmpeg Ego preview decoder");
        codec_->pkt_timebase = { 1, 1'000'000'000 };
        if (avcodec_open2(codec_.get(), codec, nullptr) < 0)
            throw std::runtime_error("Unable to open FFmpeg Ego preview decoder");
        decoded_.reset(av_frame_alloc());
        packet_.reset(av_packet_alloc());
        if (!decoded_ || !packet_)
            throw std::runtime_error("Unable to allocate FFmpeg preview frame or packet");
    }

    bool decode(const CapturedFrame& input, RgbFrame& output)
    {
        if (format_ == core::OrbbecEgoPixelFormat_Mjpg)
        {
            auto source = ob::FrameFactory::createVideoFrameFromBuffer(
                input.metadata.stream == core::OrbbecEgoCameraStream_ColorLeft ? OB_FRAME_COLOR_LEFT :
                                                                                 OB_FRAME_COLOR_RIGHT,
                OB_FORMAT_MJPG, input.metadata.width, input.metadata.height,
                const_cast<uint8_t*>(input.encoded_data.data()), [](uint8_t*) {},
                static_cast<uint32_t>(input.encoded_data.size()));
            // SDK conversion may reject a frame; keep the last valid preview image.
            const auto converted = converter_->process(source);
            if (!converted || !converted->is<ob::VideoFrame>())
                return false;
            const auto rgb = converted->as<ob::VideoFrame>();
            const uint64_t expected_size = static_cast<uint64_t>(input.metadata.width) * input.metadata.height * 3;
            if (rgb->getFormat() != OB_FORMAT_RGB || rgb->getWidth() != input.metadata.width ||
                rgb->getHeight() != input.metadata.height || rgb->getDataSize() != expected_size || !rgb->getData())
                return false;
            output.width = rgb->getWidth();
            output.height = rgb->getHeight();
            output.pixels.assign(rgb->getData(), rgb->getData() + rgb->getDataSize());
            output.device_timestamp_ns = input.sample_time_raw_device_clock_ns;
            return true;
        }

        if (input.encoded_data.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("Ego preview packet exceeds FFmpeg's size limit");
        av_packet_unref(packet_.get());
        // Refcounted packets provide FFmpeg's required zero padding and retain buffer ownership.
        if (av_new_packet(packet_.get(), static_cast<int>(input.encoded_data.size())) < 0)
            throw std::runtime_error("Unable to allocate FFmpeg preview packet data");
        std::memcpy(packet_->data, input.encoded_data.data(), input.encoded_data.size());
        packet_->pts = input.sample_time_raw_device_clock_ns;
        bool produced = false;
        int status = avcodec_send_packet(codec_.get(), packet_.get());
        if (status == AVERROR(EAGAIN))
        {
            produced = receive(input, output);
            status = avcodec_send_packet(codec_.get(), packet_.get());
        }
        if (status < 0)
            throw std::runtime_error("FFmpeg rejected an accepted Ego preview access unit");
        av_packet_unref(packet_.get());
        return receive(input, output) || produced;
    }

private:
    bool receive(const CapturedFrame& input, RgbFrame& output)
    {
        bool produced = false;
        while (true)
        {
            const int status = avcodec_receive_frame(codec_.get(), decoded_.get());
            if (status == AVERROR(EAGAIN) || status == AVERROR_EOF)
                return produced;
            if (status < 0 || decoded_->decode_error_flags != 0 ||
                decoded_->width != static_cast<int>(input.metadata.width) ||
                decoded_->height != static_cast<int>(input.metadata.height))
                throw std::runtime_error("FFmpeg could not decode a valid Ego preview image");
            output.width = static_cast<uint32_t>(decoded_->width);
            output.height = static_cast<uint32_t>(decoded_->height);
            output.pixels.resize(static_cast<size_t>(output.width) * output.height * 3);
            output.device_timestamp_ns = decoded_->best_effort_timestamp;
            // sws_getCachedContext can free the previous context itself.
            sws_.reset(sws_getCachedContext(
                sws_.release(), decoded_->width, decoded_->height, static_cast<AVPixelFormat>(decoded_->format),
                decoded_->width, decoded_->height, AV_PIX_FMT_RGB24, SWS_FAST_BILINEAR, nullptr, nullptr, nullptr));
            if (!sws_)
                throw std::runtime_error("Unable to allocate Ego preview RGB converter");
            uint8_t* destinations[] = { output.pixels.data() };
            int strides[] = { decoded_->width * 3 };
            if (sws_scale(sws_.get(), decoded_->data, decoded_->linesize, 0, decoded_->height, destinations, strides) !=
                decoded_->height)
                throw std::runtime_error("Unable to convert Ego preview image to RGB");
            produced = true;
        }
    }

    core::OrbbecEgoPixelFormat format_;
    std::unique_ptr<ob::FormatConvertFilter> converter_;
    std::unique_ptr<AVCodecContext, AvDeleter<AVCodecContext, avcodec_free_context>> codec_;
    std::unique_ptr<AVFrame, AvDeleter<AVFrame, av_frame_free>> decoded_;
    std::unique_ptr<AVPacket, AvDeleter<AVPacket, av_packet_free>> packet_;
    std::unique_ptr<SwsContext, decltype(&sws_freeContext)> sws_{ nullptr, sws_freeContext };
};

} // namespace

class Preview::Impl
{
public:
    Impl() : window_(std::make_unique<PreviewWindow>()), worker_([this] { decode_loop(); })
    {
    }
    ~Impl()
    {
        stop_decoding();
        if (worker_.joinable())
            worker_.join();
    }

    void submit(const CapturedFrame& frame) noexcept
    {
        try
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (stop_.load())
                return;
            if (frame.metadata.pixel_format == core::OrbbecEgoPixelFormat_Mjpg)
                latest_mjpeg_[frame.metadata.stream] = frame;
            else
            {
                if (encoded_.size() >= kMaxQueuedAccessUnits || frame.encoded_data.size() > kMaxQueuedBytes ||
                    queued_bytes_ > kMaxQueuedBytes - frame.encoded_data.size())
                {
                    lock.unlock();
                    disable("encoded queue exceeded 64 access units or 64 MiB");
                    return;
                }
                encoded_.push_back(frame);
                queued_bytes_ += frame.encoded_data.size();
            }
            wake_.notify_one();
        }
        catch (const std::exception& error)
        {
            disable(error.what());
        }
    }

    void update() noexcept
    {
        if (!window_)
            return;

        try
        {
            if (!stop_.load())
            {
                bool redraw = false;
                closed_ = !window_->poll_events(redraw);
                if (closed_)
                    stop_decoding();
                else
                {
                    PreviewImages pending;
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        pending.swap(pending_images_);
                    }
                    redraw |= !pending.empty();
                    for (auto& [stream, image] : pending)
                        images_.insert_or_assign(stream, std::move(image));
                    if (redraw)
                        window_->render(images_);
                }
            }
        }
        catch (const std::exception& error)
        {
            disable(error.what());
        }
        catch (...)
        {
            disable("unknown SDL preview error");
        }

        if (stop_.load())
        {
            window_.reset();
            images_.clear();
        }
    }

    bool closed() const
    {
        return closed_;
    }

private:
    bool stop_decoding()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stop_.exchange(true))
                return false;
            encoded_.clear();
            latest_mjpeg_.clear();
            pending_images_.clear();
            queued_bytes_ = 0;
        }
        wake_.notify_one();
        return true;
    }

    void disable(const char* reason) noexcept
    {
        try
        {
            if (stop_decoding())
                detail::log_warning() << "Ego preview disabled: " << reason << "; recording continues";
        }
        catch (...)
        {
        }
    }

    void decode_loop()
    {
        std::map<core::OrbbecEgoCameraStream, std::unique_ptr<Decoder>> decoders;
        std::map<core::OrbbecEgoCameraStream, uint32_t> epochs;
        const auto decode_frame = [&](const CapturedFrame& frame)
        {
            const auto stream = frame.metadata.stream;
            auto it = decoders.find(stream);
            if (it == decoders.end() || epochs.at(stream) != frame.metadata.capture_epoch)
            {
                it = decoders.insert_or_assign(stream, std::make_unique<Decoder>(frame.metadata.pixel_format)).first;
                epochs[stream] = frame.metadata.capture_epoch;
            }
            RgbFrame image;
            if (it->second->decode(frame, image))
            {
                image.capture_epoch = frame.metadata.capture_epoch;
                std::lock_guard<std::mutex> lock(mutex_);
                if (!stop_.load())
                    pending_images_.insert_or_assign(stream, std::move(image));
            }
        };
        try
        {
            while (!stop_.load())
            {
                std::deque<CapturedFrame> encoded;
                std::map<core::OrbbecEgoCameraStream, CapturedFrame> mjpeg;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    wake_.wait(lock, [this] { return stop_.load() || !encoded_.empty() || !latest_mjpeg_.empty(); });
                    if (stop_.load())
                        break;
                    encoded.swap(encoded_);
                    mjpeg.swap(latest_mjpeg_);
                    queued_bytes_ = 0;
                }
                // Prediction access units must reach the decoder in order; only decoded images may be stale.
                for (const auto& frame : encoded)
                {
                    if (stop_.load())
                        break;
                    decode_frame(frame);
                }
                for (const auto& [_, frame] : mjpeg)
                {
                    if (stop_.load())
                        break;
                    decode_frame(frame);
                }
            }
        }
        catch (const std::exception& error)
        {
            disable(error.what());
        }
        catch (...)
        {
            disable("unknown Ego preview decoder error");
        }
    }

    std::unique_ptr<PreviewWindow> window_;
    PreviewImages images_;
    bool closed_ = false;
    std::atomic<bool> stop_{ false };
    std::mutex mutex_;
    std::condition_variable wake_;
    PreviewImages pending_images_;
    // The worker owns at most one additional bounded batch while decoding.
    static constexpr size_t kMaxQueuedAccessUnits = 64;
    static constexpr size_t kMaxQueuedBytes = 64 * 1024 * 1024;
    std::deque<CapturedFrame> encoded_;
    size_t queued_bytes_ = 0;
    std::map<core::OrbbecEgoCameraStream, CapturedFrame> latest_mjpeg_;
    std::thread worker_;
};

Preview::Preview() : impl_(std::make_unique<Impl>())
{
}
Preview::~Preview() = default;
void Preview::submit(const CapturedFrame& frame) noexcept
{
    impl_->submit(frame);
}
void Preview::update() noexcept
{
    impl_->update();
}
bool Preview::closed() const
{
    return impl_->closed();
}

} // namespace plugins::ego
