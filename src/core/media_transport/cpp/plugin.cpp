// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "inc/media_transport/transport.hpp"

#include <dlfcn.h>
#include <limits>
#include <stdexcept>
namespace isaaccapture::media_transport
{
namespace
{
class BoundMessages final : public MessageSession
{
public:
    BoundMessages(std::shared_ptr<Transport> owner,
                  std::unique_ptr<MessageSession> backend,
                  std::optional<ProviderCapabilities> capabilities)
        : owner(std::move(owner)), backend(std::move(backend)), capabilities(capabilities)
    {
    }
    void send(const std::vector<std::uint8_t>& payload, Delivery delivery) override
    {
        validate_payload(payload, delivery);
        const auto required = delivery == Delivery::Reliable ? Capability::ReliableMessages : Capability::LossyMessages;
        if (capabilities && !capabilities->supports(required))
            throw std::invalid_argument("Transport does not support the requested message delivery mode");
        backend->send(payload, delivery);
    }
    std::optional<Message> take() override
    {
        return backend->take();
    }
    MessageStats stats() override
    {
        return backend->stats();
    }
    bool finished() override
    {
        return backend->finished();
    }

private:
    std::shared_ptr<Transport> owner;
    std::unique_ptr<MessageSession> backend;
    std::optional<ProviderCapabilities> capabilities;
};
}

Plugin::Plugin(const std::string& path)
{
    if (path.empty() || path.front() != '/')
        throw std::invalid_argument("Transport plugin requires an absolute library path");
    void* raw = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!raw)
        throw std::runtime_error(std::string("Cannot load transport plugin: ") + dlerror());
    auto library = std::shared_ptr<void>(raw, [](void* p) { dlclose(p); });
    dlerror();
    auto entry = reinterpret_cast<PluginEntry>(dlsym(raw, plugin_entry_name));
    const char* error = dlerror();
    if (error || !entry)
        throw std::runtime_error(std::string("Transport plugin is missing ") + plugin_entry_name);
    const PluginApi* api = nullptr;
    Transport* instance = nullptr;
    // Destroy provider exceptions before dlclose: their what()/destructor may live in the DSO.
    try
    {
        api = entry();
        if (!api || api->version != plugin_abi_version || !api->create || !api->destroy)
            throw std::runtime_error("Unsupported transport plugin ABI");
        dlerror();
        auto describe = reinterpret_cast<CapabilitiesEntry>(dlsym(raw, "isaac_media_transport_capabilities_v1"));
        const auto capability_error = dlerror();
        if (!capability_error && describe)
        {
            const auto* capabilities = describe();
            if (!capabilities || capabilities->version != 1 || capabilities->size < sizeof(ProviderCapabilities))
                throw std::runtime_error("Unsupported transport capabilities ABI");
            provider_capabilities = *capabilities;
        }
        dlerror();
        auto stream_entry = reinterpret_cast<StreamPluginEntry>(dlsym(raw, "isaac_media_transport_streams_v1"));
        const auto stream_error = dlerror();
        const StreamPluginApi* stream_api = nullptr;
        if (!stream_error && stream_entry)
        {
            stream_api = stream_entry();
            if (!stream_api || stream_api->version != 1 || stream_api->size < sizeof(StreamPluginApi) || !stream_api->get)
                throw std::runtime_error("Unsupported continuous-stream plugin ABI");
        }
        instance = api->create();
        if (instance)
        {
            try
            {
                if (stream_api)
                    streams = stream_api->get(instance);
                if ((stream_api && !streams) || (!streams && provider_capabilities &&
                                                 (provider_capabilities->supports(Capability::ContinuousPublish) ||
                                                  provider_capabilities->supports(Capability::ContinuousReceive))))
                    throw std::runtime_error("Continuous stream capability requires a valid extension");
            }
            catch (...)
            {
                api->destroy(instance);
                instance = nullptr;
                throw;
            }
        }
    }
    catch (const std::exception& error)
    {
        throw std::runtime_error(std::string("Transport plugin initialization: ") + error.what());
    }
    catch (...)
    {
        throw std::runtime_error("Transport plugin initialization failed with a non-standard exception");
    }
    if (!instance)
        throw std::runtime_error("Transport plugin creation failed");
    transport = std::shared_ptr<Transport>(instance, [library, destroy = api->destroy](Transport* p) { destroy(p); });
}
std::shared_ptr<MessageSession> Plugin::messages(const Connection& c, const MessageConfig& config) const
{
    if (provider_capabilities && !provider_capabilities->supports(Capability::ReliableMessages) &&
        !provider_capabilities->supports(Capability::LossyMessages))
        throw std::runtime_error("Transport does not support opaque messaging");
    auto object = transport->messages(c, config);
    if (!object)
        throw std::runtime_error("Transport returned no message session");
    return std::make_shared<BoundMessages>(transport, std::move(object), provider_capabilities);
}
std::shared_ptr<Publisher> Plugin::publisher(const Connection& c, const VideoConfig& v) const
{
    codec_name(v.codec);
    const auto feature = v.codec == VideoCodec::H264 ? Capability::H264Publish :
                         v.codec == VideoCodec::HEVC ? Capability::HevcPublish :
                                                       Capability::Av1Publish;
    if (provider_capabilities && !provider_capabilities->supports(feature))
        throw std::runtime_error(std::string("Transport does not support ") + codec_name(v.codec) + " publishing");
    auto object = transport->publisher(c, v);
    if (!object)
        throw std::runtime_error("Transport returned no publisher");
    return std::shared_ptr<Publisher>(object.release(),
                                      [owner = transport](Publisher* p) mutable
                                      {
                                          delete p;
                                          owner.reset();
                                      });
}
namespace
{
struct FrameLease
{
    std::shared_ptr<Transport> transport;
    std::shared_ptr<const std::uint8_t> pixels;
};
class BoundSubscriber final : public Subscriber
{
public:
    BoundSubscriber(std::shared_ptr<Transport> owner, std::unique_ptr<Subscriber> backend)
        : owner(std::move(owner)), backend(std::move(backend))
    {
    }
    std::optional<DecodedFrame> take() override
    {
        auto frame = backend->take();
        if (frame)
        {
            if (!frame->pixels || frame->width <= 0 || frame->height <= 0)
                throw std::runtime_error("Transport returned invalid frame dimensions or storage");
            const auto width = static_cast<std::size_t>(frame->width);
            const auto height = static_cast<std::size_t>(frame->height);
            if (frame->memory == DecodedFrame::Memory::HostRgba)
            {
                if (width > std::numeric_limits<std::size_t>::max() / 4 / height || frame->byte_size < width * height * 4)
                    throw std::runtime_error("Transport returned an invalid RGBA frame");
            }
            else if (frame->memory == DecodedFrame::Memory::CudaNv12)
            {
                const auto rows = height + (height + 1) / 2;
                if (frame->device < 0 || width % 2 || height % 2 || frame->pitch < width ||
                    frame->pitch > std::numeric_limits<std::size_t>::max() / rows ||
                    frame->byte_size < frame->pitch * rows)
                    throw std::runtime_error("Transport returned an invalid CUDA NV12 frame");
            }
            else
                throw std::runtime_error("Transport returned an unknown frame memory type");
            auto lease = std::make_shared<FrameLease>(FrameLease{ owner, frame->pixels });
            frame->pixels = std::shared_ptr<const std::uint8_t>(lease, lease->pixels.get());
        }
        return frame;
    }
    bool finished() override
    {
        return backend->finished();
    }
    ReceiveStats stats() override
    {
        return backend->stats();
    }

private:
    std::shared_ptr<Transport> owner;
    std::unique_ptr<Subscriber> backend;
};
}
std::shared_ptr<Subscriber> Plugin::subscriber(const Connection& c, const std::string& p, const std::string& t) const
{
    if (provider_capabilities)
    {
        const auto memory = c.gpu_decode ? Capability::CudaNv12Receive : Capability::HostRgbaReceive;
        if (!provider_capabilities->supports(memory))
            throw std::runtime_error("Transport does not support the requested receive memory type");
        if (c.immediate_playout && !provider_capabilities->supports(Capability::ImmediatePlayout))
            throw std::runtime_error("Transport does not support immediate playout");
    }
    auto object = transport->subscriber(c, p, t);
    if (!object)
        throw std::runtime_error("Transport returned no subscriber");
    return std::make_shared<BoundSubscriber>(transport, std::move(object));
}
std::shared_ptr<StreamPublisher> Plugin::stream_publisher(const Connection& c, const StreamConfig& config) const
{
    validate_stream_config(config);
    if (!streams || (provider_capabilities && !provider_capabilities->supports(Capability::ContinuousPublish)))
        throw std::runtime_error("Transport does not support continuous-stream publishing");
    auto object = streams->stream_publisher(c, config);
    if (!object)
        throw std::runtime_error("Transport returned no stream publisher");
    return std::shared_ptr<StreamPublisher>(object.release(),
                                            [owner = transport](StreamPublisher* p) mutable
                                            {
                                                delete p;
                                                owner.reset();
                                            });
}
std::shared_ptr<StreamSubscriber> Plugin::stream_subscriber(const Connection& c,
                                                            const std::string& peer,
                                                            const StreamConfig& config) const
{
    validate_stream_config(config);
    if (!streams || (provider_capabilities && !provider_capabilities->supports(Capability::ContinuousReceive)))
        throw std::runtime_error("Transport does not support continuous-stream reception");
    auto object = streams->stream_subscriber(c, peer, config);
    if (!object)
        throw std::runtime_error("Transport returned no stream subscriber");
    return std::shared_ptr<StreamSubscriber>(object.release(),
                                             [owner = transport](StreamSubscriber* p) mutable
                                             {
                                                 delete p;
                                                 owner.reset();
                                             });
}
}
