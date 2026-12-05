// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "inc/media_transport/transport.hpp"

#include <dlfcn.h>
#include <stdexcept>
namespace isaaccapture::media_transport
{
Plugin::Plugin(const std::string& path)
{
    if (path.empty() || path.front() != '/')
        throw std::invalid_argument("Transport plugin requires an absolute library path");
    void* raw = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!raw)
        throw std::runtime_error(std::string("Cannot load transport plugin: ") + dlerror());
    auto library = std::shared_ptr<void>(raw, [](void* p) { dlclose(p); });
    dlerror();
    auto entry = reinterpret_cast<PluginEntry>(dlsym(raw, "isaac_media_transport_plugin_v2"));
    const char* error = dlerror();
    if (error || !entry)
        throw std::runtime_error("Transport plugin is missing isaac_media_transport_plugin_v2");
    const PluginApi* api = nullptr;
    Transport* instance = nullptr;
    // Destroy provider exceptions before dlclose: their what()/destructor may live in the DSO.
    try
    {
        api = entry();
        if (!api || api->version != 2 || !api->create || !api->destroy)
            throw std::runtime_error("Unsupported transport plugin ABI");
        instance = api->create();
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
    auto object = transport->messages(c, config);
    if (!object)
        throw std::runtime_error("Transport returned no message session");
    return std::shared_ptr<MessageSession>(object.release(),
                                           [owner = transport](MessageSession* p) mutable
                                           {
                                               delete p;
                                               owner.reset();
                                           });
}
std::shared_ptr<Publisher> Plugin::publisher(const Connection& c, const VideoConfig& v) const
{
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
        if (frame && frame->pixels)
        {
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
    auto object = transport->subscriber(c, p, t);
    if (!object)
        throw std::runtime_error("Transport returned no subscriber");
    return std::make_shared<BoundSubscriber>(transport, std::move(object));
}
}
