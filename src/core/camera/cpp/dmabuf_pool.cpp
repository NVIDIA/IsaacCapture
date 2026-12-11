// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inc/camera/dmabuf_pool.hpp"

#include "inc/camera/cuda_pool.hpp"

#include <stdexcept>
#include <utility>

#ifdef CAMERA_HAS_DMABUF
#    include <EGL/egl.h>
#    include <EGL/eglext.h>

#    include <cstring>
#    include <dlfcn.h>
#    include <mutex>
#    include <nvbufsurface.h>
#    include <optional>
#    include <unistd.h>
#endif

namespace core::camera
{

namespace
{

void check_slot_count(std::uint32_t slot_count)
{
    if (slot_count == 0 || slot_count > MAX_SLOTS_PER_STREAM)
    {
        throw std::invalid_argument("a dmabuf pool needs between 1 and " + std::to_string(MAX_SLOTS_PER_STREAM) +
                                    " slots");
    }
}

#ifdef CAMERA_HAS_DMABUF

// The board's functions this file calls. They are looked up in the board's libraries when
// dmabuf memory is first used, so the library and what links it run on any other machine.
#    define CAMERA_NVBUFSURFACE_FUNCTIONS(X)                                                                           \
        X(NvBufSurfaceAllocate)                                                                                        \
        X(NvBufSurfaceDestroy)                                                                                         \
        X(NvBufSurfaceFromFd)                                                                                          \
        X(NvBufSurfaceImport)                                                                                          \
        X(NvBufSurfaceGetMapParams)                                                                                    \
        X(NvBufSurfaceMapEglImage)                                                                                     \
        X(NvBufSurfaceUnMapEglImage)

#    define CAMERA_EGL_FUNCTIONS(X)                                                                                    \
        X(eglGetDisplay)                                                                                               \
        X(eglInitialize)                                                                                               \
        X(eglQueryString)                                                                                              \
        X(eglGetProcAddress)

struct Board
{
#    define X(name) decltype(&::name) name = nullptr;
    CAMERA_NVBUFSURFACE_FUNCTIONS(X)
    CAMERA_EGL_FUNCTIONS(X)
#    undef X

    std::string unavailable; // why dmabuf memory cannot be used; empty when it can
};

Board load_board()
{
    Board board;
    // Never closed: the libraries keep state for the life of the process. The buffer library
    // is asked for by the name it gives itself, version and all, which is the name a program
    // linked against it would ask for. The name says little: JetPack 6 and JetPack 7 both
    // call it 1.0.0 and lay its structures out differently. So this file is built against
    // the headers of the JetPack it runs on, and what the board says of a buffer is checked
    // against what CUDA sees of it.
    void* const buffers = ::dlopen("libnvbufsurface.so.1.0.0", RTLD_NOW | RTLD_LOCAL);
    void* const egl = ::dlopen("libEGL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (buffers == nullptr)
    {
        // Looked for only to say which it is; a version this build does not know is not used.
        void* const another = ::dlopen("libnvbufsurface.so", RTLD_LAZY | RTLD_LOCAL);
        board.unavailable =
            another != nullptr ?
                "the board's buffer library is not libnvbufsurface.so.1.0.0, the version this build of the camera "
                "library knows" :
                "the board's library libnvbufsurface.so.1.0.0 cannot be loaded: this is not a Jetson";
        return board;
    }
    if (egl == nullptr)
    {
        board.unavailable = "the board's library libEGL.so.1 cannot be loaded: this is not a Jetson";
        return board;
    }
#    define X(name)                                                                                                    \
        board.name = reinterpret_cast<decltype(board.name)>(::dlsym(library, #name));                                  \
        if (board.name == nullptr && board.unavailable.empty())                                                        \
        {                                                                                                              \
            board.unavailable = std::string("the board's libraries have no ") + #name;                                 \
        }
    void* library = buffers;
    CAMERA_NVBUFSURFACE_FUNCTIONS(X)
    library = egl;
    CAMERA_EGL_FUNCTIONS(X)
#    undef X
    return board;
}

const Board& board()
{
    static const Board loaded = load_board();
    return loaded;
}

const Board& usable_board()
{
    const Board& loaded = board();
    if (!loaded.unavailable.empty())
    {
        throw std::runtime_error("dmabuf memory cannot be used: " + loaded.unavailable);
    }
    return loaded;
}

// The process's EGL display, started on first use: the board's default one where there is a
// display server to give it, else the display of the GPU itself. An EGL image, which is how a
// buffer reaches CUDA and a camera SDK, needs it. Never terminated: it is the process's.
EGLDisplay egl_display()
{
    static const EGLDisplay started = []() -> EGLDisplay
    {
        const Board& egl = usable_board();
        EGLDisplay display = egl.eglGetDisplay(EGL_DEFAULT_DISPLAY);
        if (display != EGL_NO_DISPLAY && egl.eglInitialize(display, nullptr, nullptr))
        {
            return display;
        }
        const char* const extensions = egl.eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
        const auto devices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(egl.eglGetProcAddress("eglQueryDevicesEXT"));
        const auto display_of =
            reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(egl.eglGetProcAddress("eglGetPlatformDisplayEXT"));
        EGLDeviceEXT device = nullptr;
        EGLint count = 0;
        if (extensions == nullptr || std::strstr(extensions, "EGL_EXT_platform_device") == nullptr ||
            devices == nullptr || display_of == nullptr || !devices(1, &device, &count) || count < 1)
        {
            return EGL_NO_DISPLAY;
        }
        display = display_of(EGL_PLATFORM_DEVICE_EXT, device, nullptr);
        return display != EGL_NO_DISPLAY && egl.eglInitialize(display, nullptr, nullptr) ? display : EGL_NO_DISPLAY;
    }();
    if (started == EGL_NO_DISPLAY)
    {
        throw std::runtime_error("EGL cannot be started on this board, and its buffers are shared as EGL images");
    }
    return started;
}

NvBufSurfaceColorFormat colour_of(PixelFormat format)
{
    switch (format)
    {
    case PixelFormat::BGRA8:
        return NVBUF_COLOR_FORMAT_BGRA;
    case PixelFormat::RGBA8:
        return NVBUF_COLOR_FORMAT_RGBA;
    case PixelFormat::NV12:
        // The board calls its plain NV12 BT.601 in limited range. What a camera SDK writes
        // into it can differ: the stream's color_range and color_matrix say what is there.
        return NVBUF_COLOR_FORMAT_NV12;
    case PixelFormat::GRAY8:
        return NVBUF_COLOR_FORMAT_GRAY8;
    case PixelFormat::YUYV:
        return NVBUF_COLOR_FORMAT_YUYV;
    }
    throw std::invalid_argument("a dmabuf of a pixel format this build does not know");
}

NvBufSurfaceLayout layout_of(DmabufLayout layout)
{
    return layout == DmabufLayout::BLOCKS ? NVBUF_LAYOUT_BLOCK_LINEAR : NVBUF_LAYOUT_PITCH;
}

std::string name_of(const StreamDescription& stream)
{
    return std::to_string(stream.width) + "x" + std::to_string(stream.height) + " in " +
           (stream.dmabuf_layout == DmabufLayout::BLOCKS ? "blocks" : "rows");
}

// What the board says of a buffer: its planes, its size and the heights of its blocks.
NvBufSurfaceMapParams map_params_of(const NvBufSurface* surface)
{
    NvBufSurfaceMapParams found;
    std::memset(&found, 0, sizeof(found));
    if (board().NvBufSurfaceGetMapParams(surface, 0, &found) != 0)
    {
        throw std::runtime_error("the board does not say how a buffer is laid out");
    }
    return found;
}

// One buffer in this process: allocated here, or imported from another process's descriptor.
// An EGL image of it is what CUDA and a camera SDK take; the board keeps one per buffer, so a
// buffer whose camera maps it for its SDK is not also given to CUDA here.
class Buffer
{
public:
    // A new buffer for one image of the stream.
    explicit Buffer(const StreamDescription& stream)
    {
        NvBufSurfaceAllocateParams wanted;
        std::memset(&wanted, 0, sizeof(wanted));
        wanted.params.width = stream.width;
        wanted.params.height = stream.height;
        wanted.params.memType = NVBUF_MEM_SURFACE_ARRAY;
        wanted.params.layout = layout_of(stream.dmabuf_layout);
        wanted.params.colorFormat = colour_of(stream.pixel_format);
        wanted.memtag = NvBufSurfaceTag_CAMERA;
        if (usable_board().NvBufSurfaceAllocate(&m_surface, 1, &wanted) != 0 || m_surface == nullptr)
        {
            throw std::runtime_error("the board has no buffer of " + name_of(stream) + " for stream '" + stream.id + "'");
        }
        m_surface->numFilled = 1; // the board's encoder and image hardware refuse a surface that says it is empty
    }

    // Another process's buffer, from its descriptor and the stream's description.
    Buffer(UniqueFd descriptor, const StreamDescription& stream)
    {
        // The size of what the descriptor holds is the kernel's to say, not the description's.
        const off_t held = ::lseek(descriptor.get(), 0, SEEK_END);
        if (held < 0 || static_cast<std::uint64_t>(held) < stream.slot_bytes)
        {
            throw std::invalid_argument("a descriptor of stream '" + stream.id + "' does not hold a slot of " +
                                        std::to_string(stream.slot_bytes) + " bytes");
        }
        NvBufSurfaceMapParams sent;
        std::memset(&sent, 0, sizeof(sent));
        sent.num_planes = stream.plane_count;
        sent.fd = static_cast<std::uint64_t>(descriptor.get());
        sent.totalSize = static_cast<std::uint32_t>(stream.slot_bytes);
        sent.memType = NVBUF_MEM_SURFACE_ARRAY;
        sent.layout = layout_of(stream.dmabuf_layout);
        sent.colorFormat = colour_of(stream.pixel_format);
        for (std::uint32_t plane = 0; plane < stream.plane_count; ++plane)
        {
            const PlaneSize size = plane_size_of(stream.pixel_format, stream.width, stream.height, plane);
            // A plane ends where the next one starts, the last one at the buffer's end.
            const std::uint64_t end =
                plane + 1 < stream.plane_count ? stream.planes[plane + 1].offset_bytes : stream.slot_bytes;
            sent.planes[plane].width = plane == 0 ? stream.width : (stream.width + 1) / 2;
            sent.planes[plane].height = static_cast<std::uint32_t>(size.rows);
            sent.planes[plane].pitch = stream.planes[plane].stride_bytes;
            sent.planes[plane].offset = stream.planes[plane].offset_bytes;
            sent.planes[plane].psize = static_cast<std::uint32_t>(end - stream.planes[plane].offset_bytes);
            sent.planes[plane].blockheightlog2 = stream.block_height_log2[plane];
        }
        if (usable_board().NvBufSurfaceImport(&m_surface, &sent) != 0 || m_surface == nullptr)
        {
            throw std::runtime_error("a descriptor of stream '" + stream.id + "' is not a buffer of " +
                                     name_of(stream) + " as the stream describes it");
        }
        // The descriptor is the buffer's from here: the board closes it with the buffer.
        (void)descriptor.release();
        m_surface->numFilled = 1;
    }

    ~Buffer()
    {
        m_cuda.reset();
        if (m_egl_mapped)
        {
            board().NvBufSurfaceUnMapEglImage(m_surface, 0);
        }
        board().NvBufSurfaceDestroy(m_surface);
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    int descriptor() const
    {
        return static_cast<int>(m_surface->surfaceList[0].bufferDesc);
    }

    // What the allocator says of the buffer.
    NvBufSurfaceMapParams layout() const
    {
        return map_params_of(m_surface);
    }

    // Gives the buffer to CUDA, which then has an address for each plane.
    void give_to_cuda(const StreamDescription& stream, bool writable)
    {
        if (m_cuda)
        {
            return;
        }
        egl_display();
        if (!m_egl_mapped)
        {
            if (board().NvBufSurfaceMapEglImage(m_surface, 0) != 0)
            {
                throw std::runtime_error("the board gives no EGL image of a buffer of stream '" + stream.id + "'");
            }
            m_egl_mapped = true;
        }
        CudaEglImage image(m_surface->surfaceList[0].mappedAddr.eglImage, writable);
        // CUDA's rows have to be the description's: a reader steps through a plane by them.
        if (image.plane_count() < stream.plane_count || image.stride_bytes() != stream.planes[0].stride_bytes)
        {
            throw std::runtime_error("CUDA sees a buffer of stream '" + stream.id + "' with " +
                                     std::to_string(image.plane_count()) + " planes and rows of " +
                                     std::to_string(image.stride_bytes()) + " bytes, not as the stream describes it");
        }
        m_cuda.emplace(std::move(image));
    }

    const CudaEglImage& cuda() const
    {
        return *m_cuda;
    }

private:
    NvBufSurface* m_surface = nullptr;
    bool m_egl_mapped = false;
    std::optional<CudaEglImage> m_cuda;
};

// The slots of one stream.
struct Buffers
{
    StreamDescription stream;
    std::vector<std::unique_ptr<Buffer>> slots;

    Buffer& at(std::uint32_t slot) const
    {
        if (slot >= slots.size())
        {
            throw std::out_of_range("slot " + std::to_string(slot) + " of a dmabuf pool with " +
                                    std::to_string(slots.size()) + " slots");
        }
        return *slots[slot];
    }

    CudaAddress cuda_plane(std::uint32_t slot, std::uint32_t plane) const
    {
        const Buffer& buffer = at(slot);
        if (plane >= stream.plane_count)
        {
            throw std::out_of_range("the image has no plane " + std::to_string(plane));
        }
        return buffer.cuda().plane(plane);
    }

    void refuse_blocks() const
    {
        if (stream.dmabuf_layout == DmabufLayout::BLOCKS)
        {
            throw std::logic_error("stream '" + stream.id +
                                   "' is in buffers of blocks, which CUDA has no address for: they go to the "
                                   "board's encoder and image hardware by their descriptor");
        }
    }
};

#else

const char* const NOT_BUILT =
    "this build of the camera library has no dmabuf memory (a Jetson's headers were "
    "not found when it was built)";

[[noreturn]] void not_built()
{
    throw std::runtime_error(std::string("dmabuf memory cannot be used: ") + NOT_BUILT);
}

#endif

} // namespace

#ifdef CAMERA_HAS_DMABUF

namespace
{

// Writes into a stream what the allocator decided for a buffer of it.
void take_layout(const NvBufSurfaceMapParams& found, StreamDescription& stream)
{
    stream.memory = MemoryKind::DMABUF;
    stream.plane_count = plane_count_of(stream.pixel_format);
    if (found.num_planes != stream.plane_count)
    {
        throw std::runtime_error("the board's buffer of " + name_of(stream) + " has " +
                                 std::to_string(found.num_planes) + " planes, not the " +
                                 std::to_string(stream.plane_count) + " of the stream's pixel format");
    }
    stream.slot_bytes = found.totalSize;
    stream.block_height_log2 = {};
    for (std::uint32_t plane = 0; plane < stream.plane_count; ++plane)
    {
        stream.planes[plane] = { found.planes[plane].offset, found.planes[plane].pitch };
        if (stream.dmabuf_layout == DmabufLayout::BLOCKS)
        {
            stream.block_height_log2[plane] = found.planes[plane].blockheightlog2;
        }
    }
}

} // namespace

std::string dmabuf_unavailable()
{
    return board().unavailable;
}

void describe_dmabuf_stream(StreamDescription& stream)
{
    take_layout(Buffer(stream).layout(), stream);
}

void describe_dmabuf_stream(StreamDescription& stream, int descriptor)
{
    // The board knows a buffer of this process by the descriptor it gave it.
    NvBufSurface* surface = nullptr;
    if (usable_board().NvBufSurfaceFromFd(descriptor, reinterpret_cast<void**>(&surface)) != 0 || surface == nullptr ||
        surface->surfaceList == nullptr)
    {
        throw std::runtime_error("the descriptor a camera brought for stream '" + stream.id +
                                 "' is not a buffer of the board's in this process");
    }
    const NvBufSurfaceParams& image = surface->surfaceList[0];
    if (image.width != stream.width || image.height != stream.height)
    {
        throw std::invalid_argument("the buffer a camera brought for stream '" + stream.id + "' is an image of " +
                                    std::to_string(image.width) + "x" + std::to_string(image.height) + ", not of " +
                                    std::to_string(stream.width) + "x" + std::to_string(stream.height));
    }
    stream.dmabuf_layout = image.layout == NVBUF_LAYOUT_BLOCK_LINEAR ? DmabufLayout::BLOCKS : DmabufLayout::ROWS;
    take_layout(map_params_of(surface), stream);
}

void* dmabuf_display()
{
    return egl_display();
}

struct DmabufPool::Impl
{
    Buffers buffers; // allocated here; without slots in a pool of buffers a camera brought
    std::vector<UniqueFd> brought; // a camera's own buffers, one per slot
    std::mutex cuda_mutex;
    bool given_to_cuda = false;
};

DmabufPool::DmabufPool(const StreamDescription& stream)
{
    check_slot_count(stream.slot_count);
    m_impl = std::make_unique<Impl>();
    m_impl->buffers.stream = stream;
    for (std::uint32_t slot = 0; slot < stream.slot_count; ++slot)
    {
        m_impl->buffers.slots.push_back(std::make_unique<Buffer>(stream));
    }
    // Readers are told the stream's description, so the buffers have to be as it says.
    StreamDescription allocators = stream;
    take_layout(m_impl->buffers.at(0).layout(), allocators);
    bool same = allocators.slot_bytes == stream.slot_bytes && allocators.plane_count == stream.plane_count &&
                allocators.block_height_log2 == stream.block_height_log2;
    for (std::uint32_t plane = 0; same && plane < stream.plane_count; ++plane)
    {
        same = allocators.planes[plane].offset_bytes == stream.planes[plane].offset_bytes &&
               allocators.planes[plane].stride_bytes == stream.planes[plane].stride_bytes;
    }
    if (!same)
    {
        throw std::invalid_argument("stream '" + stream.id +
                                    "' is in dmabuf memory and not described as the board's allocator lays its "
                                    "buffers out: describe it with describe_dmabuf_stream()");
    }
}

DmabufPool::DmabufPool(const StreamDescription& stream, std::vector<UniqueFd> descriptors)
{
    check_slot_count(stream.slot_count);
    usable_board();
    if (descriptors.size() != stream.slot_count)
    {
        throw std::invalid_argument("stream '" + stream.id + "' has " + std::to_string(stream.slot_count) +
                                    " slots and its camera brought " + std::to_string(descriptors.size()) + " buffers");
    }
    for (const UniqueFd& descriptor : descriptors)
    {
        // The size of what the descriptor holds is the kernel's to say, as for a reader.
        const off_t held = ::lseek(descriptor.get(), 0, SEEK_END);
        if (held < 0 || static_cast<std::uint64_t>(held) < stream.slot_bytes)
        {
            throw std::invalid_argument("a buffer the camera brought for stream '" + stream.id +
                                        "' does not hold a slot of " + std::to_string(stream.slot_bytes) + " bytes");
        }
    }
    m_impl = std::make_unique<Impl>();
    m_impl->buffers.stream = stream;
    m_impl->brought = std::move(descriptors);
}

DmabufPool::~DmabufPool() = default;

std::uint32_t DmabufPool::slot_count() const
{
    return static_cast<std::uint32_t>(m_impl->brought.empty() ? m_impl->buffers.slots.size() : m_impl->brought.size());
}

int DmabufPool::descriptor(std::uint32_t slot) const
{
    if (!m_impl->brought.empty())
    {
        if (slot >= m_impl->brought.size())
        {
            throw std::out_of_range("slot " + std::to_string(slot) + " of a dmabuf pool with " +
                                    std::to_string(m_impl->brought.size()) + " slots");
        }
        return m_impl->brought[slot].get();
    }
    return m_impl->buffers.at(slot).descriptor();
}

CudaAddress DmabufPool::cuda_plane(std::uint32_t slot, std::uint32_t plane)
{
    if (!m_impl->brought.empty())
    {
        throw std::logic_error("stream '" + m_impl->buffers.stream.id +
                               "' is in buffers its camera brought, which the camera's SDK fills");
    }
    m_impl->buffers.refuse_blocks();
    {
        const std::lock_guard<std::mutex> lock(m_impl->cuda_mutex);
        if (!m_impl->given_to_cuda)
        {
            for (const std::unique_ptr<Buffer>& buffer : m_impl->buffers.slots)
            {
                buffer->give_to_cuda(m_impl->buffers.stream, true);
            }
            m_impl->given_to_cuda = true;
        }
    }
    return m_impl->buffers.cuda_plane(slot, plane);
}

struct DmabufPoolView::Impl
{
    Buffers buffers;
};

DmabufPoolView::DmabufPoolView(std::vector<UniqueFd> descriptors, const StreamDescription& stream)
{
    check_slot_count(stream.slot_count);
    usable_board();
    if (descriptors.size() != stream.slot_count)
    {
        throw std::invalid_argument("stream '" + stream.id + "' has " + std::to_string(stream.slot_count) +
                                    " slots in dmabuf memory and came with " + std::to_string(descriptors.size()) +
                                    " descriptors");
    }
    m_impl = std::make_unique<Impl>();
    m_impl->buffers.stream = stream;
    for (UniqueFd& descriptor : descriptors)
    {
        m_impl->buffers.slots.push_back(std::make_unique<Buffer>(std::move(descriptor), stream));
        if (stream.dmabuf_layout == DmabufLayout::ROWS)
        {
            m_impl->buffers.slots.back()->give_to_cuda(stream, false);
        }
    }
}

DmabufPoolView::~DmabufPoolView() = default;
DmabufPoolView::DmabufPoolView(DmabufPoolView&& other) noexcept = default;
DmabufPoolView& DmabufPoolView::operator=(DmabufPoolView&& other) noexcept = default;

std::uint32_t DmabufPoolView::slot_count() const
{
    return static_cast<std::uint32_t>(m_impl->buffers.slots.size());
}

int DmabufPoolView::descriptor(std::uint32_t slot) const
{
    return m_impl->buffers.at(slot).descriptor();
}

std::uint32_t DmabufPoolView::device_index() const
{
    return 0; // a Jetson has one device
}

CudaAddress DmabufPoolView::cuda_plane(std::uint32_t slot, std::uint32_t plane) const
{
    m_impl->buffers.refuse_blocks();
    return m_impl->buffers.cuda_plane(slot, plane);
}

#else

std::string dmabuf_unavailable()
{
    return NOT_BUILT;
}

void describe_dmabuf_stream(StreamDescription&)
{
    not_built();
}

void describe_dmabuf_stream(StreamDescription&, int)
{
    not_built();
}

void* dmabuf_display()
{
    not_built();
}

struct DmabufPool::Impl
{
};

DmabufPool::DmabufPool(const StreamDescription& stream)
{
    check_slot_count(stream.slot_count);
    not_built();
}

DmabufPool::DmabufPool(const StreamDescription& stream, std::vector<UniqueFd>)
{
    check_slot_count(stream.slot_count);
    not_built();
}

DmabufPool::~DmabufPool() = default;

std::uint32_t DmabufPool::slot_count() const
{
    return 0;
}

int DmabufPool::descriptor(std::uint32_t) const
{
    return -1;
}

CudaAddress DmabufPool::cuda_plane(std::uint32_t, std::uint32_t)
{
    not_built();
}

struct DmabufPoolView::Impl
{
};

DmabufPoolView::DmabufPoolView(std::vector<UniqueFd>, const StreamDescription& stream)
{
    check_slot_count(stream.slot_count);
    not_built();
}

DmabufPoolView::~DmabufPoolView() = default;
DmabufPoolView::DmabufPoolView(DmabufPoolView&& other) noexcept = default;
DmabufPoolView& DmabufPoolView::operator=(DmabufPoolView&& other) noexcept = default;

std::uint32_t DmabufPoolView::slot_count() const
{
    return 0;
}

int DmabufPoolView::descriptor(std::uint32_t) const
{
    return -1;
}

std::uint32_t DmabufPoolView::device_index() const
{
    return 0;
}

CudaAddress DmabufPoolView::cuda_plane(std::uint32_t, std::uint32_t) const
{
    not_built();
}

#endif

} // namespace core::camera
