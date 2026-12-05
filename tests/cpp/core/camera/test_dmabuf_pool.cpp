// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <camera/camera_host.hpp>
#include <camera/camera_reader.hpp>
#include <camera/cuda_pool.hpp>
#include <camera/dmabuf_pool.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unistd.h>
#include <vector>

using namespace core::camera;
using namespace std::chrono_literals;
using Catch::Matchers::ContainsSubstring;

namespace
{

// A stream as a camera describes it before the board lays it out.
StreamDescription stream_of(PixelFormat format, DmabufLayout layout, std::uint32_t slot_count = 3)
{
    StreamDescription stream;
    stream.id = "head/left";
    stream.pixel_format = format;
    stream.memory = MemoryKind::DMABUF;
    stream.width = 640;
    stream.height = 480;
    stream.dmabuf_layout = layout;
    stream.slot_count = slot_count;
    stream.frame_rate = 30.0;
    return stream;
}

// The same, laid out by hand: what a camera would say on a machine that is not a Jetson.
StreamDescription by_hand(std::uint32_t slot_count = 3)
{
    StreamDescription stream = stream_of(PixelFormat::GRAY8, DmabufLayout::ROWS, slot_count);
    stream.plane_count = 1;
    stream.planes[0] = { .offset_bytes = 0, .stride_bytes = stream.width };
    stream.slot_bytes = std::uint64_t{ stream.width } * stream.height;
    return stream;
}

StreamDescription described(PixelFormat format, DmabufLayout layout, std::uint32_t slot_count = 3)
{
    StreamDescription stream = stream_of(format, layout, slot_count);
    describe_dmabuf_stream(stream);
    return stream;
}

// What another process ends up with after the pool's descriptors were sent to it.
std::vector<UniqueFd> duplicate_descriptors(const DmabufPool& pool)
{
    std::vector<UniqueFd> result;
    for (std::uint32_t slot = 0; slot < pool.slot_count(); ++slot)
    {
        result.emplace_back(::fcntl(pool.descriptor(slot), F_DUPFD_CLOEXEC, 0));
        REQUIRE(result.back().valid());
    }
    return result;
}

// The bytes of a plane from its first row to the end of its last.
std::uint64_t plane_bytes(const StreamDescription& stream, std::uint32_t plane)
{
    const PlaneSize size = plane_size_of(stream.pixel_format, stream.width, stream.height, plane);
    return stream.planes[plane].stride_bytes * (size.rows - 1) + size.row_bytes;
}

std::vector<std::byte> bytes_of(std::uint64_t count, std::uint8_t first)
{
    std::vector<std::byte> bytes(count);
    for (std::uint64_t i = 0; i < count; ++i)
    {
        bytes[i] = static_cast<std::byte>(static_cast<std::uint8_t>(first + i));
    }
    return bytes;
}

std::vector<std::byte> read_from(CudaAddress address, std::uint64_t count)
{
    std::vector<std::byte> bytes(count);
    copy_from_cuda(cuda_device_uuid(0), bytes, address);
    return bytes;
}

std::size_t open_descriptors()
{
    return static_cast<std::size_t>(
        std::distance(std::filesystem::directory_iterator("/proc/self/fd"), std::filesystem::directory_iterator()));
}

// Which buffer a DMA-BUF descriptor is of: descriptors of one buffer share it.
ino_t buffer_of(int descriptor)
{
    struct stat status = {};
    REQUIRE(::fstat(descriptor, &status) == 0);
    return status.st_ino;
}

// A camera whose SDK is handed the buffers, as far as the library sees one: the test plays
// the SDK and says which buffer it filled.
struct SdkControl
{
    std::mutex mutex;
    FrameOutput* output = nullptr;
    std::vector<std::uint32_t> with_sdk; // the slots whose buffers the SDK has
    std::vector<int> buffers; // every slot's DMA-BUF, as the SDK was handed it

    // The SDK fills the buffer it has had longest, and the camera publishes it.
    std::optional<std::uint32_t> capture()
    {
        std::uint32_t slot = 0;
        {
            const std::lock_guard<std::mutex> lock(mutex);
            if (with_sdk.empty())
            {
                return std::nullopt;
            }
            slot = with_sdk.front();
            with_sdk.erase(with_sdk.begin());
        }
        output->claim(0, slot);
        ImageInfo image;
        image.slot = slot;
        output->publish({ &image, 1 }, {});
        return slot;
    }
};

class SdkSource final : public CameraSource
{
public:
    SdkSource(SdkControl& control, StreamDescription stream) : m_control(control), m_stream(std::move(stream))
    {
    }

    GroupDescription describe() const override
    {
        return { .id = "head", .streams = { m_stream } };
    }

    void start(FrameOutput& output) override
    {
        m_control.output = &output;
        for (std::uint32_t slot = 0; slot < output.slot_count(0); ++slot)
        {
            m_control.buffers.push_back(output.slot_dmabuf(0, slot));
        }
        output.on_slot_free(
            [this](std::size_t, std::uint32_t slot)
            {
                const std::lock_guard<std::mutex> lock(m_control.mutex);
                m_control.with_sdk.push_back(slot);
            });
    }

    void stop() override
    {
        m_control.output = nullptr;
    }

private:
    SdkControl& m_control;
    StreamDescription m_stream;
};

// A camera whose SDK fills only buffers it allocated itself, as far as the library sees one:
// the buffers are the board's, made by the test in the SDK's place, and outlive the source.
struct OwnBuffers
{
    std::unique_ptr<DmabufPool> sdk; // the SDK's buffers, once the library has said how many
    int asked = 0; // how often the library asked for them
    bool lost = false;
    FrameOutput* output = nullptr;
};

class OwnBufferSource final : public CameraSource
{
public:
    OwnBufferSource(OwnBuffers& own, DmabufLayout layout) : m_own(own)
    {
        // The stream is described from a buffer of the SDK's: the first one it makes.
        const StreamDescription made = described(PixelFormat::NV12, layout, 1);
        const DmabufPool first(made);
        m_stream = stream_of(PixelFormat::NV12, DmabufLayout::ROWS, 0);
        describe_dmabuf_stream(m_stream, first.descriptor(0));
    }

    GroupDescription describe() const override
    {
        return { .id = "head", .streams = { m_stream } };
    }

    std::vector<UniqueFd> own_dmabufs(std::size_t, std::uint32_t slot_count) override
    {
        ++m_own.asked;
        StreamDescription wanted = m_stream;
        wanted.slot_count = slot_count;
        m_own.sdk = std::make_unique<DmabufPool>(wanted);
        return duplicate_descriptors(*m_own.sdk);
    }

    void start(FrameOutput& output) override
    {
        m_own.output = &output;
    }

    void stop() override
    {
        m_own.output = nullptr;
    }

    bool lost() const override
    {
        return m_own.lost;
    }

private:
    OwnBuffers& m_own;
    StreamDescription m_stream;
};

class TemporaryDirectory
{
public:
    TemporaryDirectory()
    {
        std::string pattern = (std::filesystem::temp_directory_path() / "camera_dmabuf_XXXXXX").string();
        REQUIRE(::mkdtemp(pattern.data()) != nullptr);
        m_path = pattern;
    }

    ~TemporaryDirectory()
    {
        std::error_code ignored;
        std::filesystem::remove_all(m_path, ignored);
    }

    std::string socket_path() const
    {
        return (m_path / "cameras.sock").string();
    }

private:
    std::filesystem::path m_path;
};

} // namespace

TEST_CASE("a dmabuf pool without slots is refused", "[unit][camera][dmabuf_pool]")
{
    // Before the board is asked for anything, so also where there is none.
    REQUIRE_THROWS_AS(DmabufPool(by_hand(0)), std::invalid_argument);
    REQUIRE_THROWS_AS(DmabufPool(by_hand(MAX_SLOTS_PER_STREAM + 1)), std::invalid_argument);
    REQUIRE_THROWS_AS(DmabufPoolView({}, by_hand(0)), std::invalid_argument);
}

TEST_CASE("dmabuf memory says why it cannot be used on another machine", "[unit][camera][dmabuf_pool]")
{
    if (dmabuf_unavailable().empty())
    {
        SKIP("this machine is a Jetson");
    }
    StreamDescription stream = stream_of(PixelFormat::NV12, DmabufLayout::ROWS);
    REQUIRE_THROWS_WITH(describe_dmabuf_stream(stream), ContainsSubstring("dmabuf memory cannot be used"));
    REQUIRE_THROWS_WITH(describe_dmabuf_stream(stream, 0), ContainsSubstring("dmabuf memory cannot be used"));
    REQUIRE_THROWS_WITH(DmabufPool(by_hand()), ContainsSubstring(dmabuf_unavailable()));
    REQUIRE_THROWS_WITH(DmabufPool(by_hand(), {}), ContainsSubstring(dmabuf_unavailable()));
    REQUIRE_THROWS_WITH(DmabufPoolView({}, by_hand()), ContainsSubstring(dmabuf_unavailable()));
    REQUIRE_THROWS_WITH(dmabuf_display(), ContainsSubstring(dmabuf_unavailable()));

    // A camera in it is not published, and the plugin goes on without it.
    TemporaryDirectory directory;
    SdkControl control;
    CameraHost host(directory.socket_path());
    REQUIRE_THROWS_WITH(host.add_camera(std::make_unique<SdkSource>(control, by_hand())),
                        ContainsSubstring("dmabuf memory cannot be used"));
    REQUIRE(host.camera_count() == 0);
}

TEST_CASE("the board lays out a stream in dmabuf memory", "[gpu][camera][dmabuf_pool]")
{
    if (!dmabuf_unavailable().empty())
    {
        SKIP(dmabuf_unavailable());
    }
    for (const DmabufLayout layout : { DmabufLayout::ROWS, DmabufLayout::BLOCKS })
    {
        const StreamDescription stream = described(PixelFormat::NV12, layout);
        REQUIRE(stream.memory == MemoryKind::DMABUF);
        REQUIRE(stream.dmabuf_layout == layout);
        REQUIRE(stream.plane_count == 2);
        REQUIRE(stream.planes[0].offset_bytes == 0);
        REQUIRE(stream.planes[0].stride_bytes >= stream.width);
        REQUIRE(stream.planes[1].offset_bytes >= stream.planes[0].stride_bytes * stream.height);
        REQUIRE(stream.slot_bytes >= stream.planes[1].offset_bytes + plane_bytes(stream, 1));
        REQUIRE(stream.descriptor_count() == stream.slot_count);
        // What the board says is a description the library takes, for both sides.
        REQUIRE(problem_with(GroupDescription{ .id = "head", .streams = { stream } }).empty());
    }
    // Blocks have a height, rows have none.
    REQUIRE(described(PixelFormat::NV12, DmabufLayout::ROWS).block_height_log2 == std::array<std::uint32_t, 2>{});

    for (const PixelFormat format : { PixelFormat::GRAY8, PixelFormat::BGRA8, PixelFormat::RGBA8 })
    {
        const StreamDescription stream = described(format, DmabufLayout::ROWS);
        REQUIRE(stream.plane_count == 1);
        REQUIRE(stream.planes[0].stride_bytes >= plane_size_of(format, stream.width, stream.height, 0).row_bytes);
        REQUIRE(stream.slot_bytes >= plane_bytes(stream, 0));
        REQUIRE(problem_with(GroupDescription{ .id = "head", .streams = { stream } }).empty());
    }
}

TEST_CASE("a view of a dmabuf pool sees what the owner writes", "[gpu][camera][dmabuf_pool]")
{
    if (!dmabuf_unavailable().empty())
    {
        SKIP(dmabuf_unavailable());
    }
    const StreamDescription stream = described(PixelFormat::NV12, DmabufLayout::ROWS);
    DmabufPool pool(stream);
    REQUIRE(pool.slot_count() == 3);
    REQUIRE_THROWS_AS(pool.descriptor(3), std::out_of_range);
    REQUIRE_THROWS_AS(pool.cuda_plane(3, 0), std::out_of_range);
    REQUIRE_THROWS_AS(pool.cuda_plane(0, 2), std::out_of_range);

    // Each slot is a buffer of its own.
    std::set<ino_t> buffers;
    for (std::uint32_t slot = 0; slot < pool.slot_count(); ++slot)
    {
        buffers.insert(buffer_of(pool.descriptor(slot)));
    }
    REQUIRE(buffers.size() == pool.slot_count());

    const CudaDeviceUuid device = cuda_device_uuid(0);
    const std::vector<std::byte> luma = bytes_of(plane_bytes(stream, 0), 3);
    const std::vector<std::byte> chroma = bytes_of(plane_bytes(stream, 1), 101);
    const std::vector<std::byte> other = bytes_of(plane_bytes(stream, 0), 42);
    copy_to_cuda(device, pool.cuda_plane(0, 0), luma);
    copy_to_cuda(device, pool.cuda_plane(0, 1), chroma);
    copy_to_cuda(device, pool.cuda_plane(1, 0), other);

    const DmabufPoolView view(duplicate_descriptors(pool), stream);
    REQUIRE(view.slot_count() == 3);
    REQUIRE(view.device_index() == 0);
    REQUIRE(read_from(view.cuda_plane(0, 0), luma.size()) == luma);
    REQUIRE(read_from(view.cuda_plane(0, 1), chroma.size()) == chroma);
    REQUIRE(read_from(view.cuda_plane(1, 0), other.size()) == other);
    REQUIRE_THROWS_AS(view.cuda_plane(3, 0), std::out_of_range);
    REQUIRE_THROWS_AS(view.cuda_plane(0, 2), std::out_of_range);
    // The view's descriptors are its own, of the same buffers and in slot order.
    for (std::uint32_t slot = 0; slot < view.slot_count(); ++slot)
    {
        REQUIRE(view.descriptor(slot) != pool.descriptor(slot));
        REQUIRE(buffer_of(view.descriptor(slot)) == buffer_of(pool.descriptor(slot)));
    }

    // The view is of the buffer: a later write shows up without importing again.
    copy_to_cuda(device, pool.cuda_plane(0, 0), other);
    REQUIRE(read_from(view.cuda_plane(0, 0), other.size()) == other);
}

TEST_CASE("a dmabuf in blocks has a descriptor and no address", "[gpu][camera][dmabuf_pool]")
{
    if (!dmabuf_unavailable().empty())
    {
        SKIP(dmabuf_unavailable());
    }
    const StreamDescription stream = described(PixelFormat::NV12, DmabufLayout::BLOCKS);
    DmabufPool pool(stream);
    REQUIRE_THROWS_AS(pool.cuda_plane(0, 0), std::logic_error);

    const DmabufPoolView view(duplicate_descriptors(pool), stream);
    REQUIRE(view.slot_count() == 3);
    REQUIRE_THROWS_AS(view.cuda_plane(0, 0), std::logic_error);
    for (std::uint32_t slot = 0; slot < view.slot_count(); ++slot)
    {
        REQUIRE(buffer_of(view.descriptor(slot)) == buffer_of(pool.descriptor(slot)));
    }
}

TEST_CASE("dmabuf memory starts one EGL display for the process", "[gpu][camera][dmabuf_pool]")
{
    if (!dmabuf_unavailable().empty())
    {
        SKIP(dmabuf_unavailable());
    }
    // A camera SDK that takes its buffers as EGL images is told this display.
    void* const display = dmabuf_display();
    REQUIRE(display != nullptr);
    REQUIRE(dmabuf_display() == display);
}

TEST_CASE("a view keeps a dmabuf pool's buffers when the pool is gone", "[gpu][camera][dmabuf_pool]")
{
    if (!dmabuf_unavailable().empty())
    {
        SKIP(dmabuf_unavailable());
    }
    const StreamDescription stream = described(PixelFormat::GRAY8, DmabufLayout::ROWS);
    const std::vector<std::byte> content = bytes_of(plane_bytes(stream, 0), 42);
    auto pool = std::make_unique<DmabufPool>(stream);
    copy_to_cuda(cuda_device_uuid(0), pool->cuda_plane(1, 0), content);
    const DmabufPoolView view(duplicate_descriptors(*pool), stream);

    pool.reset();
    REQUIRE(read_from(view.cuda_plane(1, 0), content.size()) == content);
}

TEST_CASE("a dmabuf pool and its views give their descriptors back", "[gpu][camera][dmabuf_pool]")
{
    if (!dmabuf_unavailable().empty())
    {
        SKIP(dmabuf_unavailable());
    }
    const StreamDescription rows = described(PixelFormat::NV12, DmabufLayout::ROWS);
    const StreamDescription blocks = described(PixelFormat::NV12, DmabufLayout::BLOCKS);
    {
        // Once, for what the board's libraries and CUDA open the first time and keep.
        DmabufPool pool(rows);
        (void)pool.cuda_plane(0, 0);
        const DmabufPoolView view(duplicate_descriptors(pool), rows);
    }
    const std::size_t before = open_descriptors();
    for (const StreamDescription* stream : { &rows, &blocks })
    {
        DmabufPool pool(*stream);
        REQUIRE(open_descriptors() > before);
        for (int i = 0; i < 3; ++i)
        {
            const DmabufPoolView view(duplicate_descriptors(pool), *stream);
        }
    }
    REQUIRE(open_descriptors() == before);
}

TEST_CASE("a dmabuf pool that cannot be made or imported says why", "[gpu][camera][dmabuf_pool]")
{
    if (!dmabuf_unavailable().empty())
    {
        SKIP(dmabuf_unavailable());
    }
    const StreamDescription stream = described(PixelFormat::NV12, DmabufLayout::ROWS);

    // A stream laid out by its camera and not by the board: readers would be told of rows
    // the buffers do not have.
    StreamDescription guessed = stream;
    guessed.planes[0].stride_bytes += 64;
    REQUIRE_THROWS_WITH(DmabufPool(guessed), ContainsSubstring("describe_dmabuf_stream"));

    DmabufPool pool(stream);
    // Fewer descriptors than slots.
    std::vector<UniqueFd> few = duplicate_descriptors(pool);
    few.pop_back();
    REQUIRE_THROWS_AS(DmabufPoolView(std::move(few), stream), std::invalid_argument);

    // A reader that is told of more memory than a buffer has does not import it: a view
    // never reaches past a buffer.
    StreamDescription larger = stream;
    larger.slot_bytes = 64 << 20;
    REQUIRE_THROWS_WITH(DmabufPoolView(duplicate_descriptors(pool), larger), ContainsSubstring("does not hold a slot"));

    // Descriptors that are not buffers: no memory at all, and memory of the right size that
    // is not the board's.
    std::vector<UniqueFd> nothing;
    std::vector<UniqueFd> host_memory;
    for (std::uint32_t slot = 0; slot < stream.slot_count; ++slot)
    {
        nothing.emplace_back(::open("/dev/null", O_RDONLY | O_CLOEXEC));
        host_memory.emplace_back(::memfd_create("not_a_buffer", MFD_CLOEXEC));
        REQUIRE(::ftruncate(host_memory.back().get(), static_cast<off_t>(stream.slot_bytes)) == 0);
    }
    REQUIRE_THROWS_WITH(DmabufPoolView(std::move(nothing), stream), ContainsSubstring("does not hold a slot"));
    REQUIRE_THROWS_WITH(DmabufPoolView(std::move(host_memory), stream), ContainsSubstring("is not a buffer"));
}

TEST_CASE("a camera in dmabuf memory hands its SDK the buffers, and a reader gets the one it filled",
          "[gpu][camera][dmabuf_pool]")
{
    if (!dmabuf_unavailable().empty())
    {
        SKIP(dmabuf_unavailable());
    }
    for (const DmabufLayout layout : { DmabufLayout::ROWS, DmabufLayout::BLOCKS })
    {
        TemporaryDirectory directory;
        SdkControl camera; // before the host, which owns its source
        const std::string endpoint = directory.socket_path();
        CameraHost host(endpoint);
        host.add_camera(std::make_unique<SdkSource>(camera, described(PixelFormat::NV12, layout, 0)), 6);
        host.start();

        // The SDK was handed a buffer per slot, and has them all to begin with.
        REQUIRE(camera.buffers.size() == 6);
        REQUIRE(camera.with_sdk == std::vector<std::uint32_t>{ 0, 1, 2, 3, 4, 5 });
        // Nothing else fills such a buffer, and it is not host or CUDA pool memory.
        REQUIRE_THROWS_AS(camera.output->acquire(0), std::logic_error);
        REQUIRE_THROWS_AS(camera.output->slot_memory(0, 0), std::logic_error);
        REQUIRE_THROWS_AS(camera.output->slot_cuda_memory(0, 0), std::logic_error);

        CameraReader reader = CameraReader::open("head", { .window = 2 }, { .endpoint = endpoint });
        const StreamDescription& stream = reader.group().streams.at(0);
        REQUIRE(stream.memory == MemoryKind::DMABUF);
        REQUIRE(stream.dmabuf_layout == layout);
        REQUIRE(stream.on_gpu());

        std::optional<FrameSet> held;
        for (int frame = 0; frame < 20; ++frame)
        {
            const std::optional<std::uint32_t> filled = camera.capture();
            REQUIRE(filled.has_value());
            std::optional<FrameSet> frames = reader.next(2s);
            REQUIRE(frames.has_value());
            const ImageView image = frames->image(0);
            REQUIRE(image.info.slot == *filled);
            // The reader's buffer is the one the SDK filled, as a descriptor of its own.
            REQUIRE(image.dmabuf >= 0);
            REQUIRE(image.dmabuf != camera.buffers[*filled]);
            REQUIRE(buffer_of(image.dmabuf) == buffer_of(camera.buffers[*filled]));
            REQUIRE(image.data.empty());
            if (layout == DmabufLayout::ROWS)
            {
                REQUIRE(image.cuda_plane(0) != 0);
                REQUIRE(image.cuda_plane(1) != 0);
                REQUIRE(image.cuda_plane(1) != image.cuda_plane(0));
            }
            else
            {
                REQUIRE_THROWS_AS(image.cuda_plane(0), std::logic_error);
            }
            REQUIRE_THROWS_AS(image.plane(0), std::logic_error);
            if (frame == 3)
            {
                held = std::move(frames); // its buffer stays away from the SDK
            }
        }
        const std::lock_guard<std::mutex> lock(camera.mutex);
        REQUIRE(std::find(camera.with_sdk.begin(), camera.with_sdk.end(), held->image(0).info.slot) ==
                camera.with_sdk.end());
    }
}

TEST_CASE("a dmabuf pool is made of buffers a camera brings", "[gpu][camera][dmabuf_pool]")
{
    if (!dmabuf_unavailable().empty())
    {
        SKIP(dmabuf_unavailable());
    }
    for (const DmabufLayout layout : { DmabufLayout::ROWS, DmabufLayout::BLOCKS })
    {
        // The SDK's buffers: the board's, as an SDK's own allocator makes them.
        const StreamDescription made = described(PixelFormat::NV12, layout);
        DmabufPool sdk(made);

        // The camera describes its stream from one of them, and the buffer decides the layout.
        StreamDescription stream =
            stream_of(PixelFormat::NV12, layout == DmabufLayout::ROWS ? DmabufLayout::BLOCKS : DmabufLayout::ROWS);
        describe_dmabuf_stream(stream, sdk.descriptor(0));
        REQUIRE(stream.memory == MemoryKind::DMABUF);
        REQUIRE(stream.dmabuf_layout == layout);
        REQUIRE(stream.plane_count == 2);
        REQUIRE(stream.slot_bytes == made.slot_bytes);
        REQUIRE(stream.block_height_log2 == made.block_height_log2);
        for (std::uint32_t plane = 0; plane < stream.plane_count; ++plane)
        {
            REQUIRE(stream.planes[plane].offset_bytes == made.planes[plane].offset_bytes);
            REQUIRE(stream.planes[plane].stride_bytes == made.planes[plane].stride_bytes);
        }
        REQUIRE(problem_with(GroupDescription{ .id = "head", .streams = { stream } }).empty());

        // The pool is of the SDK's buffers, through descriptors of its own, and CUDA is not
        // given them: the SDK fills them.
        DmabufPool pool(stream, duplicate_descriptors(sdk));
        REQUIRE(pool.slot_count() == 3);
        for (std::uint32_t slot = 0; slot < pool.slot_count(); ++slot)
        {
            REQUIRE(pool.descriptor(slot) != sdk.descriptor(slot));
            REQUIRE(buffer_of(pool.descriptor(slot)) == buffer_of(sdk.descriptor(slot)));
        }
        REQUIRE_THROWS_AS(pool.descriptor(3), std::out_of_range);
        REQUIRE_THROWS_AS(pool.cuda_plane(0, 0), std::logic_error);

        // A reader's view of that pool sees what the SDK writes.
        const DmabufPoolView view(duplicate_descriptors(pool), stream);
        REQUIRE(view.slot_count() == 3);
        if (layout == DmabufLayout::ROWS)
        {
            const std::vector<std::byte> luma = bytes_of(plane_bytes(stream, 0), 17);
            copy_to_cuda(cuda_device_uuid(0), sdk.cuda_plane(2, 0), luma);
            REQUIRE(read_from(view.cuda_plane(2, 0), luma.size()) == luma);
        }

        // The buffers stay while the pool has them, whatever the SDK does with its own.
        const ino_t kept = buffer_of(pool.descriptor(1));
        REQUIRE(buffer_of(view.descriptor(1)) == kept);
    }
}

TEST_CASE("buffers that are not what their camera says are not taken", "[gpu][camera][dmabuf_pool]")
{
    if (!dmabuf_unavailable().empty())
    {
        SKIP(dmabuf_unavailable());
    }
    const StreamDescription made = described(PixelFormat::NV12, DmabufLayout::ROWS);
    DmabufPool sdk(made);

    // An image of another size, and one with other planes than the pixel format has.
    StreamDescription smaller = stream_of(PixelFormat::NV12, DmabufLayout::ROWS);
    smaller.width = 320;
    REQUIRE_THROWS_AS(describe_dmabuf_stream(smaller, sdk.descriptor(0)), std::invalid_argument);
    StreamDescription gray = stream_of(PixelFormat::GRAY8, DmabufLayout::ROWS);
    REQUIRE_THROWS_WITH(describe_dmabuf_stream(gray, sdk.descriptor(0)), ContainsSubstring("planes"));

    // A descriptor that is no buffer of the board's.
    StreamDescription stream = stream_of(PixelFormat::NV12, DmabufLayout::ROWS);
    const UniqueFd host_memory(::memfd_create("not_a_buffer", MFD_CLOEXEC));
    REQUIRE(::ftruncate(host_memory.get(), static_cast<off_t>(made.slot_bytes)) == 0);
    REQUIRE_THROWS_WITH(describe_dmabuf_stream(stream, host_memory.get()), ContainsSubstring("is not a buffer"));
    REQUIRE_THROWS_WITH(describe_dmabuf_stream(stream, -1), ContainsSubstring("is not a buffer"));

    // Fewer buffers than slots, and buffers that hold less than a slot.
    describe_dmabuf_stream(stream, sdk.descriptor(0));
    std::vector<UniqueFd> few = duplicate_descriptors(sdk);
    few.pop_back();
    REQUIRE_THROWS_AS(DmabufPool(stream, std::move(few)), std::invalid_argument);
    std::vector<UniqueFd> small;
    for (std::uint32_t slot = 0; slot < stream.slot_count; ++slot)
    {
        small.emplace_back(::memfd_create("too_small", MFD_CLOEXEC));
        REQUIRE(::ftruncate(small.back().get(), 4096) == 0);
    }
    REQUIRE_THROWS_WITH(DmabufPool(stream, std::move(small)), ContainsSubstring("does not hold a slot"));
}

TEST_CASE("a camera that brings its buffers publishes in them, and keeps them when it comes back",
          "[gpu][camera][dmabuf_pool]")
{
    if (!dmabuf_unavailable().empty())
    {
        SKIP(dmabuf_unavailable());
    }
    for (const DmabufLayout layout : { DmabufLayout::ROWS, DmabufLayout::BLOCKS })
    {
        TemporaryDirectory directory;
        OwnBuffers camera; // before the host, which owns its source
        const std::string endpoint = directory.socket_path();
        CameraHost host(endpoint);
        host.add_camera(std::make_unique<OwnBufferSource>(camera, layout), 5);
        host.start();

        // The library asked once, for as many buffers as the stream has slots.
        REQUIRE(camera.asked == 1);
        REQUIRE(camera.sdk->slot_count() == 5);
        REQUIRE(camera.output->slot_count(0) == 5);
        REQUIRE(buffer_of(camera.output->slot_dmabuf(0, 4)) == buffer_of(camera.sdk->descriptor(4)));
        REQUIRE_THROWS_AS(camera.output->acquire(0), std::logic_error);

        CameraReader reader = CameraReader::open("head", { .window = 2 }, { .endpoint = endpoint });
        REQUIRE(reader.group().streams.at(0).dmabuf_layout == layout);
        const auto publish = [&camera](std::uint32_t slot)
        {
            camera.output->claim(0, slot);
            ImageInfo image;
            image.slot = slot;
            camera.output->publish({ &image, 1 }, {});
        };

        // The reader's image is the SDK's buffer, and shows what the SDK wrote into it.
        const StreamDescription& stream = reader.group().streams.at(0);
        const std::vector<std::byte> luma = bytes_of(plane_bytes(stream, 0), 29);
        if (layout == DmabufLayout::ROWS)
        {
            copy_to_cuda(cuda_device_uuid(0), camera.sdk->cuda_plane(2, 0), luma);
        }
        publish(2);
        std::uint32_t generation = 0;
        {
            const std::optional<FrameSet> frames = reader.next(2s);
            REQUIRE(frames.has_value());
            generation = frames->generation();
            const ImageView image = frames->image(0);
            REQUIRE(image.info.slot == 2);
            REQUIRE(buffer_of(image.dmabuf) == buffer_of(camera.sdk->descriptor(2)));
            if (layout == DmabufLayout::ROWS)
            {
                REQUIRE(read_from(image.cuda_plane(0), luma.size()) == luma);
            }
        }

        // Lost and back: it is not asked for buffers again, and its reader goes on reading
        // the ones it left with.
        camera.lost = true;
        REQUIRE(host.release_lost() == std::vector<std::string>{ "head" });
        camera.lost = false;
        host.add_camera(std::make_unique<OwnBufferSource>(camera, layout), 5);
        REQUIRE(camera.asked == 1);
        REQUIRE(camera.output != nullptr);
        publish(3);
        const std::optional<FrameSet> frames = reader.next(2s);
        REQUIRE(frames.has_value());
        REQUIRE(frames->generation() == generation + 1);
        REQUIRE(frames->image(0).info.slot == 3);
        REQUIRE(buffer_of(frames->image(0).dmabuf) == buffer_of(camera.sdk->descriptor(3)));
    }
}
