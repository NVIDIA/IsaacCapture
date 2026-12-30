// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The GPU step pipeline: no steps copies, steps run in series in the order given, the sine warp is an identity at
// zero amplitude and a horizontal ripple otherwise, the rectify step equals its CPU reference, and bad specs are
// refused.

#include <gpu_ops/gpu_step.hpp>
#include <gpu_ops/rectify.hpp>
#include <remap_table/remap_table.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{

using camera_bridge::GpuPipeline;
using camera_bridge::ImageSize;
using camera_bridge::Nv12Planes;
using camera_bridge::Nv12PlanesOut;
using camera_bridge::RemapEntry;
using camera_bridge::RemapSize;

int g_failures = 0;

void check(bool condition, const std::string& what)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << what << "\n";
        ++g_failures;
    }
}

struct Image
{
    ImageSize size;
    uint8_t* device = nullptr; // Y then UV, tightly packed (pitch = width)
    explicit Image(const ImageSize& s) : size(s)
    {
        cudaMalloc(reinterpret_cast<void**>(&device), static_cast<size_t>(s.width) * s.height * 3 / 2);
    }
    ~Image()
    {
        cudaFree(device);
    }
    Nv12Planes in() const
    {
        return { device, device + static_cast<size_t>(size.width) * size.height, size.width, size.width };
    }
    Nv12PlanesOut out()
    {
        return { device, device + static_cast<size_t>(size.width) * size.height, size.width, size.width };
    }
    std::vector<uint8_t> download() const
    {
        std::vector<uint8_t> host(static_cast<size_t>(size.width) * size.height * 3 / 2);
        cudaMemcpy(host.data(), device, host.size(), cudaMemcpyDeviceToHost);
        return host;
    }
    void upload(const std::vector<uint8_t>& host)
    {
        cudaMemcpy(device, host.data(), host.size(), cudaMemcpyHostToDevice);
    }
};

std::vector<uint8_t> gradient(const ImageSize& s)
{
    std::vector<uint8_t> host(static_cast<size_t>(s.width) * s.height * 3 / 2);
    for (uint32_t y = 0; y < s.height; ++y)
        for (uint32_t x = 0; x < s.width; ++x)
            host[static_cast<size_t>(y) * s.width + x] = static_cast<uint8_t>(16 + (x * 3 + y) % 200);
    for (size_t i = static_cast<size_t>(s.width) * s.height; i < host.size(); ++i)
        host[i] = static_cast<uint8_t>(100 + i % 50);
    return host;
}

// Host reference: 2x2 box average (rounded) of an NV12 picture stored Y then UV with pitch = width.
std::vector<uint8_t> box_downscale_by_two(const std::vector<uint8_t>& src, const ImageSize& s)
{
    const uint32_t w = s.width / 2;
    const uint32_t h = s.height / 2;
    std::vector<uint8_t> out(static_cast<size_t>(w) * h * 3 / 2);
    auto average = [](uint32_t sum) { return static_cast<uint8_t>((sum + 2) / 4); };
    for (uint32_t r = 0; r < h; ++r)
        for (uint32_t c = 0; c < w; ++c)
        {
            const size_t i = static_cast<size_t>(2 * r) * s.width + 2 * c;
            out[static_cast<size_t>(r) * w + c] = average(src[i] + src[i + 1] + src[i + s.width] + src[i + s.width + 1]);
        }
    const size_t src_uv = static_cast<size_t>(s.width) * s.height;
    const size_t dst_uv = static_cast<size_t>(w) * h;
    for (uint32_t r = 0; r < h / 2; ++r)
        for (uint32_t c = 0; c < w / 2; ++c)
            for (uint32_t comp = 0; comp < 2; ++comp)
            {
                const size_t i = src_uv + static_cast<size_t>(2 * r) * s.width + (2 * c) * 2 + comp;
                out[dst_uv + static_cast<size_t>(r) * w + c * 2 + comp] =
                    average(src[i] + src[i + 2] + src[i + s.width] + src[i + s.width + 2]);
            }
    return out;
}

std::vector<uint8_t> run(const std::vector<std::string>& steps, const ImageSize& size, ImageSize& result)
{
    GpuPipeline pipeline;
    for (const auto& spec : steps)
        pipeline.add(camera_bridge::make_gpu_step(spec));
    const std::string reason = pipeline.prepare(size);
    check(reason.empty(), "prepare: " + reason);
    result = pipeline.output_size();
    Image source(size);
    source.upload(gradient(size));
    Image destination(result);
    check(pipeline.enqueue(source.in(), destination.out(), nullptr) == cudaSuccess, "enqueue");
    cudaDeviceSynchronize();
    return destination.download();
}

constexpr uint8_t kPad = 0xEE;

// The bytes of a pitched NV12 picture, row padding included.
struct PitchedBytes
{
    std::vector<uint8_t> y;
    std::vector<uint8_t> uv;
};

// A device NV12 picture whose rows are longer than the picture.
struct PitchedImage
{
    ImageSize size;
    uint8_t* y = nullptr;
    uint8_t* uv = nullptr;
    size_t y_pitch = 0;
    size_t uv_pitch = 0;
    explicit PitchedImage(const ImageSize& s) : size(s)
    {
        // Wider rows than the picture, so the pitch exceeds the width whatever alignment the allocator picks.
        cudaMallocPitch(reinterpret_cast<void**>(&y), &y_pitch, s.width + 64, s.height);
        cudaMallocPitch(reinterpret_cast<void**>(&uv), &uv_pitch, s.width + 64, s.height / 2);
    }
    ~PitchedImage()
    {
        cudaFree(y);
        cudaFree(uv);
    }
    PitchedImage(const PitchedImage&) = delete;
    PitchedImage& operator=(const PitchedImage&) = delete;
    Nv12Planes in() const
    {
        return { y, uv, y_pitch, uv_pitch };
    }
    Nv12PlanesOut out()
    {
        return { y, uv, y_pitch, uv_pitch };
    }
    // Every byte kPad, which neither the textured picture nor a fill uses.
    PitchedBytes blank() const
    {
        return { std::vector<uint8_t>(y_pitch * size.height, kPad),
                 std::vector<uint8_t>(uv_pitch * (size.height / 2), kPad) };
    }
    // Structure in both planes; the padding stays kPad.
    PitchedBytes textured() const
    {
        PitchedBytes host = blank();
        for (uint32_t row = 0; row < size.height; ++row)
            for (uint32_t x = 0; x < size.width; ++x)
                host.y[row * y_pitch + x] = static_cast<uint8_t>(20 + (x * 7 + row * 13 + (x * row) % 5) % 200);
        for (uint32_t row = 0; row < size.height / 2; ++row)
            for (uint32_t x = 0; x < size.width; ++x)
                host.uv[row * uv_pitch + x] =
                    static_cast<uint8_t>(x % 2 == 0 ? 30 + (x * 3 + row * 5) % 190 : 40 + (x * 9 + row * 11) % 170);
        return host;
    }
    void upload(const PitchedBytes& host)
    {
        cudaMemcpy(y, host.y.data(), host.y.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(uv, host.uv.data(), host.uv.size(), cudaMemcpyHostToDevice);
    }
    PitchedBytes download() const
    {
        PitchedBytes host = blank();
        cudaMemcpy(host.y.data(), y, host.y.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(host.uv.data(), uv, host.uv.size(), cudaMemcpyDeviceToHost);
        return host;
    }
};

std::vector<RemapEntry> identity_entries(const ImageSize& size)
{
    std::vector<RemapEntry> entries;
    for (uint32_t y = 0; y < size.height; ++y)
        for (uint32_t x = 0; x < size.width; ++x)
            entries.push_back({ static_cast<float>(x), static_cast<float>(y) });
    return entries;
}

// A rotation and zoom about the source centre, so positions are fractional and the output's corners fall outside the
// source; a block of entries is NaN.
std::vector<RemapEntry> rotated_entries(const ImageSize& source, const ImageSize& output)
{
    std::vector<RemapEntry> entries;
    const float cosine = std::cos(0.35F);
    const float sine = std::sin(0.35F);
    for (uint32_t y = 0; y < output.height; ++y)
        for (uint32_t x = 0; x < output.width; ++x)
        {
            const float u = 1.7F * (static_cast<float>(x) - 0.5F * static_cast<float>(output.width));
            const float v = 1.7F * (static_cast<float>(y) - 0.5F * static_cast<float>(output.height));
            RemapEntry entry{ 0.5F * static_cast<float>(source.width) + cosine * u - sine * v,
                              0.5F * static_cast<float>(source.height) + sine * u + cosine * v };
            if (x >= 40 && x < 44 && y >= 20 && y < 24)
                entry = { std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN() };
            entries.push_back(entry);
        }
    return entries;
}

std::string write_table(const std::string& path,
                        const ImageSize& source,
                        const ImageSize& output,
                        const std::vector<RemapEntry>& entries)
{
    const std::vector<uint8_t> bytes = camera_bridge::encode_remap_table(
        RemapSize{ source.width, source.height }, RemapSize{ output.width, output.height }, entries);
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    return path;
}

// The rectify step: its kernels against the CPU reference on pitched pictures, the fill of each range, the output
// size a table sets, and the refusals.
void test_rectify()
{
    const char* base = std::getenv("TMPDIR");
    std::string directory = std::string(base != nullptr && *base != '\0' ? base : "/tmp") + "/gpu_pipeline_XXXXXX";
    if (mkdtemp(directory.data()) == nullptr)
    {
        check(false, "cannot make a scratch directory for remap tables");
        return;
    }
    const ImageSize source_size{ 128, 96 };
    // Not a multiple of the kernels' block size in either plane, so a grid that rounds down leaves bytes unwritten.
    const ImageSize output_size{ 100, 68 };
    // The file name holds the characters a step argument must carry whole.
    const std::string rotated_path = write_table(
        directory + "/rotated,zoom=1.7:a.icrmap", source_size, output_size, rotated_entries(source_size, output_size));
    const std::string identity_path =
        write_table(directory + "/identity.icrmap", source_size, source_size, identity_entries(source_size));

    camera_bridge::RemapTable table;
    check(camera_bridge::load_remap_table(rotated_path, table).empty(), "the rotated table is read on the host");
    for (const bool full_range : { false, true })
    {
        const std::string range = full_range ? "full range: " : "video range: ";
        GpuPipeline pipeline;
        pipeline.add(camera_bridge::make_gpu_step("rectify=" + rotated_path));
        pipeline.set_full_range(full_range);
        const std::string reason = pipeline.prepare(source_size);
        check(reason.empty(), range + "rectify prepare: " + reason);
        check(pipeline.output_size() == output_size, range + "the table's output size is the pipeline's");

        PitchedImage source(source_size);
        PitchedImage destination(output_size);
        check(source.y_pitch > source_size.width && destination.y_pitch > output_size.width, "the pictures are pitched");
        const PitchedBytes pixels = source.textured();
        source.upload(pixels);
        destination.upload(destination.blank());
        check(pipeline.enqueue(source.in(), destination.out(), nullptr) == cudaSuccess, range + "rectify enqueue");
        cudaDeviceSynchronize();
        const PitchedBytes got = destination.download();

        PitchedBytes expected = destination.blank();
        camera_bridge::remap_nv12_reference(
            table, { pixels.y.data(), pixels.uv.data(), source.y_pitch, source.uv_pitch },
            { expected.y.data(), expected.uv.data(), destination.y_pitch, destination.uv_pitch }, full_range);
        check(got.y == expected.y, range + "rectified luma equals the CPU reference byte for byte, padding included");
        check(got.uv == expected.uv, range + "rectified chroma equals the CPU reference byte for byte, padding included");
        // The output's first pixel is outside the rotated source.
        check(got.y[0] == (full_range ? 0 : 16) && got.uv[0] == 128 && got.uv[1] == 128, range + "the fill is black");
    }

    // An identity table is a plain copy.
    ImageSize out;
    check(run({ "rectify=" + identity_path }, source_size, out) == gradient(source_size) && out == source_size,
          "rectify with an identity table copies the picture");

    // A later step sees the size the table produces.
    GpuPipeline chain;
    chain.add(camera_bridge::make_gpu_step("rectify=" + rotated_path));
    chain.add(camera_bridge::make_box_downscale_step(2));
    check(chain.prepare(source_size).empty() && chain.output_size() == ImageSize{ 50, 34 },
          "rectify then downscale output size");
    // So a second table made for the source size is refused, and the refusal names the size that step received.
    GpuPipeline twice;
    twice.add(camera_bridge::make_gpu_step("rectify=" + rotated_path));
    twice.add(camera_bridge::make_gpu_step("rectify=" + identity_path));
    const std::string second = twice.prepare(source_size);
    check(second.find("'identity.icrmap' was made for a 128x96 picture") != std::string::npos &&
              second.find("100x68") != std::string::npos,
          "a table after a size-changing step is refused with the size it received: " + second);

    // Refusals come from prepare(), not from the factory, so the bridge reports them with the stream.
    GpuPipeline other_size;
    other_size.add(camera_bridge::make_gpu_step("rectify=" + rotated_path));
    const std::string wrong_size = other_size.prepare({ 130, 96 });
    check(wrong_size.find("rectify: ") == 0 && wrong_size.find("128x96") != std::string::npos &&
              wrong_size.find("130x96") != std::string::npos,
          "a table for another source size is refused at prepare with both sizes: " + wrong_size);
    check(wrong_size.find(directory) == std::string::npos, "the refusal does not name the table's directory");

    GpuPipeline missing;
    missing.add(camera_bridge::make_gpu_step("rectify=" + directory + "/absent.icrmap"));
    const std::string no_file = missing.prepare(source_size);
    check(no_file.find("absent.icrmap") != std::string::npos, "a missing table is refused at prepare: " + no_file);

    std::vector<uint8_t> bytes =
        camera_bridge::encode_remap_table({ 128, 96 }, { 128, 96 }, identity_entries(source_size));
    bytes[48] ^= 0x01;
    const std::string damaged_path = directory + "/damaged.icrmap";
    std::ofstream(damaged_path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    GpuPipeline damaged;
    damaged.add(camera_bridge::make_gpu_step("rectify=" + damaged_path));
    const std::string bad_file = damaged.prepare(source_size);
    check(bad_file.find("hash") != std::string::npos, "a damaged table is refused at prepare: " + bad_file);

    bool threw = false;
    try
    {
        camera_bridge::make_gpu_step("rectify");
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }
    check(threw, "rectify without a table path is refused");

    // A step that was never prepared has no table to launch with and no output size.
    camera_bridge::RectifyStep unprepared(rotated_path);
    Image tight(source_size);
    check(unprepared.enqueue(tight.in(), tight.out(), nullptr) == cudaErrorInvalidValue,
          "rectify enqueue without a prepared table is an invalid value");
    check(unprepared.output_size(source_size) == ImageSize{ 0, 0 }, "rectify has no output size before prepare");

    for (const std::string& path : { rotated_path, identity_path, damaged_path })
        std::remove(path.c_str());
    rmdir(directory.c_str());
}

} // namespace

int main()
{
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    const ImageSize size{ 128, 96 };
    ImageSize out;

    // No steps: a plain copy.
    const auto copied = run({}, size, out);
    check(out == size && copied == gradient(size), "no steps copies the picture");

    // Zero amplitude is an identity (the sampler lands exactly on pixel centres).
    const auto identity = run({ "sine-warp=0" }, size, out);
    check(identity == gradient(size), "sine-warp with zero amplitude is an identity");

    // A real ripple moves pixels sideways but keeps rows' overall content: the picture changes, same size.
    const auto rippled = run({ "sine-warp=8,32" }, size, out);
    check(out == size && rippled != gradient(size), "sine-warp changes the picture and keeps its size");

    // Steps run in series: a non-identity warp then a downscale equals the host-side box downscale of the warped
    // picture, and differs from skipping the warp or applying the steps in the other order.
    const std::string warp = "sine-warp=8,32";
    ImageSize warped_size;
    const auto warped = run({ warp }, size, warped_size);
    const auto expected = box_downscale_by_two(warped, size);
    const auto skipped_warp = box_downscale_by_two(gradient(size), size);
    check(expected != skipped_warp, "the warp changes what the downscale sees");

    const ImageSize half{ 64, 48 };
    GpuPipeline chain;
    chain.add(camera_bridge::make_gpu_step(warp));
    chain.add(camera_bridge::make_box_downscale_step(2));
    check(chain.prepare(size).empty() && chain.output_size() == half, "warp then downscale output size");
    Image source(size);
    source.upload(gradient(size));
    Image chained_out(half);
    check(chain.enqueue(source.in(), chained_out.out(), nullptr) == cudaSuccess, "chain enqueue");

    GpuPipeline reversed;
    reversed.add(camera_bridge::make_box_downscale_step(2));
    reversed.add(camera_bridge::make_gpu_step(warp));
    check(reversed.prepare(size).empty() && reversed.output_size() == half, "downscale then warp output size");
    Image reversed_out(half);
    check(reversed.enqueue(source.in(), reversed_out.out(), nullptr) == cudaSuccess, "reversed enqueue");
    cudaDeviceSynchronize();
    const auto chained = chained_out.download();
    check(chained == expected, "warp then downscale equals the downscale of the warped picture");
    check(chained != skipped_warp, "the chain does not bypass the warp");
    check(chained != reversed_out.download(), "the chain is order dependent");

    // Refusals.
    bool threw = false;
    try
    {
        camera_bridge::make_gpu_step("no-such-step");
    }
    catch (const std::invalid_argument&)
    {
        threw = true;
    }
    check(threw, "an unknown step name is refused");
    GpuPipeline bad;
    bad.add(camera_bridge::make_gpu_step("sine-warp=4,0"));
    check(!bad.prepare(size).empty(), "a zero wavelength is refused at prepare");
    GpuPipeline odd;
    odd.add(camera_bridge::make_gpu_step("sine-warp"));
    check(!odd.prepare({ 127, 96 }).empty(), "an odd picture size is refused at prepare");

    test_rectify();

    if (g_failures != 0)
    {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "all gpu_pipeline checks passed\n";
    return 0;
}
