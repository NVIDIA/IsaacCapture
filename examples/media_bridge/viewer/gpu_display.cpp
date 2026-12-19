// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "gpu_display.hpp"

#include <GL/glew.h>

#include <SDL.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <cuda_gl_interop.h>
#include <cuda_runtime_api.h>
#include <stdexcept>

namespace test_viewer
{
struct Frame
{
    enum class Memory
    {
        CudaNv12
    };
    Memory memory = Memory::CudaNv12;
    int width = 0, height = 0, device = 0;
    std::size_t pitch = 0, byte_size = 0;
    std::shared_ptr<const std::uint8_t> pixels;
    bool full_range = false, bt709 = false;
};
}

namespace
{

void check(cudaError_t e)
{
    if (e != cudaSuccess)
    {
        throw std::runtime_error(std::string("GPU display: ") + cudaGetErrorString(e));
    }
}

std::uint64_t now()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class Window
{
    struct Plane
    {
        GLuint texture = 0;
        cudaGraphicsResource_t resource = nullptr;
    };

    struct Image
    {
        std::array<Plane, 2> planes;
        int width = 0;
        int height = 0;
        bool full_range = false;
        bool bt709 = true;
    };

    SDL_Window* window = nullptr;
    SDL_GLContext context = nullptr;
    GLuint program = 0;
    std::vector<Image> images;

public:
    explicit Window(std::size_t count) : images(count)
    {
        try
        {
            if (SDL_Init(SDL_INIT_VIDEO))
            {
                throw std::runtime_error(SDL_GetError());
            }
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);
            window = SDL_CreateWindow("Media Bridge GPU", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                      640 * static_cast<int>(count), 480, SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
            if (!window)
            {
                throw std::runtime_error(SDL_GetError());
            }
            context = SDL_GL_CreateContext(window);
            if (!context || glewInit() != GLEW_OK)
            {
                throw std::runtime_error("Cannot initialize OpenGL");
            }
            // Disable vsync for low latency; pre-swap submit timing excludes display scanout.
            SDL_GL_SetSwapInterval(0);
            unsigned n = 0;
            int device = -1;
            check(cudaGLGetDevices(&n, &device, 1, cudaGLDeviceListCurrentFrame));
            if (n != 1 || device != 0)
            {
                throw std::runtime_error("GPU display must use CUDA device 0");
            }
            check(cudaSetDevice(0));
            const char* source = R"GLSL(#version 120
uniform sampler2D y_plane;
uniform sampler2D uv_plane;
uniform vec3 yuv_scale;
uniform vec4 matrix_terms;
void main() {
    vec2 uv = texture2D(uv_plane, gl_TexCoord[0].xy).rg - vec2(128.0/255.0);
    float y = (texture2D(y_plane, gl_TexCoord[0].xy).r - yuv_scale.z) * yuv_scale.x;
    uv *= yuv_scale.y;
    gl_FragColor = vec4(y + matrix_terms.x * uv.y,
                       y + matrix_terms.y * uv.x + matrix_terms.z * uv.y,
                       y + matrix_terms.w * uv.x, 1.0);
})GLSL";
            GLuint shader = glCreateShader(GL_FRAGMENT_SHADER);
            glShaderSource(shader, 1, &source, nullptr);
            glCompileShader(shader);
            GLint ok = 0;
            glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
            if (!ok)
            {
                glDeleteShader(shader);
                throw std::runtime_error("NV12 shader compilation failed");
            }
            program = glCreateProgram();
            glAttachShader(program, shader);
            glLinkProgram(program);
            glDeleteShader(shader);
            glGetProgramiv(program, GL_LINK_STATUS, &ok);
            if (!ok)
            {
                throw std::runtime_error("NV12 shader linking failed");
            }
        }
        catch (...)
        {
            cleanup();
            throw;
        }
    }

    void cleanup() noexcept
    {
        for (auto& image : images)
        {
            for (auto& plane : image.planes)
            {
                if (plane.resource)
                {
                    cudaGraphicsUnregisterResource(plane.resource);
                }
                if (plane.texture)
                {
                    glDeleteTextures(1, &plane.texture);
                }
            }
        }
        if (program)
        {
            glDeleteProgram(program);
        }
        if (context)
        {
            SDL_GL_DeleteContext(context);
        }
        if (window)
        {
            SDL_DestroyWindow(window);
        }
        SDL_Quit();
    }

    ~Window()
    {
        cleanup();
    }

    bool closed()
    {
        SDL_Event event;
        while (SDL_PollEvent(&event))
        {
            if (event.type == SDL_QUIT || (event.type == SDL_KEYDOWN && event.key.keysym.sym == SDLK_ESCAPE))
            {
                return true;
            }
        }
        return false;
    }

    void title(const std::string& text)
    {
        SDL_SetWindowTitle(window, text.c_str());
    }

    void upload(std::size_t index, const test_viewer::Frame& frame)
    {
        if (index >= images.size() || frame.memory != test_viewer::Frame::Memory::CudaNv12 || !frame.pixels ||
            frame.device != 0 || frame.width <= 0 || frame.height <= 0 || frame.width > 8192 || frame.height > 8192 ||
            frame.width % 2 || frame.height % 2 || frame.pitch < std::size_t(frame.width) || frame.pitch > 32768 ||
            frame.byte_size < frame.pitch * frame.height * 3 / 2)
        {
            throw std::runtime_error("Invalid CUDA NV12 frame");
        }
        auto& image = images[index];
        const bool resize = image.width != frame.width || image.height != frame.height;
        try
        {
            for (int p = 0; p < 2; ++p)
            {
                auto& plane = image.planes[p];
                if (resize)
                {
                    if (plane.resource)
                    {
                        check(cudaGraphicsUnregisterResource(plane.resource));
                        plane.resource = nullptr;
                    }
                    if (plane.texture)
                    {
                        glDeleteTextures(1, &plane.texture);
                    }
                    glGenTextures(1, &plane.texture);
                    glBindTexture(GL_TEXTURE_2D, plane.texture);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                    glTexImage2D(GL_TEXTURE_2D, 0, p ? GL_RG8 : GL_R8, frame.width / (p ? 2 : 1),
                                 frame.height / (p ? 2 : 1), 0, p ? GL_RG : GL_RED, GL_UNSIGNED_BYTE, nullptr);
                    check(cudaGraphicsGLRegisterImage(
                        &plane.resource, plane.texture, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard));
                }
                check(cudaGraphicsMapResources(1, &plane.resource));
                try
                {
                    cudaArray_t dest;
                    check(cudaGraphicsSubResourceGetMappedArray(&dest, plane.resource, 0, 0));
                    check(cudaMemcpy2DToArray(dest, 0, 0, frame.pixels.get() + (p ? frame.pitch * frame.height : 0),
                                              frame.pitch, frame.width, frame.height / (p ? 2 : 1),
                                              cudaMemcpyDeviceToDevice));
                }
                catch (...)
                {
                    cudaGraphicsUnmapResources(1, &plane.resource);
                    cudaStreamSynchronize(nullptr);
                    throw;
                }
                check(cudaGraphicsUnmapResources(1, &plane.resource));
            }
            // The producer may reuse the exported allocation only after this completed copy.
            check(cudaStreamSynchronize(nullptr));
        }
        catch (...)
        {
            // A later plane may fail after an earlier copy has started.
            cudaStreamSynchronize(nullptr);
            throw;
        }
        image.width = frame.width;
        image.height = frame.height;
        image.full_range = frame.full_range;
        image.bt709 = frame.bt709;
    }

    std::uint64_t present()
    {
        int w;
        int h;
        SDL_GL_GetDrawableSize(window, &w, &h);
        glViewport(0, 0, w, h);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(program);
        glUniform1i(glGetUniformLocation(program, "y_plane"), 0);
        glUniform1i(glGetUniformLocation(program, "uv_plane"), 1);
        const int tile = w / static_cast<int>(images.size());
        for (std::size_t i = 0; i < images.size(); ++i)
        {
            auto& image = images[i];
            if (!image.width)
            {
                continue;
            }
            const double scale = std::min(double(tile) / image.width, double(h) / image.height);
            const int tw = static_cast<int>(scale * image.width), th = static_cast<int>(scale * image.height);
            glViewport(static_cast<int>(i) * tile + (tile - tw) / 2, (h - th) / 2, tw, th);
            for (int p = 0; p < 2; ++p)
            {
                glActiveTexture(GL_TEXTURE0 + p);
                glBindTexture(GL_TEXTURE_2D, image.planes[p].texture);
            }
            glUniform3f(glGetUniformLocation(program, "yuv_scale"), image.full_range ? 1.f : 255.f / 219.f,
                        image.full_range ? 1.f : 255.f / 224.f, image.full_range ? 0.f : 16.f / 255.f);
            glUniform4f(glGetUniformLocation(program, "matrix_terms"), image.bt709 ? 1.5748f : 1.402f,
                        image.bt709 ? -.187324f : -.344136f, image.bt709 ? -.468124f : -.714136f,
                        image.bt709 ? 1.8556f : 1.772f);
            glBegin(GL_QUADS);
            glTexCoord2f(0, 1);
            glVertex2f(-1, -1);
            glTexCoord2f(1, 1);
            glVertex2f(1, -1);
            glTexCoord2f(1, 0);
            glVertex2f(1, 1);
            glTexCoord2f(0, 0);
            glVertex2f(-1, 1);
            glEnd();
        }
        const auto submit = now();
        SDL_GL_SwapWindow(window);
        return submit;
    }
};

}

struct GpuDisplay::Impl
{
    explicit Impl(std::size_t count) : window(count)
    {
    }

    Window window;
};

GpuDisplay::GpuDisplay(std::size_t count) : impl(std::make_unique<Impl>(count))
{
}

GpuDisplay::~GpuDisplay() = default;

void GpuDisplay::upload(std::size_t index, const core::camera::ImageView& image)
{
    const auto& stream = *image.stream;
    if (stream.pixel_format != core::camera::PixelFormat::NV12 || stream.memory != core::camera::MemoryKind::CUDA ||
        stream.plane_count != 2 ||
        image.cuda_planes[1] != image.cuda_planes[0] + stream.planes[0].stride_bytes * stream.height)
    {
        throw std::invalid_argument("Viewer requires contiguous CUDA NV12 from the bridge receiver");
    }
    test_viewer::Frame frame;
    frame.width = stream.width;
    frame.height = stream.height;
    frame.device = image.cuda_device_index;
    frame.pitch = stream.planes[0].stride_bytes;
    frame.byte_size = stream.slot_bytes;
    frame.full_range = stream.color_range == core::camera::ColorRange::FULL;
    frame.bt709 = stream.color_matrix == core::camera::ColorMatrix::BT709;
    frame.pixels = { reinterpret_cast<const std::uint8_t*>(image.cuda_planes[0]), [](const std::uint8_t*) {} };
    impl->window.upload(index, frame);
}

std::uint64_t GpuDisplay::present()
{
    return impl->window.present();
}

bool GpuDisplay::closed()
{
    return impl->window.closed();
}

void GpuDisplay::title(const std::string& value)
{
    impl->window.title(value);
}
