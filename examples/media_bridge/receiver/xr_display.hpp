// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <media_transport/transport.hpp>

#include <memory>

class XrDisplay
{
public:
    XrDisplay();
    ~XrDisplay();
    void upload(const isaaccapture::media_transport::DecodedFrame& left,
                const isaaccapture::media_transport::DecodedFrame& right);
    // Returns zero when the runtime skips rendering this frame.
    std::uint64_t present();
    bool closed() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
