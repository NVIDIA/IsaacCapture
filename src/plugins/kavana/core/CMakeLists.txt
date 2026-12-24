# SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
# SPDX-License-Identifier: Apache-2.0

# EMG to joint angles, apart from the band and OpenXR so they are unit-tested without either.
add_library(kavana_core STATIC
    emg_ring.cpp
    filtfilt.cpp
    fk.cpp
    hold.cpp
    log_text.cpp
    onnx_model.cpp
    pipeline.cpp
    preprocess.cpp
    sidecar.cpp
    smoothing.cpp
    toy_model.cpp
    inc/kavana_plugin/angle_model.hpp
    inc/kavana_plugin/emg_ring.hpp
    inc/kavana_plugin/filtfilt.hpp
    inc/kavana_plugin/fk.hpp
    inc/kavana_plugin/hold.hpp
    inc/kavana_plugin/log_text.hpp
    inc/kavana_plugin/pipeline.hpp
    inc/kavana_plugin/preprocess.hpp
    inc/kavana_plugin/sidecar.hpp
    inc/kavana_plugin/smoothing.hpp
)

target_include_directories(kavana_core
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
)

target_link_libraries(kavana_core
    PRIVATE
        kavana_plugin::onnxruntime
        nlohmann_json::nlohmann_json
)

add_library(kavana_plugin::kavana_core ALIAS kavana_core)
