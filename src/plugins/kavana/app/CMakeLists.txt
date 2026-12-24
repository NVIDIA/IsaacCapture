# SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

add_executable(kavana_plugin
    band.cpp
    band.hpp
    kavana_plugin.cpp
    kavana_plugin.hpp
    main.cpp
    openxr_output.cpp
    openxr_output.hpp
)

target_link_libraries(kavana_plugin PRIVATE
    kavana_plugin::kavana_core
    kavana::kavana
    Teleop::plugin_utils
    deviceio::deviceio_session
    oxr::oxr_core
    oxr::oxr_utils
    log_bridge::log_bridge_core
    Threads::Threads
)

# libkavana.so and ONNX Runtime are installed next to the plugin. BUILD_RPATH adds $ORIGIN to the build-tree RPATH,
# which keeps both libraries' directories, so the build-tree binary runs in place.
set_target_properties(kavana_plugin PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)

install(TARGETS kavana_plugin RUNTIME DESTINATION plugins/kavana COMPONENT kavana)

# Every name of each shared library (.so -> .so.<major> -> .so.<version>); install(FILES) keeps symlinks.
file(GLOB _kavana_sdk_shared_libs LIST_DIRECTORIES false "${_kavana_sdk_dir}/lib/libkavana.so*")
file(GLOB _kavana_ort_shared_libs LIST_DIRECTORIES false "${_kavana_ort_dir}/lib/libonnxruntime.so*")
install(FILES ${_kavana_sdk_shared_libs} ${_kavana_ort_shared_libs} DESTINATION plugins/kavana COMPONENT kavana)
install(FILES "${_kavana_sdk_dir}/LICENSE" DESTINATION plugins/kavana COMPONENT kavana
    RENAME LICENSE.kavana-sdk-c OPTIONAL)
install(FILES "${_kavana_sdk_dir}/THIRD_PARTY_NOTICES" DESTINATION plugins/kavana COMPONENT kavana
    RENAME THIRD_PARTY_NOTICES.kavana-sdk-c OPTIONAL)
install(FILES "${_kavana_ort_dir}/LICENSE" DESTINATION plugins/kavana COMPONENT kavana
    RENAME LICENSE.onnxruntime OPTIONAL)
install(FILES "${_kavana_ort_dir}/ThirdPartyNotices.txt" DESTINATION plugins/kavana COMPONENT kavana
    RENAME ThirdPartyNotices.onnxruntime.txt OPTIONAL)
