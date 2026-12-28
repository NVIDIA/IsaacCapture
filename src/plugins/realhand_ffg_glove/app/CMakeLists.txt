# SPDX-FileCopyrightText: Copyright (c) 2026 RealHand. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(realhand_ffg_glove_plugin main.cpp)
target_link_libraries(realhand_ffg_glove_plugin PRIVATE isaac::realhand_ffg_glove)

install(TARGETS realhand_ffg_glove_plugin
    RUNTIME DESTINATION plugins/realhand_ffg_glove
    COMPONENT realhand_ffg_glove
)
