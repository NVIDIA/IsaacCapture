// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <vector>

// YAML defaults precede CLI options. Explicit CLI keys replace their entire YAML
// value (including sequences). Paths in YAML are relative to that file; ${NAME}
// expands a required environment variable, never a shell expression.
std::vector<std::string> sender_arguments(int argc, char** argv);
