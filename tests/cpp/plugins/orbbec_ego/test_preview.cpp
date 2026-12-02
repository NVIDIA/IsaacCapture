// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "preview.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <stdexcept>

TEST_CASE("EGO preview reports SDL initialization failure from its constructor", "[.preview-init][ego]")
{
    CHECK_THROWS_MATCHES(
        plugins::ego::Preview(), std::runtime_error,
        Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring("SDL_InitSubSystem(SDL_INIT_VIDEO) failed") &&
                                        Catch::Matchers::ContainsSubstring("ego-test-invalid")));
}
