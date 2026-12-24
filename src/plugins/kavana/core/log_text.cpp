// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/kavana_plugin/log_text.hpp"

#include <regex>

namespace plugins
{
namespace kavana
{

std::string log_text(const std::string& text)
{
    static const std::regex address("[0-9A-Fa-f]{2}([:_-][0-9A-Fa-f]{2}){5}");
    static const std::regex account("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+");
    static const std::regex serial("[0-9]{12,}");

    std::string out = std::regex_replace(text, address, "<address>");
    out = std::regex_replace(out, account, "<account>");
    return std::regex_replace(out, serial, "<serial>");
}

} // namespace kavana
} // namespace plugins
