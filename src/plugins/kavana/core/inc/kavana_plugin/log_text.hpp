// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

namespace plugins
{
namespace kavana
{

//! `text` as the log shows it: Bluetooth addresses, e-mail addresses and long numbers (a serial) become "<address>",
//! "<account>" and "<serial>". SDK messages can hold all of these, and a log is often shared.
std::string log_text(const std::string& text);

} // namespace kavana
} // namespace plugins
