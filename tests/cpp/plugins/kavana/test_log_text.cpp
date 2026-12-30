// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <kavana_plugin/log_text.hpp>

using plugins::kavana::log_text;

TEST_CASE("log text: holds no address, serial or account", "[kavana][log]")
{
    CHECK(log_text("opened X (00:11:22:AA:bb:CC)") == "opened X (<address>)");
    CHECK(log_text("/org/bluez/hci0/dev_00_11_22_33_44_55") == "/org/bluez/hci0/dev_<address>");
    CHECK(log_text("serial 123456789012345, a.b+c@example.com") == "serial <serial>, <account>");
    // What a reader needs stays.
    CHECK(log_text("Band 7: EMG at 2000 Hz refused: HTTP 403, retry in 30 s") ==
          "Band 7: EMG at 2000 Hz refused: HTTP 403, retry in 30 s");
    CHECK(log_text("").empty());
}
