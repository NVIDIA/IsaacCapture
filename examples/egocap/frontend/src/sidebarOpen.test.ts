// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The side panel's open/closed choice: open by default, and remembered safely in this browser. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { SIDEBAR_OPEN_DEFAULT, loadSidebarOpen, saveSidebarOpen } from "./sidebarOpen";

afterEach(() => {
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("remembering whether the side panel is open", () => {
  it("is open until someone closes it", () => {
    expect(SIDEBAR_OPEN_DEFAULT).toBe(true);
    expect(loadSidebarOpen()).toBe(true);
  });

  it("round-trips both choices", () => {
    saveSidebarOpen(false);
    expect(loadSidebarOpen()).toBe(false);
    expect(window.localStorage.getItem("egocap.sidebar")).toBe("closed");
    saveSidebarOpen(true);
    expect(loadSidebarOpen()).toBe(true);
    expect(window.localStorage.getItem("egocap.sidebar")).toBe("open");
  });

  it("is the default with junk stored or when storage throws", () => {
    window.localStorage.setItem("egocap.sidebar", "ajar");
    expect(loadSidebarOpen()).toBe(SIDEBAR_OPEN_DEFAULT);
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(loadSidebarOpen()).toBe(SIDEBAR_OPEN_DEFAULT);
  });

  it("keeps the width's own entry out of it", () => {
    window.localStorage.setItem("egocap.sidebarWidth", "612");
    saveSidebarOpen(false);
    expect(window.localStorage.getItem("egocap.sidebarWidth")).toBe("612");
  });

  it("does not throw when the choice cannot be stored", () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(() => saveSidebarOpen(false)).not.toThrow();
  });
});
