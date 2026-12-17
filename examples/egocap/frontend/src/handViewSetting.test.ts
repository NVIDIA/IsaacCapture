// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The hand view's on/off choice: shown by default, and remembered safely in this browser. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { HAND_VIEW_SHOWN_DEFAULT, loadHandViewShown, saveHandViewShown } from "./handViewSetting";

afterEach(() => {
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("remembering whether the hand view is shown", () => {
  it("is shown until someone switches it off", () => {
    expect(HAND_VIEW_SHOWN_DEFAULT).toBe(true);
    expect(loadHandViewShown()).toBe(true);
  });

  it("round-trips both choices", () => {
    saveHandViewShown(false);
    expect(loadHandViewShown()).toBe(false);
    expect(window.localStorage.getItem("egocap.handView")).toBe("off");
    saveHandViewShown(true);
    expect(loadHandViewShown()).toBe(true);
    expect(window.localStorage.getItem("egocap.handView")).toBe("on");
  });

  it("is the default with junk stored or when storage throws", () => {
    window.localStorage.setItem("egocap.handView", "maybe");
    expect(loadHandViewShown()).toBe(HAND_VIEW_SHOWN_DEFAULT);
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(loadHandViewShown()).toBe(HAND_VIEW_SHOWN_DEFAULT);
  });

  it("does not throw when the choice cannot be stored", () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(() => saveHandViewShown(false)).not.toThrow();
  });
});
