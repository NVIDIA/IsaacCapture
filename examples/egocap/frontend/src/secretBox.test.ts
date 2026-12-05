// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { canMaskText, secretBoxProps } from "./secretBox";

describe("canMaskText", () => {
  it("is true when the browser supports either spelling of the text mask, asked for as dots", () => {
    expect(canMaskText({ supports: (property, value) => property === "-webkit-text-security" && value === "disc" })).toBe(true);
    expect(canMaskText({ supports: (property, value) => property === "text-security" && value === "disc" })).toBe(true);
  });

  it("is false when the browser supports neither spelling, or has no way to be asked", () => {
    expect(canMaskText({ supports: () => false })).toBe(false);
    expect(canMaskText(undefined)).toBe(false);
    expect(canMaskText({} as { supports: (property: string, value: string) => boolean })).toBe(false);
  });
});

describe("secretBoxProps", () => {
  it("makes a masked box a text box drawn as dots that a browser is told not to complete", () => {
    const box = secretBoxProps(true);
    expect(box.type).toBe("text");
    expect(box.autoComplete).toBe("off");
    expect(box).toHaveProperty("style", { WebkitTextSecurity: "disc", textSecurity: "disc" });
  });

  it("makes an unmasked box a password box marked as a one-time code, the kind a browser does not offer to save", () => {
    const box = secretBoxProps(false);
    expect(box.type).toBe("password");
    expect(box.autoComplete).toBe("one-time-code");
    expect(box).not.toHaveProperty("style");
  });

  it("gives either box no name, no typing help, and handlers that keep its text in it", () => {
    for (const masked of [true, false]) {
      const box = secretBoxProps(masked);
      expect(box).not.toHaveProperty("name");
      expect(box.spellCheck).toBe(false);
      expect(box.autoCapitalize).toBe("off");
      expect(box.autoCorrect).toBe("off");
      for (const handler of [box.onCopy, box.onCut, box.onDragStart]) {
        let prevented = false;
        handler({ preventDefault: () => (prevented = true) } as never);
        expect(prevented).toBe(true);
      }
    }
  });
});
