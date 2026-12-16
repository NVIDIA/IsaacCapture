// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The side panel's open/close button on its own: its name, what it tells assistive tech, and its one action. */
import { createRef } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { SidebarToggle } from "./SidebarToggle";

afterEach(cleanup);

describe("SidebarToggle", () => {
  it("is named Close side panel while the panel is open and reports it expanded", () => {
    render(<SidebarToggle open={true} controls="panel" onToggle={vi.fn()} />);
    const button = screen.getByRole("button", { name: "Close side panel" });
    expect(button.getAttribute("type")).toBe("button");
    expect(button.getAttribute("aria-expanded")).toBe("true");
    expect(button.getAttribute("aria-controls")).toBe("panel");
    expect(button.textContent).toBe("»Close side panel");
  });

  it("is named Open side panel while the panel is closed and reports it collapsed", () => {
    render(<SidebarToggle open={false} controls="panel" onToggle={vi.fn()} />);
    const button = screen.getByRole("button", { name: "Open side panel" });
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(button.getAttribute("aria-controls")).toBe("panel");
    expect(button.textContent).toBe("«Open side panel");
  });

  it("keeps its arrow out of its name, so the state is told in words", () => {
    const { container } = render(<SidebarToggle open={true} controls="panel" onToggle={vi.fn()} />);
    expect(container.querySelector(".op-sidebar-toggle-arrow")?.getAttribute("aria-hidden")).toBe("true");
    expect(container.querySelector(".op-sidebar-toggle-label")?.textContent).toBe("Close side panel");
  });

  it("reports one press per click and hands its element to the caller", () => {
    const onToggle = vi.fn();
    const ref = createRef<HTMLButtonElement>();
    render(<SidebarToggle ref={ref} open={true} controls="panel" onToggle={onToggle} />);
    fireEvent.click(screen.getByRole("button", { name: "Close side panel" }));
    expect(onToggle).toHaveBeenCalledTimes(1);
    expect(ref.current).toBe(screen.getByRole("button", { name: "Close side panel" }));
  });
});
