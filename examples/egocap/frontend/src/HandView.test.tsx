// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The hand view panel: what each half draws and says for a glove that sends, sends part, or sends nothing. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { TRACKING_STALE_AFTER_MS, currentTracking, trackingSampleAgeMs } from "./CaptureTree";
import { HandView } from "./HandView";
import { handJointIndex as at } from "./handJoints";
import { ABSENT_HAND, handDisplay, handSample, movedHand, syntheticHand } from "./handTestDoubles";
import type { AcceptedTracking } from "./useCaptureSession";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

const LEFT = handDisplay(syntheticHand("left"));
const RIGHT = handDisplay(syntheticHand("right"));

function mount(sample: AcceptedTracking | null, onHide = vi.fn()) {
  const utils = render(<HandView trackingSample={sample} onHide={onHide} />);
  return { ...utils, onHide };
}

/** The drawing's text alternative. */
const spoken = () => screen.getByRole("img").getAttribute("aria-label");
/** The two captions under the drawing, left then right. */
const captions = (container: HTMLElement) => Array.from(container.querySelectorAll(".hand-view-caption")).map((caption) => caption.textContent);
/** The centres of one hand's disc marks, as written into the drawing. */
const discs = (container: HTMLElement) => Array.from(container.querySelectorAll(".hand-view-hand--left circle")).map((disc) => `${disc.getAttribute("cx")},${disc.getAttribute("cy")}`);

describe("HandView with both gloves sending", () => {
  it("draws the left hand on the left in discs and the right hand on the right in diamonds", () => {
    const { container } = mount(handSample(LEFT, RIGHT));
    expect(spoken()).toBe("Both hands as the gloves report them. Left hand tracked; right hand tracked.");
    expect(captions(container)).toEqual(["Left hand", "Right hand"]);
    // Every joint on a finger and the wrist, and not the palm's centre.
    const leftMarks = Array.from(container.querySelectorAll(".hand-view-hand--left .hand-view-joints > *"));
    const rightMarks = Array.from(container.querySelectorAll(".hand-view-hand--right .hand-view-joints > *"));
    expect(leftMarks).toHaveLength(25);
    expect(rightMarks).toHaveLength(25);
    expect(new Set(leftMarks.map((mark) => mark.tagName))).toEqual(new Set(["circle"]));
    expect(new Set(rightMarks.map((mark) => mark.tagName))).toEqual(new Set(["polygon"]));
    // Each hand stays in its own half of the drawing.
    for (const disc of leftMarks) expect(Number(disc.getAttribute("cx"))).toBeLessThan(160);
    for (const diamond of rightMarks) {
      const xs = (diamond.getAttribute("points") ?? "").split(" ").map((pair) => Number(pair.split(",")[0]));
      expect(Math.min(...xs)).toBeGreaterThan(160);
    }
    expect(container.querySelector(".hand-view-outline")).toBeNull();
    expect(container.querySelector(".hand-view-bones--bridged")).toBeNull();
  });

  it("draws the same picture wherever the hands are in the room and however they are turned", () => {
    const still = mount(handSample(LEFT, RIGHT));
    const picture = still.container.querySelector("svg")?.innerHTML;
    cleanup();
    const moved = mount(
      handSample(handDisplay(movedHand(syntheticHand("left"), [0.9, 2.1, -0.4], [-0.3, 1.1, -0.5])), handDisplay(movedHand(syntheticHand("right"), [-1.2, 0.3, 2.2], [0.3, 1.4, -0.2]))),
    );
    expect(moved.container.querySelector("svg")?.innerHTML).toBe(picture);
  });

  it("keeps its scale when a hand closes into a fist", () => {
    const view = mount(handSample(LEFT, RIGHT));
    const open = discs(view.container);
    view.rerender(<HandView trackingSample={handSample(handDisplay(syntheticHand("left", { curl: 1 })), RIGHT)} onHide={view.onHide} />);
    const fist = discs(view.container);
    // The wrist and the palm's bones do not move when the fingers bend, so at one scale their marks stay put.
    // The marks are drawn wrist first, then each finger from the wrist out, thumb first.
    const metacarpalAndKnuckle = [0, 5, 6, 10, 11, 15, 16, 20, 21];
    for (const mark of metacarpalAndKnuckle) expect(fist[mark]).toBe(open[mark]);
    expect(fist[9]).not.toBe(open[9]);
  });
});

describe("HandView easing the size of a hand", () => {
  it("eases once per sample, however often the panel renders with that sample", () => {
    vi.useFakeTimers();
    // A smaller hand: it starts out drawn small, at the size eased from the hand before it, and nothing clamps it.
    const smaller = handDisplay(syntheticHand("left").map(([x, y, z]) => [x * 0.7, y * 0.7, z * 0.7] as [number, number, number]));
    const view = mount(handSample(LEFT, RIGHT));
    const before = discs(view.container);
    view.rerender(<HandView trackingSample={handSample(smaller, RIGHT)} onHide={view.onHide} />);
    const eased = discs(view.container);
    // It is drawn part of the way toward its own size.
    expect(eased).not.toEqual(before);
    // The staleness tick renders again with the same, still current, sample: the picture must not move.
    act(() => {
      vi.advanceTimersByTime(1_000);
    });
    expect(discs(view.container)).toEqual(eased);
  });
});

describe("HandView with a glove that sends nothing", () => {
  it("leaves a dashed outline in that half and says so, in the caption and in the text alternative", () => {
    const { container } = mount(handSample(ABSENT_HAND, RIGHT));
    expect(spoken()).toBe("Both hands as the gloves report them. The left glove sends nothing; right hand tracked.");
    expect(captions(container)).toEqual(["✗No data from the left glove", "Right hand"]);
    // The mark is decoration; the sentence is the message.
    expect(container.querySelector(".hand-view-caption-mark")?.getAttribute("aria-hidden")).toBe("true");
    expect(container.querySelectorAll(".hand-view-outline")).toHaveLength(1);
    expect(container.querySelector(".hand-view-hand--left")).toBeNull();
    expect(container.querySelector(".hand-view-hand--right")).not.toBeNull();
    // The outline stays in the left half.
    for (const line of container.querySelectorAll(".hand-view-outline polyline")) {
      const xs = (line.getAttribute("points") ?? "").split(" ").map((pair) => Number(pair.split(",")[0]));
      expect(Math.max(...xs)).toBeLessThan(160);
    }
  });

  it("draws no hand for a glove that delivers nothing, though the sample still carries its last pose", () => {
    // What the capture session goes on sending for a glove that was switched off: a whole hand, every joint valid.
    const devices = { left: { delivering: false, state: "disconnected" }, right: { delivering: true, state: "connected" } };
    const { container } = render(<HandView trackingSample={handSample(LEFT, RIGHT)} onHide={vi.fn()} handDevices={devices} />);
    expect(spoken()).toBe("Both hands as the gloves report them. The left glove sends nothing; right hand tracked.");
    expect(captions(container)).toEqual(["✗No data from the left glove", "Right hand"]);
    expect(container.querySelector(".hand-view-hand--left")).toBeNull();
    expect(container.querySelectorAll(".hand-view-outline")).toHaveLength(1);
    expect(container.querySelector(".hand-view-hand--right")).not.toBeNull();
  });

  it("draws the hand of a glove that still delivers while degraded, and of a hand no device is reported for", () => {
    const devices = { left: { delivering: true, state: "degraded" }, right: null };
    const { container } = render(<HandView trackingSample={handSample(LEFT, RIGHT)} onHide={vi.fn()} handDevices={devices} />);
    expect(captions(container)).toEqual(["Left hand", "Right hand"]);
    expect(container.querySelector(".hand-view-outline")).toBeNull();
  });

  it("says the same of the right glove", () => {
    const { container } = mount(handSample(LEFT, { ...RIGHT, present: false }));
    expect(spoken()).toBe("Both hands as the gloves report them. Left hand tracked; the right glove sends nothing.");
    expect(captions(container)).toEqual(["Left hand", "✗No data from the right glove"]);
    for (const line of container.querySelectorAll(".hand-view-outline polyline")) {
      const xs = (line.getAttribute("points") ?? "").split(" ").map((pair) => Number(pair.split(",")[0]));
      expect(Math.min(...xs)).toBeGreaterThan(160);
    }
  });

  it("shows no hand before any tracking sample has arrived", () => {
    const { container } = mount(null);
    // No sample is not a fault of either glove, so neither is named.
    expect(spoken()).toBe("Both hands as the gloves report them. No current tracking data for the left hand; none for the right hand.");
    expect(captions(container)).toEqual(["✗No current tracking data", "✗No current tracking data"]);
    expect(container.querySelectorAll(".hand-view-outline")).toHaveLength(2);
  });

  it("stops showing a hand once its sample has gone stale, without waiting for another sample", () => {
    vi.useFakeTimers();
    const { container } = mount(handSample(LEFT, RIGHT, 500));
    expect(captions(container)).toEqual(["Left hand", "Right hand"]);
    act(() => {
      vi.advanceTimersByTime(3_000);
    });
    expect(captions(container)).toEqual(["✗No current tracking data", "✗No current tracking data"]);
    expect(container.querySelector(".hand-view-hand--left")).toBeNull();
  });
});

describe("HandView with joints missing", () => {
  it("leaves the joints out, bridges the gap with a dashed line, and says some are missing", () => {
    const partial = handDisplay(syntheticHand("left"), { invalid: [at("Index Intermediate"), at("Little Tip")] });
    const { container } = mount(handSample(partial, RIGHT));
    expect(spoken()).toBe("Both hands as the gloves report them. Left hand tracked, some joints missing; right hand tracked.");
    expect(captions(container)).toEqual(["!Left hand, some joints missing", "Right hand"]);
    expect(container.querySelectorAll(".hand-view-hand--left circle")).toHaveLength(23);
    expect(container.querySelectorAll(".hand-view-hand--left .hand-view-bones--bridged")).toHaveLength(1);
    expect(container.querySelector(".hand-view-hand--right .hand-view-bones--bridged")).toBeNull();
  });

  it("does not count the palm's centre, which the drawing never shows", () => {
    const { container } = mount(handSample(handDisplay(syntheticHand("left"), { invalid: [at("Palm")] }), RIGHT));
    expect(captions(container)).toEqual(["Left hand", "Right hand"]);
  });

  it("says a glove sends too few valid joints when the ones a drawing is built on are missing", () => {
    const everyJoint = Array.from({ length: 26 }, (_, joint) => joint);
    const { container } = mount(handSample(LEFT, handDisplay(syntheticHand("right"), { invalid: everyJoint })));
    expect(spoken()).toBe("Both hands as the gloves report them. Left hand tracked; the right glove sends too few valid joints.");
    expect(captions(container)).toEqual(["Left hand", "✗Not enough valid joints from the right glove"]);
    expect(container.querySelector(".hand-view-hand--right")).toBeNull();
    expect(container.querySelectorAll(".hand-view-outline")).toHaveLength(1);
    cleanup();
    const wristless = mount(handSample(handDisplay(syntheticHand("left"), { invalid: [at("Wrist")] }), RIGHT));
    expect(captions(wristless.container)).toEqual(["✗Not enough valid joints from the left glove", "Right hand"]);
  });
});

describe("HandView's Hide button", () => {
  it("is a button named for what it hides and calls back when pressed", () => {
    const { onHide } = mount(handSample(LEFT, RIGHT));
    const hide = screen.getByRole("button", { name: "Hide the hand view" });
    expect(hide.textContent).toBe("Hide");
    expect(hide.tagName).toBe("BUTTON");
    fireEvent.click(hide);
    expect(onHide).toHaveBeenCalledTimes(1);
  });
});

describe("the freshness rule the hand view shares with the tracking tables", () => {
  // Received at a whole number of milliseconds, so the sums below are exact; the page's own clock has fractions.
  const RECEIVED = 10_000;
  const sampleAged = (ageMs: number | null): AcceptedTracking => ({ ...handSample(LEFT, RIGHT), snapshotAgeMs: ageMs, snapshotReceivedAtMonotonic: RECEIVED });

  it("ages a sample from the backend's reported age plus the time since that report", () => {
    expect(trackingSampleAgeMs(sampleAged(300), RECEIVED + 450)).toBe(750);
    expect(trackingSampleAgeMs(null, RECEIVED)).toBeNull();
    expect(trackingSampleAgeMs(sampleAged(null), RECEIVED)).toBeNull();
  });

  it("hands out a sample's values only while they are current", () => {
    const sample = sampleAged(0);
    expect(currentTracking(sample, RECEIVED + TRACKING_STALE_AFTER_MS)).toBe(sample.decoded);
    expect(currentTracking(sample, RECEIVED + TRACKING_STALE_AFTER_MS + 1)).toBeNull();
    expect(currentTracking(null, RECEIVED)).toBeNull();
    // An age the backend never reported is not taken for a fresh one.
    expect(currentTracking(sampleAged(null), RECEIVED)).toBeNull();
  });
});

/** The Node process the tests run in, as far as reading a file needs it; the page's own types do not describe it. */
declare const process: { getBuiltinModule: (id: "node:fs") => { readFileSync: (path: URL, encoding: "utf8") => string } };

describe("the side panel's rules in the page's stylesheet", () => {
  // A test run answers a stylesheet import with nothing, so the rules are read from the file itself.
  const stylesheet = process.getBuiltinModule("node:fs").readFileSync(new URL(import.meta.url.replace(/[^/]+$/, "styles.css")), "utf8");

  it.each([".op-panel", ".op-panel--details"])("state %s once, so no older copy says something else about the panels", (selector) => {
    const openings = stylesheet.split("\n").filter((line) => line === `${selector} {`);
    expect(openings).toHaveLength(1);
  });
});
