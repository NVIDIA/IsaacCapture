// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The labelling surface: what it draws over a frame, placing and undoing clicks, moving between frames, and the fit, reset and install. */
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { GloveLabeler, clicksFitted, imagePointFromClick, nextUnplaced, offsetWords, type GloveSessionChange } from "./GloveLabeler";
import type { GloveClick, GloveSample, GloveSession } from "./gloveOffsetApi";
import {
  BATCH_ENDED,
  BATCH_NOT_ENDED,
  FITTED_OFFSET_WORDS,
  FIT_SHIFT_PX,
  GLOVE_SESSION_FIXTURE,
  GLOVE_SESSION_FROM_INSTALLED,
  GLOVE_SESSION_NOTHING_FITTED,
  GLOVE_SESSION_ID,
  INSTALLED_UNLOGGED,
  JOINT_ORDER_WARNING,
  NEW_BATCH_NEEDED,
  NOT_TURNED_FITTED,
  NO_OFFSET_WORDS,
  TURN_SHIFT_PX,
  UNTRACKED_HAND,
  UNTRUSTED_OFFSETS_WARNING,
  click,
  fakeGloveBackend,
  frameBlob,
  outlastRenderSlice,
  sampleFixture,
  stubObjectUrls,
} from "./gloveOffsetTestDoubles";
import { NO_ANSWER } from "./requestTimeout";
import { SettingsHttpError } from "./settingsApi";

let revoked: string[] = [];
beforeEach(() => {
  ({ revoked } = stubObjectUrls());
});
afterEach(cleanup);

type FakeBackend = ReturnType<typeof fakeGloveBackend>;

interface Rendered {
  backend: FakeBackend;
  /** Every click list the surface handed up, oldest first. */
  lists: GloveClick[][];
  /** Every session change the surface reported. */
  changes: Array<{ session: GloveSession; change: GloveSessionChange }>;
  /** What the surface last said about holding Escape. */
  escapeHeld: ReturnType<typeof vi.fn<(held: boolean) => void>>;
  /** Called each time the surface reported a change refused as a conflict. */
  conflict: ReturnType<typeof vi.fn<() => void>>;
  unmount: () => void;
}

/** The surface with the click list and the session held above it, as the dialog holds them. */
function renderLabeler(options: { backend?: FakeBackend; session?: GloveSession; clicks?: GloveClick[]; offsetsInstalled?: boolean; fitOutdated?: boolean } = {}): Rendered {
  const backend = options.backend ?? fakeGloveBackend({ session: options.session });
  const lists: GloveClick[][] = [];
  const changes: Rendered["changes"] = [];
  const escapeHeld = vi.fn<(held: boolean) => void>();
  const conflict = vi.fn<() => void>();
  function Holder() {
    const [clicks, setClicks] = useState(options.clicks ?? []);
    const [session, setSession] = useState(options.session ?? GLOVE_SESSION_FIXTURE);
    return (
      <GloveLabeler
        session={session}
        controlToken="tok"
        operator="alex"
        clicks={clicks}
        onClicksChange={(next) => {
          lists.push(next);
          setClicks(next);
        }}
        onSessionChange={(next, change) => {
          changes.push({ session: next, change });
          setSession(next);
        }}
        onEscapeHeld={escapeHeld}
        onConflict={conflict}
        offsetsInstalled={options.offsetsInstalled ?? false}
        fitOutdated={options.fitOutdated ?? false}
        backend={backend}
      />
    );
  }
  const { unmount } = render(<Holder />);
  return { backend, lists, changes, escapeHeld, conflict, unmount };
}

/** The overlay, given the box jsdom cannot lay out: half the image's size, 100 px in and 50 px down the page. */
function overlay(): SVGSVGElement {
  const svg = screen.getByRole("group", { name: "Hands and clicks" }) as unknown as SVGSVGElement;
  svg.getBoundingClientRect = () => ({ left: 100, top: 50, width: 320, height: 240, right: 420, bottom: 290, x: 100, y: 50, toJSON: () => ({}) });
  return svg;
}

/** Click the picture on the middle of a pixel, given in image pixels: half a pixel in from where the pixel starts. */
const clickPicture = (u: number, v: number, target: Element = overlay()) => {
  overlay();
  fireEvent.click(target, { clientX: 100 + (u + 0.5) / 2, clientY: 50 + (v + 0.5) / 2 });
};
const tip = (name: string) => screen.getByRole("button", { name: `${name} fingertip` });
const findTip = (name: string) => screen.findByRole("button", { name: `${name} fingertip` });
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
const held = (control: HTMLElement) => control.getAttribute("aria-disabled") === "true";
const instruction = () => document.querySelector(".glove-instruction")?.textContent;
const frameSrc = () => screen.getByRole("img").getAttribute("src");
const lines = (selector: string) => Array.from(overlay().querySelectorAll(selector)).map((line) => ["x1", "y1", "x2", "y2"].map((name) => Number(line.getAttribute(name))));
const handItems = () => within(screen.getByRole("list", { name: "Hands" })).getAllByRole("listitem");
/** What each hand's block shows on its face: the hand's name, its state, then the figure and the sentence it has. */
const handRows = () => handItems().map((row) => Array.from(row.querySelectorAll(".glove-hand-face > *")).map((part) => part.textContent));
/** What each hand's block keeps behind Details: the clicks placed, what the fit rests on, and its offset. */
const handDetails = () => handItems().map((row) => Array.from(row.querySelectorAll("details > span")).map((part) => part.textContent));

/** A fingertip's button in the picker beside the picture, by the hand and finger it is for. */
const pick = (name: string) => screen.getByRole("button", { name: new RegExp(`^Pick ${name.toLowerCase()}, `) }) as HTMLButtonElement;
const picked = (name: string) => pick(name).getAttribute("aria-pressed") === "true";
/** The fingertips that are picked, by their buttons' names; at most one ever is. */
const pickedNow = () =>
  screen
    .getAllByRole("button", { name: /^Pick / })
    .filter((control) => control.getAttribute("aria-pressed") === "true")
    .map((control) => control.getAttribute("aria-label")?.split(",")[0]);

/** Pick a fingertip, unless the one before it left it picked, and place it at a position in image pixels. */
function placeTip(name: string, u: number, v: number) {
  if (!picked(name)) fireEvent.click(pick(name));
  clickPicture(u, v);
}

/** Three clicks for the left hand on the first frame, which is what a fit needs. */
const THREE_LEFT = [click(0, "left", 0, 150, 190), click(0, "left", 1, 180, 190), click(0, "left", 2, 210, 190)];

const picture = () => document.querySelector(".glove-picture");

/** A promise a test settles by hand, with the frame it was asked for. */
interface Pending<T> {
  index: number;
  resolve: (value: T) => void;
  reject: (reason: Error) => void;
}

/** Make a backend call answer only when the test says so. */
function deferred<T>(mock: { mockImplementation: (implementation: (token: string, index: number, signal: AbortSignal) => Promise<T>) => unknown }): Pending<T>[] {
  const pending: Pending<T>[] = [];
  mock.mockImplementation((_token, index) => new Promise<T>((resolve, reject) => pending.push({ index, resolve, reject })));
  return pending;
}

describe("what is read before the first click", () => {
  const before = () => screen.getByRole("group", { name: "Before you click" });
  const CHECK =
    "Before the first click, go through a few frames with the axes shown and check that the faint controller axes sit on the real controllers and move with them. If they do not, the head camera's position on the headset is off: repeat the headset calibration first, because offsets fitted here would only hide it.";

  it("says to check the drawn controller axes against the controllers, ahead of the picture", async () => {
    renderLabeler();
    await findTip("Left index");
    expect(within(before()).getByText(CHECK).className).toBe("settings-note glove-check");
    expect(before().compareDocumentPosition(picture() as Element) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    // Nothing is warned of for a session that warns of nothing.
    expect(within(before()).queryByRole("note")).toBeNull();
  });

  it("shows what the session warns of, each as a sentence of its own, before the check and the picture", async () => {
    renderLabeler({ session: { ...GLOVE_SESSION_FIXTURE, warnings: [JOINT_ORDER_WARNING, UNTRUSTED_OFFSETS_WARNING] } });
    // There before the hands are drawn: no click can come first.
    const notes = within(before()).getAllByRole("note");
    expect(notes.map((note) => [note.textContent, note.className])).toEqual([
      // A sentence that starts in lower case is given its capital; one that leads with a file's name is shown as sent.
      [`T${JOINT_ORDER_WARNING.slice(1)}`, "calib-notice calib-notice--pending"],
      [UNTRUSTED_OFFSETS_WARNING, "calib-notice calib-notice--pending"],
    ]);
    expect(notes[1].compareDocumentPosition(within(before()).getByText(CHECK)) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    await findTip("Left index");
    // Nothing a warning says stops a click or a fit.
    placeTip("Left thumb", 150, 190);
    placeTip("Left index", 180, 190);
    placeTip("Left middle", 210, 190);
    expect(held(button("Fit"))).toBe(false);
    expect(within(before()).getAllByRole("note")).toHaveLength(2);
  });

  it("takes a session whose warnings are not a list as one with none", async () => {
    renderLabeler({ session: { ...GLOVE_SESSION_FIXTURE, warnings: "soon" as unknown as string[] } });
    await findTip("Left index");
    expect(within(before()).queryByRole("note")).toBeNull();
    const { warnings: _warnings, ...silent } = GLOVE_SESSION_FIXTURE;
    cleanup();
    renderLabeler({ session: silent });
    await findTip("Left index");
    expect(within(before()).queryByRole("note")).toBeNull();
  });
});

describe("a hand's offset in words", () => {
  it("names each axis, the turn in degrees and where the wrist origin lies in millimetres, which is minus the offset's translation", () => {
    expect(offsetWords({ rot_deg: [1.5, -2.2, 0.46], trans_m: [0.004, -0.0127, 0.0213] })).toBe(FITTED_OFFSET_WORDS);
    expect(FITTED_OFFSET_WORDS).toBe("Offset from the controller: turned x 1.5°, y -2.2°, z 0.5°; wrist origin at x -4 mm, y 13 mm, z -21 mm.");
    expect(offsetWords({ rot_deg: [0, 0, 0], trans_m: [0, 0, 0] })).toBe(NO_OFFSET_WORDS);
  });

  it("does not show a turn or a shift too small to show as minus nothing", () => {
    expect(offsetWords({ rot_deg: [-0.04, 0.04, -0], trans_m: [-0.0004, 0.0004, -0] })).toBe(NO_OFFSET_WORDS);
  });

  it("says nothing of an offset that did not come whole", () => {
    expect(offsetWords(undefined)).toBeNull();
    expect(offsetWords({ rot_deg: [1, 2], trans_m: [0, 0, 0] } as unknown as Parameters<typeof offsetWords>[0])).toBeNull();
    expect(offsetWords({ rot_deg: [1, 2, Number.NaN], trans_m: [0, 0, 0] })).toBeNull();
    expect(offsetWords({ rot_deg: [1, 2, 3], trans_m: "near" } as unknown as Parameters<typeof offsetWords>[0])).toBeNull();
  });
});

describe("converting a click to image pixels", () => {
  const box = { left: 100, top: 50, width: 320, height: 240 };

  it("scales each axis from the picture's box on screen to the image's size", () => {
    // The box's corner is the picture's corner, half a pixel before the middle of its first pixel.
    expect(imagePointFromClick(100, 50, box, [640, 480])).toEqual([-0.5, -0.5]);
    expect(imagePointFromClick(260, 170, box, [640, 480])).toEqual([319.5, 239.5]);
    expect(imagePointFromClick(420, 290, box, [640, 480])).toEqual([639.5, 479.5]);
    // The picture can be shown larger than the image, and the axes scale independently.
    expect(imagePointFromClick(350, 50 + 60, { ...box, width: 1000 }, [640, 480])).toEqual([159.5, 119.5]);
  });

  it("gives the middle of a pixel on screen that pixel's whole number, as the backend counts pixels", () => {
    // Shown at half size, a pixel is half a screen pixel wide: pixel 7 starts 3.5 in and has its middle at 3.75.
    expect(imagePointFromClick(103.75, 50.25, box, [640, 480])).toEqual([7, 0]);
    // Shown at four times its size, pixel 3 covers 12 to 16 and pixel 119 covers 476 to 480.
    expect(imagePointFromClick(14, 478, { left: 0, top: 0, width: 2560, height: 1920 }, [640, 480])).toEqual([3, 119]);
  });

  it("keeps a tenth of a pixel", () => {
    expect(imagePointFromClick(101, 51, { left: 100, top: 50, width: 300, height: 300 }, [640, 480])).toEqual([1.6, 1.1]);
  });

  it("has no answer while the picture has no size on screen", () => {
    expect(imagePointFromClick(10, 10, { left: 0, top: 0, width: 0, height: 240 }, [640, 480])).toBeNull();
    expect(imagePointFromClick(10, 10, { left: 0, top: 0, width: 320, height: 0 }, [640, 480])).toBeNull();
  });
});

describe("the picture", () => {
  it("is the frame as an image under an overlay in image pixels, with no canvas", async () => {
    const { backend } = renderLabeler();
    await findTip("Left index");
    // Both reads name the session being labelled, so that one built since cannot answer with its own frames.
    expect(backend.frame).toHaveBeenCalledWith("tok", 0, expect.any(AbortSignal), GLOVE_SESSION_ID);
    expect(backend.sample).toHaveBeenCalledWith("tok", 0, expect.any(AbortSignal), GLOVE_SESSION_ID);
    expect(screen.getByRole("img", { name: "Frame 1 as recorded" }).getAttribute("src")).toBe("blob:frame-0");
    // From the picture's corner, half a pixel before the first pixel's middle: a point in image pixels is drawn on its pixel.
    expect(overlay().getAttribute("viewBox")).toBe("-0.5 -0.5 640 480");
    // Stretched over the picture: the click conversion relies on it.
    expect(overlay().getAttribute("preserveAspectRatio")).toBe("none");
    expect(document.querySelector("canvas")).toBeNull();
  });

  it("says the frame is loading until it arrives", async () => {
    const backend = fakeGloveBackend();
    const frames = deferred<Blob>(backend.frame);
    renderLabeler({ backend });
    expect(screen.getByText("Loading the frame…")).toBeTruthy();
    expect(screen.queryByRole("img")).toBeNull();
    await act(async () => frames[0].resolve(frameBlob(0)));
    expect(screen.queryByText("Loading the frame…")).toBeNull();
    expect(frameSrc()).toBe("blob:frame-0");
  });

  it("draws each tracked hand's skeleton, a lettered control on every fingertip, and both sets of axes", async () => {
    renderLabeler();
    await findTip("Left index");
    // The fixture skeleton: two bones per finger, wrist to knuckle to tip.
    expect(lines(".glove-hand--left .glove-bone")).toHaveLength(10);
    expect(lines(".glove-hand--left .glove-bone").slice(0, 2)).toEqual([
      [200, 330, 140, 250],
      [140, 250, 140, 180],
    ]);
    expect(lines(".glove-hand--right .glove-bone")).toHaveLength(10);
    for (const side of ["Left", "Right"]) {
      const letters = ["thumb", "index", "middle", "ring", "little"].map((finger) => tip(`${side} ${finger}`).querySelector("text")?.textContent);
      expect(letters).toEqual(["T", "I", "M", "R", "L"]);
    }
    expect(tip("Left index").getAttribute("transform")).toBe("translate(170 180)");
    expect(tip("Right little").getAttribute("transform")).toBe("translate(500 180)");
    // Every marker is a control a keyboard can reach, and none is pressed yet.
    expect(screen.getAllByRole("button", { name: /fingertip$/ }).map((marker) => [marker.getAttribute("tabindex"), marker.getAttribute("aria-pressed")])).toEqual(Array(10).fill(["0", "false"]));
    expect(lines(".glove-hand--left .glove-axes--wrist .glove-axis")).toEqual([
      [200, 330, 230, 330],
      [200, 330, 200, 300],
      [200, 330, 180, 345],
    ]);
    expect(lines(".glove-hand--left .glove-axes--controller .glove-axis")).toEqual([
      [210, 350, 240, 350],
      [210, 350, 210, 320],
      [210, 350, 190, 365],
    ]);
    // One class per axis carries its colour, the same for the wrist and the controller.
    expect(Array.from(overlay().querySelectorAll(".glove-hand--right .glove-axes--wrist .glove-axis")).map((axis) => axis.getAttribute("class"))).toEqual(["glove-axis glove-axis--x", "glove-axis glove-axis--y", "glove-axis glove-axis--z"]);
  });

  it("skips a bone that ends at a joint with no pixel, a fingertip with none, and an axis with none", async () => {
    const backend = fakeGloveBackend();
    const sample = sampleFixture(0);
    // The thumb's tip (joint 2) is behind the camera, and so is the end of the wrist's z axis.
    sample.overlay.left.joints_px[2] = null;
    sample.overlay.left.tips_px[0] = null;
    sample.overlay.left.wrist_axes_px = { ...sample.overlay.left.wrist_axes_px!, z: null };
    sample.overlay.left.controller_axes_px = null;
    backend.sample.mockResolvedValue(sample);
    renderLabeler({ backend });
    await findTip("Left index");
    expect(lines(".glove-hand--left .glove-bone")).toHaveLength(9);
    expect(screen.queryByRole("button", { name: "Left thumb fingertip" })).toBeNull();
    expect(lines(".glove-hand--left .glove-axes--wrist .glove-axis")).toHaveLength(2);
    expect(overlay().querySelector(".glove-hand--left .glove-axes--controller")).toBeNull();
    expect(lines(".glove-hand--right .glove-bone")).toHaveLength(10);
  });

  it("draws nothing for a hand that was not tracked, and says so when neither was", async () => {
    const backend = fakeGloveBackend();
    backend.sample.mockResolvedValueOnce({ ...sampleFixture(0), overlay: { left: sampleFixture(0).overlay.left, right: UNTRACKED_HAND } });
    // A hand the backend leaves out or sends as null was not tracked either.
    backend.sample.mockResolvedValueOnce({ ...sampleFixture(1), overlay: { left: null } });
    renderLabeler({ backend });
    await findTip("Left index");
    expect(overlay().querySelector(".glove-hand--right")).toBeNull();
    expect(screen.queryByRole("button", { name: "Right index fingertip" })).toBeNull();
    expect(screen.queryByText(/Neither glove was tracked/)).toBeNull();
    fireEvent.click(button("Next"));
    expect(await screen.findByText("Neither glove was tracked in this frame; go to another one.")).toBeTruthy();
    expect(screen.queryAllByRole("button", { name: /fingertip$/ })).toEqual([]);
  });

  it("keeps the marker of a fingertip projected outside the picture at its edge, so it can still be selected", async () => {
    const backend = fakeGloveBackend();
    const sample = sampleFixture(0);
    sample.overlay.left.tips_px[0] = [-40, 500];
    sample.overlay.left.tips_px[1] = [320, 6];
    backend.sample.mockResolvedValue(sample);
    renderLabeler({ backend });
    await findTip("Left thumb");
    expect(tip("Left thumb").getAttribute("transform")).toBe("translate(11.5 467.5)");
    expect(tip("Left thumb").getAttribute("class")).toContain("glove-tip--outside");
    // A fingertip inside the picture but at its top edge keeps room for its ring, with the letter beneath.
    expect(tip("Left index").getAttribute("transform")).toBe("translate(320 11.5)");
    expect(tip("Left index").getAttribute("class")).not.toContain("glove-tip--outside");
    expect(Number(tip("Left index").querySelector("text")?.getAttribute("y"))).toBeGreaterThan(0);
    expect(Number(tip("Left middle").querySelector("text")?.getAttribute("y"))).toBeLessThan(0);
  });

  it("scales the markers with the frame, so they look alike on a larger picture", async () => {
    const session = { ...GLOVE_SESSION_FIXTURE, image_size_wh: [1280, 960] as [number, number] };
    renderLabeler({ session });
    await findTip("Left index");
    expect(overlay().getAttribute("viewBox")).toBe("-0.5 -0.5 1280 960");
    expect(tip("Left index").querySelector(".glove-tip-ring")?.getAttribute("r")).toBe("12");
  });

  it("hides both sets of axes with the toggle and nothing else", async () => {
    renderLabeler();
    await findTip("Left index");
    const toggle = screen.getByRole("checkbox", { name: "Show axes" }) as HTMLInputElement;
    expect(toggle.checked).toBe(true);
    fireEvent.click(toggle);
    expect(overlay().querySelectorAll(".glove-axes")).toHaveLength(0);
    expect(lines(".glove-bone")).toHaveLength(20);
    expect(screen.getAllByRole("button", { name: /fingertip$/ })).toHaveLength(10);
    fireEvent.click(toggle);
    expect(overlay().querySelectorAll(".glove-axes")).toHaveLength(4);
  });

  it("shows the backend's reason when the frame or its hands cannot be read, and reads them again when asked", async () => {
    const backend = fakeGloveBackend();
    backend.sample.mockRejectedValueOnce(new SettingsHttpError("there is no labelling session", 404));
    backend.frame.mockRejectedValueOnce(new SettingsHttpError("no such sample", 404));
    renderLabeler({ backend });
    const failure = await screen.findByRole("alert");
    expect(Array.from(failure.children).map((part) => part.textContent)).toEqual(["The frame is unavailable: no such sample", "The hands are unavailable for this frame: there is no labelling session", "Read again"]);
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.queryByText("Loading the frame…")).toBeNull();
    const again = within(failure).getByRole("button", { name: "Read again" });
    again.focus();
    fireEvent.click(again);
    await findTip("Left index");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(frameSrc()).toBe("blob:frame-0");
    // The button went with the failure; the focus it held stays on the labelling surface.
    expect(document.activeElement).toBe(picture());
  });
});

describe("reading a frame again after a failure", () => {
  it("reads only the hands again when the picture arrived, and leaves the picture on screen", async () => {
    const backend = fakeGloveBackend();
    backend.sample.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    renderLabeler({ backend });
    const failure = await screen.findByRole("alert");
    expect(Array.from(failure.children).map((part) => part.textContent)).toEqual(["The hands are unavailable for this frame: the backend did not answer in time", "Read again"]);
    await waitFor(() => expect(frameSrc()).toBe("blob:frame-0"));
    const again = within(failure).getByRole("button", { name: "Read again" });
    again.focus();
    fireEvent.click(again);
    await findTip("Left index");
    expect(backend.sample).toHaveBeenCalledTimes(2);
    expect(backend.frame).toHaveBeenCalledTimes(1);
    expect(revoked).toEqual([]);
    expect(frameSrc()).toBe("blob:frame-0");
    expect(document.activeElement).toBe(picture());
  });

  it("keeps Read again in place, focused and busy, while the read is made again and when it fails again", async () => {
    const backend = fakeGloveBackend();
    backend.frame.mockRejectedValueOnce(new SettingsHttpError("no such sample", 404));
    renderLabeler({ backend });
    const again = (await screen.findByRole("button", { name: "Read again" })) as HTMLButtonElement;
    const frames = deferred<Blob>(backend.frame);
    again.focus();
    fireEvent.click(again);
    // The same button under the same failure: taking either away would drop the focus out of the dialog.
    expect(button("Reading…")).toBe(again);
    expect([again.disabled, again.getAttribute("aria-busy"), held(again)]).toEqual([false, "true", true]);
    expect(screen.getByText("The frame is unavailable: no such sample")).toBeTruthy();
    expect(document.activeElement).toBe(again);
    // A read asked for again is not sent twice.
    fireEvent.click(again);
    expect(frames).toHaveLength(1);
    await act(async () => frames[0].reject(new SettingsHttpError("the backend did not answer in time")));
    expect(screen.getByText("The frame is unavailable: the backend did not answer in time")).toBeTruthy();
    expect(button("Read again")).toBe(again);
    expect([again.getAttribute("aria-busy"), held(again)]).toEqual(["false", false]);
    expect(document.activeElement).toBe(again);
  });

  it("keeps the button while one of the two reads still fails, and reads only that one the next time", async () => {
    const backend = fakeGloveBackend();
    backend.sample.mockRejectedValueOnce(new SettingsHttpError("there is no labelling session", 404));
    backend.frame.mockRejectedValueOnce(new SettingsHttpError("no such sample", 404)).mockRejectedValueOnce(new SettingsHttpError("no such sample", 404));
    renderLabeler({ backend });
    const again = await screen.findByRole("button", { name: "Read again" });
    again.focus();
    fireEvent.click(again);
    await findTip("Left index");
    expect(Array.from((await screen.findByRole("alert")).children).map((part) => part.textContent)).toEqual(["The frame is unavailable: no such sample", "Read again"]);
    expect(document.activeElement).toBe(again);
    fireEvent.click(again);
    await waitFor(() => expect(frameSrc()).toBe("blob:frame-0"));
    expect(backend.frame).toHaveBeenCalledTimes(3);
    expect(backend.sample).toHaveBeenCalledTimes(2);
    expect(document.activeElement).toBe(picture());
  });

  it("hands the focus Read again held to the picture with the render that takes the button away, not in an effect after it", async () => {
    const backend = fakeGloveBackend();
    backend.sample.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    renderLabeler({ backend });
    const again = await screen.findByRole("button", { name: "Read again" });
    // The hands that arrive are slow to draw, so the effects of the render that draws them run in a later task.
    backend.sample.mockImplementation(async (_token, index) => {
      const sample = sampleFixture(index);
      const tips = sample.overlay.left.tips_px;
      Object.defineProperty(sample.overlay.left, "tips_px", {
        get: () => {
          outlastRenderSlice();
          return tips;
        },
      });
      return sample;
    });
    again.focus();
    // Where focus is when the button has just gone from the page: the first moment anything else can look.
    const seen: Array<Element | null> = [];
    const observer = new MutationObserver(() => {
      if (!again.isConnected) seen.push(document.activeElement);
    });
    observer.observe(document.body, { childList: true, subtree: true });
    fireEvent.click(again);
    await waitFor(() => expect(again.isConnected).toBe(false));
    observer.disconnect();
    expect(seen[0]).toBe(picture());
  });

  it("leaves focus where the operator put it when the read succeeds and Read again no longer held it", async () => {
    const backend = fakeGloveBackend();
    backend.sample.mockRejectedValueOnce(new SettingsHttpError("the backend did not answer in time"));
    const samples: Array<(sample: GloveSample) => void> = [];
    renderLabeler({ backend });
    const again = await screen.findByRole("button", { name: "Read again" });
    backend.sample.mockImplementation(() => new Promise<GloveSample>((resolve) => samples.push(resolve)));
    again.focus();
    fireEvent.click(again);
    button("Next").focus();
    await act(async () => samples[0](sampleFixture(0)));
    expect(screen.queryByRole("alert")).toBeNull();
    expect(document.activeElement).toBe(button("Next"));
  });

  it("takes a failed read's message away when its frame is left, and the focus Read again held to the picture", async () => {
    const backend = fakeGloveBackend();
    backend.frame.mockRejectedValueOnce(new SettingsHttpError("no such sample", 404));
    renderLabeler({ backend });
    const again = await screen.findByRole("button", { name: "Read again" });
    deferred<Blob>(backend.frame);
    again.focus();
    fireEvent.keyDown(again, { key: "ArrowRight" });
    // The failure was the first frame's; the second is read for itself.
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByText("Frame 2 of 40")).toBeTruthy();
    expect(screen.getByText("Loading the frame…")).toBeTruthy();
    expect(document.activeElement).toBe(picture());
  });

  it("reads only the picture again when the hands arrived", async () => {
    const backend = fakeGloveBackend();
    backend.frame.mockRejectedValueOnce(new SettingsHttpError("no such sample", 404));
    renderLabeler({ backend });
    const failure = await screen.findByRole("alert");
    expect(Array.from(failure.children).map((part) => part.textContent)).toEqual(["The frame is unavailable: no such sample", "Read again"]);
    await findTip("Left index");
    fireEvent.click(within(failure).getByRole("button", { name: "Read again" }));
    await waitFor(() => expect(frameSrc()).toBe("blob:frame-0"));
    expect(backend.frame).toHaveBeenCalledTimes(2);
    expect(backend.sample).toHaveBeenCalledTimes(1);
  });

  it("takes the hands off the picture when reading them again after a fit fails", async () => {
    const backend = fakeGloveBackend();
    renderLabeler({ backend, clicks: THREE_LEFT });
    await findTip("Left index");
    backend.sample.mockRejectedValueOnce(new SettingsHttpError("there is no labelling session", 404));
    fireEvent.click(button("Fit"));
    expect(await screen.findByText("The hands are unavailable for this frame: there is no labelling session")).toBeTruthy();
    // Hands left on screen would be the ones the offsets before the fit gave.
    expect(screen.queryAllByRole("button", { name: /fingertip$/ })).toEqual([]);
  });
});

describe("placing clicks", () => {
  it("selects a fingertip, says where to click, and takes the next click on the picture as its true position", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    expect(instruction()).toMatch(/^Pick a fingertip with its button or number key/);
    fireEvent.click(tip("Left index"));
    expect(tip("Left index").getAttribute("aria-pressed")).toBe("true");
    expect(tip("Right index").getAttribute("aria-pressed")).toBe("false");
    expect(instruction()).toBe("Click where the left index fingertip really is");
    expect(lists).toEqual([]);
    clickPicture(301.5, 212);
    expect(lists).toEqual([[click(0, "left", 1, 301.5, 212)]]);
    // The click is used up on that fingertip, and the hand's next one is picked for the next click.
    expect(tip("Left index").getAttribute("aria-pressed")).toBe("false");
    expect(instruction()).toBe("Click where the left middle fingertip really is");
  });

  it("does nothing when the picture is clicked with no fingertip selected", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    clickPicture(320, 240);
    expect(lists).toEqual([]);
    expect(overlay().querySelectorAll(".glove-click")).toHaveLength(0);
  });

  it("draws each click as a cross joined to where the offsets put that fingertip", async () => {
    renderLabeler();
    await findTip("Left index");
    placeTip("Right thumb", 400, 200);
    const mark = overlay().querySelector(".glove-click") as SVGGElement;
    expect(mark.getAttribute("class")).toBe("glove-click glove-hand--right");
    // From the projected right thumb at (380, 180) to the click.
    expect(lines(".glove-click-link")).toEqual([[380, 180, 400, 200]]);
    expect(lines(".glove-click-arm")).toEqual([
      [395, 195, 405, 205],
      [395, 205, 405, 195],
    ]);
  });

  it("replaces an earlier click for the same frame, hand and finger", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    placeTip("Left index", 100, 100);
    placeTip("Left thumb", 120, 120);
    placeTip("Left index", 300, 200);
    // The corrected click counts as the latest one placed.
    expect(lists[lists.length - 1]).toEqual([click(0, "left", 0, 120, 120), click(0, "left", 1, 300, 200)]);
    expect(overlay().querySelectorAll(".glove-click")).toHaveLength(2);
  });

  it("takes a click on a marker as a placement while a fingertip is selected, since real fingertips end up under markers", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    fireEvent.click(tip("Left index"));
    clickPicture(200, 180, tip("Left middle"));
    expect(lists).toEqual([[click(0, "left", 1, 200, 180)]]);
    // The marker that was clicked took the click for the picked fingertip; it is picked now only as the hand's next.
    expect(pickedNow()).toEqual(["Pick left middle"]);
    clickPicture(170, 180, tip("Left index"));
    expect(lists[lists.length - 1]).toEqual([click(0, "left", 1, 200, 180), click(0, "left", 2, 170, 180)]);
  });

  it("selects with Enter or Space on a focused marker, and lets go of it the same way", async () => {
    renderLabeler();
    const marker = await findTip("Right ring");
    fireEvent.keyDown(marker, { key: "Enter" });
    expect(instruction()).toBe("Click where the right ring fingertip really is");
    fireEvent.keyDown(tip("Right little"), { key: " " });
    expect(instruction()).toBe("Click where the right little fingertip really is");
    fireEvent.keyDown(tip("Right little"), { key: " " });
    expect(instruction()).toMatch(/^Pick a fingertip with its button or number key/);
    fireEvent.keyDown(marker, { key: "a" });
    expect(marker.getAttribute("aria-pressed")).toBe("false");
  });

  it("places nothing while the picture has no size on screen", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    fireEvent.click(tip("Left index"));
    const svg = screen.getByRole("group", { name: "Hands and clicks" });
    svg.getBoundingClientRect = () => ({ left: 0, top: 0, width: 0, height: 0, right: 0, bottom: 0, x: 0, y: 0, toJSON: () => ({}) });
    fireEvent.click(svg, { clientX: 10, clientY: 10 });
    expect(lists).toEqual([]);
    expect(tip("Left index").getAttribute("aria-pressed")).toBe("true");
  });

  it("cancels a selection on Escape and tells the dialog while it holds the key", async () => {
    const { escapeHeld, lists } = renderLabeler();
    await findTip("Left index");
    expect(escapeHeld).toHaveBeenLastCalledWith(false);
    fireEvent.click(tip("Left index"));
    expect(escapeHeld).toHaveBeenLastCalledWith(true);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(tip("Left index").getAttribute("aria-pressed")).toBe("false");
    expect(escapeHeld).toHaveBeenLastCalledWith(false);
    clickPicture(320, 240);
    expect(lists).toEqual([]);
  });

  it("removes the last click placed on the current frame with Undo, and leaves other frames' clicks alone", async () => {
    const { lists } = renderLabeler({ clicks: [click(0, "left", 0, 150, 190), click(1, "right", 4, 510, 170)] });
    await findTip("Left index");
    placeTip("Left index", 180, 190);
    expect(held(button("Undo"))).toBe(false);
    fireEvent.click(button("Undo"));
    expect(lists[lists.length - 1]).toEqual([click(0, "left", 0, 150, 190), click(1, "right", 4, 510, 170)]);
    fireEvent.click(button("Undo"));
    expect(lists[lists.length - 1]).toEqual([click(1, "right", 4, 510, 170)]);
    // Nothing is left on this frame: the button is held, and pressing it changes nothing.
    expect(held(button("Undo"))).toBe(true);
    const before = lists.length;
    fireEvent.click(button("Undo"));
    expect(lists).toHaveLength(before);
  });

  it("puts back the earlier click of a fingertip that was clicked again, where it stood, and then takes the clicks back one by one", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    const last = () => lists[lists.length - 1];
    fireEvent.keyDown(window, { key: "1" });
    clickPicture(150, 190);
    clickPicture(180, 190);
    // The thumb again, twice: each click corrects the one before it and counts as the latest.
    fireEvent.keyDown(window, { key: "1" });
    clickPicture(155, 195);
    fireEvent.keyDown(window, { key: "1" });
    clickPicture(160, 200);
    expect(last()).toEqual([click(0, "left", 1, 180, 190), click(0, "left", 0, 160, 200)]);
    // Undo steps back through the corrections, the thumb picked each time, to the first click in its first place.
    fireEvent.click(button("Undo"));
    expect(last()).toEqual([click(0, "left", 1, 180, 190), click(0, "left", 0, 155, 195)]);
    expect(pickedNow()).toEqual(["Pick left thumb"]);
    fireEvent.keyDown(window, { key: "Backspace" });
    expect(last()).toEqual([click(0, "left", 0, 150, 190), click(0, "left", 1, 180, 190)]);
    // From there the clicks go in the order they came: the index finger's, then the thumb's first.
    fireEvent.click(button("Undo"));
    expect(last()).toEqual([click(0, "left", 0, 150, 190)]);
    fireEvent.click(button("Undo"));
    expect(last()).toEqual([]);
  });

  it("puts nothing back for a click placed after the list was emptied, and takes one click back for a Backspace held down", async () => {
    const backend = fakeGloveBackend();
    const { lists } = renderLabeler({ backend });
    await findTip("Left index");
    fireEvent.keyDown(window, { key: "1" });
    clickPicture(150, 190);
    fireEvent.keyDown(window, { key: "1" });
    clickPicture(155, 195);
    // Reset empties the list; the thumb's click after it corrects nothing.
    fireEvent.click(button("Reset"));
    fireEvent.click(within(screen.getByRole("group", { name: "Reset the fit?" })).getByRole("button", { name: "Reset" }));
    await waitFor(() => expect(lists[lists.length - 1]).toEqual([]));
    await findTip("Left index");
    fireEvent.keyDown(window, { key: "1" });
    clickPicture(160, 200);
    clickPicture(185, 195);
    // The key held down sends repeats: the page takes the press and none of them.
    fireEvent.keyDown(window, { key: "Backspace" });
    for (let n = 0; n < 4; n++) expect(fireEvent.keyDown(window, { key: "Backspace", repeat: true })).toBe(false);
    expect(lists[lists.length - 1]).toEqual([click(0, "left", 0, 160, 200)]);
    fireEvent.keyDown(window, { key: "Backspace" });
    expect(lists[lists.length - 1]).toEqual([]);
  });

  it("draws a click without its link while the hand is not tracked or its fingertip has no pixel", async () => {
    const backend = fakeGloveBackend();
    const sample = { ...sampleFixture(0), overlay: { left: sampleFixture(0).overlay.left, right: UNTRACKED_HAND } };
    sample.overlay.left.tips_px[0] = null;
    backend.sample.mockResolvedValue(sample);
    renderLabeler({ backend, clicks: [click(0, "right", 1, 400, 200), click(0, "left", 0, 150, 190), click(0, "left", 1, 180, 190)] });
    await findTip("Left index");
    expect(overlay().querySelectorAll(".glove-click")).toHaveLength(3);
    expect(lines(".glove-click-link")).toEqual([[170, 180, 180, 190]]);
  });
});

describe("picking the fingertip to place", () => {
  const pickerNames = () => screen.getAllByRole("button", { name: /^Pick / }).map((control) => control.getAttribute("aria-label"));
  /** Both hands with every fingertip projected onto one pixel each, as a hand that is not fitted yet can be drawn. */
  const stackedSample = () => {
    const sample = sampleFixture(0);
    for (const [side, at] of [["left", [300, 200]] as const, ["right", [304, 203]] as const]) {
      sample.overlay[side].tips_px = sample.overlay[side].tips_px.map(() => [at[0], at[1]]);
    }
    return sample;
  };
  /** Where each fingertip's lettered control is drawn, in image pixels. */
  const controlAt = (name: string): [number, number] => {
    const marker = tip(name);
    const [x, y] = (marker.getAttribute("transform") as string).match(/-?[\d.]+/g)!.map(Number);
    const badge = marker.querySelector(".glove-tip-badge") as SVGCircleElement;
    return [x + Number(badge.getAttribute("cx")), y + Number(badge.getAttribute("cy"))];
  };
  const ALL_TIPS = ["Left", "Right"].flatMap((hand) => ["thumb", "index", "middle", "ring", "little"].map((finger) => `${hand} ${finger}`));

  it("offers a button for every fingertip of both hands outside the picture, with its key and whether it is placed on the frame", async () => {
    renderLabeler({ clicks: [click(0, "left", 1, 180, 190), click(1, "left", 0, 150, 190)] });
    await findTip("Left index");
    expect(pickerNames()).toEqual([
      "Pick left thumb, key 1, not placed on this frame",
      "Pick left index, key 2, placed on this frame",
      "Pick left middle, key 3, not placed on this frame",
      "Pick left ring, key 4, not placed on this frame",
      "Pick left little, key 5, not placed on this frame",
      "Pick right thumb, key 6, not placed on this frame",
      "Pick right index, key 7, not placed on this frame",
      "Pick right middle, key 8, not placed on this frame",
      "Pick right ring, key 9, not placed on this frame",
      "Pick right little, key 0, not placed on this frame",
    ]);
    const picker = screen.getByRole("group", { name: "Fingertip to place" });
    // Beside the picture, never in it: picking does not depend on what the picture shows.
    expect(picture()?.contains(picker)).toBe(false);
    expect(Array.from(pick("Left index").children).map((part) => part.textContent)).toEqual(["I", "2", "✓"]);
    expect(Array.from(pick("Right little").children).map((part) => part.textContent)).toEqual(["L", "0", ""]);
  });

  it("picks with a button, lets go when the picked one is pressed again, and marks the same fingertip in the picture", async () => {
    renderLabeler();
    await findTip("Left index");
    fireEvent.click(pick("Right ring"));
    expect(pickedNow()).toEqual(["Pick right ring"]);
    expect(tip("Right ring").getAttribute("aria-pressed")).toBe("true");
    expect(instruction()).toBe("Click where the right ring fingertip really is");
    fireEvent.click(pick("Left thumb"));
    expect(pickedNow()).toEqual(["Pick left thumb"]);
    fireEvent.click(pick("Left thumb"));
    expect(pickedNow()).toEqual([]);
  });

  it("picks with the number keys: 1 to 5 the left hand, 6 to 0 the right, thumb to little finger", async () => {
    renderLabeler();
    await findTip("Left index");
    const expected = ["Pick left thumb", "Pick left index", "Pick left middle", "Pick left ring", "Pick left little", "Pick right thumb", "Pick right index", "Pick right middle", "Pick right ring", "Pick right little"];
    ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"].forEach((key, at) => {
      fireEvent.keyDown(window, { key });
      expect(pickedNow()).toEqual([expected[at]]);
    });
    // Pressing the picked fingertip's key again keeps it picked: a key never lets go, Escape does.
    fireEvent.keyDown(window, { key: "0" });
    expect(pickedNow()).toEqual(["Pick right little"]);
    // On a keyboard whose number row types other characters the key's place decides, with Shift or without.
    fireEvent.keyDown(window, { key: "é", code: "Digit2" });
    expect(pickedNow()).toEqual(["Pick left index"]);
    fireEvent.keyDown(window, { key: "!", code: "Digit1", shiftKey: true });
    expect(pickedNow()).toEqual(["Pick left thumb"]);
    // The number pad picks by the digit it types.
    fireEvent.keyDown(window, { key: "7", code: "Numpad7" });
    expect(pickedNow()).toEqual(["Pick right index"]);
  });

  it("picks all ten fingertips with the number row where two of its keys type a minus and an underscore, and zooms out with the other minus keys", async () => {
    renderLabeler();
    await findTip("Left index");
    const zoom = () => screen.getByRole("status", { name: "Zoom" }).textContent;
    fireEvent.click(button("Zoom in"));
    // The row of a keyboard whose digits need Shift, unshifted: what it types is not asked.
    const row: Array<[string, string]> = [["&", "Digit1"], ["é", "Digit2"], ['"', "Digit3"], ["'", "Digit4"], ["(", "Digit5"], ["-", "Digit6"], ["è", "Digit7"], ["_", "Digit8"], ["ç", "Digit9"], ["à", "Digit0"]];
    const expected = ["Pick left thumb", "Pick left index", "Pick left middle", "Pick left ring", "Pick left little", "Pick right thumb", "Pick right index", "Pick right middle", "Pick right ring", "Pick right little"];
    row.forEach(([key, code], at) => {
      expect(fireEvent.keyDown(window, { key, code })).toBe(false);
      expect(pickedNow()).toEqual([expected[at]]);
    });
    // The minus and the underscore of that row picked; they did not zoom.
    expect(zoom()).toBe("150%");
    // A minus typed with any other key shows less of the picture, as it says.
    fireEvent.keyDown(window, { key: "-", code: "NumpadSubtract" });
    expect(zoom()).toBe("100%");
    fireEvent.click(button("Zoom in"));
    fireEvent.keyDown(window, { key: "-", code: "Minus" });
    expect(zoom()).toBe("100%");
    expect(screen.getByText(/the number row's 1 to 5 and 6 to 0 pick a fingertip, whatever those keys type on this keyboard/)).toBeTruthy();
  });

  it("takes nothing from the number pad with NumLock off: its digits are arrows then, and neither pick nor change the frame", async () => {
    const { lists } = renderLabeler({ clicks: [click(1, "left", 0, 10, 10)] });
    await findTip("Left index");
    fireEvent.keyDown(window, { key: "ArrowRight", code: "ArrowRight" });
    expect(screen.getByText("Frame 2 of 40")).toBeTruthy();
    await findTip("Left index");
    const unlocked: Array<[string, string]> = [["ArrowLeft", "Numpad4"], ["ArrowRight", "Numpad6"], ["End", "Numpad1"], ["Home", "Numpad7"], ["ArrowUp", "Numpad8"], ["Clear", "Numpad5"], ["Insert", "Numpad0"]];
    // Left to the browser, and nothing here answers them: not with Shift either, which moves a magnified picture.
    for (const [key, code] of unlocked) expect(fireEvent.keyDown(window, { key, code })).toBe(true);
    fireEvent.keyDown(window, { key: "ArrowLeft", code: "Numpad4", shiftKey: true });
    expect(screen.getByText("Frame 2 of 40")).toBeTruthy();
    expect(pickedNow()).toEqual([]);
    expect(lists).toEqual([]);
    // With NumLock on the same key types its digit and picks; the arrow keys themselves still change frame.
    fireEvent.keyDown(window, { key: "4", code: "Numpad4" });
    expect(pickedNow()).toEqual(["Pick left ring"]);
    fireEvent.keyDown(window, { key: "ArrowLeft", code: "ArrowLeft" });
    expect(screen.getByText("Frame 1 of 40")).toBeTruthy();
  });

  it("leaves the number keys alone with Ctrl, Alt or the command key, and while a field is typed in", async () => {
    renderLabeler();
    await findTip("Left index");
    for (const modifier of ["ctrlKey", "altKey", "metaKey"]) fireEvent.keyDown(window, { key: "3", [modifier]: true });
    const field = document.createElement("input");
    document.body.append(field);
    fireEvent.keyDown(field, { key: "3" });
    field.remove();
    expect(pickedNow()).toEqual([]);
    // The key is taken for the pick, so it does nothing else on the page.
    expect(fireEvent.keyDown(window, { key: "3" })).toBe(false);
    expect(pickedNow()).toEqual(["Pick left middle"]);
    // None of the keys is one the recording page or the take recorder listens for.
    for (const key of ["s", "w", "a", "t", "r", "S", "W", "A", "T", "R", " "]) expect(fireEvent.keyDown(window, { key })).toBe(true);
    expect(pickedNow()).toEqual(["Pick left middle"]);
  });

  it("goes on to the same hand's next fingertip without a click after each placement, so a hand is five clicks in a row", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    fireEvent.keyDown(window, { key: "6" });
    const places: Array<[number, number]> = [
      [381, 171],
      [411, 172],
      [441, 173],
      [471, 174],
      [501, 175],
    ];
    const order = ["Pick right index", "Pick right middle", "Pick right ring", "Pick right little"];
    places.forEach(([u, v], at) => {
      clickPicture(u, v);
      expect(pickedNow()).toEqual(at < 4 ? [order[at]] : []);
    });
    expect(lists[lists.length - 1]).toEqual(places.map(([u, v], finger) => click(0, "right", finger, u, v)));
    // The hand is done: a further click places nothing.
    clickPicture(10, 10);
    expect(lists).toHaveLength(5);
    expect(instruction()).toMatch(/^Pick a fingertip with its button or number key/);
  });

  it("skips the fingertips that have a click on the frame, going round from the one placed", async () => {
    renderLabeler({ clicks: [click(0, "left", 0, 150, 190), click(0, "left", 3, 240, 190), click(1, "left", 4, 270, 190)] });
    await findTip("Left index");
    placeTip("Left middle", 210, 190);
    // The ring finger is placed here; the little finger's click is on another frame.
    expect(pickedNow()).toEqual(["Pick left little"]);
    clickPicture(270, 190);
    // Round past the thumb, which is placed, to the index finger.
    expect(pickedNow()).toEqual(["Pick left index"]);
    clickPicture(180, 190);
    expect(pickedNow()).toEqual([]);
  });

  it("stays on a fingertip that is placed again while the rest of its hand already has clicks", async () => {
    const clicks = [0, 1, 2, 3, 4].map((finger) => click(0, "left", finger, 150 + 30 * finger, 190));
    const { lists } = renderLabeler({ clicks });
    await findTip("Left index");
    placeTip("Left ring", 243, 187);
    expect(lists[lists.length - 1]).toContainEqual(click(0, "left", 3, 243, 187));
    expect(pickedNow()).toEqual([]);
  });

  it("gives every fingertip a control of its own to read and to click when all five of a hand are drawn on one pixel", async () => {
    const backend = fakeGloveBackend();
    backend.sample.mockResolvedValue(stackedSample());
    renderLabeler({ backend });
    await findTip("Left index");
    // The ten rings are on two points three pixels apart; no two of the ten controls are nearer than their own width.
    expect(new Set(ALL_TIPS.map((name) => tip(name).getAttribute("transform"))).size).toBe(2);
    // So what is compared with the real fingertip is the ring: a fanned letter stands away from its fingertip.
    expect(screen.getByRole("region", { name: "Label the fingertips" }).querySelector(".settings-lead")?.textContent).toBe(
      "Each hand is drawn where the current offsets put it, a ring on each fingertip. Where a ring is not on the real fingertip, say where the fingertip is.",
    );
    const controls = ALL_TIPS.map(controlAt);
    for (let first = 0; first < controls.length; first++) {
      for (let second = first + 1; second < controls.length; second++) {
        expect(Math.hypot(controls[first][0] - controls[second][0], controls[first][1] - controls[second][1])).toBeGreaterThanOrEqual(20 - 1e-6);
      }
    }
    for (const name of ALL_TIPS) {
      // Fanned out, the ring no longer takes the pointer: a ring under four others would never get it.
      expect(tip(name).getAttribute("class")).toContain("glove-tip--fanned");
      expect(tip(name).querySelectorAll(".glove-tip-hit")).toHaveLength(1);
      expect(tip(name).querySelector(".glove-tip-leader")).not.toBeNull();
      fireEvent.click(tip(name));
      expect(pickedNow()).toEqual([`Pick ${name.toLowerCase()}`]);
      fireEvent.keyDown(window, { key: "Escape" });
    }
  });

  it("places all five fingertips of a hand drawn on one pixel, each by its button, by its key and by its control", async () => {
    const backend = fakeGloveBackend();
    backend.sample.mockResolvedValue(stackedSample());
    const { lists } = renderLabeler({ backend });
    await findTip("Left index");
    const fingers = ["thumb", "index", "middle", "ring", "little"];
    // By button, then five clicks in a row.
    fireEvent.click(pick("Left thumb"));
    fingers.forEach((_finger, at) => clickPicture(100 + 10 * at, 300));
    expect(lists[lists.length - 1]).toEqual(fingers.map((_finger, at) => click(0, "left", at, 100 + 10 * at, 300)));
    // By key, one fingertip at a time, in any order.
    ["0", "8", "6", "9", "7"].forEach((key, at) => {
      fireEvent.keyDown(window, { key });
      clickPicture(400 + 10 * at, 310);
      fireEvent.keyDown(window, { key: "Escape" });
    });
    const right = lists[lists.length - 1].filter((placed) => placed.side === "right");
    expect(right.map((placed) => [placed.finger, placed.u])).toEqual([
      [4, 400],
      [2, 410],
      [0, 420],
      [3, 430],
      [1, 440],
    ]);
    // By its control in the picture: each is its own target, and corrects its own fingertip.
    fingers.forEach((finger, at) => {
      fireEvent.click(tip(`Left ${finger}`));
      clickPicture(200 + 10 * at, 320);
      fireEvent.keyDown(window, { key: "Escape" });
    });
    const left = lists[lists.length - 1].filter((placed) => placed.side === "left");
    expect(left.map((placed) => [placed.finger, placed.u, placed.v])).toEqual(fingers.map((_finger, at) => [at, 200 + 10 * at, 320]));
    expect(lists[lists.length - 1]).toHaveLength(10);
  });

  it("keeps a lone fingertip's ring as a target beside its control, which sits beyond the fingertip from the wrist", async () => {
    renderLabeler();
    await findTip("Left index");
    const marker = tip("Left index");
    expect(marker.getAttribute("class")).not.toContain("glove-tip--fanned");
    expect(marker.querySelectorAll(".glove-tip-hit")).toHaveLength(2);
    // The wrist is at (200, 330) and the fingertip at (170, 180): the control is 18 further along that line.
    const [x, y] = controlAt("Left index");
    expect(Math.hypot(x - 170, y - 180)).toBeCloseTo(18, 6);
    expect((x - 170) / (y - 180)).toBeCloseTo(30 / 150, 6);
    expect(y).toBeLessThan(180);
  });

  it("holds the buttons and the keys of a hand that was not tracked in the frame, and says so", async () => {
    const backend = fakeGloveBackend();
    backend.sample.mockResolvedValue({ ...sampleFixture(0), overlay: { left: sampleFixture(0).overlay.left, right: UNTRACKED_HAND } });
    renderLabeler({ backend });
    await findTip("Left index");
    expect(held(pick("Right thumb"))).toBe(true);
    expect(held(pick("Left thumb"))).toBe(false);
    expect(within(screen.getByRole("group", { name: "Right hand fingertips" })).getByText("not tracked in this frame")).toBeTruthy();
    fireEvent.click(pick("Right thumb"));
    fireEvent.keyDown(window, { key: "7" });
    expect(pickedNow()).toEqual([]);
    // Held, not disabled: the button keeps the focus it has when the frame changes under it.
    expect(pick("Right thumb").disabled).toBe(false);
  });

  it("picks a fingertip that has no pixel in the frame all the same, since its button does not depend on the picture", async () => {
    const backend = fakeGloveBackend();
    const sample = sampleFixture(0);
    sample.overlay.left.tips_px[2] = null;
    backend.sample.mockResolvedValue(sample);
    const { lists } = renderLabeler({ backend });
    await findTip("Left index");
    expect(screen.queryByRole("button", { name: "Left middle fingertip" })).toBeNull();
    fireEvent.keyDown(window, { key: "3" });
    clickPicture(205, 185);
    expect(lists).toEqual([[click(0, "left", 2, 205, 185)]]);
  });

  it("picks the fingertip of the click Undo took back, and takes the last click back on Backspace too", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    fireEvent.keyDown(window, { key: "1" });
    clickPicture(150, 190);
    clickPicture(180, 190);
    expect(pickedNow()).toEqual(["Pick left middle"]);
    fireEvent.click(button("Undo"));
    expect(lists[lists.length - 1]).toEqual([click(0, "left", 0, 150, 190)]);
    // The index finger's click is gone, and the index finger is the one to place next.
    expect(pickedNow()).toEqual(["Pick left index"]);
    expect(fireEvent.keyDown(window, { key: "Backspace" })).toBe(false);
    expect(lists[lists.length - 1]).toEqual([]);
    expect(pickedNow()).toEqual(["Pick left thumb"]);
    // With nothing left on the frame the key changes nothing; in a field it is the field's.
    const before = lists.length;
    fireEvent.keyDown(window, { key: "Backspace" });
    const field = document.createElement("input");
    document.body.append(field);
    expect(fireEvent.keyDown(field, { key: "Backspace" })).toBe(true);
    field.remove();
    expect(lists).toHaveLength(before);
  });
});

describe("the fingertip to place after one was placed", () => {
  const placed = (...fingers: number[]) => fingers.map((finger) => click(2, "left", finger, 10, 10));

  it("is the next finger of the hand without a click on the frame, going round", () => {
    expect(nextUnplaced(placed(0), 2, "left", 0, 5)).toBe(1);
    expect(nextUnplaced(placed(0, 1, 2), 2, "left", 1, 5)).toBe(3);
    expect(nextUnplaced(placed(4, 0, 1), 2, "left", 4, 5)).toBe(2);
    expect(nextUnplaced(placed(3, 4), 2, "left", 4, 5)).toBe(0);
  });

  it("is none once the hand has all its fingertips on the frame", () => {
    expect(nextUnplaced(placed(0, 1, 2, 3, 4), 2, "left", 2, 5)).toBeNull();
  });

  it("counts only the clicks of that hand on that frame", () => {
    const elsewhere = [click(2, "right", 1, 10, 10), click(3, "left", 1, 10, 10), click(2, "left", 0, 10, 10)];
    expect(nextUnplaced(elsewhere, 2, "left", 0, 5)).toBe(1);
  });
});

describe("zooming and moving the picture", () => {
  /** The room the picture is given on screen: wider than the frame's shape, so a fitted frame has bars at its sides. */
  const ROOM = { left: 40, top: 30, width: 1000, height: 600 };
  let room = ROOM;

  beforeEach(() => {
    room = ROOM;
    // jsdom lays nothing out. Only the picture's room is given a box: the overlay has none, so a click is measured
    // against the box the view gives the frame, which is the box the frame is laid out in.
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      const box = this.classList.contains("glove-picture") ? room : { left: 0, top: 0, width: 0, height: 0 };
      return { ...box, right: box.left + box.width, bottom: box.top + box.height, x: box.left, y: box.top, toJSON: () => ({}) } as DOMRect;
    });
  });
  afterEach(() => vi.restoreAllMocks());

  const stage = () => document.querySelector(".glove-stage") as HTMLElement;
  /** Where the frame is laid out in its room, read back from the page. */
  const laidOut = () => ({ left: parseFloat(stage().style.left), top: parseFloat(stage().style.top), width: parseFloat(stage().style.width), height: parseFloat(stage().style.height) });
  /** Where the middle of an image pixel is on screen, by where the frame is laid out. */
  const screenOf = (u: number, v: number) => {
    const box = laidOut();
    return { clientX: room.left + box.left + ((u + 0.5) / 640) * box.width, clientY: room.top + box.top + ((v + 0.5) / 480) * box.height };
  };
  /** The image pixel drawn under a place on screen, by where the frame is laid out. */
  const pixelUnder = (clientX: number, clientY: number) => {
    const box = laidOut();
    return [((clientX - room.left - box.left) / box.width) * 640 - 0.5, ((clientY - room.top - box.top) / box.height) * 480 - 0.5];
  };
  const zoomSaid = () => screen.getByRole("status", { name: "Zoom" }).textContent;
  const svg = () => screen.getByRole("group", { name: "Hands and clicks" });
  const viewport = () => picture() as HTMLElement;

  it("shows the frame whole in the room it has, with bars where the room is wider, and says 100%", async () => {
    renderLabeler();
    await findTip("Left index");
    expect(laidOut()).toEqual({ left: 100, top: 0, width: 800, height: 600 });
    expect(zoomSaid()).toBe("100%");
    // Nothing to show less of: held, not disabled, so focus stays where it is.
    expect([held(button("Zoom out")), held(button("Whole frame")), held(button("Zoom in"))]).toEqual([true, true, false]);
    expect(viewport().className).toBe("glove-picture");
  });

  it("zooms with the buttons and with the + and - keys about the middle, and shows the whole frame again with its button or F", async () => {
    renderLabeler();
    await findTip("Left index");
    fireEvent.click(button("Zoom in"));
    expect(zoomSaid()).toBe("150%");
    expect(laidOut()).toEqual({ left: -100, top: -150, width: 1200, height: 900 });
    expect(viewport().className).toBe("glove-picture glove-picture--zoomed");
    expect(fireEvent.keyDown(window, { key: "+", shiftKey: true })).toBe(false);
    expect(zoomSaid()).toBe("225%");
    fireEvent.keyDown(window, { key: "=" });
    expect(zoomSaid()).toBe("338%");
    fireEvent.keyDown(window, { key: "-" });
    fireEvent.click(button("Zoom out"));
    expect(zoomSaid()).toBe("150%");
    fireEvent.keyDown(window, { key: "f" });
    expect(zoomSaid()).toBe("100%");
    expect(laidOut()).toEqual({ left: 100, top: 0, width: 800, height: 600 });
    fireEvent.click(button("Zoom in"));
    fireEvent.click(button("Whole frame"));
    expect(zoomSaid()).toBe("100%");
    // No further than eight times: the button is held there.
    for (let press = 0; press < 8; press++) fireEvent.click(button("Zoom in"));
    expect(zoomSaid()).toBe("800%");
    expect(held(button("Zoom in"))).toBe(true);
  });

  it("leaves the zoom keys alone with Ctrl or the command key, which are the browser's own zoom, and in a field", async () => {
    renderLabeler();
    await findTip("Left index");
    for (const modifier of ["ctrlKey", "metaKey", "altKey"]) expect(fireEvent.keyDown(window, { key: "+", [modifier]: true })).toBe(true);
    const field = document.createElement("input");
    document.body.append(field);
    fireEvent.keyDown(field, { key: "-" });
    fireEvent.keyDown(field, { key: "f" });
    field.remove();
    expect(zoomSaid()).toBe("100%");
  });

  it("zooms with the wheel about the pointer, which stays on the pixel it was on, and keeps the wheel from scrolling the dialog", async () => {
    renderLabeler();
    await findTip("Left index");
    const pointer = screenOf(400, 300);
    for (const deltaY of [-240, -240, 120, -600]) {
      expect(fireEvent.wheel(viewport(), { deltaY, ...pointer })).toBe(false);
      const [u, v] = pixelUnder(pointer.clientX, pointer.clientY);
      expect(u).toBeCloseTo(400, 6);
      expect(v).toBeCloseTo(300, 6);
    }
    expect(zoomSaid()).toBe("422%");
    // Turned back past fitted, the frame is whole again.
    fireEvent.wheel(viewport(), { deltaY: 5000, ...pointer });
    expect(laidOut()).toEqual({ left: 100, top: 0, width: 800, height: 600 });
  });

  it("takes a click as the pixel under it at every zoom and wherever the picture was moved to, bars beside it or not", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    const placed: Array<[number, number]> = [];
    /** Pick the left thumb again and click the middle of a pixel, wherever it is on screen now. */
    const clickPixel = (u: number, v: number) => {
      fireEvent.keyDown(window, { key: "1" });
      fireEvent.click(svg(), screenOf(u, v));
      const last = lists[lists.length - 1].find((made) => made.side === "left" && made.finger === 0) as GloveClick;
      placed.push([last.u, last.v]);
    };
    // Fitted, with bars at the sides: the frame starts 100 into the room.
    clickPixel(0, 0);
    clickPixel(639, 479);
    clickPixel(123, 45);
    // Magnified about the middle, then about a point, then moved.
    fireEvent.click(button("Zoom in"));
    clickPixel(300, 200);
    fireEvent.wheel(viewport(), { deltaY: -700, ...screenOf(500, 100) });
    clickPixel(500, 100);
    clickPixel(471, 77);
    fireEvent.keyDown(window, { key: "ArrowRight", shiftKey: true });
    fireEvent.keyDown(window, { key: "ArrowDown", shiftKey: true });
    clickPixel(560, 160);
    for (let press = 0; press < 8; press++) fireEvent.click(button("Zoom in"));
    expect(zoomSaid()).toBe("800%");
    clickPixel(555, 155);
    // In a room taller than the frame's shape, with the bars above and below.
    room = { left: 7, top: 11, width: 400, height: 900 };
    fireEvent(window, new Event("resize"));
    fireEvent.keyDown(window, { key: "f" });
    expect(laidOut()).toEqual({ left: 0, top: 300, width: 400, height: 300 });
    clickPixel(17, 401);
    fireEvent.click(button("Zoom in"));
    fireEvent.click(button("Zoom in"));
    clickPixel(318, 239);
    expect(placed).toEqual([
      [0, 0],
      [639, 479],
      [123, 45],
      [300, 200],
      [500, 100],
      [471, 77],
      [560, 160],
      [555, 155],
      [17, 401],
      [318, 239],
    ]);
  });

  it("moves a zoomed picture with a drag, which places nothing, and takes the next click as a click", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    fireEvent.click(button("Zoom in"));
    fireEvent.click(button("Zoom in"));
    const before = laidOut();
    fireEvent.keyDown(window, { key: "1" });
    fireEvent.mouseDown(svg(), { button: 0, clientX: 500, clientY: 300 });
    // A pointer that has barely moved is still clicking.
    fireEvent.mouseMove(window, { clientX: 502, clientY: 301 });
    expect(laidOut()).toEqual(before);
    fireEvent.mouseMove(window, { clientX: 440, clientY: 350 });
    expect(viewport().className).toContain("glove-picture--moving");
    expect(laidOut().left).toBeCloseTo(before.left - 60);
    expect(laidOut().top).toBeCloseTo(before.top + 50);
    fireEvent.mouseUp(window, { clientX: 440, clientY: 350 });
    expect(viewport().className).not.toContain("glove-picture--moving");
    // The browser sends a click where the drag ended: it places nothing, and the thumb is still picked.
    fireEvent.click(svg(), { clientX: 440, clientY: 350 });
    expect(lists).toEqual([]);
    expect(pickedNow()).toEqual(["Pick left thumb"]);
    // After the button is up the pointer moves the picture no more.
    fireEvent.mouseMove(window, { clientX: 100, clientY: 100 });
    expect(laidOut().left).toBeCloseTo(before.left - 60);
    fireEvent.click(svg(), screenOf(222, 111));
    expect(lists).toEqual([[click(0, "left", 0, 222, 111)]]);
  });

  it("does not take a drag that ends on a fingertip's control for a pick, nor a press with another button for a drag", async () => {
    renderLabeler();
    await findTip("Left index");
    fireEvent.click(button("Zoom in"));
    const before = laidOut();
    fireEvent.mouseDown(svg(), { button: 0, clientX: 500, clientY: 300 });
    fireEvent.mouseMove(window, { clientX: 520, clientY: 330 });
    fireEvent.mouseUp(window);
    fireEvent.click(tip("Left ring"));
    expect(pickedNow()).toEqual([]);
    fireEvent.click(tip("Left ring"));
    expect(pickedNow()).toEqual(["Pick left ring"]);
    const moved = laidOut();
    expect(moved.left).toBeCloseTo(before.left + 20);
    fireEvent.mouseDown(svg(), { button: 2, clientX: 500, clientY: 300 });
    fireEvent.mouseMove(window, { clientX: 300, clientY: 100 });
    expect(laidOut()).toEqual(moved);
  });

  it("does not hold a drag let go of outside the picture against the next key or the next click", async () => {
    renderLabeler();
    await findTip("Left index");
    fireEvent.click(button("Zoom in"));
    const drag = () => {
      fireEvent.mouseDown(svg(), { button: 0, clientX: 500, clientY: 300 });
      fireEvent.mouseMove(window, { clientX: 1500, clientY: 900 });
      // Released over the rest of the page: the browser sends the picture no click.
      fireEvent.mouseUp(window, { clientX: 1500, clientY: 900 });
    };
    drag();
    // A key was never the end of a drag: Enter on a fingertip's control picks it at once.
    fireEvent.keyDown(tip("Left ring"), { key: "Enter" });
    expect(pickedNow()).toEqual(["Pick left ring"]);
    fireEvent.keyDown(window, { key: "Escape" });
    drag();
    // Nor is a click that comes later, with no press of its own on the picture, as one from a screen reader.
    await act(async () => new Promise((resolve) => setTimeout(resolve, 0)));
    fireEvent.click(tip("Left ring"));
    expect(pickedNow()).toEqual(["Pick left ring"]);
  });

  it("lays the frame out in the room inside the picture's border, so its last pixels are not cut off", async () => {
    // A border of one pixel a side, as the page styles it: the box measured is two pixels larger than the room.
    const sizes: Record<string, number> = { offsetWidth: 1002, clientWidth: 1000, offsetHeight: 602, clientHeight: 600, clientLeft: 1, clientTop: 1 };
    for (const [name, size] of Object.entries(sizes)) {
      vi.spyOn(HTMLElement.prototype, name as "offsetWidth", "get").mockImplementation(function (this: HTMLElement) {
        return this.classList.contains("glove-picture") ? size : 0;
      });
    }
    room = { left: 40, top: 30, width: 1002, height: 602 };
    renderLabeler();
    await findTip("Left index");
    expect(laidOut()).toEqual({ left: 100, top: 0, width: 800, height: 600 });
    // The wheel zooms about the pixel under the pointer, counted from the room's corner inside the border.
    const at = { clientX: 40 + 1 + 600, clientY: 30 + 1 + 350 };
    const under = [((at.clientX - 41 - 100) / 800) * 640 - 0.5, ((at.clientY - 31) / 600) * 480 - 0.5];
    fireEvent.wheel(viewport(), { deltaY: -500, ...at });
    const box = laidOut();
    // Magnified past its room both ways, so the frame is free to keep the pixel under the pointer.
    expect(box.width).toBeGreaterThan(1200);
    expect(((at.clientX - 41 - box.left) / box.width) * 640 - 0.5).toBeCloseTo(under[0]);
    expect(((at.clientY - 31 - box.top) / box.height) * 480 - 0.5).toBeCloseTo(under[1]);
  });

  it("takes a press and a shaky release on a frame shown whole for a click, since it has nowhere to move to", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    fireEvent.keyDown(window, { key: "1" });
    const at = screenOf(150, 190);
    fireEvent.mouseDown(svg(), { button: 0, ...at });
    fireEvent.mouseMove(window, { clientX: at.clientX + 9, clientY: at.clientY + 9 });
    fireEvent.mouseUp(window);
    fireEvent.click(svg(), at);
    expect(lists).toEqual([[click(0, "left", 0, 150, 190)]]);
    expect(laidOut()).toEqual({ left: 100, top: 0, width: 800, height: 600 });
  });

  it("moves a zoomed picture with Shift and an arrow key, the picture following the arrow, and changes frame without Shift", async () => {
    renderLabeler();
    await findTip("Left index");
    fireEvent.click(button("Zoom in"));
    fireEvent.click(button("Zoom in"));
    const before = laidOut();
    expect(fireEvent.keyDown(window, { key: "ArrowLeft", shiftKey: true })).toBe(false);
    expect(laidOut().left).toBeCloseTo(before.left + 200);
    fireEvent.keyDown(window, { key: "ArrowUp", shiftKey: true });
    expect(laidOut().top).toBeCloseTo(before.top + 120);
    fireEvent.keyDown(window, { key: "ArrowRight", shiftKey: true });
    fireEvent.keyDown(window, { key: "ArrowDown", shiftKey: true });
    expect(laidOut().left).toBeCloseTo(before.left);
    expect(laidOut().top).toBeCloseTo(before.top);
    expect(screen.getByText("Frame 1 of 40")).toBeTruthy();
    // Another key with Shift is left to the page.
    expect(fireEvent.keyDown(window, { key: "Home", shiftKey: true })).toBe(true);
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(screen.getByText("Frame 2 of 40")).toBeTruthy();
  });

  it("keeps the zoom and the place from frame to frame", async () => {
    renderLabeler();
    await findTip("Left index");
    fireEvent.wheel(viewport(), { deltaY: -500, ...screenOf(480, 120) });
    const before = laidOut();
    fireEvent.click(button("Next"));
    await findTip("Left index");
    expect(screen.getByText("Frame 2 of 40")).toBeTruthy();
    expect(laidOut()).toEqual(before);
    expect(zoomSaid()).toBe("212%");
  });

  it("draws the marks over the picture the same size on screen at every zoom", async () => {
    renderLabeler();
    await findTip("Left index");
    /** A size of the left index fingertip's marker, in screen pixels. */
    const onScreen = (selector: string, attribute: string) => Number(tip("Left index").querySelector(selector)?.getAttribute(attribute)) * (laidOut().width / 640);
    const sizes = () => [onScreen(".glove-tip-ring", "r"), onScreen(".glove-tip-badge", "r"), onScreen("text", "font-size")].map((size) => Math.round(size * 1e6) / 1e6);
    expect(sizes()).toEqual([6, 9, 11]);
    for (const deltaY of [-300, -900, -2000]) {
      fireEvent.wheel(viewport(), { deltaY, ...screenOf(170, 180) });
      expect(sizes()).toEqual([6, 9, 11]);
    }
    expect(zoomSaid()).toBe("800%");
    // The control stays 18 screen pixels from its fingertip, so it does not drift away as the picture grows.
    const badge = tip("Left index").querySelector(".glove-tip-badge") as SVGCircleElement;
    expect(Math.hypot(Number(badge.getAttribute("cx")), Number(badge.getAttribute("cy"))) * (laidOut().width / 640)).toBeCloseTo(18, 6);
    // The lines keep their width by their style, whatever the picture's size.
    expect(overlay().querySelector(".glove-bone")).not.toBeNull();
  });

  it("lays the frame out again when its room changes size", async () => {
    renderLabeler();
    await findTip("Left index");
    room = { left: 0, top: 0, width: 640, height: 600 };
    fireEvent(window, new Event("resize"));
    expect(laidOut()).toEqual({ left: 0, top: 60, width: 640, height: 480 });
  });

  it("zooms without a measured room too, as fitted into the frame's own size", async () => {
    room = { left: 0, top: 0, width: 0, height: 0 };
    renderLabeler();
    await findTip("Left index");
    expect(stage().style.width).toBe("");
    fireEvent.click(button("Zoom in"));
    fireEvent.wheel(viewport(), { deltaY: -100, clientX: 10, clientY: 10 });
    fireEvent.keyDown(window, { key: "ArrowLeft", shiftKey: true });
    expect(zoomSaid()).toBe("174%");
    expect(stage().style.width).toBe("");
  });
});

describe("seeing the hand under the skeleton", () => {
  const overlayClass = () => screen.getByRole("group", { name: "Hands and clicks" }).getAttribute("class");
  const skeleton = () => screen.getByRole("combobox", { name: "Skeleton" }) as HTMLSelectElement;

  it("draws the skeleton's lines as they are, faint or not at all, by the choice or with H, and keeps the fingertips' marks", async () => {
    renderLabeler();
    await findTip("Left index");
    expect(skeleton().value).toBe("shown");
    expect(Array.from(skeleton().options).map((option) => option.textContent)).toEqual(["shown", "faint", "hidden"]);
    expect(overlayClass()).toBe("glove-overlay glove-overlay--bones-shown");
    fireEvent.change(skeleton(), { target: { value: "hidden" } });
    expect(overlayClass()).toBe("glove-overlay glove-overlay--bones-hidden");
    // The style takes the lines away; the fingertips are still there to pick and to compare with the hand.
    expect(screen.getAllByRole("button", { name: /fingertip$/ })).toHaveLength(10);
    expect(fireEvent.keyDown(window, { key: "h" })).toBe(false);
    expect(skeleton().value).toBe("shown");
    fireEvent.keyDown(window, { key: "H", shiftKey: true });
    expect(skeleton().value).toBe("faint");
    expect(overlayClass()).toBe("glove-overlay glove-overlay--bones-faint");
    fireEvent.keyDown(window, { key: "h" });
    expect(skeleton().value).toBe("hidden");
  });

  it("hands the focus to the picture once a choice is made, so the keys are the labelling's again", async () => {
    renderLabeler();
    await findTip("Left index");
    skeleton().focus();
    // While the list has the focus its keys are its own: the arrows change its choice.
    fireEvent.keyDown(skeleton(), { key: "3" });
    expect(pickedNow()).toEqual([]);
    fireEvent.change(skeleton(), { target: { value: "faint" } });
    expect(document.activeElement).toBe(picture());
    fireEvent.keyDown(document.activeElement as Element, { key: "3" });
    expect(pickedNow()).toEqual(["Pick left middle"]);
  });

  it("keeps the choice while a fingertip is placed and from frame to frame", async () => {
    renderLabeler();
    await findTip("Left index");
    fireEvent.keyDown(window, { key: "h" });
    fireEvent.keyDown(window, { key: "2" });
    expect(overlayClass()).toBe("glove-overlay glove-overlay--bones-faint glove-overlay--placing");
    fireEvent.click(button("Next"));
    await findTip("Left index");
    expect(skeleton().value).toBe("faint");
  });
});

describe("moving between frames", () => {
  it("moves with Previous and Next, says which frame is shown, and holds the buttons at either end", async () => {
    const { backend } = renderLabeler({ session: { ...GLOVE_SESSION_FIXTURE, samples: 3 } });
    await findTip("Left index");
    expect(screen.getByText("Frame 1 of 3")).toBeTruthy();
    expect([held(button("Previous")), held(button("Next"))]).toEqual([true, false]);
    fireEvent.click(button("Previous"));
    expect(screen.getByText("Frame 1 of 3")).toBeTruthy();
    fireEvent.click(button("Next"));
    fireEvent.click(button("Next"));
    expect(screen.getByText("Frame 3 of 3")).toBeTruthy();
    expect([held(button("Previous")), held(button("Next"))]).toEqual([false, true]);
    // Held, not disabled: the button that got the operator here keeps focus.
    expect(button("Next").disabled).toBe(false);
    fireEvent.click(button("Next"));
    expect(screen.getByText("Frame 3 of 3")).toBeTruthy();
    await waitFor(() => expect(frameSrc()).toBe("blob:frame-2"));
    expect(backend.sample.mock.calls.map((call) => call[1])).toEqual([0, 1, 2]);
    expect(backend.frame.mock.calls.map((call) => call[1])).toEqual([0, 1, 2]);
    fireEvent.click(button("Previous"));
    expect(screen.getByText("Frame 2 of 3")).toBeTruthy();
  });

  it("says frame 3 of 40 on the third of forty frames", async () => {
    renderLabeler();
    fireEvent.click(button("Next"));
    fireEvent.click(button("Next"));
    expect(screen.getByText("Frame 3 of 40")).toBeTruthy();
    expect((await screen.findByRole("img")).getAttribute("alt")).toBe("Frame 3 as recorded");
  });

  it("moves with the left and right arrow keys, but not with a modifier or while typing in a field", async () => {
    renderLabeler();
    await findTip("Left index");
    fireEvent.keyDown(window, { key: "ArrowRight" });
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(screen.getByText("Frame 3 of 40")).toBeTruthy();
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    expect(screen.getByText("Frame 2 of 40")).toBeTruthy();
    fireEvent.keyDown(window, { key: "ArrowRight", altKey: true });
    fireEvent.keyDown(window, { key: "ArrowRight", metaKey: true });
    fireEvent.keyDown(window, { key: "ArrowRight", ctrlKey: true });
    fireEvent.keyDown(window, { key: "ArrowRight", shiftKey: true });
    fireEvent.keyDown(window, { key: "a" });
    expect(screen.getByText("Frame 2 of 40")).toBeTruthy();
    const field = document.createElement("input");
    document.body.append(field);
    fireEvent.keyDown(field, { key: "ArrowRight" });
    expect(screen.getByText("Frame 2 of 40")).toBeTruthy();
    field.remove();
    // The axes toggle is a field nobody types in: the arrows still change frame from it.
    fireEvent.keyDown(screen.getByRole("checkbox", { name: "Show axes" }), { key: "ArrowRight" });
    expect(screen.getByText("Frame 3 of 40")).toBeTruthy();
  });

  it("keeps the clicks of every frame, shows only the current frame's, and counts the frames that carry any", async () => {
    const { lists } = renderLabeler();
    await findTip("Left index");
    expect(screen.getByText("No frame has clicks yet")).toBeTruthy();
    placeTip("Left index", 180, 190);
    placeTip("Left thumb", 150, 190);
    expect(screen.getByText("1 frame with clicks")).toBeTruthy();
    fireEvent.click(button("Next"));
    await findTip("Left index");
    expect(overlay().querySelectorAll(".glove-click")).toHaveLength(0);
    placeTip("Right index", 420, 190);
    expect(lists[lists.length - 1]).toEqual([click(0, "left", 1, 180, 190), click(0, "left", 0, 150, 190), click(1, "right", 1, 420, 190)]);
    expect(screen.getByText("2 frames with clicks")).toBeTruthy();
    fireEvent.click(button("Previous"));
    await findTip("Left index");
    expect(overlay().querySelectorAll(".glove-click")).toHaveLength(2);
  });

  it("lets go of a selection when the frame changes", async () => {
    const { lists, escapeHeld } = renderLabeler();
    await findTip("Left index");
    fireEvent.click(tip("Left index"));
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(instruction()).toMatch(/^Pick a fingertip with its button or number key/);
    expect(escapeHeld).toHaveBeenLastCalledWith(false);
    await findTip("Left index");
    clickPicture(100, 100);
    expect(lists).toEqual([]);
  });

  it("moves focus from a marker to the picture when its frame is left, so focus stays in the dialog", async () => {
    renderLabeler();
    const marker = await findTip("Left index");
    marker.focus();
    expect(document.activeElement).toBe(marker);
    fireEvent.keyDown(marker, { key: "ArrowRight" });
    expect(document.activeElement).toBe(document.querySelector(".glove-picture"));
    // Focus on a control that stays is left where it is.
    button("Next").focus();
    fireEvent.click(button("Next"));
    expect(document.activeElement).toBe(button("Next"));
  });

  it("shows the newer frame's picture and hands when an older frame's answers arrive late", async () => {
    const backend = fakeGloveBackend();
    const samples = deferred<GloveSample>(backend.sample);
    const frames = deferred<Blob>(backend.frame);
    renderLabeler({ backend });
    fireEvent.click(button("Next"));
    expect(samples.map((pending) => pending.index)).toEqual([0, 1]);
    expect(frames.map((pending) => pending.index)).toEqual([0, 1]);
    // The second frame's hands are 100 px across from the first's, so the two can be told apart.
    await act(async () => {
      samples[1].resolve(sampleFixture(1, 100));
      frames[1].resolve(frameBlob(1));
    });
    await act(async () => {
      samples[0].resolve(sampleFixture(0));
      frames[0].resolve(frameBlob(0));
    });
    expect(screen.getByText("Frame 2 of 40")).toBeTruthy();
    expect(frameSrc()).toBe("blob:frame-1");
    expect(tip("Left thumb").getAttribute("transform")).toBe("translate(240 180)");
  });

  it("shows nothing of the frame that was left while the new frame's answers are on their way", async () => {
    const backend = fakeGloveBackend();
    renderLabeler({ backend });
    await findTip("Left index");
    await screen.findByRole("img");
    deferred<GloveSample>(backend.sample);
    deferred<Blob>(backend.frame);
    fireEvent.click(button("Next"));
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.queryAllByRole("button", { name: /fingertip$/ })).toEqual([]);
    expect(screen.getByText("Loading the frame…")).toBeTruthy();
  });

  it("takes no failure from a frame that was left", async () => {
    const backend = fakeGloveBackend();
    const samples = deferred<GloveSample>(backend.sample);
    const frames = deferred<Blob>(backend.frame);
    renderLabeler({ backend });
    fireEvent.click(button("Next"));
    await act(async () => {
      samples[0].reject(new SettingsHttpError("no such sample", 404));
      frames[0].reject(new SettingsHttpError("no such sample", 404));
    });
    expect(screen.queryByRole("alert")).toBeNull();
    await act(async () => {
      samples[1].resolve(sampleFixture(1));
      frames[1].resolve(frameBlob(1));
    });
    expect(frameSrc()).toBe("blob:frame-1");
  });

  it("revokes a frame's object URL when another frame replaces it and when the surface goes away", async () => {
    const { unmount } = renderLabeler();
    await waitFor(() => expect(frameSrc()).toBe("blob:frame-0"));
    expect(revoked).toEqual([]);
    fireEvent.click(button("Next"));
    expect(revoked).toEqual(["blob:frame-0"]);
    await waitFor(() => expect(frameSrc()).toBe("blob:frame-1"));
    unmount();
    expect(revoked).toEqual(["blob:frame-0", "blob:frame-1"]);
  });

  it("shows a frame as loading, not its revoked picture, when the operator comes back before another picture arrived", async () => {
    const backend = fakeGloveBackend();
    renderLabeler({ backend });
    await waitFor(() => expect(frameSrc()).toBe("blob:frame-0"));
    const frames = deferred<Blob>(backend.frame);
    fireEvent.keyDown(window, { key: "ArrowRight" });
    fireEvent.keyDown(window, { key: "ArrowLeft" });
    // The first frame's URL was revoked when the frame was left: an image on it would be a broken one.
    expect(revoked).toEqual(["blob:frame-0"]);
    expect(screen.getByText("Frame 1 of 40")).toBeTruthy();
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.getByText("Loading the frame…")).toBeTruthy();
    expect(frames.map((pending) => pending.index)).toEqual([1, 0]);
    await act(async () => frames[1].resolve(frameBlob(0)));
    expect(screen.queryByText("Loading the frame…")).toBeNull();
    expect(screen.getByRole("img", { name: "Frame 1 as recorded" })).toBeTruthy();
  });

  it("shows no picture of a frame that was left and cannot be read when the operator comes back", async () => {
    const backend = fakeGloveBackend();
    renderLabeler({ backend });
    await waitFor(() => expect(frameSrc()).toBe("blob:frame-0"));
    backend.frame.mockRejectedValue(new SettingsHttpError("the backend did not answer in time"));
    fireEvent.click(button("Next"));
    expect(await screen.findByText("The frame is unavailable: the backend did not answer in time")).toBeTruthy();
    fireEvent.click(button("Previous"));
    expect(screen.queryByRole("alert")).toBeNull();
    expect(await screen.findByText("The frame is unavailable: the backend did not answer in time")).toBeTruthy();
    expect(screen.getByText("Frame 1 of 40")).toBeTruthy();
    expect(screen.queryByRole("img")).toBeNull();
  });

  it("makes no object URL for a frame that arrives after the surface went away", async () => {
    const backend = fakeGloveBackend();
    const frames = deferred<Blob>(backend.frame);
    const { unmount } = renderLabeler({ backend });
    unmount();
    await act(async () => frames[0].resolve(frameBlob(0)));
    expect(URL.createObjectURL).not.toHaveBeenCalled();
  });
});

describe("fitting", () => {
  const FROM_NOMINAL = "Starts from how a controller is usually worn.";
  const NOT_STARTED_FROM = "The offsets installed on this station could not be started from.";
  /** What the Fit card says of where the fit starts: the one line under its title. */
  const startSaid = () => Array.from(screen.getByRole("region", { name: "Fit" }).querySelectorAll(":scope > p")).map((note) => note.textContent);

  it("says where the fit starts from, in the one line under the card's title", async () => {
    const { unmount } = renderLabeler();
    expect(startSaid()).toEqual([FROM_NOMINAL]);
    // Nothing on the surface says the fit starts from zero, or that the hand is drawn from what the take shows.
    expect(document.querySelector(".glove-labeler")?.textContent).not.toMatch(/starts from zero|take suggests/);
    unmount();
    renderLabeler({ session: GLOVE_SESSION_FROM_INSTALLED, offsetsInstalled: true });
    expect(startSaid()).toEqual(["Starts from the offsets installed on this station."]);
  });

  it("leaves the session's warning as the one statement when offsets are installed and the fit does not start from them", async () => {
    // Offsets made with another tracking source: installed, and not started from. The band above says why.
    renderLabeler({ session: { ...GLOVE_SESSION_FIXTURE, warnings: [UNTRUSTED_OFFSETS_WARNING] }, offsetsInstalled: true });
    expect(within(screen.getByRole("group", { name: "Before you click" })).getByRole("note").textContent).toBe(UNTRUSTED_OFFSETS_WARNING);
    expect(startSaid()).toEqual([FROM_NOMINAL]);
    // Said once on the whole surface: the page adds no sentence of its own on why the fit does not start from them.
    expect(document.querySelector(".glove-labeler")?.textContent?.match(/does not start from|could not be started from/g)).toHaveLength(1);
    // Nor does any sentence still speak of a start from zero, or of a start read off the take.
    expect(document.querySelector(".glove-labeler")?.textContent).not.toMatch(/starts from zero|take suggests/);
  });

  it("says only that installed offsets could not be started from when the session gives no reason", async () => {
    // As with a file that is there and cannot be read: the session warns of nothing.
    renderLabeler({ offsetsInstalled: true });
    expect(startSaid()).toEqual([NOT_STARTED_FROM]);
  });

  it("no longer says that installed offsets could not be started from once this fit's own were installed", async () => {
    const sound = { ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 0.04, clicks: 9, frames: 3 }, right: { rms_px: 0.04, clicks: 15, frames: 3 } }, install: { allowed: true, reason: null } };
    renderLabeler({ session: sound, clicks: THREE_LEFT, offsetsInstalled: true });
    await findTip("Left index");
    expect(startSaid()).toEqual([NOT_STARTED_FROM]);
    fireEvent.click(button("Install"));
    await screen.findByText("✓ wrist_calibration_offsets.json was installed.");
    expect(startSaid()).toEqual([FROM_NOMINAL]);
    // A later fit changes the offsets as they stand; the station still has the ones installed before it.
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(screen.queryByText("✓ wrist_calibration_offsets.json was installed.")).toBeNull());
    expect(startSaid()).toEqual([FROM_NOMINAL]);
    cleanup();
    // A session whose offsets were installed before the tool was opened again starts the same way.
    renderLabeler({ session: { ...sound, installed: true }, offsetsInstalled: true });
    expect(startSaid()).toEqual([FROM_NOMINAL]);
  });

  it("keeps the right side lean: one line under Fit, none under Install, and no paragraph on the turns", async () => {
    renderLabeler();
    await findTip("Left index");
    const side = document.querySelector(".glove-labeler-side") as HTMLElement;
    expect(Array.from(side.querySelectorAll("p")).map((line) => line.textContent)).toEqual([FROM_NOMINAL]);
    // What Install writes is said on the button, and in the guide.
    expect(button("Install").title).toBe("Writes wrist_calibration_offsets.json for this station and archives the file it replaces.");
    expect(side.textContent).not.toMatch(/Works out|quarter turn|Writes |Place at least/);
  });

  it("holds Fit until one hand has three clicks, counting clicks on every frame", async () => {
    const { backend } = renderLabeler({ clicks: [click(0, "left", 0, 150, 190), click(5, "left", 1, 180, 190), click(0, "right", 0, 390, 190), click(2, "right", 1, 420, 190)] });
    await findTip("Left index");
    expect(held(button("Fit"))).toBe(true);
    // Each hand says for itself what it still needs before it can be fitted.
    expect(handRows()).toEqual([
      ["Left hand", "Not fitted yet", "Click at least three of this hand's fingertips, then press Fit."],
      ["Right hand", "Not fitted yet", "Click at least three of this hand's fingertips, then press Fit."],
    ]);
    expect(handDetails()).toEqual([
      ["2 clicks placed", "not fitted yet"],
      ["2 clicks placed", "not fitted yet"],
    ]);
    fireEvent.click(button("Fit"));
    expect(backend.fit).not.toHaveBeenCalled();
    placeTip("Left middle", 210, 190);
    expect(held(button("Fit"))).toBe(false);
    expect(handRows()[0]).toEqual(["Left hand", "Not fitted yet", "Press Fit."]);
    expect(handDetails()[0]).toEqual(["3 clicks placed", "not fitted yet"]);
  });

  it("shows the backend's grade as each hand's state, and its sentence under a fit that is not good yet", async () => {
    const POOR = "Check for a click on the wrong fingertip, and that the controller axes follow the controllers.";
    const graded = { ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 118.8, clicks: 12, frames: 4, grade: "review", review: POOR }, right: { rms_px: 4.3, clicks: 9, frames: 3, grade: "pass", review: null } } } as GloveSession;
    renderLabeler({ session: graded });
    await findTip("Left index");
    expect(handRows()).toEqual([
      ["Left hand", "Needs more", POOR],
      ["Right hand", "Good"],
    ]);
    // The error, the counts and the offset the fit left the hand with are behind Details.
    expect(handDetails()).toEqual([
      ["0 clicks placed", "RMS 118.8 px over 12 clicks on 4 frames", NO_OFFSET_WORDS],
      ["0 clicks placed", "RMS 4.3 px over 9 clicks on 3 frames", NO_OFFSET_WORDS],
    ]);
    // The word is text; the class only colours it.
    expect(screen.getByText("Needs more").className).toBe("glove-grade glove-grade--review");
    expect(screen.getByText("Good").className).toBe("glove-grade glove-grade--pass");
    expect(screen.getByText(POOR).className).toBe("settings-note glove-todo tone-warning");
  });

  it("holds on each hand's face its state, the one figure and at most one sentence, and behind Details the rest", async () => {
    const TURNED = "Click this hand on frames where it is turned differently.";
    const fitted = { ...GLOVE_SESSION_FIXTURE, turnable: ["right"], install_within_fingertip_mm: 8, fits: { left: { rms_px: 1.9, clicks: 5, frames: 1, fingertip_sigma_mm: 48.2, grade: "review", review: TURNED }, right: null } } as GloveSession;
    const { unmount } = renderLabeler({ session: fitted, clicks: [click(0, "left", 0, 150, 190)] });
    await findTip("Left index");
    const [left, right] = handItems();
    // Needs more: the name, the state, the figure with what an install needs, one sentence. No count, error or offset.
    expect(handRows()[0]).toEqual(["Left hand", "Needs more", "Fingertips held to ±48 mm (needs 8 mm or less)", TURNED]);
    expect(left.querySelector(".glove-hand-face")?.textContent).not.toMatch(/RMS|px|click|frame |Offset|°/);
    // Not fitted: the name, the state and what to do; no figure, since no fit gave one.
    expect(handRows()[1]).toEqual(["Right hand", "Not fitted yet", "Click at least three of this hand's fingertips, then press Fit."]);
    // The details are closed until asked for, and hold the count, the error and the fitted offset.
    for (const row of [left, right]) expect((row.querySelector("details") as HTMLDetailsElement).open).toBe(false);
    expect(handDetails()).toEqual([
      ["1 click placed", "RMS 1.9 px over 5 clicks on 1 frame", NO_OFFSET_WORDS],
      ["0 clicks placed", "not fitted yet"],
    ]);
    expect(Array.from(document.querySelectorAll(".glove-hands summary")).map((summary) => [summary.textContent, summary.getAttribute("aria-label")])).toEqual([
      ["Details", "Left hand details"],
      ["Details", "Right hand details"],
    ]);
    // Only the hand that may still be turned has its two buttons, in its own block.
    expect(Array.from(document.querySelectorAll(".glove-hands button")).map((control) => control.getAttribute("aria-label"))).toEqual(["Roll the right hand", "Swing the right hand"]);
    expect(right.contains(button("Roll the right hand"))).toBe(true);
    unmount();
    // Good: the name, the state and the figure, and no sentence.
    renderLabeler({ session: { ...fitted, fits: { left: { rms_px: 2.3, clicks: 25, frames: 5, fingertip_sigma_mm: 3.14, grade: "pass", review: null }, right: null } } as GloveSession });
    await findTip("Left index");
    expect(handRows()[0]).toEqual(["Left hand", "Good", "Fingertips held to ±3.1 mm (needs 8 mm or less)"]);
  });

  it("shows on the face the figure of the requirement that holds a hand whose fingertips are held well enough", async () => {
    const needs = { frames: 5, clicks: 8, view_turn_deg: 15, fingertip_sigma_mm: 3, held_out_px: 12.8 };
    const NEEDS_TURN = "Click this hand on frames where it is turned differently.";
    // Five neighboring frames: the fingertip figure is at what a pass needs, and the frames hold the hand.
    const left = { rms_px: 3.9, clicks: 25, frames: 5, fingertip_sigma_mm: 3.0, view_turn_deg: 14.7, held_out_px: 4.61, grade: "review", review: NEEDS_TURN, held_by: "view_turn_deg" };
    const right = { ...left, fingertip_sigma_mm: 3.4, held_by: "fingertip_sigma_mm", review: "Hold it." };
    renderLabeler({ session: { ...GLOVE_SESSION_FIXTURE, install_within_fingertip_mm: 3, pass_needs: needs, fits: { left, right } } as GloveSession });
    await findTip("Left index");
    expect(handRows()[0]).toEqual(["Left hand", "Needs more", "Frames turned 14.7° apart (needs 15° or more)", NEEDS_TURN]);
    // A hand its fingertip figure holds shows that figure, as before.
    expect(handRows()[1]).toEqual(["Right hand", "Needs more", "Fingertips held to ±3.4 mm (needs 3 mm or less)", "Hold it."]);
  });

  it("shows behind Details what a pass is held to besides the fingertip figure, each beside what it needs", async () => {
    const needs = { frames: 5, clicks: 8, view_turn_deg: 15, fingertip_sigma_mm: 3, held_out_px: 12.8 };
    const NEEDS_TURN = "Click this hand on frames where it is turned differently.";
    const left = { rms_px: 3.9, clicks: 25, frames: 5, fingertip_sigma_mm: 2.6, view_turn_deg: 4.2, view_distance_ratio: 1.04, held_out_px: 4.61, held_out_frame: 2, grade: "review", review: NEEDS_TURN };
    renderLabeler({ session: { ...GLOVE_SESSION_FIXTURE, install_within_fingertip_mm: 3, pass_needs: needs, fits: { left, right: null } } as GloveSession });
    await findTip("Left index");
    // The face names the first thing the fit still needs; the figure it is about is in the details.
    expect(handRows()[0]).toEqual(["Left hand", "Needs more", "Fingertips held to ±2.6 mm (needs 3 mm or less)", NEEDS_TURN]);
    expect(handDetails()[0]).toEqual([
      "0 clicks placed",
      "RMS 3.9 px over 25 clicks on 5 frames",
      "Views: turned 4° apart (needs 15° or more); farthest 1.0 times as far as nearest",
      "Frames left out: predicted to 4.6 px (needs 12.8 px or less)",
      NO_OFFSET_WORDS,
    ]);
  });

  it("asks nothing for a hand left at its installed offset", async () => {
    renderLabeler({ session: GLOVE_SESSION_FROM_INSTALLED, offsetsInstalled: true, clicks: THREE_LEFT });
    await findTip("Left index");
    expect(handRows()).toEqual([
      ["Left hand", "As installed"],
      ["Right hand", "As installed"],
    ]);
  });

  it("judges no fit itself: one the backend did not grade is only said to be fitted, however large its error", async () => {
    const ungraded = { ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 118.8, clicks: 12 }, right: { rms_px: 4.3, clicks: 9, grade: "excellent" } } } as unknown as GloveSession;
    renderLabeler({ session: ungraded });
    await findTip("Left index");
    // A word this page does not know is not shown as one it does.
    expect(handRows()).toEqual([
      ["Left hand", "Fitted"],
      ["Right hand", "Fitted"],
    ]);
    expect(handDetails()[0]).toEqual(["0 clicks placed", "RMS 118.8 px over 12 clicks", NO_OFFSET_WORDS]);
    expect(screen.getByText("Fitted", { selector: ".glove-hand--left *" }).className).toBe("glove-grade glove-grade--ungraded");
  });

  it("shows a fit that is not good yet without a sentence when the backend gives none", async () => {
    const terse = { ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 9.9, clicks: 12, grade: "review" }, right: null } } as GloveSession;
    renderLabeler({ session: terse });
    await findTip("Left index");
    expect(handRows()[0]).toEqual(["Left hand", "Needs more"]);
  });

  it("shows how firmly each fit's clicks hold the fingertips, with what an install needs, and the figure falls with the next fit", async () => {
    const LOOSE = "Click this hand on frames where it is held differently (turned, tilted, nearer, farther).";
    const fitted = (left: object, right: object | null) => ({ ...GLOVE_SESSION_FIXTURE, install_within_fingertip_mm: 8, fits: { left, right } }) as GloveSession;
    const first = fitted({ rms_px: 2.1, clicks: 15, frames: 3, fingertip_sigma_mm: 14.2, grade: "review", review: LOOSE }, { rms_px: 1.9, clicks: 5, frames: 1, fingertip_sigma_mm: 1000, grade: "review" });
    const backend = fakeGloveBackend({ session: first });
    backend.fit.mockResolvedValue(fitted({ rms_px: 2.3, clicks: 25, frames: 5, fingertip_sigma_mm: 3.14, grade: "pass", review: null }, null));
    renderLabeler({ backend, session: first, clicks: THREE_LEFT });
    await findTip("Left index");
    // The figure and the bar it is held to, then what to do about it.
    expect(handRows()[0]).toEqual(["Left hand", "Needs more", "Fingertips held to ±14 mm (needs 8 mm or less)", LOOSE]);
    // Clicks that leave a direction free have no figure worth reading.
    expect(handRows()[1]).toEqual(["Right hand", "Needs more", "Fingertips not held by these clicks (needs 8 mm or less)"]);
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(handRows()[0]).toEqual(["Left hand", "Good", "Fingertips held to ±3.1 mm (needs 8 mm or less)"]));
    expect(handDetails()[0]).toEqual(["3 clicks placed", "RMS 2.3 px over 25 clicks on 5 frames", NO_OFFSET_WORDS]);
  });

  it("says how firmly the fingertips are held without a bar when the backend names none, and nothing when it gives no figure", async () => {
    const session = { ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 2.1, clicks: 15, frames: 3, fingertip_sigma_mm: 9.96 }, right: { rms_px: 2.1, clicks: 15, frames: 3, fingertip_sigma_mm: "loose" } } } as unknown as GloveSession;
    renderLabeler({ session });
    await findTip("Left index");
    expect(handRows()[0]).toEqual(["Left hand", "Fitted", "Fingertips held to ±10.0 mm"]);
    expect(handRows()[1]).toEqual(["Right hand", "Fitted"]);
  });

  it("sends every click, shows each fitted hand's RMS, the clicks and frames it rests on and its offset, and reads the frame's hands again with the new offsets", async () => {
    const all = [...THREE_LEFT, click(7, "right", 2, 450, 170)];
    const { backend, changes } = renderLabeler({ clicks: all });
    await findTip("Left index");
    expect(backend.sample).toHaveBeenCalledTimes(1);
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(handDetails()[0]).toEqual(["3 clicks placed", "RMS 4.3 px over 3 clicks on 1 frame", FITTED_OFFSET_WORDS]));
    expect(handDetails()[1]).toEqual(["1 click placed", "not fitted yet"]);
    expect(backend.fit).toHaveBeenCalledTimes(1);
    // With the id of the session the clicks were placed on, so one built since would refuse them.
    expect(backend.fit).toHaveBeenCalledWith("tok", all, GLOVE_SESSION_ID);
    expect(changes).toHaveLength(1);
    expect(changes[0].change).toEqual({ kind: "fit", clicks: all });
    // The overlay is not kept across the fit: the same frame is read again, and the hands move.
    await waitFor(() => expect(tip("Left thumb").getAttribute("transform")).toBe(`translate(${140 + FIT_SHIFT_PX} 180)`));
    expect(backend.sample.mock.calls.map((call) => call[1])).toEqual([0, 0]);
    // The picture itself does not depend on the offsets, so it is not fetched again.
    expect(backend.frame).toHaveBeenCalledTimes(1);
  });

  it("reads the hands of the frame on screen when the fit lands after the operator moved on", async () => {
    const backend = fakeGloveBackend();
    let finish: (session: GloveSession) => void = () => undefined;
    backend.fit.mockImplementation(() => new Promise<GloveSession>((resolve) => (finish = resolve)));
    renderLabeler({ backend, clicks: THREE_LEFT });
    await findTip("Left index");
    fireEvent.click(button("Fit"));
    fireEvent.click(button("Next"));
    await findTip("Left index");
    await act(async () => finish({ ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 2, clicks: 3 }, right: null } }));
    expect(backend.sample.mock.calls.map((call) => call[1])).toEqual([0, 1, 1]);
  });

  it("drops hands computed before a fit that answer after it", async () => {
    const backend = fakeGloveBackend();
    const samples = deferred<GloveSample>(backend.sample);
    renderLabeler({ backend, clicks: THREE_LEFT });
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(samples).toHaveLength(2));
    await act(async () => samples[1].resolve(sampleFixture(0, FIT_SHIFT_PX)));
    await act(async () => samples[0].resolve(sampleFixture(0)));
    expect(tip("Left thumb").getAttribute("transform")).toBe(`translate(${140 + FIT_SHIFT_PX} 180)`);
  });

  it("keeps Fit focusable and busy while the fit is on its way, and sends it once", async () => {
    const backend = fakeGloveBackend();
    let finish: (session: GloveSession) => void = () => undefined;
    backend.fit.mockImplementation(() => new Promise<GloveSession>((resolve) => (finish = resolve)));
    renderLabeler({ backend, clicks: THREE_LEFT });
    await findTip("Left index");
    const fit = button("Fit");
    fit.focus();
    fireEvent.click(fit);
    expect(fit.textContent).toBe("Fitting…");
    // A disabled button gives up keyboard focus, which would leave the operator outside the dialog.
    expect([fit.disabled, fit.getAttribute("aria-busy"), held(fit)]).toEqual([false, "true", true]);
    expect(document.activeElement).toBe(fit);
    fireEvent.click(fit);
    expect(backend.fit).toHaveBeenCalledTimes(1);
    // The session's other changes wait for this one.
    expect([held(button("Reset")), held(button("Install"))]).toEqual([true, true]);
    fireEvent.click(button("Reset"));
    expect(screen.queryByRole("group", { name: "Reset the fit?" })).toBeNull();
    await act(async () => finish({ ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 2, clicks: 3 }, right: null }, install: { allowed: true, reason: null } }));
    expect(fit.textContent).toBe("Fit");
    expect([fit.getAttribute("aria-busy"), held(fit)]).toEqual(["false", false]);
    expect(document.activeElement).toBe(fit);
  });

  it("shows the backend's reason when the fit is refused, and keeps the clicks", async () => {
    const backend = fakeGloveBackend();
    backend.fit.mockRejectedValueOnce(new SettingsHttpError("the fit did not converge; place more clicks", 409));
    const { lists, changes } = renderLabeler({ backend, clicks: THREE_LEFT });
    await findTip("Left index");
    fireEvent.click(button("Fit"));
    expect(await screen.findByText("Not fitted: the fit did not converge; place more clicks")).toBeTruthy();
    expect(changes).toEqual([]);
    expect(lists).toEqual([]);
    expect(backend.sample).toHaveBeenCalledTimes(1);
    expect(handRows()[0]).toEqual(["Left hand", "Not fitted yet", "Press Fit."]);
  });
});

describe("whether a fit rests on enough to be installed", () => {
  /** What the backend holds an install back with while a fit rests on too few clicks or frames. */
  const LOOSE = "Label the left hand in more frames before installing: at least 8 clicks over 3 frames";

  it("is the backend's to say: its reason stands beside a held Install, and the page keeps no count of its own", async () => {
    // Three frames and nine clicks satisfy the backend; the page has no other number to hold against them.
    const sound = { ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 0.04, clicks: 9, frames: 3 }, right: { rms_px: 0.04, clicks: 15, frames: 3 } }, install: { allowed: true, reason: null } };
    const { unmount } = renderLabeler({ session: sound });
    await findTip("Left index");
    expect(handDetails()).toEqual([
      ["0 clicks placed", "RMS 0.0 px over 9 clicks on 3 frames", NO_OFFSET_WORDS],
      ["0 clicks placed", "RMS 0.0 px over 15 clicks on 3 frames", NO_OFFSET_WORDS],
    ]);
    expect(held(button("Install"))).toBe(false);
    expect(screen.queryByText(/before trusting/)).toBeNull();
    unmount();
    // A fit on one frame is the backend's to refuse, in its words.
    const loose = { ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 0.0, clicks: 3, frames: 1 }, right: { rms_px: 0.04, clicks: 15, frames: 3 } }, install: { allowed: false, reason: LOOSE } };
    const { backend } = renderLabeler({ session: loose });
    await findTip("Left index");
    // What the fit rests on is shown as the backend counted it, beside the backend's word on whether that is enough.
    expect(handDetails()[0]).toEqual(["0 clicks placed", "RMS 0.0 px over 3 clicks on 1 frame", NO_OFFSET_WORDS]);
    expect([held(button("Install")), screen.getByText(LOOSE).className]).toEqual([true, "settings-note tone-warning"]);
    fireEvent.click(button("Install"));
    expect(backend.install).not.toHaveBeenCalled();
  });

  it("shows a fit without the frames it rests on, or without its offset, when the backend sends neither", async () => {
    const { offsets: _offsets, ...unplaced } = GLOVE_SESSION_FIXTURE;
    renderLabeler({ session: { ...unplaced, fits: { left: { rms_px: 4.3, clicks: 9 }, right: null } } as GloveSession });
    await findTip("Left index");
    expect(handDetails()).toEqual([
      ["0 clicks placed", "RMS 4.3 px over 9 clicks"],
      ["0 clicks placed", "not fitted yet"],
    ]);
  });

  it("shows no offset for a hand that was not fitted: the offset is shown with the fit that made it", async () => {
    renderLabeler({ session: { ...GLOVE_SESSION_FROM_INSTALLED, offsets: { left: { rot_deg: [3, 2, 1], trans_m: [0.01, 0.02, 0.03] }, right: { rot_deg: [0, 0, 0], trans_m: [0, 0, 0] } } } });
    await findTip("Left index");
    expect(handDetails()[0]).toEqual(["0 clicks placed", "not fitted yet"]);
  });

  it("says nothing of frames while clicks are placed, on however few frames: the fit's reply says what it rests on", async () => {
    /** One click of the left thumb on each of the first `frames` frames. */
    const onFrames = (frames: number) => Array.from({ length: frames }, (_unused, sample) => click(sample, "left", 0, 150, 190));
    for (const frames of [1, 5, 6]) {
      const { unmount } = renderLabeler({ clicks: onFrames(frames) });
      expect(handDetails()[0]).toEqual([`${frames} click${frames === 1 ? "" : "s"} placed`, "not fitted yet"]);
      unmount();
    }
  });
});

describe("the clicks a fit covered", () => {
  const right = [click(0, "right", 0, 390, 190), click(1, "right", 1, 420, 190)];
  const fittedLeft = { ...GLOVE_SESSION_FIXTURE, fits: { left: { rms_px: 4.26, clicks: 3 }, right: null } };

  it("are those of each hand that had three clicks in the request and has a fit in the reply", () => {
    expect(clicksFitted([...THREE_LEFT, ...right], fittedLeft)).toEqual(THREE_LEFT);
    // The very objects that were sent, so the dialog can tell them from clicks placed since.
    expect(clicksFitted([...THREE_LEFT, ...right], fittedLeft)[0]).toBe(THREE_LEFT[0]);
    const both = { ...fittedLeft, fits: { ...fittedLeft.fits, right: { rms_px: 2, clicks: 3 } } };
    expect(clicksFitted([...THREE_LEFT, ...right, click(2, "right", 2, 450, 190)], both)).toHaveLength(6);
  });

  it("leave out a hand below three clicks even when the reply still carries its earlier fit", () => {
    const both = { ...fittedLeft, fits: { ...fittedLeft.fits, right: { rms_px: 2, clicks: 5 } } };
    expect(clicksFitted([...THREE_LEFT, ...right], both)).toEqual(THREE_LEFT);
  });

  it("leave out a hand the reply holds no fit for", () => {
    expect(clicksFitted(THREE_LEFT, GLOVE_SESSION_FIXTURE)).toEqual([]);
    expect(clicksFitted(THREE_LEFT, { ...GLOVE_SESSION_FIXTURE, fits: {} as GloveSession["fits"] })).toEqual([]);
  });
});

describe("turning a hand that is drawn the wrong way round", () => {
  /** The groups of turn buttons, one in the block of each hand that may still be turned. */
  const turns = () => screen.queryAllByRole("group", { name: /^Turn the drawn (left|right) hand$/ });
  const turnButtons = () => turns().flatMap((group) => within(group).getAllByRole("button").map((control) => control.getAttribute("aria-label")));

  it("offers a roll and a swing for each hand the session says may still be turned, and says what they are for", async () => {
    renderLabeler();
    await findTip("Left index");
    expect(turnButtons()).toEqual(["Roll the left hand", "Swing the left hand", "Roll the right hand", "Swing the right hand"]);
    // No paragraph explains them on the page: each button's title does, and the guide.
    expect(turns().map((group) => [group.getAttribute("aria-label"), group.querySelector("p")])).toEqual([
      ["Turn the drawn left hand", null],
      ["Turn the drawn right hand", null],
    ]);
    expect(button("Roll the left hand").title).toBe("Turn the drawn left hand a quarter turn about its own length: the fingers keep pointing the same way and the palm faces another");
    expect(button("Swing the right hand").title).toBe("Turn the drawn right hand a quarter turn end over end: the fingers point another way");
  });

  it("offers none for a session that starts from installed offsets, or from a backend that turns no hand", async () => {
    const { unmount } = renderLabeler({ session: GLOVE_SESSION_FROM_INSTALLED, offsetsInstalled: true });
    await findTip("Left index");
    expect(turns()).toEqual([]);
    unmount();
    const { turnable: _turnable, ...silent } = GLOVE_SESSION_FIXTURE;
    renderLabeler({ session: silent });
    await findTip("Left index");
    expect(turns()).toEqual([]);
  });

  it("turns the hand, reads the frame's hands again and keeps every click", async () => {
    const { backend, lists, changes } = renderLabeler({ clicks: THREE_LEFT });
    await findTip("Left index");
    button("Swing the left hand").focus();
    fireEvent.click(button("Swing the left hand"));
    await waitFor(() => expect(tip("Left thumb").getAttribute("transform")).toBe(`translate(${140 + TURN_SHIFT_PX} 180)`));
    expect(backend.turn).toHaveBeenCalledWith("tok", "left", "swing", GLOVE_SESSION_ID);
    expect(changes).toHaveLength(1);
    expect(changes[0].change).toEqual({ kind: "turn" });
    expect(changes[0].session.offsets.left.rot_deg).toEqual([90, 0, 0]);
    // A click says where a fingertip is in the picture, whichever way the hand was drawn when it was placed.
    expect(lists).toEqual([]);
    expect(overlay().querySelectorAll(".glove-click")).toHaveLength(3);
    // The button that was used is still there and still holds the focus: the next quarter turn is one more press.
    expect(document.activeElement).toBe(button("Swing the left hand"));
  });

  it("no longer offers to turn a hand once a fit has placed it", async () => {
    renderLabeler({ clicks: THREE_LEFT });
    await findTip("Left index");
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(turnButtons()).toEqual(["Roll the right hand", "Swing the right hand"]));
  });

  it("keeps the buttons focusable and held while a turn is on its way, sends it once, and holds Fit meanwhile", async () => {
    const backend = fakeGloveBackend();
    let finish: (session: GloveSession) => void = () => undefined;
    backend.turn.mockImplementation(() => new Promise<GloveSession>((resolve) => (finish = resolve)));
    renderLabeler({ backend, clicks: THREE_LEFT });
    await findTip("Left index");
    const roll = button("Roll the left hand");
    roll.focus();
    fireEvent.click(roll);
    fireEvent.click(roll);
    fireEvent.click(button("Swing the right hand"));
    fireEvent.click(button("Fit"));
    expect(backend.turn).toHaveBeenCalledTimes(1);
    expect(backend.fit).not.toHaveBeenCalled();
    expect(roll.disabled).toBe(false);
    expect(held(roll)).toBe(true);
    expect(roll.getAttribute("aria-busy")).toBe("true");
    expect(document.activeElement).toBe(roll);
    await act(async () => finish(GLOVE_SESSION_FIXTURE));
    expect(held(button("Roll the left hand"))).toBe(false);
  });

  it("shows the backend's reason when a turn is refused, and passes a conflict on", async () => {
    const backend = fakeGloveBackend();
    backend.turn.mockRejectedValueOnce(new SettingsHttpError(NOT_TURNED_FITTED, 409));
    const { conflict, changes } = renderLabeler({ backend });
    await findTip("Left index");
    fireEvent.click(button("Roll the left hand"));
    expect(await screen.findByText(`Not turned: ${NOT_TURNED_FITTED}`)).toBeTruthy();
    expect(conflict).toHaveBeenCalledTimes(1);
    expect(changes).toEqual([]);
  });
});

describe("resetting", () => {
  const question = () => screen.queryByRole("group", { name: "Reset the fit?" });

  it("asks first, with focus on the answer that changes nothing, and resets nothing when that is chosen", async () => {
    const { backend, escapeHeld } = renderLabeler({ clicks: THREE_LEFT });
    await findTip("Left index");
    button("Reset").focus();
    fireEvent.click(button("Reset"));
    expect(question()?.textContent).toBe("Return to the starting offsets and clear every click?ResetKeep");
    expect(document.activeElement).toBe(button("Keep"));
    expect(escapeHeld).toHaveBeenLastCalledWith(true);
    fireEvent.click(button("Keep"));
    expect(question()).toBeNull();
    expect(document.activeElement).toBe(button("Reset"));
    expect(escapeHeld).toHaveBeenLastCalledWith(false);
    expect(backend.reset).not.toHaveBeenCalled();
  });

  it("takes the question away on Escape", async () => {
    const { backend } = renderLabeler();
    await findTip("Left index");
    fireEvent.click(button("Reset"));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).toBeNull();
    expect(backend.reset).not.toHaveBeenCalled();
  });

  it("returns to the starting offsets, clears every click and reads the frame's hands again", async () => {
    const { backend, lists, changes } = renderLabeler({ clicks: [...THREE_LEFT, click(3, "right", 0, 390, 190)] });
    await findTip("Left index");
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(tip("Left thumb").getAttribute("transform")).toBe(`translate(${140 + FIT_SHIFT_PX} 180)`));
    fireEvent.click(button("Reset"));
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Reset" }));
    await waitFor(() => expect(question()).toBeNull());
    expect(backend.reset).toHaveBeenCalledWith("tok", GLOVE_SESSION_ID);
    expect(lists[lists.length - 1]).toEqual([]);
    expect(changes[changes.length - 1].change).toEqual({ kind: "reset" });
    expect(handDetails()).toEqual([
      ["0 clicks placed", "not fitted yet"],
      ["0 clicks placed", "not fitted yet"],
    ]);
    await waitFor(() => expect(tip("Left thumb").getAttribute("transform")).toBe("translate(140 180)"));
    expect(backend.sample.mock.calls.map((call) => call[1])).toEqual([0, 0, 0]);
    expect(overlay().querySelectorAll(".glove-click")).toHaveLength(0);
    expect(document.activeElement).toBe(button("Reset"));
  });

  it("keeps the confirming button focusable and busy while the reset is on its way, and Escape does not take it back", async () => {
    const backend = fakeGloveBackend();
    let finish: (session: GloveSession) => void = () => undefined;
    backend.reset.mockImplementation(() => new Promise<GloveSession>((resolve) => (finish = resolve)));
    renderLabeler({ backend, clicks: THREE_LEFT });
    await findTip("Left index");
    fireEvent.click(button("Reset"));
    const confirm = within(question() as HTMLElement).getByRole("button", { name: "Reset" }) as HTMLButtonElement;
    confirm.focus();
    fireEvent.click(confirm);
    expect([confirm.textContent, confirm.disabled, confirm.getAttribute("aria-busy")]).toEqual(["Resetting…", false, "true"]);
    expect(document.activeElement).toBe(confirm);
    fireEvent.click(confirm);
    fireEvent.click(button("Keep"));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(question()).not.toBeNull();
    expect(backend.reset).toHaveBeenCalledTimes(1);
    expect(held(button("Fit"))).toBe(true);
    await act(async () => finish(GLOVE_SESSION_FIXTURE));
    expect(question()).toBeNull();
  });

  it("shows the backend's reason when the reset is refused, and keeps the clicks and the question", async () => {
    const backend = fakeGloveBackend();
    backend.reset.mockRejectedValueOnce(new SettingsHttpError("there is no labelling session", 404));
    const { lists } = renderLabeler({ backend, clicks: THREE_LEFT });
    await findTip("Left index");
    fireEvent.click(button("Reset"));
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Reset" }));
    expect(await screen.findByText("Not reset: there is no labelling session")).toBeTruthy();
    expect(lists).toEqual([]);
    expect(question()).not.toBeNull();
  });
});

describe("installing", () => {
  it("holds Install and says why while the session may not be installed", async () => {
    const { backend } = renderLabeler();
    await findTip("Left index");
    expect(held(button("Install"))).toBe(true);
    expect(screen.getByText("Fit the left hand first")).toBeTruthy();
    fireEvent.click(button("Install"));
    expect(backend.install).not.toHaveBeenCalled();
  });

  it("holds Install on a station with installed offsets until a hand is fitted, in the backend's sentence", async () => {
    const { backend } = renderLabeler({ session: GLOVE_SESSION_NOTHING_FITTED, offsetsInstalled: true });
    await findTip("Left index");
    expect(held(button("Install"))).toBe(true);
    expect(screen.getByText("Fit a hand first")).toBeTruthy();
    fireEvent.click(button("Install"));
    expect(backend.install).not.toHaveBeenCalled();
  });

  it("says in its own words that the offsets cannot be installed when the backend gives no reason", async () => {
    renderLabeler({ session: { ...GLOVE_SESSION_FIXTURE, install: { allowed: false, reason: null } } });
    expect(screen.getByText("These offsets cannot be installed yet")).toBeTruthy();
  });

  it("holds Install and says to fit first while a fitted hand holds clicks its fit did not use, though the backend allows the install", async () => {
    const { backend } = renderLabeler({ session: GLOVE_SESSION_FROM_INSTALLED, clicks: THREE_LEFT, fitOutdated: true });
    await findTip("Left index");
    expect(held(button("Install"))).toBe(true);
    expect(screen.getByText("A fitted hand has clicks its fit did not use. Press Fit to use them, or remove them, before installing.")).toBeTruthy();
    fireEvent.click(button("Install"));
    await act(async () => {});
    expect(backend.install).not.toHaveBeenCalled();
    expect(screen.queryByText(/was installed/)).toBeNull();
  });

  it("installs under the operator's name and says which file was installed", async () => {
    const { backend, changes } = renderLabeler({ session: GLOVE_SESSION_FROM_INSTALLED });
    await findTip("Left index");
    expect(held(button("Install"))).toBe(false);
    expect(screen.queryByText(/was installed/)).toBeNull();
    fireEvent.click(button("Install"));
    expect(await screen.findByText("✓ wrist_calibration_offsets.json was installed.")).toBeTruthy();
    expect(backend.install).toHaveBeenCalledWith("tok", "alex", GLOVE_SESSION_ID);
    expect(changes).toEqual([{ session: expect.objectContaining({ installed: true }), change: { kind: "install" } }]);
  });

  it("no longer says the offsets are installed once a later fit changed them", async () => {
    renderLabeler({ session: { ...GLOVE_SESSION_FROM_INSTALLED, installed: true }, clicks: THREE_LEFT });
    await findTip("Left index");
    expect(screen.getByText("✓ wrist_calibration_offsets.json was installed.")).toBeTruthy();
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(handDetails()[0][1]).toBe("RMS 4.3 px over 3 clicks on 1 frame"));
    expect(screen.queryByText(/was installed/)).toBeNull();
  });

  it("keeps Install focusable and busy while it is on its way, and sends it once", async () => {
    const backend = fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED });
    let finish: (session: GloveSession) => void = () => undefined;
    backend.install.mockImplementation(() => new Promise<GloveSession>((resolve) => (finish = resolve)));
    renderLabeler({ backend, session: GLOVE_SESSION_FROM_INSTALLED, clicks: THREE_LEFT });
    await findTip("Left index");
    const install = button("Install");
    install.focus();
    fireEvent.click(install);
    expect([install.textContent, install.disabled, install.getAttribute("aria-busy")]).toEqual(["Installing…", false, "true"]);
    expect(document.activeElement).toBe(install);
    fireEvent.click(install);
    expect(backend.install).toHaveBeenCalledTimes(1);
    expect(held(button("Fit"))).toBe(true);
    fireEvent.click(button("Fit"));
    expect(backend.fit).not.toHaveBeenCalled();
    await act(async () => finish({ ...GLOVE_SESSION_FROM_INSTALLED, installed: true }));
    expect(install.textContent).toBe("Install");
    expect(document.activeElement).toBe(install);
  });

  it("shows the backend's reason when the install is refused", async () => {
    const backend = fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED });
    backend.install.mockRejectedValueOnce(new SettingsHttpError("a take is being written", 409));
    const { changes } = renderLabeler({ backend, session: GLOVE_SESSION_FROM_INSTALLED });
    await findTip("Left index");
    fireEvent.click(button("Install"));
    expect(await screen.findByText("Not installed: a take is being written")).toBeTruthy();
    expect(screen.queryByText(/was installed/)).toBeNull();
    expect(changes).toEqual([]);
    // A refusal is the backend's word that nothing was written: the session is not asked whether it was.
    expect(backend.session).not.toHaveBeenCalled();
  });
});

describe("what an install means for the takes recorded next", () => {
  const installedLine = () => screen.queryByText("✓ wrist_calibration_offsets.json was installed.");
  /** What the page says to do when neither the install's reply nor a read of the session says what became of it. */
  const INSTALL_OUTCOME_UNKNOWN =
    "Press Install again to be sure the offsets are installed. If they went in the first time, the batch that is open does not carry them: start a new batch on the recording page before recording.";
  const installNotes = () => Array.from(within(screen.getByRole("region", { name: "Install" })).getByRole("button", { name: "Install" }).parentElement!.querySelectorAll(".settings-note")).map((note) => note.textContent);

  /** The surface over a session that may be installed as it stands, with its first frame's hands drawn. */
  async function installable(clicks: GloveClick[] = []) {
    const backend = fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED });
    const rendered = renderLabeler({ backend, session: GLOVE_SESSION_FROM_INSTALLED, clicks });
    await findTip("Left index");
    return rendered;
  }

  /** Have the next install be carried out and then answer with a failure, as when its reply breaks or is lost. */
  function failAfterInstalling(backend: FakeBackend, failure: Error) {
    const carryOut = backend.install.getMockImplementation() as FakeBackend["install"];
    backend.install.mockImplementationOnce(async (token, operator, held) => {
      await carryOut(token, operator, held);
      throw failure;
    });
  }

  it("says nothing of batches when the install's reply has no note, as when none was open", async () => {
    await installable();
    fireEvent.click(button("Install"));
    await screen.findByText("✓ wrist_calibration_offsets.json was installed.");
    expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed."]);
  });

  it("tells the operator to start a new batch, as a warning, when the batch that is open does not carry the offsets", async () => {
    const { backend } = await installable();
    backend.batch = NEW_BATCH_NEEDED;
    fireEvent.click(button("Install"));
    const warning = await screen.findByRole("alert");
    expect(warning.textContent).toBe("The batch that is open does not carry this calibration: start a new batch on the recording page, and the takes after it will.");
    expect(warning.className).toBe("settings-note tone-warning");
    expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed.", warning.textContent]);
  });

  it("says a new batch was started in the install's own tone, since nothing is left for the operator to do", async () => {
    const { backend } = await installable();
    backend.batch = BATCH_ENDED;
    fireEvent.click(button("Install"));
    const note = await screen.findByText("A new batch was started, so the takes recorded from now on carry this calibration.");
    expect(note.className).toBe("settings-note tone-positive");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("keeps the warning to start a new batch when a later fit changes the offsets, and takes the word that one was started away", async () => {
    const first = await installable(THREE_LEFT);
    first.backend.batch = NEW_BATCH_NEEDED;
    fireEvent.click(button("Install"));
    await screen.findByRole("alert");
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(installedLine()).toBeNull());
    // The file on the station is still the installed one, and the open batch still does not hold it.
    expect(installNotes()).toEqual([NEW_BATCH_NEEDED.note]);
    // The next install's reply is the newer word on the batch.
    first.backend.batch = BATCH_ENDED;
    fireEvent.click(button("Install"));
    await screen.findByText(BATCH_ENDED.note as string);
    expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed.", BATCH_ENDED.note]);
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(installedLine()).toBeNull());
    // "This calibration" would no longer be the offsets on screen.
    expect(installNotes()).toEqual([]);
  });

  it("counts the offsets as installed when the backend wrote them and then answered that the batch could not be ended", async () => {
    const { backend, changes } = await installable();
    failAfterInstalling(backend, new SettingsHttpError(BATCH_NOT_ENDED, 500));
    fireEvent.click(button("Install"));
    const warning = await screen.findByRole("alert");
    // The backend's sentence stands as it is: under "Not installed" it would deny its own first words.
    expect(warning.textContent).toBe(BATCH_NOT_ENDED);
    expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed.", BATCH_NOT_ENDED]);
    // The session was asked whether the install was carried out, and the dialog is told it was.
    expect(backend.session).toHaveBeenCalledTimes(1);
    expect(changes).toEqual([{ session: expect.objectContaining({ id: GLOVE_SESSION_ID, installed: true }), change: { kind: "install" } }]);
  });

  it("shows the offsets as installed, with the backend's sentence, when the file went in and the calibration log could not be written", async () => {
    const { backend, changes } = await installable();
    backend.unlogged = true;
    fireEvent.click(button("Install"));
    const warning = await screen.findByRole("alert");
    // The backend's sentence leads with the file's name and stands as sent: "Not installed" would deny it.
    expect([warning.textContent, warning.className]).toEqual([`${INSTALLED_UNLOGGED}.`, "settings-note tone-warning"]);
    expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed.", `${INSTALLED_UNLOGGED}.`]);
    expect(screen.queryByText(/^Not installed/)).toBeNull();
    expect(screen.queryByText(/not known whether it was carried out/)).toBeNull();
    // The session is read again for the dialog, which is told the offsets are installed.
    expect(backend.session).toHaveBeenCalledTimes(1);
    expect(changes).toEqual([{ session: expect.objectContaining({ id: GLOVE_SESSION_ID, installed: true }), change: { kind: "install" } }]);
  });

  it("says with it what became of the recording batch, as the refusal does", async () => {
    const { backend } = await installable();
    backend.unlogged = true;
    backend.batch = NEW_BATCH_NEEDED;
    fireEvent.click(button("Install"));
    const warning = await screen.findByRole("alert");
    expect(warning.textContent).toBe(`${INSTALLED_UNLOGGED}. ${NEW_BATCH_NEEDED.note}`);
    expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed.", warning.textContent]);
  });

  it("takes the refusal's word that the offsets went in when the session cannot be read after it, or was installed before", async () => {
    const { backend, changes } = await installable();
    backend.unlogged = true;
    backend.session.mockRejectedValueOnce(new SettingsHttpError(NO_ANSWER));
    fireEvent.click(button("Install"));
    await screen.findByRole("alert");
    expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed.", `${INSTALLED_UNLOGGED}.`]);
    expect(changes).toEqual([{ session: expect.objectContaining({ id: GLOVE_SESSION_ID, installed: true }), change: { kind: "install" } }]);
    // A second install that fails the same way is no less carried out for the first one's mark.
    fireEvent.click(button("Install"));
    await waitFor(() => expect(changes).toHaveLength(2));
    expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed.", `${INSTALLED_UNLOGGED}.`]);
    expect(screen.queryByText(/not known whether it was carried out/)).toBeNull();
    // An install that is logged takes the warning away.
    backend.unlogged = false;
    fireEvent.click(button("Install"));
    await waitFor(() => expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed."]));
  });

  it("counts the offsets as installed when the install's answer never arrived and the session says they are", async () => {
    const { backend, changes } = await installable();
    failAfterInstalling(backend, new SettingsHttpError(NO_ANSWER));
    fireEvent.click(button("Install"));
    const warning = await screen.findByRole("alert");
    // Nothing is known of the batch, so the page says that and what makes the next takes carry the offsets.
    expect(warning.textContent).toBe("What became of the recording batch is not known (the backend did not answer in time): start a new batch on the recording page before recording.");
    expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed.", warning.textContent]);
    expect(changes).toHaveLength(1);
  });

  it("says the offsets were not installed when the backend broke and the session does not say they are", async () => {
    const { backend, changes } = await installable();
    backend.install.mockRejectedValueOnce(new SettingsHttpError("the offsets could not be installed", 500));
    fireEvent.click(button("Install"));
    expect(await screen.findByText("Not installed: the offsets could not be installed")).toBeTruthy();
    expect(backend.session).toHaveBeenCalledTimes(1);
    expect(installedLine()).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(changes).toEqual([]);
  });

  it("takes a refusal for what it is, though the session's offsets were installed before it", async () => {
    const installedBefore = { ...GLOVE_SESSION_FROM_INSTALLED, installed: true };
    const backend = fakeGloveBackend({ session: installedBefore });
    const busy = "a fit or an install of this session is still running; try again in a moment";
    backend.install.mockRejectedValueOnce(new SettingsHttpError(busy, 409));
    const { changes } = renderLabeler({ backend, session: installedBefore });
    await findTip("Left index");
    expect(installedLine()).not.toBeNull();
    fireEvent.click(button("Install"));
    expect(await screen.findByText(`Not installed: ${busy}`)).toBeTruthy();
    // The session would say its offsets are the installed ones, as they were: that is not this install's doing.
    expect(installNotes()).toEqual([`Not installed: ${busy}`]);
    expect(changes).toEqual([]);
  });

  it("does not take the session's word for a failed install when it already said its offsets were installed before it", async () => {
    const installedBefore = { ...GLOVE_SESSION_FROM_INSTALLED, installed: true };
    const backend = fakeGloveBackend({ session: installedBefore });
    backend.install.mockRejectedValueOnce(new SettingsHttpError("the offsets could not be installed", 500));
    const { changes } = renderLabeler({ backend, session: installedBefore });
    await findTip("Left index");
    expect(installedLine()).not.toBeNull();
    fireEvent.click(button("Install"));
    expect(await screen.findByText("This install failed, and it is not known whether it was carried out: the offsets could not be installed")).toBeTruthy();
    // The session would say "installed", as it did before: that is an earlier install's doing. The mark is held
    // back with every failure, so the page says in words that these offsets are on the station all the same.
    expect(installNotes()).toEqual(["This install failed, and it is not known whether it was carried out: the offsets could not be installed", "The offsets as they stand were installed before this attempt."]);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(backend.session).not.toHaveBeenCalled();
    expect(changes).toEqual([]);
    // The next install that answers is the newer word.
    fireEvent.click(button("Install"));
    await waitFor(() => expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed."]));
  });

  it("says the same of a second install here that failed, and keeps what the first one said of the batch", async () => {
    const { backend } = await installable();
    backend.batch = NEW_BATCH_NEEDED;
    fireEvent.click(button("Install"));
    await screen.findByRole("alert");
    failAfterInstalling(backend, new SettingsHttpError(NO_ANSWER));
    fireEvent.click(button("Install"));
    await screen.findByText(`This install failed, and it is not known whether it was carried out: ${NO_ANSWER}`);
    expect(installNotes()).toEqual([`This install failed, and it is not known whether it was carried out: ${NO_ANSWER}`, "The offsets as they stand were installed before this attempt.", NEW_BATCH_NEEDED.note]);
    expect(backend.session).not.toHaveBeenCalled();
  });

  it("says the outcome is not known, and what to do, when the session cannot be read either, or is another one by now", async () => {
    const { backend, changes } = await installable();
    for (const read of [() => Promise.reject(new SettingsHttpError(NO_ANSWER)), async () => ({ ...GLOVE_SESSION_FROM_INSTALLED, id: "another-session", installed: true })]) {
      backend.session.mockImplementationOnce(read);
      // Carried out, for all the page can tell: neither the reply nor the read says.
      failAfterInstalling(backend, new SettingsHttpError(NO_ANSWER));
      fireEvent.click(button("Install"));
      const warning = await screen.findByRole("alert");
      expect(warning.textContent).toBe(INSTALL_OUTCOME_UNKNOWN);
      expect(installNotes()).toEqual([`This install failed, and it is not known whether it was carried out: ${NO_ANSWER}`, INSTALL_OUTCOME_UNKNOWN]);
      expect(screen.queryByText(/^Not installed/)).toBeNull();
    }
    expect(backend.session).toHaveBeenCalledTimes(2);
    expect(changes).toEqual([]);
    // An install that answers is the newer word, and takes the doubt away.
    fireEvent.click(button("Install"));
    await waitFor(() => expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed."]));
  });

  it("keeps an unknown outcome open when the next attempt is refused before it writes, until an install answers", async () => {
    const { backend } = await installable();
    backend.session.mockRejectedValueOnce(new SettingsHttpError(NO_ANSWER));
    failAfterInstalling(backend, new SettingsHttpError(NO_ANSWER));
    fireEvent.click(button("Install"));
    await screen.findByRole("alert");
    // A refusal settles the attempt it answers, never the one before it; a second refusal changes nothing either.
    const refusal = "finish the take being recorded first";
    for (const _attempt of [1, 2]) {
      backend.install.mockRejectedValueOnce(new SettingsHttpError(refusal, 409));
      fireEvent.click(button("Install"));
      await waitFor(() =>
        expect(installNotes()).toEqual([`Not installed this time, and it is still not known whether the install before was carried out: ${refusal}`, INSTALL_OUTCOME_UNKNOWN]),
      );
      expect(screen.getByRole("alert").textContent).toBe(INSTALL_OUTCOME_UNKNOWN);
    }
    expect(backend.session).toHaveBeenCalledTimes(1);
    fireEvent.click(button("Install"));
    await waitFor(() => expect(installNotes()).toEqual(["✓ wrist_calibration_offsets.json was installed."]));
    // The doubt went with that install: a refusal after it is only a refusal.
    backend.install.mockRejectedValueOnce(new SettingsHttpError(refusal, 409));
    fireEvent.click(button("Install"));
    await waitFor(() => expect(installNotes()[0]).toBe(`Not installed: ${refusal}`));
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("says the offsets were not installed when no answer arrived and the session read says they are not", async () => {
    const { backend, changes } = await installable();
    backend.install.mockRejectedValueOnce(new SettingsHttpError(NO_ANSWER));
    fireEvent.click(button("Install"));
    expect(await screen.findByText(`Not installed: ${NO_ANSWER}`)).toBeTruthy();
    expect(installNotes()).toEqual([`Not installed: ${NO_ANSWER}`]);
    expect(changes).toEqual([]);
  });
});

describe("a change the backend refuses as a conflict", () => {
  const replaced = () => new SettingsHttpError("the labelling session was replaced by another", 409);

  it("is passed on to the dialog for a fit, a reset and an install, since a session that was replaced answers that way", async () => {
    const backend = fakeGloveBackend({ session: GLOVE_SESSION_FROM_INSTALLED });
    const { conflict, changes } = renderLabeler({ backend, session: GLOVE_SESSION_FROM_INSTALLED, clicks: THREE_LEFT });
    await findTip("Left index");
    backend.fit.mockRejectedValueOnce(replaced());
    fireEvent.click(button("Fit"));
    expect(await screen.findByText("Not fitted: the labelling session was replaced by another")).toBeTruthy();
    expect(conflict).toHaveBeenCalledTimes(1);
    backend.install.mockRejectedValueOnce(replaced());
    fireEvent.click(button("Install"));
    expect(await screen.findByText("Not installed: the labelling session was replaced by another")).toBeTruthy();
    expect(conflict).toHaveBeenCalledTimes(2);
    backend.reset.mockRejectedValueOnce(replaced());
    fireEvent.click(button("Reset"));
    fireEvent.click(within(screen.getByRole("group", { name: "Reset the fit?" })).getByRole("button", { name: "Reset" }));
    expect(await screen.findByText("Not reset: the labelling session was replaced by another")).toBeTruthy();
    expect(conflict).toHaveBeenCalledTimes(3);
    expect(changes).toEqual([]);
  });

  it("is passed on for a read of the frame and of its hands too, which a session that was replaced refuses alike", async () => {
    const backend = fakeGloveBackend();
    const { conflict } = renderLabeler({ backend });
    await findTip("Left index");
    expect(conflict).not.toHaveBeenCalled();
    backend.replaceSession("session_20261124-140000_fed789/episode_1");
    fireEvent.click(button("Next"));
    const failure = await screen.findByRole("alert");
    expect(Array.from(failure.children).map((part) => part.textContent)).toEqual([
      "The frame is unavailable: the labelling session was replaced by another",
      "The hands are unavailable for this frame: the labelling session was replaced by another",
      "Read again",
    ]);
    expect(conflict).toHaveBeenCalledTimes(2);
    // Nothing of the other session's second frame is drawn under this session's clicks.
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.queryAllByRole("button", { name: /fingertip$/ })).toEqual([]);
  });

  it("is not what a sample the session does not have is", async () => {
    const backend = fakeGloveBackend();
    backend.sample.mockRejectedValueOnce(new SettingsHttpError("there is no such sample in this session", 404));
    backend.frame.mockRejectedValueOnce(new SettingsHttpError("there is no such sample in this session", 404));
    const { conflict } = renderLabeler({ backend });
    await screen.findByRole("alert");
    expect(conflict).not.toHaveBeenCalled();
  });

  it("is not what a missing session, a malformed click or a silent backend is", async () => {
    const backend = fakeGloveBackend();
    const { conflict } = renderLabeler({ backend, clicks: THREE_LEFT });
    await findTip("Left index");
    for (const refusal of [new SettingsHttpError("there is no labelling session", 404), new SettingsHttpError("a click names a finger that does not exist", 400), new SettingsHttpError("the backend did not answer in time"), new Error("offline")]) {
      backend.fit.mockRejectedValueOnce(refusal);
      fireEvent.click(button("Fit"));
      expect(await screen.findByText(`Not fitted: ${refusal.message}`)).toBeTruthy();
    }
    expect(conflict).not.toHaveBeenCalled();
  });

  it("goes to the listener the dialog gave last, not to the one the request was sent under", async () => {
    const backend = fakeGloveBackend();
    const [first, second] = [vi.fn(), vi.fn()];
    const labeler = (onConflict: () => void) => (
      <GloveLabeler session={GLOVE_SESSION_FIXTURE} controlToken="tok" operator="alex" clicks={THREE_LEFT} onClicksChange={() => undefined} onSessionChange={() => undefined} onEscapeHeld={() => undefined} onConflict={onConflict} offsetsInstalled={false} fitOutdated={false} backend={backend} />
    );
    const { rerender } = render(labeler(first));
    await findTip("Left index");
    let refuse: (reason: Error) => void = () => undefined;
    backend.fit.mockImplementationOnce(() => new Promise<GloveSession>((_resolve, reject) => (refuse = reject)));
    fireEvent.click(button("Fit"));
    rerender(labeler(second));
    await act(async () => refuse(replaced()));
    expect(first).not.toHaveBeenCalled();
    expect(second).toHaveBeenCalledTimes(1);
  });

  it("is shown all the same when nobody asked to be told", async () => {
    const backend = fakeGloveBackend();
    backend.fit.mockRejectedValueOnce(replaced());
    render(<GloveLabeler session={GLOVE_SESSION_FIXTURE} controlToken="tok" operator="alex" clicks={THREE_LEFT} onClicksChange={() => undefined} onSessionChange={() => undefined} onEscapeHeld={() => undefined} offsetsInstalled={false} fitOutdated={false} backend={backend} />);
    await findTip("Left index");
    fireEvent.click(button("Fit"));
    expect(await screen.findByText("Not fitted: the labelling session was replaced by another")).toBeTruthy();
  });

  it("names no session in a change to one the backend gave no id", async () => {
    const { id: _id, ...unnamed } = GLOVE_SESSION_FROM_INSTALLED;
    const { backend } = renderLabeler({ session: unnamed, clicks: THREE_LEFT });
    await findTip("Left index");
    fireEvent.click(button("Fit"));
    await waitFor(() => expect(handDetails()[0][1]).toBe("RMS 4.3 px over 3 clicks on 1 frame"));
    expect(backend.fit).toHaveBeenCalledWith("tok", THREE_LEFT, undefined);
    expect(backend.sample).toHaveBeenCalledWith("tok", 0, expect.any(AbortSignal), undefined);
    expect(backend.frame).toHaveBeenCalledWith("tok", 0, expect.any(AbortSignal), undefined);
  });
});
