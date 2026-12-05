// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** Looking through a kept take in the rectification tool: the three views and what stands in for one that cannot be shown, the slider and its keys, the stored framing, the corrected copy, and going there and back. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { HEAD_PLAN_FIXTURE, RECTIFICATION_FIXTURE, fakeRectificationBackend } from "./calibrationTestDoubles";
import type { RectificationPlan } from "./calibrationTypes";
import { RectificationDialog } from "./RectificationDialog";
import { SettingsHttpError } from "./settingsApi";
import type { CopyRequest, TakeFrame, TakeFrameRequest } from "./takeApi";
import { TakeScreen } from "./TakeInspection";
import {
  BROWSING_OFF_FIXTURE,
  COPY_DONE_FIXTURE,
  COPY_NAME,
  COPY_OPTIONS_FIXTURE,
  COPY_RUNNING_FIXTURE,
  CORRECTED_DESCRIPTION_FIXTURE,
  CORRECTED_FRAME_FIXTURE,
  CORRECTED_HEADLINE,
  DEFAULT_GEOMETRY_FIXTURE,
  LENS_VIEW_NOT_KEPT,
  NO_SESSION_LENS,
  SHIMMER_WARNING,
  TAKE_DESCRIPTION_FIXTURE,
  TAKE_FRAME_FIXTURE,
  TAKE_HEADLINE,
  TAKE_NAME,
  TAKE_SESSION,
  fakeTakeBackend,
} from "./takeTestDoubles";
import { useCopyJob } from "./TakeTools";

afterEach(cleanup);

type Backend = ReturnType<typeof fakeTakeBackend>;

/** The take's screen over a backend's copy, read as the dialog reads it. */
function Screen({ backend, plans, onBack }: { backend: Backend; plans: Record<string, RectificationPlan | null>; onBack: () => void }) {
  const copy = useCopyJob("tok", backend);
  return <TakeScreen controlToken="tok" take={TAKE_NAME} backend={backend} copy={copy} plans={plans} onBack={onBack} />;
}

async function renderScreen(backend: Backend = fakeTakeBackend(), plans: Record<string, RectificationPlan | null> = {}) {
  const onBack = vi.fn();
  render(<Screen backend={backend} plans={plans} onBack={onBack} />);
  // The first frame is asked for once the take is described and the copy's own framing is known.
  await waitFor(() => expect(backend.frame).toHaveBeenCalled());
  await screen.findByRole("group", { name: "Frame" });
  await waitFor(() => expect(views().getAttribute("aria-busy")).toBe("false"));
  return { backend, onBack };
}

const region = () => screen.getByRole("region", { name: `Take ${TAKE_NAME}` });
const views = () => screen.getByRole("group", { name: "Views of the frame" });
const tiles = () => within(views()).getAllByRole("figure");
const captions = () => tiles().map((tile) => tile.querySelector("figcaption")?.textContent);
const slider = () => screen.getByRole("slider", { name: "Frame" }) as HTMLInputElement;
const where = () => region().querySelector(".take-scrub-where")?.textContent;
const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement;
const held = (control: HTMLElement) => control.getAttribute("aria-disabled") === "true";
const lastRequest = (backend: Backend) => backend.frame.mock.calls[backend.frame.mock.calls.length - 1][1] as TakeFrameRequest;
const figuresOf = () => Object.fromEntries(Array.from(region().querySelectorAll(".take-figures > div")).map((line) => [line.querySelector("dt")?.textContent, line.querySelector("dd")?.textContent]));
const select = (label: string | RegExp) => screen.getByLabelText(label) as HTMLSelectElement;
const field = (label: string) => screen.getByLabelText(label) as HTMLInputElement;
const copyPanel = () => screen.getByRole("region", { name: "Corrected copy" });
const startButton = () => within(copyPanel()).getByRole("button", { name: /^(Write a corrected copy|Starting…)$/ }) as HTMLButtonElement;
const whyHeld = () => document.getElementById(startButton().getAttribute("aria-describedby") as string)?.textContent;
/** Wait for the request that follows a change to be answered. */
const settled = () => waitFor(() => expect(views().getAttribute("aria-busy")).toBe("false"));

describe("what the screen shows of a frame", () => {
  it("heads the take with one line on what is shown, and shows the three views named in words with their sizes", async () => {
    const { backend } = await renderScreen();
    expect(within(region()).getAllByRole("status")[0].textContent).toBe(TAKE_HEADLINE);
    // The whole view is made at the size it is shown at, so it states none; the other two state the take's own.
    expect(captions()).toEqual(["As recorded · 960 × 720 px", "Undistorted to the lens's whole view, with the stored part outlined", "In the stored framing · 640 × 480 px"]);
    expect((within(views()).getAllByRole("img") as HTMLImageElement[]).map((image) => image.alt)).toEqual([
      "head_cam, frame 0: as recorded",
      "head_cam, frame 0: undistorted to the lens's whole view, with the stored part outlined",
      "head_cam, frame 0: in the stored framing",
    ]);
    expect((within(views()).getAllByRole("img") as HTMLImageElement[])[0].src).toBe("data:image/jpeg;base64,UkVDT1JERUQ=");
    // The head camera first, with the role the take's own files tell, all three views small, the copy's own framing.
    expect(backend.take).toHaveBeenCalledWith("tok", TAKE_NAME, expect.any(AbortSignal));
    expect(lastRequest(backend)).toEqual({ take: TAKE_NAME, camera: "head_cam", role: "ego", frame: 0, views: ["recorded", "corrected", "stored"], max_side: 480, geometry: DEFAULT_GEOMETRY_FIXTURE });
    expect(select("Camera").value).toBe("head_cam");
    expect(select("This video is the station's").value).toBe("ego");
    expect(screen.getByText("The take's session holds a calibration made for this camera, which is how its role is known.")).toBeTruthy();
  });

  it("lists the figures of the views with their units", async () => {
    await renderScreen();
    expect(figuresOf()).toEqual({
      "As recorded": "960 × 720 px, 30.0 frames a second",
      "Lens's whole view": "128.4° across, 101.2° down, 11.8% of it without a source pixel",
      "Stored picture": "640 × 480 px",
      "Field of view": "96.4° across, 77.9° down",
      "Without a source pixel": "0% of the stored picture",
      "Source pixels per stored pixel": "1.31 at the centre, 1.74 at the worst place",
      "Camera matrix": "fx 285.2, fy 285.2, cx 321.5, cy 238.2 px",
    });
    expect(screen.queryByRole("list", { name: "What the planner warns of in the stored framing" })).toBeNull();
  });

  it("lists what the planner warns of in the stored framing, and the size it is corrected at when that is larger", async () => {
    const stored = TAKE_FRAME_FIXTURE.views.stored as { figures: object };
    const frame: TakeFrame = {
      ...TAKE_FRAME_FIXTURE,
      fps: 0,
      views: { ...TAKE_FRAME_FIXTURE.views, corrected: { jpeg: "V0hPTEU=", size_wh: [480, 360], figures: {}, outlined: false }, stored: { ...stored, jpeg: "U1RPUkVE", size_wh: [160, 120], figures: { outside_share: 0.0004, oversample: 4, table_size_wh: [640, 480] }, warnings: [SHIMMER_WARNING] } },
    };
    await renderScreen(fakeTakeBackend({ frame }));
    const warnings = within(screen.getByRole("list", { name: "What the planner warns of in the stored framing" })).getAllByRole("listitem");
    expect(warnings.map((warning) => warning.textContent)).toEqual([`${SHIMMER_WARNING.charAt(0).toUpperCase()}${SHIMMER_WARNING.slice(1)}.`]);
    // A share too small for a tenth of a percent does not read as none; a frame rate the video does not state is not said.
    expect(figuresOf()).toEqual({ "As recorded": "960 × 720 px", "Stored picture": "160 × 120 px", "Without a source pixel": "under 0.1% of the stored picture", "Corrected at": "640 × 480 px, then shrunk by 4" });
    // Without a stored part to outline, the whole view's caption does not claim one.
    expect(captions()[1]).toBe("Undistorted to the lens's whole view");
  });

  it("shows one view alone, larger, when asked to, and asks the backend for that view only", async () => {
    const { backend } = await renderScreen();
    fireEvent.click(screen.getByRole("radio", { name: "Stored framing" }));
    await waitFor(() => expect(lastRequest(backend).views).toEqual(["stored"]));
    expect(lastRequest(backend).max_side).toBe(960);
    await waitFor(() => expect(captions()).toEqual(["In the stored framing · 640 × 480 px"]));
    expect(views().className).toContain("take-views--alone");
    fireEvent.click(screen.getByRole("radio", { name: "Lens's whole view" }));
    await waitFor(() => expect(lastRequest(backend).views).toEqual(["corrected"]));
    fireEvent.click(screen.getByRole("radio", { name: "As recorded" }));
    await waitFor(() => expect(captions()).toEqual(["As recorded · 960 × 720 px"]));
    // Back to all three: the two views the last answer did not carry say they are on their way, as no warning.
    let answer: () => void = () => undefined;
    backend.frame.mockImplementationOnce((_token: string, request: TakeFrameRequest) => new Promise<TakeFrame>((resolve) => (answer = () => resolve({ ...TAKE_FRAME_FIXTURE, frame: request.frame }))));
    fireEvent.click(screen.getByRole("radio", { name: "All three views" }));
    await waitFor(() => expect(captions()).toHaveLength(3));
    const waiting = tiles().map((tile) => tile.querySelector(".take-view-none"));
    expect(waiting.map((note) => note?.textContent ?? null)).toEqual([null, "Reading this view…", "Reading this view…"]);
    expect(waiting[1]?.className).toContain("take-view-none--plain");
    await act(async () => answer());
    await waitFor(() => expect(within(views()).getAllByRole("img")).toHaveLength(3));
    expect(lastRequest(backend).max_side).toBe(480);
  });

  it("says in the backend's words why a view cannot be shown, where its picture would be", async () => {
    const frame: TakeFrame = { ...TAKE_FRAME_FIXTURE, headline: `Shown as recorded only: ${NO_SESSION_LENS}.`, calibration: null, views: { recorded: TAKE_FRAME_FIXTURE.views.recorded, corrected: { unavailable: NO_SESSION_LENS }, stored: { unavailable: NO_SESSION_LENS } } };
    const { backend } = await renderScreen(fakeTakeBackend({ frame }));
    fireEvent.change(select("Camera"), { target: { value: "left_cam" } });
    await waitFor(() => expect(lastRequest(backend)).toMatchObject({ camera: "left_cam", role: "wrist_left", frame: 0 }));
    await settled();
    const [recorded, whole, stored] = tiles();
    expect(within(recorded).getByRole("img")).toBeTruthy();
    const sentence = `${NO_SESSION_LENS.charAt(0).toUpperCase()}${NO_SESSION_LENS.slice(1)}.`;
    expect(whole.querySelector(".take-view-none")?.textContent).toBe(sentence);
    expect(stored.querySelector(".take-view-none")?.textContent).toBe(sentence);
    // A view with no picture keeps its name, and says nothing of a size.
    expect(captions()).toEqual(["As recorded · 960 × 720 px", "Undistorted to the lens's whole view", "In the stored framing"]);
    expect(screen.getByText("Nothing in the take's session names this camera: the role is the one the station gives it now. Change it if the camera filled another role when the take was recorded.")).toBeTruthy();
    expect(figuresOf()).toEqual({ "As recorded": "960 × 720 px, 30.0 frames a second" });
  });
});

describe("a take recorded already corrected", () => {
  it("shows the picture as recorded as the stored framing, and says why the lens's views are not shown", async () => {
    const backend = fakeTakeBackend({ description: CORRECTED_DESCRIPTION_FIXTURE, frame: CORRECTED_FRAME_FIXTURE });
    await renderScreen(backend);
    expect(within(region()).getAllByRole("status")[0].textContent).toBe(CORRECTED_HEADLINE);
    const [recorded, whole, stored] = tiles();
    expect(recorded.querySelector("figcaption")?.textContent).toBe("As recorded, which is the stored framing · 640 × 480 px");
    expect(whole.querySelector(".take-view-none")?.textContent).toBe(`${LENS_VIEW_NOT_KEPT.charAt(0).toUpperCase()}${LENS_VIEW_NOT_KEPT.slice(1)}.`);
    // The same picture is not shown twice: the stored framing says it is the one beside it.
    expect(within(stored).queryByRole("img")).toBeNull();
    expect(stored.querySelector(".take-view-none")?.textContent).toBe("The same picture as recorded: this take was recorded already corrected.");
    // Its figures are the take's own record's.
    expect(figuresOf()).toMatchObject({ "Stored picture": "640 × 480 px", "Field of view": "96.4° across, 77.9° down", "Corrected at": "1280 × 960 px, then shrunk by 2" });
    // A corrected video needs no lens: no role is asked, and it has its framing already.
    expect(screen.queryByLabelText("This video is the station's")).toBeNull();
    expect(screen.queryByRole("group", { name: "Stored framing" })).toBeNull();
    // Asked for alone, the stored framing is the picture itself.
    fireEvent.click(screen.getByRole("radio", { name: "Stored framing" }));
    await waitFor(() => expect(captions()).toEqual(["In the stored framing · 640 × 480 px"]));
    expect(within(tiles()[0]).getByRole("img")).toBeTruthy();
    // There is nothing of it to correct again.
    expect(within(copyPanel()).getByText("head_cam: recorded already corrected, so it is not corrected again.")).toBeTruthy();
    expect(held(startButton())).toBe(true);
    expect(whyHeld()).toBe("No camera of this take was recorded as received, so there is nothing to correct.");
  });

  it("says when the take's record does not describe its video, and shows no figures of it", async () => {
    const problem = "this take's rectification.json says its corrected picture is 960x720, and its video is 640x480: the record is not of this video";
    const frame: TakeFrame = { ...CORRECTED_FRAME_FIXTURE, views: { ...CORRECTED_FRAME_FIXTURE.views, stored: { jpeg: "UkVDT1JERUQ=", size_wh: [640, 480], same_as_recorded: true, figures: null, problem } } };
    await renderScreen(fakeTakeBackend({ description: CORRECTED_DESCRIPTION_FIXTURE, frame }));
    expect(screen.getByText(`This take's rectification.json says its corrected picture is 960x720, and its video is 640x480: the record is not of this video. Its figures are not shown.`)).toBeTruthy();
    expect(figuresOf()).toEqual({ "As recorded": "640 × 480 px, 30.0 frames a second", "Stored picture": "640 × 480 px" });
  });

  it("says of a camera that cannot tell how it was recorded why it is not copied", async () => {
    const note = "rectification.json of this take cannot be read, so whether its video was recorded corrected is unknown";
    const description = { ...CORRECTED_DESCRIPTION_FIXTURE, cameras: [{ ...CORRECTED_DESCRIPTION_FIXTURE.cameras[0], recorded: "unknown" as const, recorded_note: note }] };
    const frame: TakeFrame = { ...CORRECTED_FRAME_FIXTURE, recorded: "unknown", views: { recorded: CORRECTED_FRAME_FIXTURE.views.recorded, corrected: { unavailable: note }, stored: { unavailable: note } } };
    await renderScreen(fakeTakeBackend({ description, frame }));
    expect(within(copyPanel()).getByText(`head_cam: not copied. rectification.json of this take cannot be read, so whether its video was recorded corrected is unknown.`)).toBeTruthy();
    expect(captions()[0]).toBe("As recorded · 640 × 480 px");
  });
});

describe("stepping through the take", () => {
  it("steps a frame at a time with the buttons, which are held at the ends and keep their focus", async () => {
    const { backend } = await renderScreen();
    expect(where()).toBe("Frame 0, last frame 299 · 0.00 s of 9.97 s");
    const previous = button("Previous frame");
    expect(held(previous)).toBe(true);
    expect(previous.disabled).toBe(false);
    fireEvent.click(previous);
    expect(slider().value).toBe("0");
    const next = button("Next frame");
    next.focus();
    fireEvent.click(next);
    await waitFor(() => expect(where()).toBe("Frame 1, last frame 299 · 0.03 s of 9.97 s"));
    expect(lastRequest(backend).frame).toBe(1);
    expect(document.activeElement).toBe(next);
    expect(held(button("Previous frame"))).toBe(false);
    // To the last frame, where Next is held and still there.
    fireEvent.change(slider(), { target: { value: "299" } });
    await waitFor(() => expect(where()).toBe("Frame 299, last frame 299 · 9.97 s of 9.97 s"));
    expect(held(next)).toBe(true);
    fireEvent.click(next);
    expect(slider().value).toBe("299");
  });

  it("is a slider a screen reader can read, with its keys said beside it", async () => {
    await renderScreen();
    expect(slider().getAttribute("aria-valuetext")).toBe("Frame 0, last frame 299");
    expect([slider().min, slider().max, slider().step]).toEqual(["0", "299", "1"]);
    const keys = document.getElementById(slider().getAttribute("aria-describedby") as string);
    expect(keys?.textContent).toBe(
      "With the slider in focus, the arrow keys step one frame, Shift with an arrow 10 frames, Page Up and Page Down one second, and Home and End go to the first and last frame. Frames are numbered from 0, as in the take's files; the time is counted from the camera's first frame.",
    );
  });

  it("adds ten frames with Shift and an arrow and one second with Page Up and Page Down, and leaves the slider's own keys to it", async () => {
    await renderScreen();
    /** Press a key on the slider; says whether the screen took the key for itself. */
    const press = (key: string, shiftKey = false) => !fireEvent.keyDown(slider(), { key, shiftKey });
    expect(press("ArrowRight", true)).toBe(true);
    expect(slider().value).toBe("10");
    expect(press("ArrowUp", true)).toBe(true);
    expect(slider().value).toBe("20");
    // One second is the video's own frame rate.
    expect(press("PageUp")).toBe(true);
    expect(slider().value).toBe("50");
    expect(press("PageDown")).toBe(true);
    expect(slider().value).toBe("20");
    expect(press("ArrowLeft", true)).toBe(true);
    expect(press("ArrowDown", true)).toBe(true);
    expect(slider().value).toBe("0");
    // Held to the take's first frame.
    expect(press("PageDown")).toBe(true);
    expect(slider().value).toBe("0");
    // An arrow alone, Home and End are the slider's own.
    expect(press("ArrowRight")).toBe(false);
    expect(press("End")).toBe(false);
    expect(press("a", true)).toBe(false);
    await settled();
  });

  it("has one request on its way at a time: while it is, only the newest frame asked for waits", async () => {
    const backend = fakeTakeBackend();
    await renderScreen(backend);
    const asked = backend.frame.mock.calls.length;
    const answers: Array<() => void> = [];
    backend.frame.mockImplementation(
      (_token: string, request: TakeFrameRequest) => new Promise<TakeFrame>((resolve) => answers.push(() => resolve({ ...TAKE_FRAME_FIXTURE, frame: request.frame, time_s: request.frame / 30, views: TAKE_FRAME_FIXTURE.views }))),
    );
    // The slider is dragged across four frames before the first of them is answered.
    for (const value of ["5", "6", "7", "8"]) fireEvent.change(slider(), { target: { value } });
    await waitFor(() => expect(answers).toHaveLength(1));
    expect(backend.frame.mock.calls.length).toBe(asked + 1);
    expect(lastRequest(backend).frame).toBe(5);
    expect(views().getAttribute("aria-busy")).toBe("true");
    // The pictures of the last answer stay meanwhile, and the line says which frame is being read.
    expect(where()).toBe("Frame 0, last frame 299 · 0.00 s of 9.97 s · reading frame 8…");
    await act(async () => answers[0]());
    // Frame 5 is shown as it arrives, and the newest frame asked for is sent: 6 and 7 never are.
    await waitFor(() => expect(answers).toHaveLength(2));
    expect(where()).toBe("Frame 5, last frame 299 · 0.17 s of 9.97 s · reading frame 8…");
    expect(lastRequest(backend).frame).toBe(8);
    await act(async () => answers[1]());
    await waitFor(() => expect(where()).toBe("Frame 8, last frame 299 · 0.27 s of 9.97 s"));
    expect(backend.frame.mock.calls.length).toBe(asked + 2);
    expect(views().getAttribute("aria-busy")).toBe("false");
  });

  it("starts over at the first frame of another camera, and never shows the other camera's pictures as its own", async () => {
    const backend = fakeTakeBackend();
    await renderScreen(backend);
    fireEvent.change(slider(), { target: { value: "200" } });
    await waitFor(() => expect(where()).toContain("Frame 200"));
    let answer: () => void = () => undefined;
    backend.frame.mockImplementationOnce((_token: string, request: TakeFrameRequest) => new Promise<TakeFrame>((resolve) => (answer = () => resolve({ ...TAKE_FRAME_FIXTURE, camera: request.camera, frame: request.frame, frames: 150 }))));
    fireEvent.change(select("Camera"), { target: { value: "left_cam" } });
    await waitFor(() => expect(lastRequest(backend)).toMatchObject({ camera: "left_cam", frame: 0 }));
    expect(within(views()).queryByRole("img")).toBeNull();
    expect(within(views()).getByText("Reading the frame…")).toBeTruthy();
    expect(slider().max).toBe("149");
    expect(where()).toBe("Frame 0, last frame 149");
    await act(async () => answer());
    await waitFor(() => expect(within(views()).getAllByRole("img")).toHaveLength(3));
  });

  it("says why a frame could not be shown and keeps the last pictures, then shows the next that can be", async () => {
    const backend = fakeTakeBackend();
    await renderScreen(backend);
    backend.frame.mockRejectedValueOnce(new SettingsHttpError("head_cam.mp4 ends before frame 1; the take is damaged", 409));
    fireEvent.click(button("Next frame"));
    expect((await screen.findByRole("alert")).textContent).toBe("The frame could not be shown: head_cam.mp4 ends before frame 1; the take is damaged.");
    expect(within(views()).getAllByRole("img")).toHaveLength(3);
    expect(where()).toBe("Frame 0, last frame 299 · 0.00 s of 9.97 s · reading frame 1…");
    fireEvent.click(button("Next frame"));
    await waitFor(() => expect(where()).toBe("Frame 2, last frame 299 · 0.07 s of 9.97 s"));
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("says so before the first frame when it cannot be shown at all", async () => {
    const backend = fakeTakeBackend();
    backend.frame.mockRejectedValue(new SettingsHttpError("the take could not be opened: its recorded data is damaged", 409));
    render(<Screen backend={backend} plans={{}} onBack={vi.fn()} />);
    expect((await screen.findByRole("alert")).textContent).toBe("The frame could not be shown: the take could not be opened: its recorded data is damaged.");
    expect(within(views()).queryByRole("img")).toBeNull();
    expect(within(region()).getAllByRole("status")[0].textContent).toBe("Reading the take…");
  });
});

describe("which camera the video is from", () => {
  it("asks again with the role the operator chooses, and with none when none is chosen", async () => {
    const { backend } = await renderScreen();
    const role = select("This video is the station's");
    expect(Array.from(role.options).map((option) => option.textContent)).toEqual(["not chosen", "Ego (head)", "Left wrist (no calibration in this take)", "Right wrist (no calibration in this take)"]);
    fireEvent.change(role, { target: { value: "wrist_right" } });
    await waitFor(() => expect(lastRequest(backend).role).toBe("wrist_right"));
    fireEvent.change(role, { target: { value: "" } });
    await waitFor(() => expect(lastRequest(backend).role).toBeNull());
    await settled();
  });

  it("says when nothing tells which camera a video is from", async () => {
    const description = { ...TAKE_DESCRIPTION_FIXTURE, cameras: [{ ...TAKE_DESCRIPTION_FIXTURE.cameras[1], role: null, role_told_by: null }] };
    const { backend } = await renderScreen(fakeTakeBackend({ description }));
    expect(lastRequest(backend)).toMatchObject({ camera: "left_cam", role: null });
    expect(screen.getByText("Nothing tells which of the station's cameras this video is from. Choose one to see it corrected.")).toBeTruthy();
    expect(whyHeld()).toBe("Choose which of the station's cameras left_cam is.");
  });

  it("stops asking for a camera once one has been chosen, and says the choice was made here", async () => {
    const description = { ...TAKE_DESCRIPTION_FIXTURE, cameras: [{ ...TAKE_DESCRIPTION_FIXTURE.cameras[1], role: null, role_told_by: null }] };
    const { backend } = await renderScreen(fakeTakeBackend({ description }));
    fireEvent.change(select("This video is the station's"), { target: { value: "wrist_left" } });
    await waitFor(() => expect(lastRequest(backend).role).toBe("wrist_left"));
    expect(screen.queryByText("Nothing tells which of the station's cameras this video is from. Choose one to see it corrected.")).toBeNull();
    expect(screen.getByText("Nothing in the take or the station names this camera: the role is the one chosen here.")).toBeTruthy();
    await settled();
  });
});

describe("the stored framing", () => {
  const framing = () => screen.getByRole("group", { name: "Stored framing" });

  it("starts from what a copy gets when nothing is chosen, and says so", async () => {
    await renderScreen();
    expect([field("Width (px)").value, field("Height (px)").value, field("Field-of-view scale").value]).toEqual(["640", "480", "1"]);
    expect((within(framing()).getByRole("slider", { name: "Balance" }) as HTMLInputElement).value).toBe("0");
    expect((within(framing()).getByRole("checkbox", { name: "Allow borders" }) as HTMLInputElement).checked).toBe(false);
    expect(within(framing()).getByText("The picture a corrected copy of this take is written in, and what the third view shows. These values start from what a copy gets when nothing is chosen.")).toBeTruthy();
  });

  it("starts from what is saved for the camera's role on this station, when something is", async () => {
    const saved: RectificationPlan = { ...HEAD_PLAN_FIXTURE, output_size_wh: [960, 720], balance: 0.25, fov_scale: 1.1, allow_border: true, K: null };
    const { backend } = await renderScreen(fakeTakeBackend(), { ego: saved });
    expect([field("Width (px)").value, field("Height (px)").value, field("Field-of-view scale").value]).toEqual(["960", "720", "1.1"]);
    expect(within(framing()).getByText(/These values start from what is saved for the Ego \(head\) on this station\.$/)).toBeTruthy();
    // No stated matrix and no stated oversample go with it: each camera gets the oversample its own reduction needs.
    expect(lastRequest(backend).geometry).toEqual({ output_size_wh: [960, 720], balance: 0.25, fov_scale: 1.1, allow_border: true, K: null, oversample: null });
  });

  it("does not carry over a saved choice that states its camera matrix, and says so", async () => {
    const stated: RectificationPlan = { ...HEAD_PLAN_FIXTURE, K: [[400, 0, 320], [0, 400, 240], [0, 0, 1]] };
    const { backend } = await renderScreen(fakeTakeBackend(), { ego: stated });
    expect(within(framing()).getByText(/These values start from what a copy gets when nothing is chosen\. What is saved for the Ego \(head\) states its camera matrix, which is not carried over here\.$/)).toBeTruthy();
    expect(lastRequest(backend).geometry).toEqual(DEFAULT_GEOMETRY_FIXTURE);
  });

  it("shows the views in the framing as it is changed", async () => {
    const { backend } = await renderScreen();
    fireEvent.change(field("Width (px)"), { target: { value: "320" } });
    fireEvent.change(field("Height (px)"), { target: { value: "240" } });
    fireEvent.change(within(framing()).getByRole("slider", { name: "Balance" }), { target: { value: "0.5" } });
    fireEvent.change(field("Field-of-view scale"), { target: { value: "1.2" } });
    fireEvent.click(within(framing()).getByRole("checkbox", { name: "Allow borders" }));
    await waitFor(() => expect(lastRequest(backend).geometry).toEqual({ output_size_wh: [320, 240], balance: 0.5, fov_scale: 1.2, allow_border: true, K: null, oversample: null }));
    expect((within(framing()).getByRole("slider", { name: "Balance" }) as HTMLInputElement).getAttribute("aria-valuetext")).toBe("0.50");
    await settled();
  });

  it("asks for nothing with a framing the planner could not be given, says what is wrong, and holds the copy", async () => {
    const { backend } = await renderScreen();
    const asked = backend.frame.mock.calls.length;
    fireEvent.change(field("Width (px)"), { target: { value: "641" } });
    expect(framing().querySelector("p[role='status']")?.textContent).toBe("The stored picture's width and height must be even, positive whole numbers. The views stay as they were until it is put right.");
    expect(whyHeld()).toBe("The stored picture's width and height must be even, positive whole numbers.");
    fireEvent.click(button("Next frame"));
    await act(async () => undefined);
    expect(backend.frame.mock.calls.length).toBe(asked);
    expect(within(views()).getAllByRole("img")).toHaveLength(3);
    fireEvent.change(field("Width (px)"), { target: { value: "640" } });
    fireEvent.change(field("Field-of-view scale"), { target: { value: "0" } });
    expect(framing().querySelector("p[role='status']")?.textContent).toBe("The field-of-view scale must be a number above 0. The views stay as they were until it is put right.");
    fireEvent.change(field("Field-of-view scale"), { target: { value: "1" } });
    await waitFor(() => expect(lastRequest(backend).frame).toBe(1));
    expect(framing().querySelector("p[role='status']")?.textContent).toBe("");
    await settled();
  });
});

describe("the corrected copy", () => {
  it("says where the copy goes and that the take is only read, and starts with the camera being looked at", async () => {
    await renderScreen();
    expect(within(copyPanel()).getByText(`Writes the chosen videos again, corrected into the stored framing above, as ${COPY_NAME}: beside the take's session, never inside it. The take is only read, and a copy that is cancelled leaves nothing behind.`)).toBeTruthy();
    const cameras = within(within(copyPanel()).getByRole("list", { name: "Cameras to correct" })).getAllByRole("listitem");
    expect((within(cameras[0]).getByRole("checkbox", { name: "head_cam" }) as HTMLInputElement).checked).toBe(true);
    expect((within(cameras[1]).getByRole("checkbox", { name: "left_cam" }) as HTMLInputElement).checked).toBe(false);
    // Whose calibration each would be corrected with.
    expect(within(cameras[0]).getByText("Corrected with the take's own head_camera_intrinsics.json.")).toBeTruthy();
    expect(within(cameras[1]).getByText("The take's session holds no calibration for this role: the station's current one is used if there is one, and the copy says so.").className).toContain("tone-warning");
    expect(whyHeld()).toBe("");
    expect(held(startButton())).toBe(false);
  });

  it("warns that a lens file of the take that cannot be read leaves its video out, and does not call it the calibration in use", async () => {
    const problem = "the file could not be read, or is in a newer layout than this software reads";
    const unread = { file: "head_camera_intrinsics.json", model: null, rms_px: null, calibrated_at: null, camera: null, problem };
    await renderScreen(fakeTakeBackend({ description: { ...TAKE_DESCRIPTION_FIXTURE, lenses: { ...TAKE_DESCRIPTION_FIXTURE.lenses, ego: unread } } }));
    const cameras = within(within(copyPanel()).getByRole("list", { name: "Cameras to correct" })).getAllByRole("listitem");
    expect(within(cameras[0]).getByText(`The take's head_camera_intrinsics.json cannot be used (${problem}), so this video would be left out.`).className).toContain("tone-warning");
    expect(within(cameras[0]).queryByText("Corrected with the take's own head_camera_intrinsics.json.")).toBeNull();
  });

  it("asks the backend for the cameras chosen, in the stored framing, with the encoder and the quality a station records at", async () => {
    const { backend } = await renderScreen();
    expect(select("Encoder").value).toBe("ffmpeg_h264");
    expect(field("Quality").value).toBe("12");
    expect(within(copyPanel()).getByText("Quality is the encoder's constant-quality factor, a whole number in plain digits: 1 is the best picture and the largest file, 51 the smallest file. A station records at 12, which is what a copy gets unless another is entered.")).toBeTruthy();
    fireEvent.click(startButton());
    await waitFor(() => expect(backend.startCopy).toHaveBeenCalledTimes(1));
    const request: CopyRequest = { take: TAKE_NAME, cameras: { head_cam: "ego" }, geometry: DEFAULT_GEOMETRY_FIXTURE, encoder: "ffmpeg_h264", quality: 12 };
    expect(backend.startCopy).toHaveBeenCalledWith("tok", request);
    // The job is the backend's: its words and its bar, with Cancel beside them, and no second copy meanwhile.
    const status = await within(copyPanel()).findByRole("group", { name: `Corrected copy of ${TAKE_NAME}` });
    expect(within(status).getByRole("status").textContent).toBe(`Corrected copy of ${TAKE_NAME}: Reading the take`);
    expect(whyHeld()).toBe("A corrected copy is being written: wait for it, or cancel it.");
    fireEvent.click(startButton());
    expect(backend.startCopy).toHaveBeenCalledTimes(1);
    fireEvent.click(within(status).getByRole("button", { name: "Cancel the copy" }));
    await waitFor(() => expect(backend.cancelCopy).toHaveBeenCalledTimes(1));
    expect(await within(status).findByText(`Corrected copy of ${TAKE_NAME}: Stopping`)).toBeTruthy();
  });

  it("sends the quality entered, the cameras ticked and the roles chosen", async () => {
    const { backend } = await renderScreen();
    const cameras = within(within(copyPanel()).getByRole("list", { name: "Cameras to correct" })).getAllByRole("listitem");
    fireEvent.click(within(cameras[1]).getByRole("checkbox", { name: "left_cam" }));
    fireEvent.change(within(cameras[1]).getByRole("combobox"), { target: { value: "wrist_right" } });
    fireEvent.change(field("Quality"), { target: { value: "23" } });
    fireEvent.change(select("Encoder"), { target: { value: "ffmpeg_h264_nvenc" } });
    // Another encoder has its own range and its own default: the number typed for the last one is let go of.
    expect(field("Quality").value).toBe("12");
    fireEvent.change(field("Quality"), { target: { value: "30" } });
    fireEvent.click(startButton());
    await waitFor(() => expect(backend.startCopy).toHaveBeenCalledTimes(1));
    expect(backend.startCopy.mock.calls[0][1]).toEqual({ take: TAKE_NAME, cameras: { head_cam: "ego", left_cam: "wrist_right" }, geometry: DEFAULT_GEOMETRY_FIXTURE, encoder: "ffmpeg_h264_nvenc", quality: 30 });
    // The role chosen for the copy is the role the views are made for.
    fireEvent.change(select("Camera"), { target: { value: "left_cam" } });
    await waitFor(() => expect(lastRequest(backend)).toMatchObject({ camera: "left_cam", role: "wrist_right" }));
    await settled();
  });

  it("holds the copy of a take that has no place for one, in the backend's sentence, and names no place", async () => {
    const why = "this take lies directly in the recording output and not in a session's folder, so there is no place beside a session for its copy; the rectify command can be told where to write one";
    const description = { ...TAKE_DESCRIPTION_FIXTURE, copy: { name: null, exists: false, problem: why } };
    const { backend } = await renderScreen(fakeTakeBackend({ description }));
    expect(within(copyPanel()).getByText("Writes the chosen videos again, corrected into the stored framing above, beside the take's session, never inside it. The take is only read, and a copy that is cancelled leaves nothing behind.")).toBeTruthy();
    expect(whyHeld()).toBe("This take lies directly in the recording output and not in a session's folder, so there is no place beside a session for its copy; the rectify command can be told where to write one.");
    expect(held(startButton())).toBe(true);
    fireEvent.click(startButton());
    expect(backend.startCopy).not.toHaveBeenCalled();
  });

  it("sends no quality for the encoder that has none to set, and says so", async () => {
    const { backend } = await renderScreen();
    fireEvent.change(select("Encoder"), { target: { value: "opencv_mp4v" } });
    expect(screen.queryByLabelText("Quality")).toBeNull();
    expect(within(copyPanel()).getByText("This encoder has no quality to set.")).toBeTruthy();
    fireEvent.click(startButton());
    await waitFor(() => expect(backend.startCopy).toHaveBeenCalledTimes(1));
    expect(backend.startCopy.mock.calls[0][1]).toMatchObject({ encoder: "opencv_mp4v", quality: null });
  });

  it("holds the copy, with the reason beside the button, for everything the backend would refuse", async () => {
    const options = { ...COPY_OPTIONS_FIXTURE, encoders: COPY_OPTIONS_FIXTURE.encoders.map((encoder) => (encoder.name === "ffmpeg_h264_nvenc" ? { ...encoder, problem: "the video encoder 'ffmpeg_h264_nvenc' needs ffmpeg, which was not found" } : encoder)) };
    const { backend } = await renderScreen(fakeTakeBackend({ options }));
    const cameras = within(within(copyPanel()).getByRole("list", { name: "Cameras to correct" })).getAllByRole("listitem");
    // A quality the encoder does not take, and one that is a number only to a program: it is read as written.
    for (const typed of ["52", "0", "-1", "12.5", "", " 30", "+30", "030", "3_0", "1e1", "0x1e", "\uff13\uff10", "30 "]) {
      fireEvent.change(field("Quality"), { target: { value: typed } });
      expect(whyHeld()).toBe("The quality must be a whole number from 1 to 51, written in plain digits.");
      fireEvent.click(startButton());
    }
    expect(backend.startCopy).not.toHaveBeenCalled();
    // What is typed is what is read: the field takes text, and shows the keyboard of digits.
    expect(field("Quality").type).toBe("text");
    expect(field("Quality").inputMode).toBe("numeric");
    for (const typed of ["1", "51", "30"]) {
      fireEvent.change(field("Quality"), { target: { value: typed } });
      expect(whyHeld()).toBe("");
    }
    // An encoder that cannot be used on the backend's computer, in the backend's words.
    expect(Array.from(select("Encoder").options).map((option) => option.textContent)).toEqual(["opencv_mp4v", "ffmpeg_h264", "ffmpeg_h264_nvenc (not available here)"]);
    fireEvent.change(select("Encoder"), { target: { value: "ffmpeg_h264_nvenc" } });
    expect(whyHeld()).toBe("The video encoder 'ffmpeg_h264_nvenc' needs ffmpeg, which was not found.");
    fireEvent.change(select("Encoder"), { target: { value: "ffmpeg_h264" } });
    // Two videos given one camera of the station.
    fireEvent.click(within(cameras[1]).getByRole("checkbox", { name: "left_cam" }));
    fireEvent.change(within(cameras[1]).getByRole("combobox"), { target: { value: "ego" } });
    expect(whyHeld()).toBe("Each of the station's cameras can be given to one video.");
    // The session's file is stamped for the other camera, which the copy would leave out.
    expect(within(cameras[1]).getByText("The take's head_camera_intrinsics.json was solved for camera head_cam, so this video would be left out: choose the role this camera filled when the take was recorded.")).toBeTruthy();
    // A video with no role.
    fireEvent.change(within(cameras[1]).getByRole("combobox"), { target: { value: "" } });
    expect(whyHeld()).toBe("Choose which of the station's cameras left_cam is.");
    expect(within(cameras[1]).getByText("Not chosen: the take's session keeps each camera's calibration under its role.")).toBeTruthy();
    // No video at all.
    fireEvent.click(within(cameras[1]).getByRole("checkbox", { name: "left_cam" }));
    fireEvent.click(within(cameras[0]).getByRole("checkbox", { name: "head_cam" }));
    expect(whyHeld()).toBe("Choose at least one camera.");
    expect(held(startButton())).toBe(true);
    fireEvent.click(startButton());
    expect(backend.startCopy).not.toHaveBeenCalled();
    await settled();
  });

  it("holds the copy when one is already there, and once this take's copy has been written", async () => {
    const there = { ...TAKE_DESCRIPTION_FIXTURE, copy: { name: COPY_NAME, exists: true, problem: null } };
    await renderScreen(fakeTakeBackend({ description: there }));
    expect(whyHeld()).toBe(`A corrected copy of this take is already there (${COPY_NAME}), and a copy is never replaced.`);
    cleanup();
    await renderScreen(fakeTakeBackend({ job: COPY_DONE_FIXTURE }));
    expect(whyHeld()).toBe(`A corrected copy of this take is already there (${COPY_NAME}), and a copy is never replaced.`);
    // What was written of each camera, with the backend's notes.
    const written = within(within(copyPanel()).getByRole("list", { name: "What was written of each camera" })).getAllByRole("listitem");
    expect(written[0].textContent).toContain("head_cam: 300 frames, 640 × 480 px, 96.4° across, 77.9° down.");
  });

  it("is held while another take's copy is being written, and shows that copy", async () => {
    await renderScreen(fakeTakeBackend({ job: { ...COPY_RUNNING_FIXTURE, take: "another_session/episode_0" } }));
    expect(whyHeld()).toBe("A corrected copy is being written: wait for it, or cancel it.");
    expect(within(copyPanel()).getByRole("group", { name: "Corrected copy of another_session/episode_0" })).toBeTruthy();
  });

  it("says in the backend's words why a copy was not started, and keeps the button in focus while it asks", async () => {
    const backend = fakeTakeBackend();
    await renderScreen(backend);
    let refuse: (reason: Error) => void = () => undefined;
    backend.startCopy.mockImplementationOnce(() => new Promise((_resolve, reject) => (refuse = reject)));
    startButton().focus();
    fireEvent.click(startButton());
    await waitFor(() => expect(startButton().textContent).toBe("Starting…"));
    expect(startButton().getAttribute("aria-busy")).toBe("true");
    expect(startButton().disabled).toBe(false);
    expect(document.activeElement).toBe(startButton());
    await act(async () => refuse(new SettingsHttpError("finish the take being recorded first", 409)));
    expect(within(copyPanel()).getByRole("alert").textContent).toBe("Not started: finish the take being recorded first.");
    expect(startButton().textContent).toBe("Write a corrected copy");
  });
});

describe("a take that cannot be read", () => {
  it("says why in the backend's words, and reads it again when asked", async () => {
    const backend = fakeTakeBackend();
    backend.take.mockRejectedValueOnce(new SettingsHttpError("that is not a recorded take", 404));
    render(<Screen backend={backend} plans={{}} onBack={vi.fn()} />);
    expect(await screen.findByText("Take unavailable: that is not a recorded take")).toBeTruthy();
    expect(within(region()).getAllByRole("status")[0].textContent).toBe("This take could not be read.");
    fireEvent.click(button("Read again"));
    await screen.findByRole("group", { name: "Frame" });
    expect(backend.take).toHaveBeenCalledTimes(2);
  });

  it("says when the take holds no camera to look through", async () => {
    render(<Screen backend={fakeTakeBackend({ description: { ...TAKE_DESCRIPTION_FIXTURE, cameras: [] } })} plans={{}} onBack={vi.fn()} />);
    expect(await screen.findByText("This take holds no camera video with frame times, so there is nothing to look through.")).toBeTruthy();
    expect(screen.queryByRole("slider", { name: "Frame" })).toBeNull();
  });

  it("drops what answers after the screen is gone", async () => {
    const backend = fakeTakeBackend();
    let describe: (value: typeof TAKE_DESCRIPTION_FIXTURE) => void = () => undefined;
    let refuse: (reason: Error) => void = () => undefined;
    backend.take.mockImplementationOnce(() => new Promise((resolve) => (describe = resolve)));
    const first = render(<Screen backend={backend} plans={{}} onBack={vi.fn()} />);
    first.unmount();
    await act(async () => describe(TAKE_DESCRIPTION_FIXTURE));
    backend.take.mockImplementationOnce(() => new Promise((_resolve, reject) => (refuse = reject)));
    const second = render(<Screen backend={backend} plans={{}} onBack={vi.fn()} />);
    second.unmount();
    await act(async () => refuse(new Error("too late")));
    expect(backend.frame).not.toHaveBeenCalled();
    // A frame on its way when the screen goes is abandoned too.
    let answer: () => void = () => undefined;
    backend.frame.mockImplementationOnce(() => new Promise<TakeFrame>((resolve) => (answer = () => resolve(TAKE_FRAME_FIXTURE))));
    const third = render(<Screen backend={backend} plans={{}} onBack={vi.fn()} />);
    await waitFor(() => expect(backend.frame).toHaveBeenCalledTimes(1));
    const signal = backend.frame.mock.calls[0][2] as AbortSignal;
    third.unmount();
    expect(signal.aborted).toBe(true);
    await act(async () => answer());
  });
});

describe("going to a take and back, in the rectification tool", () => {
  function renderDialog(takeBackend = fakeTakeBackend()) {
    const onClose = vi.fn();
    const backend = fakeRectificationBackend();
    render(<RectificationDialog onClose={onClose} controlToken="tok" operatorName="alex" backend={backend} takeBackend={takeBackend} />);
    return { onClose, backend, takeBackend };
  }
  /** Open the fixture take from the list. */
  async function openTake() {
    fireEvent.click(await screen.findByRole("button", { name: "Choose a take" }));
    fireEvent.click(await screen.findByRole("button", { name: `Folder ${TAKE_SESSION}` }));
    fireEvent.click(await screen.findByRole("button", { name: `Open take ${TAKE_NAME}` }));
    await screen.findByRole("group", { name: "Frame" });
  }
  const cards = () => document.querySelector(".settings-content-body[hidden]");

  it("puts the take's screen in the place of the camera cards, which keep what they hold, and takes focus there", async () => {
    const { takeBackend } = renderDialog();
    await screen.findByRole("region", { name: "Ego (head)" });
    // An unsaved change on a card, to come back to.
    fireEvent.click(within(screen.getByRole("region", { name: "Ego (head)" })).getByRole("checkbox", { name: "Correct this camera's picture" }));
    const before = (within(screen.getByRole("region", { name: "Ego (head)" })).getByRole("checkbox", { name: "Correct this camera's picture" }) as HTMLInputElement).checked;
    expect(screen.getByRole("button", { name: /^(Save|Saving…)$/ })).toBeTruthy();
    await openTake();
    expect(document.activeElement).toBe(region());
    // The cards are hidden, not gone, and the one Save for them is out of the way.
    expect(cards()).not.toBeNull();
    expect(screen.queryByRole("region", { name: "Ego (head)" })).toBeNull();
    expect(screen.queryByRole("button", { name: /^(Save|Saving…)$/ })).toBeNull();
    // The stored framing starts from what is saved for the head camera on this station.
    const saved = RECTIFICATION_FIXTURE.cameras[0].plan;
    await waitFor(() => expect(lastRequest(takeBackend).geometry.output_size_wh).toEqual(saved?.K === null ? saved.output_size_wh : DEFAULT_GEOMETRY_FIXTURE.output_size_wh));

    fireEvent.click(button("Back to the cameras"));
    expect(screen.queryByRole("region", { name: `Take ${TAKE_NAME}` })).toBeNull();
    expect(cards()).toBeNull();
    // Focus is back on the control that led to the take, and the card holds what it held.
    expect(document.activeElement).toBe(button(/^(Choose a take|Close the list of takes)$/));
    expect((within(screen.getByRole("region", { name: "Ego (head)" })).getByRole("checkbox", { name: "Correct this camera's picture" }) as HTMLInputElement).checked).toBe(before);
    expect(screen.getByRole("button", { name: /^(Save|Saving…)$/ })).toBeTruthy();
  });

  it("goes back to the cameras on Escape, one step, and only then closes the tool", async () => {
    const { onClose } = renderDialog();
    await screen.findByRole("region", { name: "Ego (head)" });
    await openTake();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("region", { name: `Take ${TAKE_NAME}` })).toBeNull();
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("opens the take a copy is being written of from the card, and shows that copy on both", async () => {
    const takeBackend = fakeTakeBackend({ job: COPY_RUNNING_FIXTURE });
    renderDialog(takeBackend);
    const card = await screen.findByRole("region", { name: "Recorded takes" });
    expect(await within(card).findByText(`Corrected copy of ${TAKE_NAME}: Writing head_cam: frame 120 of 300`)).toBeTruthy();
    fireEvent.click(within(card).getByRole("button", { name: "Open the take of that copy" }));
    await screen.findByRole("group", { name: "Frame" });
    expect(takeBackend.take).toHaveBeenCalledWith("tok", TAKE_NAME, expect.any(AbortSignal));
    expect(within(copyPanel()).getByText(`Corrected copy of ${TAKE_NAME}: Writing head_cam: frame 120 of 300`)).toBeTruthy();
  });

  it("on a station whose recordings may not be browsed, says so on the card and lists nothing, with the cameras as they were", async () => {
    const takeBackend = fakeTakeBackend({ browsingOff: BROWSING_OFF_FIXTURE });
    renderDialog(takeBackend);
    const card = await screen.findByRole("region", { name: "Recorded takes" });
    expect((await within(card).findByRole("note")).textContent).toBe(
      "Recordings cannot be browsed on this station; whoever looks after it turns that on by setting EGOCAP_RECORDINGS_ENABLED=1 where the backend is started.",
    );
    expect(within(card).queryByRole("button")).toBeNull();
    expect(takeBackend.takes).not.toHaveBeenCalled();
    expect(takeBackend.take).not.toHaveBeenCalled();
    // The tool's own work is untouched: the cameras' cards and their one Save.
    expect(await screen.findByRole("region", { name: "Ego (head)" })).toBeTruthy();
    expect(screen.getByRole("button", { name: /^(Save|Saving…)$/ })).toBeTruthy();
  });

  it("says in the backend's sentence why a copy was not started on a station that switched browsing off meanwhile", async () => {
    const takeBackend = fakeTakeBackend();
    render(<Screen backend={takeBackend} plans={{}} onBack={vi.fn()} />);
    await screen.findByRole("group", { name: "Frame" });
    takeBackend.state.browsingOff = BROWSING_OFF_FIXTURE;
    fireEvent.click(startButton());
    expect((await within(copyPanel()).findByRole("alert")).textContent).toBe(`Not started: ${BROWSING_OFF_FIXTURE}.`);
  });

  it("offers no way into takes without the control token", () => {
    const takeBackend = fakeTakeBackend();
    render(<RectificationDialog onClose={vi.fn()} controlToken={null} operatorName="alex" backend={fakeRectificationBackend()} takeBackend={takeBackend} />);
    expect(screen.queryByRole("region", { name: "Recorded takes" })).toBeNull();
    expect(takeBackend.copy).not.toHaveBeenCalled();
  });
});
