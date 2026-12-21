// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The guided glove calibration dialog: the operator's files and whose files are in use, each step as the glove software words it and started on the operator's word, a timed step's progress, cancelling, how a calibration ended and whether capture is back, and never leaving one running behind a closed dialog. */
import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from "vitest";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { COPY_FOLDER_LABEL, GIVEN_FILES_TITLE, TAKE_OUT_TITLE, copiedWords, downloadedWords, replaceQuestion, takeOutNote, GLOVE_CALIBRATION_NOTES, GLOVE_KEYS_NOTE, GLOVE_REFRESH_MS, READS_LOST_NOTE, GloveCalibrationDialog, NEW_OPERATOR_STEPS_TITLE, REAL_GLOVE_CALIBRATION_BACKEND, SOFTWARE_SAYS, newOperatorHint, outcomeLines, givenFileTooLarge, givenFilesNote, givenFilesSaved, savedHint, type GloveCalibrationDialogProps } from "./GloveCalibrationDialog";
import { GLOVE_FILE_MAX_BYTES, cancelGloveCalibration, confirmGloveStep, copyGloveFiles, fetchGloveFiles, fetchGloves, lookUpGloveFiles, saveInBrowser, sendGloveFiles, startGloveCalibration, type GloveState } from "./glovesApi";
import { CANCELLED, COMING_BACK, GLOVES_ELSEWHERE, GLOVES_LOADED, GLOVES_MISSING, KEPT, NOT_MCAL, NO_PAIR, RESTARTING, RIGHT_REFUSED, SAVED, STALE_STEP, TAKE_FIRST, fakeGloves, refusal, step, withRun, type FakeGloves } from "./glovesTestDoubles";
import { pendingTake } from "./recordingTestDoubles";
import { SECOND_PRESS_MS, pressTwiceWords } from "./secondPress";
import { SettingsHttpError } from "./settingsApi";
import { PendingTakesContext } from "./WaitingTake";

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

/** Let pending answers settle, then let `ms` pass. */
async function settle(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

async function renderDialog(backend: FakeGloves = fakeGloves(), overrides: Partial<GloveCalibrationDialogProps> = {}) {
  const props = { onClose: vi.fn(), controlToken: "tok" as string | null, operatorName: "Alex" as string | null, backend, ...overrides };
  const utils = render(<GloveCalibrationDialog {...props} />);
  await settle();
  return { ...utils, props, backend };
}

/** Have the backend's next read answer with `next`, and wait for that read. */
async function becomes(backend: FakeGloves, next: GloveState) {
  backend.state = next;
  await settle(GLOVE_REFRESH_MS);
}

const dialog = () => screen.getByRole("dialog", { name: "Glove calibration" });
const button = (name: string | RegExp) => within(dialog()).getByRole("button", { name });
const held = (control: HTMLElement) => control.getAttribute("aria-disabled") === "true";
const line = () => within(dialog()).getByRole("region", { name: "Current step" });
const stepsOf = (side: string) => within(within(dialog()).getByRole("region", { name: `${side} glove` })).queryAllByRole("listitem").map((item) => item.textContent);
const filesOf = () => Object.fromEntries(Array.from(dialog().querySelectorAll(".glovecal-files > div")).map((row) => [row.querySelector("dt")?.textContent, row.querySelector("dd")?.textContent]));
/** The operator each read named, in order. */
const readFor = (backend: FakeGloves) => (backend.read as Mock).mock.calls.map(([, operator]) => operator);
/** What the tool says of whose calibration capture runs with, when it says it. */
const runsWith = () => Array.from(dialog().querySelectorAll(".settings-note")).map((note) => note.textContent ?? "").filter((said) => /Capture runs/.test(said));
const ALEX_FILES = "Alex_left.mcal and Alex_right.mcal";
const NO_PAIR_FOR_SAM = "there is no glove calibration for Sam; open Glove calibration under Settings, Devices to make one";

describe("before a calibration", () => {
  it("names the operator, the files looked for and what is in use, and says in the backend's words why none is", async () => {
    await renderDialog();
    expect(within(dialog()).getByRole("region", { name: "Glove calibration for Alex" })).toBeTruthy();
    expect(filesOf()).toEqual({ "Files for this operator": `${ALEX_FILES} — none to load`, "In use now": "no glove calibration file" });
    const problem = within(dialog()).getAllByRole("status").map((said) => said.textContent);
    expect(problem).toEqual(["There is no glove calibration for Alex; open Glove calibration under Settings, Devices to make one."]);
    expect(button("Start calibration")).toBeTruthy();
    expect(runsWith()).toEqual([]);
  });

  it("says a loaded pair is in use and whose it is, and offers to calibrate again", async () => {
    await renderDialog(fakeGloves(GLOVES_LOADED));
    expect(filesOf()).toEqual({ "Files for this operator": `${ALEX_FILES} — found`, "In use now": `${ALEX_FILES} — for Alex` });
    expect(runsWith()).toEqual(["✓ Capture runs with this operator's glove calibration."]);
    expect(button("Calibrate again")).toBeTruthy();
    expect(within(dialog()).queryAllByRole("status")).toEqual([]);
  });

  it("says in a word whether the operator's files were found when last looked for, and nothing while that is not known", async () => {
    const { backend } = await renderDialog(fakeGloves(GLOVES_LOADED));
    expect(filesOf()["Files for this operator"]).toBe(`${ALEX_FILES} — found`);
    await becomes(backend, GLOVES_MISSING);
    expect(filesOf()["Files for this operator"]).toBe(`${ALEX_FILES} — none to load`);
    await becomes(backend, { ...GLOVES_MISSING, found: null, problem: null });
    expect(filesOf()["Files for this operator"]).toBe(ALEX_FILES);
  });

  it("shows the operator by name, and the name as the backend writes it into files only where the files are named", async () => {
    const files = { left: "Jos.e9-_left.mcal", right: "Jos.e9-_right.mcal" };
    const { backend } = await renderDialog(fakeGloves({ ...GLOVES_LOADED, operator: "José", in_use: "José", expected: files, loaded: files }), { operatorName: "José" });
    const card = within(dialog()).getByRole("region", { name: "Glove calibration for José" });
    expect(card.querySelector("h3")?.textContent).toBe("Glove calibration for José");
    expect(filesOf()).toEqual({ "Files for this operator": "Jos.e9-_left.mcal and Jos.e9-_right.mcal — found", "In use now": "Jos.e9-_left.mcal and Jos.e9-_right.mcal — for José" });
    // Outside the two rows that name files, the tool never shows the name in that form, and never sends it.
    const rows = Array.from(card.querySelectorAll(".glovecal-files dd")).map((row) => row.textContent ?? "");
    expect(rows.reduce((rest, row) => rest.replace(row, ""), dialog().textContent ?? "")).not.toContain("Jos.e9-");
    expect(backend.lookUp).toHaveBeenCalledWith("tok", "José");
    expect(readFor(backend)).toEqual(["José"]);
  });

  it("says whose calibration capture runs with while it runs for another operator, and when this operator's is loaded", async () => {
    await renderDialog(fakeGloves(GLOVES_ELSEWHERE), { operatorName: "Sam" });
    expect(within(dialog()).getByRole("region", { name: "Glove calibration for Sam" })).toBeTruthy();
    expect(filesOf()).toEqual({ "Files for this operator": "Sam_left.mcal and Sam_right.mcal — found", "In use now": `${ALEX_FILES} — for Alex` });
    expect(runsWith()).toEqual(["Capture runs with Alex's glove calibration. Sam's is loaded when Sam next records; the cameras and tracking restart for it."]);
    // Sam has a pair of their own to make again, whatever capture runs with.
    expect(button("Calibrate again")).toBeTruthy();
  });

  it("says capture runs with no glove calibration while it runs for nobody yet", async () => {
    await renderDialog(fakeGloves({ ...GLOVES_ELSEWHERE, in_use: null, loaded: null }), { operatorName: "Sam" });
    expect(filesOf()["In use now"]).toBe("no glove calibration file");
    expect(runsWith()).toEqual(["Capture runs with no glove calibration. Sam's is loaded when Sam next records; the cameras and tracking restart for it."]);
  });

  it("says capture runs for another operator who has no calibration either", async () => {
    await renderDialog(fakeGloves({ ...GLOVES_ELSEWHERE, loaded: null }), { operatorName: "Sam" });
    expect(runsWith()).toEqual(["Capture runs for Alex, with no glove calibration. Sam's is loaded when Sam next records; the cameras and tracking restart for it."]);
  });

  it("promises no files to an operator who has none to load or whose files were not looked for yet, and offers them a first calibration", async () => {
    const { backend } = await renderDialog(fakeGloves({ ...GLOVES_ELSEWHERE, found: false, problem: NO_PAIR_FOR_SAM }), { operatorName: "Sam" });
    expect(runsWith()).toEqual(["Capture runs with Alex's glove calibration."]);
    expect(within(dialog()).getAllByRole("status").map((said) => said.textContent)).toEqual(["There is no glove calibration for Sam; open Glove calibration under Settings, Devices to make one."]);
    // The files in use are Alex's: they do not make Sam someone who calibrates again.
    expect(button("Start calibration")).toBeTruthy();
    await becomes(backend, { ...GLOVES_ELSEWHERE, found: null });
    expect(filesOf()["Files for this operator"]).toBe("Sam_left.mcal and Sam_right.mcal");
    expect(runsWith()).toEqual(["Capture runs with Alex's glove calibration."]);
    expect(button("Start calibration")).toBeTruthy();
  });

  it("shows the backend's sentence for files that stay loaded although the capture server could not say what it has", async () => {
    await renderDialog(fakeGloves({ ...GLOVES_LOADED, found: null, note: KEPT }));
    const notes = within(dialog()).getAllByRole("status").map((said) => said.textContent);
    expect(notes).toEqual(["The capture server could not say which glove calibration files it has now (it did not answer in time); capture keeps the files it loaded, and the capture server is asked again."]);
    // What is loaded is still this operator's; only whether the files are there now is not known.
    expect(filesOf()).toEqual({ "Files for this operator": ALEX_FILES, "In use now": `${ALEX_FILES} — for Alex` });
    expect(runsWith()).toEqual(["✓ Capture runs with this operator's glove calibration."]);
    expect(button("Calibrate again")).toBeTruthy();
  });

  it("shows a file a glove refused once, under what stands in the way, as the backend words it", async () => {
    await renderDialog(fakeGloves({ ...GLOVES_LOADED, problem: RIGHT_REFUSED, hands: { left: null, right: RIGHT_REFUSED } }));
    const refusals = within(dialog()).getAllByRole("status").map((said) => said.textContent);
    expect(refusals).toEqual(["The right glove did not accept Alex_right.mcal: a file made for another glove is refused this way; calibrate the gloves again with the gloves this station uses."]);
    expect(runsWith()).toEqual([]);
  });

  it("leaves a sentence that begins with a file's name as it was sent", async () => {
    const gone = "Alex_left.mcal is no longer in the glove calibration folder, so takes cannot keep a copy; calibrate the gloves again or put it back";
    await renderDialog(fakeGloves({ ...GLOVES_LOADED, problem: gone }));
    expect(within(dialog()).getByRole("status").textContent).toBe(`${gone}.`);
  });

  it("says what capture is doing for the gloves, and that a change of files waits for a take", async () => {
    const waiting = "the glove calibration for Alex is not loaded yet: finish the take being recorded first; capture then restarts for it";
    await renderDialog(fakeGloves({ ...GLOVES_MISSING, found: true, problem: waiting, waiting, capture: RESTARTING, capture_running: false }));
    expect(within(dialog()).getByRole("status").textContent).toBe("The glove calibration for Alex is not loaded yet: finish the take being recorded first; capture then restarts for it.");
    expect(within(dialog()).getByText("Capture is restarting to load the operator's glove calibration.")).toBeTruthy();
  });

  it("says what a calibration does to the station before it is started", async () => {
    await renderDialog();
    const notes = within(within(dialog()).getByRole("region", { name: "Before you start" })).getAllByRole("term").map((term) => term.textContent);
    expect(notes).toEqual(GLOVE_CALIBRATION_NOTES.map(([title]) => title));
    expect(notes).toEqual(["The cameras and tracking pause meanwhile", "Both gloves are saved together", "The steps are the glove software's own"]);
    // What it says of the words stays true of a step the station renames.
    expect(GLOVE_CALIBRATION_NOTES[2][1]).toBe(
      "Each step's instruction is shown as the glove software gives it, so it matches the glove maker's manual. Where this station names a step in its own words, that name leads the step and the glove software's instruction is shown under it, marked as the software's.",
    );
  });

  it("tells a new operator, over Start, whose name a calibration is saved under and what to do after it", async () => {
    await renderDialog(fakeGloves(GLOVES_ELSEWHERE), { operatorName: "Sam" });
    const card = within(dialog()).getByRole("region", { name: "Glove calibration for Sam" });
    expect(card.querySelector(".glovecal-new-operator")?.textContent).toBe(
      "New operator: the calibration is saved under the operator name in the recording panel, now Sam. Set your own name there before you calibrate. After the calibration, record your first take to apply it.",
    );
    expect(newOperatorHint("Sam", true)).toBe(card.querySelector(".glovecal-new-operator")?.textContent);
    // It comes before the button it is about.
    const hint = card.querySelector(".glovecal-new-operator") as HTMLElement;
    expect(hint.compareDocumentPosition(button("Calibrate again")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("promises no take that applies a calibration at a station whose capture loads none", async () => {
    await renderDialog(fakeGloves({ ...GLOVES_MISSING, uses_gloves: false, in_use: null, current: false, found: null, problem: null }));
    expect(dialog().querySelector(".glovecal-new-operator")?.textContent).toBe(
      "New operator: the calibration is saved under the operator name in the recording panel, now Alex. Set your own name there before you calibrate.",
    );
  });

  it("lists a new operator's three steps before a calibration is started, the name first", async () => {
    await renderDialog();
    const before = within(dialog()).getByRole("region", { name: "Before you start" });
    expect(NEW_OPERATOR_STEPS_TITLE).toBe("Setting up glove calibration (new operators)");
    expect(within(before).getByRole("heading", { name: NEW_OPERATOR_STEPS_TITLE })).toBeTruthy();
    expect(within(within(before).getByRole("list", { name: NEW_OPERATOR_STEPS_TITLE })).getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      "Set your own operator name in the recording panel. The calibration is saved under that name.",
      "Do the glove calibration here: press Start calibration and follow each step.",
      "Record your first take. This applies the calibration to your gloves: the cameras and tracking restart to load it, then press Record again.",
    ]);
  });

  it("lists no take that applies a calibration at a station whose capture loads none: the steps end with the calibration", async () => {
    await renderDialog(fakeGloves({ ...GLOVES_MISSING, uses_gloves: false, in_use: null, current: false, found: null, problem: null }));
    expect(within(dialog()).getByText(/does not run the glove plugin, so it loads no glove calibration/)).toBeTruthy();
    const listed = within(within(dialog()).getByRole("list", { name: NEW_OPERATOR_STEPS_TITLE })).getAllByRole("listitem").map((item) => item.textContent);
    expect(listed).toEqual([
      "Set your own operator name in the recording panel. The calibration is saved under that name.",
      "Do the glove calibration here: press Start calibration and follow each step.",
    ]);
    expect(dialog().textContent).not.toMatch(/Record your first take|applies the calibration/);
  });

  it("holds Start where the backend could not save the result, and says who can change that", async () => {
    const { backend } = await renderDialog(fakeGloves({ ...GLOVES_MISSING, can_save: false }));
    expect(held(button("Start calibration"))).toBe(true);
    fireEvent.click(button("Start calibration"));
    await settle();
    expect(backend.start).not.toHaveBeenCalled();
    expect(within(dialog()).getByText(/the backend was not told where the glove calibration files are kept/)).toBeTruthy();
  });

  it("says that a station without the glove plugin loads no calibration, and still lets one be made", async () => {
    await renderDialog(fakeGloves({ ...GLOVES_MISSING, uses_gloves: false, in_use: null, current: false, found: null, problem: null }));
    expect(within(dialog()).getByText(/does not run the glove plugin/)).toBeTruthy();
    // Nothing is said of whose calibration capture runs with: it runs with nobody's, for good.
    expect(runsWith()).toEqual([]);
    expect(held(button("Start calibration"))).toBe(false);
  });

  it("names no files for an operator whose name is too long to name any", async () => {
    const long = "Blake".repeat(25);
    const tooLong = `the operator name "${long}" is too long to name glove calibration files: a name can have up to 122 letters from A to Z, digits and "_", or about 24 letters of an alphabet such as Greek or Cyrillic, or about 20 characters of Chinese, Japanese or Korean script; shorten the name`;
    await renderDialog(fakeGloves({ ...GLOVES_LOADED, operator: long, current: false, expected: null, found: false, problem: tooLong }), { operatorName: long });
    expect(filesOf()["Files for this operator"]).toBe("none can be named");
    expect(within(dialog()).getByRole("status").textContent).toBe(`T${tooLong.slice(1)}.`);
    expect(runsWith()).toEqual(["Capture runs with Alex's glove calibration."]);
  });

  it("has the operator's files looked for as it opens, without holding a button or changing who capture runs for", async () => {
    const { backend } = await renderDialog(fakeGloves(GLOVES_ELSEWHERE), { operatorName: "Sam" });
    expect((backend.lookUp as Mock).mock.calls).toEqual([["tok", "Sam"]]);
    expect(held(button("Calibrate again")) || held(button("Look for the files again"))).toBe(false);
    // The reads show what the look found, and capture still runs for whoever recorded last.
    expect(filesOf()["In use now"]).toBe(`${ALEX_FILES} — for Alex`);
    expect(backend.start).not.toHaveBeenCalled();
  });

  it("shows the state all the same when the look as it opens is refused", async () => {
    const backend = fakeGloves(GLOVES_LOADED);
    backend.lookUp = vi.fn(async () => {
      throw new SettingsHttpError("the backend did not answer in time");
    });
    await renderDialog(backend);
    expect(filesOf()["In use now"]).toBe(`${ALEX_FILES} — for Alex`);
    expect(within(dialog()).queryByRole("alert")).toBeNull();
  });

  it("has the files looked for again on the operator's word, with the operator's name, and shows what was found", async () => {
    const { backend } = await renderDialog();
    backend.state = GLOVES_LOADED;
    fireEvent.click(button("Look for the files again"));
    await settle();
    expect((backend.lookUp as Mock).mock.calls).toEqual([
      ["tok", "Alex"],
      ["tok", "Alex"],
    ]);
    expect(filesOf()["Files for this operator"]).toBe(`${ALEX_FILES} — found`);
  });

  it("says what to enter while the control token or the operator's name is missing, and asks the backend nothing", async () => {
    const tokenless = await renderDialog(fakeGloves(), { controlToken: null });
    expect(within(dialog()).getByText("Enter the control token in the recording panel to use this tool.")).toBeTruthy();
    expect(tokenless.backend.read).not.toHaveBeenCalled();
    expect(tokenless.backend.lookUp).not.toHaveBeenCalled();
    cleanup();
    // Every call names the operator it is about, so without a name there is none to make.
    const nameless = await renderDialog(fakeGloves(), { operatorName: "  " });
    expect(within(dialog()).getByText(/^Enter the operator name in the recording panel to use this tool/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Start calibration" })).toBeNull();
    await settle(GLOVE_REFRESH_MS * 2);
    expect(nameless.backend.read).not.toHaveBeenCalled();
    expect(nameless.backend.lookUp).not.toHaveBeenCalled();
  });

  it("says the status is unavailable when the first read fails, and reads again when asked", async () => {
    const backend = fakeGloves();
    backend.read = vi.fn(async () => {
      throw new SettingsHttpError("the gloves are not available yet", 503);
    });
    await renderDialog(backend);
    expect(within(dialog()).getByText(/The gloves' status is unavailable: the gloves are not available yet/)).toBeTruthy();
    backend.read = vi.fn(async () => GLOVES_LOADED);
    fireEvent.click(button("Read again"));
    await settle();
    expect(filesOf()["In use now"]).toBe(`${ALEX_FILES} — for Alex`);
  });

  it("keeps what it shows when a later read fails, and takes the next one that answers", async () => {
    const { backend } = await renderDialog(fakeGloves(GLOVES_LOADED));
    const answering = backend.read;
    backend.read = vi.fn(async () => {
      throw new SettingsHttpError("the backend did not answer in time");
    });
    await settle(GLOVE_REFRESH_MS);
    expect(filesOf()["In use now"]).toBe(`${ALEX_FILES} — for Alex`);
    backend.read = answering;
    await becomes(backend, GLOVES_MISSING);
    expect(filesOf()["In use now"]).toBe("no glove calibration file");
  });
});

describe("starting", () => {
  it("starts a calibration for the operator, says the cameras pause, and never puts focus on Cancel", async () => {
    const { backend } = await renderDialog();
    button("Start calibration").focus();
    fireEvent.click(button("Start calibration"));
    await settle();
    expect(backend.start).toHaveBeenCalledWith("tok", "Alex");
    expect(line().textContent).toContain("Pausing the cameras and tracking, then starting the glove software…");
    // Start went away with its press: focus is back on the dialog, not on the one button left, which cancels.
    expect(document.activeElement).toBe(dialog());
    expect(screen.queryByRole("button", { name: "Ready" })).toBeNull();
    expect(stepsOf("Left")).toEqual([]);
  });

  it("shows the backend's refusal of a start beside the button, with the state it sent, and starts nothing", async () => {
    const { backend } = await renderDialog();
    backend.refuse = refusal(TAKE_FIRST, 409, GLOVES_LOADED);
    fireEvent.click(button("Start calibration"));
    await settle();
    expect(within(dialog()).getByRole("alert").textContent).toBe("Finish the take being recorded first.");
    expect(filesOf()["In use now"]).toBe(`${ALEX_FILES} — for Alex`);
    expect(screen.queryByRole("region", { name: "Current step" })).toBeNull();
    // The sentence goes with the next change.
    fireEvent.click(button("Look for the files again"));
    await settle();
    expect(within(dialog()).queryByRole("alert")).toBeNull();
  });

  it("holds the button while the start is on its way, without disabling it, and sends one start for two presses", async () => {
    const { backend } = await renderDialog();
    let answer: (state: GloveState) => void = () => undefined;
    backend.start = vi.fn(() => new Promise<GloveState>((resolve) => (answer = resolve)));
    const start = button("Start calibration");
    start.focus();
    fireEvent.click(start);
    fireEvent.click(start);
    await settle();
    expect(backend.start).toHaveBeenCalledTimes(1);
    expect(button("Starting…")).toBe(start);
    expect(held(start) && !(start as HTMLButtonElement).disabled && document.activeElement === start).toBe(true);
    await act(async () => answer(withRun({ phase: "starting", step: null, offered: [] })));
    expect(line()).toBeTruthy();
  });
});

describe("a step", () => {
  it("shows the glove software's instruction word for word, where the operator is, and how to start it", async () => {
    await renderDialog(fakeGloves(withRun({})));
    expect(line().querySelector(".glovecal-instruction")?.textContent).toBe("Make a fist and hold it.");
    expect(line().querySelector(".glovecal-where")?.textContent).toBe("Left glove, step 2 of 3: Fist. Press Ready once you are holding the pose.");
    // The steps offered so far, by the software's own names; the one still to come is counted, not named.
    expect(stepsOf("Left")).toEqual(["✓Flat handdone", "●Fistnow"]);
    expect(within(within(dialog()).getByRole("region", { name: "Left glove" })).getByText("1 more step to come.")).toBeTruthy();
    expect(within(dialog()).getByRole("region", { name: "Left glove" }).querySelector('[aria-current="step"]')?.textContent).toBe("●Fistnow");
    expect(within(within(dialog()).getByRole("region", { name: "Right glove" })).getByText("Starts after the left glove.")).toBeTruthy();
  });

  it("leads a step the station renames with the station's name, names it so everywhere, and keeps the glove software's instruction under it as the software's", async () => {
    const software = "Touch your knuckles with your thumb";
    const station = "Touch your inner knuckle with your thumb";
    const instruction = "Move your thumb to the base of your little finger and extend it outwards repeatedly";
    const renamed = step("left", 3, { count: 8, title: station, software_title: software, instruction });
    const before = step("left", 2, { count: 8, software_title: "Thumb to fingertips" });
    await renderDialog(fakeGloves(withRun({ step: renamed, offered: [before, renamed] })));
    expect(line().querySelector(".glovecal-instruction")?.textContent).toBe(station);
    expect(SOFTWARE_SAYS).toBe("The glove software says:");
    expect(line().querySelector(".glovecal-software")?.textContent).toBe(`The glove software says: ${instruction}`);
    expect(line().querySelector(".glovecal-where")?.textContent).toBe(`Left glove, step 4 of 8: ${station}. Press Ready once you are holding the pose.`);
    expect(stepsOf("Left")).toEqual(["✓Thumb to fingertipsdone", `●${station}now`]);
    // The glove software's own name for the step is shown nowhere.
    expect(dialog().textContent).not.toContain(software);
  });

  it("leads every other step with the glove software's instruction and marks nothing, whether or not the backend sends the software's name", async () => {
    for (const sent of [{}, { software_title: "Fist" }]) {
      await renderDialog(fakeGloves(withRun({ step: step("left", 1, sent), offered: [step("left", 0), step("left", 1, sent)] })));
      expect(line().querySelector(".glovecal-instruction")?.textContent).toBe("Make a fist and hold it.");
      expect(line().querySelector(".glovecal-software")).toBeNull();
      expect(line().querySelector(".glovecal-where")?.textContent).toBe("Left glove, step 2 of 3: Fist. Press Ready once you are holding the pose.");
      cleanup();
    }
  });

  it("hands focus to Ready when a step waits, and sends that step's token on the operator's press", async () => {
    const { backend } = await renderDialog(fakeGloves(withRun({})));
    expect(document.activeElement).toBe(button("Ready"));
    fireEvent.click(button("Ready"));
    await settle();
    expect(backend.confirm).toHaveBeenCalledWith("tok", "Alex", "c1", "left-1");
    expect(backend.confirm).toHaveBeenCalledTimes(1);
  });

  it("starts nothing by itself: a waiting step stays until the operator presses", async () => {
    const { backend } = await renderDialog(fakeGloves(withRun({})));
    await settle(GLOVE_REFRESH_MS * 20);
    expect(backend.confirm).not.toHaveBeenCalled();
    expect(line().querySelector(".glovecal-instruction")?.textContent).toBe("Make a fist and hold it.");
  });

  it("keeps Ready focused and held while the press is on its way, and sends it once", async () => {
    const { backend } = await renderDialog(fakeGloves(withRun({})));
    let answer: (state: GloveState) => void = () => undefined;
    backend.confirm = vi.fn(() => new Promise<GloveState>((resolve) => (answer = resolve)));
    const ready = button("Ready");
    fireEvent.click(ready);
    fireEvent.click(ready);
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(1);
    expect(button("Starting…")).toBe(ready);
    expect(held(ready) && document.activeElement === ready).toBe(true);
    // Cancel is held too while a press is on its way: one change at a time.
    expect(held(button("Cancel"))).toBe(true);
    await act(async () => answer(withRun({ step: step("left", 2), offered: [step("left", 0), step("left", 1), step("left", 2)] })));
    expect(line().querySelector(".glovecal-instruction")?.textContent).toBe("Touch your thumb to each fingertip in turn.");
    expect(button("Ready")).toBe(ready);
  });

  it("shows the backend's refusal of a step that is no longer the one waiting, and the step that is", async () => {
    const { backend } = await renderDialog(fakeGloves(withRun({})));
    const moved = withRun({ step: step("left", 2), offered: [step("left", 0), step("left", 1), step("left", 2)] });
    backend.refuse = refusal(STALE_STEP, 409, moved);
    fireEvent.click(button("Ready"));
    await settle();
    expect(within(line()).getByRole("alert").textContent).toBe("That step is no longer the one waiting for you; the page shows the current step.");
    expect(line().querySelector(".glovecal-instruction")?.textContent).toBe("Touch your thumb to each fingertip in turn.");
    expect(stepsOf("Left")).toEqual(["✓Flat handdone", "✓Fistdone", "●Thumb to fingertipsnow"]);
  });

  it("says how a timed movement and a movement with only an estimate are started", async () => {
    const timed = step("left", 1, { mode: "motion", duration_seconds: 5 });
    const { backend } = await renderDialog(fakeGloves(withRun({ step: timed, offered: [step("left", 0), timed] })));
    expect(line().querySelector(".glovecal-where")?.textContent).toBe("Left glove, step 2 of 3: Fist. Press Ready, then keep moving: the glove is read for 5 seconds.");
    const estimated = step("left", 1, { continuous: true, estimated_seconds: 2.5 });
    await becomes(backend, withRun({ step: estimated, offered: [step("left", 0), estimated] }));
    expect(line().querySelector(".glovecal-where")?.textContent).toBe("Left glove, step 2 of 3: Fist. Press Ready as you begin the movement. The glove software allows about 2.5 seconds for it.");
  });

  it("shows a step the software gave no name by its number", async () => {
    const unnamed = step("left", 1, { title: "" });
    await renderDialog(fakeGloves(withRun({ step: unnamed, offered: [step("left", 0), unnamed] })));
    expect(line().querySelector(".glovecal-where")?.textContent).toBe("Left glove, step 2 of 3. Press Ready once you are holding the pose.");
    expect(stepsOf("Left")).toEqual(["✓Flat handdone", "●Step 2now"]);
  });

  it("shows the progress of a timed step in seconds and as a meter, with no Ready to press", async () => {
    const timed = step("left", 1, { mode: "motion", duration_seconds: 5 });
    const run = { phase: "capturing_step", step: timed, offered: [step("left", 0), timed] };
    const { backend } = await renderDialog(fakeGloves(withRun({ ...run, elapsed_seconds: 2 })));
    const meter = within(line()).getByRole("progressbar", { name: "Progress of this step" }) as HTMLProgressElement;
    expect([meter.value, meter.max]).toEqual([2, 5]);
    expect(line().querySelector(".glovecal-progress span")?.textContent).toBe("3 seconds left of 5 seconds");
    expect(screen.queryByRole("button", { name: "Ready" })).toBeNull();
    expect(line().querySelector(".glovecal-where")?.textContent).toBe("Left glove, step 2 of 3: Fist.");
    await becomes(backend, withRun({ ...run, elapsed_seconds: 4.25 }));
    expect(line().querySelector(".glovecal-progress span")?.textContent).toBe("0.8 seconds left of 5 seconds");
    // A reading past the end, or none yet, never shows a negative time or an overfull meter.
    await becomes(backend, withRun({ ...run, elapsed_seconds: 9 }));
    expect(line().querySelector(".glovecal-progress span")?.textContent).toBe("0 seconds left of 5 seconds");
    await becomes(backend, withRun({ ...run, elapsed_seconds: null }));
    expect((within(line()).getByRole("progressbar") as HTMLProgressElement).value).toBe(0);
    await becomes(backend, withRun({ ...run, step: { ...timed, duration_seconds: 1 }, elapsed_seconds: 0 }));
    expect(line().querySelector(".glovecal-progress span")?.textContent).toBe("1 second left of 1 second");
  });

  it("says a pose is being read, without a meter, while a step with no duration is captured", async () => {
    await renderDialog(fakeGloves(withRun({ phase: "capturing_step" })));
    expect(line().querySelector(".glovecal-where")?.textContent).toBe("Left glove, step 2 of 3: Fist. The glove is being read.");
    expect(within(line()).queryByRole("progressbar")).toBeNull();
  });

  it("puts focus back on the dialog when Ready goes away, and on Ready again when the next step waits", async () => {
    const { backend } = await renderDialog(fakeGloves(withRun({})));
    expect(document.activeElement).toBe(button("Ready"));
    await becomes(backend, withRun({ phase: "capturing_step" }));
    expect(document.activeElement).toBe(dialog());
    await becomes(backend, withRun({ step: step("left", 2), offered: [step("left", 0), step("left", 1), step("left", 2)] }));
    expect(document.activeElement).toBe(button("Ready"));
  });

  it("leaves focus where the operator put it when the next step waits", async () => {
    const { backend } = await renderDialog(fakeGloves(withRun({ phase: "capturing_step" })));
    button("Cancel").focus();
    await becomes(backend, withRun({}));
    expect(document.activeElement).toBe(button("Cancel"));
  });

  it("moves on to the right glove, with the left glove's steps all done", async () => {
    const offered = [step("left", 0), step("left", 1), step("left", 2), step("right", 0)];
    await renderDialog(fakeGloves(withRun({ step: step("right", 0), offered })));
    expect(line().querySelector(".glovecal-where")?.textContent).toBe("Right glove, step 1 of 3: Flat hand. Press Ready once you are holding the pose.");
    expect(stepsOf("Left")).toEqual(["✓Flat handdone", "✓Fistdone", "✓Thumb to fingertipsdone"]);
    expect(stepsOf("Right")).toEqual(["●Flat handnow"]);
    expect(within(within(dialog()).getByRole("region", { name: "Right glove" })).getByText("2 more steps to come.")).toBeTruthy();
  });

  it("says which gloves were found while it looks for them, and what it is doing between steps", async () => {
    const { backend } = await renderDialog(fakeGloves(withRun({ phase: "connecting", step: null, offered: [], gloves: ["left"] })));
    expect(line().querySelector(".glovecal-instruction")?.textContent).toBe("Looking for the gloves…");
    expect(within(dialog()).getByRole("region", { name: "Left glove" }).querySelector(".glovecal-hand-state")?.textContent).toBe("found");
    expect(within(dialog()).getByRole("region", { name: "Right glove" }).querySelector(".glovecal-hand-state")?.textContent).toBe("not found yet");
    await becomes(backend, withRun({ phase: "saving", step: null }));
    expect(line().querySelector(".glovecal-instruction")?.textContent).toBe("Saving both gloves' calibration…");
    expect(stepsOf("Left")).toEqual(["✓Flat handdone", "✓Fistdone"]);
    await becomes(backend, withRun({ phase: "stopping", step: null }));
    expect(line().querySelector(".glovecal-instruction")?.textContent).toBe("Stopping…");
    expect(held(button("Cancelling…"))).toBe(true);
    // A phase a newer backend names is said to be working, never guessed at; so is a wait with no step in it.
    await becomes(backend, withRun({ phase: "verifying", step: null }));
    expect(line().querySelector(".glovecal-instruction")?.textContent).toBe("Working…");
    await becomes(backend, withRun({ phase: "awaiting_step", step: null }));
    expect(line().querySelector(".glovecal-instruction")?.textContent).toBe("Working…");
    expect(screen.queryByRole("button", { name: "Ready" })).toBeNull();
  });
});

describe("the S and A keys", () => {
  /** Press one key once, the way the keyboard does: on whatever has focus. */
  const once = (key: string, init: KeyboardEventInit = {}) => fireEvent.keyDown(document.activeElement ?? document.body, { key, ...init });
  /** Use a key as an operator does: S twice in quick succession, which is how every start is made; A and W once. */
  const press = (key: string, init: KeyboardEventInit = {}) => {
    once(key, init);
    if (key === "s") once(key, init);
  };
  /** How often the backend was asked to start a calibration, to start a step and to cancel. */
  const asked = (backend: FakeGloves) => [(backend.start as Mock).mock.calls.length, (backend.confirm as Mock).mock.calls.length, (backend.cancel as Mock).mock.calls.length];
  /** The keys drawn in the dialog, each with the button it comes straight after. */
  const keysBeside = () => Array.from(dialog().querySelectorAll("kbd.take-key")).map((key) => [key.previousElementSibling?.textContent, key.textContent]);
  const waitingStep = () => fakeGloves(withRun({}));
  const readStep = () => fakeGloves(withRun({ phase: "capturing_step", step: step("left", 1, { mode: "motion", duration_seconds: 6 }), elapsed_seconds: 1 }));

  it("shows S beside Ready and A beside Cancel, and says under them that no key stops a step", async () => {
    await renderDialog(waitingStep());
    expect(keysBeside()).toEqual([
      ["Ready", "s"],
      ["Cancel", "a"],
    ]);
    expect([button("Ready").getAttribute("aria-keyshortcuts"), button("Cancel").getAttribute("aria-keyshortcuts")]).toEqual(["s", "a"]);
    expect(GLOVE_KEYS_NOTE).toBe("With your hands in the gloves: Press S twice for Ready. A cancels. A step ends by itself, so no key stops one.");
    expect(GLOVE_KEYS_NOTE).toContain(pressTwiceWords("for Ready"));
    expect(line().querySelector(".glovecal-keys")?.textContent).toBe(GLOVE_KEYS_NOTE);
  });

  it("shows only A while a step is being read, since Ready is not there to press", async () => {
    await renderDialog(readStep());
    expect(keysBeside()).toEqual([["Cancel", "a"]]);
    // The note stands through every step, so the two presses are known before Ready comes back.
    expect(line().querySelector(".glovecal-keys")?.textContent).toBe(GLOVE_KEYS_NOTE);
  });

  it("starts no step on one press of S, says at Ready that a second press does, and starts the step on that press", async () => {
    const { backend } = await renderDialog(waitingStep());
    once("s");
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
    expect(line().querySelector(".take-key-again")?.textContent).toBe("Press S again for Ready");
    once("s");
    await settle();
    expect(asked(backend)).toEqual([0, 1, 0]);
    expect(line().querySelector(".take-key-again")).toBeNull();
  });

  it("starts no step when the second press comes too late, is the key held down, or finds another step waiting", async () => {
    const { backend } = await renderDialog(waitingStep());
    once("s");
    await settle(SECOND_PRESS_MS);
    expect(line().querySelector(".take-key-again")).toBeNull();
    once("s");
    for (let n = 0; n < 4; n += 1) once("s", { repeat: true });
    // The step that waited was started from elsewhere and the next one waits: the first press was for the other.
    await becomes(backend, withRun({ step: step("left", 2), offered: [step("left", 0), step("left", 1), step("left", 2)] }));
    once("s");
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
    expect(line().querySelector(".take-key-again")?.textContent).toBe("Press S again for Ready");
  });

  it("starts no calibration on one press of S on the first screen, and says there that a second press starts", async () => {
    const { backend } = await renderDialog();
    once("s");
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
    expect(dialog().querySelector(".take-key-again")?.textContent).toBe("Press S again to start");
    expect(dialog().querySelector(".take-key-twice")).toBeNull();
    await settle(SECOND_PRESS_MS);
    expect(dialog().querySelector(".take-key-again")).toBeNull();
    expect(dialog().querySelector(".take-key-twice")?.textContent).toBe("Press S twice to start");
    once("s");
    once("s");
    await settle();
    expect(asked(backend)).toEqual([1, 0, 0]);
  });

  it("starts a step on one click of Ready, or on Enter with focus on it, and cancels on one press of A", async () => {
    const { backend } = await renderDialog(waitingStep());
    expect(document.activeElement).toBe(button("Ready"));
    fireEvent.click(button("Ready"));
    await settle();
    expect(asked(backend)).toEqual([0, 1, 0]);
    once("a");
    await settle();
    expect(asked(backend)).toEqual([0, 1, 1]);
  });

  it("starts the waiting step on S, with that step's token, as Ready does", async () => {
    const { backend } = await renderDialog(waitingStep());
    press("s");
    await settle();
    expect(backend.confirm).toHaveBeenCalledWith("tok", "Alex", "c1", "left-1");
    expect(asked(backend)).toEqual([0, 1, 0]);
  });

  it("keeps focus on Ready when a step waits, so Enter starts it as before", async () => {
    await renderDialog(waitingStep());
    expect(document.activeElement).toBe(button("Ready"));
  });

  it("does nothing on S while a step is being read or the gloves are looked for", async () => {
    const { backend } = await renderDialog(readStep());
    press("s");
    await becomes(backend, withRun({ phase: "connecting", step: null, offered: [] }));
    press("s");
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
  });

  it("cancels the calibration on A while a step waits and while one is read, as Cancel does", async () => {
    for (const backend of [waitingStep(), readStep()]) {
      await renderDialog(backend);
      press("a");
      await settle();
      expect(backend.cancel).toHaveBeenCalledWith("tok", "Alex", "c1");
      expect(asked(backend)).toEqual([0, 0, 1]);
      expect(within(dialog()).getByRole("region", { name: "Last calibration" }).querySelector(".glovecal-instruction")?.textContent).toBe("The calibration was cancelled.");
      cleanup();
    }
  });

  it("does nothing on W, whatever the calibration is doing", async () => {
    for (const backend of [fakeGloves(), waitingStep(), readStep()]) {
      await renderDialog(backend);
      press("w");
      await settle();
      expect(asked(backend)).toEqual([0, 0, 0]);
      cleanup();
    }
  });

  it("starts a calibration on S where Start calibration is the button that waits, and shows the key beside it", async () => {
    const { backend } = await renderDialog();
    expect(keysBeside()).toEqual([["Start calibration", "s"]]);
    expect(dialog().querySelector(".take-key-twice")?.textContent).toBe("Press S twice to start");
    expect(dialog().querySelector(".take-key-twice")?.previousElementSibling?.textContent).toBe("s");
    expect(button("Start calibration").getAttribute("aria-keyshortcuts")).toBe("s");
    press("a");
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
    press("s");
    await settle();
    expect(backend.start).toHaveBeenCalledWith("tok", "Alex");
    expect(asked(backend)).toEqual([1, 0, 0]);
    expect(line().textContent).toContain("Pausing the cameras and tracking");
  });

  it.each([
    ["saved", SAVED, "Calibrate again"],
    ["failed", "the glove software did not complete the calibration; nothing was saved", "Try again"],
    ["cancelled", CANCELLED, "Try again"],
  ] as const)("starts no calibration on S on the screen that says a calibration was %s: only its button does", async (phase, message, label) => {
    // The last step waits and S starts it, as it started every step before it.
    const { backend } = await renderDialog(waitingStep());
    press("s");
    await settle();
    expect(asked(backend)).toEqual([0, 1, 0]);
    // The calibration ends; the tool leads with how, and offers to calibrate again.
    await becomes(backend, withRun({ phase, active: false, step: null, message, capture_back: true }, { ...GLOVES_LOADED }));
    expect(within(dialog()).getByRole("region", { name: "Last calibration" })).toBeTruthy();
    // One press too many, or a second press on the last step: nothing is started and capture is not given up.
    press("s");
    press("s");
    await settle();
    expect(asked(backend)).toEqual([0, 1, 0]);
    // The button shows no key and names none, and still starts a calibration when it is pressed.
    expect(keysBeside()).toEqual([]);
    expect(button(label).getAttribute("aria-keyshortcuts")).toBeNull();
    fireEvent.click(button(label));
    await settle();
    expect(asked(backend)).toEqual([1, 1, 0]);
  });

  it("starts no calibration on S for the rest of an opening that followed one, also after its result is no longer the newest", async () => {
    const { backend } = await renderDialog(waitingStep());
    await becomes(backend, withRun({ phase: "cancelled", active: false, step: null, message: CANCELLED }));
    // Another browser's calibration came and went meanwhile: this opening shows no result at its head any more.
    await becomes(backend, withRun({ id: "c2", phase: "cancelled", active: false, step: null, message: CANCELLED }));
    expect(within(dialog()).queryByRole("region", { name: "Last calibration" })).toBeNull();
    press("s");
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
    expect(keysBeside()).toEqual([]);
  });

  it("starts nothing on S where Start is held because the result could not be saved, and shows no key there", async () => {
    const { backend } = await renderDialog(fakeGloves({ ...GLOVES_MISSING, can_save: false }));
    expect(keysBeside()).toEqual([]);
    press("s");
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
  });

  it("sends one change however the keys are pressed while it is on its way, as the held buttons do", async () => {
    const backend = waitingStep();
    (backend.confirm as Mock).mockImplementation(() => new Promise(() => {}));
    await renderDialog(backend);
    press("s");
    press("s");
    press("a");
    expect(asked(backend)).toEqual([0, 1, 0]);
  });

  it("cancels nothing on A while the calibration is already stopping", async () => {
    const { backend } = await renderDialog(fakeGloves(withRun({ phase: "stopping", step: null })));
    expect(held(button("Cancelling…"))).toBe(true);
    press("a");
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
  });

  it("takes no key with a modifier held, on key repeat, or while a text field or the 3D view has the keyboard", async () => {
    const { backend } = await renderDialog(waitingStep());
    for (const how of [{ ctrlKey: true }, { metaKey: true }, { altKey: true }, { shiftKey: true }, { repeat: true }]) {
      press("s", how);
      press("a", how);
    }
    for (const tag of ["input", "iframe"]) {
      const elsewhere = dialog().appendChild(document.createElement(tag));
      elsewhere.focus();
      expect(document.activeElement).toBe(elsewhere);
      press("s");
      press("a");
      elsewhere.remove();
    }
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
  });

  /** One key event on what has focus, as the browser acts on it: an Enter that is not cancelled clicks a button. */
  const nativeEnter = (init: KeyboardEventInit = {}) => {
    const target = document.activeElement ?? document.body;
    if (fireEvent.keyDown(target, { key: "Enter", ...init })) fireEvent.click(target);
  };
  const releaseEnter = async () => {
    fireEvent.keyUp(document.activeElement ?? document.body, { key: "Enter" });
    await settle();
  };
  /** The steps the dialog is offered one after another, each with its own token. */
  const stepAt = (index: number) => withRun({ step: step("left", index), offered: [step("left", 0), step("left", 1), step("left", 2)] });

  it("starts one step for one held Enter, however the key repeats across the next prompt, and the next press starts the next", async () => {
    const backend = fakeGloves(stepAt(0));
    await renderDialog(backend);
    nativeEnter();
    await settle();
    // The next prompt appears and Ready has focus again, while the same key is still down and repeating.
    await becomes(backend, stepAt(1));
    expect(document.activeElement).toBe(button("Ready"));
    nativeEnter({ repeat: true });
    nativeEnter({ repeat: true });
    await becomes(backend, stepAt(2));
    nativeEnter({ repeat: true });
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(1);
    expect(backend.confirm).toHaveBeenCalledWith("tok", "Alex", "c1", "left-0");
    // Released: a new press is a new step, and it names the step then offered.
    await releaseEnter();
    nativeEnter();
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(2);
    expect(backend.confirm).toHaveBeenLastCalledWith("tok", "Alex", "c1", "left-2");
  });

  it("ignores the click a held Space makes on release, and starts the next step on the press after", async () => {
    const backend = fakeGloves(stepAt(1));
    await renderDialog(backend);
    fireEvent.keyDown(button("Ready"), { key: " ", repeat: true });
    fireEvent.keyUp(button("Ready"), { key: " " });
    fireEvent.click(button("Ready"));
    await settle();
    expect(backend.confirm).not.toHaveBeenCalled();
    fireEvent.click(button("Ready"));
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(1);
  });

  it("starts a step on a click of Ready only once for a pointer held down, and S does not repeat", async () => {
    const backend = fakeGloves(stepAt(0));
    await renderDialog(backend);
    fireEvent.pointerDown(button("Ready"));
    await settle(2000);
    expect(backend.confirm).not.toHaveBeenCalled();
    fireEvent.pointerUp(button("Ready"));
    fireEvent.click(button("Ready"));
    await becomes(backend, stepAt(1));
    // S held across the next prompt: its repeats are no presses, so even its second press never comes.
    once("s");
    for (let n = 0; n < 6; n += 1) once("s", { repeat: true });
    await settle(SECOND_PRESS_MS);
    expect(backend.confirm).toHaveBeenCalledTimes(1);
  });

  /** A Space held on Ready and released: its repeat, then the release, which the browser may follow with a click. */
  const holdSpace = () => {
    fireEvent.keyDown(button("Ready"), { key: " ", repeat: true });
    fireEvent.keyUp(button("Ready"), { key: " " });
  };

  it("lets a fresh click work after a held Space's release was lost with the window's focus", async () => {
    const backend = fakeGloves(stepAt(0));
    await renderDialog(backend);
    holdSpace();
    fireEvent.blur(window);
    fireEvent.click(button("Ready"));
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(1);
  });

  it("never gates a pointer click, repeats of an unrelated key, or an unrelated key's release", async () => {
    const backend = fakeGloves(stepAt(0));
    await renderDialog(backend);
    holdSpace();
    fireEvent.click(button("Ready"), { detail: 1 });
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(1);
    await becomes(backend, stepAt(1));
    // Neither a repeat of another key nor its release is a hold of Space or ends one.
    expect(fireEvent.keyDown(button("Ready"), { key: "x", repeat: true })).toBe(true);
    fireEvent.keyUp(button("Ready"), { key: "x" });
    fireEvent.click(button("Ready"));
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(2);
  });

  it("swallows the click of a held Space's release once, and a fresh Enter after it starts the next step", async () => {
    const backend = fakeGloves(stepAt(1));
    await renderDialog(backend);
    fireEvent.keyDown(button("Ready"), { key: " ", repeat: true });
    // Enter pressed fresh while Space is still held: its activation is its own.
    nativeEnter();
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(1);
    await becomes(backend, stepAt(2));
    fireEvent.keyUp(button("Ready"), { key: " " });
    fireEvent.click(button("Ready"));
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(1);
    await settle(1);
    nativeEnter();
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(2);
    expect(backend.confirm).toHaveBeenLastCalledWith("tok", "Alex", "c1", "left-2");
  });

  it("starts a step on a fresh Space while Enter is held, and still ignores Enter's repeats", async () => {
    const backend = fakeGloves(stepAt(1));
    await renderDialog(backend);
    nativeEnter({ repeat: true });
    // Space pressed and released fresh: it clicks on release.
    fireEvent.keyDown(button("Ready"), { key: " " });
    fireEvent.keyUp(button("Ready"), { key: " " });
    fireEvent.click(button("Ready"));
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(1);
    await becomes(backend, stepAt(2));
    nativeEnter({ repeat: true });
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(1);
    await releaseEnter();
    nativeEnter();
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(2);
  });

  it("does not let an earlier hold's delayed reset clear a newer hold", async () => {
    const backend = fakeGloves(stepAt(1));
    await renderDialog(backend);
    holdSpace();
    // A second hold begins before the first one's reset has run; that reset must leave it alone.
    fireEvent.keyDown(button("Ready"), { key: " ", repeat: true });
    await settle();
    fireEvent.keyUp(button("Ready"), { key: " " });
    fireEvent.click(button("Ready"));
    await settle();
    expect(backend.confirm).not.toHaveBeenCalled();
    await settle(1);
    fireEvent.click(button("Ready"));
    await settle();
    expect(backend.confirm).toHaveBeenCalledTimes(1);
  });

  it("warns that a silent backend cancels the calibration, and drops the warning once it answers", async () => {
    const backend = fakeGloves(stepAt(0));
    await renderDialog(backend);
    (backend.read as Mock).mockRejectedValueOnce(new Error("offline"));
    await settle(GLOVE_REFRESH_MS);
    expect(within(line()).getByRole("alert").textContent).toBe(READS_LOST_NOTE);
    // The step stays shown, as before.
    expect(button("Ready")).toBeTruthy();
    await settle(GLOVE_REFRESH_MS);
    expect(within(line()).queryByRole("alert")).toBeNull();
  });

  it("shows why the backend cancelled a calibration whose page stopped asking after it", async () => {
    const gone = "the calibration was cancelled because the page that started it stopped answering; nothing was saved, and the calibration there was before stays";
    const backend = fakeGloves(stepAt(0));
    await renderDialog(backend);
    await becomes(backend, withRun({ phase: "cancelled", active: false, step: null, message: gone }));
    const ended = within(dialog()).getByRole("region", { name: "Last calibration" });
    expect(ended.querySelector(".glovecal-instruction")?.textContent).toBe("The calibration was cancelled because the page that started it stopped answering.");
  });

  it("presses neither Ready nor Cancel under the question the tool asks before it closes over its calibration", async () => {
    // A calibration this dialog started, waiting at a step.
    const backend = fakeGloves();
    await renderDialog(backend);
    fireEvent.click(button("Start calibration"));
    await settle();
    await becomes(backend, withRun({}));
    fireEvent.click(button("Close"));
    expect(within(dialog()).getByRole("group", { name: "Cancel the calibration and close?" })).toBeTruthy();
    press("s");
    press("a");
    press("w");
    await settle();
    expect(asked(backend)).toEqual([1, 0, 0]);
    // The operator keeps calibrating: S is Ready's again.
    fireEvent.click(button("Keep calibrating"));
    press("s");
    await settle();
    expect(asked(backend)).toEqual([1, 1, 0]);
  });

  it("takes no key before the token and the operator's name are entered", async () => {
    const { backend } = await renderDialog(fakeGloves(), { controlToken: null });
    for (const key of ["s", "w", "a"]) press(key);
    await settle();
    expect(asked(backend)).toEqual([0, 0, 0]);
  });

  it("keeps the three keys from a listener the page added for them", async () => {
    const page = vi.fn();
    window.addEventListener("keydown", page);
    const { backend } = await renderDialog(waitingStep());
    for (const key of ["s", "s", "w", "a"]) fireEvent.keyDown(window, { key });
    window.removeEventListener("keydown", page);
    expect(page).not.toHaveBeenCalled();
    // S started the step; W did nothing; A found the change still on its way.
    expect(asked(backend)).toEqual([0, 1, 0]);
  });
});

describe("a take that holds the recorder", () => {
  it("shows the take that has a calibration refused with the page's buttons for it, over Start, and sends the page's Discard", async () => {
    const take = pendingTake();
    const page = { takes: [take], lastResult: null, blockedReason: null, recover: vi.fn(async () => ({ outcome: "ok" as const, reason: null })), discard: vi.fn(async () => ({ outcome: "ok" as const, reason: null })) };
    const backend = fakeGloves();
    render(
      <PendingTakesContext.Provider value={page}>
        <GloveCalibrationDialog onClose={vi.fn()} controlToken="tok" operatorName="Alex" backend={backend} />
      </PendingTakesContext.Provider>,
    );
    await settle();
    // The recorder holds the take, so the backend refuses the calibration in its own sentence.
    backend.refuse = refusal("an interrupted take is waiting; recover or discard it on the recording page first");
    const waiting = within(dialog()).getByRole("region", { name: "Take holding the recorder" });
    expect(waiting.compareDocumentPosition(button("Start calibration")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    // This tool records no take: what the take holds back here is the calibration, and the tool says so.
    expect(within(waiting).getByText("No glove calibration starts until this take is recovered or discarded. These are the recording page's own buttons for it.")).toBeTruthy();
    fireEvent.click(button("Start calibration"));
    await settle();
    expect(within(dialog()).getByRole("alert").textContent).toBe("An interrupted take is waiting; recover or discard it on the recording page first.");
    // The question opens over the tool; S does not start a calibration under it, and Escape keeps the take and the tool.
    fireEvent.click(within(waiting).getByRole("button", { name: "Discard take 1" }));
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "s" });
    fireEvent.keyDown(document.activeElement ?? document.body, { key: "s" });
    await settle();
    expect(backend.start).toHaveBeenCalledTimes(1);
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Discard take 1" }));
    expect(page.discard).toHaveBeenCalledWith(take);
    await settle();
  });

  it("starts no calibration, by key or by button, while a Recover it sent for the waiting take is on its way", async () => {
    const take = pendingTake({ phase: "SEALED", recoverable: true, recoverNote: "Recover runs the checks on this take and finishes it." });
    let answer: (reply: { outcome: "ok"; reason: null }) => void = () => undefined;
    const page = { takes: [take], lastResult: null, blockedReason: null, recover: vi.fn(() => new Promise<{ outcome: "ok"; reason: null }>((resolve) => (answer = resolve))), discard: vi.fn(async () => ({ outcome: "ok" as const, reason: null })) };
    const backend = fakeGloves();
    render(
      <PendingTakesContext.Provider value={page}>
        <GloveCalibrationDialog onClose={vi.fn()} controlToken="tok" operatorName="Alex" backend={backend} />
      </PendingTakesContext.Provider>,
    );
    await settle();
    fireEvent.click(button("Recover take 1"));
    expect(held(button("Start calibration"))).toBe(true);
    fireEvent.keyDown(document.body, { key: "s" });
    fireEvent.keyDown(document.body, { key: "s" });
    fireEvent.click(button("Start calibration"));
    await settle();
    expect(backend.start).not.toHaveBeenCalled();
    await act(async () => answer({ outcome: "ok", reason: null }));
    expect(held(button("Start calibration"))).toBe(false);
    fireEvent.click(button("Start calibration"));
    await settle();
    expect(backend.start).toHaveBeenCalledTimes(1);
  });

  it("shows nothing of it without a page around or while no take holds the recorder", async () => {
    await renderDialog();
    expect(within(dialog()).queryByRole("region", { name: "Take holding the recorder" })).toBeNull();
  });
});

describe("how a calibration ends", () => {
  const FAILED = "the glove software did not complete the calibration (the worker did not respond within 20 s; it may be blocked inside the SDK); nothing was saved, and the calibration there was before stays";
  const RETRYING = "capture is coming back after the glove calibration; the capture server cannot be reached; trying again";
  const last = () => within(dialog()).getByRole("region", { name: "Last calibration" });
  const lines = () => [last().querySelector(".glovecal-instruction")?.textContent, last().querySelector(".glovecal-where")?.textContent];

  /** A dialog that watched a calibration run, then end as `ended` says, with capture as `base` has it. */
  async function watched(ended: Parameters<typeof withRun>[0], base: GloveState = GLOVES_MISSING) {
    const rendered = await renderDialog(fakeGloves(withRun({})));
    await becomes(rendered.backend, withRun({ active: false, step: null, capture_back: base.capture_running, ...ended }, base));
    return rendered;
  }

  it("leads with the outcome in the backend's words, then what it means, then how capture stands", async () => {
    const { backend } = await watched({ phase: "saved", message: SAVED }, { ...GLOVES_LOADED, capture: COMING_BACK, capture_running: false });
    expect(last().className).toBe("glovecal-line glovecal-line--saved");
    expect(lines()).toEqual(["Alex's glove calibration is saved for both gloves.", "Capture loads it whenever Alex records. Capture is coming back after the glove calibration."]);
    expect(button("Calibrate again")).toBeTruthy();
    // Once a capture session runs again, it says so in as many words.
    await becomes(backend, { ...backend.state, capture: null, capture_running: true });
    expect(lines()[1]).toBe("Capture loads it whenever Alex records. The cameras and tracking are back.");
  });

  /** What the saved screen says to do next; null when it says nothing. */
  const next = () => last().querySelector(".glovecal-next")?.textContent ?? null;

  it("tells an operator capture does not run for yet to record a first take, which loads the saved calibration", async () => {
    const SAVED_FOR_SAM = "Sam's glove calibration is saved for both gloves; capture loads it whenever Sam records";
    const rendered = await renderDialog(fakeGloves(withRun({}, GLOVES_ELSEWHERE)), { operatorName: "Sam" });
    await becomes(rendered.backend, withRun({ active: false, step: null, capture_back: true, phase: "saved", message: SAVED_FOR_SAM }, GLOVES_ELSEWHERE));
    expect(lines()[0]).toBe("Sam's glove calibration is saved for both gloves.");
    expect(next()).toBe("Next: record your first take as Sam to apply it. The first press of Record restarts the cameras and tracking to load your calibration; press Record again when they are back.");
    expect(savedHint("Sam", false)).toBe(next());
  });

  it("tells the operator capture already runs for that the next take is recorded with the saved calibration", async () => {
    await watched({ phase: "saved", message: SAVED }, GLOVES_LOADED);
    expect(next()).toBe("Capture runs for Alex already, so it comes back with this calibration and your next take is recorded with it.");
    expect(savedHint("Alex", true)).toBe(next());
  });

  it("says nothing of a next take after a calibration that was not saved, or at a station whose capture loads none", async () => {
    await watched({ phase: "cancelled", message: CANCELLED });
    expect(next()).toBeNull();
    cleanup();
    await watched({ phase: "saved", message: SAVED }, { ...GLOVES_LOADED, uses_gloves: false });
    expect(lines()[0]).toBe("Alex's glove calibration is saved for both gloves.");
    expect(next()).toBeNull();
  });

  it("says the cameras and tracking are back only while a capture session runs", async () => {
    const ended = withRun({ phase: "cancelled", active: false, step: null, message: CANCELLED, capture_back: false });
    const { backend } = await watched({ phase: "cancelled", message: CANCELLED }, { ...GLOVES_MISSING, capture_running: true });
    expect(lines()[1]).toBe("Nothing was saved, and the calibration there was before stays. The cameras and tracking are back.");
    // Capture that does not come up: the backend's sentence, with the reason and that it is trying again.
    await becomes(backend, { ...ended, capture: RETRYING, capture_running: false });
    expect(lines()[1]).toBe("Nothing was saved, and the calibration there was before stays. Capture is coming back after the glove calibration; the capture server cannot be reached; trying again.");
    // Capture that nobody is asking for any more: said to be not running, never to be on its way.
    await becomes(backend, { ...ended, capture: null, capture_running: false });
    expect(lines()[1]).toBe("Nothing was saved, and the calibration there was before stays. The cameras and tracking are not running; the page's status line says why.");
    expect(dialog().textContent).not.toMatch(/starting again|are back/);
  });

  it("cancels on the operator's press and says nothing was saved", async () => {
    const { backend } = await renderDialog(fakeGloves(withRun({})));
    fireEvent.click(button("Cancel"));
    await settle();
    expect(backend.cancel).toHaveBeenCalledWith("tok", "Alex", "c1");
    expect(last().className).toBe("glovecal-line glovecal-line--ended");
    expect(lines()).toEqual(["The calibration was cancelled.", "Nothing was saved, and the calibration there was before stays. Capture is coming back after the glove calibration."]);
    expect(button("Try again")).toBeTruthy();
    expect(CANCELLED).toContain("nothing was saved");
  });

  it("says a failed calibration in the backend's words, never cutting the reason it quotes, and offers to try again", async () => {
    const { backend } = await watched({ phase: "failed", message: FAILED });
    expect(lines()).toEqual([
      "The glove software did not complete the calibration (the worker did not respond within 20 s; it may be blocked inside the SDK).",
      "Nothing was saved, and the calibration there was before stays. The cameras and tracking are back.",
    ]);
    fireEvent.click(button("Try again"));
    await settle();
    expect(backend.start).toHaveBeenCalledWith("tok", "Alex");
    expect(line()).toBeTruthy();
  });

  it("says a calibration that was saved and cannot be loaded as a failed one, in the backend's words, and offers to try again", async () => {
    const unusable = "Alex's glove calibration was saved, but it cannot be loaded: the capture server does not accept Alex_left.mcal: an empty file, a link or a file it cannot read is never loaded; calibrate the gloves again";
    await watched({ phase: "failed", message: unusable }, { ...GLOVES_MISSING, problem: unusable.slice(unusable.indexOf("the capture server")) });
    expect(last().className).toBe("glovecal-line glovecal-line--ended");
    expect(lines()).toEqual([
      "Alex's glove calibration was saved, but it cannot be loaded: the capture server does not accept Alex_left.mcal: an empty file, a link or a file it cannot read is never loaded.",
      "Calibrate the gloves again. The cameras and tracking are back.",
    ]);
    expect(filesOf()["Files for this operator"]).toBe(`${ALEX_FILES} — none to load`);
    expect(button("Try again")).toBeTruthy();
  });

  it("shows a sentence with nothing to cut whole, and says a calibration ended when the backend gives no sentence", async () => {
    const { backend } = await watched({ phase: "failed", message: TAKE_FIRST });
    expect(lines()).toEqual(["Finish the take being recorded first.", "The cameras and tracking are back."]);
    await becomes(backend, withRun({ phase: "cancelled", active: false, step: null, message: null, capture_back: true }));
    expect(lines()[0]).toBe("The calibration ended.");
  });

  it("cuts the outcome from what follows at the first semicolon outside brackets only", () => {
    expect(outcomeLines("one; two; three")).toEqual(["One.", "Two; three."]);
    expect(outcomeLines("held (a; b) still; then (c; d) went")).toEqual(["Held (a; b) still.", "Then (c; d) went."]);
    expect(outcomeLines("no cut here")).toEqual(["No cut here.", null]);
    expect(outcomeLines("a stray ) bracket; and on")).toEqual(["A stray ) bracket.", "And on."]);
    expect(outcomeLines("semicolon;without a space")).toEqual(["Semicolon;without a space.", null]);
  });

  it("does not put a calibration that ended before the tool was opened at its head", async () => {
    await renderDialog(fakeGloves(withRun({ phase: "cancelled", active: false, step: null, message: CANCELLED, capture_back: true }, GLOVES_LOADED)));
    expect(within(dialog()).queryByRole("region", { name: "Last calibration" })).toBeNull();
    // Nor does it offer to try that one again: the operator's pair stands.
    expect(button("Calibrate again")).toBeTruthy();
  });
});

describe("closing", () => {
  it("closes at once when no calibration it started is running, by the button, Escape or the backdrop", async () => {
    const { props } = await renderDialog();
    fireEvent.click(button("Close"));
    fireEvent.keyDown(window, { key: "Escape" });
    fireEvent.click(document.querySelector(".settings-backdrop") as HTMLElement);
    expect(props.onClose).toHaveBeenCalledTimes(3);
    expect(props.backend.cancel).not.toHaveBeenCalled();
  });

  it("asks before closing over a calibration it started, and goes on when the operator keeps calibrating", async () => {
    const { props, backend } = await renderDialog();
    fireEvent.click(button("Start calibration"));
    await settle();
    await becomes(backend, withRun({}));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).not.toHaveBeenCalled();
    const question = within(dialog()).getByRole("group", { name: "Cancel the calibration and close?" });
    expect(within(question).getByRole("alert").textContent).toBe("Closing cancels the calibration. Nothing is saved, and the cameras and tracking come back.");
    expect(document.activeElement).toBe(within(question).getByRole("button", { name: "Keep calibrating" }));
    fireEvent.click(within(question).getByRole("button", { name: "Keep calibrating" }));
    expect(props.onClose).not.toHaveBeenCalled();
    expect(button("Close")).toBeTruthy();
    expect(backend.cancel).not.toHaveBeenCalled();
    expect(line().querySelector(".glovecal-instruction")?.textContent).toBe("Make a fist and hold it.");
  });

  it("cancels the calibration it started when it is closed all the same, in a request that outlives the page", async () => {
    const { props, backend, unmount } = await renderDialog();
    fireEvent.click(button("Start calibration"));
    await settle();
    await becomes(backend, withRun({}));
    fireEvent.click(button("Close"));
    fireEvent.click(button("Cancel and close"));
    expect(props.onClose).toHaveBeenCalledTimes(1);
    // The page takes the dialog away on that.
    unmount();
    expect(backend.cancel).toHaveBeenCalledWith("tok", "Alex", "c1", true);
    expect(backend.cancel).toHaveBeenCalledTimes(1);
  });

  it("cancels the calibration it started when the page itself goes away, once", async () => {
    const { backend, unmount } = await renderDialog();
    fireEvent.click(button("Start calibration"));
    await settle();
    await becomes(backend, withRun({}));
    window.dispatchEvent(new Event("pagehide"));
    expect(backend.cancel).toHaveBeenCalledWith("tok", "Alex", "c1", true);
    unmount();
    expect(backend.cancel).toHaveBeenCalledTimes(1);
  });

  it("does not cancel a calibration it did not start, nor one of its own that has ended", async () => {
    const found = await renderDialog(fakeGloves(withRun({})));
    fireEvent.click(button("Close"));
    expect(found.props.onClose).toHaveBeenCalledTimes(1);
    found.unmount();
    expect(found.backend.cancel).not.toHaveBeenCalled();

    const own = await renderDialog();
    fireEvent.click(button("Start calibration"));
    await settle();
    await becomes(own.backend, withRun({ phase: "saved", active: false, step: null, message: SAVED, capture_back: true }, GLOVES_LOADED));
    fireEvent.click(button("Close"));
    expect(own.props.onClose).toHaveBeenCalledTimes(1);
    own.unmount();
    window.dispatchEvent(new Event("pagehide"));
    expect(own.backend.cancel).not.toHaveBeenCalled();
  });

  it("goes away quietly when the cancel on the way out is refused", async () => {
    const { backend, unmount } = await renderDialog();
    fireEvent.click(button("Start calibration"));
    await settle();
    backend.cancel = vi.fn(async () => {
      throw new SettingsHttpError("the backend did not answer in time");
    });
    unmount();
    await settle();
    expect(backend.cancel).toHaveBeenCalledTimes(1);
  });
});

describe("naming the operator", () => {
  it("names the page's operator, as the page has the name, in every call it makes", async () => {
    const { backend, unmount } = await renderDialog(fakeGloves(GLOVES_ELSEWHERE), { operatorName: " Sam " });
    expect(backend.lookUp).toHaveBeenCalledWith("tok", "Sam");
    fireEvent.click(button("Calibrate again"));
    await settle();
    expect(backend.start).toHaveBeenCalledWith("tok", "Sam");
    await becomes(backend, withRun({}, GLOVES_ELSEWHERE));
    fireEvent.click(button("Ready"));
    await settle();
    expect(backend.confirm).toHaveBeenCalledWith("tok", "Sam", "c1", "left-1");
    unmount();
    expect(backend.cancel).toHaveBeenCalledWith("tok", "Sam", "c1", true);
    expect(readFor(backend).length).toBeGreaterThan(1);
    expect(new Set(readFor(backend))).toEqual(new Set(["Sam"]));
  });

  it("reads for the operator the page has now when the name changes under it", async () => {
    const { backend, props, rerender } = await renderDialog(fakeGloves(GLOVES_LOADED));
    rerender(<GloveCalibrationDialog {...props} operatorName="Sam" />);
    await settle();
    expect(readFor(backend)).toEqual(["Alex", "Sam"]);
    expect((backend.lookUp as Mock).mock.calls.map(([, operator]) => operator)).toEqual(["Alex", "Sam"]);
  });
});

describe("keeping the calibration going", () => {
  it("names the calibration it shows in every read while one runs, and none otherwise", async () => {
    const { backend } = await renderDialog();
    await settle(GLOVE_REFRESH_MS);
    expect(backend.watched.every((watch) => watch === null)).toBe(true);
    await becomes(backend, withRun({}));
    await settle(GLOVE_REFRESH_MS * 3);
    // The read that found it could not name it yet; every read after does.
    expect(backend.watched.slice(-3)).toEqual(["c1", "c1", "c1"]);
    await becomes(backend, withRun({ phase: "cancelled", active: false, step: null, message: CANCELLED }));
    await settle(GLOVE_REFRESH_MS * 2);
    expect(backend.watched[backend.watched.length - 1]).toBeNull();
  });

  it("reads again an interval after each answer, and stops when it is closed", async () => {
    const { backend, unmount } = await renderDialog();
    const before = (backend.read as ReturnType<typeof vi.fn>).mock.calls.length;
    await settle(GLOVE_REFRESH_MS * 4);
    const during = (backend.read as ReturnType<typeof vi.fn>).mock.calls.length;
    expect(during - before).toBe(4);
    unmount();
    await settle(GLOVE_REFRESH_MS * 4);
    expect((backend.read as ReturnType<typeof vi.fn>).mock.calls.length).toBe(during);
  });

  it("drops an answer that arrives after it was closed", async () => {
    const backend = fakeGloves();
    let answer: (state: GloveState) => void = () => undefined;
    let fail: (error: Error) => void = () => undefined;
    backend.read = vi.fn(
      () =>
        new Promise<GloveState>((resolve, reject) => {
          answer = resolve;
          fail = reject;
        }),
    );
    const first = await renderDialog(backend);
    first.unmount();
    await act(async () => answer(GLOVES_LOADED));
    const second = await renderDialog(backend);
    second.unmount();
    await act(async () => fail(new Error("too late")));
    expect(backend.read).toHaveBeenCalledTimes(2);
  });
});

describe("the page's own backend", () => {
  it("is the gloves' routes", () => {
    expect(REAL_GLOVE_CALIBRATION_BACKEND).toEqual({ read: fetchGloves, lookUp: lookUpGloveFiles, start: startGloveCalibration, giveFiles: sendGloveFiles, download: fetchGloveFiles, saveInBrowser, copy: copyGloveFiles, confirm: confirmGloveStep, cancel: cancelGloveCalibration });
  });

  it("quotes the sentences its fixtures stand for", () => {
    expect(NO_PAIR).toContain("there is no glove calibration for Alex");
  });
});

describe("files made with the glove software", () => {
  const given = () => within(dialog()).getByRole("region", { name: GIVEN_FILES_TITLE });
  const picker = (side: "Left" | "Right") => within(given()).getByLabelText(`${side} glove`) as HTMLInputElement;
  const alerts = () => within(given()).queryAllByRole("alert").map((alert) => alert.textContent);
  const file = (name: string, content = "bytes of a calibration") => new File([content], name);
  /** Choose a file in one glove's picker, as the browser's own file window would. */
  const pick = (side: "Left" | "Right", chosen: File) => fireEvent.change(picker(side), { target: { files: [chosen] } });

  it("offers one picker for each glove and says the files are tried as they are and that a take shows whether the gloves took them", async () => {
    await renderDialog();
    expect(given().querySelector("h4")?.textContent).toBe("Use calibration files made with the glove software");
    expect([picker("Left").type, picker("Left").accept, picker("Right").type, picker("Right").accept]).toEqual(["file", ".mcal", "file", ".mcal"]);
    const note = given().querySelector(".settings-note")?.textContent;
    expect(note).toBe(givenFilesNote("Alex", true));
    expect(note).toContain("tried as they are");
    expect(note).toContain("This page cannot tell whether a file is a calibration: the gloves decide that when capture loads it");
    expect(note).toContain("record a take afterwards");
    // No key presses it: the keys of this tool are Start's, Ready's and Cancel's.
    expect(button("Use these files").getAttribute("aria-keyshortcuts")).toBeNull();
  });

  it("sends the two files by the picker each was chosen in, whatever they are called, and shows the pair as found", async () => {
    const { backend } = await renderDialog();
    const [left, right] = [file("right_export.mcal"), file("left_export.mcal")];
    pick("Left", left);
    pick("Right", right);
    fireEvent.click(button("Use these files"));
    await settle();
    expect((backend.giveFiles as Mock).mock.calls).toEqual([["tok", "Alex", left, right]]);
    expect(filesOf()["Files for this operator"]).toBe(`${ALEX_FILES} — found`);
    expect(within(given()).getByRole("status").textContent).toBe(givenFilesSaved("Alex", true));
    expect(givenFilesSaved("Alex", true)).toBe("The two files are saved under Alex's name. Record a take as Alex: it shows whether the gloves accept them.");
    // The pickers start over, so a second press sends nothing.
    fireEvent.click(button("Use these files"));
    await settle();
    expect(backend.giveFiles).toHaveBeenCalledTimes(1);
    expect(alerts()).toEqual(["Choose a file for the left glove and a file for the right glove."]);
  });

  it("sends nothing until a file is chosen for each glove, nor a file too large to be one", async () => {
    const { backend } = await renderDialog();
    pick("Left", file("left.mcal"));
    fireEvent.click(button("Use these files"));
    expect(alerts()).toEqual(["Choose a file for the left glove and a file for the right glove."]);
    pick("Right", file("right.mcal", "x".repeat(GLOVE_FILE_MAX_BYTES + 1)));
    expect(alerts()).toEqual([]);
    fireEvent.click(button("Use these files"));
    expect(alerts()).toEqual([givenFileTooLarge("right")]);
    expect(givenFileTooLarge("right")).toBe("The file chosen for the right glove is larger than 1 MiB, which is more than this page takes for a glove calibration file.");
    await settle();
    expect(backend.giveFiles).not.toHaveBeenCalled();
  });

  it("shows the backend's sentence under the pickers when it refuses the files, and keeps the files chosen", async () => {
    const { backend } = await renderDialog();
    pick("Left", file("left.txt"));
    pick("Right", file("right.mcal"));
    for (const sentence of [NOT_MCAL, TAKE_FIRST]) {
      backend.refuse = refusal(sentence, 409, GLOVES_MISSING);
      fireEvent.click(button("Use these files"));
      await settle();
      expect(alerts()).toEqual([`${sentence.charAt(0).toUpperCase()}${sentence.slice(1)}.`]);
      expect(within(given()).queryByRole("status")).toBeNull();
    }
    expect(filesOf()["Files for this operator"]).toBe(`${ALEX_FILES} — none to load`);
    // The refusal is said once, where the files are, and not beside Start.
    expect(within(dialog()).getAllByRole("alert")).toHaveLength(1);
    backend.refuse = null;
    fireEvent.click(button("Use these files"));
    await settle();
    expect(backend.giveFiles).toHaveBeenCalledTimes(3);
    expect(alerts()).toEqual([]);
  });

  it("shows a glove that did not accept its file afterwards, as for any file", async () => {
    const { backend } = await renderDialog();
    pick("Left", file("left.mcal"));
    pick("Right", file("right.mcal"));
    fireEvent.click(button("Use these files"));
    await settle();
    await becomes(backend, { ...GLOVES_LOADED, problem: RIGHT_REFUSED, hands: { left: null, right: RIGHT_REFUSED } });
    expect(within(dialog()).getAllByRole("status").map((said) => said.textContent)).toContain(`${RIGHT_REFUSED.charAt(0).toUpperCase()}${RIGHT_REFUSED.slice(1)}.`);
  });

  it("says nothing of a take at a station whose capture loads no glove calibration, before the files are sent and after", async () => {
    const { backend } = await renderDialog(fakeGloves({ ...GLOVES_MISSING, uses_gloves: false, in_use: null, current: false, found: null, problem: null }));
    const note = given().querySelector(".settings-note")?.textContent;
    expect(note).toBe(givenFilesNote("Alex", false));
    expect(note).toContain("the gloves decide that when capture loads it, and this station's capture loads none.");
    pick("Left", file("left.mcal"));
    pick("Right", file("right.mcal"));
    fireEvent.click(button("Use these files"));
    await settle();
    expect(backend.giveFiles).toHaveBeenCalledTimes(1);
    const saved = within(given()).getByRole("status").textContent;
    expect(saved).toBe("The two files are saved under Alex's name. This station's capture loads no glove calibration, so no take here shows whether the gloves accept them.");
    for (const said of [note, saved]) expect(said).not.toMatch(/[Rr]ecord a take/);
  });

  it("is not offered where the backend could not store the files, nor while a calibration runs", async () => {
    const { backend } = await renderDialog(fakeGloves({ ...GLOVES_MISSING, can_save: false }));
    expect(within(dialog()).queryByRole("region", { name: GIVEN_FILES_TITLE })).toBeNull();
    await becomes(backend, withRun({}));
    expect(within(dialog()).queryByRole("region", { name: GIVEN_FILES_TITLE })).toBeNull();
  });

  it("forgets the files chosen once a calibration took their pickers away, so the pickers that come back empty send nothing", async () => {
    const { backend } = await renderDialog();
    pick("Left", file("left.mcal"));
    pick("Right", file("right.mcal"));
    // A calibration starts, here or from another page: the section and its pickers go.
    await becomes(backend, withRun({}));
    expect(within(dialog()).queryByRole("region", { name: GIVEN_FILES_TITLE })).toBeNull();
    await becomes(backend, GLOVES_LOADED);
    expect([picker("Left").files?.length ?? 0, picker("Right").files?.length ?? 0]).toEqual([0, 0]);
    fireEvent.click(button("Use these files"));
    await settle();
    // The pair chosen before would otherwise go over the calibration just saved, with no file shown as chosen.
    expect(backend.giveFiles).not.toHaveBeenCalled();
    expect(alerts()).toEqual(["Choose a file for the left glove and a file for the right glove."]);
  });

  it("is not pressed by the keys that start a calibration", async () => {
    const { backend } = await renderDialog();
    pick("Left", file("left.mcal"));
    pick("Right", file("right.mcal"));
    for (const key of ["s", "s", "a", "w", "Enter"]) fireEvent.keyDown(dialog(), { key });
    await settle();
    expect(backend.giveFiles).not.toHaveBeenCalled();
  });
});

describe("taking an operator's files out", () => {
  const FOLDER_KEY = "egocap.gloveCopyFolder";
  const out = () => within(dialog()).getByRole("region", { name: TAKE_OUT_TITLE });
  const folder = () => within(out()).getByLabelText(COPY_FOLDER_LABEL) as HTMLInputElement;
  const alerts = () => within(out()).queryAllByRole("alert").map((alert) => alert.textContent);
  const statuses = () => within(out()).queryAllByRole("status").map((status) => status.textContent);
  const question = () => within(out()).queryByRole("group", { name: "Replace the files in that folder?" });
  const type = (path: string) => fireEvent.change(folder(), { target: { value: path } });
  const EXISTS = "left and right files are for Alex already in that folder; nothing was replaced";
  const NO_SUCH = "there is no such folder on the station computer; make the folder first, as this page makes none, or check the path";

  beforeEach(() => window.localStorage.clear());

  it("is offered only where the operator's two files were found, and says what the files are for and that they are used as they are", async () => {
    const { backend } = await renderDialog();
    // No pair yet: there is nothing to take out.
    expect(within(dialog()).queryByRole("region", { name: TAKE_OUT_TITLE })).toBeNull();
    await becomes(backend, { ...GLOVES_LOADED, found: null });
    expect(within(dialog()).queryByRole("region", { name: TAKE_OUT_TITLE })).toBeNull();
    await becomes(backend, GLOVES_LOADED);
    expect(out().querySelector("h4")?.textContent).toBe("Take these calibration files out");
    expect(out().querySelector(".settings-note")?.textContent).toBe(takeOutNote("Alex"));
    expect(takeOutNote("Alex")).toBe(
      'Download or copy Alex\'s two files to move this calibration to another station, or to keep a copy: they are used as they are, and another station takes them under "Use calibration files made with the glove software".',
    );
    // The path is one of the station computer's, which the label says: the browser may be on another.
    expect(COPY_FOLDER_LABEL).toBe("Folder on the station computer (the computer the station's software runs on, which may not be the one this browser is on)");
    expect(folder().type).toBe("text");
    // No key presses either action.
    expect([button("Download the calibration files").getAttribute("aria-keyshortcuts"), button("Save a copy to a folder").getAttribute("aria-keyshortcuts")]).toEqual([null, null]);
  });

  it("downloads both files under the names the backend gave them, and says so", async () => {
    const { backend } = await renderDialog(fakeGloves(GLOVES_LOADED));
    fireEvent.click(button("Download the calibration files"));
    await settle();
    expect((backend.download as Mock).mock.calls).toEqual([["tok", "Alex"]]);
    const saved = (backend.saveInBrowser as Mock).mock.calls.map(([file]) => [file.side, file.name, new TextDecoder().decode(file.bytes)]);
    expect(saved).toEqual([
      ["left", "Alex_left.mcal", "left file"],
      ["right", "Alex_right.mcal", "right file"],
    ]);
    expect(statuses()).toEqual(["Downloaded Alex_left.mcal and Alex_right.mcal. Your browser put them where it keeps downloads."]);
    expect(statuses()).toEqual([downloadedWords([{ name: "Alex_left.mcal" }, { name: "Alex_right.mcal" }] as never)]);
    expect(alerts()).toEqual([]);
  });

  it("saves neither file and shows the backend's sentence there when the download is refused", async () => {
    const backend = fakeGloves(GLOVES_LOADED);
    await renderDialog(backend);
    backend.refuse = refusal(NO_PAIR, 404, GLOVES_MISSING);
    fireEvent.click(button("Download the calibration files"));
    await settle();
    expect(backend.saveInBrowser).not.toHaveBeenCalled();
    // The state beside the refusal is shown too: the pair is gone, and with it the actions.
    expect(within(dialog()).queryByRole("region", { name: TAKE_OUT_TITLE })).toBeNull();
    backend.state = GLOVES_LOADED;
    await settle(GLOVE_REFRESH_MS);
    backend.refuse = refusal(TAKE_FIRST, 409);
    fireEvent.click(button("Download the calibration files"));
    await settle();
    expect(alerts()).toEqual([`${TAKE_FIRST[0].toUpperCase()}${TAKE_FIRST.slice(1)}.`]);
    expect(statuses()).toEqual([]);
    // Said beside the action it is about, and not at Start as well.
    expect(within(dialog()).getAllByRole("alert")).toHaveLength(1);
    expect(backend.saveInBrowser).not.toHaveBeenCalled();
  });

  it("has the backend copy both files into the folder typed, says where they went, and remembers the folder", async () => {
    const { backend } = await renderDialog(fakeGloves(GLOVES_LOADED));
    expect(folder().value).toBe("");
    // Nothing is sent for no folder at all.
    fireEvent.click(button("Save a copy to a folder"));
    await settle();
    expect(backend.copy).not.toHaveBeenCalled();
    type("  /media/stick/gloves ");
    fireEvent.click(button("Save a copy to a folder"));
    await settle();
    expect((backend.copy as Mock).mock.calls).toEqual([["tok", "Alex", "/media/stick/gloves", false]]);
    expect(statuses()).toEqual(["Saved Alex_left.mcal and Alex_right.mcal in /media/stick/gloves on the station computer."]);
    expect(statuses()).toEqual([copiedWords({ folder: "/media/stick/gloves", left: "Alex_left.mcal", right: "Alex_right.mcal" })]);
    expect(window.localStorage.getItem(FOLDER_KEY)).toBe("/media/stick/gloves");
    expect(question()).toBeNull();
  });

  it("starts from the folder this browser remembers, and works where the browser keeps nothing", async () => {
    window.localStorage.setItem(FOLDER_KEY, "/srv/carry");
    const first = await renderDialog(fakeGloves(GLOVES_LOADED));
    expect(folder().value).toBe("/srv/carry");
    first.unmount();
    const blocked = () => {
      throw new Error("storage is blocked");
    };
    const get = vi.spyOn(Storage.prototype, "getItem").mockImplementation(blocked);
    const set = vi.spyOn(Storage.prototype, "setItem").mockImplementation(blocked);
    try {
      const { backend } = await renderDialog(fakeGloves(GLOVES_LOADED));
      expect(folder().value).toBe("");
      type("/srv/other");
      fireEvent.click(button("Save a copy to a folder"));
      await settle();
      expect(backend.copy).toHaveBeenCalledTimes(1);
      expect(statuses()).toEqual(["Saved Alex_left.mcal and Alex_right.mcal in /srv/other on the station computer."]);
    } finally {
      get.mockRestore();
      set.mockRestore();
    }
  });

  it("asks before files already in the folder are replaced, and replaces them only on Replace", async () => {
    const backend = fakeGloves(GLOVES_LOADED);
    await renderDialog(backend);
    type("/srv/carry");
    backend.refuse = refusal(EXISTS, 409, GLOVES_LOADED, ["left", "right"]);
    fireEvent.click(button("Save a copy to a folder"));
    await settle();
    expect(within(question() as HTMLElement).getByRole("alert").textContent).toBe("Left and right files for Alex are already in that folder. Replace them?");
    expect(replaceQuestion("Alex", ["right"])).toBe("A right file for Alex is already in that folder. Replace it?");
    // The question is the whole of what is said: the backend's sentence for it is not shown as a failure too.
    expect(alerts()).toEqual(["Left and right files for Alex are already in that folder. Replace them?"]);
    expect(window.localStorage.getItem(FOLDER_KEY)).toBeNull();
    // Kept: nothing more is sent.
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Keep them" }));
    await settle();
    expect([question(), (backend.copy as Mock).mock.calls.length]).toEqual([null, 1]);
    // Asked again, and answered with Replace: the same folder is sent with the word to replace.
    backend.refuse = refusal(EXISTS, 409, GLOVES_LOADED, ["left", "right"]);
    fireEvent.click(button("Save a copy to a folder"));
    await settle();
    fireEvent.click(within(question() as HTMLElement).getByRole("button", { name: "Replace" }));
    await settle();
    expect((backend.copy as Mock).mock.calls.slice(1)).toEqual([
      ["tok", "Alex", "/srv/carry", false],
      ["tok", "Alex", "/srv/carry", true],
    ]);
    expect(question()).toBeNull();
    expect(statuses()).toEqual(["Saved Alex_left.mcal and Alex_right.mcal in /srv/carry on the station computer."]);
    expect(window.localStorage.getItem(FOLDER_KEY)).toBe("/srv/carry");
  });

  it("drops the question when another folder is typed, and takes no start key while it is open", async () => {
    const backend = fakeGloves(GLOVES_LOADED);
    await renderDialog(backend);
    type("/srv/carry");
    backend.refuse = refusal(EXISTS, 409, GLOVES_LOADED, ["left"]);
    fireEvent.click(button("Save a copy to a folder"));
    await settle();
    expect(within(question() as HTMLElement).getByRole("alert").textContent).toBe("A left file for Alex is already in that folder. Replace it?");
    // S pressed twice starts a calibration from this screen, but not under a question it is no answer to.
    act(() => (document.activeElement as HTMLElement | null)?.blur());
    fireEvent.keyDown(document.body, { key: "s" });
    fireEvent.keyDown(document.body, { key: "s" });
    await settle();
    expect(backend.start).not.toHaveBeenCalled();
    type("/srv/elsewhere");
    expect(question()).toBeNull();
    expect(backend.copy).toHaveBeenCalledTimes(1);
  });

  it("shows the backend's sentence for a folder that will not do, and remembers no such folder", async () => {
    const backend = fakeGloves(GLOVES_LOADED);
    await renderDialog(backend);
    type("/srv/not-made");
    backend.refuse = refusal(NO_SUCH, 409, GLOVES_LOADED);
    fireEvent.click(button("Save a copy to a folder"));
    await settle();
    expect(alerts()).toEqual(["There is no such folder on the station computer; make the folder first, as this page makes none, or check the path."]);
    expect([question(), statuses(), window.localStorage.getItem(FOLDER_KEY)]).toEqual([null, [], null]);
    // The next action clears what was said of the last.
    fireEvent.click(button("Download the calibration files"));
    await settle();
    expect(alerts()).toEqual([]);
    expect(statuses()).toHaveLength(1);
  });

  it("holds both actions while one is on its way, so nothing is sent twice", async () => {
    const backend = fakeGloves(GLOVES_LOADED);
    type Copy = { folder: string; left: string; right: string };
    let answer: (copy: Copy) => void = () => undefined;
    backend.copy = vi.fn(() => new Promise<Copy>((resolve) => (answer = resolve)));
    await renderDialog(backend);
    type("/srv/carry");
    fireEvent.click(button("Save a copy to a folder"));
    await settle();
    expect(button("Saving…").getAttribute("aria-busy")).toBe("true");
    fireEvent.click(button("Saving…"));
    fireEvent.click(button("Download the calibration files"));
    await settle();
    expect([(backend.copy as Mock).mock.calls.length, (backend.download as Mock).mock.calls.length]).toEqual([1, 0]);
    answer({ folder: "/srv/carry", left: "Alex_left.mcal", right: "Alex_right.mcal" });
    await settle();
    expect(statuses()).toHaveLength(1);
  });
});
