// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The Upload tab: every state's sentences as sent and its buttons, the switch, the batches, the set-up rows, the
 * connection test, Forget key and its question, what another device may do, and where focus goes. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { SettingsHttpError } from "./settingsApi";
import { UPLOAD_NOT_REACHED, UploadHttpError, parseUploadStatus, type UploadStatus } from "./uploadApi";
import { UploadTab } from "./UploadTab";
import { UPLOAD_ANSWERS, fakeUploadBackend, uploadAnswer, type FakeUploadBackend, type UploadAnswerName } from "./uploadTestDoubles";
import { UPLOAD_BUSY_REFRESH_MS } from "./useUploadStatus";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** The tab over a backend in memory, once its first read has answered. */
async function renderTab(initial: UploadAnswerName | UploadStatus = "waiting", props: Partial<Parameters<typeof UploadTab>[0]> = {}) {
  const backend = fakeUploadBackend(initial);
  const onQuestionChange = vi.fn();
  render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={onQuestionChange} backend={backend} {...props} />);
  await screen.findByRole("region", { name: "Upload state" });
  return { backend, onQuestionChange };
}

const stateLine = () => screen.getByRole("region", { name: "Upload state" });
const card = (name: string) => screen.getByRole("region", { name });
/** The calls the backend received, leaving out the reads. */
const commands = (backend: FakeUploadBackend) => backend.calls.filter((call) => call.name !== "load");
const held = (control: HTMLElement) => control.getAttribute("aria-disabled") === "true";
/** The sentences a control points at as its description, in order. */
const describedBy = (control: HTMLElement) => (control.getAttribute("aria-describedby") ?? "").split(" ").map((id) => document.getElementById(id)?.textContent);

/** The buttons each answer's state line offers, in order, as the page labels them. */
const BUTTONS: Record<UploadAnswerName, string[]> = {
  not_set_up: ["Set up upload"],
  needs_key: ["Enter access key"],
  needs_test: ["Test connection"],
  testing: ["Stop the test"],
  waiting: ["Upload now"],
  queued: ["Pause uploading"],
  uploading: ["Pause uploading"],
  paused_recording: [],
  trying_again: ["Pause uploading"],
  stopped: ["Retry now"],
  stopped_again: ["Retry now"],
  paused: ["Carry on"],
  up_to_date: [],
  key_forgotten: ["Enter access key"],
  key_run_out: ["Enter the key again"],
  key_dropped: ["Enter access key"],
  key_lost: ["Enter the key again"],
  held_key_unknown: ["Replace key"],
  memory: ["Upload now"],
  remote: ["Pause uploading"],
  settings_in_source: ["Enter them again"],
  settings_not_private: ["Enter them again"],
  failed_unreachable: ["Change settings", "Test again"],
  failed_certificate: ["Change settings", "Test again"],
  failed_clock: ["Test again"],
  failed_request_refused: ["Change settings", "Replace key"],
  failed_forbidden: ["Change settings", "Test again"],
  remote_off: ["Upload now"],
  address: ["Upload now"],
  unavailable: [],
  mock_capture: [],
  key_left: ["Upload now"],
  held_keychain: ["Test again", "Replace key"],
  batch_let_go: [],
  test_not_current: ["Test connection"],
  settling: ["Pause uploading"],
  held_files: ["Upload now"],
  takes_held: [],
  held_while_uploading: ["Pause uploading"],
  state_unreadable: ["Enter access key"],
  key_dropped_value_lost: ["Enter access key"],
  batch_held_back: ["Upload now"],
  held_back: [],
};

describe("the Upload tab", () => {
  it("asks for the control token and reads nothing without it", () => {
    const backend = fakeUploadBackend();
    render(<UploadTab controlToken={null} operatorName={null} onQuestionChange={vi.fn()} backend={backend} />);
    expect(screen.getByText("Enter the control token in the recording panel to see and change upload.")).toBeTruthy();
    expect(backend.calls).toEqual([]);
  });

  it("says it is loading, and why when the first read fails", async () => {
    const backend = fakeUploadBackend();
    backend.next.load = new UploadHttpError("control token rejected", 403);
    render(<UploadTab controlToken="tok" operatorName={null} onQuestionChange={vi.fn()} backend={backend} />);
    expect(screen.getByText("Loading…")).toBeTruthy();
    expect(await screen.findByText("Upload's state is unavailable: control token rejected")).toBeTruthy();
  });

  it("shows fixed words, never an error's own message, when a read or a command fails for a reason nobody worded", async () => {
    const backend = fakeUploadBackend();
    backend.next.load = new TypeError("NetworkError when fetching https://storage.example.com");
    render(<UploadTab controlToken="tok" operatorName={null} onQuestionChange={vi.fn()} backend={backend} />);
    expect(await screen.findByText(`Upload's state is unavailable: ${UPLOAD_NOT_REACHED}`)).toBeTruthy();
    cleanup();
    const { backend: second } = await renderTab("waiting");
    second.next.uploadNow = new SyntaxError("Unexpected token 'e', \"example-bucket\"... is not valid JSON");
    fireEvent.click(within(stateLine()).getByRole("button", { name: "Upload now" }));
    expect((await screen.findByRole("alert")).textContent).toBe(UPLOAD_NOT_REACHED);
    expect(document.documentElement.outerHTML).not.toMatch(/example-bucket|storage\.example\.com/);
  });

  it.each(Object.keys(BUTTONS) as UploadAnswerName[])("shows the backend's sentences as sent and the state's buttons: %s", async (name) => {
    const raw = UPLOAD_ANSWERS[name] as { headline: string; detail: string; steps: string[] };
    await renderTab(name);
    const line = stateLine();
    expect(within(line).getByRole("heading", { name: raw.headline })).toBeTruthy();
    if (raw.detail !== "") expect(within(line).getByText(raw.detail)).toBeTruthy();
    const steps = raw.steps.length === 0 ? [] : within(within(line).getByRole("list", { name: "What to check" })).getAllByRole("listitem").map((step) => step.textContent);
    expect(steps).toEqual(raw.steps);
    const buttons = within(line).queryAllByRole("button");
    expect(buttons.map((button) => button.textContent)).toEqual(BUTTONS[name]);
    // The first is the main one.
    expect(buttons.map((button) => button.className)).toEqual(BUTTONS[name].map((_label, index) => (index === 0 ? "settings-primary" : "settings-quiet")));
    // The state is told by a mark and the words, never by the colour alone.
    expect(line.querySelector("svg.upload-mark")).not.toBeNull();
  });

  it("shows no button for an action it does not know, and still shows that answer's sentences", async () => {
    await renderTab(uploadAnswer("waiting", { state: "later_state", headline: "Something new is happening.", actions: ["later_action", "pause"] }));
    expect(within(stateLine()).getByRole("heading", { name: "Something new is happening." })).toBeTruthy();
    expect(within(stateLine()).getAllByRole("button").map((button) => button.textContent)).toEqual(["Pause uploading"]);
  });

  it("says what setting up consists of until upload is set up, with the switch held and the reason beside it", async () => {
    const { backend } = await renderTab("not_set_up");
    const steps = within(card("Setting it up")).getAllByRole("listitem").map((step) => step.textContent);
    expect(steps).toEqual([
      "Say where recordings go. Import the settings file your team hands out, or type the storage address, the bucket and three folders.",
      "Enter the access key. Once. It is handed straight to the station, which says where it keeps it, and is never shown again.",
      "Test the connection. The station checks that it can reach the storage and write there, before any recording is sent.",
    ]);
    expect(within(card("Setting it up")).getByText("Recording works as before, and nothing leaves this computer.", { exact: false })).toBeTruthy();
    const toggle = screen.getByRole("switch", { name: "Upload automatically" });
    expect(toggle.getAttribute("aria-checked")).toBe("false");
    expect(held(toggle)).toBe(true);
    const reasons = describedBy(toggle);
    expect(reasons).toEqual(["Off, and it stays off until someone switches it on. It can be switched on once upload is set up.", "Upload now and Upload automatically are held until the test passes."]);
    // Held, not disabled: it can be focused, and pressing it sends nothing.
    toggle.focus();
    expect(document.activeElement).toBe(toggle);
    fireEvent.click(toggle);
    expect(commands(backend)).toEqual([]);
    expect(screen.queryByRole("region", { name: "Connection test" })).toBeNull();
  });

  it("uploads now, pauses and carries on, each with the control token, and shows each answer at once", async () => {
    const { backend } = await renderTab("waiting");
    fireEvent.click(screen.getByRole("button", { name: "Upload now" }));
    // The answer says what was asked for at once: what waits is about to be sent.
    expect(await screen.findByText("Uploading starts by itself. Recording can carry on: uploading waits while a take is being recorded.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Pause uploading" }));
    expect(await screen.findByRole("heading", { name: "Uploading is paused." })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Carry on" }));
    expect(await screen.findByRole("heading", { name: "Uploading yesterday's batch 4: 22 of 38 takes." })).toBeTruthy();
    expect(commands(backend)).toEqual([
      { name: "uploadNow", args: ["tok"] },
      { name: "pause", args: ["tok"] },
      { name: "resume", args: ["tok"] },
    ]);
  });

  it("retries after a stop with the same command as Upload now", async () => {
    const { backend } = await renderTab("stopped");
    fireEvent.click(screen.getByRole("button", { name: "Retry now" }));
    await screen.findByRole("button", { name: "Pause uploading" });
    expect(commands(backend)).toEqual([{ name: "uploadNow", args: ["tok"] }]);
  });

  it("says when a stop is tried again by itself, and still offers Retry now", async () => {
    const { backend } = await renderTab("stopped_again");
    expect(screen.getByRole("heading", { name: "Uploading stopped: the storage could not be reached. Trying again at 14:35." })).not.toBeNull();
    expect(screen.getByText(/The station tries again by itself every few minutes/)).not.toBeNull();
    expect(screen.getByText("Trying again at 14:35")).not.toBeNull();
    expect(backend.status.again_at).toBe("2026-03-09T14:35:00-08:00");
    fireEvent.click(screen.getByRole("button", { name: "Retry now" }));
    await screen.findByRole("button", { name: "Pause uploading" });
    expect(commands(backend)).toEqual([{ name: "uploadNow", args: ["tok"] }]);
  });

  it("says how many practice takes are held back, in the backend's words, and lists a practice batch as one", async () => {
    const answer = uploadAnswer("up_to_date");
    const practice = { ...answer.batches[0], sentence: "09:14 to 10:41. 2 practice takes, never uploaded.", word: "Practice", state: "practice", takes: 0, never: { practice: 2 } };
    const notice = { id: "practice", headline: "2 practice takes are held back on this station: never uploaded.", detail: "A take recorded in a practice batch is marked as practice in its own record and is never uploaded." };
    await renderTab({ ...answer, practice_takes: 2, notices: [notice], batches: [practice] });
    expect(await screen.findByText(/2 practice takes are held back on this station: never uploaded\./)).not.toBeNull();
    expect(screen.getByText(/2 practice takes, never uploaded\./)).not.toBeNull();
    expect(screen.getByText("Practice")).not.toBeNull();
  });

  it("says that a stop which is not tried again waits until it is fixed", async () => {
    await renderTab("stopped");
    expect(screen.getByRole("heading", { name: /^Uploading stopped until this is fixed: / })).not.toBeNull();
    expect(parseUploadStatus({ ...UPLOAD_ANSWERS.stopped, again_at: 7 }).again_at).toBeNull();
  });

  it("moves focus to the state line when the pressed button goes with the old state", async () => {
    await renderTab("waiting");
    const button = screen.getByRole("button", { name: "Upload now" });
    button.focus();
    fireEvent.click(button);
    await screen.findByRole("button", { name: "Pause uploading" });
    expect(document.activeElement).toBe(stateLine().querySelector(".upload-state-text"));
  });

  it("keeps a busy control in place and focused, and sends its command once", async () => {
    const backend = fakeUploadBackend("waiting");
    let answer: (status: UploadStatus) => void = () => undefined;
    backend.setAuto = (...args) => {
      backend.calls.push({ name: "setAuto", args });
      return new Promise((resolve) => (answer = resolve));
    };
    render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
    const toggle = await screen.findByRole("switch", { name: "Upload automatically" });
    toggle.focus();
    fireEvent.click(toggle);
    fireEvent.click(toggle);
    expect(held(toggle)).toBe(true);
    expect(toggle.hasAttribute("disabled")).toBe(false);
    expect(document.activeElement).toBe(toggle);
    // Nothing else is sent meanwhile either.
    fireEvent.click(screen.getByRole("button", { name: "Upload now" }));
    expect(commands(backend)).toEqual([{ name: "setAuto", args: ["tok", true] }]);
    await act(async () => answer(uploadAnswer("queued")));
    expect(screen.getByRole("switch", { name: "Upload automatically" }).getAttribute("aria-checked")).toBe("true");
    expect(document.activeElement).toBe(screen.getByRole("switch", { name: "Upload automatically" }));
  });

  it("switches Upload automatically on and off, saying On or Off in words and the backend's sentence under it", async () => {
    const { backend } = await renderTab("waiting");
    const section = card("Upload automatically");
    expect(within(section).getByText("Off")).toBeTruthy();
    expect(within(section).getByText("Off, and it stays off until someone switches it on.")).toBeTruthy();
    backend.next.setAuto = "queued";
    fireEvent.click(screen.getByRole("switch", { name: "Upload automatically" }));
    await waitFor(() => expect(within(card("Upload automatically")).getByText("On")).toBeTruthy());
    expect(within(card("Upload automatically")).getByText(/^On, each take is uploaded once it is saved and checked, between takes, and End of day ends the open batch so that the rest of it is uploaded too\./)).toBeTruthy();
    fireEvent.click(screen.getByRole("switch", { name: "Upload automatically" }));
    await waitFor(() => expect(commands(backend)).toHaveLength(2));
    expect(commands(backend).map((call) => call.args)).toEqual([
      ["tok", true],
      ["tok", false],
    ]);
  });

  it("holds the switch with whatever reason the backend gives, said once, and holds it too for a backend that gives none", async () => {
    // An uploader that could not start sends one sentence as the switch's own, as what holds Upload now, and as why.
    const { backend } = await renderTab("unavailable");
    const sentence = "Upload could not start on this station, so nothing of it can be changed now. Recording is not affected; this station's log says what failed.";
    expect(within(card("Upload automatically")).getAllByText(sentence)).toHaveLength(1);
    const toggle = screen.getByRole("switch", { name: "Upload automatically" });
    expect([held(toggle), describedBy(toggle)]).toEqual([true, [sentence]]);
    fireEvent.click(toggle);
    expect(commands(backend)).toEqual([]);
    expect(within(stateLine()).queryAllByRole("button")).toEqual([]);
    expect(within(card("Batches")).getByText("No batch of this station is listed.")).toBeTruthy();
    cleanup();
    // A backend that sends no reason of the switch's own: not ready still holds it.
    const older = uploadAnswer("needs_test");
    await renderTab({ ...older, auto: { ...older.auto, held: null } });
    expect(held(screen.getByRole("switch", { name: "Upload automatically" }))).toBe(true);
    cleanup();
    await renderTab(uploadAnswer("waiting", { auto: { on: false, sentence: "", held: null }, held: null }));
    const bare = screen.getByRole("switch", { name: "Upload automatically" });
    expect([held(bare), bare.getAttribute("aria-describedby")]).toEqual([false, null]);
  });

  it("lets a switch that is on be switched off while the station cannot upload", async () => {
    const { backend } = await renderTab("key_forgotten");
    const toggle = screen.getByRole("switch", { name: "Upload automatically" });
    expect(toggle.getAttribute("aria-checked")).toBe("true");
    expect(within(card("Upload automatically")).getByText("On, and waiting for an access key. It carries on by itself once a key is entered.")).toBeTruthy();
    expect(held(toggle)).toBe(false);
    fireEvent.click(toggle);
    await waitFor(() => expect(commands(backend)).toEqual([{ name: "setAuto", args: ["tok", false] }]));
  });

  it("shows the backend's sentence when a command is refused, and changes nothing", async () => {
    const { backend } = await renderTab("waiting");
    backend.next.uploadNow = new UploadHttpError("Upload now and Upload automatically are held until the test passes.", 409, null, "not_ready");
    const button = screen.getByRole("button", { name: "Upload now" });
    button.focus();
    fireEvent.click(button);
    expect((await screen.findByRole("alert")).textContent).toBe("Upload now and Upload automatically are held until the test passes.");
    expect(screen.getByRole("button", { name: "Upload now" })).toBe(button);
    expect(document.activeElement).toBe(button);
    // The next command clears it.
    fireEvent.click(button);
    await screen.findByRole("button", { name: "Pause uploading" });
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("lists each batch with its mark, the backend's sentence and word, and a bar while it is part-way", async () => {
    await renderTab("uploading");
    const batches = within(card("Batches"));
    expect(batches.getByText("A take can be uploaded once it is saved and checked. Its batch is recorded as complete at the storage once it has ended.")).toBeTruthy();
    const rows = within(batches.getByRole("list", { name: "Batches" })).getAllByRole("listitem");
    expect(rows.map((row) => [row.querySelector(".settings-list-name")?.textContent, row.querySelector(".upload-batch-word")?.textContent])).toEqual([
      ["Yesterday, batch 4", "Uploading"],
      ["Today, batch 1", "Next"],
      ["Today, batch 2", "Not yet"],
    ]);
    expect(within(rows[0]).getByText("16:02 to 17:38. 37 kept and 1 flagged, 4.0 GB.")).toBeTruthy();
    const bar = within(rows[0]).getByRole("progressbar", { name: "Yesterday, batch 4: how much is uploaded" }) as HTMLProgressElement;
    expect([bar.value, bar.max]).toEqual([2315789473, 4000000000]);
    expect(within(rows[0]).getByText("22 of 38 takes, 2.3 GB of 4.0 GB")).toBeTruthy();
    expect(within(rows[0]).getByText("Time-aligned copies: 21 of 37 uploaded.")).toBeTruthy();
    expect(within(rows[1]).queryByRole("progressbar")).toBeNull();
    expect(within(rows[1]).getByText("Never uploaded: 1 pending, 2 discarded.")).toBeTruthy();
    expect(within(rows[2]).getByText("Open since 10:55. Each take is uploaded once it is saved and checked, between takes.")).toBeTruthy();
    expect(rows.map((row) => row.querySelector("svg")?.getAttribute("class"))).toEqual(["outcome-icon upload-mark upload-mark--active", "outcome-icon upload-mark upload-mark--off", "outcome-icon upload-mark upload-mark--off"]);
    expect(batches.getByText(/^Never uploaded: pending, rejected and discarded takes, calibration takes, takes recorded with mock capture, and the day's report and notes\./)).toBeTruthy();
  });

  it("says of a station recording from mock capture what the backend says, and counts those takes once", async () => {
    await renderTab("mock_capture");
    expect(screen.getByRole("note").textContent).toBe(
      "This station is recording from mock capture. Takes recorded now stay on this computer and are never uploaded. Nothing is stuck. Takes recorded from the real devices are uploaded as usual.",
    );
    // Information, not a failure: the state line is as it would be, and nothing is held for it.
    expect(within(stateLine()).getByRole("heading", { name: "Every finished batch is uploaded." })).toBeTruthy();
    const rows = within(within(card("Batches")).getByRole("list", { name: "Batches" })).getAllByRole("listitem");
    expect(rows.map((row) => [row.querySelector(".settings-list-name")?.textContent, row.querySelector(".upload-batch-word")?.textContent])).toEqual([
      ["Today, batch 1", "Mock capture"],
      ["Today, batch 2", "Uploaded at 10:31"],
      ["Today, batch 3", "Mock capture"],
    ]);
    expect(within(rows[0]).getByText("09:14 to 09:40. 3 takes recorded with mock capture, never uploaded.")).toBeTruthy();
    expect(within(rows[1]).getByText("09:50 to 10:20. 4 kept, 400 MB. 2 takes recorded with mock capture: never uploaded.")).toBeTruthy();
    expect(within(rows[2]).getByText("Open since 10:55. It is being recorded with mock capture, so it is not uploaded.")).toBeTruthy();
    // The backend's sentence counts the mock takes; the page's own line counts only the others.
    expect(rows.map((row) => Array.from(row.querySelectorAll(".settings-note")).map((note) => note.textContent).filter((text) => text?.startsWith("Never uploaded")))).toEqual([[], ["Never uploaded: 1 discarded."], []]);
    expect(rows.map((row) => row.querySelector("progress"))).toEqual([null, null, null]);
  });

  it("lets the backend's sentence say which takes are held over a file that cannot be sent, and adds only its own counts", async () => {
    await renderTab("held_files");
    const rows = within(within(card("Batches")).getByRole("list", { name: "Batches" })).getAllByRole("listitem");
    expect(within(rows[1]).getByText(/2 takes hold a file that cannot be sent as it is \(a file that also has a name somewhere else, or a name with a control character in it\): not uploaded until that is put right and the station's services are started again\.$/)).toBeTruthy();
    expect(within(rows[1]).getByText("Never uploaded: 2 discarded.")).toBeTruthy();
    expect(rows[1].textContent).not.toMatch(/\bodd\b/);
  });

  it("says with the state, above Upload now, how many takes to send do not say whether they are practice takes", async () => {
    const said = "3 takes were recorded before this version marked mock-capture takes; they are sent as real takes.";
    const { backend } = await renderTab(uploadAnswer("waiting", { unmarked_note: said }));
    const line = stateLine();
    const sentence = within(line).getByText(said);
    // Read before the button that sends them, and nothing was sent to show it.
    const button = within(line).getByRole("button", { name: "Upload now" });
    expect(sentence.compareDocumentPosition(button) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect([held(button), commands(backend)]).toEqual([false, []]);
    // It is the backend's sentence as sent: the page composes no count of its own.
    expect(document.body.textContent?.split(said)).toHaveLength(2);
  });

  it("says with the state how many kept takes are uploaded without a time-aligned copy, also once the batch reads uploaded", async () => {
    const said = "2 kept takes have no time-aligned copy, so they are uploaded without one. End of day says which and why.";
    await renderTab(uploadAnswer("up_to_date", { unaligned_note: said }));
    expect(within(stateLine()).getByText(said)).toBeTruthy();
    // It is the backend's sentence as sent: the page composes no count of its own.
    expect(document.body.textContent?.split(said)).toHaveLength(2);
  });

  it("says nothing of takes without a copy when the backend has none to name, or is of a version that does not say", async () => {
    await renderTab("up_to_date");
    expect(uploadAnswer("up_to_date").unaligned_note).toBeNull();
    expect(document.body.textContent).not.toMatch(/time-aligned copy, so/);
  });

  it("says nothing of unmarked takes when the backend has none to name, or is of a version that does not say", async () => {
    await renderTab("waiting");
    expect(uploadAnswer("waiting").unmarked_note).toBeNull();
    expect(document.body.textContent).not.toMatch(/marked mock-capture takes/);
  });

  it("says that takes are held when nothing else is left to send: the backend's sentences and steps, the attention mark, and nothing held by it", async () => {
    const raw = uploadAnswer("takes_held");
    const { backend } = await renderTab("takes_held");
    const line = stateLine();
    expect(within(line).getByRole("heading", { name: "3 takes are held: a file in them cannot be sent as it is." })).toBeTruthy();
    expect(within(line).getByText(/^The other takes are uploaded as usual\. A held take has a file that also has a name somewhere else \(a hard link\)/)).toBeTruthy();
    // What to do, in the backend's three steps, in order.
    expect(raw.steps).toHaveLength(3);
    expect(within(within(line).getByRole("list", { name: "What to check" })).getAllByRole("listitem").map((step) => step.textContent)).toEqual(raw.steps);
    expect(within(line).queryAllByRole("button")).toEqual([]);
    // Told by the mark's shape and the words, not by the colour of the line alone.
    expect(line.className).toContain("upload-state--attention");
    expect(line.querySelector("svg.upload-mark")?.getAttribute("class")).toContain("upload-mark--attention");
    // The state line says it, so no notice repeats it; and it never reads as "up to date".
    expect(screen.queryAllByRole("note")).toEqual([]);
    expect(document.body.textContent).not.toMatch(/Every finished batch is uploaded|up to date/i);
    // Nothing is held by it: the switch is on and can be switched off, and the row says which takes.
    const toggle = screen.getByRole("switch", { name: "Upload automatically" });
    expect([toggle.getAttribute("aria-checked"), held(toggle)]).toEqual(["true", false]);
    expect(within(card("Batches")).getByText(/3 takes hold a file that cannot be sent as it is/)).toBeTruthy();
    expect(commands(backend)).toEqual([]);
  });

  it("says beside the state that takes are held while others wait or are being sent, in the backend's notice with the attention mark", async () => {
    for (const name of ["held_while_uploading", "held_files"] as const) {
      const raw = uploadAnswer(name);
      const said = raw.notices.find((notice) => notice.id === "takes_held");
      expect(said).toBeDefined();
      await renderTab(name);
      // The state line is the uploading's or the waiting's own.
      expect(within(stateLine()).getByRole("heading", { name: raw.headline })).toBeTruthy();
      const notice = screen.getByRole("note");
      expect(notice.textContent?.trim()).toBe(`${said?.headline} ${said?.detail}`);
      expect(said?.detail).toMatch(/Put the file right, then restart the station's services: the takes are then uploaded\.$/);
      expect(notice.className).toBe("upload-notice upload-notice--takes_held");
      expect(notice.querySelector("svg.upload-mark")?.getAttribute("class")).toContain("upload-mark--attention");
      cleanup();
    }
  });

  it("says that upload's own record could not be read, in the backend's notice and its line about the key", async () => {
    const raw = uploadAnswer("state_unreadable");
    await renderTab("state_unreadable");
    const notice = screen.getByRole("note");
    expect(notice.textContent?.trim()).toBe(`${raw.notices[0].headline} ${raw.notices[0].detail}`);
    expect(raw.notices[0].headline).toBe("This station's record of upload could not be read.");
    expect(notice.className).toBe("upload-notice upload-notice--state_unreadable");
    expect(notice.querySelector("svg.upload-mark")?.getAttribute("class")).toContain("upload-mark--attention");
    expect(within(card("Set-up")).getByText("Not known: this station's record of upload could not be read. A key in this computer's keychain is left untouched.")).toBeTruthy();
    expect(within(stateLine()).getByRole("button", { name: "Enter access key" })).toBeTruthy();
  });

  it("says in the backend's own sentences that the key was forgotten because a file beside the settings was lost", async () => {
    await renderTab("key_dropped_value_lost");
    expect(within(stateLine()).getByRole("heading", { name: "A file upload keeps beside its settings was lost, so the access key was forgotten." })).toBeTruthy();
    expect(within(stateLine()).getByText(/^Without that file this station cannot tell which storage the key was entered for, so the key is not used\. No storage setting was changed and nothing was sent\./)).toBeTruthy();
    expect(within(card("Set-up")).getByText(/^None on this station\. It was forgotten today at 12:31: a file that upload keeps beside its storage settings was lost or could not be trusted/)).toBeTruthy();
  });

  it("leaves the other notices as they were: no attention mark on the one about memory", async () => {
    await renderTab("memory");
    const notice = screen.getByRole("note");
    expect(notice.className).toBe("upload-notice upload-notice--memory");
    expect(notice.querySelector("svg")).toBeNull();
  });

  it("shows the wait for the storage to answer an earlier request as the backend words it, with Pause", async () => {
    const { backend } = await renderTab("settling");
    expect(within(stateLine()).getByRole("heading", { name: "Waiting for the storage to answer an earlier request." })).toBeTruthy();
    expect(within(stateLine()).getByText(/^Nothing new is sent until it has answered or the request has been given up/)).toBeTruthy();
    fireEvent.click(within(stateLine()).getByRole("button", { name: "Pause uploading" }));
    await waitFor(() => expect(commands(backend).map((call) => call.name)).toEqual(["pause"]));
  });

  it("says of an earlier key that may be left in the keychain what the backend says, beside the notice about memory", async () => {
    await renderTab("key_left");
    expect(screen.getAllByRole("note").map((note) => note.textContent)).toEqual([
      "This computer has no keychain the station can use: the key is held in memory. It is never written to a file. It lasts until the station's services are stopped or this computer is shut down, restarted or logged out; then enter the key again. Uploading works as usual until then.",
      "An earlier access key may still be in this computer's keychain. The keychain could not be reached when that key was replaced or forgotten, so it could not be taken out of it. It is not used for anything. It is taken out by itself as soon as the keychain can be reached: unlocking the keychain, or logging out and in again, lets that happen.",
    ]);
    // Information: nothing is held for it, and the key can still be forgotten.
    expect(within(stateLine()).getByRole("button", { name: "Upload now" })).toBeTruthy();
    expect(held(within(card("Set-up")).getByRole("button", { name: "Forget key" }))).toBe(false);
  });

  it("lists a batch the recorder let go a moment ago in the backend's words, as not open and not yet uploaded", async () => {
    await renderTab("batch_let_go");
    const rows = within(within(card("Batches")).getByRole("list", { name: "Batches" })).getAllByRole("listitem");
    const last = rows.at(-1) as HTMLElement;
    expect(within(last).getByText("Started at 10:55. It is not open on this station. It is looked at once more, to be sure that no recorder is still writing it, before what is left of it is uploaded.")).toBeTruthy();
    expect(last.querySelector(".upload-batch-word")?.textContent).toBe("Not yet");
    expect(last.querySelector("progress")).toBeNull();
  });

  it("says of a test made with other settings that it is an earlier one, and does not open its checks by itself", async () => {
    const { backend } = await renderTab("test_not_current");
    const test = within(card("Connection test"));
    expect(test.getByText("Not tested with these settings and this key. It last passed today at 08:57. The checks below are the earlier test's.")).toBeTruthy();
    expect(test.getByRole("button", { name: "Show the checks" }).getAttribute("aria-expanded")).toBe("false");
    expect(within(card("Set-up")).getAllByRole("listitem")[2].querySelector(".settings-list-name")?.textContent).toBe("Connection: not in place");
    // A failed test that no longer speaks for what is in force stays folded as well.
    cleanup();
    const failed = uploadAnswer("failed_clock");
    await renderTab({ ...failed, state: "needs_test", test: { ...failed.test, current: false } });
    expect(within(card("Connection test")).getByRole("button", { name: "Show the checks" })).toBeTruthy();
    expect(commands(backend)).toEqual([]);
  });

  it("says what the list leaves out, and leaves a reason it does not word to the backend's sentence", async () => {
    const waiting = uploadAnswer("up_to_date");
    await renderTab({ ...waiting, older_uploaded: 3, batches: [{ ...waiting.batches[0], never: { later_reason: 2, missing: 1 } }] });
    expect(screen.getByText("3 earlier batches, uploaded whole, are not listed.")).toBeTruthy();
    // Never a reason's name as the backend spells it.
    expect(screen.getByText("Never uploaded: 1 with no data found.")).toBeTruthy();
    expect(document.body.textContent).not.toContain("later_reason");
    cleanup();
    await renderTab({ ...waiting, older_uploaded: 1, batches: [] });
    expect(screen.getByText("1 earlier batch, uploaded whole, is not listed.")).toBeTruthy();
    expect(screen.getByText("No batch of this station is listed.")).toBeTruthy();
  });

  it("says in the set-up that each thing is set, when and by whom, and nothing of what it is", async () => {
    await renderTab("waiting");
    const rows = within(card("Set-up")).getAllByRole("listitem");
    expect(rows.map((row) => row.querySelector(".settings-list-name")?.textContent)).toEqual(["Where recordings go: in place", "Access key: in place", "Connection: in place"]);
    expect(within(rows[0]).getByText("Set today at 08:52 by alex. The address, bucket and folders are not shown.")).toBeTruthy();
    expect(within(rows[1]).getByText("In this computer's keychain since today at 08:52, saved by alex. It is never shown. Anyone using this computer's login can upload with it.")).toBeTruthy();
    expect(within(rows[2]).getByText("Passed the test today at 08:57.")).toBeTruthy();
    expect(rows.map((row) => within(row).getAllByRole("button").map((button) => button.textContent))).toEqual([["Change"], ["Replace key", "Forget key"], ["Test connection"]]);
    // No control anywhere shows or copies a key or a setting.
    expect(screen.queryByRole("button", { name: /reveal|show.*(key|setting|address)|copy.*key/i })).toBeNull();
  });

  it("holds Test connection, with the row's own sentence as the reason, while there is nothing to test with", async () => {
    const { backend } = await renderTab("key_run_out");
    const rows = within(card("Set-up")).getAllByRole("listitem");
    expect(rows.map((row) => row.querySelector(".settings-list-name")?.textContent)).toEqual(["Where recordings go: in place", "Access key: not in place", "Connection: not in place"]);
    expect(within(rows[1]).getAllByRole("button").map((button) => button.textContent)).toEqual(["Enter the key again"]);
    const test = within(rows[2]).getByRole("button", { name: "Test connection" });
    expect(held(test)).toBe(true);
    expect(document.getElementById(test.getAttribute("aria-describedby") ?? "")?.textContent).toBe("Cannot be tested with a key that has run out. It last passed today at 08:57.");
    fireEvent.click(test);
    expect(commands(backend)).toEqual([]);
    cleanup();
    await renderTab("not_set_up");
    expect(within(card("Set-up")).queryAllByRole("button").map((button) => button.textContent)).toEqual(["Test connection"]);
  });

  it("shows a running test's checks as they are made, how far it is, and stops it", async () => {
    const { backend } = await renderTab("testing");
    const test = within(card("Connection test"));
    expect(test.getByText("5 of 13 checked")).toBeTruthy();
    const bar = test.getByRole("progressbar", { name: "How far the connection test is" }) as HTMLProgressElement;
    expect([bar.value, bar.max]).toEqual([5, 13]);
    const reaching = within(test.getByRole("region", { name: "Reaching the storage" })).getAllByRole("listitem");
    expect(reaching.map((row) => [row.querySelector(".settings-list-name")?.textContent, row.querySelector(".upload-check-word")?.textContent])).toEqual([
      ["Storage settings", "In place"],
      ["Storage address", "Reachable"],
      ["Secure connection", "Local"],
      ["This computer's clock", "Right"],
      ["Access key", "Accepted"],
    ]);
    const writing = test.getByRole("region", { name: "Writing to the storage" });
    expect(within(writing).getByText("Only test files. No recording is touched.")).toBeTruthy();
    const rows = within(writing).getAllByRole("listitem");
    expect(rows).toHaveLength(8);
    expect([rows[0].querySelector(".upload-check-word")?.textContent, rows[0].querySelector("svg")?.getAttribute("class")]).toEqual(["Testing", "outcome-icon upload-mark upload-mark--active"]);
    expect(within(rows[0]).getByText("Writing a small test file.")).toBeTruthy();
    expect([rows[1].querySelector(".upload-check-word")?.textContent, rows[1].querySelector("svg")?.getAttribute("class")]).toEqual(["Not tested", "outcome-icon upload-mark upload-mark--off"]);
    // No report while it runs.
    expect(test.queryByRole("button", { name: "Copy the test report" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Stop the test" }));
    await waitFor(() => expect(commands(backend)).toEqual([{ name: "stopTest", args: ["tok"] }]));
  });

  it("lists a failed test's checks by itself, with what to check under the one that failed", async () => {
    await renderTab("failed_forbidden");
    const test = within(card("Connection test"));
    expect(test.getByText("8 of 13 checked")).toBeTruthy();
    const failed = test.getByText("Folder for flagged and quarantined takes").closest("li") as HTMLElement;
    expect(failed.querySelector("svg")?.getAttribute("class")).toBe("outcome-icon upload-mark upload-mark--failed");
    expect(failed.querySelector(".upload-check-word")?.textContent).toBe("Refused");
    expect(within(failed).getByText("The storage refused the test file: this key is not allowed to write here.")).toBeTruthy();
    expect(within(within(failed).getByRole("list", { name: "What to check: Folder for flagged and quarantined takes" })).getAllByRole("listitem").map((step) => step.textContent)).toEqual([
      "Press Change settings and check that folder's name for a typing mistake.",
      "If it is right, ask whoever gave you the key to let it upload to that folder too.",
    ]);
    expect(within(card("Upload automatically")).getByText("Upload now and Upload automatically are held until the test passes.")).toBeTruthy();
  });

  it("keeps a passed test's checks behind a button, and lists them when a test is asked for", async () => {
    const { backend } = await renderTab("waiting");
    const test = within(card("Connection test"));
    const toggle = test.getByRole("button", { name: "Show the checks" });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(test.queryByRole("region", { name: "Reaching the storage" })).toBeNull();
    fireEvent.click(toggle);
    expect(test.getByRole("button", { name: "Hide the checks" }).getAttribute("aria-expanded")).toBe("true");
    expect(within(test.getByRole("region", { name: "Writing to the storage" })).getAllByRole("listitem")).toHaveLength(8);
    fireEvent.click(test.getByRole("button", { name: "Hide the checks" }));
    expect(test.queryByRole("region", { name: "Reaching the storage" })).toBeNull();
    fireEvent.click(within(card("Set-up")).getByRole("button", { name: "Test connection" }));
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend)).toEqual([{ name: "startTest", args: ["tok"] }]);
    expect(within(card("Connection test")).getByRole("region", { name: "Reaching the storage" })).toBeTruthy();
  });

  it("copies the test report, the backend's own text, and says it is safe to send", async () => {
    const writeText = vi.fn(async (_text: string) => undefined);
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText } });
    await renderTab("held_key_unknown");
    const test = within(card("Connection test"));
    expect(test.getByText("The report holds no address, folder name or key, so it is safe to send to whoever helps you.")).toBeTruthy();
    fireEvent.click(test.getByRole("button", { name: "Copy the test report" }));
    await waitFor(() => expect(test.getByRole("status").textContent).toMatch(/^Copied\. /));
    expect(writeText).toHaveBeenCalledTimes(1);
    expect(writeText.mock.calls[0][0]).toBe((UPLOAD_ANSWERS.held_key_unknown.test as { report: string }).report);
    expect(writeText.mock.calls[0][0]).toContain("- Access key: Not known. The storage does not know this access key ID.");
  });

  it("shows the report to be copied by hand where the browser will not copy", async () => {
    vi.stubGlobal("navigator", { ...navigator, clipboard: undefined });
    await renderTab("failed_clock");
    fireEvent.click(screen.getByRole("button", { name: "Copy the test report" }));
    const shown = (await screen.findByRole("textbox", { name: "The test report, to select and copy" })) as HTMLTextAreaElement;
    expect(shown.readOnly).toBe(true);
    expect(shown.value).toContain("- This computer's clock: 23 minutes off. 23 minutes ahead of the storage's clock.");
  });

  it("says where each kind of take goes, as the backend lists it", async () => {
    await renderTab("waiting");
    const rules = screen.getByText("What goes where").closest("details") as HTMLElement;
    expect(within(rules).getAllByRole("row").map((row) => Array.from(row.children).map((cell) => cell.textContent))).toEqual([
      ["A take that is", "Is uploaded to"],
      ["Kept", "The folder for kept takes"],
      ["Its time-aligned copy", "The folder for time-aligned copies"],
      ["Flagged", "The folder for flagged and quarantined takes"],
      ["Quarantined", "The folder for flagged and quarantined takes"],
      ["Pending", "Nowhere until it is recovered or discarded"],
      ["Rejected", "Nowhere"],
      ["Discarded", "Nowhere"],
      ["A calibration take", "Nowhere"],
      ["Recorded with mock capture", "Nowhere"],
    ]);
    expect(within(rules).getByText(/^Flagged and quarantined takes are not time-aligned, so they have no aligned copy\./)).toBeTruthy();
    cleanup();
    await renderTab(uploadAnswer("waiting", { what_goes_where: [] }));
    expect(screen.queryByText("What goes where")).toBeNull();
  });

  it("says on a station with no keychain that the key is held in memory, in the backend's words", async () => {
    await renderTab("memory");
    const notice = screen.getByRole("note");
    expect(notice.textContent).toBe(
      "This computer has no keychain the station can use: the key is held in memory. It is never written to a file. It lasts until the station's services are stopped or this computer is shut down, restarted or logged out; then enter the key again. Uploading works as usual until then.",
    );
    expect(within(card("Set-up")).getByText(/^Held in memory since today at 08:52, entered by alex\./)).toBeTruthy();
  });

  it("reads the status again every second while it is shown, and says when it could not", async () => {
    vi.useFakeTimers();
    const backend = fakeUploadBackend("waiting");
    render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
    await act(async () => void (await vi.advanceTimersByTimeAsync(0)));
    expect(screen.getByRole("heading", { name: "2 batches are waiting to be uploaded: 75 takes, 7.9 GB." })).toBeTruthy();
    backend.status = uploadAnswer("up_to_date");
    await act(async () => void (await vi.advanceTimersByTimeAsync(UPLOAD_BUSY_REFRESH_MS)));
    expect(screen.getByRole("heading", { name: "Every finished batch is uploaded." })).toBeTruthy();
    backend.next.load = new SettingsHttpError("the backend did not answer in time");
    await act(async () => void (await vi.advanceTimersByTimeAsync(UPLOAD_BUSY_REFRESH_MS)));
    expect(screen.getByText("Upload's state could not be read again, so it is shown as last read: the backend did not answer in time")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Every finished batch is uploaded." })).toBeTruthy();
    await act(async () => void (await vi.advanceTimersByTimeAsync(UPLOAD_BUSY_REFRESH_MS)));
    expect(screen.queryByText(/could not be read again/)).toBeNull();
    expect(backend.calls.map((call) => call.name)).toEqual(["load", "load", "load", "load"]);
  });

  it("says the state aloud when it changes, and not each time a count in its sentence moves", async () => {
    vi.useFakeTimers();
    const backend = fakeUploadBackend("trying_again");
    render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
    await act(async () => void (await vi.advanceTimersByTimeAsync(0)));
    const said = () => within(stateLine()).getByRole("status").textContent;
    expect(said()).toBe("The storage is busy. Trying again in 40 seconds.");
    backend.status = uploadAnswer("trying_again", { headline: "The storage is busy. Trying again in 39 seconds." });
    await act(async () => void (await vi.advanceTimersByTimeAsync(UPLOAD_BUSY_REFRESH_MS)));
    expect(screen.getByRole("heading", { name: "The storage is busy. Trying again in 39 seconds." })).toBeTruthy();
    expect(said()).toBe("The storage is busy. Trying again in 40 seconds.");
    backend.status = uploadAnswer("uploading");
    await act(async () => void (await vi.advanceTimersByTimeAsync(UPLOAD_BUSY_REFRESH_MS)));
    expect(said()).toBe("Uploading yesterday's batch 4: 22 of 38 takes.");
  });
});

describe("the Upload tab on another device", () => {
  it("shows the backend's notice and holds every control that would open the entry form, with the notice as the reason", async () => {
    const { backend, onQuestionChange } = await renderTab(uploadAnswer("remote", { state: "test_failed", actions: ["change_settings", "replace_key", "test"] }));
    const notice = screen.getByRole("note");
    expect(notice.textContent).toBe(
      "Upload is set up and changed at the station computer only. This page is open on another device. From here you can watch uploads, pause and start them, hold a batch back and release it, test the connection and forget the key. Keys and storage settings are typed at the station, so they never travel over the network.",
    );
    const entry = [...within(stateLine()).getAllByRole("button", { name: /Change settings|Replace key/ }), within(card("Set-up")).getByRole("button", { name: "Change" }), within(card("Set-up")).getByRole("button", { name: "Replace key" })];
    expect(entry).toHaveLength(4);
    for (const button of entry) {
      expect(held(button)).toBe(true);
      expect(button.hasAttribute("disabled")).toBe(false);
      expect(button.getAttribute("aria-describedby")).toBe(notice.id);
      fireEvent.click(button);
    }
    // Nothing opened and nothing was sent.
    expect(screen.queryByRole("form")).toBeNull();
    expect(screen.queryByLabelText("Access key ID")).toBeNull();
    expect(commands(backend)).toEqual([]);
    expect(onQuestionChange).not.toHaveBeenCalledWith(true);
    expect(within(card("Set-up")).getByText("Set today at 08:52 by alex. The address, bucket and folders are not shown. They are changed at the station computer.")).toBeTruthy();
  });

  it("holds switching Upload automatically on, with the backend's sentence and the notice as the reason, and leaves switching it off open", async () => {
    const { backend } = await renderTab("remote_off");
    const toggle = screen.getByRole("switch", { name: "Upload automatically" });
    expect(held(toggle)).toBe(true);
    const why = "Upload automatically is switched on at the station computer. From here it can be switched off, and uploads can be paused, started and tested.";
    expect(within(card("Upload automatically")).getByText(why)).toBeTruthy();
    expect(describedBy(toggle)).toEqual(["Off, and it stays off until someone switches it on.", why, screen.getByRole("note").textContent]);
    fireEvent.click(toggle);
    expect(commands(backend)).toEqual([]);
    cleanup();
    // On, it can be switched off from anywhere.
    const on = await renderTab("remote");
    const switchedOn = screen.getByRole("switch", { name: "Upload automatically" });
    expect([switchedOn.getAttribute("aria-checked"), held(switchedOn)]).toEqual(["true", false]);
    fireEvent.click(switchedOn);
    await waitFor(() => expect(commands(on.backend)).toEqual([{ name: "setAuto", args: ["tok", false] }]));
  });

  it("shows the backend's notice for a page opened on the station computer at an address that does not name it, and holds the same controls", async () => {
    const { backend } = await renderTab(uploadAnswer("address", { actions: ["change_settings", "upload_now"] }));
    const notice = screen.getByRole("note");
    expect(notice.textContent).toBe(
      "This page is open at an address that does not name this computer. A key and a storage setting are entered only where the page is open at http://localhost or 127.0.0.1 on the station computer. Open it there, with the same port, to set upload up or change it. Everything else works from here.",
    );
    expect(screen.getAllByRole("note")).toHaveLength(1);
    for (const button of [within(stateLine()).getByRole("button", { name: "Change settings" }), within(card("Set-up")).getByRole("button", { name: "Replace key" })]) {
      expect([held(button), button.getAttribute("aria-describedby")]).toEqual([true, notice.id]);
      fireEvent.click(button);
    }
    const toggle = screen.getByRole("switch", { name: "Upload automatically" });
    expect(held(toggle)).toBe(true);
    expect(describedBy(toggle)[1]).toBe("This page is open at an address that does not name this computer. To enter a key or a setting, open it on the station computer at http://localhost with the same port, or at 127.0.0.1.");
    fireEvent.click(toggle);
    expect(screen.queryByRole("form")).toBeNull();
    expect(commands(backend)).toEqual([]);
  });

  it.each(["station.example.com", "192.0.2.10", "example-station", ""])("holds the same controls when the page was opened under another address than the computer's own, whatever the backend says: %s", async (pageHost) => {
    // The backend takes this browser for the station computer, as it would behind a forwarder that adds no header.
    const { backend, onQuestionChange } = await renderTab(uploadAnswer("waiting", { actions: ["change_settings", "replace_key", "upload_now"] }), { pageHost });
    const notice = screen.getByRole("note");
    expect(notice.textContent).toBe(
      "Upload is set up and changed at the station computer only. This page was not opened at the station computer's own address, so a key or a storage setting typed here could travel over a network. To type them, open this page in a browser on the station computer, at its localhost address. From here you can watch uploads, pause and start them, hold a batch back and release it, test the connection and forget the key.",
    );
    const entry = [...within(stateLine()).getAllByRole("button", { name: /Change settings|Replace key/ }), within(card("Set-up")).getByRole("button", { name: "Change" }), within(card("Set-up")).getByRole("button", { name: "Replace key" })];
    for (const button of entry) {
      expect([held(button), button.getAttribute("aria-describedby")]).toEqual([true, notice.id]);
      fireEvent.click(button);
    }
    const toggle = screen.getByRole("switch", { name: "Upload automatically" });
    expect(held(toggle)).toBe(true);
    expect(describedBy(toggle)).toEqual(["Off, and it stays off until someone switches it on.", notice.textContent]);
    fireEvent.click(toggle);
    // No form opened, so nothing could be typed, and nothing was sent.
    expect(screen.queryByRole("form")).toBeNull();
    expect(document.querySelector("input[type=password]")).toBeNull();
    expect(commands(backend)).toEqual([]);
    expect(onQuestionChange).not.toHaveBeenCalledWith(true);
    // Watching and the plain commands stay.
    fireEvent.click(within(stateLine()).getByRole("button", { name: "Upload now" }));
    await waitFor(() => expect(commands(backend)).toEqual([{ name: "uploadNow", args: ["tok"] }]));
  });

  it.each(["localhost", "127.0.0.1", "[::1]"])("opens the form when the backend says station computer and the page was opened at the computer's own address: %s", async (pageHost) => {
    await renderTab("needs_key", { pageHost });
    expect(screen.queryByRole("note")).toBeNull();
    fireEvent.click(within(stateLine()).getByRole("button", { name: "Enter access key" }));
    expect(screen.getByRole("form")).toBeTruthy();
  });

  it("shows the backend's own notice, once, when both the backend and the page say another device", async () => {
    await renderTab("remote", { pageHost: "station.example.com" });
    expect(screen.getAllByRole("note")).toHaveLength(1);
    expect(screen.getByRole("note").textContent).toMatch(/^Upload is set up and changed at the station computer only\. This page is open on another device\./);
  });

  it("can still watch, pause, test and forget the key", async () => {
    const { backend } = await renderTab("remote");
    for (const name of ["Test connection", "Forget key"]) expect(held(within(card("Set-up")).getByRole("button", { name }))).toBe(false);
    fireEvent.click(within(stateLine()).getByRole("button", { name: "Pause uploading" }));
    await screen.findByRole("button", { name: "Carry on" });
    fireEvent.click(within(card("Set-up")).getByRole("button", { name: "Test connection" }));
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend).map((call) => call.name)).toEqual(["pause", "startTest"]);
  });
});

describe("Forget key", () => {
  it("asks first in a dialog of the page, never the browser's own, with the safe answer focused", async () => {
    const confirm = vi.spyOn(window, "confirm");
    const { backend, onQuestionChange } = await renderTab("up_to_date");
    const forget = within(card("Set-up")).getByRole("button", { name: "Forget key" });
    forget.focus();
    fireEvent.click(forget);
    const question = screen.getByRole("alertdialog", { name: "Forget this station's access key?" });
    expect(question.getAttribute("aria-modal")).toBe("true");
    expect(document.activeElement).toBe(within(question).getByRole("button", { name: "Keep the key" }));
    // Worded as asking: where the key is kept, and whether it can be removed, is the station's to say.
    expect(within(question).getByText(/^The station is asked to remove the key from where it keeps it, and this page then shows the station's answer\. If the station cannot remove it, it says so and nothing is changed\. Once the key is forgotten,\s+nothing more is uploaded from this station until someone enters a key again\.$/)).toBeTruthy();
    expect(question.textContent).not.toMatch(/is removed from|keychain|memory/);
    expect(within(question).getAllByRole("listitem").map((item) => item.textContent)).toEqual([
      "Where recordings go: the storage settings are kept.",
      "Every recording on this station, and everything already uploaded.",
      "The list of what was uploaded and what still waits.",
      "Upload automatically stays on, and carries on once a key is entered.",
    ]);
    expect(within(question).getByText("Forgetting does not cancel the key at the storage.")).toBeTruthy();
    expect(within(question).getByText("If someone may have seen or copied it, ask whoever gave it to you to cancel it.", { exact: false })).toBeTruthy();
    expect(within(question).getAllByRole("button").map((button) => button.textContent)).toEqual(["Keep the key", "Forget key"]);
    expect(onQuestionChange).toHaveBeenLastCalledWith(true);
    expect(confirm).not.toHaveBeenCalled();
    expect(commands(backend)).toEqual([]);
  });

  it("keeps the key on Keep the key, on Escape and on a click beside the question, and gives focus back", async () => {
    const { backend, onQuestionChange } = await renderTab("waiting");
    const forget = within(card("Set-up")).getByRole("button", { name: "Forget key" });
    const answers: Array<() => void> = [
      () => fireEvent.click(screen.getByRole("button", { name: "Keep the key" })),
      () => fireEvent.keyDown(window, { key: "Escape" }),
      () => fireEvent.click(document.querySelector(".discard-take-backdrop") as HTMLElement),
    ];
    for (const answer of answers) {
      forget.focus();
      fireEvent.click(forget);
      expect(screen.getByRole("alertdialog")).toBeTruthy();
      answer();
      expect(screen.queryByRole("alertdialog")).toBeNull();
      expect(document.activeElement).toBe(forget);
      expect(onQuestionChange).toHaveBeenLastCalledWith(false);
    }
    expect(commands(backend)).toEqual([]);
    // With the switch off, the question says it stays off.
    fireEvent.click(forget);
    expect(within(screen.getByRole("alertdialog")).getByText("Upload automatically stays off.")).toBeTruthy();
  });

  it("holds focus inside the question while it is open", async () => {
    await renderTab("waiting");
    fireEvent.click(within(card("Set-up")).getByRole("button", { name: "Forget key" }));
    const question = screen.getByRole("alertdialog");
    const [keep, forget] = within(question).getAllByRole("button");
    fireEvent.keyDown(document.activeElement as Element, { key: "Tab" });
    expect(document.activeElement).toBe(forget);
    fireEvent.keyDown(document.activeElement as Element, { key: "Tab" });
    expect(document.activeElement).toBe(keep);
    // Focus sent to the page behind comes back to the question.
    act(() => screen.getByRole("switch", { name: "Upload automatically" }).focus());
    expect(document.activeElement).toBe(question);
  });

  it("forgets the key with who asked, shows the new state and puts focus on the state line", async () => {
    const { backend } = await renderTab("up_to_date");
    fireEvent.click(within(card("Set-up")).getByRole("button", { name: "Forget key" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Forget key" }));
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(await screen.findByRole("heading", { name: "The access key is forgotten. Nothing more is uploaded." })).toBeTruthy();
    expect(commands(backend)).toEqual([{ name: "forgetKey", args: ["tok", "alex"] }]);
    expect(within(card("Set-up")).queryByRole("button", { name: "Forget key" })).toBeNull();
    expect(within(card("Set-up")).getByText("None on this station. Forgotten today at 12:31 by alex.")).toBeTruthy();
    await waitFor(() => expect(document.activeElement).toBe(stateLine().querySelector(".upload-state-text")));
  });

  it("says in the question, in the backend's words, that an earlier key may still be in the keychain, and promises nothing about it", async () => {
    await renderTab("key_left");
    fireEvent.click(within(card("Set-up")).getByRole("button", { name: "Forget key" }));
    const question = screen.getByRole("alertdialog");
    expect(within(question).getByText(/^The station is asked to remove the key from where it keeps it/)).toBeTruthy();
    const notice = uploadAnswer("key_left").notices.find((one) => one.id === "key_left");
    expect(within(question).getByText(`${notice?.headline} ${notice?.detail}`)).toBeTruthy();
    // Apart from the backend's own notice, the question names no place and promises no removal.
    expect((question.textContent ?? "").replace(`${notice?.headline} ${notice?.detail}`, "")).not.toMatch(/is removed from|keychain|memory/);
  });

  it("shows the station's answer when it could not forget the key, and leaves everything as it was", async () => {
    const { backend } = await renderTab("memory");
    backend.next.forgetKey = new UploadHttpError("This computer's keychain could not be reached or would not let go of the access key, so the key is still in it and nothing was changed. Unlock the keychain (logging out and in again does it) and try again.", 409, null, "keychain_failed");
    fireEvent.click(within(card("Set-up")).getByRole("button", { name: "Forget key" }));
    fireEvent.click(within(screen.getByRole("alertdialog")).getByRole("button", { name: "Forget key" }));
    expect((await screen.findByRole("alert")).textContent).toBe("This computer's keychain could not be reached or would not let go of the access key, so the key is still in it and nothing was changed. Unlock the keychain (logging out and in again does it) and try again.");
    expect(within(card("Set-up")).getByRole("button", { name: "Forget key" })).toBeTruthy();
  });
});

describe("holding a batch back", () => {
  const FIRST = "session_20260308-160200_aaaaaa";
  const rows = () => within(within(card("Batches")).getByRole("list", { name: "Batches" })).getAllByRole("listitem");

  it("offers one button for each batch that can be held back, named after what it does and the batch", async () => {
    await renderTab("waiting");
    expect(rows().map((row) => within(row).getAllByRole("button").map((button) => [button.textContent, button.getAttribute("aria-label")]))).toEqual([
      [["Hold back", "Hold back: Yesterday, batch 4"]],
      [["Hold back", "Hold back: Today, batch 1"]],
      [["Hold back", "Hold back: Today, batch 2"]],
    ]);
  });

  it("offers none for a batch the backend says cannot be held back, or says nothing about", async () => {
    const status = uploadAnswer("waiting");
    const { held: _held, can_hold: _can, ...older } = structuredClone(UPLOAD_ANSWERS.waiting.batches as Array<Record<string, unknown>>)[1];
    status.batches = [{ ...status.batches[0], can_hold: false, word: "Practice", state: "practice" }, parseUploadStatus({ ...UPLOAD_ANSWERS.waiting, batches: [older] }).batches[0], status.batches[2]];
    await renderTab(status);
    expect(rows().map((row) => within(row).queryAllByRole("button").length)).toEqual([0, 0, 1]);
  });

  it("holds a batch back and releases it by its id, with the control token, and shows each answer at once", async () => {
    const { backend } = await renderTab("waiting");
    const button = within(rows()[0]).getByRole("button", { name: "Hold back: Yesterday, batch 4" });
    button.focus();
    fireEvent.click(button);
    const release = await within(rows()[0]).findByRole("button", { name: "Release: Yesterday, batch 4" });
    // The same button, still focused, now says the way out; the row's word is the backend's.
    expect(release).toBe(button);
    expect(document.activeElement).toBe(button);
    expect(rows()[0].querySelector(".upload-batch-word")?.textContent).toBe("Held back");
    expect(within(rows()[1]).getByRole("button").textContent).toBe("Hold back");
    fireEvent.click(release);
    await within(rows()[0]).findByRole("button", { name: "Hold back: Yesterday, batch 4" });
    expect(commands(backend)).toEqual([
      { name: "holdBatch", args: ["tok", FIRST] },
      { name: "releaseBatch", args: ["tok", FIRST] },
    ]);
  });

  it("says in the backend's notice how many batches are held back while another waits, with the row's own mark and sentence", async () => {
    const raw = uploadAnswer("batch_held_back");
    await renderTab("batch_held_back");
    expect(within(stateLine()).getByRole("heading", { name: "1 batch is waiting to be uploaded: 37 takes, 3.9 GB." })).toBeTruthy();
    const notice = screen.getByRole("note");
    expect(notice.textContent?.trim()).toBe(`${raw.notices[0].headline} ${raw.notices[0].detail}`);
    expect(notice.textContent).toMatch(/^1 batch is held back on this station: no more takes of it are uploaded until released\./);
    expect(notice.className).toBe("upload-notice upload-notice--held_back");
    const row = rows()[0];
    expect(within(row).getByText(/Held back: no more takes of it are uploaded until it is released\.$/)).toBeTruthy();
    expect(row.querySelector("svg")?.getAttribute("class")).toBe("outcome-icon upload-mark upload-mark--paused");
    expect(within(row).getByRole("button").textContent).toBe("Release");
  });

  it("says that a batch is held back when nothing else is left to send, and never reads as up to date", async () => {
    await renderTab("held_back");
    const line = stateLine();
    expect(within(line).getByRole("heading", { name: "1 batch is held back on this station: no more takes of it are uploaded until released." })).toBeTruthy();
    expect(within(line).getByText(/^Nothing else is waiting to be uploaded\. No more takes of a batch that is held back are uploaded/)).toBeTruthy();
    expect(within(line).queryAllByRole("button")).toEqual([]);
    // The state line says it, so no notice repeats it.
    expect(screen.queryAllByRole("note")).toEqual([]);
    expect(document.body.textContent).not.toMatch(/Every finished batch is uploaded|up to date/i);
    // A batch that is held always has its way out, also when the backend does not say it can be held.
    expect(rows().map((row) => within(row).getByRole("button").textContent)).toEqual(["Release", "Hold back", "Hold back"]);
  });

  it("offers Upload now on a held batch's state line when the backend says its own files still wait", async () => {
    const detail = "Takes of a batch that is held back were uploaded before its own files, which describe them, were sent. Press Upload now to send them.";
    const { backend } = await renderTab(uploadAnswer("held_back", { actions: ["upload_now"], detail }));
    const line = stateLine();
    expect(within(line).getByText(detail)).toBeTruthy();
    fireEvent.click(within(line).getByRole("button", { name: "Upload now" }));
    await waitFor(() => expect(commands(backend).map((command) => command.name)).toContain("uploadNow"));
  });

  it("draws the notice of holds that cannot be read with the attention mark, as the backend worded it", async () => {
    const notice = { id: "holds_unreadable", headline: "This station cannot read which batches are held back.", detail: "The folder on its recordings disk that keeps the holds cannot be looked into." };
    await renderTab(uploadAnswer("held_back", { notices: [notice] }));
    const drawn = screen.getByRole("note");
    expect(drawn.textContent?.trim()).toBe(`${notice.headline} ${notice.detail}`);
    expect(drawn.querySelector("svg.upload-mark")?.getAttribute("class")).toContain("upload-mark--attention");
  });

  it("shows the backend's sentence when the hold could not be written, and leaves the batch as it was", async () => {
    const { backend } = await renderTab("waiting");
    const refusal = "The batch could not be held back: the hold could not be written to this station's recordings disk. No hold was written for it. This station's log says why.";
    backend.next.holdBatch = new UploadHttpError(refusal, 503, null, "hold_not_noted");
    const button = within(rows()[0]).getByRole("button");
    button.focus();
    fireEvent.click(button);
    expect((await screen.findByRole("alert")).textContent).toBe(refusal);
    expect(within(rows()[0]).getByRole("button", { name: "Hold back: Yesterday, batch 4" })).toBe(button);
    expect(document.activeElement).toBe(button);
    expect(rows()[0].querySelector(".upload-batch-word")?.textContent).toBe("Waiting");
  });

  it("keeps every hold button in place while one command is on its way, and sends it once", async () => {
    const { backend } = await renderTab("waiting");
    let answer: (status: UploadStatus) => void = () => undefined;
    backend.holdBatch = (...args) => {
      backend.calls.push({ name: "holdBatch", args });
      return new Promise<UploadStatus>((resolve) => {
        answer = resolve;
      });
    };
    const [first, second] = rows().map((row) => within(row).getByRole("button"));
    fireEvent.click(first);
    fireEvent.click(first);
    fireEvent.click(second);
    expect([held(first), first.getAttribute("aria-busy"), held(second), second.getAttribute("aria-busy")]).toEqual([true, "true", true, "false"]);
    expect(held(screen.getByRole("button", { name: "Upload now" }))).toBe(true);
    await act(async () => answer(uploadAnswer("batch_held_back")));
    expect(commands(backend)).toEqual([{ name: "holdBatch", args: ["tok", FIRST] }]);
    expect(held(within(rows()[1]).getByRole("button"))).toBe(false);
  });
});
