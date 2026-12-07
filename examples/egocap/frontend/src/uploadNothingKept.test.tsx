// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Nothing typed into the Upload tab is kept by the page. Each test plants marker values in every box, in an
 * imported settings file and in a certificate authority file, takes one way out of the form (a save, a cancel, a
 * refusal, closing the dialog, the station rule no longer holding, an error while the tab is drawn), and then
 * looks for the markers in everything the page can keep or show: the whole document with every attribute, the
 * value of every field, web storage, the address, cookies, what was logged, and every call the backend received
 * other than the one request that is meant to carry each value. What a settings file holds is looked for the
 * same way while the form is still open: it is never put on the screen at all.
 */
import { afterEach, beforeEach, describe, expect, it, vi, type Mock } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { SettingsPanel, type SettingsBackend } from "./SettingsPanel";
import { OPERATOR_SETTINGS_FIXTURE, SETTINGS_FIXTURE, STATIONS_FIXTURE, TASK_FILES_FIXTURE, TOOLS_FIXTURE } from "./settingsTestDoubles";
import { SETUP_READY } from "./setupTestDoubles";
import { REAL_UPLOAD_BACKEND, UPLOAD_NOT_REACHED, UPLOAD_UNREADABLE_ANSWER, UploadHttpError, type UploadStatus } from "./uploadApi";
import { UPLOAD_TAB_FAILED } from "./uploadParts";
import { ENTRY_CLOSED, UploadTab } from "./UploadTab";
import { UPLOAD_ANSWERS, fakeUploadBackend, uploadAnswer, type FakeUploadBackend, type UploadAnswerName } from "./uploadTestDoubles";

/** One marker for each thing that can be typed or chosen. No other text on the page holds any of them. */
const MARK = {
  endpoint: "https://marker-address.example.com",
  bucket: "marker-bucket",
  region: "marker-region",
  kept: "marker/kept-folder",
  aligned: "marker/aligned-folder",
  flagged: "marker/flagged-folder",
  proxy: "http://marker-proxy.example.com:3128",
  authority: "marker-authority-file-text",
  fromFile: "marker-value-only-in-the-file",
  keyId: "marker-key-id-part",
  secret: "marker-secret-part",
  token: "marker-third-part",
};
const SETTING_MARKS = [MARK.endpoint, MARK.bucket, MARK.region, MARK.kept, MARK.aligned, MARK.flagged, MARK.proxy, MARK.authority, MARK.fromFile];
const KEY_MARKS = [MARK.keyId, MARK.secret, MARK.token];
/** The part every marker shares, so a marker cut short or joined to other text is found as well. */
const ANY_MARK = "marker";

const LOGGERS = ["log", "info", "warn", "error", "debug", "trace"] as const;
let logged: Mock[] = [];
let startingAddress = "";

beforeEach(() => {
  logged = LOGGERS.map((name) => vi.spyOn(console, name).mockImplementation(() => undefined) as unknown as Mock);
  startingAddress = window.location.href;
  window.localStorage.clear();
  window.sessionStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

/** Everything of the page that could hold a typed value, as one text. */
function everythingThePageHolds(): string {
  const fields = Array.from(document.querySelectorAll<HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement>("input, textarea, select")).map((field) => field.value);
  const storage = [window.localStorage, window.sessionStorage].flatMap((store) => Array.from({ length: store.length }, (_unused, index) => `${store.key(index)}=${store.getItem(store.key(index) as string)}`));
  const logs = logged.flatMap((spy) => spy.mock.calls.map((call) => call.map((part) => (part instanceof Error ? `${part.message} ${part.stack}` : typeof part === "string" ? part : JSON.stringify(part))).join(" ")));
  return [document.documentElement.outerHTML, ...fields, ...storage, window.location.href, document.cookie, window.history.state === null ? "" : JSON.stringify(window.history.state), ...logs].join("\n");
}

/** Expect the page to hold no marker at all, and to be where it was. */
function expectNothingKept() {
  expect(everythingThePageHolds()).not.toContain(ANY_MARK);
  expect(window.location.href).toBe(startingAddress);
  expect(window.localStorage.length + window.sessionStorage.length).toBe(0);
}

/** The tab over a backend in memory, with the form opened by the named button. */
async function openForm(initial: UploadAnswerName, button: string) {
  const backend = fakeUploadBackend(initial);
  const view = render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
  fireEvent.click((await screen.findAllByRole("button", { name: button }))[0]);
  return { backend, view };
}

const type = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
const choose = (label: string, file: File) => fireEvent.change(screen.getByLabelText(label), { target: { files: [file] } });

/** What the form says once a settings file is read. */
const FILE_READ = /^The settings file is read\. What it sets is not shown/;

/** A settings file that sets everything, each value a marker of its own. */
const MARKER_FILE = {
  egocap_upload_settings: 1,
  endpoint: "https://marker-file-address.example.com",
  bucket: "marker-file-bucket",
  region: "marker-file-region",
  kept_folder: "marker-file/kept",
  aligned_folder: "marker-file/aligned",
  flagged_folder: "marker-file/flagged",
  proxy: "http://marker-file-proxy.example.com:3128",
  ca_pem: "marker-file-authority-text",
  later_setting: MARK.fromFile,
};

/** Import the marker file. */
async function importMarkerFile() {
  choose("Choose the settings file", new File([JSON.stringify(MARKER_FILE)], "marker-settings.json"));
  await screen.findByText(FILE_READ);
}

/** Fill the whole form with markers: an imported file, every box typed over it, a certificate authority file, a
 * proxy and all three parts of a key. */
async function plantEverything() {
  await importMarkerFile();
  type("Storage address", MARK.endpoint);
  type("Bucket", MARK.bucket);
  type("Region", MARK.region);
  type("Folder for kept takes", MARK.kept);
  type("Folder for time-aligned copies", MARK.aligned);
  type("Folder for flagged and quarantined takes", MARK.flagged);
  (document.querySelector("details.upload-more") as HTMLDetailsElement).open = true;
  fireEvent.change(screen.getByLabelText("Proxy"), { target: { value: "address" } });
  type("Proxy address", MARK.proxy);
  choose("Choose the certificate authority file", new File([MARK.authority], "marker-authority.pem"));
  await screen.findByText("A file is chosen. It is sent when you save.", { exact: false });
  type("Access key ID", MARK.keyId);
  type("Secret key", MARK.secret);
  fireEvent.click(screen.getByLabelText("This key runs out after some hours or days"));
  type("Session token", MARK.token);
}

/** Every call the backend received, as text, by name. */
const callsAsText = (backend: FakeUploadBackend, name: string) => JSON.stringify(backend.calls.filter((call) => call.name === name));
const otherCallsAsText = (backend: FakeUploadBackend, ...names: string[]) => JSON.stringify(backend.calls.filter((call) => !names.includes(call.name)));

describe("what a settings file holds", () => {
  it("is in no part of the page while the form is open: no text, no attribute, no box, no storage, no log", async () => {
    await openForm("not_set_up", "Set up upload");
    await importMarkerFile();
    (document.querySelector("details.upload-more") as HTMLDetailsElement).open = true;
    // Unlike what is typed, it is not even in a box: a camera pointed at the screen films none of it.
    expectNothingKept();
    expect(screen.getAllByText("Set by the settings file.").length).toBeGreaterThan(5);
  });

  it("is sent once, in the settings' request, and is gone after the save", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    await importMarkerFile();
    type("Access key ID", MARK.keyId);
    type("Secret key", MARK.secret);
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await screen.findByRole("button", { name: "Stop the test" });
    expectNothingKept();
    expect(backend.calls.find((call) => call.name === "saveSettings")?.args[1]).toEqual({ settings: MARKER_FILE, merge: false, operator: "alex" });
    expect(otherCallsAsText(backend, "saveSettings", "saveKey")).not.toContain(ANY_MARK);
  });

  it("is gone after Cancel, after the file is put aside, and when the tab leaves the page", async () => {
    for (const leave of ["Cancel", "Do not use the settings file", "unmount"]) {
      const { backend, view } = await openForm("not_set_up", "Set up upload");
      await importMarkerFile();
      if (leave === "unmount") view.unmount();
      else fireEvent.click(screen.getByRole("button", { name: leave }));
      expectNothingKept();
      if (leave === "Do not use the settings file") {
        // The form is still open, and a save sends nothing of the file.
        fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
        await waitFor(() => expect(backend.calls.some((call) => call.name === "saveSettings")).toBe(true));
      }
      expect(JSON.stringify(backend.calls)).not.toContain(ANY_MARK);
      cleanup();
    }
  });

  it("is kept nowhere and sent nowhere when the file holds something named like a key", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    choose("Choose the settings file", new File([JSON.stringify({ ...MARKER_FILE, secret_key: "marker-secret-inside-the-file" })], "marker-settings.json"));
    await screen.findByRole("alert");
    expectNothingKept();
    // Whatever is saved next, nothing of the refused file goes with it.
    type("Bucket", "plain-bucket");
    for (let saves = 1; saves <= 2; saves += 1) {
      backend.next.saveSettings = new UploadHttpError("The storage address is missing.", 400, "endpoint");
      fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
      await waitFor(() => expect(backend.calls.filter((call) => call.name === "saveSettings")).toHaveLength(saves));
      await act(async () => undefined);
    }
    expect(JSON.stringify(backend.calls)).not.toContain(ANY_MARK);
    expectNothingKept();
  });

  it("is dropped when the backend refuses the file itself, and is not sent with the next save", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    await importMarkerFile();
    backend.next.saveSettings = new UploadHttpError("The settings hold something this station does not know.", 400, "settings");
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await screen.findByRole("alert");
    expectNothingKept();
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await waitFor(() => expect(backend.calls.filter((call) => call.name === "saveSettings")).toHaveLength(2));
    const [first, second] = backend.calls.filter((call) => call.name === "saveSettings").map((call) => JSON.stringify(call.args));
    expect([first.includes(ANY_MARK), second.includes(ANY_MARK)]).toEqual([true, false]);
  });
});

describe("what is typed into the Upload tab", () => {
  it("is in no attribute of the document while it is being typed: the boxes are not controlled by the page's state", async () => {
    await openForm("not_set_up", "Set up upload");
    await plantEverything();
    // The boxes hold what was typed, as they must while the form is open...
    expect((screen.getByLabelText("Secret key") as HTMLInputElement).value).toBe(MARK.secret);
    expect((screen.getByLabelText("Storage address") as HTMLInputElement).value).toBe(MARK.endpoint);
    // ...and nothing else of the page does: no attribute, no text, no file name.
    expect(document.documentElement.outerHTML).not.toContain(ANY_MARK);
    expect(window.localStorage.length + window.sessionStorage.length).toBe(0);
    expect(window.location.href).toBe(startingAddress);
  });

  it("is gone after a save, and was sent only in the request that carries it", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    await plantEverything();
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await screen.findByRole("button", { name: "Stop the test" });
    expectNothingKept();
    // Each value reached the backend once, in its own request.
    const settings = callsAsText(backend, "saveSettings");
    const key = callsAsText(backend, "saveKey");
    for (const mark of SETTING_MARKS) expect([mark, settings.split(mark).length - 1]).toEqual([mark, 1]);
    // What was typed in a box went in place of the file's value for it.
    for (const replaced of [MARKER_FILE.endpoint, MARKER_FILE.bucket, MARKER_FILE.proxy, MARKER_FILE.ca_pem]) expect(settings).not.toContain(replaced);
    for (const mark of KEY_MARKS) expect([mark, key.split(mark).length - 1]).toEqual([mark, 1]);
    // The key is not in the settings' request, nor the settings in the key's, nor either in any other call.
    for (const mark of KEY_MARKS) expect(settings).not.toContain(mark);
    for (const mark of SETTING_MARKS) expect(key).not.toContain(mark);
    expect(otherCallsAsText(backend, "saveSettings", "saveKey")).not.toContain(ANY_MARK);
    expect(backend.calls.filter((call) => call.name === "saveSettings" || call.name === "saveKey")).toHaveLength(2);
    // Opened again, the form is empty.
    fireEvent.click(screen.getAllByRole("button", { name: "Change" })[0]);
    expectNothingKept();
  });

  it("is gone after Cancel, and after Escape, and nothing was sent", async () => {
    for (const leave of [() => fireEvent.click(screen.getByRole("button", { name: "Cancel" })), () => fireEvent.keyDown(window, { key: "Escape" })]) {
      const { backend } = await openForm("not_set_up", "Set up upload");
      await plantEverything();
      leave();
      expect(screen.queryByRole("form")).toBeNull();
      expectNothingKept();
      expect(JSON.stringify(backend.calls)).not.toContain(ANY_MARK);
      fireEvent.click(screen.getByRole("button", { name: "Set up upload" }));
      expectNothingKept();
      cleanup();
    }
  });

  it("is gone when the tab is taken off the page with the form open", async () => {
    const { view } = await openForm("not_set_up", "Set up upload");
    await plantEverything();
    view.unmount();
    expectNothingKept();
  });

  it("leaves no key on the page when the key is refused, though the form stays open", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    await plantEverything();
    backend.next.saveKey = new UploadHttpError("The storage did not take this key.", 409, null, "key_not_accepted");
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await screen.findByRole("alert");
    expect(screen.getByRole("form")).toBeTruthy();
    // The settings were saved and emptied; the refused key was emptied before its answer came.
    expectNothingKept();
    expect(otherCallsAsText(backend, "saveSettings", "saveKey")).not.toContain(ANY_MARK);
  });

  it("stays only in the settings' boxes when a setting is refused, the key's boxes emptied, and is gone once the form is cancelled", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    await plantEverything();
    for (const refusal of [new UploadHttpError("The storage address must start with https://.", 400, "endpoint"), new UploadHttpError("HTTP 413", 413), new UploadHttpError("HTTP 500", 500), new TypeError(`could not send ${MARK.secret}`)]) {
      backend.next.saveSettings = refusal;
      fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
      await screen.findByRole("alert");
      await waitFor(() => expect(screen.getByRole("button", { name: "Save and test" }).getAttribute("aria-busy")).toBe("false"));
      // To be corrected, the settings' boxes still hold what was typed; the document's own text and attributes do not.
      expect((screen.getByLabelText("Storage address") as HTMLInputElement).value).toBe(MARK.endpoint);
      expect(document.documentElement.outerHTML).not.toContain(ANY_MARK);
      // The key does not wait in its boxes behind settings that are still to be corrected.
      expect(["Access key ID", "Secret key", "Session token"].map((label) => (screen.getByLabelText(label) as HTMLInputElement).value)).toEqual(["", "", ""]);
    }
    // The key was never sent: the settings were refused first.
    expect(callsAsText(backend, "saveKey")).toBe("[]");
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expectNothingKept();
  });

  it("is not in the error when the save cannot reach the backend, whatever that error says", async () => {
    const { backend } = await openForm("needs_key", "Enter access key");
    type("Access key ID", MARK.keyId);
    type("Secret key", MARK.secret);
    backend.next.saveKey = new TypeError(`Failed to fetch: ${MARK.secret}`);
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    expect((await screen.findByRole("alert")).textContent).toBe(UPLOAD_NOT_REACHED);
    expectNothingKept();
  });

  it("is gone, with the form, when the station refuses a save as not its own computer's (403)", async () => {
    for (const call of ["saveSettings", "saveKey"] as const) {
      const { backend } = await openForm("not_set_up", "Set up upload");
      await plantEverything();
      backend.next[call] = new UploadHttpError("Keys and storage settings are typed at the station computer.", 403);
      fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
      await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
      expect(screen.getByRole("alert").textContent).toBe("Keys and storage settings are typed at the station computer.");
      expectNothingKept();
      // Nothing more was sent after the refusal.
      expect(backend.calls.filter((sent) => sent.name !== "load").at(-1)?.name).toBe(call);
      cleanup();
    }
  });

  it("is gone, with the form, as soon as a status says this page is not the station computer's", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    await plantEverything();
    const remote = uploadAnswer("remote");
    backend.status = { ...uploadAnswer("not_set_up"), at_station: false, notices: remote.notices };
    await waitFor(() => expect(screen.queryByRole("form")).toBeNull(), { timeout: 4000 });
    expect(screen.getByRole("alert").textContent).toBe(ENTRY_CLOSED);
    expectNothingKept();
    expect(JSON.stringify(backend.calls)).not.toContain(ANY_MARK);
  });

  it("is gone, with the form, when the control token changes, and the form does not come back by itself", async () => {
    const backend = fakeUploadBackend("not_set_up");
    const view = render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
    fireEvent.click(await screen.findByRole("button", { name: "Set up upload" }));
    await plantEverything();
    view.rerender(<UploadTab controlToken="tok-2" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
    expect(screen.queryByRole("form")).toBeNull();
    expectNothingKept();
    await screen.findByRole("button", { name: "Set up upload" });
    expect(screen.queryByRole("form")).toBeNull();
    expectNothingKept();
    expect(JSON.stringify(backend.calls)).not.toContain(ANY_MARK);
  });

  it("is sent no further when the form leaves the page while the settings are on their way: no key, no test", async () => {
    const { backend, view } = await openForm("not_set_up", "Set up upload");
    await plantEverything();
    let release: (status: UploadStatus) => void = () => undefined;
    backend.saveSettings = (...args) => {
      backend.calls.push({ name: "saveSettings", args });
      return new Promise((resolve) => (release = resolve));
    };
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await waitFor(() => expect(backend.calls.some((call) => call.name === "saveSettings")).toBe(true));
    view.unmount();
    await act(async () => release(uploadAnswer("needs_key")));
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(backend.calls.map((call) => call.name).filter((name) => name !== "load")).toEqual(["saveSettings"]);
    expectNothingKept();
  });

  it("is not printed, and nothing of the tab stays, when drawing the tab fails with the form open", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    await plantEverything();
    // A status the page cannot draw: the next read brings it, and drawing the tab throws.
    backend.status = { ...uploadAnswer("not_set_up"), setup: null } as unknown as UploadStatus;
    expect((await screen.findByRole("alert", undefined, { timeout: 4000 })).textContent).toBe(UPLOAD_TAB_FAILED);
    expect(screen.queryByRole("form")).toBeNull();
    expect(document.querySelectorAll("input, select, textarea")).toHaveLength(0);
    // The error itself was logged by the framework; nothing typed is in it or anywhere else.
    expect(logged.some((spy) => spy.mock.calls.length > 0)).toBe(true);
    expectNothingKept();
    expect(JSON.stringify(backend.calls)).not.toContain(ANY_MARK);
  });

  it("is not on the page when a refusal names a box in words no selector could take", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    await plantEverything();
    for (const field of ['a"b', "x] , body", "constructor", "__proto__", ""]) {
      backend.next.saveSettings = new UploadHttpError("refused", 400, field);
      fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
      await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("refused"));
      await waitFor(() => expect(screen.getByRole("button", { name: "Save and test" }).getAttribute("aria-busy")).toBe("false"));
      // The form is still there, as typed, and nothing was thrown.
      expect((screen.getByLabelText("Storage address") as HTMLInputElement).value).toBe(MARK.endpoint);
    }
    expect(logged.every((spy) => spy.mock.calls.length === 0)).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expectNothingKept();
  });
});

describe("what a status holds beyond what the page knows", () => {
  it("never reaches the page: values planted in unknown fields, and in place of a yes or no, are not drawn", async () => {
    const raw = structuredClone(UPLOAD_ANSWERS.waiting) as Record<string, any>;
    raw.endpoint = MARK.endpoint;
    raw.settings = { endpoint: MARK.endpoint, bucket: MARK.bucket };
    raw.setup.settings.endpoint = MARK.endpoint;
    raw.setup.settings.which = { endpoint: MARK.endpoint, "marker-name": true, bucket: { name: MARK.bucket } };
    raw.setup.key.access_key_id = MARK.keyId;
    raw.setup.key.where = "marker-where";
    raw.test.endpoint = ANY_MARK;
    raw.batches[0].destination = MARK.kept;
    raw.line.url = ANY_MARK;
    raw.auto.marker = ANY_MARK;
    raw.notices = [{ id: "memory", headline: "h", detail: "d", bucket: MARK.bucket }];
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(raw), { status: 200 })));
    render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={REAL_UPLOAD_BACKEND} />);
    await screen.findByRole("region", { name: "Batches" });
    expectNothingKept();
    fireEvent.click(screen.getByRole("button", { name: "Change" }));
    expectNothingKept();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    fireEvent.click(screen.getByRole("button", { name: "Forget key" }));
    expectNothingKept();
    await act(async () => undefined);
  });
});

describe("what is typed, through the page's own calls", () => {
  /** A backend over `fetch` that answers like the real one and keeps every request. */
  function stubRoutes() {
    const requests: Array<{ url: string; method: string; headers: string; body: string }> = [];
    const answers: Record<string, UploadAnswerName> = { "GET /api/upload": "not_set_up", "PUT /api/upload/settings": "needs_key", "PUT /api/upload/key": "needs_test", "POST /api/upload/test": "testing" };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init: RequestInit = {}) => {
        const method = init.method ?? "GET";
        requests.push({ url, method, headers: JSON.stringify(init.headers ?? {}), body: typeof init.body === "string" ? init.body : "" });
        // Once the test was started, a read says it runs.
        const name = requests.some((request) => request.url === "/api/upload/test") ? "testing" : answers[`${method} ${url}`];
        return new Response(JSON.stringify(UPLOAD_ANSWERS[name]), { status: 200 });
      }),
    );
    return requests;
  }

  it("leaves in one request body each, and in no address, header, storage, log or other request", async () => {
    const requests = stubRoutes();
    render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={REAL_UPLOAD_BACKEND} />);
    fireEvent.click(await screen.findByRole("button", { name: "Set up upload" }));
    await plantEverything();
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await screen.findByRole("button", { name: "Stop the test" });
    expectNothingKept();
    const carrying = requests.filter((request) => request.body.includes(ANY_MARK));
    expect(carrying.map((request) => `${request.method} ${request.url}`)).toEqual(["PUT /api/upload/settings", "PUT /api/upload/key"]);
    for (const mark of SETTING_MARKS) expect([mark, carrying[0].body.includes(mark), carrying[1].body.includes(mark)]).toEqual([mark, true, false]);
    for (const mark of KEY_MARKS) expect([mark, carrying[0].body.includes(mark), carrying[1].body.includes(mark)]).toEqual([mark, false, true]);
    // No address and no header of any request holds a marker.
    expect(requests.map((request) => `${request.url} ${request.headers}`).join("\n")).not.toContain(ANY_MARK);
    // The key's request is a PUT whose body is the key and who saved it, and nothing else.
    expect(Object.keys(JSON.parse(carrying[1].body)).sort()).toEqual(["access_key_id", "operator", "secret_key", "session_token"]);
  });

  it("is not in what the page shows when an answer of 200 is not JSON and repeats what it was sent", async () => {
    const requests = stubRoutes();
    render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={REAL_UPLOAD_BACKEND} />);
    fireEvent.click(await screen.findByRole("button", { name: "Set up upload" }));
    await plantEverything();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init: RequestInit = {}) => {
        requests.push({ url, method: init.method ?? "GET", headers: "", body: typeof init.body === "string" ? init.body : "" });
        // Something between the page and the station that answers 200 with what it was sent, as text.
        return new Response(`${typeof init.body === "string" ? init.body.slice(13) : ""} was not accepted`, { status: 200 });
      }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    // One fixed sentence, never the reader's own message, which quotes the start of what it was given.
    await waitFor(() => expect(screen.getByRole("alert").querySelector("p")?.textContent).toBe(UPLOAD_UNREADABLE_ANSWER));
    expect(document.documentElement.outerHTML).not.toContain(ANY_MARK);
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expectNothingKept();
  });

  it("is sent with nothing that lets it be kept or passed on: no cache, no redirect followed, no keepalive", async () => {
    const seen: RequestInit[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init: RequestInit = {}) => {
        seen.push(init);
        return new Response(JSON.stringify(UPLOAD_ANSWERS[url === "/api/upload/test" ? "testing" : url === "/api/upload" ? "needs_key" : "needs_test"]), { status: 200 });
      }),
    );
    render(<UploadTab controlToken="marker-control-token" operatorName={null} onQuestionChange={vi.fn()} backend={REAL_UPLOAD_BACKEND} />);
    fireEvent.click((await screen.findAllByRole("button", { name: "Enter access key" }))[0]);
    type("Access key ID", MARK.keyId);
    type("Secret key", MARK.secret);
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await waitFor(() => expect(seen.filter((init) => init.method === "POST")).toHaveLength(1));
    expect(seen.length).toBeGreaterThanOrEqual(3);
    for (const init of seen) expect([init.cache, init.redirect, init.keepalive, init.credentials, init.mode]).toEqual(["no-store", "error", undefined, undefined, undefined]);
    await act(async () => undefined);
  });

  it("is not in what the page shows or logs when the backend refuses it and its answer is not JSON", async () => {
    const requests = stubRoutes();
    render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={REAL_UPLOAD_BACKEND} />);
    fireEvent.click(await screen.findByRole("button", { name: "Set up upload" }));
    await plantEverything();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init: RequestInit = {}) => {
        requests.push({ url, method: init.method ?? "GET", headers: "", body: typeof init.body === "string" ? init.body : "" });
        // A proxy's error page that repeats the request back, as some do.
        return new Response(`<html>bad gateway: ${typeof init.body === "string" ? init.body : ""}</html>`, { status: 502 });
      }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    expect(Array.from((await screen.findByRole("alert")).querySelectorAll("p")).map((line) => line.textContent)).toEqual(["HTTP 502", "The access key's boxes were emptied: enter the key again before you save."]);
    expect(document.documentElement.outerHTML).not.toContain(ANY_MARK);
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expectNothingKept();
  });
});

describe("what is typed, with the Settings dialog around the tab", () => {
  const SETTINGS_BACKEND: SettingsBackend = {
    loadDeployment: async () => SETTINGS_FIXTURE,
    loadStationSetup: async () => ({ operator: OPERATOR_SETTINGS_FIXTURE, tools: TOOLS_FIXTURE, taskFiles: TASK_FILES_FIXTURE, stations: STATIONS_FIXTURE }),
    loadTaskFile: async () => ({ name: "", format: "", tasks: [] }),
    saveOperator: async () => OPERATOR_SETTINGS_FIXTURE,
    importTaskFile: async () => ({ ...TASK_FILES_FIXTURE, file: { name: "", format: "", tasks: [] } }),
    removeTaskFile: async () => TASK_FILES_FIXTURE,
    addStation: async () => STATIONS_FIXTURE,
    updateStation: async () => STATIONS_FIXTURE,
    deleteStation: async () => STATIONS_FIXTURE,
    selectStation: async () => STATIONS_FIXTURE,
    loadSetup: async () => SETUP_READY,
  };

  /** Settings open on the Upload tab with the form filled with markers. */
  async function settingsWithForm() {
    const backend = fakeUploadBackend("not_set_up");
    const onClose = vi.fn();
    const view = render(
      <SettingsPanel open onClose={onClose} sidebarWidth={460} sidebarDefault={460} onResetSidebar={vi.fn()} sidebarOpen onSidebarOpen={vi.fn()} handViewShown onHandViewShown={vi.fn()} controlToken="tok" onOpenTool={vi.fn()} initialTab="upload" operatorName="alex" backend={SETTINGS_BACKEND} uploadBackend={backend} />,
    );
    fireEvent.click(await screen.findByRole("button", { name: "Set up upload" }));
    await plantEverything();
    return { backend, onClose, view };
  }

  it("is gone when another tab is chosen with the form open, and the form is empty on coming back", async () => {
    const { backend } = await settingsWithForm();
    fireEvent.click(screen.getByRole("button", { name: "Display" }));
    expectNothingKept();
    fireEvent.click(screen.getByRole("button", { name: "Upload" }));
    await screen.findByRole("button", { name: "Set up upload" });
    expectNothingKept();
    expect(JSON.stringify(backend.calls)).not.toContain(ANY_MARK);
  });

  it("is gone when the dialog is closed with the form open, by its button or by a click beside it", async () => {
    for (const close of [() => fireEvent.click(screen.getByRole("button", { name: "Close" })), () => fireEvent.click(document.querySelector(".settings-backdrop") as HTMLElement)]) {
      const { backend, onClose, view } = await settingsWithForm();
      close();
      expect(onClose).toHaveBeenCalledTimes(1);
      // The page closes the dialog when asked to.
      view.rerender(
        <SettingsPanel open={false} onClose={onClose} sidebarWidth={460} sidebarDefault={460} onResetSidebar={vi.fn()} sidebarOpen onSidebarOpen={vi.fn()} handViewShown onHandViewShown={vi.fn()} controlToken="tok" onOpenTool={vi.fn()} initialTab="upload" operatorName="alex" backend={SETTINGS_BACKEND} uploadBackend={backend} />,
      );
      expectNothingKept();
      expect(JSON.stringify(backend.calls)).not.toContain(ANY_MARK);
      cleanup();
    }
  });

  it("is cancelled by Escape without closing the dialog, and a second Escape then closes it", async () => {
    const { onClose } = await settingsWithForm();
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
    expect(onClose).not.toHaveBeenCalled();
    expectNothingKept();
    await act(async () => undefined);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
