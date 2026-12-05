// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The station rule of the Upload tab's entry form: a key or a storage setting is typed only where the backend
 * says this browser is the station computer and the page was opened at the computer's own address. The form is
 * drawn only while that holds: it is not opened otherwise, an open one is closed and emptied when the rule stops
 * holding or the status is gone, and it does not come back by itself. It is also not opened while a take is being
 * recorded or while the newest read of the status failed.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { SettingsHttpError } from "./settingsApi";
import { typedHere } from "./uploadParts";
import { ENTRY_CLOSED, HELD_WHILE_RECORDING, UploadTab } from "./UploadTab";
import { fakeUploadBackend, uploadAnswer, type FakeUploadBackend } from "./uploadTestDoubles";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const type = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
const SECRET = "marker-secret-part";
const commands = (backend: FakeUploadBackend) => backend.calls.filter((call) => call.name !== "load");
/** The boxes a key could be typed in that are on the page now. */
const keyBoxes = () => ["Access key ID", "Secret key"].filter((label) => screen.queryByLabelText(label) !== null);
/** What a control points at as the reason it is held. */
const reasons = (control: HTMLElement) => (control.getAttribute("aria-describedby") ?? "").split(" ").filter((id) => id !== "").map((id) => document.getElementById(id)?.textContent ?? "");

/** The tab with the key's form open and a key typed in it. */
async function withKeyTyped(backend: FakeUploadBackend) {
  const view = render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
  fireEvent.click((await screen.findAllByRole("button", { name: "Enter access key" }))[0]);
  type("Access key ID", "marker-key-id-part");
  type("Secret key", SECRET);
  return view;
}

describe("which addresses the page's own check accepts", () => {
  it("takes only the names of the computer itself, in every spelling a browser reduces to them", () => {
    const addresses = [
      "http://localhost:8000/",
      "http://LOCALHOST:8000/",
      "http://127.0.0.1:8000/",
      "http://127.1:8000/",
      "http://2130706433:8000/",
      "http://0x7f.0.0.1:8000/",
      "http://[::1]:8000/",
      "http://[0:0:0:0:0:0:0:1]:8000/",
      "http://localhost.:8000/",
      "http://127.0.0.2:8000/",
      "http://[::ffff:127.0.0.1]:8000/",
      "http://0.0.0.0:8000/",
      "http://localhost.station.example:8000/",
      "http://127.0.0.1.station.example:8000/",
      "http://other.localhost:8000/",
      "http://localhost@station.example:8000/",
      "http://station.example/localhost",
      "file:///tmp/index.html",
    ];
    const status = uploadAnswer("not_set_up");
    expect(status.at_station).toBe(true);
    expect(addresses.filter((address) => typedHere(status, new URL(address).hostname))).toEqual(addresses.slice(0, 8));
    // What the backend says is never overridden by the address.
    expect(typedHere({ ...status, at_station: false }, "localhost")).toBe(false);
  });

  it("holds the form's button and opens nothing under any other name, though the backend says this is the station computer", async () => {
    for (const host of ["localhost.station.example", "127.0.0.1.station.example", "0.0.0.0", "", "localhost."]) {
      const backend = fakeUploadBackend("not_set_up");
      render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} pageHost={host} />);
      const button = await screen.findByRole("button", { name: "Set up upload" });
      expect([host, button.getAttribute("aria-disabled")]).toEqual([host, "true"]);
      fireEvent.click(button);
      expect([host, screen.queryByRole("form"), keyBoxes()]).toEqual([host, null, []]);
      cleanup();
    }
  });
});

describe("a form that is open", () => {
  it("is closed and emptied when a later status says this page is not the station computer's, and its key is never sent", async () => {
    const backend = fakeUploadBackend("needs_key");
    await withKeyTyped(backend);
    const remote = uploadAnswer("remote");
    backend.status = { ...uploadAnswer("needs_key"), at_station: false, notices: remote.notices, auto: { ...uploadAnswer("needs_key").auto, held: remote.auto.held } };
    await waitFor(() => expect(screen.getByText(remote.notices[0].headline)).toBeTruthy(), { timeout: 4000 });
    // The notice is shown, the form is gone, and the tab says why.
    expect([screen.queryByRole("form"), keyBoxes()]).toEqual([null, []]);
    expect(screen.getByRole("alert").textContent).toBe(ENTRY_CLOSED);
    expect(screen.queryByRole("button", { name: "Save and test" })).toBeNull();
    expect(document.documentElement.outerHTML).not.toContain("marker");
    expect(commands(backend)).toEqual([]);
    // Focus is not left behind in a form that is gone.
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("region", { name: "Upload state" }).querySelector(".upload-state-text")));
    // Its button is held again, and pressing it opens nothing.
    const button = screen.getAllByRole("button", { name: "Enter access key" })[0];
    expect(button.getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(button);
    expect(screen.queryByRole("form")).toBeNull();
  });

  it("does not come back by itself when the page is the station computer's again", async () => {
    const backend = fakeUploadBackend("needs_key");
    await withKeyTyped(backend);
    backend.status = { ...uploadAnswer("needs_key"), at_station: false, notices: uploadAnswer("remote").notices };
    await waitFor(() => expect(screen.queryByRole("form")).toBeNull(), { timeout: 4000 });
    backend.status = uploadAnswer("needs_key");
    await waitFor(() => expect(screen.getAllByRole("button", { name: "Enter access key" })[0].getAttribute("aria-disabled")).toBe("false"), { timeout: 4000 });
    expect(screen.queryByRole("form")).toBeNull();
    // Opened again by the operator, it is empty.
    fireEvent.click(screen.getAllByRole("button", { name: "Enter access key" })[0]);
    expect((screen.getByLabelText("Secret key") as HTMLInputElement).value).toBe("");
  });

  it("is closed when the control token changes, and no key box is drawn under a first status that says another device", async () => {
    const backend = fakeUploadBackend("needs_key");
    const view = await withKeyTyped(backend);
    const remote = uploadAnswer("remote");
    backend.status = { ...uploadAnswer("needs_key"), at_station: false, notices: remote.notices };
    // The control token changes (entered again): the status is read anew.
    view.rerender(<UploadTab controlToken="tok-2" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
    expect([screen.queryByRole("form"), keyBoxes()]).toEqual([null, []]);
    await screen.findByText(remote.notices[0].headline);
    expect([screen.queryByRole("form"), keyBoxes()]).toEqual([null, []]);
    expect(commands(backend)).toEqual([]);
  });

  it("is closed when the control token is taken away", async () => {
    const backend = fakeUploadBackend("needs_key");
    const view = await withKeyTyped(backend);
    const onQuestionChange = vi.fn();
    view.rerender(<UploadTab controlToken={null} operatorName="alex" onQuestionChange={onQuestionChange} backend={backend} />);
    expect(screen.getByText("Enter the control token in the recording panel to see and change upload.")).toBeTruthy();
    expect(onQuestionChange).toHaveBeenLastCalledWith(false);
    view.rerender(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={onQuestionChange} backend={backend} />);
    await screen.findAllByRole("button", { name: "Enter access key" });
    expect([screen.queryByRole("form"), keyBoxes()]).toEqual([null, []]);
  });

  it("stays, with what was typed, when a take starts: closing it would lose the key that was typed", async () => {
    const backend = fakeUploadBackend("needs_key");
    await withKeyTyped(backend);
    const reads = backend.calls.length;
    backend.status = { ...uploadAnswer("needs_key"), recording: true };
    await waitFor(() => expect(backend.calls.length).toBeGreaterThan(reads + 1), { timeout: 4000 });
    expect((screen.getByLabelText("Secret key") as HTMLInputElement).value).toBe(SECRET);
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await waitFor(() => expect(commands(backend).map((call) => call.name)).toEqual(["saveKey", "startTest"]));
  });
});

describe("a form that is not open", () => {
  it("is not opened while a take is being recorded: its buttons are held, with the reason beside them", async () => {
    const backend = fakeUploadBackend({ ...uploadAnswer("waiting"), recording: true });
    render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
    const sentence = await screen.findByText(HELD_WHILE_RECORDING);
    // The sentence stands in the card whose buttons it holds.
    expect(screen.getByRole("region", { name: "Set-up" }).contains(sentence)).toBe(true);
    for (const name of ["Change", "Replace key"]) {
      const button = screen.getByRole("button", { name });
      expect([name, button.getAttribute("aria-disabled"), button.hasAttribute("disabled"), button.getAttribute("aria-describedby")]).toEqual([name, "true", false, sentence.id]);
      button.focus();
      expect(document.activeElement).toBe(button);
      fireEvent.click(button);
      expect(screen.queryByRole("form")).toBeNull();
    }
    // What does not open the form is not held by the take: any device may send these at any time.
    for (const name of ["Forget key", "Test connection"]) expect([name, screen.getByRole("button", { name }).getAttribute("aria-disabled")]).toEqual([name, "false"]);
    // Once the take has ended the sentence goes and the form opens.
    backend.status = uploadAnswer("waiting");
    await waitFor(() => expect(screen.queryByText(HELD_WHILE_RECORDING)).toBeNull(), { timeout: 4000 });
    fireEvent.click(screen.getByRole("button", { name: "Change" }));
    expect(screen.getByRole("form")).toBeTruthy();
  });

  it("is not opened on a status that could not be read again: the page cannot tell then where it is open", async () => {
    const backend = fakeUploadBackend("needs_key");
    render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
    await screen.findAllByRole("button", { name: "Enter access key" });
    const read = backend.load;
    backend.load = () => Promise.reject(new SettingsHttpError("the backend did not answer in time"));
    const stale = await screen.findByText(/^Upload's state could not be read again/, undefined, { timeout: 4000 });
    const button = screen.getAllByRole("button", { name: "Enter access key" })[0];
    expect([button.getAttribute("aria-disabled"), reasons(button)]).toEqual(["true", [stale.textContent]]);
    fireEvent.click(button);
    expect([screen.queryByRole("form"), keyBoxes()]).toEqual([null, []]);
    backend.load = read;
    await waitFor(() => expect(screen.queryByText(/could not be read again/)).toBeNull(), { timeout: 4000 });
    fireEvent.click(screen.getAllByRole("button", { name: "Enter access key" })[0]);
    expect(keyBoxes()).toEqual(["Access key ID", "Secret key"]);
  });

  it("says the same beside the state line's own button when that is the one that opens the form", async () => {
    const backend = fakeUploadBackend({ ...uploadAnswer("not_set_up"), recording: true });
    render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
    const button = await screen.findByRole("button", { name: "Set up upload" });
    const said = screen.getAllByText(HELD_WHILE_RECORDING);
    // Once under the state line, for its button, and once in the Set-up card.
    expect(said).toHaveLength(2);
    expect([button.getAttribute("aria-disabled"), button.getAttribute("aria-describedby")]).toEqual(["true", said[0].id]);
    expect(screen.getByRole("region", { name: "Set-up" }).contains(said[0])).toBe(false);
    fireEvent.click(button);
    expect(screen.queryByRole("form")).toBeNull();
  });

  it("names every reason at once when several hold it", async () => {
    const remote = uploadAnswer("remote");
    const backend = fakeUploadBackend({ ...remote, recording: true });
    render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={vi.fn()} backend={backend} />);
    const button = await screen.findByRole("button", { name: "Change" });
    expect(reasons(button)).toEqual([`${remote.notices[0].headline} ${remote.notices[0].detail}`, HELD_WHILE_RECORDING]);
  });
});
