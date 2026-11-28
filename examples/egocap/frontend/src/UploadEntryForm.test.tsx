// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The Upload tab's entry form: what it asks for by what it is opened for, how its boxes are drawn so that no
 * browser offers to remember them, what Save and test sends and in which order, an imported settings file (never
 * shown) and a chosen certificate authority file, a change that keeps what is saved, each refusal, and where
 * focus goes. That nothing typed outlives the form is proved in `uploadNothingKept`. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { SettingsHttpError } from "./settingsApi";
import { MAX_AUTHORITY_FILE_BYTES, MAX_SETTINGS_FILE_BYTES, NOT_A_SETTINGS_FILE, SETTINGS_FILE_HOLDS_KEY, UPLOAD_NOT_REACHED, UploadHttpError, type UploadStatus } from "./uploadApi";
import { canMaskText, secretBoxProps } from "./secretBox";
import { UploadTab } from "./UploadTab";
import { fakeUploadBackend, uploadAnswer, type FakeUploadBackend, type UploadAnswerName } from "./uploadTestDoubles";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

/** The tab over a backend in memory, with the form opened by the named button. */
async function openForm(initial: UploadAnswerName | UploadStatus, button: string) {
  const backend = fakeUploadBackend(initial);
  const onQuestionChange = vi.fn();
  render(<UploadTab controlToken="tok" operatorName="alex" onQuestionChange={onQuestionChange} backend={backend} />);
  fireEvent.click((await screen.findAllByRole("button", { name: button }))[0]);
  return { backend, onQuestionChange, form: screen.getByRole("form") };
}

/** Type into the box with this label. */
const type = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
const box = (label: string) => screen.getByLabelText(label) as HTMLInputElement;
const commands = (backend: FakeUploadBackend) => backend.calls.filter((call) => call.name !== "load");
const save = () => fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
/** Choose a file in the hidden chooser with this label. */
const choose = (label: string, file: File) => fireEvent.change(screen.getByLabelText(label), { target: { files: [file] } });

const SETTINGS_LABELS = ["Storage address", "Bucket", "Region", "Folder for kept takes", "Folder for time-aligned copies", "Folder for flagged and quarantined takes"];

/** Fill in where recordings go, by hand. */
function typeSettings() {
  type("Storage address", "https://storage.example.com");
  type("Bucket", "example-bucket");
  type("Region", "region-1");
  type("Folder for kept takes", "typed/kept");
  type("Folder for time-aligned copies", "typed/aligned");
  type("Folder for flagged and quarantined takes", "typed/aside");
}

/** Fill in the key's two parts. */
function typeKey() {
  type("Access key ID", "typed-key-id");
  type("Secret key", "typed-secret-part");
}

/** What the form says beside a box the imported file sets. */
const SET_BY_FILE = "Set by the settings file.";
/** What the form says once a settings file is read. */
const FILE_READ = /^The settings file is read\. What it sets is not shown/;

const TYPED_SETTINGS = { endpoint: "https://storage.example.com", bucket: "example-bucket", region: "region-1", kept_folder: "typed/kept", aligned_folder: "typed/aligned", flagged_folder: "typed/aside" };

describe("the entry form, opened to set upload up", () => {
  it("asks for where recordings go and the key together, in the sample's words, and takes focus", async () => {
    const { form, onQuestionChange } = await openForm("not_set_up", "Set up upload");
    const title = within(form).getByRole("heading", { name: "Say where recordings go, and enter the access key." });
    expect(document.activeElement).toBe(title);
    expect(form.getAttribute("aria-labelledby")).toBe(title.id);
    expect(within(form).getByText("Both stay on this computer. Once saved, neither is shown again, on this page or anywhere else.")).toBeTruthy();
    expect(Array.from(form.querySelectorAll("fieldset > legend")).map((legend) => legend.textContent)).toEqual(["Where recordings go", "Access key"]);
    expect(within(form).getByText("Kept in this station's settings file, on this computer only.")).toBeTruthy();
    expect(within(form).getByText("Your team hands out one file for all stations. It sets everything on this side, and it holds no key.")).toBeTruthy();
    expect(within(form).getByText("Handed to this station when you save, and to nothing else. Once saved, the Access key row says where the station keeps it.")).toBeTruthy();
    expect(within(form).getByText("Each part is drawn as dots as you type, and is never shown afterwards. If the browser all the same offers to save or remember it, choose Never and tell your team.")).toBeTruthy();
    expect(within(form).getByText("What protects it.")).toBeTruthy();
    expect(within(form).getByText("What does not.")).toBeTruthy();
    expect(within(form).getByText("What you type is shown while you type; what the settings file sets is not shown. Once saved, this page says only that they are set.")).toBeTruthy();
    // The rest of the tab makes way for the form, and Escape is the form's.
    expect(screen.queryByRole("region", { name: "Batches" })).toBeNull();
    expect(onQuestionChange).toHaveBeenLastCalledWith(true);
  });

  it("marks every box so the browser neither completes nor remembers it, and gives no box a name", async () => {
    const { form } = await openForm("not_set_up", "Set up upload");
    for (const label of SETTINGS_LABELS) {
      expect([label, box(label).type, box(label).getAttribute("autocomplete"), box(label).getAttribute("spellcheck")]).toEqual([label, "text", "off", "false"]);
    }
    (form.querySelector("details") as HTMLDetailsElement).open = true;
    fireEvent.click(screen.getByLabelText("This key runs out after some hours or days"));
    const all = Array.from(form.querySelectorAll("input, select"));
    expect(all.length).toBeGreaterThan(15);
    expect(all.filter((control) => control.hasAttribute("name"))).toEqual([]);
    // No box suggests a value: an example address in a box would be in every picture of the form.
    expect(Array.from(form.querySelectorAll("input")).filter((input) => input.placeholder !== "")).toEqual([]);
    expect(within(form).queryByRole("button", { name: /show|reveal|copy/i })).toBeNull();
  });

  it("is no form a browser could take for a login: not a <form>, no submit button, and Save is an ordinary button", async () => {
    const { form } = await openForm("not_set_up", "Set up upload");
    expect(form.tagName).toBe("DIV");
    expect(document.querySelector("form")).toBeNull();
    expect(Array.from(form.querySelectorAll("button")).map((button) => button.getAttribute("type"))).toEqual(new Array(form.querySelectorAll("button").length).fill("button"));
    expect(form.querySelector('input[type="submit"]')).toBeNull();
  });

  it("draws the key's boxes as text shown as dots, not as passwords: nothing a password manager goes by is there", async () => {
    // A browser that can draw a text box's characters as dots, as the browsers the page is used in can.
    vi.spyOn(CSS, "supports").mockImplementation((property: string) => property === "-webkit-text-security");
    const { form } = await openForm("not_set_up", "Set up upload");
    fireEvent.click(screen.getByLabelText("This key runs out after some hours or days"));
    expect(form.querySelectorAll('input[type="password"]')).toHaveLength(0);
    for (const label of ["Access key ID", "Secret key", "Session token"]) {
      const part = box(label);
      expect([label, part.type, part.getAttribute("autocomplete"), part.getAttribute("spellcheck"), part.getAttribute("autocapitalize"), part.getAttribute("autocorrect")]).toEqual([label, "text", "off", "false", "off", "off"]);
      // Drawn as dots by the style sheet's class, and by the box's own style.
      expect(part.classList.contains("upload-key-box")).toBe(true);
      expect((part.style as unknown as Record<string, string>).WebkitTextSecurity).toBe("disc");
      // Neither the name nor the id says what the box holds, and the managers' own opt-outs are set.
      expect(part.hasAttribute("name")).toBe(false);
      expect(part.id).not.toMatch(/key|secret|token|pass|user|login/i);
      expect([part.getAttribute("data-1p-ignore"), part.getAttribute("data-lpignore"), part.getAttribute("data-bwignore"), part.getAttribute("data-form-type")]).toEqual(["true", "true", "true", "other"]);
      // What is typed cannot be copied, cut or dragged out again.
      part.value = "typed-part";
      expect([fireEvent.copy(part), fireEvent.cut(part), fireEvent.dragStart(part)]).toEqual([false, false, false]);
      expect(part.value).toBe("typed-part");
      // Pasting is what the box is for.
      expect(fireEvent.paste(part)).toBe(true);
    }
  });

  it("falls back to password boxes marked as a one-time code where the browser cannot draw the dots", async () => {
    vi.spyOn(CSS, "supports").mockReturnValue(false);
    await openForm("not_set_up", "Set up upload");
    fireEvent.click(screen.getByLabelText("This key runs out after some hours or days"));
    for (const label of ["Access key ID", "Secret key", "Session token"]) {
      expect([label, box(label).type, box(label).getAttribute("autocomplete"), box(label).hasAttribute("name")]).toEqual([label, "password", "one-time-code", false]);
    }
    // Never the kinds a browser offers to save.
    expect(document.querySelector('[autocomplete="new-password"], [autocomplete="current-password"]')).toBeNull();
  });

  it.each([true, false])("builds each key box from the page's one box for a secret (dots drawn: %s)", async (dots) => {
    vi.spyOn(CSS, "supports").mockReturnValue(dots);
    await openForm("not_set_up", "Set up upload");
    fireEvent.click(screen.getByLabelText("This key runs out after some hours or days"));
    // The same box drawn alone, from the shared attributes, as the control token's is.
    const alone = render(<input aria-label="A secret alone" {...secretBoxProps(dots)} />);
    const shared = alone.getByLabelText("A secret alone") as HTMLInputElement;
    const said = (part: HTMLInputElement) => Object.fromEntries(part.getAttributeNames().filter((name) => !["id", "class", "aria-label", "aria-describedby", "aria-invalid"].includes(name)).map((name) => [name, part.getAttribute(name)]));
    for (const label of ["Access key ID", "Secret key", "Session token"]) {
      expect(said(box(label))).toEqual(said(shared));
      expect(box(label).className).toBe(dots ? "settings-input upload-key-box" : "settings-input");
    }
  });

  it("tells whether the dots can be drawn from what the browser says it supports", () => {
    expect(canMaskText({ supports: (property, value) => property === "-webkit-text-security" && value === "disc" })).toBe(true);
    expect(canMaskText({ supports: (property, value) => property === "text-security" && value === "disc" })).toBe(true);
    expect(canMaskText({ supports: () => false })).toBe(false);
    expect(canMaskText(undefined)).toBe(false);
  });

  it("saves the settings, then the key, then starts the test, and closes onto the test's checks", async () => {
    const { backend, onQuestionChange } = await openForm("not_set_up", "Set up upload");
    typeSettings();
    typeKey();
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend)).toEqual([
      { name: "saveSettings", args: ["tok", { settings: TYPED_SETTINGS, merge: false, operator: "alex" }] },
      { name: "saveKey", args: ["tok", { access_key_id: "typed-key-id", secret_key: "typed-secret-part" }, "alex"] },
      { name: "startTest", args: ["tok"] },
    ]);
    expect(screen.queryByRole("form")).toBeNull();
    expect(onQuestionChange).toHaveBeenLastCalledWith(false);
    expect(within(screen.getByRole("region", { name: "Connection test" })).getByRole("region", { name: "Reaching the storage" })).toBeTruthy();
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("region", { name: "Upload state" }).querySelector(".upload-state-text")));
  });

  it("sends the settings under More settings as they are typed: numbers as numbers, the proxy and the address style", async () => {
    const { backend, form } = await openForm("not_set_up", "Set up upload");
    typeSettings();
    typeKey();
    const more = form.querySelector("details") as HTMLDetailsElement;
    expect(more.open).toBe(false);
    more.open = true;
    fireEvent.change(screen.getByLabelText("Address style"), { target: { value: "virtual" } });
    fireEvent.change(screen.getByLabelText("Proxy"), { target: { value: "address" } });
    type("Proxy address", " http://proxy.example.com:3128 ");
    type("Give up waiting to connect after (seconds)", "20");
    type("Size of each part of a large file (MB)", "64");
    type("Speed limit (MB a second, 0 for none)", "2.5");
    type("Tries before uploading stops", "many");
    save();
    await waitFor(() => expect(commands(backend).length).toBeGreaterThan(0));
    expect(commands(backend)[0].args[1]).toEqual({
      settings: { ...TYPED_SETTINGS, addressing_style: "virtual", proxy: "http://proxy.example.com:3128", connect_timeout_s: 20, part_size_mb: 64, speed_limit_mb_s: 2.5, attempts: "many" },
      merge: false,
      operator: "alex",
    });
  });

  it("sends the third part of a key that runs out only when it is asked for and typed", async () => {
    const { backend } = await openForm("needs_key", "Enter access key");
    expect(screen.queryByLabelText("Session token")).toBeNull();
    typeKey();
    fireEvent.click(screen.getByLabelText("This key runs out after some hours or days"));
    expect(screen.getByText("Enter the key again when it has run out. The page says when.")).toBeTruthy();
    type("Session token", "typed-third-part");
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend)).toEqual([
      { name: "saveKey", args: ["tok", { access_key_id: "typed-key-id", secret_key: "typed-secret-part", session_token: "typed-third-part" }, "alex"] },
      { name: "startTest", args: ["tok"] },
    ]);
  });

  it("saves without a name when the page has no operator", async () => {
    const backend = fakeUploadBackend("needs_key");
    render(<UploadTab controlToken="tok" operatorName="" onQuestionChange={vi.fn()} backend={backend} />);
    fireEvent.click((await screen.findAllByRole("button", { name: "Enter access key" }))[0]);
    typeKey();
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend)[0].args[2]).toBeNull();
  });
});

describe("an imported settings file", () => {
  const FILE = { egocap_upload_settings: 1, ...TYPED_SETTINGS, addressing_style: "virtual", proxy: "http://proxy.example.com:3128", part_size_mb: 32, later_setting: "left for the backend to judge" };
  // What the file holds that could be told on a page; its address style and its number are words and digits the
  // page has anyway, and are looked for in their boxes.
  const FILE_VALUES = ["storage.example.com", "example-bucket", "region-1", "typed/kept", "typed/aligned", "typed/aside", "proxy.example.com", "left for the backend"];

  it("is never put on the screen: each box it sets stays empty and says that the file sets it", async () => {
    const { form } = await openForm("not_set_up", "Set up upload");
    const chooser = screen.getByLabelText("Choose the settings file") as HTMLInputElement;
    const click = vi.spyOn(chooser, "click");
    fireEvent.click(screen.getByRole("button", { name: "Import settings file" }));
    expect(click).toHaveBeenCalledTimes(1);
    choose("Choose the settings file", new File([JSON.stringify(FILE)], "team-settings.json", { type: "application/json" }));
    expect(await screen.findByText(FILE_READ)).toBeTruthy();
    (form.querySelector("details") as HTMLDetailsElement).open = true;
    // Every box is as empty as before, the choices are unchosen, and the proxy's address box stays hidden.
    expect(Array.from(form.querySelectorAll<HTMLInputElement>('input[type="text"]')).map((input) => input.value)).toEqual(new Array(13).fill(""));
    expect([(screen.getByLabelText("Address style") as HTMLSelectElement).value, (screen.getByLabelText("Proxy") as HTMLSelectElement).value, box("Proxy address").hidden]).toEqual(["", "", true]);
    // Nothing of the file is anywhere in the document: not as text, not in an attribute.
    for (const value of FILE_VALUES) expect([value, document.documentElement.outerHTML.includes(value)]).toEqual([value, false]);
    // Each box the file sets says so, and is described by that line for a screen reader.
    for (const label of [...SETTINGS_LABELS, "Address style", "Proxy", "Size of each part of a large file (MB)"]) {
      const said = (screen.getByLabelText(label).getAttribute("aria-describedby") ?? "").split(" ").map((id) => document.getElementById(id)?.textContent);
      expect([label, said]).toEqual([label, [SET_BY_FILE]]);
    }
    // A box the file does not set says nothing of the kind.
    expect(box("Parts sent at once").getAttribute("aria-describedby")).toBeNull();
    expect(within(form).getAllByText(SET_BY_FILE)).toHaveLength(9);
    // The page does not go on naming the file.
    expect(chooser.value).toBe("");
    expect(form.textContent).not.toContain("team-settings.json");
  });

  it("is sent whole when the form is saved, with what is typed in a box used in place of the file's value", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    // Typed before the import, and typed after it: both win over the file.
    type("Region", "typed-before");
    choose("Choose the settings file", new File([JSON.stringify(FILE)], "s.json"));
    await screen.findByText(FILE_READ);
    expect(box("Region").value).toBe("typed-before");
    type("Bucket", "example-bucket-2");
    fireEvent.change(screen.getByLabelText("Proxy"), { target: { value: "system" } });
    typeKey();
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend)[0]).toEqual({ name: "saveSettings", args: ["tok", { settings: { ...FILE, region: "typed-before", bucket: "example-bucket-2", proxy: "system" }, merge: false, operator: "alex" }] });
  });

  it("can be put aside again before saving: nothing of it is sent then", async () => {
    const { backend, form } = await openForm("not_set_up", "Set up upload");
    choose("Choose the settings file", new File([JSON.stringify(FILE)], "s.json"));
    await screen.findByText(FILE_READ);
    fireEvent.click(screen.getByRole("button", { name: "Do not use the settings file" }));
    expect(within(form).queryByText(SET_BY_FILE)).toBeNull();
    expect(screen.queryByRole("button", { name: "Do not use the settings file" })).toBeNull();
    typeSettings();
    typeKey();
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend)[0].args[1]).toEqual({ settings: TYPED_SETTINGS, merge: false, operator: "alex" });
  });

  it("is refused in the page's fixed words when it is not a settings file, quoting nothing of it", async () => {
    const { backend, form } = await openForm("not_set_up", "Set up upload");
    choose("Choose the settings file", new File(["https://storage.example.com and typed/kept as plain text"], "notes.txt"));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe(NOT_A_SETTINGS_FILE);
    expect(form.textContent).not.toContain("storage.example.com");
    const button = screen.getByRole("button", { name: "Import settings file" });
    expect([button.getAttribute("aria-invalid"), button.getAttribute("aria-describedby")]).toEqual(["true", alert.id]);
    expect(document.activeElement).toBe(button);
    expect(commands(backend)).toEqual([]);
    // A file that cannot be read at all is said so, in fixed words as well.
    const unreadable = new File(["x"], "s.json");
    unreadable.text = () => Promise.reject(new Error("NotReadableError: /private/path/s.json"));
    choose("Choose the settings file", unreadable);
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("This file could not be read."));
    // Choosing nothing changes nothing.
    fireEvent.change(screen.getByLabelText("Choose the settings file"), { target: { files: [] } });
    expect(screen.getByRole("alert").textContent).toBe("This file could not be read.");
  });

  it.each([
    ["at the top", { ...TYPED_SETTINGS, secret_key: "from-the-file" }],
    ["under another spelling", { ...TYPED_SETTINGS, AccessKeyId: "from-the-file" }],
    ["as a token", { ...TYPED_SETTINGS, session_Token: "from-the-file" }],
    ["as a password", { ...TYPED_SETTINGS, storage_password: "from-the-file" }],
    ["as a credential", { ...TYPED_SETTINGS, credentials: ["from-the-file"] }],
    ["inside something else", { ...TYPED_SETTINGS, extra: [{ deeper: { secret: "from-the-file" } }] }],
  ])("is refused by the page, before anything of it is kept or sent, when it holds something named like a key: %s", async (_where, held) => {
    const { backend, form } = await openForm("not_set_up", "Set up upload");
    choose("Choose the settings file", new File([JSON.stringify(held)], "s.json"));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe(SETTINGS_FILE_HOLDS_KEY);
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Import settings file" }));
    // Nothing says a file is held, because none is: a save sends what is typed and nothing of the file.
    expect(within(form).queryByText(SET_BY_FILE)).toBeNull();
    expect(screen.queryByText(FILE_READ)).toBeNull();
    expect(document.documentElement.outerHTML).not.toContain("from-the-file");
    type("Bucket", "example-bucket");
    typeKey();
    save();
    await waitFor(() => expect(commands(backend).length).toBeGreaterThan(0));
    expect(commands(backend)[0].args[1]).toEqual({ settings: { bucket: "example-bucket" }, merge: false, operator: "alex" });
    expect(JSON.stringify(backend.calls)).not.toContain("from-the-file");
  });

  it("that held a key replaces nothing: a file imported before it is dropped as well", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    choose("Choose the settings file", new File([JSON.stringify(FILE)], "s.json"));
    await screen.findByText(FILE_READ);
    choose("Choose the settings file", new File([JSON.stringify({ ...FILE, secret_key: "from-the-file" })], "s.json"));
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe(SETTINGS_FILE_HOLDS_KEY));
    expect(screen.queryByText(SET_BY_FILE)).toBeNull();
    typeKey();
    save();
    await waitFor(() => expect(commands(backend).length).toBeGreaterThan(0));
    expect(commands(backend)[0].args[1]).toEqual({ settings: {}, merge: false, operator: "alex" });
  });

  it("is not read at all when it is larger than the backend takes", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    const big = new File([JSON.stringify({ ...TYPED_SETTINGS, padding: "x".repeat(MAX_SETTINGS_FILE_BYTES) })], "s.json");
    const read = vi.spyOn(big, "text");
    choose("Choose the settings file", big);
    expect((await screen.findByRole("alert")).textContent).toBe("This file is too large to be a settings file, so it was not read.");
    expect(read).not.toHaveBeenCalled();
    expect(screen.queryByText(SET_BY_FILE)).toBeNull();
    expect(commands(backend)).toEqual([]);
    // One of exactly the largest size is read.
    const largest = new File([JSON.stringify({ bucket: "example-bucket" }).padEnd(MAX_SETTINGS_FILE_BYTES, " ")], "s.json");
    expect(largest.size).toBe(MAX_SETTINGS_FILE_BYTES);
    choose("Choose the settings file", largest);
    expect(await screen.findByText(FILE_READ)).toBeTruthy();
  });

  it("is dropped when the backend refuses the file itself, and the form says so; the next save sends nothing of it", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    choose("Choose the settings file", new File([JSON.stringify(FILE)], "s.json"));
    await screen.findByText(FILE_READ);
    backend.next.saveSettings = new UploadHttpError("The settings hold something this station does not know. Import the file your team hands out.", 400, "settings");
    save();
    const alert = await screen.findByRole("alert");
    expect(Array.from(alert.querySelectorAll("p")).map((line) => line.textContent)).toEqual([
      "The settings hold something this station does not know. Import the file your team hands out.",
      "The settings file is no longer held by this form: import it again once it is corrected.",
    ]);
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Import settings file" }));
    expect(screen.queryByText(SET_BY_FILE)).toBeNull();
    expect(screen.queryByText(FILE_READ)).toBeNull();
    type("Bucket", "example-bucket");
    save();
    await waitFor(() => expect(commands(backend)).toHaveLength(2));
    expect(commands(backend)[1].args[1]).toEqual({ settings: { bucket: "example-bucket" }, merge: false, operator: "alex" });
  });
});

describe("the certificate authority file", () => {
  const PEM = "-----BEGIN CERTIFICATE-----\nexample\n-----END CERTIFICATE-----\n";

  it("is read in the browser and sent as text with the settings, without its name on the page", async () => {
    const { backend, form } = await openForm("not_set_up", "Set up upload");
    typeSettings();
    typeKey();
    (form.querySelector("details") as HTMLDetailsElement).open = true;
    expect(within(form).getByText("None chosen: this computer's built-in list, unless the settings file sets one.", { exact: false })).toBeTruthy();
    const chooser = screen.getByLabelText("Choose the certificate authority file") as HTMLInputElement;
    const click = vi.spyOn(chooser, "click");
    fireEvent.click(screen.getByRole("button", { name: "Choose a file" }));
    expect(click).toHaveBeenCalledTimes(1);
    choose("Choose the certificate authority file", new File([PEM], "organisation-root.pem"));
    expect(await screen.findByText("A file is chosen. It is sent when you save.", { exact: false })).toBeTruthy();
    expect(form.textContent).not.toContain("organisation-root");
    expect(chooser.value).toBe("");
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend)[0].args[1]).toEqual({ settings: { ...TYPED_SETTINGS, ca_pem: PEM }, merge: false, operator: "alex" });
  });

  it("can be taken back before saving, is not read when it is too large, and is refused when unreadable", async () => {
    const { backend, form } = await openForm("not_set_up", "Set up upload");
    typeSettings();
    typeKey();
    (form.querySelector("details") as HTMLDetailsElement).open = true;
    choose("Choose the certificate authority file", new File([PEM], "a.pem"));
    fireEvent.click(await screen.findByRole("button", { name: "Do not use the file" }));
    expect(screen.queryByRole("button", { name: "Do not use the file" })).toBeNull();
    const big = new File(["x".repeat(MAX_AUTHORITY_FILE_BYTES + 1)], "big.pem");
    const read = vi.spyOn(big, "text");
    choose("Choose the certificate authority file", big);
    expect((await screen.findByRole("alert")).textContent).toBe("This file is too large to be a certificate authority file, so it was not read.");
    expect(read).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Choose a file" }));
    const unreadable = new File(["x"], "a.pem");
    unreadable.text = () => Promise.reject(new Error("NotReadableError"));
    choose("Choose the certificate authority file", unreadable);
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("This file could not be read."));
    fireEvent.change(screen.getByLabelText("Choose the certificate authority file"), { target: { files: [] } });
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend)[0].args[1]).toEqual({ settings: TYPED_SETTINGS, merge: false, operator: "alex" });
  });
});

describe("the entry form, opened for a change", () => {
  it("shows nothing that is saved: every box is empty, and only what is filled in is sent, to be merged", async () => {
    const { backend, form } = await openForm("waiting", "Change");
    expect(within(form).getByRole("heading", { name: "Change where recordings go." })).toBeTruthy();
    expect(within(form).getByText("Nothing that is saved is shown, so every box is empty. Fill in only what changes: a box left empty keeps what is saved.")).toBeTruthy();
    expect(Array.from(form.querySelectorAll("input[type=text]")).map((input) => (input as HTMLInputElement).value)).toEqual(new Array(13).fill(""));
    // The key is kept, so its boxes are not asked for.
    expect(screen.queryByLabelText("Access key ID")).toBeNull();
    expect(within(form).getByText(/^Changing the storage address, the certificate authority or the proxy forgets the access key/)).toBeTruthy();
    type("Folder for kept takes", "typed/other");
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend)).toEqual([
      { name: "saveSettings", args: ["tok", { settings: { kept_folder: "typed/other" }, merge: true, operator: "alex" }] },
      { name: "startTest", args: ["tok"] },
    ]);
  });

  it("can take away the folder for time-aligned copies and the certificate authority, each sent empty", async () => {
    const withAuthority = uploadAnswer("waiting");
    withAuthority.setup.settings.which.ca_pem = true;
    const { backend, form } = await openForm(withAuthority, "Change");
    (form.querySelector("details") as HTMLDetailsElement).open = true;
    expect(within(form).getByText("One is saved. It is kept unless you choose another.", { exact: false })).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Stop uploading time-aligned copies from this station"));
    fireEvent.click(screen.getByLabelText("Go back to this computer's built-in list"));
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend)[0].args[1]).toEqual({ settings: { ca_pem: "", aligned_folder: "" }, merge: true, operator: "alex" });
  });

  it("offers neither of those where there is nothing saved to take away", async () => {
    const without = uploadAnswer("waiting");
    without.setup.settings.which.aligned_folder = false;
    const { form } = await openForm(without, "Change");
    (form.querySelector("details") as HTMLDetailsElement).open = true;
    expect(screen.queryByLabelText("Stop uploading time-aligned copies from this station")).toBeNull();
    expect(screen.queryByLabelText("Go back to this computer's built-in list")).toBeNull();
    expect(within(form).getByText("None is saved: this computer's built-in list is used.", { exact: false })).toBeTruthy();
  });

  it("replaces everything when a settings file is imported into it", async () => {
    const { backend } = await openForm("waiting", "Change");
    choose("Choose the settings file", new File([JSON.stringify(TYPED_SETTINGS)], "s.json"));
    await screen.findByText(FILE_READ);
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend)[0].args[1]).toEqual({ settings: TYPED_SETTINGS, merge: false, operator: "alex" });
  });

  it("asks for the key, in the backend's words, when the change made the backend forget it, and tests only after", async () => {
    const { backend, form } = await openForm("waiting", "Change");
    type("Storage address", "https://storage.example.com");
    backend.next.saveSettings = "key_dropped";
    save();
    const asked = await within(form).findByRole("alert");
    expect(asked.textContent).toBe(
      "The storage address was changed, so the access key was forgotten. A key is kept only for the storage it was entered for, so it can never be sent to another. Enter the key for the storage that is set now.",
    );
    expect(within(form).getByRole("heading", { name: "Enter the access key." })).toBeTruthy();
    expect(within(form).getByText("Where recordings go is saved. This page says only that it is set.")).toBeTruthy();
    expect(screen.queryByLabelText("Storage address")).toBeNull();
    expect(commands(backend).map((call) => call.name)).toEqual(["saveSettings"]);
    typeKey();
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend).map((call) => call.name)).toEqual(["saveSettings", "saveKey", "startTest"]);
  });
});

describe("the entry form, opened for the key alone", () => {
  it.each([
    ["needs_key", "Enter access key"],
    ["key_run_out", "Enter the key again"],
    ["held_key_unknown", "Replace key"],
  ] as Array<[UploadAnswerName, string]>)("asks only for the key: %s", async (state, button) => {
    const { form } = await openForm(state, button);
    expect(within(form).getByRole("heading", { name: "Enter the access key." })).toBeTruthy();
    expect(within(form).getByText("It stays on this computer. Once saved, it is not shown again, on this page or anywhere else.")).toBeTruthy();
    expect(Array.from(form.querySelectorAll("fieldset > legend")).map((legend) => legend.textContent)).toEqual(["Access key"]);
    expect(screen.queryByLabelText("Storage address")).toBeNull();
  });

  it("asks for where recordings go alone when a key is held and the settings must be entered again", async () => {
    const refused = uploadAnswer("settings_not_private");
    refused.setup.key = { present: true, where: "keychain", sentence: "In this computer's keychain." };
    const { form, backend } = await openForm(refused, "Enter them again");
    expect(within(form).getByRole("heading", { name: "Say where recordings go." })).toBeTruthy();
    expect(screen.queryByLabelText("Access key ID")).toBeNull();
    typeSettings();
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend).map((call) => [call.name, (call.args[1] as { merge?: boolean } | undefined)?.merge])).toEqual([
      ["saveSettings", false],
      ["startTest", undefined],
    ]);
  });
});

describe("a refusal", () => {
  it("of a setting shows the backend's sentence, marks and focuses the box it names, keeps the settings as typed, and empties the key", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    typeSettings();
    typeKey();
    backend.next.saveSettings = new UploadHttpError("The storage address must start with https://.", 400, "endpoint");
    save();
    const alert = await screen.findByRole("alert");
    expect(Array.from(alert.querySelectorAll("p")).map((line) => line.textContent)).toEqual(["The storage address must start with https://.", "The access key's boxes were emptied: enter the key again before you save."]);
    expect([box("Storage address").getAttribute("aria-invalid"), box("Storage address").getAttribute("aria-describedby")]).toEqual(["true", alert.id]);
    expect(document.activeElement).toBe(box("Storage address"));
    expect(box("Bucket").getAttribute("aria-invalid")).toBeNull();
    // To be corrected, not typed again: the settings stay. The key was never sent, and does not wait in its boxes.
    expect(box("Bucket").value).toBe("example-bucket");
    expect([box("Access key ID").value, box("Secret key").value]).toEqual(["", ""]);
    expect(commands(backend).map((call) => call.name)).toEqual(["saveSettings"]);
    type("Storage address", "https://storage.example.com");
    typeKey();
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend).map((call) => call.name)).toEqual(["saveSettings", "saveSettings", "saveKey", "startTest"]);
  });

  it("of a setting under More settings opens it and focuses the box", async () => {
    const { backend, form } = await openForm("not_set_up", "Set up upload");
    typeSettings();
    typeKey();
    backend.next.saveSettings = new UploadHttpError("The size of each part is outside what can be set.", 400, "part_size_mb");
    save();
    await screen.findByRole("alert");
    expect((form.querySelector("details") as HTMLDetailsElement).open).toBe(true);
    expect(document.activeElement).toBe(box("Size of each part of a large file (MB)"));
  });

  it("of the key empties the key's boxes, so no refused key stays on the page, and says where recordings go is saved", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    typeSettings();
    typeKey();
    backend.next.saveKey = new UploadHttpError("The secret key must be pasted whole: one piece of text with no space or line break in it.", 400, "secret_key");
    save();
    expect((await screen.findByRole("alert")).textContent).toBe("The secret key must be pasted whole: one piece of text with no space or line break in it.");
    expect([box("Access key ID").value, box("Secret key").value]).toEqual(["", ""]);
    expect(document.activeElement).toBe(box("Secret key"));
    expect(screen.getByText("Where recordings go is saved. This page says only that it is set.")).toBeTruthy();
    expect(screen.queryByLabelText("Storage address")).toBeNull();
    expect(screen.getByRole("heading", { name: "Enter the access key." })).toBeTruthy();
    typeKey();
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend).map((call) => call.name)).toEqual(["saveSettings", "saveKey", "saveKey", "startTest"]);
  });

  it("of a setting says nothing about the key when the key's boxes were empty", async () => {
    const { backend } = await openForm("not_set_up", "Set up upload");
    typeSettings();
    backend.next.saveSettings = new UploadHttpError("The storage address must start with https://.", 400, "endpoint");
    save();
    expect(Array.from((await screen.findByRole("alert")).querySelectorAll("p")).map((line) => line.textContent)).toEqual(["The storage address must start with https://."]);
  });

  it.each([
    ["the settings", "not_set_up", "Set up upload", "saveSettings"],
    ["the key", "needs_key", "Enter access key", "saveKey"],
  ] as const)("that says this page is not the station computer's (403) closes the form, empties it and is shown on the tab: %s", async (_part, state, button, call) => {
    const { backend, onQuestionChange } = await openForm(state, button);
    if (state === "not_set_up") typeSettings();
    typeKey();
    backend.next[call] = new UploadHttpError("Keys and storage settings are typed at the station computer, so they never travel over the network. Open this page on the station computer itself.", 403);
    save();
    await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
    expect(screen.getByRole("alert").textContent).toMatch(/^Keys and storage settings are typed at the station computer/);
    expect(onQuestionChange).toHaveBeenLastCalledWith(false);
    expect(commands(backend).map((sent) => sent.name)).toEqual([call]);
    // Nothing typed is left anywhere, and the form opens empty.
    expect(document.documentElement.outerHTML).not.toMatch(/typed-|storage\.example\.com|example-bucket/);
    fireEvent.click(screen.getAllByRole("button", { name: button })[0]);
    expect(Array.from(screen.getByRole("form").querySelectorAll("input")).map((input) => input.value).filter((value) => value !== "" && value !== "on")).toEqual([]);
  });

  it("that names no box is shown at the top of the form, in the backend's or the page's own fixed words", async () => {
    const { backend } = await openForm("needs_key", "Enter access key");
    typeKey();
    backend.next.saveKey = new UploadHttpError("This computer's keychain could not be reached, so the key was not saved.", 409, null, "keychain_failed");
    save();
    expect((await screen.findByRole("alert")).textContent).toBe("This computer's keychain could not be reached, so the key was not saved.");
    expect(screen.getByRole("form")).toBeTruthy();
    backend.next.saveKey = new SettingsHttpError("the backend did not answer in time");
    typeKey();
    save();
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("the backend did not answer in time"));
    // Any other error's own message is not shown: it could quote what was sent.
    backend.next.saveKey = new Error("could not send typed-secret-part to https://storage.example.com");
    typeKey();
    save();
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe(UPLOAD_NOT_REACHED));
    expect(document.documentElement.outerHTML).not.toContain("typed-secret-part");
  });

  it("of the test, once everything is saved, closes the form and is shown on the tab", async () => {
    const { backend } = await openForm("needs_key", "Enter access key");
    typeKey();
    backend.next.startTest = new UploadHttpError("The storage did not take this key. It is not sent again, so a wrong key cannot get the account locked. Enter a key first.", 409, null, "key_not_accepted");
    save();
    await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
    expect(screen.getByRole("alert").textContent).toMatch(/^The storage did not take this key\./);
    expect(screen.getByRole("region", { name: "Upload state" })).toBeTruthy();
  });
});

describe("leaving the form", () => {
  it("by Cancel sends nothing, closes the form and puts focus on the state line", async () => {
    const { backend, onQuestionChange } = await openForm("not_set_up", "Set up upload");
    typeSettings();
    typeKey();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("form")).toBeNull();
    expect(commands(backend)).toEqual([]);
    expect(onQuestionChange).toHaveBeenLastCalledWith(false);
    expect(document.activeElement).toBe(screen.getByRole("region", { name: "Upload state" }).querySelector(".upload-state-text"));
    // Opened again, it is empty.
    fireEvent.click(screen.getByRole("button", { name: "Set up upload" }));
    expect([box("Storage address").value, box("Secret key").value]).toEqual(["", ""]);
  });

  it("by Escape cancels it the same way", async () => {
    const { backend } = await openForm("needs_key", "Enter access key");
    typeKey();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("form")).toBeNull();
    expect(commands(backend)).toEqual([]);
  });

  it("by Enter in a box saves, as the button does; Enter anywhere else in the form does not", async () => {
    const { backend } = await openForm("needs_key", "Enter access key");
    typeKey();
    for (const elsewhere of [screen.getByLabelText("This key runs out after some hours or days"), screen.getByRole("button", { name: "Cancel" }), screen.getByRole("form")]) {
      expect(fireEvent.keyDown(elsewhere, { key: "Enter" })).toBe(true);
    }
    // A composition's Enter chooses a candidate, and saves nothing.
    fireEvent.keyDown(box("Secret key"), { key: "Enter", isComposing: true });
    fireEvent.keyDown(box("Secret key"), { key: "a" });
    expect(commands(backend)).toEqual([]);
    expect(fireEvent.keyDown(box("Secret key"), { key: "Enter" })).toBe(false);
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend).map((call) => call.name)).toEqual(["saveKey", "startTest"]);
  });

  it("by Enter in a settings box saves as well", async () => {
    const { backend } = await openForm("waiting", "Change");
    type("Folder for kept takes", "typed/other");
    fireEvent.keyDown(box("Folder for kept takes"), { key: "Enter" });
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend).map((call) => call.name)).toEqual(["saveSettings", "startTest"]);
  });

  it("is held while a save is on its way: the buttons stay in place and focused, and nothing is sent twice", async () => {
    const { backend } = await openForm("needs_key", "Enter access key");
    let answer: (status: UploadStatus) => void = () => undefined;
    backend.saveKey = (...args) => {
      backend.calls.push({ name: "saveKey", args });
      return new Promise((resolve) => (answer = resolve));
    };
    typeKey();
    const button = screen.getByRole("button", { name: "Save and test" });
    button.focus();
    fireEvent.click(button);
    const busy = await screen.findByRole("button", { name: "Saving…" });
    expect(busy).toBe(button);
    expect([busy.getAttribute("aria-busy"), busy.getAttribute("aria-disabled"), busy.hasAttribute("disabled")]).toEqual(["true", "true", false]);
    expect(document.activeElement).toBe(busy);
    fireEvent.click(busy);
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.getByRole("form")).toBeTruthy();
    expect(commands(backend)).toHaveLength(1);
    await act(async () => answer(uploadAnswer("needs_test")));
    await screen.findByRole("button", { name: "Stop the test" });
  });
});

describe("the sentences of the form", () => {
  /** What the form itself says: its text without the backend's own sentences shown in it. */
  const ownWords = (form: HTMLElement, backends: string[]) => backends.reduce((text, sentence) => text.split(sentence).join(""), form.textContent ?? "");

  it("say nothing of a keychain: where a key is kept is the station's to say", async () => {
    // A station with no keychain, whose key was held in memory and is gone.
    const { form } = await openForm("key_lost", "Enter the key again");
    expect(uploadAnswer("key_lost").detail).toContain("no keychain");
    expect(ownWords(form, [])).not.toMatch(/keychain/i);
    expect(within(form).getByText("Handed to this station when you save, and to nothing else. Once saved, the Access key row says where the station keeps it.")).toBeTruthy();
    expect(form.textContent).not.toContain("Other users of this computer cannot read it.");
  });

  it("show the station's own notice in the key's part when it says the key is held in memory", async () => {
    const memory = uploadAnswer("memory");
    const notice = memory.notices.find((one) => one.id === "memory");
    expect(notice).toBeDefined();
    const { form } = await openForm(memory, "Replace key");
    expect(within(form).getByText(`${notice?.headline} ${notice?.detail}`)).toBeTruthy();
    expect(ownWords(form, [notice?.headline ?? "", notice?.detail ?? ""])).not.toMatch(/keychain/i);
  });

  it("do not say which addresses the station takes, nor what an empty number comes to: the station says both", async () => {
    const { form } = await openForm("not_set_up", "Set up upload");
    (form.querySelector("details") as HTMLDetailsElement).open = true;
    expect(form.textContent).not.toMatch(/https?:\/\//);
    expect(within(form).getByText("The storage's web address, as your team gave it.")).toBeTruthy();
    expect(within(form).getAllByText("Left empty: the station's usual.", { exact: false })).toHaveLength(6);
    expect(form.textContent).not.toMatch(/Left empty: (\d|no limit)/);
  });

  it("say what an empty box comes to by how the form was opened and whether a file is read", async () => {
    const { form } = await openForm("waiting", "Change");
    (form.querySelector("details") as HTMLDetailsElement).open = true;
    expect(within(form).getAllByText("Left empty: as saved.", { exact: false })).toHaveLength(6);
    choose("Choose the settings file", new File([JSON.stringify(TYPED_SETTINGS)], "s.json"));
    await screen.findByText(FILE_READ);
    expect(within(form).getAllByText("Left empty: as the settings file sets it, else the station's usual.", { exact: false })).toHaveLength(6);
    expect(Array.from((screen.getByLabelText("Proxy") as HTMLSelectElement).options).map((option) => option.textContent)).toEqual(["As the settings file sets it, else the station's usual", "None", "This computer's", "An address"]);
  });
});

describe("while the newest read of upload's state failed", () => {
  it("holds Save and test with the reason beside it, sends nothing, and carries on once the state is read again", async () => {
    const { backend } = await openForm("needs_key", "Enter access key");
    typeKey();
    const read = backend.load;
    backend.load = () => Promise.reject(new SettingsHttpError("the backend did not answer in time"));
    const reason = await screen.findByText(/^Upload's state could not be read again, so nothing is sent from this form until it is/, undefined, { timeout: 4000 });
    const button = screen.getByRole("button", { name: "Save and test" });
    expect([button.getAttribute("aria-disabled"), button.getAttribute("aria-describedby"), button.hasAttribute("disabled")]).toEqual(["true", reason.id, false]);
    save();
    fireEvent.keyDown(box("Secret key"), { key: "Enter" });
    expect(commands(backend)).toEqual([]);
    // What was typed is still there: a read that failed once does not cost the operator the key.
    expect(box("Secret key").value).toBe("typed-secret-part");
    backend.load = read;
    await waitFor(() => expect(screen.getByRole("button", { name: "Save and test" }).getAttribute("aria-disabled")).toBe("false"), { timeout: 4000 });
    save();
    await screen.findByRole("button", { name: "Stop the test" });
    expect(commands(backend).map((call) => call.name)).toEqual(["saveKey", "startTest"]);
  });
});
