// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The upload calls: what each sends and where, what a refusal carries, what a body of another version reads as,
 * that nothing of a request or of an answer's body ever reaches an address or an error, and which settings files
 * the page refuses to read in. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";
import {
  NOT_A_SETTINGS_FILE,
  REAL_UPLOAD_BACKEND,
  SETTINGS_FILE_HOLDS_KEY,
  UPLOAD_NOT_REACHED,
  UPLOAD_SETTING_NAMES,
  UPLOAD_UNREADABLE_ANSWER,
  UploadHttpError,
  endOfDayUpload,
  fetchUpload,
  forgetUploadKey,
  holdUploadBatch,
  parseUploadEndOfDay,
  parseUploadStatus,
  pauseUpload,
  readSettingsFile,
  releaseUploadBatch,
  resumeUpload,
  saveUploadKey,
  saveUploadSettings,
  setUploadAuto,
  startUploadTest,
  stopUploadTest,
  uploadFailure,
  uploadNow,
} from "./uploadApi";
import { ENDED_SENTENCE, UPLOAD_ANSWERS, uploadAnswer, type UploadAnswerName } from "./uploadTestDoubles";

afterEach(() => vi.unstubAllGlobals());

/** Answer every request with `status` and `body`, and keep what was asked. */
function stubFetch(status: number, body: unknown) {
  const fn = vi.fn(async (_url: string, _init?: RequestInit) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

/** The one request `fn` received: its address, method, headers and body as sent. */
function sent(fn: ReturnType<typeof stubFetch>) {
  expect(fn).toHaveBeenCalledTimes(1);
  const [url, init] = fn.mock.calls[0];
  // No request follows a redirect: what it carries goes to the station and nowhere else.
  expect(init?.redirect).toBe("error");
  return { url, method: init?.method ?? "GET", headers: init?.headers as Record<string, string>, body: init?.body === undefined ? undefined : JSON.parse(init.body as string), cache: init?.cache };
}

const JSON_AUTH = { "content-type": "application/json", "X-Control-Token": "tok" };

describe("reading the upload status", () => {
  it("asks with the control token in the header and lets no cache keep the answer", async () => {
    const fn = stubFetch(200, UPLOAD_ANSWERS.waiting);
    const status = await fetchUpload("tok", new AbortController().signal);
    expect(sent(fn)).toEqual({ url: "/api/upload", method: "GET", headers: { "X-Control-Token": "tok" }, body: undefined, cache: "no-store" });
    expect(status.state).toBe("waiting");
    expect(status.headline).toBe("2 batches are waiting to be uploaded: 75 takes, 7.9 GB.");
    expect(status.line).toEqual({ text: "Upload off: 2 batches waiting", shape: "waiting" });
  });

  it("reads every answer the backend words, keeping its sentences as sent", () => {
    for (const name of Object.keys(UPLOAD_ANSWERS) as UploadAnswerName[]) {
      const raw = UPLOAD_ANSWERS[name] as { headline: string; detail: string; steps: string[]; actions: string[]; setup: { key: { sentence: string } } };
      const status = uploadAnswer(name);
      expect([name, status.headline, status.detail, status.steps, status.actions]).toEqual([name, raw.headline, raw.detail, raw.steps, raw.actions]);
      expect(status.setup.key.sentence).toBe(raw.setup.key.sentence);
    }
  });

  it("keeps only what the page shows, so a field it does not know never reaches the screen", () => {
    const status = parseUploadStatus({ ...UPLOAD_ANSWERS.waiting, endpoint: "leaked", setup: { ...(UPLOAD_ANSWERS.waiting.setup as object), bucket: "leaked" } });
    expect(JSON.stringify(status)).not.toContain("leaked");
    // Which settings are set is told as yes or no, whatever a backend put there.
    const odd = parseUploadStatus({ ...UPLOAD_ANSWERS.waiting, setup: { ...(UPLOAD_ANSWERS.waiting.setup as Record<string, unknown>), settings: { set: true, sentence: "Set.", which: { endpoint: "leaked" } } } });
    expect(odd.setup.settings.which).toEqual({ endpoint: false });
  });

  it("holds the entry controls unless the backend plainly says this is the station computer", () => {
    expect(uploadAnswer("waiting").at_station).toBe(true);
    expect(uploadAnswer("remote").at_station).toBe(false);
    expect([uploadAnswer("address").at_station, uploadAnswer("address").notices.map((notice) => notice.id)]).toEqual([false, ["address"]]);
    // Why the switch cannot be switched on from here is the backend's sentence, and none while it is on.
    expect(uploadAnswer("remote_off").auto.held).toMatch(/^Upload automatically is switched on at the station computer\./);
    expect([uploadAnswer("remote").auto.held, uploadAnswer("waiting").auto.held]).toEqual([null, null]);
    const { at_station: _dropped, ...unsaid } = UPLOAD_ANSWERS.waiting;
    expect(parseUploadStatus(unsaid).at_station).toBe(false);
    expect(parseUploadStatus({ ...unsaid, at_station: "yes" }).at_station).toBe(false);
  });

  it("fills in what a backend of another version leaves out", () => {
    const sparse = parseUploadStatus({ state: "later_state", headline: "Something new.", setup: { settings: { sentence: "a" }, key: { sentence: "b" }, connection: { sentence: "c" } } });
    expect(sparse).toMatchObject({ state: "later_state", detail: "", actions: [], steps: [], notices: [], ready: false, held: null, batches: [], older_uploaded: 0, what_goes_where: [] });
    expect(sparse.line).toEqual({ text: "Something new.", shape: "off" });
    expect(sparse.auto).toEqual({ on: false, sentence: "", held: null });
    expect(sparse.test).toMatchObject({ running: false, checked: 0, of: 0, passed: null, current: false, at: null, groups: [], report: "" });
    expect(sparse.setup).toEqual({ settings: { sentence: "a", set: false, which: {} }, key: { sentence: "b", present: false, where: null }, connection: { sentence: "c", testable: false } });
    const batch = parseUploadStatus({ ...UPLOAD_ANSWERS.waiting, batches: [{ id: "s1", never: { discarded: 2, odd: "x" } }], test: { groups: [{ id: "reaching", checks: [{ id: "address" }] }] } });
    expect(batch.batches[0]).toMatchObject({ id: "s1", name: "s1", sentence: "", state: "waiting", open: false, takes: 0, bytes: 0, never: { discarded: 2 } });
    expect(batch.test.groups[0].checks[0]).toEqual({ id: "address", group: "", title: "", state: "waiting", word: "", sentence: "", steps: [] });
  });

  it("reads how many takes are held, and none when a backend of another version does not say", () => {
    expect(parseUploadStatus(UPLOAD_ANSWERS.takes_held).takes_held).toEqual({ batches: 1, takes: 3 });
    expect(parseUploadStatus(UPLOAD_ANSWERS.waiting).takes_held).toEqual({ batches: 0, takes: 0 });
    const { takes_held: _left_out, ...older } = UPLOAD_ANSWERS.waiting;
    expect(parseUploadStatus(older).takes_held).toEqual({ batches: 0, takes: 0 });
    expect(parseUploadStatus({ ...UPLOAD_ANSWERS.waiting, takes_held: { batches: "2", takes: null, where: "typed/kept" } }).takes_held).toEqual({ batches: 0, takes: 0 });
  });

  it("reads the sentence about takes that do not say whether they are practice takes, and none when it is not sent", () => {
    const said = "1 take was recorded before this version marked mock-capture takes; it is sent as a real take.";
    expect(parseUploadStatus({ ...UPLOAD_ANSWERS.waiting, unmarked_takes: 1, unmarked_note: said }).unmarked_note).toBe(said);
    expect(parseUploadStatus(UPLOAD_ANSWERS.waiting).unmarked_note).toBeNull();
    const { unmarked_note: _left_out, ...older } = UPLOAD_ANSWERS.waiting;
    expect(parseUploadStatus(older).unmarked_note).toBeNull();
    for (const odd of ["", 3, { sentence: said }]) expect(parseUploadStatus({ ...UPLOAD_ANSWERS.waiting, unmarked_note: odd }).unmarked_note).toBeNull();
  });

  it("reads the sentence about kept takes uploaded without a time-aligned copy, and none when it is not sent", () => {
    const said = "2 kept takes have no time-aligned copy, so they are uploaded without one. End of day says which and why.";
    expect(parseUploadStatus({ ...UPLOAD_ANSWERS.waiting, unaligned_takes: 2, unaligned_note: said }).unaligned_note).toBe(said);
    expect(parseUploadStatus(UPLOAD_ANSWERS.waiting).unaligned_note).toBeNull();
    const { unaligned_note: _left_out, ...older } = UPLOAD_ANSWERS.waiting;
    expect(parseUploadStatus(older).unaligned_note).toBeNull();
    for (const odd of ["", 2, { sentence: said }]) expect(parseUploadStatus({ ...UPLOAD_ANSWERS.waiting, unaligned_note: odd }).unaligned_note).toBeNull();
  });

  it("rejects bodies it could not show", () => {
    const { setup: _dropped, ...withoutSetup } = UPLOAD_ANSWERS.waiting;
    for (const body of [null, [], {}, { state: "waiting" }, { headline: "x" }, withoutSetup, { ...UPLOAD_ANSWERS.waiting, setup: { settings: {}, key: {}, connection: {} } }, { ...UPLOAD_ANSWERS.waiting, batches: [{ name: "no id" }] }]) {
      expect(() => parseUploadStatus(body)).toThrow(SettingsParseError);
    }
  });
});

describe("the commands", () => {
  it("each go to their own route with the token in the header and an empty body", async () => {
    const commands: Array<[(controlToken: string) => Promise<unknown>, string]> = [
      [startUploadTest, "/api/upload/test"],
      [stopUploadTest, "/api/upload/stop-test"],
      [uploadNow, "/api/upload/now"],
      [pauseUpload, "/api/upload/pause"],
      [resumeUpload, "/api/upload/resume"],
      [endOfDayUpload, "/api/upload/end-of-day"],
    ];
    for (const [call, url] of commands) {
      const fn = stubFetch(200, UPLOAD_ANSWERS.uploading);
      await call("tok");
      expect(sent(fn)).toEqual({ url, method: "POST", headers: JSON_AUTH, body: {}, cache: "no-store" });
    }
  });

  it("send the switch as on or off, and who forgets the key when the page knows", async () => {
    let fn = stubFetch(200, UPLOAD_ANSWERS.queued);
    await setUploadAuto("tok", true);
    expect(sent(fn)).toMatchObject({ url: "/api/upload/auto", method: "POST", body: { on: true } });
    fn = stubFetch(200, UPLOAD_ANSWERS.waiting);
    await setUploadAuto("tok", false);
    expect(sent(fn).body).toEqual({ on: false });
    fn = stubFetch(200, UPLOAD_ANSWERS.key_forgotten);
    await expect(forgetUploadKey("tok", "alex")).resolves.toMatchObject({ state: "key_forgotten" });
    expect(sent(fn)).toMatchObject({ url: "/api/upload/forget-key", method: "POST", body: { operator: "alex" } });
    fn = stubFetch(200, UPLOAD_ANSWERS.key_forgotten);
    await forgetUploadKey("tok", null);
    expect(sent(fn).body).toEqual({});
  });

  it("hold a batch back and release it by the batch's id, each at its own route", async () => {
    let fn = stubFetch(200, UPLOAD_ANSWERS.batch_held_back);
    await expect(holdUploadBatch("tok", "session_20260308-160200_aaaaaa")).resolves.toMatchObject({ held_back: { batches: 1, takes: 38 } });
    expect(sent(fn)).toEqual({ url: "/api/upload/hold", method: "POST", headers: JSON_AUTH, body: { batch: "session_20260308-160200_aaaaaa" }, cache: "no-store" });
    fn = stubFetch(200, UPLOAD_ANSWERS.waiting);
    await releaseUploadBatch("tok", "session_20260308-160200_aaaaaa");
    expect(sent(fn)).toEqual({ url: "/api/upload/release", method: "POST", headers: JSON_AUTH, body: { batch: "session_20260308-160200_aaaaaa" }, cache: "no-store" });
  });

  it("say whether End of day ended the open batch, in the backend's sentence", async () => {
    stubFetch(200, { ...UPLOAD_ANSWERS.uploading, ended_open_batch: true, ended_sentence: ENDED_SENTENCE });
    await expect(endOfDayUpload("tok")).resolves.toMatchObject({ state: "uploading", ended_open_batch: true, ended_sentence: ENDED_SENTENCE });
    expect(parseUploadEndOfDay(UPLOAD_ANSWERS.waiting)).toMatchObject({ ended_open_batch: false, ended_sentence: null });
  });

  it("are the calls the page's backend makes", () => {
    expect(REAL_UPLOAD_BACKEND).toEqual({
      load: fetchUpload,
      saveSettings: saveUploadSettings,
      saveKey: saveUploadKey,
      forgetKey: forgetUploadKey,
      startTest: startUploadTest,
      stopTest: stopUploadTest,
      setAuto: setUploadAuto,
      uploadNow,
      pause: pauseUpload,
      resume: resumeUpload,
      holdBatch: holdUploadBatch,
      releaseBatch: releaseUploadBatch,
      endOfDay: endOfDayUpload,
    });
  });
});

describe("what is typed", () => {
  const SETTINGS = { endpoint: "https://storage.example.com", bucket: "example-bucket", kept_folder: "typed/kept" };
  const KEY = { access_key_id: "typed-key-id", secret_key: "typed-secret-part", session_token: "typed-third-part" };

  it("goes in the body of its own PUT and nowhere else in the request", async () => {
    let fn = stubFetch(200, UPLOAD_ANSWERS.needs_key);
    await saveUploadSettings("tok", { settings: SETTINGS, merge: false, operator: "alex" });
    let request = sent(fn);
    expect(request).toEqual({ url: "/api/upload/settings", method: "PUT", headers: JSON_AUTH, body: { settings: SETTINGS, merge: false, operator: "alex" }, cache: "no-store" });
    fn = stubFetch(200, UPLOAD_ANSWERS.needs_test);
    await saveUploadKey("tok", KEY, null);
    request = sent(fn);
    expect(request).toEqual({ url: "/api/upload/key", method: "PUT", headers: JSON_AUTH, body: KEY, cache: "no-store" });
    // Neither the address nor a header carries any of it.
    for (const value of Object.values(KEY)) expect(`${request.url} ${JSON.stringify(request.headers)}`).not.toContain(value);
  });

  it("is a merge only when the page says so, and is sent without an operator the page does not have", async () => {
    const fn = stubFetch(200, UPLOAD_ANSWERS.needs_test);
    await saveUploadSettings("tok", { settings: { bucket: "example-bucket" }, merge: true, operator: null });
    expect(sent(fn).body).toEqual({ settings: { bucket: "example-bucket" }, merge: true });
  });

  it("is never repeated by a refusal: the error is the backend's sentence and what it names", async () => {
    stubFetch(400, { detail: "The storage address must start with https://.", field: "endpoint" });
    const refused = await saveUploadSettings("tok", { settings: SETTINGS, merge: false, operator: null }).catch((error: unknown) => error);
    expect(refused).toBeInstanceOf(UploadHttpError);
    expect(refused).toBeInstanceOf(SettingsHttpError);
    expect(refused).toMatchObject({ message: "The storage address must start with https://.", status: 400, field: "endpoint", reason: null });
    stubFetch(409, { detail: "Say where recordings go first: a key is kept for one storage.", reason: "no_settings" });
    const held = (await saveUploadKey("tok", KEY, null).catch((error: unknown) => error)) as UploadHttpError;
    expect(held).toMatchObject({ status: 409, field: null, reason: "no_settings" });
    for (const error of [refused as UploadHttpError, held]) {
      const said = `${error.message} ${error.stack ?? ""} ${JSON.stringify(error)}`;
      for (const value of [...Object.values(SETTINGS), ...Object.values(KEY)]) expect(said).not.toContain(value);
    }
  });

  it("is not in the error when the backend sent no sentence, or no JSON at all", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("gateway down", { status: 502 })));
    await expect(saveUploadKey("tok", KEY, null)).rejects.toMatchObject({ message: "HTTP 502", status: 502, field: null, reason: null });
    stubFetch(403, { detail: "Keys and storage settings are typed at the station computer, so they never travel over the network. Open this page on the station computer itself." });
    await expect(saveUploadKey("tok", KEY, null)).rejects.toMatchObject({ status: 403, message: expect.stringContaining("typed at the station computer") });
    stubFetch(403, { detail: "control token rejected" });
    await expect(fetchUpload("wrong")).rejects.toMatchObject({ message: "control token rejected", status: 403 });
  });

  it("is not in the error when an answer of 200 is not JSON, or not an answer: fixed words, never the reader's own", async () => {
    // Something between the page and the station that answers 200 with what it was sent.
    vi.stubGlobal("fetch", vi.fn(async (_url: string, init?: RequestInit) => new Response(`${JSON.parse(String(init?.body)).secret_key} was not accepted`, { status: 200 })));
    const unread = (await saveUploadKey("tok", KEY, null).catch((error: unknown) => error)) as Error;
    expect(unread).toBeInstanceOf(SettingsParseError);
    expect(unread.message).toBe(UPLOAD_UNREADABLE_ANSWER);
    expect(`${unread.message} ${unread.stack ?? ""} ${JSON.stringify(unread)}`).not.toContain("typed-");
    // The same for a read, for an empty answer, and for JSON that is not a status.
    for (const body of ["typed-secret-part", "", "<html>typed-secret-part</html>", JSON.stringify({ echoed: KEY }), JSON.stringify([KEY])]) {
      vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { status: 200 })));
      for (const call of [() => fetchUpload("tok"), () => saveUploadSettings("tok", { settings: SETTINGS, merge: false, operator: null }), () => endOfDayUpload("tok")]) {
        const error = (await call().catch((caught: unknown) => caught)) as Error;
        expect([body, error.message]).toEqual([body, UPLOAD_UNREADABLE_ANSWER]);
      }
    }
  });

  it("is shown, when a call fails, as the backend's sentence or the page's fixed words and never as another error's message", () => {
    expect(uploadFailure(new UploadHttpError("The storage address must start with https://.", 400, "endpoint"))).toBe("The storage address must start with https://.");
    expect(uploadFailure(new UploadHttpError("HTTP 502", 502))).toBe("HTTP 502");
    expect(uploadFailure(new SettingsHttpError("the backend did not answer in time"))).toBe("the backend did not answer in time");
    expect(uploadFailure(new SettingsParseError(UPLOAD_UNREADABLE_ANSWER))).toBe(UPLOAD_UNREADABLE_ANSWER);
    for (const other of [new TypeError("Failed to fetch"), new SyntaxError('Unexpected token \'t\', "typed-secr"... is not valid JSON'), new Error("typed-secret-part"), "typed-secret-part", { message: "typed-secret-part" }, null, undefined]) {
      expect(uploadFailure(other)).toBe(UPLOAD_NOT_REACHED);
    }
  });
});

describe("an imported settings file", () => {
  it("is read as the object it holds, for the backend to judge", () => {
    expect(readSettingsFile('{"egocap_upload_settings": 1, "bucket": "example-bucket", "odd": [1]}')).toEqual({ egocap_upload_settings: 1, bucket: "example-bucket", odd: [1] });
  });

  it("may set exactly the settings the backend says a station has, none of which is named like a key", () => {
    expect([...UPLOAD_SETTING_NAMES].sort()).toEqual(Object.keys(uploadAnswer("waiting").setup.settings.which).sort());
    const whole = Object.fromEntries([...UPLOAD_SETTING_NAMES, "egocap_upload_settings", "revision", "saved_at", "saved_by"].map((name) => [name, "x"]));
    expect(readSettingsFile(JSON.stringify(whole))).toEqual(whole);
  });

  it.each([
    ["key", { access_key_id: "held" }],
    ["key, in capitals", { ACCESS_KEY: "held" }],
    ["secret", { bucket: "example-bucket", secret: "held" }],
    ["token", { sessionToken: "held" }],
    ["password", { storage_password: "held" }],
    ["credential", { Credentials: { a: "held" } }],
    ["inside a known setting", { proxy: { password: "held" } }],
    ["inside a list", { later: [1, [{ api_key: "held" }]] }],
    ["as a name alone", { later: { token: null } }],
  ])("is refused, with nothing of it returned or quoted, when anything in it is named like a key: %s", (_word, file) => {
    let thrown: unknown;
    let read: unknown;
    try {
      read = readSettingsFile(JSON.stringify(file));
    } catch (error) {
      thrown = error;
    }
    expect(read).toBeUndefined();
    expect(thrown).toBeInstanceOf(SettingsParseError);
    expect((thrown as Error).message).toBe(SETTINGS_FILE_HOLDS_KEY);
    expect(`${(thrown as Error).stack ?? ""} ${JSON.stringify(thrown)}`).not.toContain("held");
  });

  it("is not refused for a value that only looks like a key's word: names are what the rule goes by", () => {
    expect(readSettingsFile('{"bucket": "secret-token-key", "later": ["password"]}')).toEqual({ bucket: "secret-token-key", later: ["password"] });
  });

  it("is refused in fixed words that quote nothing of the file", () => {
    for (const text of ["https://storage.example.com is not JSON", '["a list"]', '"text"', "42", "null", ""]) {
      let thrown: unknown;
      try {
        readSettingsFile(text);
      } catch (error) {
        thrown = error;
      }
      expect(thrown).toBeInstanceOf(SettingsParseError);
      expect((thrown as Error).message).toBe(NOT_A_SETTINGS_FILE);
    }
  });
});

describe("practice takes in the upload answer", () => {
  it("reads which batches are held back and how many, and none from a backend that does not say", () => {
    const told = parseUploadStatus(UPLOAD_ANSWERS.held_back);
    expect(told.held_back).toEqual({ batches: 1, takes: 38 });
    expect(told.batches.map((batch) => [batch.held, batch.can_hold])).toEqual([
      [true, true],
      [false, true],
      [false, true],
    ]);
    const { held_back: _none, ...older } = UPLOAD_ANSWERS.waiting as Record<string, unknown>;
    expect(parseUploadStatus(older).held_back).toEqual({ batches: 0, takes: 0 });
    // Read strictly: anything but a plain yes is neither held nor offered to be.
    const odd = parseUploadStatus({ ...UPLOAD_ANSWERS.waiting, held_back: { batches: "1" }, batches: [{ id: "one", held: "yes", can_hold: 1 }, { id: "two" }] });
    expect(odd.held_back).toEqual({ batches: 0, takes: 0 });
    expect(odd.batches.map((batch) => [batch.held, batch.can_hold])).toEqual([
      [false, false],
      [false, false],
    ]);
  });

  it("reads how many practice takes are held back, and none from a backend that does not count them", () => {
    expect(parseUploadStatus({ ...UPLOAD_ANSWERS.waiting, practice_takes: 3 }).practice_takes).toBe(3);
    const { practice_takes: _none, ...older } = UPLOAD_ANSWERS.waiting as Record<string, unknown>;
    expect(parseUploadStatus(older).practice_takes).toBe(0);
  });
});
