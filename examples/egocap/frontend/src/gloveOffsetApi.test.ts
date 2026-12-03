// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The glove offset calls: what each sends, how long it may take, the backend's own reason on a refusal, and a malformed body. */
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  GloveInstallRefusal,
  createGloveSession,
  fetchGloveFrame,
  fetchGloveOverview,
  fetchGloveSample,
  fetchGloveSession,
  fitGloveSession,
  installGloveOffsets,
  resetGloveSession,
  staleReason,
  turnGloveHand,
  faceFigureWords,
  fitEvidenceWords,
} from "./gloveOffsetApi";
import {
  GLOVE_SESSION_FIXTURE,
  GLOVE_SESSION_ID,
  GLOVE_TAKE,
  HEADSET_CHANGED,
  INSTALLED_UNLOGGED,
  JOINT_ORDER_WARNING,
  NEW_BATCH_NEEDED,
  UNTRACKED_HAND,
  UNTRUSTED_OFFSETS_WARNING,
  click,
  sampleFixture,
} from "./gloveOffsetTestDoubles";
import { NO_ANSWER } from "./requestTimeout";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

function stubFetch(status: number, body: unknown) {
  const fn = vi.fn(async () => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

/** A backend that accepts every request and never answers; a request ends only by being aborted. */
function stubSilentFetch() {
  vi.stubGlobal(
    "fetch",
    vi.fn((_path: string, init: RequestInit) => new Promise((_resolve, reject) => init.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError"))))),
  );
}

const TOKEN = { "X-Control-Token": "tok" };
const JSON_AUTH = { "content-type": "application/json", ...TOKEN };
const READ = { signal: expect.any(AbortSignal), headers: TOKEN };

/** One calibration file as the overview lists it. */
const file = (name: string, present = true, readable = present) => ({ name, present, readable, calibrated_at: present ? "2026-11-24T10:15:00-08:00" : null, quality: null });

/** The overview of a station whose headset is calibrated and whose wrist offsets were never installed. */
const OVERVIEW_BODY = {
  files: [file("head_camera_intrinsics.json"), file("head_camera_extrinsics.json"), file("wrist_calibration_offsets.json", false)],
  ledger: {},
  cameras: [{ role: "ego", camera: "head_cam", live: true, intrinsics_file: "head_camera_intrinsics.json" }],
  board: { charuco_squares: [14, 9], square_length_m: 0.04, marker_length_m: 0.03, aruco_dict: "DICT_5X5_1000" },
  recording: null,
  camera_job: { state: "idle" },
  glove_session: null,
};

describe("the calibration overview, as the glove tool reads it", () => {
  it("is read with the control token and says the headset is calibrated", async () => {
    const fn = stubFetch(200, OVERVIEW_BODY);
    await expect(fetchGloveOverview("tok")).resolves.toEqual({ headIntrinsics: true, headExtrinsics: true, wristOffsets: false, recording: null, session: null });
    expect(fn).toHaveBeenLastCalledWith("/api/calibration", READ);
  });

  it("counts a head camera file as not installed when it is absent, not listed, or cannot be read", async () => {
    stubFetch(200, { ...OVERVIEW_BODY, files: [file("head_camera_intrinsics.json", false), file("head_camera_extrinsics.json", true, false)] });
    await expect(fetchGloveOverview("tok")).resolves.toMatchObject({ headIntrinsics: false, headExtrinsics: false });
    stubFetch(200, { ...OVERVIEW_BODY, files: [file("head_camera_extrinsics.json"), "not a file"] });
    await expect(fetchGloveOverview("tok")).resolves.toMatchObject({ headIntrinsics: false, headExtrinsics: true });
  });

  it("hands on the recording and the labelling session a reopened tool resumes", async () => {
    const recording = { tool: "glove", phase: "saved", elapsed_s: 41.2, guide: { available: true, unavailable_reason: null, ready: true, hints: [] }, preview: null, take: GLOVE_TAKE, problem: null };
    stubFetch(200, { ...OVERVIEW_BODY, recording, glove_session: GLOVE_SESSION_FIXTURE });
    await expect(fetchGloveOverview("tok")).resolves.toMatchObject({ recording, session: GLOVE_SESSION_FIXTURE });
  });

  it("says whether wrist offsets are installed at all, whether or not they can be read", async () => {
    const head = [file("head_camera_intrinsics.json"), file("head_camera_extrinsics.json")];
    // There and readable, there and unreadable: installed either way, so "none installed" is not why a fit does not start from them.
    for (const offsets of [file("wrist_calibration_offsets.json"), file("wrist_calibration_offsets.json", true, false)]) {
      stubFetch(200, { ...OVERVIEW_BODY, files: [...head, offsets] });
      expect((await fetchGloveOverview("tok")).wristOffsets).toBe(true);
    }
    // Not there, or not listed.
    for (const files of [[...head, file("wrist_calibration_offsets.json", false)], head]) {
      stubFetch(200, { ...OVERVIEW_BODY, files });
      expect((await fetchGloveOverview("tok")).wristOffsets).toBe(false);
    }
  });

  it("rejects an overview without its file list or with a malformed session", async () => {
    for (const body of [null, {}, { ...OVERVIEW_BODY, files: {} }, { ...OVERVIEW_BODY, glove_session: { take: GLOVE_TAKE } }]) {
      stubFetch(200, body);
      await expect(fetchGloveOverview("tok")).rejects.toThrow(SettingsParseError);
    }
  });
});

describe("the labelling session", () => {
  it("is built from a take, or from the last one recorded, with the number of frames to sample", async () => {
    const fn = stubFetch(200, GLOVE_SESSION_FIXTURE);
    await expect(createGloveSession("tok", GLOVE_TAKE)).resolves.toEqual(GLOVE_SESSION_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session", { signal: expect.any(AbortSignal), method: "POST", headers: JSON_AUTH, body: JSON.stringify({ take: GLOVE_TAKE, samples: 40 }) });
    await createGloveSession("tok", null);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session", expect.objectContaining({ body: JSON.stringify({ take: null, samples: 40 }) }));
  });

  it("is read with the control token, and a missing one is a 404 with the backend's words", async () => {
    const fn = stubFetch(200, GLOVE_SESSION_FIXTURE);
    await expect(fetchGloveSession("tok")).resolves.toEqual(GLOVE_SESSION_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session", READ);
    stubFetch(404, { detail: "there is no labelling session" });
    await expect(fetchGloveSession("tok")).rejects.toMatchObject({ message: "there is no labelling session", status: 404 });
  });

  it("sends every click with a fit, an empty body with a reset, and the operator with an install", async () => {
    const fn = stubFetch(200, GLOVE_SESSION_FIXTURE);
    const clicks = [click(3, "left", 1, 301.5, 212), click(4, "right", 0, 88, 140.2)];
    await expect(fitGloveSession("tok", clicks)).resolves.toEqual(GLOVE_SESSION_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session/fit", { signal: expect.any(AbortSignal), method: "POST", headers: JSON_AUTH, body: JSON.stringify({ clicks }) });
    await expect(resetGloveSession("tok")).resolves.toEqual(GLOVE_SESSION_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session/reset", { signal: expect.any(AbortSignal), method: "POST", headers: JSON_AUTH, body: "{}" });
    await expect(installGloveOffsets("tok", "alex")).resolves.toEqual(GLOVE_SESSION_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session/install", { signal: expect.any(AbortSignal), method: "POST", headers: JSON_AUTH, body: JSON.stringify({ operator: "alex" }) });
  });

  it("names the hand and the quarter turn when a hand is turned by hand, and answers with the session", async () => {
    const fn = stubFetch(200, GLOVE_SESSION_FIXTURE);
    await expect(turnGloveHand("tok", "left", "roll")).resolves.toEqual(GLOVE_SESSION_FIXTURE);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session/turn", { signal: expect.any(AbortSignal), method: "POST", headers: JSON_AUTH, body: JSON.stringify({ side: "left", about: "roll" }) });
    await turnGloveHand("tok", "right", "swing", GLOVE_SESSION_ID);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session/turn", expect.objectContaining({ body: JSON.stringify({ side: "right", about: "swing", session: GLOVE_SESSION_ID }) }));
    // A hand that is fitted is not turned: the backend's reason comes with its status.
    stubFetch(409, { detail: "This hand has been fitted. Reset to turn it by hand." });
    await expect(turnGloveHand("tok", "left", "roll")).rejects.toMatchObject({ message: "This hand has been fitted. Reset to turn it by hand.", status: 409 });
  });

  it("names the session a change is for when given its id, so that a session built since can refuse it", async () => {
    const fn = stubFetch(200, GLOVE_SESSION_FIXTURE);
    const clicks = [click(3, "left", 1, 301.5, 212)];
    await fitGloveSession("tok", clicks, GLOVE_SESSION_ID);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session/fit", expect.objectContaining({ body: JSON.stringify({ clicks, session: GLOVE_SESSION_ID }) }));
    await resetGloveSession("tok", GLOVE_SESSION_ID);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session/reset", expect.objectContaining({ body: JSON.stringify({ session: GLOVE_SESSION_ID }) }));
    await installGloveOffsets("tok", "alex", GLOVE_SESSION_ID);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session/install", expect.objectContaining({ body: JSON.stringify({ operator: "alex", session: GLOVE_SESSION_ID }) }));
  });

  it("hands on the session's id, and takes a session from a backend that gives none", async () => {
    stubFetch(200, GLOVE_SESSION_FIXTURE);
    expect((await fetchGloveSession("tok")).id).toBe(GLOVE_SESSION_ID);
    const { id: _id, ...unnamed } = GLOVE_SESSION_FIXTURE;
    stubFetch(200, unnamed);
    await expect(fetchGloveSession("tok")).resolves.toEqual(unnamed);
    expect((await fitGloveSession("tok", [])).id).toBeUndefined();
  });

  it("hands on what an install's reply says of the recording batch", async () => {
    stubFetch(200, { ...GLOVE_SESSION_FIXTURE, installed: true, recording_batch: NEW_BATCH_NEEDED });
    expect((await installGloveOffsets("tok", "alex", GLOVE_SESSION_ID)).recording_batch).toEqual(NEW_BATCH_NEEDED);
    // Only an install's reply says it: any other reply is taken without.
    stubFetch(200, GLOVE_SESSION_FIXTURE);
    expect((await installGloveOffsets("tok", "alex")).recording_batch).toBeUndefined();
  });

  it("says of a refused install whether the offsets went in all the same, and what became of the batch", async () => {
    // The file is put in place before the calibration log is written, so the backend can fail with it installed.
    const said = `${INSTALLED_UNLOGGED}. ${NEW_BATCH_NEEDED.note}`;
    stubFetch(503, { detail: said, installed: true, recording_batch: NEW_BATCH_NEEDED });
    const unlogged = await installGloveOffsets("tok", "alex", GLOVE_SESSION_ID).catch((error: unknown) => error);
    expect(unlogged).toBeInstanceOf(GloveInstallRefusal);
    expect(unlogged).toBeInstanceOf(SettingsHttpError);
    expect(unlogged).toMatchObject({ message: said, status: 503, installed: true, recordingBatch: NEW_BATCH_NEEDED });
    // Any other refusal says the offsets did not go in, whatever else it carries.
    for (const body of [{ detail: "fit the left hand first" }, { detail: "the disk is full", installed: "yes", recording_batch: "none" }, { detail: "the disk is full", installed: false }]) {
      stubFetch(409, body);
      const refused = await installGloveOffsets("tok", "alex").catch((error: unknown) => error);
      expect(refused).toMatchObject({ message: body.detail, status: 409, installed: false, recordingBatch: null });
    }
    // A refusal with no body to read keeps the status, and claims nothing.
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("gateway timeout", { status: 504 })),
    );
    await expect(installGloveOffsets("tok", "alex")).rejects.toMatchObject({ message: "HTTP 504", status: 504, installed: false, recordingBatch: null });
  });

  it("leaves a refused fit or reset an ordinary refusal: only an install can fail with the offsets in place", async () => {
    stubFetch(503, { detail: "the fit could not be run", installed: true });
    for (const refused of [await fitGloveSession("tok", []).catch((error: unknown) => error), await resetGloveSession("tok").catch((error: unknown) => error)]) {
      expect(refused).toBeInstanceOf(SettingsHttpError);
      expect(refused).not.toBeInstanceOf(GloveInstallRefusal);
    }
  });

  it("hands on what the session warns of before a click, and reads anything but a list of sentences as no warning", async () => {
    const warnings = [JOINT_ORDER_WARNING, UNTRUSTED_OFFSETS_WARNING];
    stubFetch(200, { ...GLOVE_SESSION_FIXTURE, warnings });
    expect((await fetchGloveSession("tok")).warnings).toEqual(warnings);
    const { warnings: _warnings, ...silent } = GLOVE_SESSION_FIXTURE;
    for (const body of [silent, { ...silent, warnings: null }, { ...silent, warnings: "soon" }, { ...silent, warnings: [JOINT_ORDER_WARNING, 3] }]) {
      stubFetch(200, body);
      expect((await fetchGloveSession("tok")).warnings).toEqual([]);
    }
  });

  it("hands on which description of the head camera the session projects with, and takes a session that does not say", async () => {
    stubFetch(200, { ...GLOVE_SESSION_FIXTURE, camera: { rectified: true, model: "pinhole" } });
    expect((await fetchGloveSession("tok")).camera).toEqual({ rectified: true, model: "pinhole" });
    stubFetch(200, GLOVE_SESSION_FIXTURE);
    expect((await fetchGloveSession("tok")).camera).toBeUndefined();
  });

  it("hands on why a session can no longer be fitted or installed, and takes one that does not say as one that can", async () => {
    stubFetch(200, { ...GLOVE_SESSION_FIXTURE, stale: HEADSET_CHANGED, install: { allowed: false, reason: HEADSET_CHANGED } });
    expect(staleReason(await fetchGloveSession("tok"))).toBe(HEADSET_CHANGED);
    for (const stale of [null, "", undefined]) {
      stubFetch(200, { ...GLOVE_SESSION_FIXTURE, stale });
      expect(staleReason(await fetchGloveSession("tok"))).toBeNull();
    }
    // Anything but a sentence is no reason to show.
    expect(staleReason({ ...GLOVE_SESSION_FIXTURE, stale: true as unknown as string })).toBeNull();
  });

  it("rejects a session missing what the labelling page reads", async () => {
    const { image_size_wh: _size, ...unsized } = GLOVE_SESSION_FIXTURE;
    for (const body of [null, unsized, { ...GLOVE_SESSION_FIXTURE, samples: "40" }, { ...GLOVE_SESSION_FIXTURE, bones: null }, { ...GLOVE_SESSION_FIXTURE, fits: null }, { ...GLOVE_SESSION_FIXTURE, install: "no" }]) {
      stubFetch(200, body);
      await expect(fetchGloveSession("tok")).rejects.toThrow(SettingsParseError);
      await expect(fitGloveSession("tok", [])).rejects.toThrow(SettingsParseError);
    }
  });
});

describe("a sampled frame", () => {
  it("has its hands read with the control token", async () => {
    const sample = { ...sampleFixture(3), overlay: { ...sampleFixture(3).overlay, right: UNTRACKED_HAND } };
    const fn = stubFetch(200, sample);
    await expect(fetchGloveSample("tok", 3)).resolves.toEqual(sample);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session/samples/3", READ);
  });

  it("names the session it is read from when given its id, so that a session built since refuses the read", async () => {
    const fn = stubFetch(200, sampleFixture(3));
    await fetchGloveSample("tok", 3, undefined, GLOVE_SESSION_ID);
    expect(fn).toHaveBeenLastCalledWith(`/api/calibration/glove/session/samples/3?session=${GLOVE_SESSION_ID}`, READ);
    // An id is sent as it is, whatever characters it holds.
    await fetchGloveSample("tok", 3, undefined, "a b&c");
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session/samples/3?session=a%20b%26c", READ);
    const picture = vi.fn(async () => new Response(new Uint8Array([0xff, 0xd8, 0xff]), { status: 200, headers: { "content-type": "image/jpeg" } }));
    vi.stubGlobal("fetch", picture);
    await fetchGloveFrame("tok", 7, undefined, GLOVE_SESSION_ID);
    expect(picture).toHaveBeenLastCalledWith(`/api/calibration/glove/session/samples/7/frame?session=${GLOVE_SESSION_ID}`, READ);
    stubFetch(409, { detail: "the labelling session was replaced" });
    await expect(fetchGloveSample("tok", 3, undefined, GLOVE_SESSION_ID)).rejects.toMatchObject({ message: "the labelling session was replaced", status: 409 });
    await expect(fetchGloveFrame("tok", 3, undefined, GLOVE_SESSION_ID)).rejects.toMatchObject({ message: "the labelling session was replaced", status: 409 });
  });

  it("is rejected without its overlay or when a tracked hand has no points to draw", async () => {
    const good = sampleFixture(0);
    for (const body of [null, { index: 0 }, { ...good, overlay: null }, { ...good, overlay: { ...good.overlay, right: { valid: true, joints_px: [] } } }, { ...good, overlay: { ...good.overlay, left: { valid: true, tips_px: [] } } }]) {
      stubFetch(200, body);
      await expect(fetchGloveSample("tok", 0)).rejects.toThrow(SettingsParseError);
    }
  });

  it("is accepted with a hand that is absent, null or untracked without any points", async () => {
    const good = sampleFixture(0);
    for (const overlay of [{ left: good.overlay.left }, { left: good.overlay.left, right: null }, { left: { valid: false }, right: good.overlay.right }, {}]) {
      stubFetch(200, { ...good, overlay });
      await expect(fetchGloveSample("tok", 0)).resolves.toEqual({ ...good, overlay });
    }
  });

  it("has its picture fetched with the control token and returned as a blob", async () => {
    const fn = vi.fn(async () => new Response(new Uint8Array([0xff, 0xd8, 0xff]), { status: 200, headers: { "content-type": "image/jpeg" } }));
    vi.stubGlobal("fetch", fn);
    const picture = await fetchGloveFrame("tok", 7);
    expect([picture.size, picture.type]).toEqual([3, "image/jpeg"]);
    expect(fn).toHaveBeenLastCalledWith("/api/calibration/glove/session/samples/7/frame", READ);
  });
});

describe("a refusal or a silent backend", () => {
  it("surfaces the backend's reason with its status, or the status alone when it gave no reason", async () => {
    stubFetch(409, { detail: "too few frames show a hand" });
    await expect(createGloveSession("tok", null)).rejects.toMatchObject({ message: "too few frames show a hand", status: 409 });
    stubFetch(403, { detail: "control token rejected" });
    await expect(fetchGloveOverview("wrong")).rejects.toThrow(new SettingsHttpError("control token rejected", 403));
    await expect(fetchGloveSample("wrong", 0)).rejects.toMatchObject({ message: "control token rejected", status: 403 });
    stubFetch(404, { detail: "no such sample" });
    await expect(fetchGloveFrame("tok", 99)).rejects.toMatchObject({ message: "no such sample", status: 404 });
    // What a change for a session that was replaced is answered with: a conflict, in the backend's words.
    stubFetch(409, { detail: "the labelling session was replaced" });
    for (const change of [fitGloveSession("tok", [], GLOVE_SESSION_ID), resetGloveSession("tok", GLOVE_SESSION_ID), installGloveOffsets("tok", "alex", GLOVE_SESSION_ID)]) {
      await expect(change).rejects.toMatchObject({ message: "the labelling session was replaced", status: 409 });
    }
    stubFetch(400, { detail: "a click names a finger that does not exist" });
    await expect(fitGloveSession("tok", [click(0, "left", 9, 1, 1)])).rejects.toMatchObject({ message: "a click names a finger that does not exist", status: 400 });
    vi.stubGlobal("fetch", vi.fn(async () => new Response("gateway down", { status: 502 })));
    await expect(installGloveOffsets("tok", "alex")).rejects.toMatchObject({ message: "HTTP 502", status: 502 });
  });

  it("gives up on a read after eight seconds", async () => {
    vi.useFakeTimers();
    stubSilentFetch();
    const reads = [fetchGloveOverview("tok"), fetchGloveSession("tok"), fetchGloveSample("tok", 0), fetchGloveFrame("tok", 0)].map((read) => expect(read).rejects.toThrow(NO_ANSWER));
    await vi.advanceTimersByTimeAsync(8_000);
    await Promise.all(reads);
  });

  it("gives a change thirty seconds, since building a session decodes video", async () => {
    vi.useFakeTimers();
    stubSilentFetch();
    const settled: string[] = [];
    const changes = [createGloveSession("tok", null), fitGloveSession("tok", []), resetGloveSession("tok"), installGloveOffsets("tok", "alex")].map((change) => change.catch((error: Error) => settled.push(error.message)));
    await vi.advanceTimersByTimeAsync(29_999);
    expect(settled).toEqual([]);
    await vi.advanceTimersByTimeAsync(1);
    await Promise.all(changes);
    expect(settled).toEqual([NO_ANSWER, NO_ANSWER, NO_ANSWER, NO_ANSWER]);
  });

  it("lets the caller abandon every read, which stays an abort", async () => {
    vi.useFakeTimers();
    const reads: Array<[string, (signal: AbortSignal) => Promise<unknown>]> = [
      ["the overview", (signal) => fetchGloveOverview("tok", signal)],
      ["the session", (signal) => fetchGloveSession("tok", signal)],
      ["a sample's hands", (signal) => fetchGloveSample("tok", 0, signal)],
      ["a sample's frame", (signal) => fetchGloveFrame("tok", 0, signal)],
    ];
    for (const [what, read] of reads) {
      stubSilentFetch();
      const caller = new AbortController();
      const settled = vi.fn();
      const outcome = read(caller.signal).then(settled, settled);
      await vi.advanceTimersByTimeAsync(1_000);
      expect(settled, what).not.toHaveBeenCalled();
      // Only the caller's own signal can end the read this early: its time bound is seconds away.
      caller.abort();
      await vi.advanceTimersByTimeAsync(0);
      expect(settled, what).toHaveBeenCalledTimes(1);
      expect(settled.mock.calls[0][0], what).toMatchObject({ name: "AbortError" });
      await outcome;
    }
  });
});

describe("the one figure on a hand's face", () => {
  const session = { install_within_fingertip_mm: 3, review_above_rms_px: 12.8, pass_needs: { frames: 5, clicks: 8, view_turn_deg: 15, fingertip_sigma_mm: 3, held_out_px: 12.8 } };
  const met = { rms_px: 3.9, clicks: 25, frames: 5, fingertip_sigma_mm: 3.0, view_turn_deg: 14.7, held_out_px: 4.61, grade: "review" as const, review: "Do something." };
  const SPREAD = "Fingertips held to ±3.0 mm (needs 3 mm or less)";

  it("is the figure of the requirement that holds the fit once the fingertips are held well enough", () => {
    // The independent review's case: the fingertip figure is met, and the frames are what hold the hand.
    expect(faceFigureWords({ ...met, held_by: "view_turn_deg" }, session)).toBe("Frames turned 14.7° apart (needs 15° or more)");
    expect(faceFigureWords({ ...met, frames: 3, held_by: "frames" }, session)).toBe("Clicked on 3 frames (needs 5 or more)");
    expect(faceFigureWords({ ...met, frames: 1, held_by: "frames" }, session)).toBe("Clicked on 1 frame (needs 5 or more)");
    expect(faceFigureWords({ ...met, clicks: 7, held_by: "clicks" }, session)).toBe("Fitted on 7 clicks (needs 8 or more)");
    expect(faceFigureWords({ ...met, clicks: 1, held_by: "clicks" }, session)).toBe("Fitted on 1 click (needs 8 or more)");
    expect(faceFigureWords({ ...met, held_out_px: 20.04, held_by: "held_out_px" }, session)).toBe("Frames left out predicted to 20.0 px (needs 12.8 px or less)");
    expect(faceFigureWords({ ...met, rms_px: 14.26, held_by: "rms_px" }, session)).toBe("Clicks matched to 14.3 px (needs 12.8 px or less)");
    // Without the backend's needs the figure stands alone.
    expect(faceFigureWords({ ...met, held_by: "view_turn_deg" }, { install_within_fingertip_mm: 3 })).toBe("Frames turned 14.7° apart");
    expect(faceFigureWords({ ...met, rms_px: 14.26, held_by: "rms_px" }, { install_within_fingertip_mm: 3 })).toBe("Clicks matched to 14.3 px");
  });

  it("stays the fingertip figure while that is not met, for a fit that passes, and where no other figure is named", () => {
    const LOOSE = "Fingertips held to ±3.1 mm (needs 3 mm or less)";
    // Not met: the figure the operator watches fall, whatever is said first.
    expect(faceFigureWords({ ...met, fingertip_sigma_mm: 3.1, held_by: "view_turn_deg" }, session)).toBe(LOOSE);
    expect(faceFigureWords({ ...met, fingertip_sigma_mm: 3.1, held_by: "fingertip_sigma_mm" }, session)).toBe(LOOSE);
    expect(faceFigureWords({ ...met, grade: "pass", review: null, held_by: null }, session)).toBe(SPREAD);
    // A pass shows the fingertip figure even from a backend that named a requirement beside it.
    expect(faceFigureWords({ ...met, grade: "pass", held_by: "view_turn_deg" }, session)).toBe(SPREAD);
    // A requirement with no figure, one this page does not know, and a backend that names none.
    for (const held_by of ["ambiguous", "at_translation_limit", "figures", "something new", null, undefined, 7 as never]) expect(faceFigureWords({ ...met, held_by }, session), String(held_by)).toBe(SPREAD);
    // A named figure the fit does not carry, or carries as no number.
    expect(faceFigureWords({ ...met, view_turn_deg: undefined, held_by: "view_turn_deg" }, session)).toBe(SPREAD);
    expect(faceFigureWords({ ...met, frames: undefined, held_by: "frames" }, session)).toBe(SPREAD);
    expect(faceFigureWords({ ...met, clicks: Number.NaN, held_by: "clicks" }, session)).toBe(SPREAD);
    expect(faceFigureWords({ ...met, held_out_px: null, held_by: "held_out_px" }, session)).toBe(SPREAD);
    expect(faceFigureWords({ ...met, rms_px: Number.POSITIVE_INFINITY, held_by: "rms_px" }, session)).toBe(SPREAD);
    // A backend with no bar for the fingertips: nothing says the figure is met.
    expect(faceFigureWords({ ...met, held_by: "view_turn_deg" }, {})).toBe("Fingertips held to ±3.0 mm");
    // No fingertip figure at all: nothing to show.
    expect(faceFigureWords({ rms_px: 2, clicks: 9, grade: "review", held_by: "rms_px" }, session)).toBeNull();
  });
});

describe("what a fit rests on, for a hand's details", () => {
  const needs = { frames: 5, clicks: 8, view_turn_deg: 15, fingertip_sigma_mm: 3, held_out_px: 12.8 };

  it("says how differently the frames show the hand and how well left-out frames are predicted, each beside what a pass needs", () => {
    expect(fitEvidenceWords({ rms_px: 2.1, clicks: 30, frames: 6, view_turn_deg: 31.44, view_distance_ratio: 1.62, held_out_px: 4.26, held_out_frame: 3 }, needs)).toEqual([
      "Views: turned 31° apart (needs 15° or more); farthest 1.6 times as far as nearest",
      "Frames left out: predicted to 4.3 px (needs 12.8 px or less)",
    ]);
  });

  it("gives the figures alone when the backend names no needs, and says so when no frame could be left out", () => {
    expect(fitEvidenceWords({ rms_px: 2.1, clicks: 5, frames: 1, view_turn_deg: 0, view_distance_ratio: 1, held_out_px: null }, undefined)).toEqual([
      "Views: turned 0° apart; farthest 1.0 times as far as nearest",
      "Frames left out: none yet, the clicks are on one frame",
    ]);
    // A need that is not a number is not shown as one.
    expect(fitEvidenceWords({ rms_px: 2.1, clicks: 30, view_turn_deg: 20, held_out_px: 3 }, { view_turn_deg: Number.NaN })).toEqual(["Views: turned 20° apart", "Frames left out: predicted to 3.0 px"]);
  });

  it("says nothing for a fit from a backend that gives none of the figures", () => {
    expect(fitEvidenceWords({ rms_px: 2.1, clicks: 30, frames: 6 }, needs)).toEqual([]);
    expect(fitEvidenceWords({ rms_px: 2.1, clicks: 30, view_turn_deg: "far", held_out_px: "near" } as never, needs)).toEqual([]);
  });
});
