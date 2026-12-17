// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The calibration take's cues: spoken where the browser has a voice, toned where it has none, silent when switched off. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { CUE_TONES, CUE_WORDS, cuesEnabled, playCue, resetCuesForTest, setCuesEnabled, type CalibrationCue } from "./calibrationCues";

afterEach(() => {
  window.localStorage.clear();
  resetCuesForTest();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** A browser that can speak, with the number of voices it has; what it was asked to say is in `said`. */
function withSpeech(voices = 1) {
  const said: string[] = [];
  const speech = { getVoices: () => Array.from({ length: voices }, () => ({})), cancel: vi.fn(), speak: vi.fn((utterance: { text: string }) => said.push(utterance.text)) };
  vi.stubGlobal("speechSynthesis", speech);
  vi.stubGlobal(
    "SpeechSynthesisUtterance",
    class {
      text: string;
      constructor(text: string) {
        this.text = text;
      }
    },
  );
  return { speech, said };
}

/** A browser that can play tones; each tone that was played is in `played` as its pitch, its start and its end. */
function withTones() {
  const played: Array<{ hertz: number; from: number; to: number }> = [];
  const contexts: unknown[] = [];
  class Context {
    currentTime = 5;
    destination = {};
    constructor() {
      contexts.push(this);
    }
    createOscillator() {
      const tone = { hertz: 0, from: 0, to: 0 };
      played.push(tone);
      return {
        frequency: {
          set value(hertz: number) {
            tone.hertz = hertz;
          },
        },
        connect: vi.fn(),
        start: (when: number) => {
          tone.from = when;
        },
        stop: (when: number) => {
          tone.to = when;
        },
      };
    }
    createGain() {
      return { gain: { setValueAtTime: vi.fn(), linearRampToValueAtTime: vi.fn() }, connect: vi.fn() };
    }
  }
  vi.stubGlobal("AudioContext", Context);
  return { played, contexts };
}

const CUES: CalibrationCue[] = ["started", "kept", "discarded"];

describe("the operator's choice", () => {
  it("is on until it is switched off, and is kept in this browser", () => {
    expect(cuesEnabled()).toBe(true);
    setCuesEnabled(false);
    expect(cuesEnabled()).toBe(false);
    expect(window.localStorage.getItem("egocap.calibrationCues")).toBe("off");
    // Switched on again nothing is stored: that is what a browser that kept no choice has.
    setCuesEnabled(true);
    expect(cuesEnabled()).toBe(true);
    expect(window.localStorage.getItem("egocap.calibrationCues")).toBeNull();
  });

  it("counts as on when storage cannot be read, and does not fail when it cannot be written", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    expect(() => setCuesEnabled(false)).not.toThrow();
    expect(cuesEnabled()).toBe(true);
  });
});

describe("playing a cue", () => {
  it("says each turn of the take in its own words, cutting off what was still being said", () => {
    const { speech, said } = withSpeech();
    const { played } = withTones();
    for (const cue of CUES) playCue(cue);
    expect(said).toEqual(["Recording", "Take kept", "Take discarded"]);
    expect(said).toEqual(CUES.map((cue) => CUE_WORDS[cue]));
    expect(speech.cancel).toHaveBeenCalledTimes(3);
    // A cue that was spoken is not played as tones as well.
    expect(played).toEqual([]);
  });

  it("plays tones where the browser has no voice to speak with: one after the other, from now", () => {
    withSpeech(0);
    const { played, contexts } = withTones();
    playCue("kept");
    expect(played.map((tone) => tone.hertz)).toEqual(CUE_TONES.kept.map(([hertz]) => hertz));
    // The second tone starts where the first ends.
    expect(played[0].from).toBe(5);
    expect(played[1].from).toBe(played[0].to);
    expect(played[1].to).toBeCloseTo(5 + CUE_TONES.kept[0][1] + CUE_TONES.kept[1][1]);
    // One note for a start, a rise for kept, a fall for discarded.
    expect(CUE_TONES.started).toHaveLength(1);
    expect(CUE_TONES.kept[1][0]).toBeGreaterThan(CUE_TONES.kept[0][0]);
    expect(CUE_TONES.discarded[1][0]).toBeLessThan(CUE_TONES.discarded[0][0]);
    // The page makes one audio context however many cues it plays.
    playCue("discarded");
    expect(contexts).toHaveLength(1);
  });

  it("plays tones where the browser cannot speak at all", () => {
    const { played } = withTones();
    playCue("started");
    expect(played.map((tone) => tone.hertz)).toEqual(CUE_TONES.started.map(([hertz]) => hertz));
  });

  it("is silent once the operator switched the cues off", () => {
    const { said } = withSpeech();
    const { played } = withTones();
    setCuesEnabled(false);
    for (const cue of CUES) playCue(cue);
    expect(said).toEqual([]);
    expect(played).toEqual([]);
    setCuesEnabled(true);
    playCue("started");
    expect(said).toEqual(["Recording"]);
  });

  it("stays silent, and does not fail, in a browser that can do neither or that refuses", () => {
    expect(() => playCue("started")).not.toThrow();
    const { speech } = withSpeech();
    speech.speak.mockImplementation(() => {
      throw new Error("not allowed before the page was interacted with");
    });
    expect(() => playCue("kept")).not.toThrow();
  });
});
