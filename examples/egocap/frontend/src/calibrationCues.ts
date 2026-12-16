// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Short sounds for a calibration take: it started, it was kept, it was discarded. The operator wears a headset
 * and watches a board, not the screen, so the take's turns are said aloud.
 *
 * A cue is spoken when the browser has a voice to speak with and played as tones when it has none: a station
 * without a speech service installed would otherwise stay silent. Whether cues are made at all is the
 * operator's choice, kept in this browser.
 */

/** What happened to a calibration take that is worth a sound. */
export type CalibrationCue = "started" | "kept" | "discarded";

/** What is spoken for each cue. */
export const CUE_WORDS: Record<CalibrationCue, string> = { started: "Recording", kept: "Take kept", discarded: "Take discarded" };

/** One tone of a cue: its pitch in hertz and how long it sounds, in seconds. */
export type CueTone = [hertz: number, seconds: number];

/** The tones played for each cue where nothing can speak: one note for a start, a rise for kept, a fall for discarded. */
export const CUE_TONES: Record<CalibrationCue, CueTone[]> = {
  started: [[660, 0.14]],
  kept: [
    [660, 0.1],
    [880, 0.16],
  ],
  discarded: [
    [440, 0.1],
    [294, 0.2],
  ],
};

/** Where the choice is kept. Only "off" is ever stored: a browser that kept nothing makes the cues. */
const STORAGE_KEY = "egocap.calibrationCues";

/** How loud a tone is at its peak, of the browser's full volume: a signal, not an alarm. */
const TONE_GAIN = 0.2;

/** Whether the operator has left the cues on. A browser whose storage cannot be read counts as on. */
export function cuesEnabled(): boolean {
  try {
    return window.localStorage.getItem(STORAGE_KEY) !== "off";
  } catch {
    // Storage that is blocked keeps no choice, and the cues are on until one is made.
    return true;
  }
}

/** Keep the operator's choice for this browser; one that cannot be stored holds for the page that asked. */
export function setCuesEnabled(enabled: boolean): void {
  try {
    if (enabled) window.localStorage.removeItem(STORAGE_KEY);
    else window.localStorage.setItem(STORAGE_KEY, "off");
  } catch {
    // Nothing to keep the choice in: the caller still holds it for as long as it is on screen.
  }
}

/** The slice of the Web Audio API a tone needs. */
interface ToneContext {
  /** The context's clock, in seconds. */
  currentTime: number;
  /** Where sound goes to be heard. */
  destination: unknown;
  /** Makes a source of one pitch. */
  createOscillator(): { frequency: { value: number }; connect(node: unknown): void; start(when: number): void; stop(when: number): void };
  /** Makes a volume control. */
  createGain(): { gain: { setValueAtTime(value: number, when: number): void; linearRampToValueAtTime(value: number, when: number): void }; connect(node: unknown): void };
}

/** The page's one audio context, made at the first tone: a browser allows only a few, and one is enough. */
let toneContext: ToneContext | null = null;

/** The browser's audio context, or null where it has none. */
function audioContext(): ToneContext | null {
  if (toneContext !== null) return toneContext;
  const scope = window as unknown as { AudioContext?: new () => ToneContext; webkitAudioContext?: new () => ToneContext };
  const Context = scope.AudioContext ?? scope.webkitAudioContext;
  if (Context === undefined) return null;
  toneContext = new Context();
  return toneContext;
}

/** Speak a cue, when the browser has a voice; says whether it did. */
function spoken(words: string): boolean {
  const speech = window.speechSynthesis;
  // A browser with the interface and no voice installed accepts the words and says nothing. One that lists its
  // voices only once they were asked for has none the first time, and that cue is then a tone.
  if (speech === undefined || typeof SpeechSynthesisUtterance === "undefined" || speech.getVoices().length === 0) return false;
  // What is still being said is about an earlier moment of the take.
  speech.cancel();
  speech.speak(new SpeechSynthesisUtterance(words));
  return true;
}

/** Play a cue's tones one after the other, where the browser can make sound at all. */
function toned(tones: CueTone[]): void {
  const context = audioContext();
  if (context === null) return;
  let at = context.currentTime;
  for (const [hertz, seconds] of tones) {
    const oscillator = context.createOscillator();
    const gain = context.createGain();
    oscillator.frequency.value = hertz;
    // Faded in and out over a few milliseconds: a tone cut square clicks.
    gain.gain.setValueAtTime(0, at);
    gain.gain.linearRampToValueAtTime(TONE_GAIN, at + 0.01);
    gain.gain.linearRampToValueAtTime(0, at + seconds);
    oscillator.connect(gain);
    gain.connect(context.destination);
    oscillator.start(at);
    oscillator.stop(at + seconds);
    at += seconds;
  }
}

/** Make the sound for one turn of a calibration take, unless the operator switched the cues off. A browser that
 * can neither speak nor play a tone, or that refuses to, stays silent: a cue never fails the take. */
export function playCue(cue: CalibrationCue): void {
  if (!cuesEnabled()) return;
  try {
    if (!spoken(CUE_WORDS[cue])) toned(CUE_TONES[cue]);
  } catch {
    // Sound is refused before the page was interacted with, and by some browsers altogether.
  }
}

/** Forget the audio context, so a test can stand in another. */
export function resetCuesForTest(): void {
  toneContext = null;
}
