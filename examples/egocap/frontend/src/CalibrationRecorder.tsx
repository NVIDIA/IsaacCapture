// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Records a calibration take from inside a calibration tool and guides the operator while it records.
 *
 * The take is the recorder's, started and ended by the backend, which starts it exempt from the capture checks;
 * this component only asks for it and shows where it stands. While a take records it asks again a few times a
 * second, each time only after the last answer came, and draws the guide's verdict, its hints and whatever
 * figures the tool sends.
 * Opened while a take is already being recorded, it picks that take up instead of offering to start one; it
 * looks for one when it opens and again when a start is refused, and keeps looking for one the dialog knows of.
 *
 * While a take records the operator watches a board, so the page leads with the one thing to do now, draws what
 * was covered on the live picture, and holds each measure against what the guide asks of it. A take's start,
 * and its end kept or discarded, are also given a sound unless the operator switched that off.
 *
 * The live picture and the two buttons that end the take stay in view while the take records: they share a
 * column that is pinned where the dialog scrolls, the picture is drawn no taller than the window leaves room
 * for, and focus that the recorder moves never scrolls the dialog.
 *
 * The recording page's keys work here as well, for an operator whose hands are full: S, pressed twice in quick
 * succession, starts the take, W stops and keeps it, A discards it. Each key calls the handler of the button it
 * is shown beside.
 *
 * A take that was interrupted holds the recorder until it is recovered or discarded, and a start is refused
 * meanwhile. The recording page's two buttons for that take are behind the tool's dialog, so the recorder shows
 * the take with the same two buttons wherever it offers to start one (`WaitingTake`).
 *
 * The dialog around it guards its close by what the recorder tells it: that a take is being recorded, and that
 * a start is on its way, which the backend finishes whether or not the page waits for it.
 */
import { useContext, useEffect, useReducer, useRef, useState, type CSSProperties, type ReactNode } from "react";
import {
  cancelCalibrationRecording,
  fetchCalibrationCheck,
  fetchCalibrationRecording,
  jpegDataUrl,
  startCalibrationCheck,
  startCalibrationRecording,
  stopCalibrationCheck,
  stopCalibrationRecording,
} from "./calibrationApi";
import { cuesEnabled, playCue, setCuesEnabled } from "./calibrationCues";
import { subjectOfRole, type BoardSpec, type CalibrationGuide, type CalibrationRecording, type CalibrationRecordingRequest, type CameraRole, type CameraSubject, type LiveCheckRecord, type LiveCheckStatus } from "./calibrationTypes";
import { formatElapsed } from "./RecordingPanel";
import { sentence } from "./sentence";
import { SettingsHttpError } from "./settingsApi";
import { errorMessage } from "./settingsParts";
import { KeyHint, StartKeyNote, TAKE_KEYS, useTakeKeys } from "./takeKeys";
import { PendingTakesContext, WaitingTake } from "./WaitingTake";

/** The calls the recorder makes; the real routes unless a test passes fakes. */
export interface CalibrationRecorderBackend {
  /** Starts the calibration take. */
  start: (controlToken: string, request: CalibrationRecordingRequest) => Promise<CalibrationRecording>;
  /** Reads where the recording stands and its newest guidance. `have` names the live picture the recorder
   * already holds, which is then not sent again while it is the newest; it is left out while it holds none. */
  poll: (controlToken: string, signal: AbortSignal, have?: string) => Promise<CalibrationRecording>;
  /** Stops the take and keeps it. */
  stop: (controlToken: string) => Promise<CalibrationRecording>;
  /** Discards the take. */
  cancel: (controlToken: string) => Promise<CalibrationRecording>;
}

/** What a calibration tool gives the recorder it shows. */
export interface CalibrationRecorderProps {
  /** What to record; sent when the operator starts the take. */
  request: CalibrationRecordingRequest;
  /** The run's control token, sent with every call. */
  controlToken: string;
  /** How to move while recording, one instruction per entry. */
  instructions: string[];
  /** Called once with the saved take's path when the take was stopped and kept. */
  onSaved: (take: string) => void;
  /**
   * Told whether a take is being recorded, so the dialog can guard its close, and told it is not when the
   * recorder leaves the page: nothing follows the take from then on.
   */
  onRecordingChange: (recording: boolean) => void;
  /**
   * Told whether a start is on its way. Until it answers there is no take to stop or discard, yet the backend
   * finishes the start whether or not the page waits: a dialog holds its close and its way back meanwhile.
   */
  onStartingChange?: (starting: boolean) => void;
  /**
   * Whether the dialog already knows a take is being recorded, from the overview it read; taken as the recorder
   * opens. The take then counts as recording until the recorder has read it, and is asked about until it has.
   */
  takeInProgress?: boolean;
  /**
   * Whether the tool around the recorder is asking the operator something of its own, as a tool that is closed
   * over a take asks what to do with it. The take keys press nothing meanwhile: a letter must not end or start a
   * take under a question it is no answer to. The buttons stay as they are.
   */
  keysHeld?: boolean;
  /** The calls the recorder makes; the real routes unless a test passes fakes. */
  backend?: CalibrationRecorderBackend;
}

/** The backend's own routes; the recorder uses these unless a test passes fakes. */
export const REAL_CALIBRATION_RECORDER_BACKEND: CalibrationRecorderBackend = {
  start: startCalibrationRecording,
  poll: fetchCalibrationRecording,
  stop: stopCalibrationRecording,
  cancel: cancelCalibrationRecording,
};

/**
 * How long after one answer the next is asked for while a take records. The live picture is only as fresh as the
 * last answer, and the backend takes a few tens of milliseconds to look at a picture and send it, so the pause is
 * kept short: several pictures a second, never two requests at once.
 */
export const RECORDER_POLL_MS = 80;

/** How long after an answer that failed the next is asked for: a backend in trouble is not asked in a hurry. */
export const RECORDER_RETRY_MS = 350;

/** How long after one answer the live check is asked about again: about three a second. */
export const CHECK_POLL_MS = 350;

/** How many of the guide's hints are shown at once. */
export const HINTS_SHOWN = 3;

/** What the backend says of a take the operator discarded. */
const CANCELLED = "cancelled";

/** Why a take is lost when the backend takes the token and knows of no recording. */
const RECORDING_GONE = "the backend no longer has this recording";

/** Why a take is lost when the backend stops taking the token it took before, which it does only by restarting, and
 * what gets the tool working again. */
const TOKEN_REPLACED =
  "the backend was restarted, which interrupts a take, and no longer takes this control token. Close this tool and enter the new control token in the recording panel";

/** The answers that say the backend no longer has the take: 403 is what a restart answers, since it replaces the
 * token and checks the token before it looks for a recording; 404 is a backend that knows of no recording. */
const TAKE_LOST_STATUSES: readonly number[] = [403, 404];

/** Whether a failed read says the backend no longer has a take that was being recorded on it. */
function saysTakeLost(error: unknown): error is SettingsHttpError & { status: number } {
  return error instanceof SettingsHttpError && error.status !== undefined && TAKE_LOST_STATUSES.includes(error.status);
}

/** The tool a take was started from, by the entry of the tools list: a camera take is Headset calibration's or
 * Wrist camera calibration's by the camera it is of. */
type TakeTool = "glove" | CameraSubject;

/** Each of them as the operator knows it, for a take that another tool started. */
const TOOL_NAMES: Record<TakeTool, string> = { head: "headset calibration", wrist: "wrist camera calibration", glove: "controller–glove offset" };

/** Which tool a recording, or a request for one, is of. */
function takeToolOf(take: { tool: CalibrationRecording["tool"]; role?: CameraRole }): TakeTool {
  return take.tool === "glove" ? "glove" : subjectOfRole(take.role);
}

/** A request the operator made that has not answered yet, or the one that last failed. */
type Action = "start" | "stop" | "cancel";

/** Whether a take is being written in this phase. */
function isActive(phase: CalibrationRecording["phase"]): boolean {
  return phase === "recording" || phase === "stopping";
}

/** A guide detail as a number; null when it is absent or something else. */
function numberOf(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** A guide detail as an object to read fields from; null when it is absent or something else. */
function fieldsOf(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value) ? (value as Record<string, unknown>) : null;
}

/** A count against the number wanted, or the count alone when the guide does not say how many are wanted. */
function countOf(count: number, wanted: number | null): string {
  return wanted === null ? String(count) : `${count} of ${wanted}`;
}

/** A share between 0 and 1 as a whole percentage. */
function percent(share: number): string {
  return `${Math.round(share * 100)}%`;
}

/** A backend reason without its full stop, to be set inside a sentence of the page's own. */
function bare(reason: string): string {
  return reason.replace(/\.$/, "");
}

/** A number as short as it reads exactly, to the digits given: 4.5, not 4.50. */
function short(value: number, digits = 1): string {
  return String(Number(value.toFixed(digits)));
}

/** One part of a measure that is made of several, as a corner of the picture is of the reach into all four. */
interface MeasurePart {
  /** The part and where it stands. */
  words: string;
  /** Whether the guide counts the part as reached. */
  met: boolean;
}

/** One measure of the take: what it is, where it stands in words, and how far it is towards what the guide asks. */
interface Measure {
  /** What is measured, in the operator's words. */
  name: string;
  /** Where it stands, with what is asked of it when the guide says. */
  figure: string;
  /** How far it is towards what is asked, from 0 to 1 and above; null when the guide names nothing to hold it against. */
  share: number | null;
  /**
   * Whether the guide counts the figure as met. A figure that reached what is asked keeps the guide's verdict
   * while it stays a little under it, so this is the guide's word and not a comparison made here. Absent, a
   * figure is met once it stands at what is asked.
   */
  met?: boolean;
  /** The parts the figure is made of, each shown under it. */
  parts?: MeasurePart[];
}

/** Whether a measure is shown as met: by the guide's verdict where it gives one, else by standing at what is asked. */
function isMet({ share, met }: Measure): boolean {
  return met === true || (share !== null && share >= 1);
}

/** A count held against the number the guide wants; without that number, the count alone and no bar. */
function counted(name: string, count: number | null, wanted: number | null, met?: boolean): Measure | null {
  if (count === null) return null;
  return { name, figure: countOf(count, wanted), share: wanted === null || wanted <= 0 ? null : count / wanted, met };
}

/** A share held against the least the guide asks of it; the share alone, without a bar, where it asks nothing. */
function shareAtLeast(name: string, share: number | null, floor: number | null, met?: boolean): Measure | null {
  if (share === null) return null;
  if (floor === null || floor <= 0) return { name, figure: percent(share), share: null };
  return { name, figure: `${percent(share)} of at least ${percent(floor)}`, share: share / floor, met };
}

/** A figure with the least the guide asks of it, in one unit; without the floor, the figure alone. */
function atLeast(name: string, value: number | null, floor: number | null, unit: string, scale = 1, met?: boolean): Measure | null {
  if (value === null) return null;
  if (floor === null || floor <= 0) return { name, figure: `${short(value * scale)}${unit}`, share: null };
  return { name, figure: `${short(value * scale)} of at least ${short(floor * scale)}${unit}`, share: value / floor, met };
}

/** What the guide makes of the views it has counted, as the lens solve will read its own; null for a take that solves no lens. */
interface Evidence {
  /** The share of the picture the counted views reach. */
  reached: number | null;
  /** The least of it the guide asks for. */
  reachedAsked: number | null;
  /** How far the counted views differ in tilt, as a share of what the guide asks for; null where tilt is not measured. */
  tilted: number | null;
  /** The guide's verdict on both: it can stand with a figure a little under what is asked. */
  met: boolean | undefined;
}

/** The guide's evidence as the measures read it. */
function evidenceOf(guide: CalibrationGuide): Evidence | null {
  const evidence = fieldsOf(guide.evidence);
  if (evidence === null) return null;
  const asked = fieldsOf(evidence.asked);
  const tilt = numberOf(evidence.tilt_spread);
  const tiltAsked = numberOf(asked?.tilt_spread);
  return {
    reached: numberOf(evidence.corner_coverage),
    reachedAsked: numberOf(asked?.corner_coverage),
    // The figure itself has no unit an operator knows; the guide's own hint gives it as a share of what is needed.
    tilted: tilt === null || tiltAsked === null || tiltAsked <= 0 ? null : tilt / tiltAsked,
    met: evidence.enough === true ? true : undefined,
  };
}

/** The board in the take: the views counted so far, how much of the board this frame shows, and how far the counted views differ in tilt. */
function boardMeasures(guide: CalibrationGuide): Measure[] {
  const evidence = evidenceOf(guide);
  const tilted = evidence?.tilted ?? null;
  return [
    counted("Views of the board", numberOf(guide.views), numberOf(guide.views_needed)),
    counted("Corners in view now", numberOf(guide.corners), numberOf(guide.board_corners)),
    tilted === null ? null : { name: "Tilt between the counted views", figure: `${percent(tilted)} of what is needed`, share: tilted, met: evidence?.met },
  ].filter((measure) => measure !== null);
}

/** A corner of the picture as the guide names it, in words: "top_left" is "Top left". */
function cornerName(key: string): string {
  const words = key.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/**
 * How far into each corner of the picture the board was seen, against how far the guide asks; null where it asks
 * nothing of it, as under a lens model that takes a corner as reached once its area is covered.
 */
function reachMeasure(coverage: Record<string, unknown>, asked: Record<string, unknown> | null): Measure | null {
  const floors = fieldsOf(asked?.corner_reach);
  const reach = fieldsOf(coverage.corner_reach);
  const reached = fieldsOf(coverage.corners);
  if (floors === null || reach === null) return null;
  const corners = Object.keys(floors).flatMap((key) => {
    const [floor, value] = [numberOf(floors[key]), numberOf(reach[key])];
    return floor === null || floor <= 0 || value === null ? [] : [{ key, floor, value }];
  });
  if (corners.length === 0) return null;
  // One floor for every corner is said once, beside the name; floors that differ are said corner by corner.
  const uniform = corners.every(({ floor }) => floor === corners[0].floor);
  return {
    name: "Reach into each corner",
    figure: uniform ? `at least ${percent(corners[0].floor)} of the way` : "",
    // The bar is the corner that is furthest from its floor: the take waits for that one.
    share: Math.min(...corners.map(({ floor, value }) => value / floor)),
    parts: corners.map(({ key, floor, value }) => ({
      // Rounded down, as the guide's hint gives it: a corner a hair short of its floor must not read as there.
      words: `${cornerName(key)} ${Math.floor(value * 100)}%${uniform ? "" : ` of ${percent(floor)}`}`,
      // Whether a corner is reached is the guide's to say, where it does.
      met: typeof reached?.[key] === "boolean" ? reached[key] === true : value >= floor,
    })),
  };
}

/**
 * Where in the picture the board has been: covered at all, sampled by two views or more, into the corners, along
 * the edges, and how much of it the counted views reach. Each is held against what the guide asks of it; where
 * it asks nothing, as of a take that solves no lens, the figure stands alone.
 */
function pictureMeasures(coverage: Record<string, unknown>, guide: CalibrationGuide): Measure[] {
  const asked = fieldsOf(coverage.asked);
  const corners = fieldsOf(coverage.corners);
  const evidence = evidenceOf(guide);
  /** The corners reached, of those the guide asks for. */
  const cornersReached = (): Measure | null => {
    if (corners === null) return null;
    const reached = Object.values(corners).filter((seen) => seen === true).length;
    const wanted = fieldsOf(asked?.corners);
    const total = Object.keys(corners).length;
    return { name: "Corners of the picture", figure: countOf(reached, total), share: wanted === null || total === 0 ? null : reached / total };
  };
  return [
    shareAtLeast("Picture covered", numberOf(coverage.fraction), numberOf(asked?.fraction)),
    // A figure the guide's verdict does not use, so it has nothing to be held against.
    shareAtLeast("Picture sampled twice", numberOf(fieldsOf(coverage.density)?.fraction_twice), null),
    cornersReached(),
    reachMeasure(coverage, asked),
    shareAtLeast("Edges of the picture", numberOf(coverage.edge_fraction), numberOf(asked?.edge_fraction)),
    evidence === null ? null : shareAtLeast("Picture the counted views reach", evidence.reached, evidence.reachedAsked, evidence.met),
  ].filter((measure) => measure !== null);
}

/** Two numbers the guide sends as a pair, or null when it sent anything else there. */
function pairOf(value: unknown): [number, number] | null {
  return Array.isArray(value) && value.length === 2 && value.every((part) => typeof part === "number" && Number.isFinite(part)) ? [value[0], value[1]] : null;
}

/** When the headset's position was last lost and how often, as a figure; null for a take in which it never was.
 * What a loss costs is the guide's to say, in its hints. */
function lossMeasure(health: Record<string, unknown>): Measure | null {
  const ago = numberOf(health.lost_seconds_ago);
  const losses = numberOf(health.losses);
  if (ago === null) return null;
  const when = ago <= 0 ? "now" : `${Math.round(ago)} s ago`;
  const times = losses === null ? "" : losses === 1 ? "; once in this take" : `; ${losses} times in this take`;
  return { name: "Position lost", figure: `${when}${times}`, share: null };
}

/**
 * How the head has moved, each figure beside the floor the guide holds it to, how long the head tracking has
 * been sound, and when its position was last lost. The figures are measured over the tracking the position can
 * be solved from, which is its longest stretch once the position was found again in another place: they can
 * then fall back.
 */
function headMeasures(head: Record<string, unknown>): Measure[] {
  const asked = fieldsOf(head.asked);
  const health = fieldsOf(head.health);
  const turns = pairOf(head.turn_spread_deg);
  const turnsAsked = pairOf(asked?.turn_spread_deg);
  const uncertainty = numberOf(head.uncertainty_per_wander);
  const ceiling = numberOf(asked?.uncertainty_per_wander);
  // The guide's verdict on the head as a whole, which stands with a figure a little under what is asked.
  const met = head.enough === true ? true : undefined;
  /** Turning about the axis turned most about and the next, which the position needs both of. */
  const turning = (): Measure | null => {
    if (turns === null) return null;
    const figure = `${short(turns[0])}° and ${short(turns[1])}°`;
    if (turnsAsked === null || turnsAsked[0] <= 0 || turnsAsked[1] <= 0) return { name: "Turned about two axes", figure, share: null };
    return { name: "Turned about two axes", figure: `${figure} of at least ${short(turnsAsked[0])}° and ${short(turnsAsked[1])}°`, share: Math.min(turns[0] / turnsAsked[0], turns[1] / turnsAsked[1]), met };
  };
  /** The one figure that has to come down: asked for as an at-most, so its bar fills as it falls. */
  const pinned = (): Measure | null => {
    if (ceiling === null || ceiling <= 0) return null;
    // Null while the views do not pin the position down at all, which is further from enough than any number.
    if (uncertainty === null) return { name: "Position uncertainty", figure: `not pinned down yet; at most ${short(ceiling, 2)} asked`, share: 0 };
    return { name: "Position uncertainty", figure: `${short(uncertainty, 2)} of at most ${short(ceiling, 2)} times the board's wander`, share: uncertainty <= 0 ? 1 : ceiling / uncertainty, met };
  };
  const sound = numberOf(health?.sound_seconds);
  return [
    atLeast("Head moved", numberOf(head.position_spread_m), numberOf(asked?.position_spread_m), " cm", 100, met),
    atLeast("Head turned", numberOf(head.rotation_deg), numberOf(asked?.rotation_deg), "°", 1, met),
    turning(),
    pinned(),
    counted("Sound head tracking, seconds", sound === null ? null : Number(short(sound)), numberOf(health?.sound_seconds_wanted), met),
    health === null ? null : lossMeasure(health),
  ].filter((measure) => measure !== null);
}

/** What the head figures are taken over, when that is not the whole take; null while it is. */
function headBasis(health: Record<string, unknown> | null): string | null {
  const stretches = numberOf(health?.stretches);
  // Said with the figures, so one that fell back is not taken for a fault of the page.
  return stretches !== null && stretches > 1 ? `Over the longest of ${stretches} stretches of tracking` : null;
}

/**
 * How the head tracking itself is doing, with whether it is trouble; null when the guide says nothing of it, and
 * for a head pose that is not arriving, which is said with why the head's movement is not counted. What to do
 * about a lost position, and what it costs, are the guide's to say in its hints.
 */
function healthWords(health: Record<string, unknown>): { words: string; trouble: boolean } | null {
  const rate = numberOf(health.mm_per_degree);
  const floor = numberOf(health.lost_below_mm_per_degree);
  const window = numberOf(health.window_s);
  const span = window === null ? "lately" : `in the last ${short(window)} s`;
  // The figure beside what it must stay above, both the guide's: a position that is lost barely moves as the head
  // turns. Under a millimetre a tenth is too coarse to tell the figure from a floor of a quarter.
  const moving = rate === null ? "" : `, its position moving ${short(rate, rate < 1 ? 2 : 1)} mm for each degree turned${floor === null ? "" : `; under ${short(floor, 2)} mm it counts as lost`}`;
  // Taken over one head pose a picture, the figure cannot tell a lost position that still moves from a sound
  // one: said, so a figure far above its floor is not read as proof of tracking.
  const coarse = rate !== null && health.dense === false ? " That is the coarse figure, from one head pose a picture: it shows only a position that stands still." : "";
  if (health.state === "tracked") return { words: `Head tracking: tracked${moving}.${coarse}`, trouble: false };
  // Nothing can be told of a head that is not turning: a lost position and a still head read alike.
  if (health.state === "still") return { words: `Head tracking: the head turned too little ${span} to tell whether its position is followed.`, trouble: false };
  if (health.state === "lost") return { words: `Head tracking: lost${moving}.${coarse}`, trouble: true };
  return null;
}

/** What keeps the take from storing tracking while the headset itself is tracked, in words: the controller that is lost. */
function trackingGap(guide: CalibrationGuide): string {
  const controllers = fieldsOf(guide.controllers_tracked);
  const lost = ["left", "right"].filter((side) => controllers?.[side] === false);
  // The recorder alone decides what a row needs: with no controller reported lost, only the outcome can be said.
  if (lost.length === 0) return "no tracking is being recorded";
  return lost.length === 1 ? `the ${lost[0]} controller is not tracked` : "the controllers are not tracked";
}

/** Why the head figures stand still, when no head pose came with the frame; null while one does. */
function uncountedWords(head: Record<string, unknown>, guide: CalibrationGuide): string | null {
  if (head.tracking !== false) return null;
  // The backend counts head motion only while a tracking row is stored, and a lost controller stops that as
  // surely as a lost headset. The headset is named only when the backend does not say it is tracked.
  return guide.headset_tracked !== true ? "Head tracking is not arriving, so head movement is not counted." : `Head movement is not counted while ${trackingGap(guide)}.`;
}

/** One hand in the glove take: how often the camera has seen it against the times needed. */
function handMeasure(name: string, hand: Record<string, unknown>, needed: number | null): Measure | null {
  return counted(name, numberOf(hand.observations), needed);
}

/** One thing the take needs to be there, as the guide last saw it. */
interface Presence {
  /** What it says of the device, as the chip reads. */
  words: string;
  /** Whether that is what the take needs. */
  good: boolean;
}

/** Whether each device the take needs is tracked, delivering or in view; one the guide says nothing of is left out. */
function presenceOf(guide: CalibrationGuide): Presence[] {
  const controllers = fieldsOf(guide.controllers_tracked);
  const hands = fieldsOf(guide.hands);
  // Each device with what is said of it when it is there and when it is not.
  const devices: Array<[unknown, string, string]> = [
    [guide.headset_tracked ?? guide.head_tracked, "Headset tracked", "Headset not tracked"],
    [controllers?.left, "Left controller tracked", "Left controller not tracked"],
    [controllers?.right, "Right controller tracked", "Right controller not tracked"],
    [fieldsOf(hands?.left)?.glove_present, "Left glove delivering", "Left glove not delivering"],
    [fieldsOf(hands?.right)?.glove_present, "Right glove delivering", "Right glove not delivering"],
    [fieldsOf(hands?.left)?.in_view, "Left hand in view", "Left hand out of view"],
    [fieldsOf(hands?.right)?.in_view, "Right hand in view", "Right hand out of view"],
  ];
  return devices.flatMap(([state, there, gone]) => (typeof state === "boolean" ? [{ words: state ? there : gone, good: state }] : []));
}

/** A group of measures under its heading: each a name, a figure and a bar that fills towards what is asked.
 * `basis` says what the group's figures are taken over, when that needs saying. */
function Measures({ title, measures, basis = null }: { title: string; measures: Measure[]; basis?: string | null }) {
  if (measures.length === 0) return null;
  return (
    <section className="calib-measures" aria-label={title}>
      <h4>{title}</h4>
      {basis !== null && <p className="calib-measures-basis">{basis}</p>}
      <ul>
        {measures.map((measure) => (
          <li key={measure.name} className={`calib-measure${isMet(measure) ? " calib-measure--met" : ""}`}>
            <span className="calib-measure-name">{measure.name}</span>
            <span className="calib-measure-figure">{measure.figure}</span>
            {measure.parts !== undefined && (
              <ul className="calib-measure-parts">
                {measure.parts.map(({ words, met }) => (
                  <li key={words} className={met ? "calib-measure-part calib-measure-part--met" : "calib-measure-part"}>
                    {words}
                  </li>
                ))}
              </ul>
            )}
            {/* A bar only where the guide names what the figure is held against. It may go down: the head figures
                are taken over the tracking the position can be solved from, which is only its longest stretch
                once the position was found again in another place. */}
            {measure.share !== null && <progress className="calib-measure-bar" aria-label={measure.name} max={1} value={Math.max(0, Math.min(1, measure.share))} />}
          </li>
        ))}
      </ul>
    </section>
  );
}

/** How often each part of the picture was sampled, laid over the live picture in the guide's own cells. */
function Density({ density }: { density: Record<string, unknown> }) {
  const rows = Array.isArray(density.counts) && density.counts.every((row) => Array.isArray(row)) ? (density.counts as unknown[][]) : [];
  const columns = rows.reduce((widest, row) => Math.max(widest, row.length), 0);
  if (columns === 0) return null;
  return (
    // A picture of the figures beside it; the measures say the same in words.
    <div className="calib-density" aria-hidden="true" style={{ gridTemplateColumns: `repeat(${columns}, 1fr)`, gridTemplateRows: `repeat(${rows.length}, 1fr)` }}>
      {rows.flatMap((row, y) =>
        row.map((count, x) => {
          const views = numberOf(count) ?? 0;
          // The guide's percentage counts an area once two views sampled it; one passing view is not that.
          return (
            <span key={`${y}:${x}`} className={`calib-density-cell calib-density-cell--${views >= 2 ? "twice" : views === 1 ? "once" : "none"}`}>
              {views}
            </span>
          );
        }),
      )}
    </div>
  );
}

/** The one thing to do now, with how urgent it is: the guide's verdict, else its first hint. */
function leadOf(guide: CalibrationGuide): { words: string; tone: "ready" | "stop" | "go" | "warning"; fromHints: boolean } {
  if (!guide.available) {
    // The take does not need the guide: only the live advice is missing.
    const reason = bare(guide.unavailable_reason ?? "the backend has no live picture of this camera");
    return { words: `No live guidance: ${reason}. The take is still being recorded: follow the instructions, then stop and keep it.`, tone: "warning", fromHints: false };
  }
  if (guide.ready) return { words: "Ready: enough has been captured. Stop and keep the take.", tone: "ready", fromHints: false };
  if (guide.hints.length === 0) return { words: "Not ready yet: keep going.", tone: "go", fromHints: false };
  const health = fieldsOf(fieldsOf(guide.head)?.health);
  // The backend lists what stops the take from counting first: a device that is not tracked, a lost position.
  const stopped = guide.tracking_recorded === false || health?.state === "lost" || health?.state === "no_pose";
  return { words: guide.hints[0], tone: stopped ? "stop" : "go", fromHints: true };
}

/** The picture's width over its height, for the box it is drawn in; null when the backend sent no size that is one. */
function aspectOf(preview: CalibrationRecording["preview"]): number | null {
  const [width, height] = [numberOf(preview?.width), numberOf(preview?.height)];
  return width !== null && height !== null && width > 0 && height > 0 ? width / height : null;
}

/**
 * The take as it records: the one thing to do now, the live picture with what was covered, and each measure
 * against what is asked. `actions` are the buttons that end the take; they are drawn under the picture, in the
 * column that stays in view, so that neither is at the end of a scroll.
 */
function LiveTake({ recording, state, pollFailure, actions }: { recording: CalibrationRecording; state: string; pollFailure: string | null; actions: ReactNode }) {
  const { guide } = recording;
  const jpeg = typeof recording.preview?.jpeg === "string" ? recording.preview.jpeg : null;
  // The box takes the picture's own shape before the picture has loaded, so nothing under it moves when it does.
  const aspect = aspectOf(recording.preview);
  const shape = aspect === null ? undefined : ({ "--calib-aspect": String(aspect) } as CSSProperties);
  const camera = typeof recording.camera === "string" ? recording.camera : null;
  const lead = leadOf(guide);
  // The lead is the first hint; someone holding a camera can act on a few more at most.
  const after = lead.fromHints ? guide.hints.slice(1, HINTS_SHOWN) : guide.hints.slice(0, HINTS_SHOWN);
  const afterTitle = lead.fromHints ? "After that" : "What to do next";
  const coverage = fieldsOf(guide.coverage);
  const density = fieldsOf(coverage?.density);
  const head = fieldsOf(guide.head);
  const health = fieldsOf(head?.health);
  const hands = fieldsOf(guide.hands);
  const needed = numberOf(guide.needed);
  const handMeasures = (
    [
      ["Left hand seen", "left"],
      ["Right hand seen", "right"],
    ] as const
  )
    .map(([name, side]) => {
      const hand = fieldsOf(hands?.[side]);
      return hand === null ? null : handMeasure(name, hand, needed);
    })
    .filter((measure) => measure !== null);
  const said = health === null ? null : healthWords(health);
  const uncounted = head === null ? null : uncountedWords(head, guide);
  const devices = presenceOf(guide);
  return (
    <div className="calib-live">
      <p role="status" className={`calib-lead calib-lead--${lead.tone}`}>
        {lead.words}
      </p>
      <div className="calib-live-columns">
        {/* Pinned while the dialog scrolls: the picture the operator steers by, and the buttons that end the take. */}
        <div className="calib-stage">
          <figure className="calib-preview">
            {/* The picture's own box, so that what is laid over it covers the picture and not its caption. */}
            <div className="calib-picture" style={shape}>
              {jpeg === null ? <div className="camera-placeholder">No live picture</div> : <img src={jpegDataUrl(jpeg)} alt={`Live picture${camera === null ? "" : ` from ${camera}`}, with what the guide found drawn on it`} />}
              {jpeg !== null && density !== null && <Density density={density} />}
              <p className="calib-clock">
                <span className="calib-rec-dot" aria-hidden="true" />
                {state} · <span role="timer">{formatElapsed(recording.elapsed_s * 1000)}</span>
              </p>
            </div>
            {jpeg !== null && density !== null && <figcaption>Each area of the picture shows how many views of the board sampled it.</figcaption>}
          </figure>
          {actions}
        </div>
        {/* While nothing counts the bars step back: they would otherwise read as progress being made. */}
        <div className={`calib-guide${lead.tone === "stop" ? " calib-guide--held" : ""}`}>
          <Measures title="Board" measures={boardMeasures(guide)} />
          {coverage !== null && <Measures title="Picture" measures={pictureMeasures(coverage, guide)} />}
          {head !== null && <Measures title="Head" measures={headMeasures(head)} basis={headBasis(health)} />}
          <Measures title="Hands" measures={handMeasures} />
          {said !== null && <p className={`settings-note calib-health${said.trouble ? " tone-critical" : ""}`}>{said.words}</p>}
          {uncounted !== null && <p className="settings-note tone-warning calib-health">{uncounted}</p>}
          {devices.length > 0 && (
            <ul className="calib-devices" aria-label="Devices">
              {devices.map(({ words, good }) => (
                <li key={words} className={`calib-device${good ? "" : " calib-device--lost"}`}>
                  {words}
                </li>
              ))}
            </ul>
          )}
          {after.length > 0 && (
            <div className="calib-after">
              <h4>{afterTitle}</h4>
              <ol className="calib-hints" aria-label={afterTitle}>
                {after.map((hint, index) => (
                  <li key={`${index}:${hint}`}>{hint}</li>
                ))}
              </ol>
            </div>
          )}
          {pollFailure !== null && <p className="settings-note tone-warning">The guidance is not updating: {pollFailure}</p>}
        </div>
      </div>
    </div>
  );
}

/** Start a calibration take, guide the operator while it records, and end it kept or discarded. */
export function CalibrationRecorder({
  request,
  controlToken,
  instructions,
  onSaved,
  onRecordingChange,
  onStartingChange,
  takeInProgress = false,
  keysHeld = false,
  backend = REAL_CALIBRATION_RECORDER_BACKEND,
}: CalibrationRecorderProps) {
  // The recording as the backend last described it; null until a take is started here or found in progress.
  const [recording, setRecording] = useState<CalibrationRecording | null>(null);
  const [pending, setPending] = useState<Action | null>(null);
  const [failure, setFailure] = useState<{ action: Action; message: string } | null>(null);
  const [pollFailure, setPollFailure] = useState<string | null>(null);
  // Whether the dialog said a take is being recorded and no look has read it yet: until one has, that take can
  // be neither shown nor ruled out. The ref is for the look, whose answer outlives the render it was sent in.
  const [unread, setUnread] = useState(takeInProgress);
  const owed = useRef(takeInProgress);
  // Why the last look for that take failed; it is looked for until the backend answers.
  const [lookFailure, setLookFailure] = useState<string | null>(null);
  // Bumped to look once more for a take in progress: after a refused start, and after a failed look for a take
  // the dialog knows of.
  const [lookups, lookAgain] = useReducer((n: number) => n + 1, 0);
  // The look on its way, so that a start which answers first can call it off: from then on the take is polled.
  const look = useRef<AbortController | null>(null);
  // Counts the replies to start, stop and discard. A poll sent before one of them answers with an older picture
  // of the recording than that reply, so its answer is dropped.
  const replies = useRef(0);
  // Whether the backend's newest word is that a take is being written. The poll loop goes by this, not by what
  // is rendered: a reply that ends the take must end the polling before the page next renders.
  const writing = useRef(false);
  // What the dialog was last told, so it hears of each change once.
  const told = useRef({ recording: false, starting: false, saved: false });
  // The dialog's newest listeners, for the word it is given as the recorder leaves.
  const listeners = useRef({ onRecordingChange, onStartingChange });
  const section = useRef<HTMLElement>(null);
  // Whether keyboard focus was last seen on one of the recorder's own buttons.
  const focusHeld = useRef(false);
  // Whether a take's turns are given a sound; the choice is kept in the browser, and held here while on screen.
  const [cues, setCues] = useState(cuesEnabled);
  // The phase the last cue was judged from, so each ending is said once however it was reached.
  const cuedPhase = useRef<CalibrationRecording["phase"] | null>(null);
  const active = recording !== null && isActive(recording.phase);
  // A take another tool started is shown and can be ended here, but it is not this tool's to solve.
  const foreign = recording !== null && takeToolOf(recording) !== takeToolOf(request);
  const { poll } = backend;
  // The live picture last sent whole, by the name the backend gave it: a read names it, and an answer that
  // names it back without sending it again is given it from here.
  const picture = useRef<{ seq: string; jpeg: string } | null>(null);
  /** Take the backend's newest description of the recording. */
  const accept = (next: CalibrationRecording) => {
    writing.current = isActive(next.phase);
    const { preview } = next;
    if (preview !== null && typeof preview.seq === "string") {
      if (typeof preview.jpeg === "string") picture.current = { seq: preview.seq, jpeg: preview.jpeg };
      // Named and not sent: the picture is the one already held, so it is shown on.
      else if (picture.current?.seq === preview.seq) return setRecording({ ...next, preview: { ...preview, jpeg: picture.current.jpeg } });
    }
    setRecording(next);
  };

  useEffect(() => {
    const controller = new AbortController();
    look.current = controller;
    const sentAfter = replies.current;
    let retry: ReturnType<typeof setTimeout> | undefined;
    /** The backend has said whether a take is being recorded, so the dialog's earlier word no longer stands in for it. */
    const answered = () => {
      owed.current = false;
      setUnread(false);
      setLookFailure(null);
    };
    poll(controlToken, controller.signal).then(
      (answer) => {
        // A start that answered meanwhile describes the take better than this look does.
        if (controller.signal.aborted || replies.current !== sentAfter || writing.current) return;
        answered();
        // Only a take in progress is of interest: an earlier take's outcome is not this one's.
        if (!isActive(answer.phase)) return;
        // A take found being recorded is another than any this recorder handed on.
        told.current.saved = false;
        accept(answer);
      },
      (error: unknown) => {
        if (controller.signal.aborted) return;
        // With no take known there is nothing to lose sight of: starting one says what stands in the way. A
        // backend that no longer has the take leaves nothing to follow either.
        if (!owed.current || saysTakeLost(error)) return answered();
        // The dialog knows of a take that could not be read. It stays counted as recording, and is looked for
        // again, so the tool is not closed over it for want of one answer.
        setLookFailure(errorMessage(error));
        retry = setTimeout(lookAgain, RECORDER_RETRY_MS);
      },
    );
    return () => {
      controller.abort();
      clearTimeout(retry);
    };
  }, [lookups, controlToken, poll]);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    /** Ask where the take stands and, while it is being written, again an interval after the answer. */
    const read = () => {
      const sentAfter = replies.current;
      /** The next poll is set only once this one has answered, so two are never in flight. */
      const again = (after = RECORDER_POLL_MS) => {
        if (writing.current) timer = setTimeout(read, after);
      };
      // The picture already held is named, so that it is not sent again while it is the newest.
      const held = picture.current;
      (held === null ? poll(controlToken, controller.signal) : poll(controlToken, controller.signal, held.seq)).then(
        (answer) => {
          if (controller.signal.aborted) return;
          if (replies.current !== sentAfter) return again();
          setPollFailure(null);
          accept(answer);
          again();
        },
        (error: unknown) => {
          if (controller.signal.aborted) return;
          if (replies.current !== sentAfter) return again();
          // The take did not survive whatever made the backend lose it, a restart above all. It is no longer
          // followed, which also frees the dialog to close.
          if (saysTakeLost(error)) {
            const problem = error.status === 404 ? RECORDING_GONE : TOKEN_REPLACED;
            writing.current = false;
            setRecording((current) => (current === null ? null : { ...current, phase: "failed", problem }));
            return;
          }
          setPollFailure(errorMessage(error));
          again(RECORDER_RETRY_MS);
        },
      );
    };
    read();
    // Only the take ending, or leaving, abandons a poll; the timer never does.
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [active, controlToken, poll]);

  // A take the dialog knows of counts as being recorded until a look has read it.
  const held = active || unread;
  useEffect(() => {
    if (told.current.recording === held) return;
    told.current.recording = held;
    onRecordingChange(held);
  }, [held, onRecordingChange]);
  // A start on its way is told apart from a take: it cannot be ended yet, and may still be refused.
  const starting = pending === "start";
  useEffect(() => {
    if (told.current.starting === starting) return;
    told.current.starting = starting;
    onStartingChange?.(starting);
  }, [starting, onStartingChange]);

  useEffect(() => {
    listeners.current = { onRecordingChange, onStartingChange };
  });
  useEffect(
    () => () => {
      // Nothing follows the take once the recorder is gone. A dialog left holding its close for it could not be
      // closed at all: the recorder was what ended the take.
      if (told.current.recording) listeners.current.onRecordingChange(false);
      if (told.current.starting) listeners.current.onStartingChange?.(false);
      told.current.recording = false;
      told.current.starting = false;
    },
    [],
  );

  const phase = recording?.phase ?? null;
  const discarded = recording?.problem === CANCELLED;
  useEffect(() => {
    const before = cuedPhase.current;
    cuedPhase.current = phase;
    // Only a take seen being written here has an ending worth saying: one found already ended is an older take's.
    if (before === null || !isActive(before) || phase === null || isActive(phase)) return;
    if (phase === "saved") playCue("kept");
    // A take the recorder rejected is neither: its reason is on the page, and no cue claims it was discarded.
    else if (discarded) playCue("discarded");
  }, [phase, discarded]);

  const savedTake = recording !== null && !foreign && recording.phase === "saved" && typeof recording.take === "string" ? recording.take : null;
  useEffect(() => {
    // The saved state is rendered more than once; the dialog starts its next step from this call.
    if (savedTake === null || told.current.saved) return;
    told.current.saved = true;
    onSaved(savedTake);
  }, [savedTake, onSaved]);

  // A take that ended under another tool leaves this one where it began.
  const shown = foreign && !active ? null : recording;
  // Which buttons are offered: to end the take, none while a take the dialog knows of is still to be read or once
  // the take is handed on, to start, or to record again.
  const stage = active ? "recording" : unread ? "looking" : savedTake !== null ? "saved" : shown === null ? "before" : "ended";
  useEffect(() => {
    // The button that was pressed went with the stage it belonged to, and keyboard focus with it. It goes to the
    // stage's first button, so a take started from the keyboard can be stopped from the keyboard. Without
    // scrolling: the browser would otherwise bring that button into view and take the live picture out of it.
    if (focusHeld.current && document.activeElement === document.body) section.current?.querySelector("button")?.focus({ preventScroll: true });
  }, [stage]);

  // The page's takes that wait, and whether the question before one is discarded is open over the tool.
  const pendingTakes = useContext(PendingTakesContext);
  const [questionOpen, setQuestionOpen] = useState(false);
  // Whether a Recover or a Discard of that take, sent from here, is on its way: no take is started meanwhile.
  const [resolving, setResolving] = useState(false);

  /** Start a take; a refusal leaves the button and shows the backend's reason. */
  const start = () => {
    if (pending !== null || resolving) return;
    setPending("start");
    setFailure(null);
    backend
      .start(controlToken, request)
      .then(
        (reply) => {
          replies.current += 1;
          look.current?.abort();
          // The take just started is another than any this recorder handed on.
          told.current.saved = false;
          setPollFailure(null);
          accept(reply);
          // Said for a take started here, not for one found being recorded: that one began unheard.
          if (isActive(reply.phase)) playCue("started");
        },
        (error: unknown) => {
          setFailure({ action: "start", message: errorMessage(error) });
          // The refusal may be for a calibration take already being recorded, which is shown instead if so.
          lookAgain();
        },
      )
      .finally(() => setPending(null));
  };

  /** End the take, kept or discarded; a refusal leaves it recording and shows the backend's reason. */
  const end = (action: "stop" | "cancel") => {
    // A take already being finalised has nothing left to stop or discard.
    if (pending !== null || recording?.phase === "stopping") return;
    setPending(action);
    setFailure(null);
    backend[action](controlToken)
      .then(
        (reply) => {
          replies.current += 1;
          accept(reply);
        },
        (error: unknown) => setFailure({ action, message: errorMessage(error) }),
      )
      .finally(() => setPending(null));
  };

  // Each key is its button's: offered only in the stage that shows the button, and guarded by the same handler.
  // None while a question is open, the one before a waiting take is discarded or one of the tool's own: the keys
  // are not its answers.
  const startOffered = stage === "before" || stage === "ended";
  const keysFree = !questionOpen && !keysHeld;
  // S is offered only while Start could be pressed, so a start that is under way forgets a first press of it.
  const { startWaits } = useTakeKeys(section, {
    [TAKE_KEYS.start]: startOffered && keysFree && !resolving && pending === null ? start : null,
    [TAKE_KEYS.stop]: active && keysFree ? () => end("stop") : null,
    [TAKE_KEYS.discard]: active && keysFree ? () => end("cancel") : null,
  });

  const ending = pending === "stop" || pending === "cancel" || recording?.phase === "stopping";
  // The backend reports one phase for a take being ended, kept or discarded alike, so only an end asked for
  // here is named for what it is.
  const clock = pending === "stop" ? "Stopping" : pending === "cancel" ? "Discarding" : recording?.phase === "stopping" ? "Ending" : "Recording";
  const startFailure = failure?.action === "start" ? failure.message : null;
  return (
    <section
      ref={section}
      className="calib-recorder"
      aria-label="Calibration recording"
      onFocus={() => {
        focusHeld.current = true;
      }}
      onBlur={(event) => {
        // Focus that moved to a control elsewhere is the operator's choice; focus that fell nowhere is not.
        if (event.relatedTarget instanceof Node && !event.currentTarget.contains(event.relatedTarget)) focusHeld.current = false;
      }}
    >
      {/* While the guide leads, its one instruction is what to read; the list is for before the take, and for a
          take the guide cannot see. */}
      {instructions.length > 0 && !(active && shown !== null && shown.guide.available) && (
        <ul className="calib-instructions" aria-label="How to record">
          {instructions.map((line, index) => (
            <li key={`${index}:${line}`}>{line}</li>
          ))}
        </ul>
      )}
      {shown !== null && active && (
        <>
          {foreign && <p className="settings-note tone-warning">This take was started from the {TOOL_NAMES[takeToolOf(shown)]} tool. Stop or discard it before recording here.</p>}
          <LiveTake
            recording={shown}
            state={clock}
            pollFailure={pollFailure}
            actions={
              <div className="settings-actions">
                {/* Marked busy, not disabled, while a request is on its way: a disabled button gives up keyboard focus. */}
                <button type="button" className="settings-primary" aria-busy={pending === "stop"} aria-disabled={ending} aria-keyshortcuts={TAKE_KEYS.stop} onClick={() => end("stop")}>
                  {pending === "stop" ? "Stopping…" : "Stop and keep"}
                </button>
                <KeyHint k={TAKE_KEYS.stop} />
                <button type="button" className="settings-danger" aria-busy={pending === "cancel"} aria-disabled={ending} aria-keyshortcuts={TAKE_KEYS.discard} onClick={() => end("cancel")}>
                  {pending === "cancel" ? "Discarding…" : "Discard"}
                </button>
                <KeyHint k={TAKE_KEYS.discard} />
                {failure !== null && failure.action !== "start" && (
                  <span className="settings-note tone-warning" role="alert">
                    {failure.action === "stop" ? "Not stopped" : "Not discarded"}: {failure.message}
                  </span>
                )}
              </div>
            }
          />
        </>
      )}
      {stage === "looking" &&
        // Offering to start a take here would deny the one the dialog knows of.
        (lookFailure === null ? (
          <p className="settings-note" role="status">
            Reading the take that is being recorded…
          </p>
        ) : (
          <p className="settings-note tone-warning" role="alert">
            A take is being recorded, but where it stands could not be read: {lookFailure}. Asking again.
          </p>
        ))}
      {shown !== null && shown.phase === "saved" && savedTake !== null && (
        <p className="settings-note tone-positive" role="status">
          Take saved: {savedTake}
        </p>
      )}
      {shown !== null && !active && savedTake === null && (
        <p className="settings-note tone-warning" role="alert">
          {shown.phase === "saved"
            ? "The take was kept, but the backend did not say where."
            : shown.problem === CANCELLED
              ? "The take was discarded."
              : `The take was not kept: ${shown.problem ?? "the recorder gave no reason"}`}
        </p>
      )}
      {/* Wherever a take could be started: the take that would have the start refused, with the way to clear it. */}
      {startOffered && pendingTakes !== null && <WaitingTake controls={pendingTakes} onQuestionChange={setQuestionOpen} onCommandChange={setResolving} />}
      {startOffered && (
        <div className="settings-actions">
          {/* Held too while the take that waits is being recovered or discarded from here: the recorder is busy with it. */}
          <button type="button" className="settings-primary" aria-busy={starting} aria-disabled={starting || resolving} aria-keyshortcuts={TAKE_KEYS.start} onClick={start}>
            {starting ? "Starting…" : shown === null ? "Start recording" : "Record again"}
          </button>
          <KeyHint k={TAKE_KEYS.start} />
          <StartKeyNote to="to start" waits={startWaits} />
          {startFailure !== null && (
            <span className="settings-note tone-warning" role="alert">
              Not started: {startFailure}
            </span>
          )}
        </div>
      )}
      <label className="settings-check calib-cues">
        <input
          type="checkbox"
          checked={cues}
          onChange={(event) => {
            setCues(event.target.checked);
            setCuesEnabled(event.target.checked);
          }}
        />
        Make a sound when a take starts, is kept or is discarded
      </label>
    </section>
  );
}

/** The calls the live check makes; the real routes unless a test passes fakes. */
export interface CalibrationCheckBackend {
  /** Starts a check against the board described; nothing is recorded. */
  start: (controlToken: string, request: { board: BoardSpec }) => Promise<LiveCheckStatus>;
  /** Reads where the check stands, after a look at the newest live picture. */
  poll: (controlToken: string, signal: AbortSignal) => Promise<LiveCheckStatus>;
  /** Ends the check. */
  stop: (controlToken: string) => Promise<LiveCheckStatus>;
}

/** The backend's own routes; the check uses these unless a test passes fakes. */
export const REAL_CALIBRATION_CHECK_BACKEND: CalibrationCheckBackend = { start: startCalibrationCheck, poll: fetchCalibrationCheck, stop: stopCalibrationCheck };

/** What a calibration tool gives the live check it shows. */
export interface CalibrationCheckProps {
  /** The board in view, as the tool's form describes it; null while the form describes none that could exist. */
  board: BoardSpec | null;
  /** The run's control token, sent with every call. */
  controlToken: string;
  /** Why the check cannot be started at all, in the tool's words; null when it can. */
  unavailable?: string | null;
  /** Whether the camera reaches the backend through the LiveKit video room, which the check then joins while it runs. */
  videoRoom?: boolean;
  /** The calls the check makes; the real routes unless a test passes fakes. */
  backend?: CalibrationCheckBackend;
}

/** What the backend answers a read with when no check runs and none ended without being stopped. */
const NO_CHECK_RUNNING = "no check is running";
/** Said before a check of a camera that arrives over the video room is started, so that joining the room is no surprise. */
export const CHECK_JOINS_ROOM =
  "This camera reaches the backend through the video room. While the check runs, the backend joins the room to see it, as it does for a take, and leaves when the check ends. A take that starts ends the check.";

/** What a verdict rests on, said after it. */
const VERDICT_BASIS = "Graded on how far the board appears to move, the camera place and lag that implies, and how well the board's poses fit, each against a solve's own limit.";
/** Each verdict in the operator's words, as the solve's result page names its grades. */
const VERDICT_WORDS: Record<string, string> = { excellent: "Excellent", acceptable: "Acceptable", bad: "Needs repeating" };

/** What the check says first: why it cannot judge, what to do now, or that it has seen enough. */
function checkLead(status: LiveCheckStatus): { words: string; tone: "ready" | "stop" | "go" | "warning" } {
  const found = status.check ?? null;
  if (status.available === false) return { words: `Nothing to judge: ${bare(status.unavailable_reason ?? "the backend has no live picture of this camera")}.`, tone: "warning" };
  // On its way into the video room: the backend says what it is waiting for there.
  if (typeof status.waiting === "string") return { words: status.waiting, tone: "go" };
  if (found === null) return { words: "Waiting for the first picture.", tone: "go" };
  if (!found.judged) return { words: found.cannot_judge ?? "This picture cannot be judged.", tone: "stop" };
  // Enough seen is good news only of the looking: a verdict that the calibration is off is not shown as one.
  const done = found.verdict === "bad" ? "warning" : "ready";
  return { words: found.hints[0] ?? "Keep the board in view.", tone: found.enough ? done : "go" };
}

/** A figure held under two limits, as a measure with the limits under it: met while it is under the first. */
function underLimit(name: string, value: number | null, limits: [number, number] | undefined, unit: string, scale = 1): Measure | null {
  if (value === null || limits === undefined) return null;
  const [excellent, worst] = limits;
  // The limits are not states of their own: the figure beside them says on which side of each it stands.
  const parts = [
    { words: `Excellent under ${short(excellent * scale, 2)} ${unit}`, met: false },
    { words: `Needs repeating over ${short(worst * scale, 2)} ${unit}`, met: false },
  ];
  return { name, figure: `${short(value * scale, 2)} ${unit}`, share: null, met: value < excellent, parts };
}

/** The check's figures: what was seen so far against what a verdict takes, and each graded figure against the grade's limits. */
function checkMeasures(found: LiveCheckRecord): Measure[] {
  const error = (name: string, value: number | null): Measure | null => (value === null ? null : { name, figure: `${short(value, 2)} px`, share: null });
  return [
    found.phase === "fixing" ? counted("Views to fix where the board stands", found.fixing.views, found.fixing.views_needed) : null,
    error("This picture", found.error_px),
    error("Over the check", found.rms_px),
    error("Largest", found.worst_px),
    found.phase === "checking" ? counted("Views with the head moved", found.views, found.views_needed) : null,
    found.phase === "checking" ? atLeast("Head turned", found.head_turn_deg, found.head_turn_needed_deg, "°") : null,
    underLimit("Board appears to move", found.board_wander_m, found.limits?.board_wander_m, "mm", 1000),
    underLimit("Board pose fits the picture to", found.pose_fit_px, found.limits?.pose_fit_px, "px"),
    // What the board's wander implies of the files, once the views can tell: shown by how far each is off.
    underLimit("Camera appears to sit off by", found.camera_offset_m ?? null, found.limits?.camera_offset_m, "mm", 1000),
    underLimit("Camera lag appears off by", typeof found.camera_lag_off_s === "number" ? Math.abs(found.camera_lag_off_s) : null, found.limits?.camera_lag_off_s, "ms", 1000),
  ].filter((measure): measure is Measure => measure !== null);
}

/**
 * A live check of the installed head-camera calibration, with no solve and nothing recorded: started and stopped
 * here, and followed a few times a second while it runs, each time only after the last answer came. The board
 * stands still and the operator moves their head; the picture shows each corner seen and where the head pose
 * says it should be, and the figures say how far apart the two are.
 */
export function CalibrationCheck({ board, controlToken, unavailable = null, videoRoom = false, backend = REAL_CALIBRATION_CHECK_BACKEND }: CalibrationCheckProps) {
  const [status, setStatus] = useState<LiveCheckStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  // What became of a check the backend ended without this page stopping it, in the backend's words.
  const [ended, setEnded] = useState<string | null>(null);
  const checking = status !== null && status.phase === "checking";
  const { poll, stop } = backend;

  useEffect(() => {
    if (!checking) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    /** Ask where the check stands and, while it runs, again an interval after the answer. */
    const read = () => {
      poll(controlToken, controller.signal).then(
        (answer) => {
          if (controller.signal.aborted) return;
          setFailure(null);
          setStatus(answer);
          timer = setTimeout(read, CHECK_POLL_MS);
        },
        (error: unknown) => {
          if (controller.signal.aborted) return;
          // The backend no longer has the check: there is nothing left to follow. It says so when it ended the
          // check itself, for a take that started or for a page that stopped asking; otherwise it was restarted.
          if (saysTakeLost(error)) {
            setStatus(null);
            if (error.status === 404 && error.message !== NO_CHECK_RUNNING) setEnded(error.message);
            else setFailure("the backend no longer has this check. Start it again");
            return;
          }
          setFailure(errorMessage(error));
          timer = setTimeout(read, CHECK_POLL_MS);
        },
      );
    };
    timer = setTimeout(read, CHECK_POLL_MS);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [checking, controlToken, poll]);

  // A check left running when the tool moves on is ended: nothing reads it any more. It wrote nothing.
  const running = useRef(false);
  running.current = checking;
  useEffect(
    () => () => {
      if (running.current) void stop(controlToken).catch(() => undefined);
    },
    [stop, controlToken],
  );

  /** Start the check, or stop it: one button, so keyboard focus stays where it was. */
  const toggle = () => {
    if (busy) return;
    if (!checking && (board === null || unavailable !== null)) return;
    setBusy(true);
    setFailure(null);
    setEnded(null);
    // The answer to a stop is kept too: it says once more what the check read and that it wrote nothing.
    const asked = checking ? backend.stop(controlToken) : backend.start(controlToken, { board: board as BoardSpec });
    asked.then(setStatus, (error: unknown) => setFailure(errorMessage(error))).finally(() => setBusy(false));
  };

  const found = status?.check ?? null;
  const lead = status === null ? null : checkLead(status);
  const jpeg = typeof status?.preview?.jpeg === "string" ? status.preview.jpeg : null;
  const held = !checking && (board === null || unavailable !== null);
  const verdict = found?.verdict ?? null;
  return (
    <div className="calib-recorder calib-check">
      <p className="settings-note">
        {status?.note ?? "Checks the installed head camera calibration against the live picture, without solving or recording anything. Fix the board where it cannot move, keep it in view, and move your head."}
      </p>
      {/* Said while no check runs: once one does, the backend's own note above says that it is in the room. */}
      {videoRoom && !checking && <p className="settings-note">{CHECK_JOINS_ROOM}</p>}
      <div className="settings-actions">
        {/* Held, never disabled, so the button keeps keyboard focus through the start and the stop. */}
        <button type="button" className={checking ? "settings-quiet" : "settings-primary"} aria-disabled={held || busy} aria-busy={busy} onClick={() => !held && toggle()}>
          {checking ? "Stop check" : "Start check"}
        </button>
        {held && <span className="settings-note tone-warning">{unavailable ?? "Describe the board as printed first."}</span>}
        {failure !== null && (
          <span className="settings-note tone-warning" role="alert">
            {checking ? "The check is not updating" : "Not started"}: {failure}
          </span>
        )}
        {ended !== null && (
          <span className="settings-note tone-warning" role="alert">
            {sentence(ended)}.
          </span>
        )}
      </div>
      {checking && lead !== null && (
        <div className="calib-live">
          <p role="status" className={`calib-lead calib-lead--${lead.tone}`}>
            {lead.words}
          </p>
          <div className="calib-live-columns">
            <figure className="calib-preview">
              <div className="calib-picture">
                {jpeg === null ? <div className="camera-placeholder">No live picture</div> : <img src={jpegDataUrl(jpeg)} alt="Live picture, with the board's corners as seen and as predicted from the head pose" />}
              </div>
              {/* A picture that is not judged has nothing drawn on it to explain. */}
              {jpeg !== null && status?.available !== false && <figcaption>Dots are the corners seen. Rings are where the head pose and the installed calibration say they should be.</figcaption>}
            </figure>
            <div className="calib-guide">
              {found !== null && <Measures title="Error of the prediction" measures={checkMeasures(found)} />}
              {found !== null && (
                <p className="calib-verdict">
                  {/* Why there is none yet is the backend's sentence when it has one: it knows what the views lack. */}
                  {verdict === null ? (found.no_verdict ?? "No verdict yet: it takes views from a head that has moved.") : `Verdict: ${VERDICT_WORDS[verdict] ?? verdict}. ${VERDICT_BASIS}`}
                </p>
              )}
              {found !== null &&
                (found.notes ?? []).map((note) => (
                  <p key={note} className="settings-note">
                    {note}
                  </p>
                ))}
              {found !== null && found.restarts > 0 && <p className="settings-note tone-warning">The check started over {found.restarts === 1 ? "once" : `${found.restarts} times`}: the headset lost or changed its position.</p>}
              {status?.corrected === true && <p className="settings-note">This camera's video is corrected in this run, so the corrected camera's matrix is used.</p>}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
