// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The labelling surface of the controller–glove offset tool: one sampled frame at a time with both hands drawn
 * over it as the session's current offsets project them, the clicks that say where each fingertip really is,
 * and the fit, reset and install those clicks lead to.
 *
 * The click list belongs to the dialog, which hands it in and is told of every change: the backend keeps no
 * clicks, so the list has to outlive this component's own state. The requests that change the session (a fit, a
 * reset, an install) are made here so that only one of them is ever on its way.
 *
 * The picture is an image with an SVG laid over it whose view box is the image, so every overlay coordinate is
 * in image pixels whatever size the picture is shown at. The two share a box that `glovePictureView` places in
 * the room the picture has: fitted whole, or magnified and moved, with the marks drawn over it kept the same
 * size on screen.
 *
 * Which fingertip is placed next never depends on hitting a mark in the picture: before a hand is fitted its
 * fingertips can be drawn on top of one another. A fingertip is picked with the buttons beside the picture or a
 * number key, and after each click the next fingertip of the same hand is picked, so a hand is five clicks in a row.
 */
import { useEffect, useLayoutEffect, useRef, useState, type MouseEvent as ReactMouseEvent, type ReactNode } from "react";
import { reasonSentence } from "./calibrationApi";
import {
  GloveInstallRefusal,
  HAND_SIDES,
  PICTURE_CORNER_PX,
  WRIST_OFFSETS_FILE,
  faceFigureWords,
  fitEvidenceWords,
  gradeLabel,
  type AxesPx,
  type GloveClick,
  type GloveSample,
  type GloveSession,
  type HandOffset,
  type HandOverlay,
  type HandSide,
  type HandTurn,
  type PixelPoint,
} from "./gloveOffsetApi";
import { MAX_ZOOM, PAN_STEP, ZOOM_STEP, fittedView, heldView, panned, pictureBox, wheelFactor, zoomWords, zoomedAbout, type Extent, type PictureView } from "./glovePictureView";
import { layoutTipLabels, type TipAnchor, type TipLabel } from "./gloveTipLayout";
import { sentence } from "./sentence";
import { SettingsHttpError } from "./settingsApi";
import { Card, errorMessage, useAction } from "./settingsParts";

/** The calls the labelling surface makes; the dialog passes the real ones and tests pass fakes. */
export interface GloveLabelerBackend {
  /**
   * Reads one sample's hands as the session's current offsets project them. `session`, here and in every call
   * below, is the id of the session being labelled: a session built since refuses the call as a conflict.
   */
  sample: (controlToken: string, index: number, signal: AbortSignal, session?: string) => Promise<GloveSample>;
  /** Reads one sample's frame as recorded. */
  frame: (controlToken: string, index: number, signal: AbortSignal, session?: string) => Promise<Blob>;
  /** Fits each hand that has enough clicks and answers with the session's new offsets and fits. */
  fit: (controlToken: string, clicks: GloveClick[], session?: string) => Promise<GloveSession>;
  /** Turns one hand a quarter turn in place before it is fitted, and answers with the session's new offsets. */
  turn: (controlToken: string, side: HandSide, about: HandTurn, session?: string) => Promise<GloveSession>;
  /** Returns the session to the offsets it started from. */
  reset: (controlToken: string, session?: string) => Promise<GloveSession>;
  /** Installs the session's offsets on the station under the operator's name. */
  install: (controlToken: string, operator: string, session?: string) => Promise<GloveSession>;
  /** Reads the labelling session as it stands. */
  session: (controlToken: string) => Promise<GloveSession>;
}

/** What changed the session: a fit names the clicks it was given, so the dialog can tell which of them it covered. */
export type GloveSessionChange = { kind: "fit"; clicks: GloveClick[] } | { kind: "turn" } | { kind: "reset" } | { kind: "install" };

/** What the labelling surface is given by the dialog that holds the session and the click list. */
export interface GloveLabelerProps {
  /** The labelling session as the backend last answered with it. */
  session: GloveSession;
  /** The run's control token; every request carries it. */
  controlToken: string;
  /** The operator's name, which an install is stamped with. */
  operator: string;
  /** Every click placed so far, over all frames, oldest first. */
  clicks: GloveClick[];
  /** Given the whole new list whenever a click is placed, replaced or removed. */
  onClicksChange: (clicks: GloveClick[]) => void;
  /** Given the session a fit, reset or install answered with, and which of them it was. */
  onSessionChange: (session: GloveSession, change: GloveSessionChange) => void;
  /** Told whether Escape has something to let go of here, so the dialog leaves the key alone meanwhile. */
  onEscapeHeld: (held: boolean) => void;
  /** Told when the backend refused a call as a conflict, which is also its answer for a session that was replaced. */
  onConflict?: () => void;
  /** Whether wrist offsets were installed on the station when the tool last read its calibration, whether or not a fit can start from them. */
  offsetsInstalled: boolean;
  /** Whether a hand that has a fit holds a click placed or corrected since that fit: the offsets an install would
   * write for it are then not the ones its clicks give, so Install is held until they are fitted or removed. The
   * clicks of a hand with no fit hold nothing: its face says it is not fitted, and an install leaves it as it was. */
  fitOutdated: boolean;
  /** The calls the surface makes. */
  backend: GloveLabelerBackend;
}

/** The box an element takes up on screen, as far as the click conversion needs it. */
export interface PictureBox {
  /** The box's left edge, in the pointer's coordinates. */
  left: number;
  /** The box's top edge, in the pointer's coordinates. */
  top: number;
  /** The box's width on screen. */
  width: number;
  /** The box's height on screen. */
  height: number;
}

/**
 * Where a pointer position lands in the frame, in image pixels. The overlay is stretched over the picture with
 * no letterboxing, so each axis maps linearly from the box on screen to the image, whose corner the box's corner
 * is: a pointer on the middle of the first pixel is at 0, not at a half. Null while the picture has no size on
 * screen, where there is nothing to convert.
 */
export function imagePointFromClick(clientX: number, clientY: number, box: PictureBox, imageSizeWh: readonly [number, number]): PixelPoint | null {
  if (box.width <= 0 || box.height <= 0) return null;
  /** A tenth of a pixel is finer than a pointer aims, and keeps the fit request readable. */
  const tenth = (value: number) => Math.round(value * 10) / 10;
  return [tenth(PICTURE_CORNER_PX + ((clientX - box.left) / box.width) * imageSizeWh[0]), tenth(PICTURE_CORNER_PX + ((clientY - box.top) / box.height) * imageSizeWh[1])];
}

/** A fingertip chosen to be placed next. */
interface Selection {
  /** The hand it belongs to. */
  side: HandSide;
  /** The finger, as an index into the session's `fingers`. */
  finger: number;
}

/** A hand's name where a line starts with it. */
const SIDE_LABEL: Record<HandSide, string> = { left: "Left", right: "Right" };
/**
 * The key that picks each fingertip, thumb to little finger: the number row from left to right, the left hand's
 * five and then the right hand's. None of them is a key of the recording page or of the take recorder.
 */
export const PICK_KEYS: Record<HandSide, readonly string[]> = { left: ["1", "2", "3", "4", "5"], right: ["6", "7", "8", "9", "0"] };
/** How the skeleton's lines are drawn: as they are, faint, or not at all, so the real hand under them can be seen. */
const BONES_SHOWN = ["shown", "faint", "hidden"] as const;
/** One of the ways the skeleton's lines are drawn. */
type BonesShown = (typeof BONES_SHOWN)[number];
/** How far the pointer moves with the button down before it is moving the picture and no longer clicking it, in screen pixels. */
const DRAG_START_PX = 4;
/** A fingertip control's radius, the least room between two of them, and how far a lone one sits from its fingertip, in marker units. */
const TIP_CONTROL = { radius: 9, gap: 2, reach: 18 };
/** The axes of a drawn frame of reference, each in its own colour. */
const AXES = ["x", "y", "z"] as const;
/** The quarter turns a hand can be given by hand, with the button each has and what it does to the drawn hand. */
const HAND_TURNS: readonly { about: HandTurn; label: string; does: string }[] = [
  { about: "roll", label: "Roll", does: "a quarter turn about its own length: the fingers keep pointing the same way and the palm faces another" },
  { about: "swing", label: "Swing", does: "a quarter turn end over end: the fingers point another way" },
];
/** The clicks a hand needs before the backend fits it. */
const MIN_CLICKS_TO_FIT = 3;
/** The width a frame is taken to be shown at while the page has not measured it; the marker sizes are in screen pixels. */
const REFERENCE_WIDTH_PX = 640;

/**
 * The clicks of a fit request that the fit covered. The backend fits only a hand with enough clicks and leaves the
 * other as it was, without saying which it fitted: a hand counts when the request held enough clicks for it and
 * the reply holds a fit for it.
 */
export function clicksFitted(sent: GloveClick[], reply: GloveSession): GloveClick[] {
  const perHand: Record<HandSide, number> = { left: 0, right: 0 };
  for (const click of sent) perHand[click.side] += 1;
  return sent.filter((click) => perHand[click.side] >= MIN_CLICKS_TO_FIT && (reply.fits[click.side] ?? null) !== null);
}

/** What the last install here meant for the takes recorded next: a batch holds the calibration files it opened with. */
interface BatchNote {
  /** The sentence for the operator. */
  note: string;
  /** Whether a batch may be open that does not hold the installed offsets, which the operator then has to end. */
  needed: boolean;
}

/** What an install's reply says became of the recording batch; null when it says nothing, as with no batch open. */
function batchNote(reply: GloveSession): BatchNote | null {
  const batch = reply.recording_batch;
  return typeof batch?.note === "string" ? { note: batch.note, needed: batch.new_batch_needed === true } : null;
}

/** What is said of the recording batch after an install that was carried out and still answered with a failure. */
function batchNoteAfter(failure: unknown): BatchNote {
  // A failure the backend answered with says in its own words what went wrong after the offsets were written.
  if (failure instanceof SettingsHttpError && failure.status !== undefined) return { note: sentence(failure.message), needed: true };
  // With no answer, nothing is known of the batch: one opened before the install would not hold the offsets.
  return { note: `What became of the recording batch is not known (${errorMessage(failure)}): start a new batch on the recording page before recording.`, needed: true };
}

/** Whether a failed change may have been carried out all the same: the backend broke after it began, or never answered. */
export function outcomeOpen(failure: unknown): boolean {
  return !(failure instanceof SettingsHttpError && failure.status !== undefined && failure.status < 500);
}

/** Why a read of the picture or of the hands failed, and whether it is being made again at the operator's request. */
interface ReadFailure {
  /** The backend's reason. */
  message: string;
  /** Whether the operator asked for the read again and it has not answered. */
  retrying: boolean;
}

/** A sample's hand when it was tracked in the frame, which is the only time it has anything to draw. */
function trackedHand(hands: GloveSample["overlay"] | null, side: HandSide): HandOverlay | null {
  const hand = hands?.[side];
  return hand && hand.valid ? hand : null;
}

/** A number with its noun, plural unless it is one. */
function count(n: number, noun: string): string {
  return `${n} ${noun}${n === 1 ? "" : "s"}`;
}

/** Whether a value is three ordinary numbers, as an offset's angles and its distances are. */
function threeNumbers(value: unknown): value is [number, number, number] {
  return Array.isArray(value) && value.length === 3 && value.every((entry) => typeof entry === "number" && Number.isFinite(entry));
}

/**
 * A hand's offset from its controller as it stands: how far the wrist is turned about each axis, in degrees, and
 * where its origin lies along each of the controller's, in millimetres. The axes are the ones drawn on the picture.
 * The offset's `trans_m` is the other way round (the wrist origin is at minus it), so it is negated here: read
 * against the controller's axes, the words must point where the wrist's axes are drawn. Null for an offset the
 * backend did not send whole.
 */
export function offsetWords(offset: HandOffset | undefined): string | null {
  if (offset === undefined || !threeNumbers(offset.rot_deg) || !threeNumbers(offset.trans_m)) return null;
  // Through a number and back, so a turn too small to show reads 0 and not -0.0.
  const turned = offset.rot_deg.map((angle, axis) => `${AXES[axis]} ${Number(angle.toFixed(1))}°`).join(", ");
  // Minus nothing reads 0 in a template, so a shift too small to show has no sign.
  const origin = offset.trans_m.map((meters, axis) => `${AXES[axis]} ${Math.round(-meters * 1000)} mm`).join(", ");
  return `Offset from the controller: turned ${turned}; wrist origin at ${origin}.`;
}

/** What the Fit card says of a fit that starts from the station's offsets. */
const FROM_INSTALLED = "Starts from the offsets installed on this station.";
/** What it says of one that has none to start from: how each hand is first drawn, which the fit does not rest on. */
const FROM_NOMINAL = "Starts from how a controller is usually worn.";
/** What it says where the station has offsets and the session, giving no reason, did not start from them. */
const NOT_STARTED_FROM = "The offsets installed on this station could not be started from.";
/** Why Install is held while a fitted hand holds clicks its fit did not use: said beside the button. */
export const OUTDATED_FIT_HOLDS_INSTALL = "A fitted hand has clicks its fit did not use. Press Fit to use them, or remove them, before installing.";

/** Said when neither an install's reply nor a read of the session says whether the offsets were written. */
const INSTALL_OUTCOME_UNKNOWN =
  "Press Install again to be sure the offsets are installed. If they went in the first time, the batch that is open does not carry them: start a new batch on the recording page before recording.";
/** Said of an install refused before it wrote, while one before it may have been carried out. */
const INSTALL_REFUSED_EARLIER_UNKNOWN = "Not installed this time, and it is still not known whether the install before was carried out";
/** What Install does, said on its button: the guide says the rest. */
const INSTALL_WRITES = `Writes ${WRIST_OFFSETS_FILE} for this station and archives the file it replaces.`;

/**
 * Where the fit starts, as the one line under the Fit card's title. `installed` is whether offsets are on the
 * station at all, `warned` whether the session carries a warning, and `installedHere` whether this session's
 * offsets were installed since it started.
 */
function startWords(session: GloveSession, installed: boolean, warned: boolean, installedHere: boolean): string {
  if (session.start === "installed") return FROM_INSTALLED;
  // Offsets are installed and the fit does not start from them. Why is the backend's to say, and it says so among
  // the session's warnings: a sentence of the page's beside it would only disagree. Offsets installed from this
  // very fit were not there to start from. With neither, the page knows only that they were not started from.
  return installed && !warned && !installedHere ? NOT_STARTED_FROM : FROM_NOMINAL;
}

/** What the keys that change how the picture is shown do: magnify, show less of it, fit it whole, and step through the ways the skeleton is drawn. */
const VIEW_KEYS: Record<string, "in" | "out" | "fit" | "bones"> = { "+": "in", "=": "in", "-": "out", _: "out", f: "fit", F: "fit", h: "bones", H: "bones" };
/** How each arrow key, held with Shift, moves a magnified picture: the picture follows the arrow, by a share of its room. */
const PAN_KEYS: Record<string, [number, number]> = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };

/**
 * The digit a key press stands for: a key of the number row by its place, whatever it types, so a layout whose
 * digits need Shift picks with the same keys; any other key, the number pad's among them, by the digit it types.
 * Null for a key that is neither.
 */
function digitOf(event: KeyboardEvent): string | null {
  const row = /^Digit(\d)$/.exec(event.code);
  if (row !== null) return row[1];
  return /^\d$/.test(event.key) ? event.key : null;
}

/**
 * The room an element gives the picture, in screen pixels: the box inside its border, which is the box the frame
 * laid out in it is placed in. Null while it has no size, as in a test without layout.
 */
function roomOf(element: HTMLElement): Extent | null {
  const box = element.getBoundingClientRect();
  const [width, height] = [box.width - (element.offsetWidth - element.clientWidth), box.height - (element.offsetHeight - element.clientHeight)];
  return width > 0 && height > 0 ? { width, height } : null;
}

/** The fingertip a key press picks; null for any other key. */
function pickedByKey(event: KeyboardEvent): Selection | null {
  const digit = digitOf(event);
  if (digit === null) return null;
  for (const side of HAND_SIDES) {
    const finger = PICK_KEYS[side].indexOf(digit);
    if (finger >= 0) return { side, finger };
  }
  return null;
}

/**
 * Whether a key press is the number pad's with NumLock off: its digits are then arrows, Home and the like. The
 * page takes none of them: a number meant as a pick must not change the frame under the operator.
 */
function numberPadUnlocked(event: KeyboardEvent): boolean {
  return event.code.startsWith("Numpad") && event.key.length > 1;
}

/**
 * The fingertip to place after one of a hand was placed: the next finger of that hand, going round from the one
 * placed, that has no click on the frame yet. Null when the hand has all its fingertips placed there.
 */
export function nextUnplaced(clicks: GloveClick[], sample: number, side: HandSide, finger: number, fingers: number): number | null {
  for (let step = 1; step <= fingers; step++) {
    const candidate = (finger + step) % fingers;
    if (!clicks.some((click) => click.sample === sample && click.side === side && click.finger === candidate)) return candidate;
  }
  return null;
}

/** Whether a key press belongs to a field being typed in, where the arrow keys move the caret or the choice. */
function typingIn(target: EventTarget | null): boolean {
  return target instanceof Element && target.matches("textarea, select, [contenteditable], input:not([type=checkbox]):not([type=radio])");
}

/** Show one frame with its hands, take the clicks for it, and offer the fit, the reset and the install. */
export function GloveLabeler({ session, controlToken, operator, clicks, onClicksChange, onSessionChange, onEscapeHeld, onConflict, offsetsInstalled, fitOutdated, backend }: GloveLabelerProps) {
  const [width, height] = session.image_size_wh;
  // Never below the first frame, so a session with no sample cannot send the index negative.
  const lastIndex = Math.max(0, session.samples - 1);
  const { sample: loadSample, frame: loadFrame } = backend;
  const [index, setIndex] = useState(0);
  const [selected, setSelected] = useState<Selection | null>(null);
  const [showAxes, setShowAxes] = useState(true);
  const [bones, setBones] = useState<BonesShown>("shown");
  // How the frame is shown in the room it has. Kept from frame to frame: a zoomed look at one hand goes on to the next frame.
  const [view, setView] = useState<PictureView>(() => fittedView(session.image_size_wh));
  // The room the picture has on screen, as last measured; null until there is any.
  const [room, setRoom] = useState<Extent | null>(null);
  // Whether the pointer is moving the picture, which the cursor shows.
  const [moving, setMoving] = useState(false);
  // Bumped to read the hands again: the offsets they are computed from changed, or a read of them failed and
  // the operator asked for another.
  const [overlayReads, setOverlayReads] = useState(0);
  // Bumped to read the picture again after a read of it failed. The picture does not depend on the offsets.
  const [frameReads, setFrameReads] = useState(0);
  // Each answer is kept with the frame it is for, so one for another frame is never drawn over this one.
  const [overlay, setOverlay] = useState<{ index: number; sample: GloveSample } | null>(null);
  // A failure stays until the read it is about answers again or the frame is left, so the button that asks for
  // the read again stays where the operator's focus is.
  const [overlayFailure, setOverlayFailure] = useState<ReadFailure | null>(null);
  const [frame, setFrame] = useState<{ index: number; url: string } | null>(null);
  const [frameFailure, setFrameFailure] = useState<ReadFailure | null>(null);
  const [confirmingReset, setConfirmingReset] = useState(false);
  // Whether the offsets as they stand are the installed ones; a later fit or reset makes them differ again.
  const [installed, setInstalled] = useState(session.installed);
  // Whether this session's offsets were installed at some point: the station then has offsets, whatever a later fit made of these.
  const [installedHere, setInstalledHere] = useState(session.installed);
  // What the last install here meant for the takes recorded next; null when it said nothing or none was made.
  const [batch, setBatch] = useState<BatchNote | null>(null);
  const [fit, runFit] = useAction();
  const [turn, runTurn] = useAction();
  const [reset, runReset] = useAction();
  const [install, runInstall] = useAction();
  // Why the install that failed last may have been carried out all the same, with nothing to tell by: the offsets
  // were "installed" before it, so the session's word is an earlier install's, or the session was "unread". "earlier"
  // when the last attempt was refused before it wrote and one before it is still unread: a refusal settles its own attempt only.
  const [installUnsure, setInstallUnsure] = useState<"installed" | "unread" | "earlier" | null>(null);
  // One change to the session at a time: the answer to each replaces the session the others would act on.
  const working = fit.busy || turn.busy || reset.busy || install.busy;
  const pictureRef = useRef<HTMLDivElement>(null);
  const overlayRef = useRef<SVGSVGElement>(null);
  // Set by a drag that moved the picture, so the click the browser sends at its end places nothing.
  const dragged = useRef(false);
  // For a click that corrected an earlier one of the same fingertip and frame: that earlier click and where it
  // stood in the list, so Undo puts it back. By the click itself, so a list emptied since has nothing to put back.
  const corrected = useRef(new WeakMap<GloveClick, { click: GloveClick; at: number }>());
  const resetButton = useRef<HTMLButtonElement>(null);
  const keepButton = useRef<HTMLButtonElement>(null);
  // Whether keyboard focus was last seen on the button that reads a failed frame again.
  const readAgainFocused = useRef(false);
  // The dialog's newest listener, for a refusal that answers after the render its request was sent in.
  const conflictListener = useRef(onConflict);
  useEffect(() => {
    conflictListener.current = onConflict;
  });
  /** Pass a refusal on when it is a conflict: that is also what a session that was replaced answers. */
  const noteRefusal = (error: unknown) => {
    if (error instanceof SettingsHttpError && error.status === 409) conflictListener.current?.();
  };
  // Every call names the session being labelled, so that one built since cannot answer in its place.
  const sessionId = session.id;
  // What the backend wants read before the first click; none from a backend that has none to give.
  const warnings = Array.isArray(session.warnings) ? session.warnings : [];
  // The hands the backend still lets the operator turn by hand; none from a backend that turns none.
  const turnable: HandSide[] = Array.isArray(session.turnable) ? session.turnable : [];

  useEffect(() => {
    const controller = new AbortController();
    loadSample(controlToken, index, controller.signal, sessionId).then(
      (sample) => {
        // An answer for a frame the operator has left, or computed before a later fit, is dropped.
        if (controller.signal.aborted) return;
        setOverlay({ index, sample });
        setOverlayFailure(null);
      },
      (error: unknown) => {
        if (controller.signal.aborted) return;
        // An overlay left on screen here would be one the current offsets no longer give.
        setOverlay(null);
        setOverlayFailure({ message: errorMessage(error), retrying: false });
        noteRefusal(error);
      },
    );
    return () => controller.abort();
  }, [loadSample, controlToken, index, overlayReads, sessionId]);

  useEffect(() => {
    const controller = new AbortController();
    let url: string | null = null;
    loadFrame(controlToken, index, controller.signal, sessionId).then(
      (blob) => {
        if (controller.signal.aborted) return;
        url = URL.createObjectURL(blob);
        setFrame({ index, url });
        setFrameFailure(null);
      },
      (error: unknown) => {
        if (controller.signal.aborted) return;
        setFrameFailure({ message: errorMessage(error), retrying: false });
        noteRefusal(error);
      },
    );
    return () => {
      controller.abort();
      if (url === null) return;
      // An object URL holds its frame in memory until it is revoked, so each goes with the frame it showed.
      URL.revokeObjectURL(url);
      // A revoked URL shows nothing: coming back to this frame must find it loading, not find its dead picture.
      const revoked = url;
      setFrame((current) => (current?.url === revoked ? null : current));
    };
  }, [loadFrame, controlToken, index, frameReads, sessionId]);

  /** The room the picture has on screen right now; the frame's own size while there is none to measure, as in a test without layout. */
  const roomNow = (): Extent => (pictureRef.current === null ? null : roomOf(pictureRef.current)) ?? { width, height };

  useLayoutEffect(() => {
    const element = pictureRef.current;
    if (element === null) return;
    /** Keep the room's size, so the picture is laid out again when the dialog or the window changes size. */
    const measure = () => {
      const next = roomOf(element);
      setRoom((current) => (current?.width === next?.width && current?.height === next?.height ? current : next));
    };
    measure();
    // Not every browser a test runs in has the observer; the window's own resize is listened for either way.
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(measure);
    observer?.observe(element);
    window.addEventListener("resize", measure);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, []);

  /** Magnify the picture, about a place in its room or about the room's middle. */
  const zoomBy = (factor: number, at?: { x: number; y: number }) => setView((current) => zoomedAbout(current, factor, roomNow(), [width, height], at));
  /** Show the frame whole again. */
  const fitPicture = () => setView(fittedView([width, height]));
  /** Move a magnified picture by a share of its room. */
  const panBy = (across: number, down: number) => {
    const { width: roomWidth, height: roomHeight } = roomNow();
    setView((current) => panned(current, across * roomWidth, down * roomHeight, { width: roomWidth, height: roomHeight }, [width, height]));
  };

  useEffect(() => {
    const element = pictureRef.current;
    if (element === null) return;
    /** The wheel magnifies about the pointer, and does not scroll the dialog while it is over the picture. */
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const box = element.getBoundingClientRect();
      // Measured from the room's corner, which lies inside the element's border.
      const at = { x: event.clientX - box.left - element.clientLeft, y: event.clientY - box.top - element.clientTop };
      zoomBy(wheelFactor(event.deltaY, event.deltaMode), box.width > 0 && box.height > 0 ? at : undefined);
    };
    // Not through React: its wheel listeners are passive, and a passive listener cannot keep the dialog from scrolling.
    element.addEventListener("wheel", onWheel, { passive: false });
    return () => element.removeEventListener("wheel", onWheel);
  });

  /** Follow the pointer with the picture from a press on it, once it has moved far enough to be a drag. */
  const startDrag = (event: ReactMouseEvent<HTMLDivElement>) => {
    dragged.current = false;
    const from = heldView(view, roomNow(), [width, height]);
    // A picture shown whole has nowhere to go: its press is a click and nothing else.
    if (event.button !== 0 || from.zoom <= 1) return;
    const [startX, startY] = [event.clientX, event.clientY];
    /** Move the picture with the pointer, once the pointer has gone further than a click's tremor. */
    const onMove = (moved: MouseEvent) => {
      const [dx, dy] = [moved.clientX - startX, moved.clientY - startY];
      if (!dragged.current && Math.hypot(dx, dy) < DRAG_START_PX) return;
      dragged.current = true;
      setMoving(true);
      setView(panned(from, dx, dy, roomNow(), [width, height]));
    };
    /** Let go of the picture where it is. */
    const onUp = () => {
      setMoving(false);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      // The click that ends a drag comes straight after the release, when it comes: a drag let go of outside
      // the picture sends none, and the mark must not wait for whatever is clicked next.
      window.setTimeout(() => (dragged.current = false), 0);
    };
    // On the window, so the picture keeps following a pointer that leaves it with the button down.
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  /** Whether the click now arriving ends a drag of the picture; asked once, by whatever the click would do. */
  const endsDrag = (): boolean => {
    const ended = dragged.current;
    dragged.current = false;
    return ended;
  };

  const holdsEscape = selected !== null || confirmingReset;
  useEffect(() => {
    onEscapeHeld(holdsEscape);
  }, [holdsEscape, onEscapeHeld]);
  useEffect(() => {
    // A surface that is gone holds nothing, whatever it last said.
    return () => onEscapeHeld(false);
  }, [onEscapeHeld]);

  useEffect(() => {
    if (!confirmingReset) return;
    // The question stands in for the Reset button: focus goes to its safe answer, and back to the button after.
    keepButton.current?.focus();
    return () => {
      resetButton.current?.focus();
    };
  }, [confirmingReset]);

  const failed = frameFailure !== null || overlayFailure !== null;
  // With the render that takes the button away, not after it: nothing may find focus outside the dialog in between.
  useLayoutEffect(() => {
    // The button that reads again goes with the failure it stood under; focus held by it would drop out of the dialog.
    if (failed || !readAgainFocused.current) return;
    readAgainFocused.current = false;
    pictureRef.current?.focus();
  }, [failed]);

  /** Go to another frame, staying inside the session's samples. */
  const move = (delta: number) => {
    const next = Math.min(lastIndex, Math.max(0, index + delta));
    if (next === index) return;
    // The markers of the frame being left are removed; focus held by one would drop out of the dialog.
    if (overlayRef.current?.contains(document.activeElement)) pictureRef.current?.focus();
    setIndex(next);
    // A selection is a fingertip of the frame on screen, so it does not carry over.
    setSelected(null);
    // Neither does a failed read: the next frame is read for itself.
    setFrameFailure(null);
    setOverlayFailure(null);
  };

  useEffect(() => {
    /** Escape lets go of what is half done here; the arrow keys change frame, a number key picks a fingertip and Backspace takes the last click back. */
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        if (selected !== null) setSelected(null);
        // A reset already sent cannot be taken back by closing its question.
        else if (!reset.busy) setConfirmingReset(false);
        return;
      }
      if (event.altKey || event.ctrlKey || event.metaKey || typingIn(event.target) || numberPadUnlocked(event)) return;
      // The number row ahead of the characters typed: where its digits need Shift the row types punctuation, a
      // minus among it, and all ten fingertips must still have a key. Such a keyboard zooms out with the number
      // pad's minus, the wheel or the button.
      const picked = pickedByKey(event);
      if (picked !== null) {
        // Taken here so the key does nothing else on the page; a hand that is not in the frame has nothing to pick.
        event.preventDefault();
        if (trackedHand(hands, picked.side) !== null) setSelected(picked);
        return;
      }
      const viewKey = VIEW_KEYS[event.key];
      if (viewKey !== undefined) {
        event.preventDefault();
        if (viewKey === "in") zoomBy(ZOOM_STEP);
        else if (viewKey === "out") zoomBy(1 / ZOOM_STEP);
        else if (viewKey === "fit") fitPicture();
        else setBones((current) => BONES_SHOWN[(BONES_SHOWN.indexOf(current) + 1) % BONES_SHOWN.length]);
        return;
      }
      if (event.shiftKey) {
        // With Shift the arrow keys move a magnified picture; without, they change frame.
        const step = PAN_KEYS[event.key];
        if (step === undefined) return;
        event.preventDefault();
        panBy(step[0] * PAN_STEP, step[1] * PAN_STEP);
        return;
      }
      if (event.key === "ArrowLeft") move(-1);
      else if (event.key === "ArrowRight") move(1);
      else if (event.key === "Backspace") {
        // Not the browser's way back a page, which some still give the key outside a field.
        event.preventDefault();
        // One press, one click taken back: a key held down would empty the frame.
        if (!event.repeat) undo();
      }
    };
    // Subscribed again after every render, so the handler always sees the frame and selection on screen.
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  // Where the frame's box lies in its room, once the room is measured; until then the box is the room.
  const box = room === null ? null : pictureBox(room, [width, height], view);
  // How many image pixels one screen pixel covers: every mark's size is a number of these, so it stays the same on screen.
  const unit = box === null ? width / REFERENCE_WIDTH_PX : width / box.width;
  const zoom = heldView(view, room ?? { width, height }, [width, height]).zoom;
  const hands = overlay !== null && overlay.index === index ? overlay.sample.overlay : null;
  const frameUrl = frame !== null && frame.index === index ? frame.url : null;
  const clicksHere = clicks.filter((click) => click.sample === index);
  const lastHere = clicks.map((click) => click.sample).lastIndexOf(index);
  const placed: Record<HandSide, number> = { left: 0, right: 0 };
  for (const click of clicks) placed[click.side] += 1;
  const labelledFrames = new Set(clicks.map((click) => click.sample)).size;
  const canFit = HAND_SIDES.some((side) => placed[side] >= MIN_CLICKS_TO_FIT);
  const rereading = frameFailure?.retrying === true || overlayFailure?.retrying === true;
  // Whether the page says the offsets as they stand are installed: not once a later fit or reset changed them.
  const installedShown = installed && install.failure === null;

  // Where each fingertip's lettered control is drawn: beside its fingertip, or fanned out with the others it
  // would overlap. Both hands are laid out together, since before a fit they can be drawn across one another.
  const anchors: TipAnchor[] = [];
  for (const side of HAND_SIDES) {
    const hand = trackedHand(hands, side);
    if (hand === null) continue;
    const wrist = hand.joints_px[0] ?? null;
    hand.tips_px.forEach((tip, finger) => {
      if (tip === null) return;
      const [x, y] = heldInPicture(tip, session.image_size_wh, 12 * unit);
      // A lone control sits beyond its fingertip, on the far side from the wrist, where it covers no finger.
      const away = wrist === null ? [0, 0] : [x - wrist[0], y - wrist[1]];
      anchors.push({ key: `${side}:${finger}`, x, y, awayX: away[0], awayY: away[1] });
    });
  }
  const tipLabels = layoutTipLabels(anchors, {
    radius: TIP_CONTROL.radius * unit,
    gap: TIP_CONTROL.gap * unit,
    reach: TIP_CONTROL.reach * unit,
    bounds: { left: PICTURE_CORNER_PX, top: PICTURE_CORNER_PX, right: PICTURE_CORNER_PX + width, bottom: PICTURE_CORNER_PX + height },
  });

  /** Choose the fingertip to place next; choosing the chosen one lets go of it. */
  const select = (side: HandSide, finger: number) => setSelected((current) => (current !== null && current.side === side && current.finger === finger ? null : { side, finger }));

  /**
   * The frame's box on screen, which a click is measured against: the overlay's own box, which is the box the
   * frame is drawn in. Where the overlay has none, as in a test without layout, it is worked out from the room
   * and the view by the function that lays the frame out.
   */
  const pictureOnScreen = (drawn: Element): PictureBox => {
    const own = drawn.getBoundingClientRect();
    const element = pictureRef.current;
    const around = element === null ? null : roomOf(element);
    if ((own.width > 0 && own.height > 0) || element === null || around === null) return own;
    const corner = element.getBoundingClientRect();
    const placed = pictureBox(around, [width, height], view);
    return { left: corner.left + element.clientLeft + placed.left, top: corner.top + element.clientTop + placed.top, width: placed.width, height: placed.height };
  };

  /** Take a click on the picture as the true position of the selected fingertip, and go on to the hand's next one. */
  const place = (event: ReactMouseEvent<SVGSVGElement>) => {
    // The click that ends a drag of the picture was never aimed at a fingertip.
    if (endsDrag() || selected === null) return;
    const point = imagePointFromClick(event.clientX, event.clientY, pictureOnScreen(event.currentTarget), session.image_size_wh);
    if (point === null) return;
    const { side, finger } = selected;
    // One true position per fingertip and frame: a second click corrects the first, and counts as the latest.
    const earlier = clicks.findIndex((click) => click.sample === index && click.side === side && click.finger === finger);
    const placed: GloveClick = { sample: index, side, finger, u: point[0], v: point[1] };
    if (earlier >= 0) corrected.current.set(placed, { click: clicks[earlier], at: earlier });
    const next = [...clicks.filter((_click, at) => at !== earlier), placed];
    onClicksChange(next);
    // The same hand's next fingertip without a click here, so a hand is five clicks in a row; none once it has all five.
    const following = nextUnplaced(next, index, side, finger, session.fingers.length);
    setSelected(following === null ? null : { side, finger: following });
  };

  /** Read again whichever of the picture and the hands could not be read; one that is on screen is left there. */
  const readAgain = () => {
    // A read already asked for again is not sent twice.
    if (rereading) return;
    if (frameFailure !== null) {
      setFrameFailure({ ...frameFailure, retrying: true });
      setFrameReads((n) => n + 1);
    }
    if (overlayFailure !== null) {
      setOverlayFailure({ ...overlayFailure, retrying: true });
      setOverlayReads((n) => n + 1);
    }
  };

  /**
   * Take back the click placed last on this frame, and pick its fingertip again: it is the one to place next.
   * A click that corrected an earlier one gives way to that earlier click, where it stood; any other is removed.
   */
  const undo = () => {
    if (lastHere < 0) return;
    const taken = clicks[lastHere];
    const before = corrected.current.get(taken);
    const rest = clicks.filter((_click, at) => at !== lastHere);
    if (before !== undefined) rest.splice(Math.min(before.at, rest.length), 0, before.click);
    onClicksChange(rest);
    setSelected({ side: taken.side, finger: taken.finger });
  };

  /** Wait for a change's answer, passing a refusal on before it is shown. */
  const answered = async (change: Promise<GloveSession>): Promise<GloveSession> => {
    try {
      return await change;
    } catch (error) {
      noteRefusal(error);
      throw error;
    }
  };

  /** Fit every hand with enough clicks, then read this frame's hands again with the new offsets. */
  const fitNow = () => {
    if (working || !canFit) return;
    // The list as sent: clicks placed while the fit is on its way are not part of it.
    const sent = clicks;
    runFit(async () => {
      const next = await answered(backend.fit(controlToken, sent, sessionId));
      setInstalled(false);
      setOverlayReads((n) => n + 1);
      onSessionChange(next, { kind: "fit", clicks: sent });
    });
  };

  /** Turn a hand that is drawn the wrong way round a quarter turn in place, then read this frame's hands again. */
  const turnNow = (side: HandSide, about: HandTurn) => {
    if (working) return;
    runTurn(async () => {
      const next = await answered(backend.turn(controlToken, side, about, sessionId));
      setOverlayReads((n) => n + 1);
      onSessionChange(next, { kind: "turn" });
    });
  };

  /** Return to the starting offsets and drop every click, as the operator confirmed. */
  const resetNow = () => {
    if (working) return;
    runReset(async () => {
      const next = await answered(backend.reset(controlToken, sessionId));
      setInstalled(false);
      setOverlayReads((n) => n + 1);
      setConfirmingReset(false);
      onClicksChange([]);
      onSessionChange(next, { kind: "reset" });
    });
  };

  /**
   * The session as the backend holds it, when it says the offsets as they stand are the installed ones; null when
   * it says they are not, and "unread" when it says neither.
   */
  const installedSession = async (): Promise<GloveSession | "unread" | null> => {
    try {
      const held = await backend.session(controlToken);
      // Another session's word says nothing of this one's offsets.
      if (held.id !== sessionId) return "unread";
      return held.installed ? held : null;
    } catch {
      return "unread";
    }
  };

  /** Install the offsets as they stand. */
  const installNow = () => {
    // An install writes the backend's fit, which a click placed or corrected since is no part of.
    if (working || !session.install.allowed || fitOutdated) return;
    // Whether the offsets as they stand were installed before this attempt.
    const installedBefore = installed;
    runInstall(async () => {
      let next: GloveSession;
      let carried: BatchNote | null;
      try {
        next = await answered(backend.install(controlToken, operator, sessionId));
        carried = batchNote(next);
      } catch (failure) {
        if (failure instanceof GloveInstallRefusal && failure.installed) {
          // The backend says outright that the offsets went in though the install failed: the station's file is
          // in place and only the calibration log is short. Its sentence says that and what became of the batch,
          // and it stays up as a warning until an install that is logged replaces it.
          const held = await installedSession();
          [next, carried] = [held === null || held === "unread" ? { ...session, installed: true } : held, { note: reasonSentence(failure.message), needed: true }];
        } else {
          // The offsets are written before the batch is ended and before the answer is sent, so an install can
          // fail after it was carried out. A refusal says it was not. Otherwise the session says whether it was,
          // unless it said so already: that is then an earlier install's doing, which cannot be told from this one's.
          const open = outcomeOpen(failure);
          const held = open && !installedBefore ? await installedSession() : null;
          if (held === null || held === "unread") {
            // An unread session leaves the file's state open: "Not installed" would be a guess. A refusal says
            // nothing of an attempt before it that nobody could read; a session that was read does.
            const earlier = (before: typeof installUnsure) => (!open && (before === "unread" || before === "earlier") ? "earlier" : null);
            setInstallUnsure((before) => (open && installedBefore ? "installed" : (held ?? earlier(before))));
            throw failure;
          }
          [next, carried] = [held, batchNoteAfter(failure)];
        }
      }
      setInstallUnsure(null);
      setBatch(carried);
      setInstalled(true);
      setInstalledHere(true);
      onSessionChange(next, { kind: "install" });
    });
  };

  return (
    <div className="glove-labeler">
      {/* Ahead of the picture, so it is read before the first click: clicks on a skeleton in another joint order,
          on offsets the fit does not start from, or over a head camera that is placed wrongly, are fitted to the
          wrong thing. */}
      <div className="glove-before" role="group" aria-label="Before you click">
        {warnings.map((warning, position) => (
          <p key={`${position}:${warning}`} className="calib-notice calib-notice--pending" role="note">
            {reasonSentence(warning)}
          </p>
        ))}
        <p className="settings-note glove-check">
          Before the first click, go through a few frames with the axes shown and check that the faint controller axes sit on the real controllers and move with them. If they do not, the head camera&apos;s position on the headset is off: repeat
          the headset calibration first, because offsets fitted here would only hide it.
        </p>
      </div>
      {/* The picture beside the fit and the install, so a fit's result is in view without scrolling away from the frame. */}
      <div className="glove-labeler-main">
        <Card title="Label the fingertips" lead="Each hand is drawn where the current offsets put it, a ring on each fingertip. Where a ring is not on the real fingertip, say where the fingertip is.">
          <p className="glove-instruction" role="status">
            {selected !== null
              ? `Click where the ${selected.side} ${session.fingers[selected.finger]} fingertip really is`
              : "Pick a fingertip with its button or number key, then click where that fingertip really is. The hand's next fingertip is then picked for you."}
          </p>
          {/* The tools stand beside the picture, not above it: the picture gets the height, and the dialog has width to spare. */}
          <div className="glove-work">
            <div className="glove-tools">
              <FingertipPicker
                fingers={session.fingers}
                tracked={(side) => trackedHand(hands, side) !== null}
                placed={(side, finger) => clicksHere.some((click) => click.side === side && click.finger === finger)}
                selected={selected}
                onPick={select}
              />
              <div className="glove-view" role="group" aria-label="How the picture is shown">
                <div className="glove-zoom-row">
                  {/* Held, not disabled, at either end: a disabled button would drop the focus that got the operator there. */}
                  <button type="button" className="settings-quiet" aria-label="Zoom out" title="Zoom out (key -)" aria-disabled={zoom <= 1} onClick={() => zoomBy(1 / ZOOM_STEP)}>
                    −
                  </button>
                  <span className="glove-zoom" role="status" aria-label="Zoom">
                    {zoomWords(zoom)}
                  </span>
                  <button type="button" className="settings-quiet" aria-label="Zoom in" title="Zoom in (key +)" aria-disabled={zoom >= MAX_ZOOM} onClick={() => zoomBy(ZOOM_STEP)}>
                    +
                  </button>
                </div>
                {/* Not named Fit: that is the name of what the clicks are for. */}
                <button type="button" className="settings-quiet" title="Show the whole frame (key F)" aria-disabled={zoom <= 1} onClick={fitPicture}>
                  Whole frame
                </button>
                <label className="settings-check">
                  Skeleton
                  <select
                    className="settings-input glove-bones"
                    aria-label="Skeleton"
                    title="How the skeleton's lines are drawn (key H)"
                    value={bones}
                    onChange={(event) => {
                      setBones(event.target.value as BonesShown);
                      // A list that keeps the focus keeps the keys too: the arrows would change its choice, and no
                      // number would pick a fingertip. The focus goes to the picture, where the keys are the labelling's.
                      pictureRef.current?.focus();
                    }}
                  >
                    {BONES_SHOWN.map((shown) => (
                      <option key={shown} value={shown}>
                        {shown}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="settings-check">
                  <input type="checkbox" checked={showAxes} onChange={(event) => setShowAxes(event.target.checked)} />
                  Show axes
                </label>
              </div>
            </div>
            <div
              ref={pictureRef}
              tabIndex={-1}
              className={`glove-picture${zoom > 1 ? " glove-picture--zoomed" : ""}${moving ? " glove-picture--moving" : ""}`}
              onMouseDown={startDrag}
            >
              {/* The frame and the marks over it share one box, placed in the room by the view; the room's own size until it is measured. */}
              <div className="glove-stage" style={box === null ? undefined : { left: box.left, top: box.top, width: box.width, height: box.height }}>
                {frameUrl !== null && <img className="glove-frame" src={frameUrl} alt={`Frame ${index + 1} as recorded`} draggable={false} />}
                <svg
                  ref={overlayRef}
                  className={`glove-overlay glove-overlay--bones-${bones}${selected !== null ? " glove-overlay--placing" : ""}`}
                  // From the picture's corner, so a point given in image pixels is drawn on the middle of its pixel.
                  viewBox={`${PICTURE_CORNER_PX} ${PICTURE_CORNER_PX} ${width} ${height}`}
                  // Stretched, not letterboxed: the click conversion relies on each axis mapping linearly.
                  preserveAspectRatio="none"
                  role="group"
                  aria-label="Hands and clicks"
                  onClick={place}
                >
                  {HAND_SIDES.map((side) => {
                    const hand = trackedHand(hands, side);
                    return (
                      hand !== null && (
                        <HandLayer
                          key={side}
                          side={side}
                          hand={hand}
                          session={session}
                          unit={unit}
                          showAxes={showAxes}
                          selected={selected !== null && selected.side === side ? selected.finger : null}
                          placing={selected !== null}
                          labels={tipLabels}
                          // A key was never the end of a drag; a click may be.
                          onSelect={(finger, byKey) => (byKey || !endsDrag()) && select(side, finger)}
                        />
                      )
                    );
                  })}
                  {clicksHere.map((click) => (
                    <ClickMark key={`${click.side}:${click.finger}`} click={click} tip={trackedHand(hands, click.side)?.tips_px[click.finger] ?? null} unit={unit} />
                  ))}
                </svg>
              </div>
              {frameUrl === null && frameFailure === null && <p className="glove-picture-note">Loading the frame…</p>}
            </div>
          </div>
          {failed && (
            <div className="settings-note tone-warning glove-failure" role="alert">
              {frameFailure !== null && <span>The frame is unavailable: {frameFailure.message}</span>}
              {overlayFailure !== null && <span>The hands are unavailable for this frame: {overlayFailure.message}</span>}
              {/* Held, not removed, while the read is made again: taking the focused button away would drop focus out of the dialog. */}
              <button
                type="button"
                className="settings-quiet"
                aria-disabled={rereading}
                aria-busy={rereading}
                onClick={readAgain}
                onFocus={() => {
                  readAgainFocused.current = true;
                }}
                onBlur={(event) => {
                  // Focus that went to another control is the operator's choice; focus that fell nowhere is not.
                  if (event.relatedTarget !== null) readAgainFocused.current = false;
                }}
              >
                {rereading ? "Reading…" : "Read again"}
              </button>
            </div>
          )}
          {hands !== null && HAND_SIDES.every((side) => trackedHand(hands, side) === null) && <p className="settings-note">Neither glove was tracked in this frame; go to another one.</p>}
          <div className="settings-actions glove-nav">
            {/* Held, not disabled, at either end: a disabled button would drop the focus that got the operator there. */}
            <button type="button" className="settings-quiet" aria-disabled={index === 0} onClick={() => move(-1)}>
              Previous
            </button>
            <span className="glove-position">
              Frame {index + 1} of {session.samples}
            </span>
            <button type="button" className="settings-quiet" aria-disabled={index === lastIndex} onClick={() => move(1)}>
              Next
            </button>
            <button type="button" className="settings-quiet" aria-disabled={lastHere < 0} onClick={undo}>
              Undo
            </button>
            <span className="settings-note">{labelledFrames === 0 ? "No frame has clicks yet" : `${count(labelledFrames, "frame")} with clicks`}</span>
          </div>
          <p className="settings-note glove-legend">
            {HAND_SIDES.map((side) => (
              <span key={side} className={`glove-hand--${side}`}>
                <span className="glove-swatch" aria-hidden="true" />
                {SIDE_LABEL[side]} hand
              </span>
            ))}
            {showAxes && (
              <span>
                Axes{" "}
                {AXES.map((axis) => (
                  <span key={axis} className={`glove-axis-name glove-axis--${axis}`}>
                    {axis}
                  </span>
                ))}
                : bold is the wrist as fitted, faint is the controller as tracked
              </span>
            )}
            <span>Keys: the number row&apos;s 1 to 5 and 6 to 0 pick a fingertip, whatever those keys type on this keyboard; Escape lets go of it, Backspace takes the last click back; left and right arrows change frame; + and − or the wheel zoom, F shows the whole frame, a drag or Shift with an arrow moves it; H fades or hides the skeleton</span>
          </p>
        </Card>
      </div>
      <div className="glove-labeler-side">
        <Card title="Fit" lead={startWords(session, offsetsInstalled, warnings.length > 0, installedHere)}>
          <ul className="glove-hands" aria-label="Hands">
            {HAND_SIDES.map((side) => (
              <HandFitBlock
                key={side}
                side={side}
                session={session}
                placed={placed[side]}
                // Until a fit places a hand it is drawn as a controller is usually worn, which need not be how it
                // is worn here. The fit does not rest on that; the turns are for an operator who would rather
                // click on a hand that is drawn the right way round.
                turns={
                  turnable.includes(side) && (
                    <div className="glove-turn" role="group" aria-label={`Turn the drawn ${side} hand`}>
                      {HAND_TURNS.map(({ about, label, does }) => (
                        // Held, not disabled, while a request is on its way: disabling the focused button would drop focus out of the dialog.
                        <button key={about} type="button" className="settings-quiet" aria-label={`${label} the ${side} hand`} aria-disabled={working} aria-busy={turn.busy} title={`Turn the drawn ${side} hand ${does}`} onClick={() => turnNow(side, about)}>
                          {label}
                        </button>
                      ))}
                    </div>
                  )
                }
              />
            ))}
          </ul>
          <div className="settings-actions">
            {/* Held, not disabled, while a request is on its way: disabling the focused button would drop focus out of the dialog. */}
            <button type="button" className="settings-primary" aria-disabled={!canFit || working} aria-busy={fit.busy} onClick={fitNow}>
              {fit.busy ? "Fitting…" : "Fit"}
            </button>
            {confirmingReset ? (
              <div className="glove-confirm" role="group" aria-label="Reset the fit?">
                <span role="alert">Return to the starting offsets and clear every click?</span>
                <button type="button" className="settings-danger" aria-disabled={working} aria-busy={reset.busy} onClick={resetNow}>
                  {reset.busy ? "Resetting…" : "Reset"}
                </button>
                <button ref={keepButton} type="button" className="settings-quiet" aria-disabled={reset.busy} onClick={() => !reset.busy && setConfirmingReset(false)}>
                  Keep
                </button>
              </div>
            ) : (
              <button ref={resetButton} type="button" className="settings-quiet" aria-disabled={working} onClick={() => !working && setConfirmingReset(true)}>
                Reset
              </button>
            )}
            {fit.failure !== null && <span className="settings-note tone-warning">Not fitted: {fit.failure}</span>}
            {turn.failure !== null && <span className="settings-note tone-warning">Not turned: {turn.failure}</span>}
            {reset.failure !== null && <span className="settings-note tone-warning">Not reset: {reset.failure}</span>}
          </div>
        </Card>
        <Card title="Install">
          <div className="settings-actions">
            <button type="button" className="settings-primary" title={INSTALL_WRITES} aria-disabled={!session.install.allowed || fitOutdated || working} aria-busy={install.busy} onClick={installNow}>
              {install.busy ? "Installing…" : "Install"}
            </button>
            {/* Whether a fit rests on enough clicks and frames to be installed is the backend's to say, here and
                nowhere else on the page: a second count kept here would contradict it. */}
            {!session.install.allowed && <span className="settings-note tone-warning">{sentence(session.install.reason ?? "these offsets cannot be installed yet")}</span>}
            {/* The backend allows the fit it holds; the page alone knows that clicks were placed or corrected since. */}
            {session.install.allowed && fitOutdated && <span className="settings-note tone-warning">{OUTDATED_FIT_HOLDS_INSTALL}</span>}
            {install.failure !== null && (
              <span className="settings-note tone-warning">
                {installUnsure === null ? "Not installed" : installUnsure === "earlier" ? INSTALL_REFUSED_EARLIER_UNKNOWN : "This install failed, and it is not known whether it was carried out"}: {install.failure}
              </span>
            )}
            {/* The mark below is held back while a failure shows; without this the offsets would read as not installed at all. */}
            {install.failure !== null && installUnsure === "installed" && <span className="settings-note">The offsets as they stand were installed before this attempt.</span>}
            {/* The write may be in place with a batch open that predates it, and nothing here can tell. */}
            {install.failure !== null && (installUnsure === "unread" || installUnsure === "earlier") && (
              <span className="settings-note tone-warning" role="alert">
                {INSTALL_OUTCOME_UNKNOWN}
              </span>
            )}
            {installedShown && <span className="settings-note tone-positive">✓ {WRIST_OFFSETS_FILE} was installed.</span>}
            {/* Takes carry an install only from a batch opened after it. That one was started is said with the
                install it followed; that one is still to be started holds until the next install says otherwise. */}
            {batch !== null && (batch.needed || installedShown) && (
              <span className={`settings-note ${batch.needed ? "tone-warning" : "tone-positive"}`} role={batch.needed ? "alert" : undefined}>
                {batch.note}
              </span>
            )}
          </div>
        </Card>
      </div>
    </div>
  );
}

/** Where a hand's fit stands, as the word its block leads with and the class that colours the word. */
interface HandState {
  /** The word shown. */
  word: string;
  /** The class's ending: `pass` and `review` are the backend's grades. */
  tone: "unfitted" | "installed" | "ungraded" | "pass" | "review";
  /** What to do next, as one short sentence; null when nothing is asked of the operator. */
  todo: string | null;
}

/**
 * The state of one hand: the backend's grade for a fit, in the operator's words, with the backend's sentence for
 * a fit that is not good yet. The page judges no fit itself. `placed` is how many clicks the hand has.
 */
function handState(session: GloveSession, side: HandSide, placed: number): HandState {
  const fitted = session.fits[side] ?? null;
  if (fitted === null) {
    // A hand that starts from installed offsets may be left as it is: nothing is asked for it.
    if (session.start === "installed") return { word: "As installed", tone: "installed", todo: null };
    return { word: "Not fitted yet", tone: "unfitted", todo: placed >= MIN_CLICKS_TO_FIT ? "Press Fit." : "Click at least three of this hand's fingertips, then press Fit." };
  }
  const grade = gradeLabel(fitted);
  if (grade === "PASS") return { word: "Good", tone: "pass", todo: null };
  if (grade === "REVIEW") return { word: "Needs more", tone: "review", todo: typeof fitted.review === "string" ? fitted.review : null };
  // A backend that grades no fit, or grades with a word this page does not know.
  return { word: "Fitted", tone: "ungraded", todo: null };
}

/**
 * One hand in the Fit card. Its face holds what the operator acts on: the hand's name, its state, one figure
 * against what an install needs (how firmly the clicks hold its fingertips, or the figure of the requirement that
 * holds the fit once that one is met), and at most one sentence on what to do next. The
 * counts, the fit's error, how differently its frames show the hand, how well it predicts frames left out and the
 * fitted offset are behind Details, closed until asked for.
 */
function HandFitBlock({
  side,
  session,
  placed,
  turns,
}: {
  /** The hand. */
  side: HandSide;
  /** The labelling session, for the hand's fit and offset. */
  session: GloveSession;
  /** How many clicks the hand has, over every frame. */
  placed: number;
  /** The buttons that turn a hand still drawn the wrong way round; false for a hand that is not turned by hand. */
  turns: ReactNode;
}) {
  const fitted = session.fits[side] ?? null;
  const state = handState(session, side, placed);
  const held = fitted === null ? null : faceFigureWords(fitted, session);
  const offset = offsetWords(session.offsets?.[side]);
  return (
    <li className={`glove-hand-row glove-hand--${side}`}>
      <div className="glove-hand-face">
        <span className="settings-list-name">{SIDE_LABEL[side]} hand</span>
        {/* The word is the state: its colour only repeats it. */}
        <span className={`glove-grade glove-grade--${state.tone}`}>{state.word}</span>
        {/* How firmly the clicks hold the hand: a low error alone does not say, and this falls as clicks are
            added on frames where the hand is held differently. Once that is met, the figure of what holds the fit. */}
        {held !== null && <span className="glove-held">{held}</span>}
        {state.todo !== null && <span className={`settings-note glove-todo${state.tone === "review" ? " tone-warning" : ""}`}>{state.todo}</span>}
      </div>
      {turns}
      <details className="glove-hand-details">
        <summary aria-label={`${SIDE_LABEL[side]} hand details`}>Details</summary>
        <span>{count(placed, "click")} placed</span>
        {/* The clicks and frames the fit rests on, as the backend counted them. */}
        <span>{fitted === null ? "not fitted yet" : `RMS ${fitted.rms_px.toFixed(1)} px over ${count(fitted.clicks, "click")}${typeof fitted.frames === "number" ? ` on ${count(fitted.frames, "frame")}` : ""}`}</span>
        {/* What a pass is held to besides the fingertip figure, each beside what it needs: the operator can see why. */}
        {fitted !== null && fitEvidenceWords(fitted, session.pass_needs).map((line) => <span key={line}>{line}</span>)}
        {/* Shown with the fit, so an offset no strap would leave can be seen before it is installed. */}
        {fitted !== null && offset !== null && <span className="glove-offset">{offset}</span>}
      </details>
    </li>
  );
}

/**
 * The fingertip picker beside the picture: for each hand a button a fingertip, with the key that picks it and
 * whether it has a click on the frame on screen. It works whatever the picture shows, so a fingertip drawn under
 * another, or outside the picture, is picked as easily as any.
 */
function FingertipPicker({
  fingers,
  tracked,
  placed,
  selected,
  onPick,
}: {
  /** The fingers' names, thumb first. */
  fingers: string[];
  /** Whether a hand was tracked in the frame on screen; one that was not has no fingertip to place there. */
  tracked: (side: HandSide) => boolean;
  /** Whether a fingertip has a click on the frame on screen. */
  placed: (side: HandSide, finger: number) => boolean;
  /** The fingertip picked, or null. */
  selected: Selection | null;
  onPick: (side: HandSide, finger: number) => void;
}) {
  return (
    <div className="glove-picker" role="group" aria-label="Fingertip to place">
      {HAND_SIDES.map((side) => {
        const present = tracked(side);
        return (
          <div key={side} className={`glove-pick-hand glove-hand--${side}`} role="group" aria-label={`${SIDE_LABEL[side]} hand fingertips`}>
            <span className="glove-pick-name">{SIDE_LABEL[side]} hand</span>
            {fingers.map((name, finger) => {
              const done = placed(side, finger);
              const picked = selected !== null && selected.side === side && selected.finger === finger;
              const key = PICK_KEYS[side][finger];
              return (
                // Held, not disabled, for a hand that is not in the frame: a disabled button would drop the focus it held.
                <button
                  key={name}
                  type="button"
                  className={`glove-pick${picked ? " glove-pick--picked" : ""}${done ? " glove-pick--placed" : ""}`}
                  aria-pressed={picked}
                  aria-disabled={!present}
                  aria-label={`Pick ${side} ${name}, key ${key}, ${done ? "placed" : "not placed"} on this frame`}
                  title={`${SIDE_LABEL[side]} ${name} fingertip (key ${key})`}
                  onClick={() => present && onPick(side, finger)}
                >
                  <span className="glove-pick-letter">{name.charAt(0).toUpperCase()}</span>
                  <span className="glove-pick-key">{key}</span>
                  {/* The word is in the button's name; the tick only repeats it for the eye. */}
                  <span className="glove-pick-done" aria-hidden="true">
                    {done ? "✓" : ""}
                  </span>
                </button>
              );
            })}
            {!present && <span className="settings-note">not tracked in this frame</span>}
          </div>
        );
      })}
    </div>
  );
}

/** A point held a margin inside the picture, and whether it lay outside the picture. */
function heldInPicture(point: PixelPoint, size: readonly [number, number], margin: number): [number, number, boolean] {
  const [right, bottom] = [PICTURE_CORNER_PX + size[0], PICTURE_CORNER_PX + size[1]];
  const outside = point[0] < PICTURE_CORNER_PX || point[0] > right || point[1] < PICTURE_CORNER_PX || point[1] > bottom;
  return [Math.min(right - margin, Math.max(PICTURE_CORNER_PX + margin, point[0])), Math.min(bottom - margin, Math.max(PICTURE_CORNER_PX + margin, point[1])), outside];
}

/** One tracked hand: its skeleton, its two frames of reference and a marker on each fingertip. */
function HandLayer({
  side,
  hand,
  session,
  unit,
  showAxes,
  selected,
  placing,
  labels,
  onSelect,
}: {
  side: HandSide;
  hand: HandOverlay;
  session: GloveSession;
  /** The size of one marker unit in image pixels. */
  unit: number;
  showAxes: boolean;
  /** The finger of this hand that is selected, or null. */
  selected: number | null;
  /** Whether any fingertip is selected, so the next click on the picture is a placement. */
  placing: boolean;
  /** Where each fingertip's lettered control is drawn, keyed by hand and finger. */
  labels: Map<string, TipLabel>;
  /** Called with whether a key, not a click, chose the fingertip. */
  onSelect: (finger: number, byKey: boolean) => void;
}) {
  return (
    <g className={`glove-hand glove-hand--${side}`}>
      {session.bones.map(([from, to]) => {
        const start = hand.joints_px[from];
        const end = hand.joints_px[to];
        // A joint behind the camera has no pixel, and neither has a bone that ends at it.
        if (!start || !end) return null;
        return <line key={`${from}-${to}`} className="glove-bone" x1={start[0]} y1={start[1]} x2={end[0]} y2={end[1]} />;
      })}
      {showAxes && <AxesMark axes={hand.controller_axes_px} kind="controller" />}
      {showAxes && <AxesMark axes={hand.wrist_axes_px} kind="wrist" />}
      {hand.tips_px.map((tip, finger) => {
        const name = session.fingers[finger];
        const label = labels.get(`${side}:${finger}`);
        if (tip === null || name === undefined || label === undefined) return null;
        return (
          <TipMarker
            key={finger}
            tip={tip}
            control={label}
            // The fingers' names start with the letters the operator knows them by: T, I, M, R, L.
            letter={name.charAt(0).toUpperCase()}
            label={`${SIDE_LABEL[side]} ${name} fingertip`}
            size={session.image_size_wh}
            unit={unit}
            selected={selected === finger}
            placing={placing}
            onSelect={(byKey) => onSelect(finger, byKey)}
          />
        );
      })}
    </g>
  );
}

/** A frame of reference as three coloured lines from its origin; the controller's is drawn fainter by its class. */
function AxesMark({ axes, kind }: { axes: AxesPx | null | undefined; kind: "wrist" | "controller" }) {
  const origin = axes?.origin;
  if (!axes || !origin) return null;
  return (
    <g className={`glove-axes glove-axes--${kind}`}>
      {AXES.map((axis) => {
        const end = axes[axis];
        return end ? <line key={axis} className={`glove-axis glove-axis--${axis}`} x1={origin[0]} y1={origin[1]} x2={end[0]} y2={end[1]} /> : null;
      })}
    </g>
  );
}

/**
 * A fingertip's marker: a ring on the projected fingertip, and the lettered control that selects it, drawn where
 * the layout put it and joined to the ring by a line. The control is what takes the pointer. A ring takes it too
 * while its control sits alone beside it; rings of fingertips drawn on one another would only cover each other.
 */
function TipMarker({
  tip,
  control,
  letter,
  label,
  size,
  unit,
  selected,
  placing,
  onSelect,
}: {
  tip: PixelPoint;
  /** Where the lettered control is drawn, and whether it was fanned out from where it would sit alone. */
  control: TipLabel;
  letter: string;
  label: string;
  /** The image's width and height, which the marker is kept inside. */
  size: [number, number];
  unit: number;
  selected: boolean;
  placing: boolean;
  onSelect: (byKey: boolean) => void;
}) {
  // A fingertip projected outside the picture is still shown, at the picture's edge, so the operator sees which
  // way it lies; picking it does not depend on that.
  const [x, y, outside] = heldInPicture(tip, size, 12 * unit);
  const [dx, dy] = [control.x - x, control.y - y];
  const reach = Math.hypot(dx, dy);
  const radius = TIP_CONTROL.radius * unit;
  // The line stops at the control's edge, so it does not run under the letter.
  const short = reach > radius ? (reach - radius) / reach : 0;
  return (
    <g
      className={`glove-tip${selected ? " glove-tip--selected" : ""}${outside ? " glove-tip--outside" : ""}${control.fanned ? " glove-tip--fanned" : ""}`}
      transform={`translate(${x} ${y})`}
      role="button"
      tabIndex={0}
      aria-label={label}
      aria-pressed={selected}
      onClick={(event) => {
        // While a fingertip is selected a click is a placement, even on a marker: after a good fit the real
        // fingertips are under the markers.
        if (placing) return;
        event.stopPropagation();
        onSelect(false);
      }}
      onKeyDown={(event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        // Only a native button turns these keys into a click.
        event.preventDefault();
        onSelect(true);
      }}
    >
      <line className="glove-tip-leader" x1={0} y1={0} x2={dx * short} y2={dy * short} />
      <circle className="glove-tip-ring" r={6 * unit} />
      {!control.fanned && <circle className="glove-tip-hit" r={11 * unit} />}
      <circle className="glove-tip-hit" cx={dx} cy={dy} r={radius + unit} />
      <circle className="glove-tip-badge" cx={dx} cy={dy} r={radius} />
      <text className="glove-tip-letter" x={dx} y={dy} fontSize={11 * unit} textAnchor="middle" dominantBaseline="central">
        {letter}
      </text>
    </g>
  );
}

/** A placed click: a cross where the fingertip really is, joined to where the offsets put it. */
function ClickMark({ click, tip, unit }: { click: GloveClick; tip: PixelPoint | null; unit: number }) {
  const arm = 5 * unit;
  return (
    <g className={`glove-click glove-hand--${click.side}`}>
      {tip !== null && <line className="glove-click-link" x1={tip[0]} y1={tip[1]} x2={click.u} y2={click.v} />}
      <line className="glove-click-arm" x1={click.u - arm} y1={click.v - arm} x2={click.u + arm} y2={click.v + arm} />
      <line className="glove-click-arm" x1={click.u - arm} y1={click.v + arm} x2={click.u + arm} y2={click.v - arm} />
    </g>
  );
}
