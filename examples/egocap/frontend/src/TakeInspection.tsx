// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * Looking through one kept take inside the rectification tool: a camera's frame as recorded, undistorted to the
 * lens's whole view, and in the stored framing, stepped through with a slider; and the corrected copy of the take.
 *
 * The page decodes and corrects nothing. The backend makes each view from the take's own files and says in a
 * sentence why a view cannot be made; this screen shows the pictures, the sentences and the planner's figures,
 * and asks for the next frame. One request is on its way at a time: while it is, only the newest frame asked
 * for waits, so dragging the slider never queues a request per step.
 *
 * The stored framing is chosen here for a take recorded as received, and is the picture a corrected copy of the
 * take is written in. A take recorded already corrected has its framing: the picture as recorded.
 */
import { useEffect, useId, useReducer, useRef, useState, type KeyboardEvent } from "react";
import { jpegDataUrl } from "./calibrationApi";
import type { RectificationFigures, RectificationPlan } from "./calibrationTypes";
import { ROLE_LABELS } from "./settingsApi";
import { errorMessage, useAction } from "./settingsParts";
import type { CopyEncoder, CopyGeometry, CopyOptions, TakeCamera, TakeDescription, TakeFrame, TakeFrameRequest, TakeView, TakeViewName, TakeViewPicture } from "./takeApi";
import { TAKE_VIEWS } from "./takeApi";
import { CopyStatus, asSentence, ended, fieldOfViewWords, sizeWords, type CopyJobHandle, type TakeBackend } from "./TakeTools";

/** What the page gives the screen that looks through one take. */
export interface TakeScreenProps {
  /** The run's control token. */
  controlToken: string;
  /** The take, relative to the recording output. */
  take: string;
  /** The calls the screen makes. */
  backend: TakeBackend;
  /** The backend's corrected copy, read by the dialog. */
  copy: CopyJobHandle;
  /** What is saved for each camera role on this station, by role; the stored framing starts from it. */
  plans: Record<string, RectificationPlan | null>;
  /** Asked for when the operator goes back to the camera cards. */
  onBack: () => void;
}

/** Which views are on screen: all three side by side, or one of them larger. */
type Mode = "all" | TakeViewName;

/** The views' names in words, as the choice of what to show lists them. */
const MODE_LABELS: Record<Mode, string> = { all: "All three views", recorded: "As recorded", corrected: "Lens's whole view", stored: "Stored framing" };

/** The longer side a view is asked for at: three side by side are small, one alone is large. */
const SIDE_BY_SIDE_PX = 480;
const ALONE_PX = 960;

/** How far the slider's extra keys move: Shift with an arrow this many frames. */
const SHIFT_STEP_FRAMES = 10;

/** How far one arrow key moves the balance. */
const BALANCE_STEP = 0.01;

/** The stored framing's controls as the operator left them. Numbers that are typed are held as typed. */
interface FramingForm {
  /** The stored picture's width in pixels. */
  width: string;
  /** The stored picture's height in pixels. */
  height: string;
  /** How much of the camera's view is kept, from 0 to 1. */
  balance: number;
  /** The scale on the field of view. */
  fovScale: string;
  /** Whether pixels with no source pixel are allowed. */
  allowBorder: boolean;
}

/** The controls a framing opens with. */
function formOf(geometry: Pick<CopyGeometry, "output_size_wh" | "balance" | "fov_scale" | "allow_border">): FramingForm {
  return { width: String(geometry.output_size_wh[0]), height: String(geometry.output_size_wh[1]), balance: geometry.balance, fovScale: String(geometry.fov_scale), allowBorder: geometry.allow_border };
}

/** The framing the controls describe, or why the planner could not be given it. The backend checks the same. */
function geometryOf(form: FramingForm): { geometry: CopyGeometry } | { problem: string } {
  const size: [number, number] = [Number(form.width), Number(form.height)];
  // The video encoder takes only even sizes, and the planner refuses an odd or empty one.
  if (!size.every((side) => Number.isInteger(side) && side > 0 && side % 2 === 0)) return { problem: "The stored picture's width and height must be even, positive whole numbers." };
  const scale = Number(form.fovScale);
  if (!Number.isFinite(scale) || !(scale > 0)) return { problem: "The field-of-view scale must be a number above 0." };
  // No stated matrix and no stated oversample: the view is fitted, and each camera gets the oversample it needs.
  return { geometry: { output_size_wh: size, balance: form.balance, fov_scale: scale, allow_border: form.allowBorder, K: null, oversample: null } };
}

/** A whole number as it is written in plain digits, or null for anything else: a sign, a space, a leading
 * zero, an exponent and another script's digits are all numbers to a program and none of them is one here. */
function plainWhole(text: string): number | null {
  return /^(0|[1-9][0-9]*)$/.test(text) ? Number(text) : null;
}

/** A role in the operator's words; one this page has no label for is shown as the backend named it. */
function roleName(role: string): string {
  return ROLE_LABELS[role] ?? role;
}

/** Whether a view came as a picture. */
function isPicture(view: TakeView | undefined): view is TakeViewPicture {
  return view !== undefined && "jpeg" in view;
}

/** A share between 0 and 1 as a percentage; one too small to show a tenth of a percent does not read as none. */
function percent(share: number): string {
  const hundredths = share * 100;
  return hundredths > 0 && hundredths < 0.1 ? "under 0.1%" : `${Number(hundredths.toFixed(1))}%`;
}

/** Seconds with two decimals, which tells neighbouring frames apart. */
function seconds(value: number): string {
  return `${value.toFixed(2)} s`;
}

/** The figures of the views on screen, as labelled lines with units. A figure the backend did not state is left out. */
function figureRows(shown: TakeFrame): Array<[string, string]> {
  const rows: Array<[string, string]> = [];
  const { recorded, corrected, stored } = shown.views;
  if (isPicture(recorded)) rows.push(["As recorded", `${sizeWords(recorded.size_wh)}${shown.fps > 0 ? `, ${shown.fps.toFixed(1)} frames a second` : ""}`]);
  if (isPicture(corrected)) {
    const figures: RectificationFigures = corrected.figures ?? {};
    const angles = Array.isArray(figures.field_of_view_deg) ? fieldOfViewWords(figures.field_of_view_deg) : null;
    const empty = typeof figures.outside_share === "number" ? `${percent(figures.outside_share)} of it without a source pixel` : null;
    const said = [angles, empty].filter((part) => part !== null);
    if (said.length > 0) rows.push(["Lens's whole view", said.join(", ")]);
  }
  if (isPicture(stored)) {
    const figures: RectificationFigures = stored.figures ?? {};
    rows.push(["Stored picture", sizeWords(stored.size_wh)]);
    if (Array.isArray(figures.field_of_view_deg)) rows.push(["Field of view", fieldOfViewWords(figures.field_of_view_deg)]);
    if (typeof figures.outside_share === "number") rows.push(["Without a source pixel", `${percent(figures.outside_share)} of the stored picture`]);
    const density = figures.source_pixels_per_output_pixel;
    if (typeof density?.centre === "number" && typeof density.worst === "number") rows.push(["Source pixels per stored pixel", `${density.centre.toFixed(2)} at the centre, ${density.worst.toFixed(2)} at the worst place`]);
    const K = figures.K;
    if (Array.isArray(K) && K.length === 3) rows.push(["Camera matrix", `fx ${K[0][0].toFixed(1)}, fy ${K[1][1].toFixed(1)}, cx ${K[0][2].toFixed(1)}, cy ${K[1][2].toFixed(1)} px`]);
    if (typeof figures.oversample === "number" && figures.oversample > 1 && Array.isArray(figures.table_size_wh)) rows.push(["Corrected at", `${sizeWords(figures.table_size_wh)}, then shrunk by ${figures.oversample}`]);
  }
  return rows;
}

/** One view of the frame on screen: its picture with what it is and its size, or the backend's sentence for why
 * there is none. */
function ViewTile({ name, view, shown, alone }: { name: TakeViewName; view: TakeView | undefined; shown: TakeFrame; alone: boolean }) {
  const corrected = shown.recorded === "corrected";
  const titles: Record<TakeViewName, string> = {
    recorded: corrected ? "As recorded, which is the stored framing" : "As recorded",
    corrected: isPicture(view) && view.outlined === true ? "Undistorted to the lens's whole view, with the stored part outlined" : "Undistorted to the lens's whole view",
    stored: "In the stored framing",
  };
  const title = titles[name];
  // Beside the picture as recorded, the stored framing of a take recorded corrected is that same picture: said, not shown twice.
  const repeats = name === "stored" && isPicture(view) && view.same_as_recorded === true && !alone;
  return (
    <figure className="calib-tile take-view" aria-label={title}>
      {isPicture(view) && !repeats ? (
        <img src={jpegDataUrl(view.jpeg)} alt={`${shown.camera}, frame ${shown.frame}: ${title.toLowerCase()}`} />
      ) : (
        // A view that repeats its neighbour is said plainly; one that cannot be shown is said as a warning.
        <p className={`take-view-none${repeats || view === undefined ? " take-view-none--plain" : ""}`}>
          {/* A view the last answer did not carry is on its way: the answer was for another choice of views. */}
          {repeats ? "The same picture as recorded: this take was recorded already corrected." : view === undefined ? "Reading this view…" : asSentence((view as { unavailable: string }).unavailable)}
        </p>
      )}
      {/* The whole view is made at the size it is shown at, which is no fact about the take. */}
      <figcaption>{isPicture(view) && name !== "corrected" ? `${title} · ${sizeWords(view.size_wh)}` : title}</figcaption>
    </figure>
  );
}

/** What the corrected copy's controls hold: which cameras, and how the videos are encoded. */
function CopyPanel({
  controlToken,
  backend,
  copy,
  description,
  roles,
  onRole,
  framing,
  inspected,
}: {
  controlToken: string;
  backend: TakeBackend;
  copy: CopyJobHandle;
  description: TakeDescription;
  /** The role chosen for each camera, by camera; null where none is. */
  roles: Record<string, string | null>;
  onRole: (camera: string, role: string | null) => void;
  /** The stored framing above, or why it cannot be planned with. */
  framing: { geometry: CopyGeometry } | { problem: string } | null;
  /** The camera being looked at, which a copy starts with. */
  inspected: string;
}) {
  const id = useId();
  const options: CopyOptions | undefined = copy.overview?.options;
  const job = copy.overview?.job;
  const copyable = description.cameras.filter((camera) => camera.recorded === "as_received");
  // Which cameras the copy is asked for; the one being looked at until the operator says otherwise.
  const [chosen, setChosen] = useState<Record<string, boolean>>({});
  const isChosen = (camera: string) => chosen[camera] ?? camera === inspected;
  const [encoderName, setEncoderName] = useState<string | null>(null);
  const [quality, setQuality] = useState<string | null>(null);
  const [{ busy, failure }, run] = useAction();

  const encoder: CopyEncoder | undefined = options?.encoders.find((candidate) => candidate.name === (encoderName ?? options.encoder));
  const typedQuality = quality ?? (encoder?.quality === null || encoder === undefined ? "" : String(encoder.quality.default));
  const wanted = copyable.filter((camera) => isChosen(camera.camera));
  const unnamed = wanted.find((camera) => (roles[camera.camera] ?? null) === null);
  const given = wanted.map((camera) => roles[camera.camera]).filter((role) => role !== null);
  const exists = description.copy.exists || (job?.state === "done" && job.take === description.take);

  /** Why a copy cannot be started as the controls stand, or null when it can. */
  const held = (): string | null => {
    if (options === undefined || encoder === undefined) return "Reading what a copy can be asked for…";
    // A take whose copy has no place under the recording output: the backend's own sentence for refusing it.
    if (description.copy.problem !== null) return asSentence(description.copy.problem);
    if (job?.state === "running") return "A corrected copy is being written: wait for it, or cancel it.";
    if (exists) return `A corrected copy of this take is already there (${description.copy.name}), and a copy is never replaced.`;
    if (copyable.length === 0) return "No camera of this take was recorded as received, so there is nothing to correct.";
    if (wanted.length === 0) return "Choose at least one camera.";
    if (unnamed !== undefined) return `Choose which of the station's cameras ${unnamed.camera} is.`;
    if (new Set(given).size !== given.length) return "Each of the station's cameras can be given to one video.";
    if (framing === null) return "Reading what a copy can be asked for…";
    if ("problem" in framing) return framing.problem;
    if (encoder.problem !== null) return asSentence(encoder.problem);
    if (encoder.quality !== null) {
      const number = plainWhole(typedQuality);
      if (number === null || number < encoder.quality.min || number > encoder.quality.max) return `The quality must be a whole number from ${encoder.quality.min} to ${encoder.quality.max}, written in plain digits.`;
    }
    return null;
  };
  const why = held();

  /** Ask the backend for the copy; its answer is the job, which the dialog then reads every second. */
  const start = () => {
    if (why !== null || busy || framing === null || "problem" in framing || encoder === undefined) return;
    const request = {
      take: description.take,
      cameras: Object.fromEntries(wanted.map((camera) => [camera.camera, roles[camera.camera] as string])),
      geometry: framing.geometry,
      encoder: encoder.name,
      quality: encoder.quality === null ? null : plainWhole(typedQuality),
    };
    run(async () => copy.accept(await backend.startCopy(controlToken, request)));
  };

  /** Whose calibration a camera's video would be corrected with, as a sentence. */
  const restsOn = (camera: TakeCamera): { words: string; warns: boolean } => {
    const role = roles[camera.camera] ?? null;
    if (role === null) return { words: "Not chosen: the take's session keeps each camera's calibration under its role.", warns: true };
    const lens = description.lenses[role] ?? null;
    if (lens === null) return { words: "The take's session holds no calibration for this role: the station's current one is used if there is one, and the copy says so.", warns: true };
    // A file that is there and cannot be read is no calibration in use: the copy leaves its camera out.
    if ((lens.problem ?? null) !== null) return { words: `The take's ${lens.file} cannot be used (${lens.problem}), so this video would be left out.`, warns: true };
    if (lens.camera !== null && lens.camera !== camera.camera) return { words: `The take's ${lens.file} was solved for camera ${lens.camera}, so this video would be left out: choose the role this camera filled when the take was recorded.`, warns: true };
    return { words: `Corrected with the take's own ${lens.file}.`, warns: false };
  };

  return (
    <section className="settings-card take-copy" aria-label="Corrected copy">
      <h3>Corrected copy</h3>
      <p className="settings-lead">
        Writes the chosen videos again, corrected into the stored framing above, {description.copy.name === null ? "" : `as ${description.copy.name}: `}beside the take's session, never inside it. The take is only read, and a copy that is cancelled leaves nothing behind.
      </p>
      <ul className="take-copy-choice" aria-label="Cameras to correct">
        {description.cameras.map((camera) => {
          const rests = restsOn(camera);
          return (
            <li key={camera.camera}>
              {camera.recorded === "as_received" ? (
                <>
                  <label className="settings-check">
                    <input type="checkbox" checked={isChosen(camera.camera)} onChange={(event) => setChosen((current) => ({ ...current, [camera.camera]: event.target.checked }))} />
                    {camera.camera}
                  </label>
                  <label htmlFor={`${id}-role-${camera.camera}`} className="settings-note">
                    is the station's
                  </label>
                  <select id={`${id}-role-${camera.camera}`} className="settings-input" value={roles[camera.camera] ?? ""} onChange={(event) => onRole(camera.camera, event.target.value === "" ? null : event.target.value)}>
                    <option value="">not chosen</option>
                    {Object.keys(ROLE_LABELS).map((role) => (
                      <option key={role} value={role}>
                        {roleName(role)}
                      </option>
                    ))}
                  </select>
                  <span className={`settings-note${rests.warns ? " tone-warning" : ""}`}>{rests.words}</span>
                </>
              ) : (
                <span className="settings-note">
                  {camera.camera}: {camera.recorded === "corrected" ? "recorded already corrected, so it is not corrected again." : `not copied. ${asSentence(camera.recorded_note ?? "how it was recorded is unknown")}`}
                </span>
              )}
            </li>
          );
        })}
      </ul>
      {options !== undefined && encoder !== undefined && (
        <div className="settings-fields calib-rect-fields">
          <label htmlFor={`${id}-encoder`}>Encoder</label>
          <select
            id={`${id}-encoder`}
            className="settings-input take-wide-input"
            value={encoder.name}
            onChange={(event) => {
              setEncoderName(event.target.value);
              // Another encoder has its own range and its own default.
              setQuality(null);
            }}
          >
            {options.encoders.map((candidate) => (
              <option key={candidate.name} value={candidate.name}>
                {candidate.name}
                {candidate.problem === null ? "" : " (not available here)"}
              </option>
            ))}
          </select>
          {encoder.quality !== null && (
            <>
              <label htmlFor={`${id}-quality`}>Quality</label>
              {/* A text field, so that what is typed is what is read: a number field hands over what the browser
                  made of it. */}
              <input
                id={`${id}-quality`}
                className="settings-input"
                type="text"
                inputMode="numeric"
                autoComplete="off"
                value={typedQuality}
                aria-describedby={`${id}-quality-help`}
                onChange={(event) => setQuality(event.target.value)}
              />
            </>
          )}
        </div>
      )}
      {encoder !== undefined && (
        <p className="settings-note" id={`${id}-quality-help`}>
          {encoder.quality === null
            ? "This encoder has no quality to set."
            : `Quality is the encoder's constant-quality factor, a whole number in plain digits: ${encoder.quality.min} is the best picture and the largest file, ${encoder.quality.max} the smallest file. A station records at ${encoder.quality.default}, which is what a copy gets unless another is entered.`}
        </p>
      )}
      <div className="settings-actions">
        {/* Marked held or busy, never disabled: the button keeps keyboard focus through the request and after it. */}
        <button type="button" className="settings-primary" aria-busy={busy} aria-disabled={why !== null || busy} aria-describedby={`${id}-why`} onClick={start}>
          {busy ? "Starting…" : "Write a corrected copy"}
        </button>
        <span className="settings-note tone-warning" id={`${id}-why`} role="status">
          {why}
        </span>
      </div>
      {failure !== null && (
        <p className="settings-note tone-warning" role="alert">
          Not started: {ended(failure)}
        </p>
      )}
      {job !== undefined && <CopyStatus job={job} controlToken={controlToken} backend={backend} accept={copy.accept} detailed />}
    </section>
  );
}

/** Look through one kept take: choose a camera, step through its frames in up to three views, set the stored
 * framing, and write the take's corrected copy. */
export function TakeScreen({ controlToken, take, backend, copy, plans, onBack }: TakeScreenProps) {
  const id = useId();
  const root = useRef<HTMLDivElement>(null);
  const [description, setDescription] = useState<{ kind: "loading" } | { kind: "error"; message: string } | { kind: "loaded"; value: TakeDescription }>({ kind: "loading" });
  // Bumped when the operator asks for the take again after it could not be read.
  const [reads, readAgain] = useReducer((n: number) => n + 1, 0);
  const [camera, setCamera] = useState<string | null>(null);
  const [roles, setRoles] = useState<Record<string, string | null>>({});
  const [frame, setFrame] = useState(0);
  const [mode, setMode] = useState<Mode>("all");
  // The stored framing's controls; null until what a copy gets by default, or what is saved for the role, is known.
  const [framing, setFraming] = useState<FramingForm | null>(null);
  // Where those controls started from: what is saved for the camera's role on this station, or the copy's own values.
  const [startedFrom, setStartedFrom] = useState<{ role: string | null; saved: boolean; statedMatrix: boolean } | null>(null);
  const [shown, setShown] = useState<TakeFrame | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  // The request to send next, set by every change; null once a request has taken it.
  const wanted = useRef<TakeFrameRequest | null>(null);
  // The request on its way. One at a time: each decodes a frame.
  const flight = useRef<AbortController | null>(null);
  const { take: readTake, frame: readFrame } = backend;
  const defaults = copy.overview?.options.geometry;

  useEffect(() => {
    // The screen replaces the camera cards, so keyboard focus is brought to it.
    root.current?.focus();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setDescription({ kind: "loading" });
    readTake(controlToken, take, controller.signal).then(
      (value) => {
        if (controller.signal.aborted) return;
        setDescription({ kind: "loaded", value });
        setRoles(Object.fromEntries(value.cameras.map((row) => [row.camera, row.role])));
        // The head camera first, when the take says which that is.
        setCamera((value.cameras.find((row) => row.role === "ego") ?? value.cameras[0])?.camera ?? null);
      },
      (error: unknown) => {
        if (!controller.signal.aborted) setDescription({ kind: "error", message: errorMessage(error) });
      },
    );
    return () => controller.abort();
  }, [controlToken, take, readTake, reads]);

  useEffect(
    () => () => {
      // A screen that is gone shows nothing: the request is abandoned and nothing follows it.
      wanted.current = null;
      flight.current?.abort();
    },
    [],
  );

  const rows = description.kind === "loaded" ? description.value.cameras : [];
  const row = rows.find((candidate) => candidate.camera === camera) ?? null;
  const role = row === null ? null : (roles[row.camera] ?? null);

  // The stored framing starts once: from what is saved for the first camera's role, else from the copy's own values.
  if (framing === null && defaults !== undefined && row !== null) {
    const saved = role === null ? null : (plans[role] ?? null);
    // A saved choice that states its camera matrix is not a framing these controls can hold.
    const usable = saved !== null && saved.K === null;
    setFraming(formOf(usable ? saved : defaults));
    setStartedFrom({ role, saved: usable, statedMatrix: saved !== null && saved.K !== null });
  }
  const checked = framing === null ? null : geometryOf(framing);
  // A take recorded corrected has its framing already; the controls' values take no part in what it is shown as.
  const framed = row !== null && row.recorded === "as_received";
  const geometry = checked !== null && "geometry" in checked ? checked.geometry : null;
  const last = row === null ? 0 : Math.max(0, row.frames - 1);
  const at = Math.min(frame, last);
  const sendable = row !== null && defaults !== undefined && (framed ? geometry !== null : true);
  const request: TakeFrameRequest | null = sendable
    ? { take, camera: row.camera, role, frame: at, views: mode === "all" ? [...TAKE_VIEWS] : [mode], max_side: mode === "all" ? SIDE_BY_SIDE_PX : ALONE_PX, geometry: framed && geometry !== null ? geometry : defaults }
    : null;
  const requestKey = request === null ? null : JSON.stringify(request);

  /** Send the request asked for last, and when it answers either show it or go on to a newer one. */
  const send = () => {
    const next = wanted.current;
    if (next === null) return;
    wanted.current = null;
    const controller = new AbortController();
    flight.current = controller;
    setLoading(true);
    /** Take one answer, unless the screen is gone or the operator has asked for another frame meanwhile. */
    const settle = (outcome: { reply: TakeFrame } | { message: string }) => {
      if (controller.signal.aborted) return;
      flight.current = null;
      if ("reply" in outcome) {
        // Shown even when a newer frame is already wanted: while the slider is dragged the picture then follows it.
        setShown(outcome.reply);
        setFailure(null);
      } else {
        setFailure(outcome.message);
      }
      if (wanted.current !== null) return send();
      setLoading(false);
    };
    readFrame(controlToken, next, controller.signal).then(
      (reply) => settle({ reply }),
      (error: unknown) => settle({ message: errorMessage(error) }),
    );
  };

  useEffect(() => {
    if (requestKey === null) return;
    wanted.current = JSON.parse(requestKey) as TakeFrameRequest;
    if (flight.current === null) send();
    // Keyed by the request's own text: the same values are never asked for twice in a row, and `send` reads
    // nothing but what stays the same from one render to the next.
  }, [requestKey]);

  /** Look at another camera of the take: its frames are its own, so the slider starts over. */
  const chooseCamera = (next: string) => {
    setCamera(next);
    setFrame(0);
    // Pictures of the camera left behind would be taken for the one chosen.
    setShown(null);
    setFailure(null);
  };
  /** Go to a frame, held to the take's first and last. */
  const goTo = (next: number) => setFrame(Math.min(Math.max(0, Math.round(next)), last));
  const second = shown !== null && shown.fps > 0 ? Math.max(1, Math.round(shown.fps)) : 30;
  /** The slider's own keys step one frame and reach the ends; these add ten frames and one second. */
  const onSliderKey = (event: KeyboardEvent<HTMLInputElement>) => {
    const forwards = event.key === "ArrowRight" || event.key === "ArrowUp";
    const backwards = event.key === "ArrowLeft" || event.key === "ArrowDown";
    let step = 0;
    if (event.shiftKey && (forwards || backwards)) step = forwards ? SHIFT_STEP_FRAMES : -SHIFT_STEP_FRAMES;
    else if (event.key === "PageUp") step = second;
    else if (event.key === "PageDown") step = -second;
    if (step === 0) return;
    event.preventDefault();
    goTo(at + step);
  };

  const views = shown?.views ?? {};
  const visible: TakeViewName[] = mode === "all" ? [...TAKE_VIEWS] : [mode];
  const figures = shown === null ? [] : figureRows(shown);
  const stored = views.stored;
  const warnings = isPicture(stored) ? (stored.warnings ?? []) : [];
  const recordProblem = isPicture(stored) && typeof stored.problem === "string" ? stored.problem : null;
  // Whether the pictures on screen are of another frame than the slider stands at.
  const behind = shown !== null && shown.frame !== at;
  const framingProblem = checked !== null && "problem" in checked ? checked.problem : null;

  return (
    <div ref={root} tabIndex={-1} className="settings-content-body take-screen" role="region" aria-label={`Take ${take}`}>
      <div className="take-top">
        <button type="button" className="settings-quiet" onClick={onBack}>
          Back to the cameras
        </button>
        <span className="take-name">
          Take <span className="calib-rect-camera">{take}</span>
        </span>
      </div>
      {/* One line that says what is shown and what it rests on: the backend's own sentence. */}
      <p className="calib-notice" role="status">
        {shown !== null ? shown.headline : description.kind === "error" ? "This take could not be read." : "Reading the take…"}
      </p>
      {description.kind === "error" && (
        <>
          <p className="settings-note tone-warning">Take unavailable: {description.message}</p>
          <div className="settings-actions">
            <button type="button" className="settings-quiet" onClick={readAgain}>
              Read again
            </button>
          </div>
        </>
      )}
      {description.kind === "loaded" && row === null && <p className="settings-note tone-warning">This take holds no camera video with frame times, so there is nothing to look through.</p>}
      {description.kind === "loaded" && row !== null && (
        <>
          <div className="take-choice">
            <label htmlFor={`${id}-camera`}>Camera</label>
            <select id={`${id}-camera`} className="settings-input take-wide-input" value={row.camera} onChange={(event) => chooseCamera(event.target.value)}>
              {rows.map((candidate) => (
                <option key={candidate.camera} value={candidate.camera}>
                  {candidate.camera}
                </option>
              ))}
            </select>
            {framed && (
              <>
                <label htmlFor={`${id}-role`}>This video is the station's</label>
                <select id={`${id}-role`} className="settings-input take-wide-input" value={role ?? ""} aria-describedby={`${id}-role-help`} onChange={(event) => setRoles((current) => ({ ...current, [row.camera]: event.target.value === "" ? null : event.target.value }))}>
                  <option value="">not chosen</option>
                  {Object.keys(ROLE_LABELS).map((candidate) => (
                    <option key={candidate} value={candidate}>
                      {roleName(candidate)}
                      {(description.value.lenses[candidate] ?? null) === null ? " (no calibration in this take)" : ""}
                    </option>
                  ))}
                </select>
              </>
            )}
          </div>
          {framed && (
            <p className="settings-note" id={`${id}-role-help`}>
              {row.role_told_by === "take"
                ? "The take's session holds a calibration made for this camera, which is how its role is known."
                : row.role_told_by === "station"
                  ? "Nothing in the take's session names this camera: the role is the one the station gives it now. Change it if the camera filled another role when the take was recorded."
                  : role === null
                    ? "Nothing tells which of the station's cameras this video is from. Choose one to see it corrected."
                    : "Nothing in the take or the station names this camera: the role is the one chosen here."}
            </p>
          )}
          <fieldset className="calib-rect-view take-mode">
            <legend>Show</legend>
            {(["all", ...TAKE_VIEWS] as Mode[]).map((choice) => (
              <label key={choice} className="settings-check">
                <input type="radio" name={`${id}-mode`} checked={mode === choice} onChange={() => setMode(choice)} />
                {MODE_LABELS[choice]}
              </label>
            ))}
          </fieldset>
          {/* The pictures of the last answer stay while the next frame is on its way, marked as busy and not as stale. */}
          <div className={`take-views${mode === "all" ? "" : " take-views--alone"}`} role="group" aria-label="Views of the frame" aria-busy={loading}>
            {shown === null ? <p className="settings-note">{failure === null ? "Reading the frame…" : ""}</p> : visible.map((name) => <ViewTile key={name} name={name} view={views[name]} shown={shown} alone={mode !== "all"} />)}
          </div>
          {failure !== null && (
            <p className="settings-note tone-warning" role="alert">
              The frame could not be shown: {ended(failure)}
            </p>
          )}
          <div className="take-scrub" role="group" aria-label="Frame">
            {/* Marked held at the ends, never disabled: the button keeps keyboard focus when it reaches one. */}
            <button type="button" className="settings-quiet" aria-disabled={at === 0} onClick={() => goTo(at - 1)}>
              Previous frame
            </button>
            <input
              className="take-scrub-slider"
              type="range"
              min={0}
              max={last}
              step={1}
              value={at}
              aria-label="Frame"
              aria-valuetext={`Frame ${at}, last frame ${last}`}
              aria-describedby={`${id}-keys`}
              onChange={(event) => goTo(Number(event.target.value))}
              onKeyDown={onSliderKey}
            />
            <button type="button" className="settings-quiet" aria-disabled={at === last} onClick={() => goTo(at + 1)}>
              Next frame
            </button>
            <output className="take-scrub-where" aria-live="off">
              {shown === null ? `Frame ${at}, last frame ${last}` : `Frame ${shown.frame}, last frame ${Math.max(0, shown.frames - 1)} · ${seconds(shown.time_s)} of ${seconds(shown.duration_s)}`}
              {behind ? ` · reading frame ${at}…` : ""}
            </output>
          </div>
          <p className="settings-note" id={`${id}-keys`}>
            With the slider in focus, the arrow keys step one frame, Shift with an arrow {SHIFT_STEP_FRAMES} frames, Page Up and Page Down one second, and Home and End go to the first and last frame. Frames are numbered from 0, as in the take's
            files; the time is counted from the camera's first frame.
          </p>
          {/* What the views amount to beside what shapes the third of them, so a change and its figures are seen together. */}
          <div className="take-below">
            <div className="take-below-figures">
              {figures.length > 0 && (
                <dl className="kv-list calib-figures take-figures" aria-label="Figures of the views">
                  {figures.map(([label, value]) => (
                    <div key={label}>
                      <dt>{label}</dt>
                      <dd>{value}</dd>
                    </div>
                  ))}
                </dl>
              )}
              {recordProblem !== null && <p className="settings-note tone-warning">{asSentence(recordProblem)} Its figures are not shown.</p>}
              {warnings.length > 0 && (
                <>
                  <p className="settings-note tone-warning">The planner warns of the stored framing:</p>
                  <ul className="calib-reasons" aria-label="What the planner warns of in the stored framing">
                    {warnings.map((warning, index) => (
                      <li key={`${index}:${warning}`}>{asSentence(warning)}</li>
                    ))}
                  </ul>
                </>
              )}
            </div>
            {framed && framing !== null && (
              <fieldset className="take-framing">
                <legend>Stored framing</legend>
                <p className="settings-note">
                  The picture a corrected copy of this take is written in, and what the third view shows.{" "}
                  {startedFrom?.saved === true
                    ? `These values start from what is saved for the ${roleName(startedFrom.role ?? "")} on this station.`
                    : `These values start from what a copy gets when nothing is chosen.${startedFrom?.statedMatrix === true ? ` What is saved for the ${roleName(startedFrom.role ?? "")} states its camera matrix, which is not carried over here.` : ""}`}
                </p>
                <div className="settings-fields calib-rect-fields">
                  <label htmlFor={`${id}-width`}>Width (px)</label>
                  <input id={`${id}-width`} className="settings-input" type="number" inputMode="numeric" min="2" step="2" value={framing.width} onChange={(event) => setFraming({ ...framing, width: event.target.value })} />
                  <label htmlFor={`${id}-height`}>Height (px)</label>
                  <input id={`${id}-height`} className="settings-input" type="number" inputMode="numeric" min="2" step="2" value={framing.height} onChange={(event) => setFraming({ ...framing, height: event.target.value })} />
                  <label htmlFor={`${id}-balance`}>Balance</label>
                  <div className="calib-rect-balance">
                    <input
                      id={`${id}-balance`}
                      type="range"
                      min="0"
                      max="1"
                      step={BALANCE_STEP}
                      value={framing.balance}
                      aria-describedby={`${id}-balance-ends`}
                      aria-valuetext={framing.balance.toFixed(2)}
                      onChange={(event) => setFraming({ ...framing, balance: Number(event.target.value) })}
                    />
                    <output htmlFor={`${id}-balance`}>{framing.balance.toFixed(2)}</output>
                    <div className="calib-rect-ends" id={`${id}-balance-ends`}>
                      <span>0: only pixels the camera supplies</span>
                      <span>1: the whole field of view</span>
                    </div>
                  </div>
                  <label htmlFor={`${id}-scale`}>Field-of-view scale</label>
                  <input id={`${id}-scale`} className="settings-input" type="number" inputMode="decimal" min="0.05" step="0.05" value={framing.fovScale} onChange={(event) => setFraming({ ...framing, fovScale: event.target.value })} />
                </div>
                <label className="settings-check">
                  <input type="checkbox" checked={framing.allowBorder} onChange={(event) => setFraming({ ...framing, allowBorder: event.target.checked })} />
                  Allow borders
                </label>
                <p className="settings-note tone-warning" role="status">
                  {framingProblem === null ? "" : `${framingProblem} The views stay as they were until it is put right.`}
                </p>
              </fieldset>
            )}
          </div>
          <CopyPanel controlToken={controlToken} backend={backend} copy={copy} description={description.value} roles={roles} onRole={(name, next) => setRoles((current) => ({ ...current, [name]: next }))} framing={checked} inspected={row.camera} />
        </>
      )}
    </div>
  );
}
