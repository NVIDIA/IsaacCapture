// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The rectification tool: for each camera role, how its picture is corrected into an ideal pinhole picture, tried
 * on one picture before it is saved.
 *
 * The dialog plans nothing. The backend plans a correction from the installed calibration and the values on a
 * card, and refuses in its own words what cannot be planned; the dialog shows that and saves the operator's
 * choice. Saving changes no picture of the run in progress: the camera bridge reads its correction when the
 * capture stack starts, so each card says what this run applies beside what is saved. Whether a saved choice
 * takes effect at the next start is the backend's word, camera by camera: the bridge corrects only the cameras
 * the launcher bridges, and the capture stack does not start on a choice whose calibration cannot be used.
 *
 * Every role's plan is saved in one request, so the choices are held here until then, and closing over unsaved
 * ones asks first. A role that is switched off is saved with its geometry, which keeps it for the day the role
 * is switched on.
 *
 * The tool also opens a kept take: to look through it frame by frame and to write its corrected copy
 * (TakeTools.tsx, TakeInspection.tsx). An open take takes the place of the camera cards, which keep what they
 * hold until the operator comes back to them.
 */
import { useCallback, useEffect, useId, useReducer, useRef, useState, type ClipboardEvent } from "react";
import { RectificationRefusal, fetchCalibrationFiles, fetchRectification, jpegDataUrl, missingControlToken, previewRectification, reasonSentence, saveRectificationPlans, whenCalibrated } from "./calibrationApi";
import {
  lensModelName,
  type CalibrationDialogProps,
  type CalibrationFile,
  type RectificationApplied,
  type RectificationCamera,
  type RectificationGeometry,
  type RectificationListing,
  type RectificationPlan,
  type RectificationPlanChange,
  type RectificationPreview,
  type RectificationPreviewRequest,
} from "./calibrationTypes";
import { sentence } from "./sentence";
import { ROLE_LABELS, SettingsHttpError } from "./settingsApi";
import { LoadState, errorMessage, useEscapeToClose, useModalFocus, type Loaded } from "./settingsParts";
import { TakeScreen } from "./TakeInspection";
import { REAL_TAKE_BACKEND, TakeToolsCard, useCopyJob, type TakeBackend } from "./TakeTools";

/** The calls the dialog makes; the page uses the real ones and tests pass fakes. */
export interface RectificationBackend {
  /** Reads each camera role's calibration, its saved plan and what this run applies to it. */
  list: (controlToken: string, signal: AbortSignal) => Promise<RectificationListing>;
  /** Reads the calibration files the station keeps: the error and the date of the one a correction rests on. */
  files: (controlToken: string, signal: AbortSignal) => Promise<CalibrationFile[]>;
  /** Plans one role's correction with the values given and renders a picture before and after. */
  preview: (controlToken: string, request: RectificationPreviewRequest, signal: AbortSignal) => Promise<RectificationPreview>;
  /** Saves every role's plan and answers with the listing as it then stands. */
  save: (controlToken: string, change: RectificationPlanChange) => Promise<RectificationListing>;
}

/** The backend's own routes; the dialog uses these unless a test passes fakes. */
export const REAL_RECTIFICATION_BACKEND: RectificationBackend = { list: fetchRectification, files: fetchCalibrationFiles, preview: previewRectification, save: saveRectificationPlans };

/** What the page gives the rectification tool. */
export interface RectificationDialogProps extends CalibrationDialogProps {
  /** The calls the dialog makes; the real routes unless a test passes fakes. */
  backend?: RectificationBackend;
  /** The calls its take tools make; the real routes unless a test passes fakes. */
  takeBackend?: TakeBackend;
}

/** How far one arrow key moves the balance: a hundredth is finer than the planner's result changes visibly. */
const BALANCE_STEP = 0.01;

/** What the page says wherever a saved choice waits for the capture stack. */
const TAKES_EFFECT = "takes effect when the capture stack is next started";

/** What a card says of a camera the launcher's report does not list: the camera bridge is what corrects a picture. */
const NOT_BRIDGED = "The camera bridge does not carry this camera in this run, so a saved correction is not applied to it.";

/** Why Preview is held for a camera the backend has no picture to correct of, and what gives it one. */
const NO_PICTURE =
  "No picture to preview with: there is no live picture of this camera as it is received, and no recorded take that holds its picture uncorrected. Record a take with the capture stack started without rectification.";

/** One role's controls as the operator left them. Numbers that are typed are held as typed. */
interface PlanForm {
  /** Whether the role's picture is to be corrected. */
  enabled: boolean;
  /** The corrected picture's width in pixels. */
  width: string;
  /** The corrected picture's height in pixels. */
  height: string;
  /** How much of the camera's view is kept, from 0 to 1. */
  balance: number;
  /** The scale on the field of view. */
  fovScale: string;
  /** Whether output pixels with no source pixel are allowed. */
  allowBorder: boolean;
  /** Whether the corrected camera's matrix is stated outright, in place of a view fitted from the balance and the scale. */
  stated: boolean;
  /** The stated matrix's focal length along x, in pixels of the output size, as typed. Empty until the operator
   * enters the station's own: the page offers no value for any of the four. */
  fx: string;
  /** Its focal length along y, as typed. */
  fy: string;
  /** Its principal point across, as typed. */
  cx: string;
  /** Its principal point down, as typed. */
  cy: string;
  /** How many times larger the correction is made before the bridge shrinks it to the output size, as typed. */
  oversample: string;
}

/** The four numbers of a stated camera matrix: the planner takes no skew and no other last row than 0 0 1. */
export interface StatedMatrix {
  /** Focal length along x, in pixels. */
  fx: number;
  /** Focal length along y, in pixels. */
  fy: number;
  /** Principal point across, in pixels. */
  cx: number;
  /** Principal point down, in pixels. */
  cy: number;
}

/**
 * A stated camera matrix read out of pasted text: four numbers are fx, fy, cx, cy; nine are the matrix row by
 * row, whatever brackets and commas stand between them. Null for text that is neither, which is then pasted as
 * typed; the reason for a matrix a stated view cannot have.
 */
export function statedMatrixFromText(text: string): StatedMatrix | { problem: string } | null {
  const numbers = (text.match(/[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g) ?? []).map(Number);
  if (numbers.length === 4) return { fx: numbers[0], fy: numbers[1], cx: numbers[2], cy: numbers[3] };
  if (numbers.length !== 9) return null;
  const [fx, skew, cx, lower, fy, cy, ...last] = numbers;
  // Dropping a skew or a perspective row without a word would correct with another camera than the one pasted.
  if (skew !== 0 || lower !== 0 || last.join(" ") !== "0 0 1") return { problem: "that matrix has a skew, or a last row other than 0 0 1, which a stated view cannot have" };
  return { fx, fy, cx, cy };
}

/** A role in the operator's words; one this page has no label for is shown as the backend named it. */
function roleName(role: string): string {
  return ROLE_LABELS[role] ?? role;
}

/** Several cameras named in one sentence, by role: "A", "A and B", "A, B and C". */
function rolesNamed(cameras: RectificationCamera[]): string {
  const names = cameras.map((camera) => roleName(camera.role));
  return names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** A width and a height the backend sent, or null when it sent anything else there. */
function sizeOf(value: unknown): [number, number] | null {
  return Array.isArray(value) && value.length === 2 && value.every((side) => typeof side === "number") ? [value[0], value[1]] : null;
}

/** A size as the operator reads it; null without one. */
function sizeWords(value: unknown): string | null {
  const size = sizeOf(value);
  return size === null ? null : `${size[0]} × ${size[1]} px`;
}

/** A number as short as it reads exactly, so a scale of 1 is not shown as 1.000. */
function plain(value: number, digits = 3): string {
  return String(Number(value.toFixed(digits)));
}

/** A share between 0 and 1 as a percentage. One too small to show a tenth of a percent must not read as none:
 * with borders not allowed, any at all is what the planner refuses. */
function percent(share: number): string {
  const hundredths = share * 100;
  return hundredths > 0 && hundredths < 0.1 ? "under 0.1%" : `${plain(hundredths, 1)}%`;
}

/** A field of view across and down, or null when the backend sent anything else there. */
function fieldOfViewWords(value: unknown): string | null {
  const angles = sizeOf(value);
  return angles === null ? null : `${angles[0].toFixed(1)}° across, ${angles[1].toFixed(1)}° down`;
}

/** Whether a role's installed calibration can be corrected with. */
function usable(camera: RectificationCamera): boolean {
  return camera.installed && camera.problems.length === 0;
}

/** The controls a card opens with: what is saved for the role, else the size its picture has now and no correction. */
function formOf(camera: RectificationCamera): PlanForm {
  const { plan } = camera;
  // Without a saved plan the corrected picture starts at the size the operator already sees the camera at.
  const size = plan?.output_size_wh ?? sizeOf(camera.applied?.output_size_wh) ?? sizeOf(camera.stream?.published_size_wh);
  const matrix = Array.isArray(plan?.K) ? plan.K : null;
  /** One entry of the saved matrix as text to type over; empty without a saved matrix. */
  const entry = (row: number, column: number): string => {
    const value = matrix?.[row]?.[column];
    return typeof value === "number" ? String(value) : "";
  };
  return {
    enabled: plan?.enabled === true,
    width: size === null ? "" : String(size[0]),
    height: size === null ? "" : String(size[1]),
    balance: plan?.balance ?? 0,
    fovScale: String(plan?.fov_scale ?? 1),
    allowBorder: plan?.allow_border === true,
    stated: matrix !== null,
    fx: entry(0, 0),
    fy: entry(1, 1),
    cx: entry(0, 2),
    cy: entry(1, 2),
    oversample: String(plan?.oversample ?? 1),
  };
}

/** The geometry a card's controls describe, or why the planner could not be given it. A first check only: the
 * planner checks these again and more (the balance's range, the oversample's limit), and its sentence is shown. */
function geometryOf(form: PlanForm): { geometry: RectificationGeometry } | { problem: string } {
  const size: [number, number] = [Number(form.width), Number(form.height)];
  // The video encoder takes only even sizes, and the planner refuses an odd or empty one.
  if (!size.every((side) => Number.isInteger(side) && side > 0 && side % 2 === 0)) return { problem: "the output width and height must be even, positive whole numbers" };
  const typedScale = Number(form.fovScale);
  // An empty field reads as 0, which is refused with the rest.
  const scaleReads = Number.isFinite(typedScale) && typedScale > 0;
  // A stated matrix is the whole view and the scale's field is held with it, so a scale that does not read
  // cannot be put right there and must not hold the card: the scale that changes nothing goes in its place.
  if (!scaleReads && !form.stated) return { problem: "the field-of-view scale must be a number above 0" };
  const scale = scaleReads ? typedScale : 1;
  const oversample = Number(form.oversample);
  // How large it may be depends on the output size, which is the planner's to say.
  if (!Number.isInteger(oversample) || oversample < 1) return { problem: "the oversample must be a whole number of at least 1" };
  let K: number[][] | null = null;
  if (form.stated) {
    // An empty field is no number: read as 0 it would be a principal point at the picture's corner.
    const [fx, fy, cx, cy] = [form.fx, form.fy, form.cx, form.cy].map((typed) => (typed.trim() === "" ? Number.NaN : Number(typed)));
    if (![fx, fy, cx, cy].every((value) => Number.isFinite(value)) || !(fx > 0) || !(fy > 0)) return { problem: "the stated camera matrix needs fx, fy, cx and cy as numbers, with fx and fy above 0" };
    K = [
      [fx, 0, cx],
      [0, fy, cy],
      [0, 0, 1],
    ];
  }
  return { geometry: { output_size_wh: size, balance: form.balance, fov_scale: scale, allow_border: form.allowBorder, K, oversample } };
}

/** Why a card's choice cannot be saved, or null when it can. A role that is switched off is saved as not
 * corrected, whatever its other controls hold. */
function saveProblem(form: PlanForm, camera: RectificationCamera): string | null {
  if (!form.enabled) return null;
  // The backend plans every entry it is sent, and nothing can be planned from this calibration.
  if (!usable(camera)) return "its calibration cannot be used, so its correction has to be switched off";
  const checked = geometryOf(form);
  return "problem" in checked ? checked.problem : null;
}

/** Whether a correction is saved for a role and switched on. */
function switchedOn(camera: RectificationCamera): boolean {
  return camera.plan !== null && camera.plan.enabled;
}

/**
 * What a card's controls would save for its role. Switched off, the role is sent with its geometry all the same:
 * the backend keeps it for the day the role is switched on. Null, which saves nothing for the role, while the
 * controls hold no geometry to send and nothing is saved for the role; for a role that is switched on the caller
 * rules that out before sending. Null is "remove" to the backend, so a switched-off role whose controls do not read
 * is sent what is saved for it, switched off: a half-typed field must not cost the role its saved values.
 */
function entryOf(form: PlanForm, camera: RectificationCamera): RectificationPlan | null {
  const checked = geometryOf(form);
  if ("problem" in checked) return !form.enabled && camera.plan !== null ? { ...camera.plan, enabled: false } : null;
  // A role with no controls and nothing saved holds only the size its card opened with: no choice of the operator's.
  if (!form.enabled && !usable(camera) && camera.plan === null) return null;
  return { enabled: form.enabled, ...checked.geometry };
}

/** Whether a card's controls would save anything other than what they opened with, which is what is saved. */
function unsaved(form: PlanForm, camera: RectificationCamera): boolean {
  // Controls that cannot be saved as they stand are a change the operator began.
  if (form.enabled && "problem" in geometryOf(form)) return true;
  return JSON.stringify(entryOf(form, camera)) !== JSON.stringify(entryOf(formOf(camera), camera));
}

/** The installed calibration a correction rests on, in one sentence, or why there is none. */
function calibrationWords(camera: RectificationCamera, file: CalibrationFile | undefined): string {
  const fileName = camera.intrinsics_file === "" ? "its intrinsics file" : camera.intrinsics_file;
  // The tools list has one entry for the head camera and one for the wrist cameras: name the one that makes this file.
  const tool = camera.role === "ego" ? "Headset calibration" : "Wrist camera calibration";
  if (!camera.installed) return `Not calibrated yet: ${fileName} is not installed. Calibrate this camera's lens with ${tool} first.`;
  const model = lensModelName(camera.model);
  const error = file?.quality?.rms_px;
  const facts = [
    // A file that cannot be read has no model either, and the reasons listed below say what is wrong with it.
    model !== null ? `${model} lens model` : camera.problems.length > 0 ? null : "it states no lens model",
    typeof error === "number" ? `error ${error.toFixed(2)} px` : null,
    typeof file?.calibrated_at === "string" ? `calibrated ${whenCalibrated(file.calibrated_at)}` : null,
  ].filter((fact) => fact !== null);
  return facts.length === 0 ? `${fileName} is installed.` : `Rests on ${fileName}: ${facts.join(", ")}.`;
}

/** What the launcher reported of a camera's stream, in one sentence; null when it reported no sizes. */
function streamWords(camera: RectificationCamera): string | null {
  const received = sizeWords(camera.stream?.source_size_wh);
  const published = sizeWords(camera.stream?.published_size_wh);
  if (received === null || published === null) return null;
  const divisor = camera.stream?.divisor;
  const divided = typeof divisor === "number" && divisor > 1;
  const output = sizeOf(camera.stream?.published_size_wh);
  // For a corrected stream the divisor is the correction's oversample: what the bridge shrinks by it is the
  // corrected picture, made that many times larger, and not the picture it receives.
  if (camera.applied !== null) return `The camera bridge receives ${received} and publishes ${published}${divided && output !== null ? `, corrected at ${output[0] * divisor} × ${output[1] * divisor} px and shrunk by ${divisor}` : ""}.`;
  return `The camera bridge receives ${received} and publishes ${published}${divided ? `, the picture divided by ${divisor}` : ""}.`;
}

/** The four numbers of a camera matrix the backend sent, in words; null when it sent anything but three rows of three numbers. */
function matrixWords(K: unknown): string | null {
  if (!Array.isArray(K) || K.length !== 3 || !K.every((row) => Array.isArray(row) && row.length === 3 && row.every((entry) => typeof entry === "number" && Number.isFinite(entry)))) return null;
  const [[fx, , cx], [, fy, cy]] = K as number[][];
  return `fx ${plain(fx, 1)}, fy ${plain(fy, 1)}, cx ${plain(cx, 1)}, cy ${plain(cy, 1)}`;
}

/** The correction this run applies to a camera, in one sentence. */
function appliedWords(applied: RectificationApplied): string {
  const size = sizeWords(applied.output_size_wh);
  // A stated matrix is the whole view: it has no balance and no scale, and saying none would read as a fitted
  // view with nothing chosen.
  const matrix = applied.explicit_K === true ? matrixWords(applied.K) : null;
  const chosen = [
    applied.explicit_K === true ? `stated camera matrix${matrix === null ? "" : `: ${matrix}`}` : null,
    typeof applied.balance === "number" ? `balance ${plain(applied.balance)}` : null,
    typeof applied.fov_scale === "number" ? `field-of-view scale ${plain(applied.fov_scale)}` : null,
    // Said only when the correction is made larger than it is published.
    typeof applied.oversample === "number" && applied.oversample > 1 ? `oversample ${applied.oversample}` : null,
  ].filter((part) => part !== null);
  const result = [fieldOfViewWords(applied.field_of_view_deg), typeof applied.outside_share === "number" ? `${percent(applied.outside_share)} of the picture without a source pixel` : null].filter((part) => part !== null);
  // The matrix has commas of its own, so what was chosen is set apart by semicolons once it is among them.
  const said = chosen.join(matrix === null ? ", " : "; ");
  return `Corrected in this run${size === null ? "" : ` to ${size}`}${chosen.length === 0 ? "" : ` (${said})`}${result.length === 0 ? "" : `: ${result.join(", ")}`}.`;
}

/** One sentence of a card on how what is saved stands to what this run applies, with the tone it is shown in. */
interface Standing {
  /** The sentence. */
  words: string;
  /** Whether it warns, confirms, or only informs. */
  tone: "warning" | "positive" | null;
}

/**
 * Whether this run's correction of a camera is what is saved and installed now, as notes for the operator. That
 * a saved choice takes effect at the next start is said only where the backend says it does: not for a camera
 * the bridge does not carry, nor for a choice the capture stack will not start with.
 */
function standingOf(camera: RectificationCamera, streamsReported: boolean): Standing[] {
  const { applied } = camera;
  const waits = camera.restart_needed;
  if (applied === null) {
    // Without the launcher's report nothing is known of this run, and the listing's own note says so once.
    if (!streamsReported) return [];
    const on = switchedOn(camera);
    // Said before a correction is saved too, so the switch is not taken for one that does something here. A
    // role with no camera says that instead.
    if (camera.stream === null && camera.camera !== null) return [{ words: NOT_BRIDGED, tone: on ? "warning" : null }];
    // A choice saved since the capture stack started has no bridge step yet to apply it.
    return on ? [{ words: `A correction is saved for this camera and not applied in this run.${waits ? ` It ${TAKES_EFFECT}.` : ""}`, tone: "warning" }] : [];
  }
  const notes: Standing[] = [];
  if (applied.plan_matches !== true) notes.push({ words: `What is saved for this camera is not what this run applies.${waits ? ` What is saved ${TAKES_EFFECT}.` : ""}`, tone: "warning" });
  if (applied.calibration_matches !== true) {
    // Only a correction that stays switched on is built again, from the calibration installed by then.
    const rebuilt = waits && switchedOn(camera) ? " The installed one is used when the capture stack is next started." : "";
    notes.push({ words: `The calibration installed now is not the one this run's correction was built from.${rebuilt}`, tone: "warning" });
  }
  return notes.length > 0 ? notes : [{ words: "This is what is saved, built from the calibration installed now.", tone: "positive" }];
}

/** What the planner says of a plan, as labelled figures. */
function figureRows(preview: RectificationPreview): Array<[string, string | null]> {
  const { figures } = preview;
  const density = figures.source_pixels_per_output_pixel;
  const point = sizeOf(figures.principal_point);
  const made = sizeWords(figures.table_size_wh);
  const oversampled = typeof figures.oversample === "number" && figures.oversample > 1;
  return [
    ["Without a source pixel", typeof figures.outside_share === "number" ? `${percent(figures.outside_share)} of the corrected picture` : null],
    ["Field of view", fieldOfViewWords(figures.field_of_view_deg)],
    // The size the correction is made at, beside the size it is published at: they differ by the oversample.
    ["Corrected at", oversampled && made !== null ? `${made}, then shrunk by ${figures.oversample} to the output size` : null],
    // Of the one pass that makes the corrected picture, before any shrinking: this is what the planner warns about.
    ["Source pixels per output pixel", typeof density?.centre === "number" && typeof density.worst === "number" ? `${density.centre.toFixed(2)} at the centre, ${density.worst.toFixed(2)} at the worst place` : null],
    ["Principal point", point === null ? null : `${plain(point[0], 1)}, ${plain(point[1], 1)} px`],
  ];
}

/** Where a preview's picture came from, as a sentence; null for a source this page has no words for. */
function sourceWords(source: unknown): string | null {
  if (source === "live") return "The picture is from the live camera.";
  if (source === "take") return "The picture is a frame of the newest recorded take that holds this camera's picture uncorrected: the backend has no live picture of it.";
  return null;
}

/** Why a preview could not be shown: the planner's refusal, or a request that failed. */
interface PreviewFailure {
  /** The geometry that was asked for, as text to compare the controls with. */
  key: string;
  /** The backend's reason. */
  message: string;
  /** Whether the planner refused the plan, in which case its sentence stands by itself. */
  refused: boolean;
}

/** One preview on screen, with the values it was made from. */
interface ShownPreview {
  /** The geometry it was asked for, as text to compare the controls with. */
  key: string;
  /** What the backend rendered and found. */
  reply: RectificationPreview;
}

/** The two pictures of a preview, the planner's figures and warnings, the oversample it suggests when the one
 * previewed is too small, and where the picture came from. `onOversample` takes the suggestion into the controls,
 * and `oversample` is what the control holds, as typed. */
function PreviewResult({ name, preview, stale, oversample, onOversample }: { name: string; preview: RectificationPreview; stale: boolean; oversample: string; onOversample: (oversample: number) => void }) {
  const { suggested_oversample: suggested, oversample: previewed } = preview.figures;
  // Offered only above the oversample these pictures were made with: at or below it there is nothing to gain.
  const offered = typeof suggested === "number" && suggested > (typeof previewed === "number" ? previewed : 1) ? suggested : null;
  // Whether the control already holds the suggestion: the pictures are then the ones that are behind.
  const taken = offered !== null && Number(oversample) === offered;
  // Each picture with its caption and, when the backend states it, its size.
  const tiles: Array<[string, string, string | null]> = [
    ["As received, with the area kept outlined", preview.tiles.received, sizeWords(preview.received_size_wh)],
    ["Corrected", preview.tiles.corrected, sizeWords(preview.corrected_size_wh)],
  ];
  const source = sourceWords(preview.source);
  return (
    <div className={`calib-rect-preview${stale ? " calib-rect-preview--stale" : ""}`} role="group" aria-label={`${name} preview`}>
      {/* Pictures left on screen after the controls moved would be taken for what the controls give. */}
      {stale && <p className="settings-note tone-warning">These pictures are of other values than the controls hold now. Preview again to see what the controls give.</p>}
      <div className="calib-tiles">
        {tiles.map(([caption, jpeg, size]) => (
          <figure key={caption} className="calib-tile">
            <img src={jpegDataUrl(jpeg)} alt={`${name}: ${caption.toLowerCase()}`} />
            <figcaption>{size === null ? caption : `${caption} · ${size}`}</figcaption>
          </figure>
        ))}
      </div>
      {source !== null && <p className="settings-note">{source}</p>}
      <dl className="kv-list calib-figures">
        {figureRows(preview)
          .filter(([, value]) => value !== null)
          .map(([label, value]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </div>
          ))}
      </dl>
      {preview.warnings.length > 0 && (
        <ul className="calib-reasons" aria-label={`${name}: what the planner warns of`}>
          {preview.warnings.map((warning, index) => (
            <li key={`${index}:${warning}`}>{reasonSentence(warning)}</li>
          ))}
        </ul>
      )}
      {offered !== null && (
        <p className="settings-note tone-warning calib-rect-suggest">
          The planner suggests an oversample of {offered} for this view.{" "}
          {/* Held, not removed, once it was taken: the button that was pressed keeps keyboard focus. */}
          <button type="button" className="settings-quiet" aria-disabled={taken} onClick={() => !taken && onOversample(offered)}>
            Set the oversample to {offered}
          </button>
        </p>
      )}
    </div>
  );
}

/** One camera role: the calibration its correction rests on, what this run applies, the controls, and a preview. */
function CameraCard({
  camera,
  streamsReported,
  file,
  filesFailure,
  form,
  onForm,
  changed,
  controlToken,
  preview,
}: {
  camera: RectificationCamera;
  /** Whether the backend holds the launcher's report of this run's streams, without which nothing is said of this run. */
  streamsReported: boolean;
  /** The station's entry for the role's intrinsics file; undefined when it lists none, or could not be read. */
  file: CalibrationFile | undefined;
  /** Why the station's calibration files could not be read, or null. */
  filesFailure: string | null;
  form: PlanForm;
  onForm: (form: PlanForm) => void;
  /** Whether the controls differ from what is saved. */
  changed: boolean;
  controlToken: string;
  preview: RectificationBackend["preview"];
}) {
  const id = useId();
  const name = roleName(camera.role);
  const canPlan = usable(camera);
  const checked = geometryOf(form);
  const problem = "problem" in checked ? checked.problem : null;
  const [shown, setShown] = useState<ShownPreview | null>(null);
  const [failure, setFailure] = useState<PreviewFailure | null>(null);
  const [rendering, setRendering] = useState(false);
  // The geometry to preview next, set by each press; null once a request has taken it.
  const wanted = useRef<RectificationGeometry | null>(null);
  // The request on its way. One at a time: a preview plans a correction and may decode a take.
  const flight = useRef<AbortController | null>(null);
  useEffect(
    () => () => {
      // A card that is gone shows nothing: the request is abandoned and nothing follows it.
      wanted.current = null;
      flight.current?.abort();
    },
    [],
  );

  /** Send the geometry asked for last, and when it answers either show it or go on to a newer one. */
  const send = () => {
    const geometry = wanted.current;
    if (geometry === null) return;
    wanted.current = null;
    const controller = new AbortController();
    flight.current = controller;
    setRendering(true);
    /** Take one answer, unless the card is gone or the operator has asked for other values meanwhile. */
    const settle = (outcome: { reply: RectificationPreview } | { failure: PreviewFailure }) => {
      if (controller.signal.aborted) return;
      flight.current = null;
      // An answer for values the operator has moved on from is never shown: the newer request is sent instead.
      if (wanted.current !== null) return send();
      setRendering(false);
      if ("reply" in outcome) {
        setShown({ key: JSON.stringify(geometry), reply: outcome.reply });
        setFailure(null);
      } else {
        // Pictures of an earlier plan left beside a refusal would be taken for what these values give.
        setShown(null);
        setFailure(outcome.failure);
      }
    };
    preview(controlToken, { role: camera.role, ...geometry }, controller.signal).then(
      (reply) => settle({ reply }),
      (error: unknown) => settle({ failure: { key: JSON.stringify(geometry), message: errorMessage(error), refused: error instanceof SettingsHttpError && error.status === 409 } }),
    );
  };

  const noPicture = camera.preview_source === null;
  // Why a preview cannot be asked for, or null: values the planner cannot be given, or no picture to try them on.
  // The second follows the backend's own refusal of such a preview, which a held button never gets to show. A
  // camera corrected in this run has a live picture, and takes of it, that are no use here: they are corrected.
  const held = problem !== null ? sentence(`${problem}.`) : noPicture ? NO_PICTURE : null;
  /** Preview the values on the card; while one is on its way, the newest values wait for it to answer. */
  const ask = () => {
    if (held !== null || !("geometry" in checked)) return;
    wanted.current = checked.geometry;
    if (flight.current === null) send();
  };

  const explicit = form.stated;
  // Why the text pasted last into the matrix could not be taken, or null.
  const [pasteProblem, setPasteProblem] = useState<string | null>(null);
  /** Take a whole matrix pasted into any of its four fields; a single number is pasted as typed. */
  const pasteMatrix = (event: ClipboardEvent<HTMLElement>) => {
    const read = statedMatrixFromText(event.clipboardData.getData("text"));
    if (read === null) return;
    event.preventDefault();
    if ("problem" in read) return setPasteProblem(read.problem);
    setPasteProblem(null);
    onForm({ ...form, fx: String(read.fx), fy: String(read.fy), cx: String(read.cx), cy: String(read.cy) });
  };
  const standing = standingOf(camera, streamsReported);
  const stream = streamWords(camera);
  // The values on the card as a preview is keyed by them; null while they could not be planned with.
  const current = "geometry" in checked ? JSON.stringify(checked.geometry) : null;
  // Whether the pictures on screen are of other values than the controls hold now.
  const stale = shown !== null && shown.key !== current;
  // A refusal is the planner's word on the values it was asked for: once the controls hold others it is let go of.
  if (failure !== null && failure.key !== current) setFailure(null);
  /** One number field, typed. */
  const numberField = (key: "width" | "height" | "fovScale" | "oversample" | "fx" | "fy" | "cx" | "cy", label: string, min: string | undefined, step: string, disabled = false) => (
    <>
      <label htmlFor={`${id}-${key}`}>{label}</label>
      <input
        id={`${id}-${key}`}
        className="settings-input"
        type="number"
        inputMode={key === "width" || key === "height" || key === "oversample" ? "numeric" : "decimal"}
        min={min}
        step={step}
        value={form[key]}
        disabled={disabled}
        aria-describedby={`${id}-why`}
        onChange={(event) => onForm({ ...form, [key]: event.target.value })}
      />
    </>
  );
  return (
    <section className="settings-card calib-rect-card" aria-label={name}>
      <div className="calib-rect-head">
        <h3>
          {name}
          {camera.camera !== null && (
            <>
              {" — "}
              <span className="calib-rect-camera">{camera.camera}</span>
            </>
          )}
        </h3>
        {changed && <span className="calib-rect-unsaved">Not saved</span>}
      </div>
      <ul className="calib-rect-facts" aria-label={`${name}: what its correction rests on`}>
        {camera.camera === null && <li>No camera is assigned to this role on the station in use.</li>}
        <li className={camera.installed ? undefined : "tone-warning"}>
          {calibrationWords(camera, file)}
          {camera.installed && filesFailure !== null && ` Its error and date could not be read: ${filesFailure}.`}
        </li>
        {stream !== null && <li>{stream}</li>}
        {/* Whether a camera is corrected is the launcher's to say: without its report neither is claimed. */}
        {camera.applied !== null ? <li>{appliedWords(camera.applied)}</li> : streamsReported && <li>Not corrected in this run: its picture is shown and recorded as it is received.</li>}
        {standing.map(({ words, tone }) => (
          <li key={words} className={tone === null ? undefined : `tone-${tone}`}>
            {words}
          </li>
        ))}
      </ul>
      {camera.installed && camera.problems.length > 0 && (
        <>
          <p className="settings-note tone-warning">This calibration cannot be corrected with:</p>
          <ul className="calib-reasons" aria-label={`Why ${name} cannot be corrected`}>
            {camera.problems.map((reason, index) => (
              // The backend's reasons start in lower case, to follow its own lead-in elsewhere; here each stands alone.
              <li key={`${index}:${reason}`}>{reasonSentence(reason)}</li>
            ))}
          </ul>
        </>
      )}
      {/* Of what is saved, not of the controls: seen without a preview, and still there once the capture stack applies it. */}
      {camera.warnings.length > 0 && (
        <>
          <p className="settings-note tone-warning">The planner warns of the correction saved for this camera:</p>
          <ul className="calib-reasons" aria-label={`${name}: what the planner warns of in what is saved`}>
            {camera.warnings.map((warning, index) => (
              <li key={`${index}:${warning}`}>{reasonSentence(warning)}</li>
            ))}
          </ul>
        </>
      )}
      {/* The calibration is sound and the controls stay: it is the saved choice the planner refuses, in its words. */}
      {camera.plan_problem !== null && (
        <p className="settings-note tone-warning">
          {`The planner refuses the correction saved for this camera: ${camera.plan_problem.replace(/\.$/, "")}.${camera.stream !== null ? " The capture stack will not start with it." : ""} Change it and save, or switch it off.`}
        </p>
      )}
      {/* A role that cannot be planned keeps only the switch, and only while a correction is saved for it or
          switched on: that is all there is left to change, and the capture stack will not start until it is. */}
      {(canPlan || form.enabled || switchedOn(camera)) && (
        <div className="calib-rect-controls" role="group" aria-label={`${name}: correction`}>
          <label className="settings-check">
            <input type="checkbox" checked={form.enabled} onChange={(event) => onForm({ ...form, enabled: event.target.checked })} />
            Correct this camera's picture
          </label>
          {/* The launcher plans, and stops on, only the cameras it bridges; the save is refused for any camera. */}
          {!canPlan && form.enabled && (
            <p className="settings-note tone-warning">{`A correction is switched on for this camera, but its calibration cannot be used${camera.stream !== null ? ": the capture stack will not start with it" : ""}. Switch it off, or calibrate the lens again.`}</p>
          )}
          {canPlan && (
            <>
              <div className="settings-fields calib-rect-fields">
                {numberField("width", "Output width (px)", "2", "2")}
                {numberField("height", "Output height (px)", "2", "2")}
                <label htmlFor={`${id}-balance`}>Balance</label>
                <div className="calib-rect-balance">
                  <input
                    id={`${id}-balance`}
                    type="range"
                    min="0"
                    max="1"
                    step={BALANCE_STEP}
                    value={form.balance}
                    disabled={explicit}
                    aria-describedby={`${id}-balance-ends`}
                    aria-valuetext={form.balance.toFixed(2)}
                    onChange={(event) => onForm({ ...form, balance: Number(event.target.value) })}
                  />
                  <output htmlFor={`${id}-balance`}>{form.balance.toFixed(2)}</output>
                  <div className="calib-rect-ends" id={`${id}-balance-ends`}>
                    <span>0: only pixels the camera supplies</span>
                    <span>1: the whole field of view</span>
                  </div>
                </div>
                {numberField("fovScale", "Field-of-view scale", "0.05", "0.05", explicit)}
                {numberField("oversample", "Oversample", "1", "1")}
              </div>
              <p className="settings-note">A field-of-view scale above 1 widens the corrected view, and one below 1 narrows it.</p>
              <p className="settings-note">
                With an oversample above 1 the correction is made that many times larger each way, and the camera bridge shrinks it to the output size: fine texture then does not shimmer where the corrected picture is much smaller than the
                camera's. The output size stays the size that is published and recorded.
              </p>
              <fieldset className="calib-rect-view">
                <legend>View</legend>
                <label className="settings-check">
                  <input type="radio" name={`${id}-view`} checked={!form.stated} onChange={() => onForm({ ...form, stated: false })} />
                  Fitted from the balance and the field-of-view scale
                </label>
                <label className="settings-check">
                  <input type="radio" name={`${id}-view`} checked={form.stated} onChange={() => onForm({ ...form, stated: true })} />
                  Stated camera matrix
                </label>
              </fieldset>
              {form.stated && (
                // The matrix is the station's own: nothing is filled in for it, and Preview and Save wait for all four.
                <div className="calib-rect-matrix" role="group" aria-label={`${name}: stated camera matrix`} onPaste={pasteMatrix}>
                  <div className="settings-fields calib-rect-fields">
                    {numberField("fx", "fx (px)", undefined, "any")}
                    {numberField("fy", "fy (px)", undefined, "any")}
                    {numberField("cx", "cx (px)", undefined, "any")}
                    {numberField("cy", "cy (px)", undefined, "any")}
                  </div>
                  <p className="settings-note">
                    The corrected camera's focal lengths and principal point, in pixels of the output size above. The matrix has no skew and its last row is 0 0 1. Paste four numbers (fx fy cx cy) or a whole 3 × 3 matrix into any of the
                    fields. The balance and the field-of-view scale do not apply to a stated matrix.
                  </p>
                  {pasteProblem !== null && (
                    <p className="settings-note tone-warning" role="alert">
                      Not pasted: {pasteProblem}.
                    </p>
                  )}
                </div>
              )}
              <label className="settings-check">
                <input type="checkbox" checked={form.allowBorder} onChange={(event) => onForm({ ...form, allowBorder: event.target.checked })} />
                Allow borders
              </label>
              <p className="settings-note">Off, a plan that would leave part of the corrected picture without a source pixel is refused. On, that part stays empty.</p>
              <div className="settings-actions">
                {/* Marked busy, not disabled, while a preview renders: a disabled button gives up keyboard focus,
                    and a press meanwhile asks for the values as they are by then. */}
                <button type="button" className="settings-quiet" aria-busy={rendering} aria-disabled={held !== null} aria-describedby={`${id}-why`} onClick={ask}>
                  {rendering ? "Rendering…" : "Preview"}
                </button>
                <span className="settings-note tone-warning" id={`${id}-why`} role="status">
                  {held}
                </span>
              </div>
              {failure !== null && (
                <p className="settings-note tone-warning" role="alert">
                  {failure.refused ? reasonSentence(failure.message) : `The preview could not be rendered: ${failure.message}`}
                </p>
              )}
              {shown !== null && <PreviewResult name={name} preview={shown.reply} stale={stale} oversample={form.oversample} onOversample={(oversample) => onForm({ ...form, oversample: String(oversample) })} />}
            </>
          )}
        </div>
      )}
    </section>
  );
}

/** Where the save of the plans stands. */
type SaveState =
  | { kind: "idle" }
  | { kind: "busy" }
  /** Saved; the listing the save answered with says what becomes of it. */
  | { kind: "saved" }
  /** Refused or failed; `role` is the camera role the refusal is about, when that is known. */
  | { kind: "refused"; message: string; role: string | null };

/** The role a refused save is about; null when the refusal names none and it cannot be told. */
function refusedRole(error: unknown, change: RectificationPlanChange): string | null {
  if (error instanceof RectificationRefusal && error.role !== null) return error.role;
  // Only a role that is switched on is planned, and a conflict is what the planner's refusal comes as: with one
  // such role in the request, the refusal is about that one.
  const planned = Object.entries(change.cameras).filter(([, plan]) => plan !== null && plan.enabled);
  return error instanceof SettingsHttpError && error.status === 409 && planned.length === 1 ? planned[0][0] : null;
}

/** What a save came to, read from the listing it answered with: which cameras' choices wait for the capture
 * stack, or why what is saved is not applied, or that it is what this run applies already. */
function savedWords(listing: RectificationListing): string {
  const waiting = listing.cameras.filter((camera) => camera.restart_needed);
  if (waiting.length > 0) return `✓ Saved. What is saved for ${rolesNamed(waiting)} ${TAKES_EFFECT}.`;
  // Without the launcher's report nothing can be said of this run; the listing's note says so.
  if (!listing.streams_reported) return "✓ Saved.";
  const unbridged = listing.cameras.filter((camera) => switchedOn(camera) && camera.stream === null);
  if (unbridged.length > 0) return `✓ Saved. The camera bridge does not carry ${rolesNamed(unbridged)} in this run, so what is saved for ${unbridged.length === 1 ? "it" : "them"} is not applied.`;
  return "✓ Saved. It is what this run applies.";
}

/** Choose, try and save how each camera's picture is corrected when the capture stack next starts. No call of
 * this tool carries the operator's name, so it asks for the control token alone. */
export function RectificationDialog({ onClose, controlToken, backend = REAL_RECTIFICATION_BACKEND, takeBackend = REAL_TAKE_BACKEND }: RectificationDialogProps) {
  const dialogRef = useModalFocus(true);
  const id = useId();
  const missing = missingControlToken(controlToken);
  const [listing, setListing] = useState<Loaded<RectificationListing>>({ kind: "loading" });
  // The station's calibration files, read beside the listing: the listing names each role's file, not how good it is.
  const [files, setFiles] = useState<Loaded<CalibrationFile[]>>({ kind: "loading" });
  // Each role's controls as the operator left them, by role.
  const [forms, setForms] = useState<Record<string, PlanForm>>({});
  // Bumped when the operator asks for the listing again after it could not be read.
  const [reads, readAgain] = useReducer((n: number) => n + 1, 0);
  const [save, setSave] = useState<SaveState>({ kind: "idle" });
  // Whether the header is asking to discard what is unsaved instead of offering Close.
  const [confirming, setConfirming] = useState(false);
  const closeButton = useRef<HTMLButtonElement>(null);
  const keepButton = useRef<HTMLButtonElement>(null);
  const { list, files: loadFiles } = backend;
  // The kept take being looked through, which takes the place of the camera cards; null while they are shown.
  const [openTake, setOpenTake] = useState<string | null>(null);
  // Whether a take was open just before: the control that led to it then takes keyboard focus back.
  const [returnedFromTake, setReturnedFromTake] = useState(false);
  // The backend's corrected copy, read here so it is known on the cards and on the take's screen alike.
  const copyJob = useCopyJob(controlToken, takeBackend);
  /** Go back from a take to the camera cards. */
  const closeTake = useCallback(() => {
    setOpenTake(null);
    setReturnedFromTake(true);
  }, []);

  const cameras = listing.kind === "loaded" ? listing.value.cameras : [];
  /** One role's controls; what is saved for it until the operator touches them. */
  const formFor = (camera: RectificationCamera): PlanForm => forms[camera.role] ?? formOf(camera);
  const changedRoles = cameras.filter((camera) => unsaved(formFor(camera), camera));
  const dirty = changedRoles.length > 0;

  /** Close, or ask first while a choice is unsaved. */
  const requestClose = useCallback(() => {
    if (dirty) setConfirming(true);
    else onClose();
  }, [dirty, onClose]);
  /** Answer the question with the choice that loses nothing. */
  const keepEditing = useCallback(() => setConfirming(false), []);
  // Escape asks to close like the button does; over the question it answers "keep editing", never "discard".
  // From a take it goes back to the cameras: one step, as it was one step to get there.
  useEscapeToClose(true, confirming ? keepEditing : openTake !== null ? closeTake : requestClose);
  // A save that lands while the question is up leaves it nothing to ask about.
  if (confirming && !dirty) setConfirming(false);
  useEffect(() => {
    if (!confirming) return;
    // The question replaces Close in the header: focus goes to its safe answer, and afterwards back to where the
    // operator was, or to Close when that control is gone.
    const previous = document.activeElement;
    keepButton.current?.focus();
    return () => {
      if (previous instanceof HTMLElement && previous.isConnected && previous !== document.body) previous.focus();
      else closeButton.current?.focus();
    };
  }, [confirming]);

  useEffect(() => {
    if (controlToken === null) return;
    const controller = new AbortController();
    setListing({ kind: "loading" });
    list(controlToken, controller.signal).then(
      (value) => {
        if (controller.signal.aborted) return;
        setListing({ kind: "loaded", value });
        setForms(Object.fromEntries(value.cameras.map((camera) => [camera.role, formOf(camera)])));
      },
      (error: unknown) => {
        if (!controller.signal.aborted) setListing({ kind: "error", message: errorMessage(error) });
      },
    );
    return () => controller.abort();
  }, [controlToken, list, reads]);

  useEffect(() => {
    if (controlToken === null) return;
    const controller = new AbortController();
    loadFiles(controlToken, controller.signal).then(
      (value) => {
        if (!controller.signal.aborted) setFiles({ kind: "loaded", value });
      },
      (error: unknown) => {
        // The cards work without the files: only a calibration's error and date go unsaid.
        if (!controller.signal.aborted) setFiles({ kind: "error", message: errorMessage(error) });
      },
    );
    return () => controller.abort();
  }, [controlToken, loadFiles, reads]);

  useEffect(() => {
    // A control that was pressed can go with what it did: the button that read the listing again, a switch on a
    // card that has nothing left to switch. Keyboard focus then falls to the page behind, and the dialog takes
    // it back.
    if (document.activeElement === document.body) dialogRef.current?.focus();
  });

  /** Take one card's controls, and let go of what the last save said: it was about other values. */
  const changeForm = (role: string, form: PlanForm) => {
    setForms((current) => ({ ...current, [role]: form }));
    setSave((current) => (current.kind === "busy" ? current : { kind: "idle" }));
  };

  // The first card that cannot be saved as it stands, with why.
  const blocked = cameras.map((camera) => ({ camera, problem: saveProblem(formFor(camera), camera) })).find(({ problem }) => problem !== null);
  const saving = save.kind === "busy";
  // A plan file that cannot be understood stops the capture stack from starting, and a save is what replaces it:
  // that save is offered though no control has changed, and on a station where no camera has a control at all.
  const repairs = listing.kind === "loaded" && !listing.value.plan_file_usable;
  const nothingToSave = !dirty && !repairs;

  /** Save every role's plan in one request; the reply is the listing as it then stands. */
  const saveNow = () => {
    if (controlToken === null || saving || blocked !== undefined || nothingToSave) return;
    const sent = Object.fromEntries(cameras.map((camera) => [camera.role, formFor(camera)]));
    const change: RectificationPlanChange = { cameras: Object.fromEntries(cameras.map((camera) => [camera.role, entryOf(sent[camera.role], camera)])) };
    setSave({ kind: "busy" });
    backend.save(controlToken, change).then(
      (reply) => {
        setListing({ kind: "loaded", value: reply });
        setForms((current) =>
          Object.fromEntries(
            reply.cameras.map((camera) => {
              const now = current[camera.role];
              // Controls changed while the save was on its way are the operator's newer word, and stay unsaved.
              // Any others show what is saved now, which for a role left switched off holds its values too.
              return [camera.role, now !== undefined && now !== sent[camera.role] ? now : formOf(camera)];
            }),
          ),
        );
        setSave({ kind: "saved" });
      },
      (error: unknown) => setSave({ kind: "refused", message: errorMessage(error), role: refusedRole(error, change) }),
    );
  };

  /** What stands beside Save: why it is held, what the last save came to, or what is waiting to be saved. */
  const saveWords = (): { words: string; tone: string; role?: "alert" | "status" } => {
    if (blocked !== undefined) return { words: `${roleName(blocked.camera.role)}: ${blocked.problem}.`, tone: "tone-warning", role: "status" };
    if (save.kind === "refused") return { words: `Not saved${save.role === null ? "" : ` — ${roleName(save.role)}`}: ${save.message}`, tone: "tone-warning", role: "alert" };
    if (save.kind === "saved" && !dirty && listing.kind === "loaded") return { words: savedWords(listing.value), tone: "tone-positive", role: "status" };
    if (nothingToSave) return { words: "Nothing to save: the controls show what is saved.", tone: "", role: "status" };
    if (!dirty) return { words: "The saved plan file cannot be used: Save replaces it with what the controls show.", tone: "tone-warning", role: "status" };
    return { words: `Not saved yet: ${changedRoles.map((camera) => roleName(camera.role)).join(", ")}.`, tone: "", role: "status" };
  };
  const beside = saveWords();
  const loaded = controlToken !== null && listing.kind === "loaded";
  // The cameras whose saved choice the next start of the capture stack applies, by the backend's word.
  const waiting = cameras.filter((camera) => camera.restart_needed);

  return (
    <>
      <div className="settings-backdrop" onClick={requestClose} aria-hidden="true" />
      <div ref={dialogRef} tabIndex={-1} className="settings-modal calib-modal" role="dialog" aria-modal="true" aria-label="Rectification">
        <div className="settings-content">
          <header className="settings-content-header">
            <h3>Rectification</h3>
            {confirming ? (
              <div className="wrap-up-discard" role="group" aria-label="Discard unsaved changes?">
                <span role="alert">Discard unsaved changes?</span>
                <button
                  type="button"
                  className="settings-danger"
                  onClick={() => {
                    setConfirming(false);
                    onClose();
                  }}
                >
                  Discard
                </button>
                <button ref={keepButton} type="button" className="settings-quiet" onClick={keepEditing}>
                  Keep editing
                </button>
              </div>
            ) : (
              <button ref={closeButton} type="button" className="settings-quiet" onClick={requestClose}>
                Close
              </button>
            )}
          </header>
          {openTake !== null && controlToken !== null && (
            <TakeScreen key={openTake} controlToken={controlToken} take={openTake} backend={takeBackend} copy={copyJob} plans={Object.fromEntries(cameras.map((camera) => [camera.role, camera.plan]))} onBack={closeTake} />
          )}
          {/* Hidden, not removed, while a take is open: the cards keep their controls and their previews. */}
          <div className="settings-content-body" hidden={openTake !== null}>
            <p className="calib-notice">
              This tool chooses how each camera's picture is corrected. The correction is applied by the camera bridge when the capture stack starts; recordings then hold the corrected picture and say so.
            </p>
            {controlToken !== null && (
              <TakeToolsCard
                controlToken={controlToken}
                backend={takeBackend}
                copy={copyJob}
                returned={returnedFromTake}
                onOpen={(take) => {
                  setReturnedFromTake(false);
                  setOpenTake(take);
                }}
              />
            )}
            {controlToken === null ? (
              <p className="settings-note settings-note--hint">{missing}</p>
            ) : listing.kind !== "loaded" ? (
              <>
                <LoadState state={listing} what="Rectification" />
                {listing.kind === "error" && (
                  <div className="settings-actions">
                    <button type="button" className="settings-quiet" onClick={readAgain}>
                      Read again
                    </button>
                  </div>
                )}
              </>
            ) : (
              <>
                {/* The backend's word on the station's rectification as a whole, as it comes. It holds no control. */}
                {listing.value.notes.map((note, index) => (
                  <p key={`${index}:${note}`} className="calib-notice calib-notice--pending" role="note">
                    {note}
                  </p>
                ))}
                {waiting.length > 0 && (
                  <p className="calib-notice calib-notice--pending" role="status">
                    Saved, not applied yet: what is saved for {rolesNamed(waiting)} {TAKES_EFFECT}. Until then each camera's picture is as this run corrects it.
                  </p>
                )}
                {cameras.length === 0 && <p className="settings-note">This station has no camera roles.</p>}
                {cameras.map((camera) => (
                  <CameraCard
                    key={camera.role}
                    camera={camera}
                    streamsReported={listing.value.streams_reported}
                    file={files.kind === "loaded" ? files.value.find((file) => file.name === camera.intrinsics_file) : undefined}
                    filesFailure={files.kind === "error" ? files.message : null}
                    form={formFor(camera)}
                    onForm={(form) => changeForm(camera.role, form)}
                    changed={changedRoles.includes(camera)}
                    controlToken={controlToken}
                    preview={backend.preview}
                  />
                ))}
              </>
            )}
          </div>
          {loaded && cameras.length > 0 && openTake === null && (
            <footer className="calib-rect-save">
              {/* Marked held or busy, never disabled: the button keeps keyboard focus through a save and after it. */}
              <button type="button" className="settings-primary" aria-busy={saving} aria-disabled={saving || blocked !== undefined || nothingToSave} aria-describedby={`${id}-save`} onClick={saveNow}>
                {saving ? "Saving…" : "Save"}
              </button>
              <span className={`settings-note ${beside.tone}`} id={`${id}-save`} role={beside.role}>
                {saving ? "" : beside.words}
              </span>
            </footer>
          )}
        </div>
      </div>
    </>
  );
}
