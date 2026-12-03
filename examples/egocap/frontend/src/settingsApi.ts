// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * `GET /api/settings`: the backend's effective configuration, read-only.
 *
 * The backend resolves these once at startup from its environment and station file
 * (`backend/egocap_web/settings_routes.py`); the page shows them so an operator can tell what a
 * station is running with without reading its launch shell. Deployment values are read-only;
 * the token-gated calls below persist operator settings and manage imported catalogs.
 */

export interface CameraSelectionSetting {
  name: string;
  type: string;
}

/** The thresholds takes are judged by after they stop, as far as the page shows them. The backend sends the
 * whole documented defaults file's shape; a value it leaves out is shown as a dash. */
export interface CaptureCheckThresholds {
  /** The checks that reject a take or mark it bad. */
  guardrails?: {
    /** False: no capture check runs and every take is kept unjudged. */
    enabled?: boolean;
    /** True: a take marked bad is set aside in the quarantine folder; false: it stays with its session, flagged. */
    quarantine?: boolean;
    /** Whether a camera below its minimum rate rejects the take and removes its media. */
    camera_min_fps_enabled?: boolean;
    /** The minimum, as a fraction of each camera's expected rate. */
    camera_min_fps_ratio?: number;
    /** Whether a pose stream that stops changing marks the take bad. */
    freeze_enabled?: boolean;
    /** How long a pose stream may go unchanged, in seconds. */
    freeze_seconds?: number;
    /** Whether the glove streams are judged and required. */
    gloves_expected?: boolean;
    /** How long a tracking source may send no data, in seconds. */
    tracking_gap_seconds?: number;
    /** Whether such a gap marks the take bad, or only warns. */
    tracking_gap_marks_bad?: boolean;
  };
  /** The limits on a take's length. */
  duration?: {
    /** The shortest and longest take, in seconds. */
    default?: { min_duration_s?: number; max_duration_s?: number };
    /** Whether a take outside them is marked bad, or only warned about. */
    marks_bad?: boolean;
  };
}

/** `quality_checks` of `GET /api/settings`: the capture checks' thresholds and where they came from. Read-only:
 * they are deployment policy, set in a file, never from the page. */
export interface CaptureCheckSettings {
  /** Why the thresholds could not be read; recording is then held and the other fields are empty. */
  error: string | null;
  /** The defaults file's base name; never a path. */
  defaults_file: string | null;
  /** That file's SHA-256, so two stations can be told to run the same thresholds. */
  defaults_sha256: string | null;
  /** What the station file's `data_check` section changed, by dotted key. */
  station_overrides: Record<string, unknown>;
  /** One backend sentence for each way this station does not run the checks or the camera rate rule as built in
   * (switched off, relaxed, judged against a rate the station set); empty when it does. Nothing else on the page
   * says that a station stopped rejecting takes for a low camera rate. Absent from a backend that predates them. */
  notices?: string[];
  /** The thresholds in force. */
  effective: CaptureCheckThresholds | null;
}

export interface EffectiveSettings {
  capture: {
    server_url: string;
    station_label: string;
    profile_label: string;
    sources: string[];
    plugins: string[];
    cameras: CameraSelectionSetting[];
  };
  preview: { camera_sample_hz: number; tracking_sample_hz: number };
  station: {
    path: string | null;
    error: string | null;
    id: string | null;
    operator_name: string | null;
    auto_fill_operator_name: boolean;
    task_description: string | null;
    data_dir: string | null;
  };
  recording: { output_root: string };
  /** Absent from a backend that predates the capture checks' file; the page then shows no such card. */
  quality_checks?: CaptureCheckSettings;
  visualization: {
    error: string | null;
    enabled: boolean;
    host: string | null;
    port: number | null;
    public_url: string | null;
    device: string | null;
    head_model: string | null;
    head_model_scale: number | null;
  };
  recordings_browser: { enabled: boolean };
  task_files: { dir: string; available: boolean };
  origins: { allowed: string[]; trusted_hostnames: string[] | null };
}

/** The backend answered, but not with 200: `message` carries its `detail` or the HTTP status. */
export class SettingsHttpError extends Error {
  /** The HTTP status, kept where a caller treats one refusal differently from the rest: the station routes' 409 and
   * a dry run's 403. */
  readonly status?: number;
  /** Whether the backend said (`half_done` in the body) that it began to move the calibration files and could not
   * finish. A 503 without it changed nothing: the registry or the settings could not be saved, or it is starting. */
  readonly halfDone: boolean;

  /** Keep the public reason and, when given, the status it came with and whether a move was left half-done. */
  constructor(message: string, status?: number, halfDone = false) {
    super(message);
    this.status = status;
    this.halfDone = halfDone;
  }
}

/** The body was not the expected shape; the page shows nothing rather than guessing. */
export class SettingsParseError extends Error {}

const GROUPS = [
  "capture",
  "preview",
  "station",
  "recording",
  "visualization",
  "recordings_browser",
  "task_files",
  "origins",
] as const;

/** Checks the body is an object with every group present as an object; field types are trusted from there,
 * since the two halves ship together and the render tolerates a missing leaf (it shows a dash). */
export function parseSettings(value: unknown): EffectiveSettings {
  if (typeof value !== "object" || value === null) throw new SettingsParseError("settings must be an object");
  const record = value as Record<string, unknown>;
  for (const group of GROUPS) {
    const member = record[group];
    if (typeof member !== "object" || member === null) throw new SettingsParseError(`settings.${group} is missing`);
  }
  return value as EffectiveSettings;
}

/**
 * `GET`/`PUT /api/operator-settings`: the operator's own station setup, kept by the backend so every browser
 * sees the same value. A change carries the run's control token, as recording commands do.
 */
export interface OperatorSettings {
  /** Invalid saved settings can be replaced by an authenticated save. */
  warning?: string;
  /** The camera type in effect: the station in use supplies it, else the value saved with these settings. */
  camera_type: string | null;
  /** The accepted values, from the backend, so the page keeps no second copy of the list. */
  camera_types: string[];
  /** Which offered camera (by its session name) fills each role, supplied the same way; null where unassigned.
   * Every role is present. */
  camera_roles: Record<string, string | null>;
  /** The roles, in display order, from the backend. */
  roles: string[];
  /** The catalog the recording panel's task picker offers, or null for free text only. */
  task_file: string | null;
  /** The task (by catalog name) preselected while the current task is still unset. */
  preselected_task: string | null;
  /** Whether a missing calibration file holds recording; when false it is only a warning on the checklist. */
  require_calibration: boolean;
  /** Whether the backend time-aligns kept takes by itself. Absent from a backend that has no such switch, which
   * always does. */
  auto_align?: boolean;
  /** Whether this station aligns takes at all: false when its station file names no index camera, and the switch
   * then has nothing to switch. Absent from a backend that does not say. */
  auto_align_available?: boolean;
  /** The port label stated for a camera of the Camera setup, by camera name; absent from a backend that keeps none. */
  camera_labels?: Record<string, string>;
  /** In the reply to a save: what it did to the calibration files, one backend sentence each. Absent from a read
   * and from a backend that moves none. */
  moved?: string[];
}

/** Operator-facing names for the camera types the backend accepts; an unknown value shows its raw name. */
export const CAMERA_TYPE_LABELS: Record<string, string> = {
  sensing_gmsl: "SENSING GMSL cameras",
  oak_d: "OAK-D cameras — USB, read by CaptureServer",
};

/** One entry of `GET /api/tools`: an operator tool this build knows about and whether it can launch it. */
export interface ToolInfo {
  id: string;
  name: string;
  description: string;
  /** The camera type the tool is for, or null when it applies to every station. */
  applies_to: string | null;
  /** The camera roles the tool calibrates: it runs only at a station that assigns a camera to one of them. Null
   * or absent for a tool that is not about one camera. */
  camera_roles?: string[] | null;
  available: boolean;
  unavailable_reason: string | null;
}

/** Extract an intentionally public API error, falling back to the HTTP status. `withStatus` keeps the status and
 * the body's `half_done` on the error, for the one call whose caller words a move left half-done otherwise than
 * a refusal. */
async function failureOf(response: Response, withStatus = false): Promise<SettingsHttpError> {
  let detail = `HTTP ${response.status}`;
  let halfDone = false;
  try {
    const body = (await response.json()) as { detail?: unknown; half_done?: unknown };
    if (typeof body.detail === "string") detail = body.detail;
    halfDone = body.half_done === true;
  } catch {
    // A non-JSON error body keeps the status-code message.
  }
  return withStatus ? new SettingsHttpError(detail, response.status, halfDone) : new SettingsHttpError(detail);
}

/** Check the station setup fields required by the settings controls. */
function parseOperatorSettings(value: unknown): OperatorSettings {
  if (typeof value !== "object" || value === null) throw new SettingsParseError("operator settings must be an object");
  const record = value as Record<string, unknown>;
  if (record.camera_type !== null && typeof record.camera_type !== "string") {
    throw new SettingsParseError("operator settings camera_type must be a string or null");
  }
  if (!Array.isArray(record.camera_types)) throw new SettingsParseError("operator settings camera_types must be a list");
  if (typeof record.camera_roles !== "object" || record.camera_roles === null || !Array.isArray(record.roles)) {
    throw new SettingsParseError("operator settings camera_roles/roles are missing");
  }
  if (typeof record.require_calibration !== "boolean") throw new SettingsParseError("operator settings require_calibration must be a boolean");
  if (record.auto_align !== undefined && typeof record.auto_align !== "boolean") throw new SettingsParseError("operator settings auto_align must be a boolean");
  // Both are shown as sent, so their shape is checked where the backend sends them at all.
  const labels = record.camera_labels;
  if (labels !== undefined && (typeof labels !== "object" || labels === null || Array.isArray(labels))) throw new SettingsParseError("operator settings camera_labels must be an object");
  if (record.moved !== undefined && !Array.isArray(record.moved)) throw new SettingsParseError("operator settings moved must be a list");
  return value as OperatorSettings;
}

/** Load the persisted operator setup with cancellation support. */
export async function fetchOperatorSettings(signal?: AbortSignal): Promise<OperatorSettings> {
  const response = await fetch("/api/operator-settings", { signal });
  if (!response.ok) throw await failureOf(response);
  return parseOperatorSettings(await response.json());
}

/** Operator-facing names for the camera roles; an unknown role shows its raw name. */
export const ROLE_LABELS: Record<string, string> = {
  ego: "Ego (head)",
  wrist_left: "Left wrist",
  wrist_right: "Right wrist",
};

/** The fields the page may `PUT`; the backend keeps the stored value of every field left out, and of every role
 * a `camera_roles` change does not name. The camera type, roles and port labels are accepted only while no station
 * is in use: a station in use holds its own, changed through the station routes. */
export type OperatorSettingsChange = Partial<Pick<OperatorSettings, "task_file" | "preselected_task" | "camera_type" | "camera_roles" | "require_calibration" | "auto_align">> & {
  /** Port labels of the Camera setup by camera name; only the cameras named are changed, and null or an empty text removes a label. */
  camera_labels?: Record<string, string | null>;
  /** With a change of roles: the operator's answers about files that name no camera, by file name, as the dry run
   * on screen was asked with them. Left out, every such file stays where it is. */
  unnamed?: Record<string, "stay" | "follow">;
};

/** Persist a partial setup change using header authentication. */
export async function saveOperatorSettings(controlToken: string, changes: OperatorSettingsChange): Promise<OperatorSettings> {
  const response = await fetch("/api/operator-settings", {
    method: "PUT",
    headers: { "content-type": "application/json", "X-Control-Token": controlToken },
    body: JSON.stringify(changes),
  });
  // A save of the camera setup moves calibration files: a 503 says the backend began and could not finish, which
  // the Camera setup card must be able to tell from a refusal.
  if (!response.ok) throw await failureOf(response, true);
  return parseOperatorSettings(await response.json());
}

/** One task as a catalog defines it; only `name` and `instruction` are always present. */
export interface TaskDefinition {
  name: string;
  instruction: string;
  studio?: string;
  scenario?: string;
  primitives?: string[];
  props?: string;
  left_grasp?: string;
  right_grasp?: string;
}

export interface TaskFileContents {
  name: string;
  format: string;
  tasks: TaskDefinition[];
}

/** `GET /api/task-files`: every catalog name, and which of them the operator imported. */
export interface TaskFileListing {
  files: string[];
  imported: string[];
}

/** A CSV file selected in this browser. */
export type TaskFileSource = { name: string; content: string };

/** Validate the catalog names and imported-file markers returned by the backend. */
function parseListing(value: unknown): TaskFileListing {
  const record = (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
  if (!Array.isArray(record.files) || !Array.isArray(record.imported)) throw new SettingsParseError("task file listing is malformed");
  return { files: record.files as string[], imported: record.imported as string[] };
}

/** Load the available shipped and imported catalog names. */
export async function fetchTaskFiles(signal?: AbortSignal): Promise<TaskFileListing> {
  const response = await fetch("/api/task-files", { signal });
  if (!response.ok) throw await failureOf(response);
  return parseListing(await response.json());
}

/** Load the tasks from one selected catalog. */
export async function fetchTaskFile(name: string, signal?: AbortSignal): Promise<TaskFileContents> {
  const response = await fetch(`/api/task-files/${encodeURIComponent(name)}`, { signal });
  if (!response.ok) throw await failureOf(response);
  const body = (await response.json()) as Partial<TaskFileContents>;
  if (typeof body.name !== "string" || !Array.isArray(body.tasks)) throw new SettingsParseError("task file is malformed");
  return body as TaskFileContents;
}

/** Upload a browser-selected CSV using header authentication. */
export async function importTaskFile(controlToken: string, source: TaskFileSource): Promise<TaskFileListing & { file: TaskFileContents }> {
  const response = await fetch("/api/task-files/import", {
    method: "POST",
    headers: { "content-type": "application/json", "X-Control-Token": controlToken },
    body: JSON.stringify(source),
  });
  if (!response.ok) throw await failureOf(response);
  const body = (await response.json()) as Record<string, unknown>;
  return { ...parseListing(body), file: body.file as TaskFileContents };
}

/** Remove an unselected imported catalog using header authentication. */
export async function removeTaskFile(controlToken: string, name: string): Promise<TaskFileListing> {
  const response = await fetch(`/api/task-files/${encodeURIComponent(name)}`, {
    method: "DELETE",
    headers: { "X-Control-Token": controlToken },
  });
  if (!response.ok) throw await failureOf(response);
  return parseListing(await response.json());
}

/** Load calibration tool availability for this build. */
export async function fetchTools(signal?: AbortSignal): Promise<ToolInfo[]> {
  const response = await fetch("/api/tools", { signal });
  if (!response.ok) throw await failureOf(response);
  const body = (await response.json()) as { tools?: unknown };
  if (!Array.isArray(body.tools)) throw new SettingsParseError("tools must be a list");
  return body.tools as ToolInfo[];
}

/** Load deployment details using the current control credential. */
export async function fetchSettings(signal?: AbortSignal, controlToken?: string | null): Promise<EffectiveSettings> {
  const response = await fetch("/api/settings", { signal, headers: controlToken ? { "X-Control-Token": controlToken } : {} });
  if (!response.ok) throw await failureOf(response);
  return parseSettings(await response.json());
}
