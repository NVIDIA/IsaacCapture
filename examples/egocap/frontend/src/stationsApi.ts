// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The station registry (`/api/stations`) and the station's uptime for today (`/api/station-uptime`).
 *
 * Reading either needs nothing, though the uptime's notes are left empty for a read without the run's control
 * token; every change carries that token, as recording commands do.
 */
import { CHANGE_TIMEOUT_MS, READ_TIMEOUT_MS, withTimeout } from "./requestTimeout";
import { SettingsHttpError, SettingsParseError } from "./settingsApi";

/** One station as the backend lists it. */
export interface StationRecord {
  id: string;
  name: string;
  camera_type: string | null;
  /** Which offered camera fills each role; null where unassigned. Every role is present. */
  camera_roles: Record<string, string | null>;
  /** Why this station cannot record yet, most important first; empty when it can. */
  problems: string[];
  /** The tracking devices that must be connected before a take, by id; absent or empty when it requires none. A
   * name the backend read from its file and does not know is listed as it was written. */
  required_devices?: string[];
  /** The required devices the capture session here does not report, and so cannot be connected here; absent from a
   * backend that does not say, empty while the capture session has reported no devices yet. */
  unreported_devices?: string[];
}

/** A tracking device a station can require. */
export interface TrackingDevice {
  /** The name a station stores for it. */
  id: string;
  /** The name the operator reads. */
  name: string;
}

/** `GET /api/stations`, and the reply to every registry change. */
export interface StationListing {
  stations: StationRecord[];
  /** The id of the station in use, or null when none is: the deployment's own station label then applies. */
  selected: string | null;
  roles: string[];
  camera_types: string[];
  /** The tracking devices a station can require, in the order they are listed; absent from a backend that holds a take for none. */
  tracking_devices?: TrackingDevice[];
  /** The station label recordings carry right now. */
  label: string;
  /** Why the station in use cannot change now (a take is being recorded), or null. */
  locked_reason: string | null;
  /** Set when the saved registry could not be read. */
  warning?: string;
}

/** The fields a station can be created or changed with; a role change may name only some roles. */
export interface StationChange {
  name?: string;
  camera_type?: string | null;
  camera_roles?: Record<string, string | null>;
  /** Every tracking device the station requires, by id: the list replaces the saved one, and an empty list requires none. */
  required_devices?: string[];
}

/** The backend's public reason for a refusal, or the HTTP status when it gave none. */
async function failureOf(response: Response): Promise<SettingsHttpError> {
  let detail = `HTTP ${response.status}`;
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") detail = body.detail;
  } catch {
    // A non-JSON error body keeps the status-code message.
  }
  return new SettingsHttpError(detail, response.status);
}

/** Checks the fields the page reads without guarding; the rest is trusted, since the two halves ship together. */
function parseListing(value: unknown): StationListing {
  const record = (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
  if (!Array.isArray(record.stations) || !Array.isArray(record.roles) || typeof record.label !== "string") {
    throw new SettingsParseError("station listing is malformed");
  }
  return value as StationListing;
}

/** Sends one request and parses the listing every station route answers with. */
function listingFrom(path: string, init: RequestInit): Promise<StationListing> {
  // A change is given longer than a read: putting another station in use ends the recording batch first.
  const bound = init.method === undefined ? READ_TIMEOUT_MS : CHANGE_TIMEOUT_MS;
  return withTimeout(init.signal ?? undefined, bound, async (signal) => {
    const response = await fetch(path, { ...init, signal });
    if (!response.ok) throw await failureOf(response);
    return parseListing(await response.json());
  });
}

/** The headers of a change: the credential, and the JSON type when a body follows. */
function changeHeaders(controlToken: string, withBody: boolean): Record<string, string> {
  return withBody ? { "content-type": "application/json", "X-Control-Token": controlToken } : { "X-Control-Token": controlToken };
}

/** Load the registry. No credential is sent: the page reads the headset's address from the start-of-day flow. */
export function fetchStations(signal?: AbortSignal): Promise<StationListing> {
  return listingFrom("/api/stations", { signal });
}

/** Add a station. */
export function addStation(controlToken: string, fields: StationChange): Promise<StationListing> {
  return listingFrom("/api/stations", { method: "POST", headers: changeHeaders(controlToken, true), body: JSON.stringify(fields) });
}

/** Change the named fields of one station. */
export function updateStation(controlToken: string, id: string, changes: StationChange): Promise<StationListing> {
  return listingFrom(`/api/stations/${encodeURIComponent(id)}`, { method: "PUT", headers: changeHeaders(controlToken, true), body: JSON.stringify(changes) });
}

/** Delete one station. */
export function deleteStation(controlToken: string, id: string): Promise<StationListing> {
  return listingFrom(`/api/stations/${encodeURIComponent(id)}`, { method: "DELETE", headers: changeHeaders(controlToken, false) });
}

/** Put a station in use, or none for null. */
export function selectStation(controlToken: string, id: string | null): Promise<StationListing> {
  return listingFrom("/api/stations/select", { method: "POST", headers: changeHeaders(controlToken, true), body: JSON.stringify({ id }) });
}

export type UptimeState = "ready" | "recording" | "down";

/** One stretch of the day in which the station could not record. */
export interface UptimeBlocker {
  /** Why the station could not record, as it was first observed. */
  reason: string;
  /** Epoch seconds the stretch began. */
  start: number;
  /** Epoch seconds it ended; null while it is still open. */
  end: number | null;
  /** How long the stretch lasted inside the span the totals cover, up to now while it is open. */
  seconds: number;
}

/**
 * `GET /api/station-uptime`: whether the station in use can record right now, and today's timeline of it.
 * The backend keeps the timeline by itself; the totals and blockers cover the time between the first and the
 * last take of the day, so they are zero and empty before the first take.
 */
export interface StationUptime {
  /** The station these figures are for. */
  station: string;
  /** The local day they cover, as an ISO date. */
  date: string;
  /** What the station is doing now. */
  state: UptimeState;
  /** Why the station cannot record; set only while it is down. */
  reason: string | null;
  /** Epoch seconds the current state began; without it no elapsed time is shown. */
  since: number | null;
  /** Seconds the station could record or was recording, between the day's first and last take. */
  active_seconds: number;
  /** Seconds it could not, over the same span. */
  down_seconds: number;
  /** Each stretch it could not record in, oldest first. */
  blockers: UptimeBlocker[];
  /** The operator's notes for the day; empty in a reply to a read that carried no control token. */
  notes: string;
  /** Epoch seconds the figures were computed at. */
  as_of: number;
}

const UPTIME_STATES: readonly unknown[] = ["ready", "recording", "down"];

/** Checks the fields the status strip and the end-of-day dialog render from. */
export function parseUptime(value: unknown): StationUptime {
  const record = (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>;
  const numeric = typeof record.active_seconds === "number" && typeof record.down_seconds === "number" && typeof record.as_of === "number";
  if (!numeric || !UPTIME_STATES.includes(record.state) || !Array.isArray(record.blockers) || typeof record.notes !== "string") {
    throw new SettingsParseError("station uptime is malformed");
  }
  return value as StationUptime;
}

/** Load today's uptime for the station in use. No credential is sent, so the reply's notes are empty: the
 * end-of-day dialog reads them from the day report instead. */
export function fetchStationUptime(signal?: AbortSignal): Promise<StationUptime> {
  return withTimeout(signal, READ_TIMEOUT_MS, async (bounded) => {
    const response = await fetch("/api/station-uptime", { signal: bounded });
    if (!response.ok) throw await failureOf(response);
    return parseUptime(await response.json());
  });
}

/** Save the day's notes for `station`, the one they were written for; the backend refuses them with 409 when
 * another station is in use by now. Notes are all that can be set: the state is the backend's own. */
export function saveStationNotes(controlToken: string, station: string, notes: string): Promise<StationUptime> {
  return withTimeout(undefined, CHANGE_TIMEOUT_MS, async (signal) => {
    const response = await fetch("/api/station-uptime", { method: "POST", signal, headers: changeHeaders(controlToken, true), body: JSON.stringify({ station, notes }) });
    if (!response.ok) throw await failureOf(response);
    return parseUptime(await response.json());
  });
}
