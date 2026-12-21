// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The camera list of a station's editor: one row per physical camera, with its live picture, the port label the
 * station typed for it, the stream id and device the software knows it by, and the role it fills.
 *
 * A stream id says nothing of where a camera sits, so the list starts from the cameras and lets the operator
 * give each its role, where the role dropdowns start from the roles. Both edit the same draft of the editor.
 */
import type { ReactNode, Ref } from "react";
import { ROLE_LABELS } from "./settingsApi";
import type { CameraVideo, StationCamera } from "./stationsApi";
import { roleOfCamera } from "./useOperatorSettings";

/** Draws the live picture of the camera with that stream id: large for the one camera being identified, small in a list. */
export type RenderPicture = (camera: string, large: boolean) => ReactNode;

/** What stands in the place of a picture that cannot be shown: the camera is not bridged, or its video is not offered. */
export const NO_PICTURE_NOTE = "No live picture here";

/** What a camera that fills no role is said to have. */
export const NO_ROLE = "No role";

/** The longest port label the backend accepts, so the box stops where a save would be refused. */
const MAX_LABEL_CHARS = 24;

/** A role by the name the operator reads, an unknown one by its own; "No role" for none. */
export function roleName(role: string | null): string {
  return role === null ? NO_ROLE : (ROLE_LABELS[role] ?? role);
}

/** A port label as it is stored and shown: without the spaces around it, and undefined when nothing is left. */
function statedLabel(label: string | undefined): string | undefined {
  const stated = label?.trim() ?? "";
  return stated === "" ? undefined : stated;
}

/** A camera in one line: the port label when the station stated one, then the stream id, then the device when it is known. */
export function cameraLine(name: string, label: string | undefined, device: string | null = null): string {
  return [statedLabel(label), name, device].filter((part) => part !== undefined && part !== null).join(" · ");
}

/** That line with its first part, the label or else the stream id, made prominent: it is what the operator looks for. */
export function CameraName({
  camera,
  label,
}: {
  /** The camera's stream id and its device. */
  camera: Pick<StationCamera, "name" | "device">;
  /** The port label typed for it, if any. */
  label: string | undefined;
}) {
  const [first, ...rest] = cameraLine(camera.name, label, camera.device).split(" · ");
  return (
    <span className="camera-assign-name">
      <strong>{first}</strong>
      {rest.map((part) => ` · ${part}`).join("")}
    </span>
  );
}

/** A camera's picture in a frame of the given size, or the words that stand in for one. */
export function CameraPicture({
  camera,
  large,
  renderPicture,
}: {
  /** The camera's stream id, and whether the run bridges it. */
  camera: Pick<StationCamera, "name" | "bridged">;
  /** Whether this is the one camera being identified, drawn as large as the dialog allows. */
  large: boolean;
  /** Draws a bridged camera's live picture; undefined when there is no way to draw one. */
  renderPicture: RenderPicture | undefined;
}) {
  // Only a bridged camera's video reaches the page, so no picture is asked for any other.
  const picture = camera.bridged && renderPicture !== undefined ? renderPicture(camera.name, large) : <p className="camera-picture-none">{NO_PICTURE_NOTE}</p>;
  return <div className={`camera-picture${large ? " camera-picture--large" : ""}`}>{picture}</div>;
}

/** What the video room has shown of a camera, in a few words; null when nothing was observed to say. Never a
 * verdict: a count that has stopped growing is said as the age of the last frame, not as a failure. */
export function videoLine(video: CameraVideo | undefined): string | null {
  if (video === undefined) return null;
  // Nothing is known of a camera until the room is joined: that is not the same as a camera that is missing.
  if (video.subscribed === null || video.frames_received === null) return "Video: not in the room yet";
  // Subscription is requested before it is confirmed, so false is not evidence of a fault at the sender.
  if (!video.subscribed) return "Video: waiting for the video subscription";
  if (video.frames_received === 0) return "Video: no frame yet";
  // Another camera's first frame can still be awaited: the count is known before any age is.
  if (video.last_frame_age_s === null) return `Video: ${video.frames_received} frames, age not known yet`;
  return `Video: ${video.frames_received} frames, last one ${video.last_frame_age_s} s ago`;
}

export interface CameraAssignmentProps {
  /** The cameras the backend lists, in its order: the bridged ones first. */
  cameras: readonly StationCamera[];
  /** Cameras the station's saved roles or labels name; one that is not listed gets a row of its own, so it can be seen and cleared. */
  alsoNamed: readonly string[];
  /** The roles a camera can fill, in the order they are offered. */
  roles: readonly string[];
  /** The editor's draft of which camera fills each role. */
  cameraRoles: Record<string, string | null>;
  /** Changes that draft. */
  onRoles: (update: (current: Record<string, string | null>) => Record<string, string | null>) => void;
  /** The editor's draft of the port labels, by camera name, as typed. */
  labels: Record<string, string>;
  /** Takes what was typed into one camera's port label box. */
  onLabel: (camera: string, label: string) => void;
  /** Whether the controls are held, as while the editor's save is on its way. */
  disabled: boolean;
  /** Draws a bridged camera's live picture; without it every picture's place says there is none. */
  renderPicture?: RenderPicture;
  /** Whose cameras these are, as the list is named: "this station" unless given. */
  owner?: string;
  /** Opens the identify flow. */
  onIdentify: () => void;
  /** The button that opens the identify flow, which takes keyboard focus back when the flow closes. */
  identifyRef?: Ref<HTMLButtonElement>;
}

/** List the cameras with their pictures, and let the operator type each one's port label and choose its role. */
export function CameraAssignment({ cameras, alsoNamed, roles, cameraRoles, onRoles, labels, onLabel, disabled, renderPicture, owner = "this station", onIdentify, identifyRef }: CameraAssignmentProps) {
  // A camera the station names and the backend does not list is in no session the page knows of: no picture, no device.
  const unlisted = [...new Set(alsoNamed)].filter((name) => !cameras.some((camera) => camera.name === name));
  const rows: StationCamera[] = [...cameras, ...unlisted.map((name) => ({ name, bridged: false, offered: false, device: null, launched_role: null }))];
  /** Give `camera` the role, or none for null. A role is taken from whichever camera held it, and the camera
   * leaves the role it had, so the draft never names one camera twice. */
  const assign = (camera: string, role: string | null) =>
    onRoles((current) => {
      const next = { ...current };
      for (const other of roles) if (next[other] === camera) next[other] = null;
      if (role !== null) next[role] = camera;
      return next;
    });
  return (
    <section className="camera-assign" aria-label={`Cameras of ${owner}`}>
      <div className="camera-assign-head">
        <p className="settings-note">Each camera of this run, with the role it fills. Cover a lens to see which picture goes dark, or identify the cameras one at a time.</p>
        <button ref={identifyRef} type="button" className="settings-quiet" disabled={disabled || !cameras.some((camera) => camera.bridged)} onClick={onIdentify}>
          Identify cameras
        </button>
      </div>
      <ul className="camera-assign-list" aria-label="Cameras">
        {rows.map((camera) => {
          const role = roleOfCamera(cameraRoles, camera.name);
          // What the run was started with is said only where the draft differs from it, and only of a camera of the run.
          const startedOtherwise = camera.bridged && camera.launched_role !== role;
          return (
            <li key={camera.name} className="camera-assign-row">
              <CameraPicture camera={camera} large={false} renderPicture={renderPicture} />
              <div className="camera-assign-body">
                <CameraName camera={camera} label={labels[camera.name]} />
                {!camera.offered && <span className="settings-note">Not in this session</span>}
                {videoLine(camera.video) !== null && <span className="settings-note">{videoLine(camera.video)}</span>}
                {startedOtherwise && <span className="settings-note">{camera.launched_role === null ? "Started with no role" : `Started as ${roleName(camera.launched_role)}`}</span>}
                <div className="camera-assign-controls">
                  <label>
                    <span>Role</span>
                    <select className="settings-input" aria-label={`Role of ${camera.name}`} value={role ?? ""} disabled={disabled} onChange={(e) => assign(camera.name, e.target.value === "" ? null : e.target.value)}>
                      <option value="">{NO_ROLE}</option>
                      {roles.map((option) => (
                        <option key={option} value={option}>
                          {roleName(option)}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label>
                    <span>Port label</span>
                    <input
                      className="settings-input"
                      aria-label={`Port label of ${camera.name}`}
                      value={labels[camera.name] ?? ""}
                      maxLength={MAX_LABEL_CHARS}
                      // Read-only, not disabled, while held: a disabled box gives up keyboard focus, after which
                      // Escape would close the whole dialog instead of the editor.
                      readOnly={disabled}
                      // Enter here is deliberately no save: labels are typed one camera after another, and a save
                      // can move calibration files, so it is the Save button's alone.
                      onChange={(e) => onLabel(camera.name, e.target.value)}
                    />
                  </label>
                </div>
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
