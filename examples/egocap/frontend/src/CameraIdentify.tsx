// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The identify flow of a station's editor, for a board whose ports carry no label: one bridged camera at a time,
 * large and live, a role for each, then a last check of every picture with its role.
 *
 * It is drawn inside the Settings dialog in place of the editor's fields, so that dialog stays the one modal
 * that contains focus and holds the recording shortcuts. Nothing is stored here: the roles it ends with are
 * handed to the editor's draft, and the editor's Save sends them.
 */
import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import { CameraName, CameraPicture, cameraLine, roleName, type RenderPicture } from "./CameraAssignment";
import { listedNames } from "./sentence";
import { useEscapeClaim } from "./settingsParts";
import type { StationCamera } from "./stationsApi";

/** What the pass has decided so far. */
interface Pass {
  /** The role given to each camera decided so far, by stream id; null for "Not one of these". A camera not yet reached has no entry. */
  picked: Record<string, string | null>;
  /** For a camera whose role a later choice took: that role and the camera it went to. */
  lost: Record<string, { role: string; to: string }>;
  /** For a camera whose answer took its role from another camera: that role and the camera it was taken from. */
  took: Record<string, { role: string; from: string }>;
}

/** The pass after `camera` is given `role` (null for none): the role leaves whichever camera held it, which is noted.
 * A camera answered again with another role first gives back the role it had taken, so that a slip corrected with
 * Back or Redo leaves the other camera as it was: only while it still holds that role and the camera it was taken
 * from has not been answered again since. */
function withPick(pass: Pass, camera: string, role: string | null): Pass {
  const picked = { ...pass.picked };
  const lost = { ...pass.lost };
  const took = { ...pass.took };
  const taken = took[camera];
  if (taken !== undefined && taken.role !== role) {
    const owed = lost[taken.from];
    // Another camera given the role since holds it now, and a camera answered again since has an answer of its own.
    if (picked[camera] === taken.role && owed !== undefined && owed.role === taken.role && owed.to === camera) {
      picked[taken.from] = taken.role;
      delete lost[taken.from];
    }
    delete took[camera];
  }
  // A camera that is decided again has its own answer now, so what it lost before is no longer what explains it.
  delete lost[camera];
  picked[camera] = role;
  for (const [other, held] of Object.entries(picked)) {
    if (role !== null && other !== camera && held === role) {
      picked[other] = null;
      lost[other] = { role, to: camera };
      took[camera] = { role, from: other };
    }
  }
  return { picked, lost, took };
}

/** The editor's roles after the pass: each role a shown camera was given is that camera's, a role whose camera was
 * shown and given something else is empty, and a role held by a camera that was not shown stays with it. */
function rolesAfter(cameraRoles: Record<string, string | null>, roles: readonly string[], cameras: readonly StationCamera[], picked: Record<string, string | null>): Record<string, string | null> {
  const shown = new Set(cameras.map((camera) => camera.name));
  return Object.fromEntries(
    roles.map((role) => {
      const given = cameras.find((camera) => picked[camera.name] === role)?.name;
      const before = cameraRoles[role] ?? null;
      return [role, given ?? (before !== null && shown.has(before) ? null : before)];
    }),
  );
}

/** Why a camera of the pass that was given a role has none: the role is on another camera now, or on none. Null
 * for a camera that lost nothing. */
function lostLine(pass: Pass, camera: string, holders: readonly StationCamera[], named: (name: string) => string): string | null {
  const lost = pass.lost[camera];
  if (lost === undefined) return null;
  const holder = holders.find((other) => pass.picked[other.name] === lost.role);
  return holder === undefined ? `Had ${roleName(lost.role)}; it has none now.` : `${roleName(lost.role)} was given to ${named(holder.name)} instead.`;
}

/** The least height a camera's step is fitted into. In less, the picture would have to shrink to nothing, so the
 * step is left as tall as it is and scrolls like anything else in the dialog. */
const MIN_STEP_ROOM_PX = 400;

/** The nearest part around `element` that scrolls its content up and down, as the dialog's body does; null where nothing does. */
function scrollerOf(element: HTMLElement): HTMLElement | null {
  for (let around = element.parentElement; around !== null; around = around.parentElement) {
    const overflow = getComputedStyle(around).overflowY;
    if (overflow === "auto" || overflow === "scroll") return around;
  }
  return null;
}

/** State to the stylesheet how tall a camera's step may be and still be seen whole: what the scrolling part around
 * the flow shows at once, less the margin the step is brought into view with, kept at both ends. The stylesheet
 * then lets the picture give way, so that the role buttons under it are on screen whatever lines are shown. */
function fitStep(panel: HTMLElement): void {
  const scroller = scrollerOf(panel);
  const margin = parseFloat(getComputedStyle(panel).scrollMarginTop) || 0;
  const room = scroller === null ? 0 : scroller.clientHeight - 2 * margin;
  if (room >= MIN_STEP_ROOM_PX) panel.style.setProperty("--identify-room", `${room}px`);
  else panel.style.removeProperty("--identify-room");
}

/** A sentence for each way the listed cameras differ from the ones the pass stepped through: cameras that left the
 * list get no role from it, and cameras that joined were never shown. Empty while the list holds the same cameras. */
function listChanges(stepped: readonly StationCamera[], listed: readonly StationCamera[], named: (name: string) => string): string[] {
  const gone = stepped.filter((camera) => !listed.some((other) => other.name === camera.name)).map((camera) => named(camera.name));
  const joined = listed.filter((camera) => !stepped.some((other) => other.name === camera.name)).map((camera) => named(camera.name));
  const changes: string[] = [];
  if (gone.length > 0) changes.push(`${listedNames(gone)} ${gone.length === 1 ? "is" : "are"} no longer listed, so ${gone.length === 1 ? "it is" : "they are"} given no role here.`);
  if (joined.length > 0) {
    changes.push(`${listedNames(joined)} ${joined.length === 1 ? "was" : "were"} not listed when this started, so ${joined.length === 1 ? "it was" : "they were"} not shown. Identify the cameras again to give ${joined.length === 1 ? "it" : "them"} a role.`);
  }
  return changes;
}

export interface CameraIdentifyProps {
  /** The cameras the run bridges, whose pictures reach the page, as the newest listing has them. The flow steps
   * through the ones it was opened with, and says on the check when these differ from them by then. */
  cameras: readonly StationCamera[];
  /** The roles a camera can be given, in the order their buttons are shown. */
  roles: readonly string[];
  /** The editor's draft of which camera fills each role, which the pass starts from and ends by replacing. */
  cameraRoles: Record<string, string | null>;
  /** The editor's draft of the port labels, by camera name: a camera is named by its label where it has one. */
  labels: Record<string, string>;
  /** Draws a camera's live picture; without it every picture's place says there is none. */
  renderPicture?: RenderPicture;
  /** What the roles are filled in for, as the check says it: "this station" unless given. */
  owner?: string;
  /** The line that says why the live pictures cannot be had, drawn under each step's heading; nothing while they can.
   * Inside the step it is brought into view with it, and counts in the room the step is fitted into. */
  notice?: ReactNode;
  /** Called with every role's camera when the operator confirms the last check; the caller closes the flow. */
  onUse: (cameraRoles: Record<string, string | null>) => void;
  /** Called when the flow is left with Cancel or Escape, changing nothing. */
  onClose: () => void;
}

/** Step through the cameras, take a role for each, and hand the roles over once the operator has checked them. */
export function CameraIdentify({ cameras, roles, cameraRoles, labels, renderPicture, owner = "this station", notice = null, onUse, onClose }: CameraIdentifyProps) {
  // The cameras as they were when the flow opened. A listing that arrives meanwhile can add, drop or reorder
  // cameras, and a place kept in that list would then skip one or ask for one twice.
  const [stepped] = useState(cameras);
  // The camera on screen, by its place among them; the place after the last one is the check of all of them.
  const [step, setStep] = useState(0);
  // Whether the camera on screen was reopened from the check, to which its answer then returns.
  const [redoing, setRedoing] = useState(false);
  const [pass, setPass] = useState<Pass>({ picked: {}, lost: {}, took: {} });
  // Each step's heading takes keyboard focus: the buttons of the step before are gone or mean another camera now,
  // and focus left on nothing would leave Tab to start from the top of the dialog.
  const heading = useRef<HTMLHeadingElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    // A step is sized to fit the dialog from its top, so it is measured for, then brought there: the picture and
    // the buttons under it are then on screen together. A document without layout, as in a test, has nothing to scroll.
    if (panel.current !== null) fitStep(panel.current);
    panel.current?.scrollIntoView?.({ block: "start" });
    heading.current?.focus({ preventScroll: true });
  }, [step]);
  useEffect(() => {
    /** The dialog follows the window's size, and the step's room with it. */
    const refit = () => {
      if (panel.current !== null) fitStep(panel.current);
    };
    window.addEventListener("resize", refit);
    return () => window.removeEventListener("resize", refit);
  }, []);
  // Escape leaves only this flow, with nothing handed over, wherever in the dialog keyboard focus is: neither the
  // editor around it nor the dialog may take the key as theirs while a pass is open.
  useEscapeClaim(true, onClose);
  const checking = step >= stepped.length;
  // Only a camera that is still listed is given a role: one that left the list keeps what the editor had for it.
  const present = stepped.filter((camera) => cameras.some((listed) => listed.name === camera.name));
  const after = rolesAfter(cameraRoles, roles, present, pass.picked);
  /** A camera by label and stream id, as it is named inside a sentence. */
  const named = (name: string) => cameraLine(name, labels[name]);
  /** Take the answer for the camera on screen and go on: to the next camera, or back to the check it was reopened from. */
  const answer = (role: string | null) => {
    setPass((current) => withPick(current, stepped[step].name, role));
    setStep(redoing ? stepped.length : step + 1);
    setRedoing(false);
  };
  /** Leave the camera on screen as it was: to the camera before it, or back to the check it was reopened from. */
  const back = () => {
    setStep(redoing ? stepped.length : step - 1);
    setRedoing(false);
  };
  /** A sentence for each role that a camera the pass did not show keeps, or gives up to a camera that was shown. */
  const notShown = roles.flatMap((role) => {
    const before = cameraRoles[role] ?? null;
    if (before === null || present.some((camera) => camera.name === before)) return [];
    return [after[role] === before ? `${roleName(role)} stays with ${named(before)}, which is not shown here.` : `${roleName(role)} is taken from ${named(before)}, which is not shown here.`];
  });
  return (
    <div
      ref={panel}
      // One camera's step is held to the room measured for it; the check of all cameras is as tall as it needs.
      className={checking ? "camera-identify" : "camera-identify camera-identify--step"}
      role="group"
      aria-label="Identify cameras"
      // Focusable by a press on its background, so that keyboard focus stays in the flow and Tab goes on from there.
      tabIndex={-1}
    >
      {checking ? (
        <CheckStep
          heading={heading}
          cameras={present}
          pass={pass}
          labels={labels}
          lost={(camera) => lostLine(pass, camera, present, named)}
          changes={listChanges(stepped, cameras, named)}
          notShown={notShown}
          owner={owner}
          notice={notice}
          renderPicture={renderPicture}
          onRedo={(camera) => {
            setRedoing(true);
            setStep(stepped.indexOf(camera));
          }}
          onUse={() => onUse(after)}
          onClose={onClose}
        />
      ) : (
        <CameraStep
          heading={heading}
          camera={stepped[step]}
          place={`Camera ${step + 1} of ${stepped.length}`}
          label={labels[stepped[step].name]}
          roles={roles}
          chosen={pass.picked[stepped[step].name]}
          lost={lostLine(pass, stepped[step].name, stepped, named)}
          // The roles other cameras of the pass hold, each with its camera, so that taking one is done knowingly.
          given={roles.flatMap((role) => stepped.filter((camera) => camera.name !== stepped[step].name && pass.picked[camera.name] === role).map((camera) => `${roleName(role)} to ${named(camera.name)}`))}
          notice={notice}
          renderPicture={renderPicture}
          canGoBack={redoing || step > 0}
          onAnswer={answer}
          onBack={back}
          onClose={onClose}
        />
      )}
    </div>
  );
}

/** One camera, large, with a button for each role it can be given. */
function CameraStep({
  heading,
  camera,
  place,
  label,
  roles,
  chosen,
  lost,
  given,
  notice,
  renderPicture,
  canGoBack,
  onAnswer,
  onBack,
  onClose,
}: {
  /** The heading that takes keyboard focus when the step appears. */
  heading: RefObject<HTMLHeadingElement | null>;
  /** The camera on screen. */
  camera: StationCamera;
  /** Which camera of how many this is, as the heading says it. */
  place: string;
  /** The port label typed for the camera, if any. */
  label: string | undefined;
  /** The roles it can be given, in the order of their buttons. */
  roles: readonly string[];
  /** What this pass already answered for the camera: a role, null for none, undefined when it is seen for the first time. */
  chosen: string | null | undefined;
  /** Why the camera has no role though it was given one, as a sentence; null when it lost none. */
  lost: string | null;
  /** The roles other cameras of the pass hold, each as "role to camera". */
  given: readonly string[];
  /** The line that says why the live pictures cannot be had; nothing while they can. */
  notice: ReactNode;
  /** Draws the camera's live picture. */
  renderPicture: RenderPicture | undefined;
  /** Whether there is a step to go back to. */
  canGoBack: boolean;
  /** Takes the role chosen for the camera; null for "Not one of these". */
  onAnswer: (role: string | null) => void;
  /** Leaves the camera as it was and goes back a step. */
  onBack: () => void;
  /** Leaves the flow, changing nothing. */
  onClose: () => void;
}) {
  return (
    <>
      <h4 ref={heading} tabIndex={-1} className="camera-identify-heading">
        {place}
      </h4>
      <p className="camera-identify-camera">
        <CameraName camera={camera} label={label} />
      </p>
      {notice}
      <CameraPicture camera={camera} large renderPicture={renderPicture} />
      <p className="settings-note">Which camera is this? Move it or cover its lens, and watch the picture.</p>
      {chosen !== undefined && <p className="settings-note">Chosen for this camera: {roleName(chosen)}.</p>}
      {lost !== null && <p className="settings-note">{lost}</p>}
      {given.length > 0 && <p className="settings-note">Already given: {given.join(", ")}. Giving a role again moves it to this camera.</p>}
      <div className="settings-actions">
        {roles.map((role) => (
          <button key={role} type="button" className="settings-primary" onClick={() => onAnswer(role)}>
            {roleName(role)}
          </button>
        ))}
        <button type="button" className="settings-quiet" onClick={() => onAnswer(null)}>
          Not one of these
        </button>
        <button type="button" className="settings-quiet" disabled={!canGoBack} onClick={onBack}>
          Back
        </button>
        <button type="button" className="settings-quiet" onClick={onClose}>
          Cancel
        </button>
      </div>
    </>
  );
}

/** Every camera's picture with the role the pass gave it, to be confirmed or redone. */
function CheckStep({
  heading,
  cameras,
  pass,
  labels,
  lost,
  changes,
  notShown,
  owner,
  notice,
  renderPicture,
  onRedo,
  onUse,
  onClose,
}: {
  /** The heading that takes keyboard focus when the check appears. */
  heading: RefObject<HTMLHeadingElement | null>;
  /** The cameras the pass stepped through that are still listed, in its order. */
  cameras: readonly StationCamera[];
  /** What the pass decided for each of them. */
  pass: Pass;
  /** The port labels typed for the cameras, by camera name. */
  labels: Record<string, string>;
  /** Why a camera that was given a role has none, as a sentence; null for a camera that lost none. */
  lost: (camera: string) => string | null;
  /** A sentence for each way the listed cameras differ from the ones stepped through. */
  changes: readonly string[];
  /** A sentence for each role a camera the pass did not show keeps or gives up. */
  notShown: readonly string[];
  /** What the roles are filled in for. */
  owner: string;
  /** The line that says why the live pictures cannot be had; nothing while they can. */
  notice: ReactNode;
  /** Draws a camera's live picture. */
  renderPicture: RenderPicture | undefined;
  /** Reopens one camera's step. */
  onRedo: (camera: StationCamera) => void;
  /** Hands the roles to the editor. */
  onUse: () => void;
  /** Leaves the flow, changing nothing. */
  onClose: () => void;
}) {
  return (
    <>
      <h4 ref={heading} tabIndex={-1} className="camera-identify-heading">
        Check the cameras
      </h4>
      {notice}
      <ul className="camera-identify-check" aria-label="Cameras and their roles">
        {cameras.map((camera) => {
          const why = lost(camera.name);
          return (
            <li key={camera.name}>
              <CameraPicture camera={camera} large={false} renderPicture={renderPicture} />
              <strong className="camera-identify-role">{roleName(pass.picked[camera.name] ?? null)}</strong>
              <CameraName camera={camera} label={labels[camera.name]} />
              {/* Why a camera that was given a role shows none, in words. */}
              {why !== null && <span className="settings-note">{why}</span>}
              <button type="button" className="settings-quiet" aria-label={`Redo ${camera.name}`} onClick={() => onRedo(camera)}>
                Redo
              </button>
            </li>
          );
        })}
      </ul>
      {changes.map((line) => (
        <p key={line} className="settings-note tone-warning">
          {line}
        </p>
      ))}
      {notShown.map((line) => (
        <p key={line} className="settings-note">
          {line}
        </p>
      ))}
      <p className="settings-note">Use these roles fills them in for {owner}. Nothing is stored until Save.</p>
      <div className="settings-actions">
        <button type="button" className="settings-primary" onClick={onUse}>
          Use these roles
        </button>
        <button type="button" className="settings-quiet" onClick={onClose}>
          Cancel
        </button>
      </div>
    </>
  );
}
