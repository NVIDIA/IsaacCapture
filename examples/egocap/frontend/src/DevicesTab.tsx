// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The Devices tab of the Settings dialog: the live checklist of what the station in use needs, whether missing
 * calibration files hold recording, and the calibration tools.
 *
 * The backend judges every device continuously and holds recording while a required one fails. This tab shows
 * that verdict and never judges a device itself, and nothing here runs a test: the list is read again every
 * couple of seconds while the tab is shown. The dialog is over the page, so the cameras and the 3D view stay
 * live behind it while a device is being fixed. A calibration tool is its own dialog, which the page opens in
 * place of this one.
 */
import { useLayoutEffect, useReducer, useRef, useState } from "react";
import { sentence } from "./sentence";
import { CAMERA_TYPE_LABELS, ROLE_LABELS, type OperatorSettings, type ToolInfo } from "./settingsApi";
import { Card, LoadState, TokenHint, useAction, type Loaded } from "./settingsParts";
import type { CheckGroup, CheckItem, CheckStatus, SetupStatus } from "./setupApi";
import { useSetup } from "./useSetup";

/** How often the checklist is read while the tab is shown: fast enough to watch a device come back. */
export const DEVICES_REFRESH_MS = 2_000;

/** The mark and the words for each outcome; the mark alone is not text. */
const OUTCOMES: Record<CheckStatus, { mark: string; word: string }> = {
  pass: { mark: "✓", word: "passed" },
  fail: { mark: "✗", word: "failed" },
  // A finding that does not hold recording, so it must not read as a failure or as a pass.
  warn: { mark: "!", word: "advisory" },
  skip: { mark: "–", word: "not needed" },
  // An outcome a newer backend sent that this page has no name for; it may be what holds a take.
  unknown: { mark: "?", word: "outcome not recognised by this page" },
};

/** The groups of the checklist, in the order they are listed. */
const GROUPS: ReadonlyArray<[CheckGroup, string]> = [
  ["tracking", "Tracking"],
  ["cameras", "Cameras"],
  ["system", "System"],
];

/** What an advisory row says in so many words: its finding describes something wrong, and must not be read as
 * what holds recording. */
export const ADVISORY_NOTE = "Advisory: does not hold recording.";

/** One device or check: its outcome, its name, and why when it did not simply pass. */
function CheckRow({ item }: { item: CheckItem }) {
  const outcome = OUTCOMES[item.status];
  const advisory = item.status === "warn";
  return (
    <li className={`check-row check-row--${item.status}`}>
      <span className="check-mark" aria-hidden="true">
        {outcome.mark}
      </span>
      <span className="check-label">
        {item.label}
        {/* An advisory row says so in view, below; said here as well it would be read out twice. */}
        {!advisory && <span className="visually-hidden"> {outcome.word}</span>}
      </span>
      {/* The capture session's own name for the device, by which the side panel lists it. */}
      {typeof item.reported_as === "string" && (
        <span className="check-source">
          <span className="visually-hidden">, which the capture session calls </span>
          {item.reported_as}
        </span>
      )}
      {item.detail !== null && <span className="check-detail">{sentence(item.detail)}</span>}
      {advisory && <span className="check-detail check-advisory">{ADVISORY_NOTE}</span>}
    </li>
  );
}

/** Whether station setup holds a take right now, in one sentence. */
function Verdict({ setup }: { setup: SetupStatus }) {
  // Without a station in use nothing is held, so the line is neither a pass nor a hold.
  const tone = setup.blocked_reason !== null ? " setup-verdict--held" : setup.enforced ? " setup-verdict--clear" : "";
  return (
    <p className={`setup-verdict${tone}`} role="status">
      {setup.blocked_reason !== null
        ? `Recording is held: ${setup.blocked_reason}.`
        : setup.enforced
          ? "Station setup allows recording."
          : "No station is in use, so these checks advise and do not hold recording."}
    </p>
  );
}

/** The checks by group, leaving out a group the station has nothing in. */
function Checklist({ checks }: { checks: readonly CheckItem[] }) {
  return (
    <Card title="Checklist" lead="Checked continuously: the tracking devices and cameras this station needs, their calibration files, and the room left on the recording disk.">
      {checks.length === 0 && <p className="settings-note">Nothing is being checked yet.</p>}
      {GROUPS.map(([group, title]) => {
        const items = checks.filter((item) => item.group === group);
        if (items.length === 0) return null;
        return (
          <section key={group} aria-label={title}>
            <h4 className="check-group">{title}</h4>
            <ul className="check-list">
              {items.map((item) => (
                <CheckRow key={item.id} item={item} />
              ))}
            </ul>
          </section>
        );
      })}
    </Card>
  );
}

/** What each position of the calibration requirement means, shown under its box for the position the box is in. */
export const REQUIREMENT_HELP = {
  on: "On: recording is held while calibration this station needs is missing.",
  off: "Off: missing calibration is shown as a warning and does not hold recording.",
} as const;

/** The deployment's choice of whether a missing calibration file holds recording or only warns. */
function CalibrationRequirement({
  required,
  controlToken,
  save,
}: {
  /** The saved choice. */
  required: boolean;
  controlToken: string | null;
  /** Saves the choice; resolves once the dialog shows the saved value, rejects with the backend's reason. */
  save: (required: boolean) => Promise<void>;
}) {
  const [{ busy, failure }, run] = useAction();
  // The choice on its way to the backend, shown until that answers; a refusal drops it, so the box reverts.
  const [pending, setPending] = useState<boolean | null>(null);
  /** Send the new choice and show it meanwhile. */
  const change = (next: boolean) => {
    setPending(next);
    run(() => save(next).finally(() => setPending(null)));
  };
  // The position the box is drawn in; the help line describes that one, so the two cannot disagree.
  const shown = pending ?? required;
  return (
    <Card title="Calibration requirement">
      <label className="settings-check">
        <input type="checkbox" checked={shown} disabled={controlToken === null || busy} aria-describedby="require-calibration-help" onChange={(e) => change(e.target.checked)} />
        Require calibration files before recording
      </label>
      <p className="settings-note" id="require-calibration-help">
        {shown ? REQUIREMENT_HELP.on : REQUIREMENT_HELP.off}
      </p>
      {failure !== null && <p className="settings-note tone-warning">Not saved: {failure}</p>}
      <TokenHint controlToken={controlToken} />
    </Card>
  );
}

/** What each position of the switch for time alignment means, shown under its box for the position the box is in. */
export const ALIGNMENT_HELP = {
  on: "On: each kept take is time-aligned in the background, and its aligned copy is written beside it.",
  off: "Off: no take is aligned by itself, so kept takes have no aligned copy, which is what those who use the recordings usually want. End of day can still align a take on request. Switching this on again aligns the takes kept meanwhile.",
  unavailable: "This station's file names no index camera, so no take is time-aligned here whatever this says.",
} as const;

/** The station's switch for automatic time alignment of kept takes: on unless someone switched it off. */
function AlignmentSwitch({
  on,
  available,
  controlToken,
  save,
}: {
  /** The saved position. */
  on: boolean;
  /** Whether this station aligns takes at all; when it does not, the box says so and still saves. */
  available: boolean;
  controlToken: string | null;
  /** Saves the position; resolves once the dialog shows the saved value, rejects with the backend's reason. */
  save: (on: boolean) => Promise<void>;
}) {
  const [{ busy, failure }, run] = useAction();
  // The position on its way to the backend, shown until that answers; a refusal drops it, so the box reverts.
  const [pending, setPending] = useState<boolean | null>(null);
  /** Send the new position and show it meanwhile. */
  const change = (next: boolean) => {
    setPending(next);
    run(() => save(next).finally(() => setPending(null)));
  };
  // The help line describes the position the box is drawn in, so the two cannot disagree.
  const shown = pending ?? on;
  return (
    <Card title="Time alignment">
      <label className="settings-check">
        <input type="checkbox" checked={shown} disabled={controlToken === null || busy} aria-describedby="auto-align-help" onChange={(e) => change(e.target.checked)} />
        Time-align kept takes automatically
      </label>
      <p className={shown ? "settings-note" : "settings-note tone-warning"} id="auto-align-help">
        {shown ? ALIGNMENT_HELP.on : ALIGNMENT_HELP.off}
      </p>
      {!available && <p className="settings-note">{ALIGNMENT_HELP.unavailable}</p>}
      {failure !== null && <p className="settings-note tone-warning">Not saved: {failure}</p>}
      <TokenHint controlToken={controlToken} />
    </Card>
  );
}

/** What the tab reads from the dialog's station setup: the tools, and the settings they and the checklist go by. */
type ToolSetup = Loaded<{ tools: ToolInfo[]; operator: Pick<OperatorSettings, "camera_type" | "camera_roles" | "require_calibration" | "auto_align" | "auto_align_available"> }>;

/** Why a tool that calibrates cameras cannot run at this station, as the end of its line in the list; null when
 * the station assigns a camera to one of the tool's roles, and for a tool that is not about one camera. */
export function noCameraReason(tool: ToolInfo, cameraRoles: Record<string, string | null>): string | null {
  const roles = tool.camera_roles ?? [];
  if (roles.length === 0 || roles.some((role) => typeof cameraRoles[role] === "string")) return null;
  const named = roles.map((role) => ROLE_LABELS[role] ?? role);
  const which = named.length === 1 ? `the ${named[0]} role` : `the ${named.slice(0, -1).join(", ")} or the ${named[named.length - 1]} role`;
  return `this station assigns no camera to ${which}; assign one on the Station tab to use this tool`;
}

/** The calibration tools this build knows about, each opened from here, and why an unavailable one cannot be.
 * The Open button of `focusTool` takes focus when the list first shows. */
function CalibrationTools({ stationSetup, onOpenTool, focusTool }: { stationSetup: ToolSetup; onOpenTool: (toolId: string) => void; focusTool: string | null }) {
  // The Open button of `focusTool`, once the list holds it.
  const returnTo = useRef<HTMLButtonElement | null>(null);
  const listed = stationSetup.kind === "loaded";
  // With the render that puts the list on the page, not in an effect after it: an effect may run in a later
  // task, and a key pressed in between would find focus on the dialog while the button is already in view.
  useLayoutEffect(() => {
    const button = returnTo.current;
    // The list arrives after the dialog took focus for itself. Only focus still resting there is handed on:
    // once the operator has moved it, a late list must not put it on a button that Enter would press. A tool
    // that can no longer be opened has a disabled button, which takes no focus.
    if (button !== null && document.activeElement === button.closest('[role="dialog"]')) button.focus();
  }, [listed]);
  if (stationSetup.kind !== "loaded") return <LoadState state={stationSetup} what="Calibration tools" />;
  const { tools, operator } = stationSetup.value;
  return (
    <Card title="Calibration tools" lead="Calibration and rectification. A tool opens only when this build can launch it; the others say why not.">
      <ul className="settings-list">
        {tools.map((tool) => {
          const forOtherCameras = tool.applies_to !== null && operator.camera_type !== null && tool.applies_to !== operator.camera_type;
          // A camera role the station leaves empty has nothing to calibrate: said here, where the tool would be opened.
          const noCamera = noCameraReason(tool, operator.camera_roles);
          const reason = !tool.available ? tool.unavailable_reason : forOtherCameras ? `for ${CAMERA_TYPE_LABELS[tool.applies_to ?? ""]?.split(" — ")[0] ?? tool.applies_to} stations` : noCamera;
          return (
            <li key={tool.id}>
              <div className="settings-list-main settings-list-main--stacked">
                <span className="settings-list-name">{tool.name}</span>
                <span className="settings-note" id={`tool-${tool.id}-why`}>
                  {tool.description}
                  {reason !== null && ` — ${reason}.`}
                </span>
              </div>
              <button ref={tool.id === focusTool ? returnTo : undefined} type="button" className="settings-quiet" disabled={!tool.available || forOtherCameras || noCamera !== null} aria-describedby={`tool-${tool.id}-why`} onClick={() => onOpenTool(tool.id)}>
                Open
              </button>
            </li>
          );
        })}
      </ul>
    </Card>
  );
}

/** What the Settings dialog gives its Devices tab. */
export interface DevicesTabProps {
  /** The flow as the page last read it, shown only until this tab's own, faster read first answers. */
  setup: SetupStatus | null;
  /** The run's control token; null until the operator has entered it, and the calibration requirement is read-only until then. */
  controlToken: string | null;
  /** Reads the station setup flow; the tab calls it on its own timer while it is shown. */
  loadSetup: (signal: AbortSignal, controlToken?: string | null) => Promise<SetupStatus>;
  /** The dialog's station setup: the tools, the camera type they are judged against, and the calibration choice. */
  stationSetup: ToolSetup;
  /** Saves whether calibration files are required; resolves once `stationSetup` carries the saved value. */
  saveRequireCalibration: (required: boolean) => Promise<void>;
  /** Saves whether kept takes are time-aligned automatically; left out, the switch saves nothing. */
  saveAutoAlign?: (on: boolean) => Promise<void>;
  /** Asked for when the operator opens a calibration tool, by the tool's id; the page shows it in place of Settings. */
  onOpenTool: (toolId: string) => void;
  /** The tool the operator has just come back from, by its id: its Open button takes the dialog's focus when the
   * tools are first listed, as a closed dialog returns focus to the control that opened it. Null or absent otherwise. */
  focusTool?: string | null;
}

/** Show whether station setup holds recording, each device and check as it stands now, the calibration
 * requirement, and the calibration tools. */
export function DevicesTab({ setup, controlToken, loadSetup, stationSetup, saveRequireCalibration, saveAutoAlign = () => Promise.resolve(), onOpenTool, focusTool = null }: DevicesTabProps) {
  // Bumped when the calibration requirement is saved: it changes what the checklist says, so the list is read
  // at once instead of on its timer.
  const [saves, countSave] = useReducer((n: number) => n + 1, 0);
  const live = useSetup(saves, { controlToken, intervalMs: DEVICES_REFRESH_MS, load: loadSetup });
  // Once the tab has answered, the page's older read must not stand in for a failed one: it would show a
  // device as it was up to ten seconds ago with no sign that the list had stopped following.
  const [answered, setAnswered] = useState(false);
  if (live !== null && !answered) setAnswered(true);
  const shown = live ?? (answered ? null : setup);
  return (
    <>
      {shown === null ? (
        <p className="settings-note tone-warning">The checks are unavailable: the backend did not answer.</p>
      ) : (
        <>
          <Verdict setup={shown} />
          <Checklist checks={shown.checks} />
        </>
      )}
      {stationSetup.kind === "loaded" && (
        <CalibrationRequirement required={stationSetup.value.operator.require_calibration} controlToken={controlToken} save={(required) => saveRequireCalibration(required).then(countSave)} />
      )}
      {/* Only from a backend that has the switch: one that sends none always aligns. */}
      {stationSetup.kind === "loaded" && stationSetup.value.operator.auto_align !== undefined && (
        <AlignmentSwitch on={stationSetup.value.operator.auto_align} available={stationSetup.value.operator.auto_align_available !== false} controlToken={controlToken} save={saveAutoAlign} />
      )}
      <CalibrationTools stationSetup={stationSetup} onOpenTool={onOpenTool} focusTool={focusTool} />
    </>
  );
}
