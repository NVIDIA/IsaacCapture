// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The Settings dialog: a tabbed modal over the page.
 *
 * Tabs, in the order an operator sets up a station: Station (the stations, the one in use, and each station's
 * cameras; the camera setup itself while there are no stations), Devices (the live checklist of what the station
 * in use needs, whether calibration files are required, and the calibration tools), Tasks (the catalogs the task
 * picker offers, imports, and the preselected task), Upload (whether finished recordings leave the station for
 * its remote storage, and its set-up), Display (this browser's choices, the hand view and the side panel among
 * them, and the keyboard shortcuts), Advanced (what the deployment is running with, read-only). Station, Tasks
 * and the calibration requirement are saved by the backend for every browser and need the run's control token
 * to change, as recording commands do; the rest of Devices only reports; Upload is the station's and is
 * described in `UploadTab`; Display is this browser's only; Advanced values are set where the backend is
 * launched.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import type { RenderPicture } from "./CameraAssignment";
import { CameraSetupCard } from "./CameraSetupCard";
import type { LiveKitStreamDescriptor } from "./captureProtocol";
import { DevicesTab } from "./DevicesTab";
import { OutcomeIcon } from "./outcomeMarks";
import { Card, LoadState, TokenHint, errorMessage, useAction, useEscapeToClose, useModalFocus, type Loaded } from "./settingsParts";
import { StationsCard } from "./StationsCard";
import type { UploadBackend } from "./uploadApi";
import { UploadTab } from "./UploadTab";
import { fetchSetup, type SetupStatus } from "./setupApi";
import {
  addStation,
  confirmLensFiles,
  deleteStation,
  fetchStations,
  previewCameraRoles,
  previewStationInUse,
  selectStation,
  updateStation,
  type LensConfirmation,
  type CameraVideo,
  type RolesPreview,
  type RoomVideo,
  type UnnamedAnswers,
  type StationChange,
  type StationListing,
} from "./stationsApi";
import {
  fetchOperatorSettings,
  fetchSettings,
  fetchTaskFile,
  fetchTaskFiles,
  fetchTools,
  importTaskFile,
  removeTaskFile,
  saveOperatorSettings,
  type CaptureCheckSettings,
  type EffectiveSettings,
  type OperatorSettings,
  type OperatorSettingsChange,
  type TaskFileContents,
  type TaskFileListing,
  type TaskFileSource,
  type ToolInfo,
} from "./settingsApi";

export interface StationSetup {
  /** The camera setup in effect: the station in use supplies it, else the values saved with the operator settings. */
  operator: OperatorSettings;
  tools: ToolInfo[];
  taskFiles: TaskFileListing;
  stations: StationListing;
}

/** The backend calls the dialog makes; tests inject fakes, the page uses the real ones. */
export interface SettingsBackend {
  loadDeployment: (signal: AbortSignal, controlToken?: string | null) => Promise<EffectiveSettings>;
  loadStationSetup: (signal: AbortSignal) => Promise<StationSetup>;
  /** Reads the station listing again for its video observations while the Station tab is open. Absent from a
   * stand-in that has none: the observations then stay as the listing first gave them. */
  loadStations?: (signal: AbortSignal) => Promise<StationListing>;
  loadTaskFile: (name: string, signal: AbortSignal) => Promise<TaskFileContents>;
  saveOperator: (controlToken: string, changes: OperatorSettingsChange) => Promise<OperatorSettings>;
  importTaskFile: (controlToken: string, source: TaskFileSource) => Promise<TaskFileListing & { file: TaskFileContents }>;
  removeTaskFile: (controlToken: string, name: string) => Promise<TaskFileListing>;
  addStation: (controlToken: string, fields: StationChange) => Promise<StationListing>;
  /** `unnamed`, here and below, carries the operator's answers about files that name no camera, by file name. */
  updateStation: (controlToken: string, id: string, changes: StationChange, unnamed?: UnnamedAnswers) => Promise<StationListing>;
  deleteStation: (controlToken: string, id: string) => Promise<StationListing>;
  selectStation: (controlToken: string, id: string | null, unnamed?: UnnamedAnswers) => Promise<StationListing>;
  /** What saving a change of camera roles would do to the calibration files, for a station by its id or for the
   * Camera setup with null. Absent from a backend stand-in that answers no dry run. */
  previewRoles?: (controlToken: string, station: string | null, cameraRoles: Record<string, string | null>, unnamed?: UnnamedAnswers) => Promise<RolesPreview>;
  /** What putting a station in use, or none with null, would do to the calibration files; nothing is changed.
   * Absent from a backend stand-in that answers no such dry run: the station in use then changes at the press. */
  previewSelect?: (controlToken: string, station: string | null, unnamed?: UnnamedAnswers) => Promise<RolesPreview>;
  /** Confirms files that name no camera, each as the file of the camera named with it, the one the page showed in
   * its role. Absent from a stand-in that takes none. */
  confirmLens?: (controlToken: string, files: LensConfirmation[]) => Promise<StationListing>;
  /** The start-of-day flow, which the Devices tab reads on its own, faster timer. */
  loadSetup: (signal: AbortSignal, controlToken?: string | null) => Promise<SetupStatus>;
}

export const REAL_SETTINGS_BACKEND: SettingsBackend = {
  loadDeployment: fetchSettings,
  loadStationSetup: async (signal) => {
    const [operator, tools, taskFiles, stations] = await Promise.all([
      fetchOperatorSettings(signal),
      fetchTools(signal),
      fetchTaskFiles(signal),
      fetchStations(signal),
    ]);
    return { operator, tools, taskFiles, stations };
  },
  loadStations: fetchStations,
  loadTaskFile: fetchTaskFile,
  saveOperator: saveOperatorSettings,
  importTaskFile,
  removeTaskFile,
  addStation,
  updateStation,
  deleteStation,
  selectStation,
  // The dry runs take a signal before the answers; the dialog abandons none.
  previewRoles: (controlToken, station, cameraRoles, unnamed) => previewCameraRoles(controlToken, station, cameraRoles, undefined, unnamed),
  previewSelect: (controlToken, station, unnamed) => previewStationInUse(controlToken, station, undefined, unnamed),
  confirmLens: confirmLensFiles,
  loadSetup: fetchSetup,
};

export type SettingsTab = "station" | "devices" | "tasks" | "upload" | "display" | "advanced";

const TABS: ReadonlyArray<{ id: SettingsTab; label: string }> = [
  { id: "station", label: "Station" },
  { id: "devices", label: "Devices" },
  { id: "tasks", label: "Tasks" },
  { id: "upload", label: "Upload" },
  { id: "display", label: "Display" },
  { id: "advanced", label: "Advanced" },
];

export interface SettingsPanelProps {
  open: boolean;
  onClose: () => void;
  /** The current side-panel width and its default, for the Display tab. */
  sidebarWidth: number;
  sidebarDefault: number;
  onResetSidebar: () => void;
  /** Whether the side panel is open on the recording screen, for the Display tab. */
  sidebarOpen: boolean;
  /** Opens or closes the side panel and remembers the choice in this browser. */
  onSidebarOpen: (open: boolean) => void;
  /** Whether the hand view is shown on the recording screen, for the Display tab. */
  handViewShown: boolean;
  /** Shows or hides the hand view and remembers the choice in this browser. */
  onHandViewShown: (shown: boolean) => void;
  /** The run's control token once the operator has entered it in the recording panel; null until then. */
  controlToken: string | null;
  /** The cameras the current session offers, by name. */
  cameraSources?: string[];
  /** The LiveKit streams the current session offers, which a station's editor shows as its cameras' live pictures; none by default. */
  liveKitStreams?: LiveKitStreamDescriptor[];
  /** Draws a camera's picture in place of the live one, for a test or a harness without video. */
  renderPicture?: RenderPicture;
  /** The start-of-day flow as the page last read it; null while it could not be read. */
  setup?: SetupStatus | null;
  /** Asked for when the operator opens a calibration tool from the Devices tab, by the tool's id. The page shows
   * the tool in place of this dialog, since only one dialog is open at a time. */
  onOpenTool: (toolId: string) => void;
  initialTab?: SettingsTab;
  /** The calibration tool the operator has just closed, by its id, when the dialog is opened by closing it. Its
   * Open button on the Devices tab takes focus once listed, so focus returns to the control the tool was opened
   * from. Null for any other opening. */
  initialFocusTool?: string | null;
  /** The operator's name as the page has it, which the Upload tab sends with a save; null or absent for none. */
  operatorName?: string | null;
  backend?: SettingsBackend;
  /** The calls the Upload tab makes; the real routes unless a test passes fakes. */
  uploadBackend?: UploadBackend;
}

/** Loads `load` each time the dialog opens, so a backend restart shows its new values; abandons a load the
 * dialog closed on. */
function useLoaded<T>(open: boolean, load: (signal: AbortSignal) => Promise<T>): [Loaded<T>, (update: (value: T) => T) => void] {
  const [state, setState] = useState<Loaded<T>>({ kind: "loading" });
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setState({ kind: "loading" });
    load(controller.signal).then(
      (value) => setState({ kind: "loaded", value }),
      (error: unknown) => {
        if (!controller.signal.aborted) setState({ kind: "error", message: errorMessage(error) });
      },
    );
    return () => controller.abort();
  }, [open, load]);
  /** Apply successful local changes only after initial setup has loaded. */
  const update = (change: (value: T) => T) => setState((current) => (current.kind === "loaded" ? { kind: "loaded", value: change(current.value) } : current));
  return [state, update];
}

/** How often the Station tab reads the video observations again while it is open. */
const VIDEO_REFRESH_MS = 2000;

/** The video observations of the latest successful read, by camera name, and the room's. */
interface VideoObservations {
  cameras: Map<string, CameraVideo | undefined>;
  room: RoomVideo | undefined;
}

/** Reads the video observations again every few seconds while `active`, one read at a time. Only the
 * observations are taken, never the listing itself, so nothing the operator has typed or saved is replaced.
 * A read that was in flight when the tab closed, the backend changed or a new listing arrived is abandoned.
 * `stale` is set while the latest read failed: the observations are then the last ones that were read. */
function useVideoObservations(active: boolean, load: ((signal: AbortSignal) => Promise<StationListing>) | undefined, listing: StationListing | null): { observed: VideoObservations | null; stale: boolean } {
  const [observed, setObserved] = useState<VideoObservations | null>(null);
  const [stale, setStale] = useState(false);
  useEffect(() => {
    if (!active || load === undefined) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = () => {
      load(controller.signal).then(
        (listing) => {
          if (controller.signal.aborted) return;
          setObserved({ cameras: new Map((listing.cameras ?? []).map((camera) => [camera.name, camera.video])), room: listing.video });
          setStale(false);
          timer = setTimeout(poll, VIDEO_REFRESH_MS);
        },
        () => {
          if (controller.signal.aborted) return;
          setStale(true);
          timer = setTimeout(poll, VIDEO_REFRESH_MS);
        },
      );
    };
    timer = setTimeout(poll, VIDEO_REFRESH_MS);
    return () => {
      controller.abort();
      clearTimeout(timer);
      setObserved(null);
      setStale(false);
    };
  // A new saved listing supersedes what was read before it: reading starts over, so a delayed answer cannot overlay it.
  }, [active, load, listing]);
  return { observed, stale };
}

/** The listing with the latest video observations laid over its cameras and room; the rest is untouched. Once a
 * read has succeeded its answer is the whole truth: a room or camera it no longer reports shows nothing, not what
 * the listing first said. */
function withObservations(listing: StationListing, observed: VideoObservations | null): StationListing {
  if (observed === null) return listing;
  return {
    ...listing,
    video: observed.room,
    cameras: listing.cameras?.map((camera) => ({ ...camera, video: observed.cameras.get(camera.name) })),
  };
}

/** What the room as a whole is waiting for, once for all cameras; null when it waits for nothing. */
export function roomVideoLine(room: RoomVideo | undefined): string | null {
  if (room === undefined) return null;
  if (room.waiting) return `Video room: ${room.waiting}`;
  if (room.timing_problem) return `Video timing: ${room.timing_problem}`;
  return null;
}

/** A dash for an absent value, so the row still shows the setting exists. */
function orDash(value: string | number | null | undefined): string {
  return value === null || value === undefined || value === "" ? "—" : String(value);
}

/** Display boolean deployment settings in human-readable form. */
function onOff(value: boolean): string {
  return value ? "On" : "Off";
}

/** Display a list without leaving an empty settings value. */
function list(values: readonly string[]): string {
  return values.length === 0 ? "none" : values.join(", ");
}

/** Render a labelled read-only setting with optional monospace text. */
function Row({ label, value, mono = false }: { label: string; value: string; mono?: boolean }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd className={mono ? "selectable" : undefined}>{value}</dd>
    </div>
  );
}

// --- Station ---------------------------------------------------------------------------------------------------

/** The stations and the one in use; each station's cameras are edited in its own row. While there are no
 * stations the camera setup is edited here instead, since no station holds it yet, with the same camera list. */
function StationTab({
  stationSetup,
  videoStale,
  setup,
  controlToken,
  backend,
  cameraSources,
  liveKitStreams,
  renderPicture,
  setupUnread,
  onReload,
  onStations,
  onSetup,
}: {
  stationSetup: Loaded<StationSetup>;
  /** Whether the latest read of the video observations failed, so those on screen may be out of date. */
  videoStale: boolean;
  setup: SetupStatus | null;
  controlToken: string | null;
  backend: SettingsBackend;
  cameraSources: string[];
  /** The LiveKit streams the session offers, for the live pictures of a station's editor; undefined for none. */
  liveKitStreams: LiveKitStreamDescriptor[] | undefined;
  /** Draws a camera's picture in place of the live one; undefined for the live pictures. */
  renderPicture: RenderPicture | undefined;
  /** Whether the station setup could not be read again after the registry changed, so the camera setup on screen may be a deleted station's. */
  setupUnread: boolean;
  onReload: () => void;
  onStations: (stations: StationListing) => void;
  onSetup: (update: (value: StationSetup) => StationSetup) => void;
}) {
  // A camera setup save in flight: the first station inherits the saved setup, so it must not be added over it.
  const [savingCameras, setSavingCameras] = useState(false);
  if (stationSetup.kind !== "loaded") return <LoadState state={stationSetup} what="Station setup" />;
  const { operator, stations } = stationSetup.value;
  const roomLine = roomVideoLine(stations.video);
  const empty = stations.stations.length === 0;
  // With no station the camera setup on screen is what the first one inherits, so it must be the saved one.
  const unknownSetup = empty && setupUnread;
  /** Save the camera setup, holding the first station's creation until the save has answered; resolves to what the
   * backend says the save did to the calibration files. */
  const saveCameras = (changes: OperatorSettingsChange): Promise<readonly string[]> => {
    if (controlToken === null) return Promise.resolve([]);
    setSavingCameras(true);
    return backend
      .saveOperator(controlToken, changes)
      .then((saved) => {
        onSetup((value) => ({ ...value, operator: saved }));
        // With no station in use these roles are the ones the run goes by: the listing is read again for what it
        // now says of them (a restart that is needed, lens files that wait to be confirmed).
        if (changes.camera_roles !== undefined) onReload();
        return saved.moved ?? [];
      })
      .finally(() => setSavingCameras(false));
  };
  // The port labels belong to the camera setup as the type and the roles do, and go with them to the first station.
  const setupLabels = operator.camera_labels ?? {};
  const cameraSetupShown = empty && !unknownSetup;
  return (
    <>
      {roomLine !== null && <p className="settings-note">{roomLine}</p>}
      {videoStale && <p className="settings-note tone-warning">The video status could not be read again; what is shown may be out of date.</p>}
      <StationsCard
        listing={stations}
        controlToken={controlToken}
        backend={backend}
        // The first station takes over the camera setup saved before any station existed.
        inherited={{ camera_type: operator.camera_type, camera_roles: operator.camera_roles, ...(Object.keys(setupLabels).length > 0 ? { camera_labels: setupLabels } : {}) }}
        held={savingCameras || unknownSetup}
        cameraSources={cameraSources}
        headset={setup?.headset ?? null}
        liveKitStreams={liveKitStreams}
        renderPicture={renderPicture}
        // The Camera setup card holds the roles in effect while there is no station, and says what they mean.
        rolesSaidBelow={cameraSetupShown}
        onListing={onStations}
        // A change that failed may still have changed what the listing says: it is read again.
        onReload={onReload}
      />
      {unknownSetup && (
        <p className="settings-note tone-warning">
          The camera setup could not be read again, so it cannot be edited or handed to a new station yet.{" "}
          <button type="button" className="settings-quiet" onClick={onReload}>
            Read again
          </button>
        </p>
      )}
      {cameraSetupShown && (
        <CameraSetupCard operator={operator} cameraSources={cameraSources} controlToken={controlToken} save={saveCameras} listing={stations} liveKitStreams={liveKitStreams} renderPicture={renderPicture} backend={backend} onListing={onStations} onReload={onReload} />
      )}
    </>
  );
}

// --- Tasks -----------------------------------------------------------------------------------------------------

/** Manage the selected catalog, task defaults and browser uploads. */
function TasksTab({
  stationSetup,
  controlToken,
  backend,
  onSetup,
}: {
  stationSetup: Loaded<StationSetup>;
  controlToken: string | null;
  backend: SettingsBackend;
  onSetup: (update: (value: StationSetup) => StationSetup) => void;
}) {
  if (stationSetup.kind !== "loaded") return <LoadState state={stationSetup} what="Task catalogs" />;
  const { operator, taskFiles } = stationSetup.value;
  const canChange = controlToken !== null;
  return (
    <>
      <Card title="Catalogs" lead="The task lists this station can pick from. One is offered in the recording panel's task editor.">
        <CatalogList
          listing={taskFiles}
          chosen={operator.task_file}
          canChange={canChange}
          onChoose={(name) =>
            controlToken !== null &&
            backend.saveOperator(controlToken, { task_file: name, preselected_task: null }).then((saved) => onSetup((value) => ({ ...value, operator: saved })))
          }
          onRemove={(name) =>
            controlToken !== null &&
            backend.removeTaskFile(controlToken, name).then((listing) =>
              onSetup((value) => ({
                ...value,
                taskFiles: listing,
                // A removed catalog cannot stay the picker's source.
                operator: value.operator.task_file === name ? { ...value.operator, task_file: null, preselected_task: null } : value.operator,
              })),
            )
          }
        />
        <TokenHint controlToken={controlToken} />
      </Card>
      <Card title="Add a catalog" lead="Choose a CSV file from this browser in the studio or Mid Train layout.">
        <ImportCatalog
          canChange={canChange}
          doImport={(source) => (controlToken === null ? Promise.reject(new Error("no control token")) : backend.importTaskFile(controlToken, source))}
          onImported={(result) => onSetup((value) => ({ ...value, taskFiles: { files: result.files, imported: result.imported } }))}
        />
      </Card>
      {operator.task_file !== null && (
        <Card title="Preselected task" lead="Filled into the task editor when the station's task is still unset, so a standing task is one keypress away.">
          <PreselectedTask
            key={`${operator.task_file}:${operator.preselected_task ?? ""}`}
            fileName={operator.task_file}
            current={operator.preselected_task}
            canChange={canChange}
            loadTaskFile={backend.loadTaskFile}
            save={(task) => (controlToken === null ? Promise.resolve() : backend.saveOperator(controlToken, { preselected_task: task }).then((saved) => onSetup((value) => ({ ...value, operator: saved }))))}
          />
        </Card>
      )}
    </>
  );
}

/** List catalogs and allow removal only after the selected catalog is released. */
function CatalogList({
  listing,
  chosen,
  canChange,
  onChoose,
  onRemove,
}: {
  listing: TaskFileListing;
  chosen: string | null;
  canChange: boolean;
  onChoose: (name: string | null) => false | Promise<void>;
  onRemove: (name: string) => false | Promise<void>;
}) {
  const [{ busy, failure }, run] = useAction();
  if (listing.files.length === 0) return <p className="settings-note">No catalogs yet. Add one below.</p>;
  const imported = new Set(listing.imported);
  return (
    <>
      <ul className="settings-list" aria-label="Task catalogs">
        {listing.files.map((name) => (
          <li key={name} className={chosen === name ? "settings-list-item--on" : undefined}>
            <label className="settings-list-main">
              <input
                type="radio"
                name="task-file"
                checked={chosen === name}
                disabled={!canChange || busy}
                onChange={() => run(async () => void (await onChoose(name)))}
                aria-label={`Use ${name} in the task editor`}
              />
              <span className="settings-list-name">{name}</span>
              {imported.has(name) && <span className="settings-badge">imported</span>}
              {chosen === name && <span className="settings-badge settings-badge--on">in task editor</span>}
            </label>
            {imported.has(name) && (
              <button type="button" className="settings-quiet" disabled={!canChange || busy || chosen === name} title={chosen === name ? "Choose another catalog or Free text only before removing this catalog." : undefined} onClick={() => run(async () => void (await onRemove(name)))}>
                Remove
              </button>
            )}
          </li>
        ))}
      </ul>
      <div className="settings-actions">
        <button type="button" className="settings-quiet" disabled={!canChange || busy || chosen === null} onClick={() => run(async () => void (await onChoose(null)))}>
          Free text only
        </button>
        {failure !== null && <span className="settings-note tone-warning">{failure}</span>}
      </div>
    </>
  );
}

/** Upload a browser-selected CSV through the authenticated catalog API. */
function ImportCatalog({
  canChange,
  doImport,
  onImported,
}: {
  canChange: boolean;
  doImport: (source: TaskFileSource) => Promise<TaskFileListing & { file: TaskFileContents }>;
  onImported: (result: TaskFileListing & { file: TaskFileContents }) => void;
}) {
  const [done, setDone] = useState<string | null>(null);
  const [{ busy, failure }, run] = useAction();
  const fileInput = useRef<HTMLInputElement | null>(null);
  /** Refresh the catalog listing after a successful upload. */
  const finish = (result: TaskFileListing & { file: TaskFileContents }) => {
    onImported(result);
    setDone(`Imported ${result.file.name}: ${result.file.tasks.length} task${result.file.tasks.length === 1 ? "" : "s"}.`);
  };
  return (
    <>
      <div className="settings-import-row">
        <input
          ref={fileInput}
          type="file"
          accept=".csv,text/csv"
          className="visually-hidden"
          aria-label="Choose a CSV file"
          disabled={!canChange || busy}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file === undefined) return;
            run(() => file.text().then((content) => doImport({ name: file.name, content })).then(finish));
            e.target.value = "";
          }}
        />
        <button type="button" className="settings-quiet" disabled={!canChange || busy} onClick={() => fileInput.current?.click()}>
          Choose file…
        </button>
      </div>
      {done !== null && failure === null && <p className="settings-note">{done}</p>}
      {failure !== null && <p className="settings-note tone-warning">Not imported: {failure}</p>}
      {!canChange && <p className="settings-note settings-note--hint">Enter the control token in the recording panel to import.</p>}
    </>
  );
}

/** Choose a default from the tasks in the selected catalog. */
function PreselectedTask({
  fileName,
  current,
  canChange,
  loadTaskFile,
  save,
}: {
  fileName: string;
  current: string | null;
  canChange: boolean;
  loadTaskFile: SettingsBackend["loadTaskFile"];
  save: (task: string | null) => Promise<void>;
}) {
  const [file, setFile] = useState<Loaded<TaskFileContents>>({ kind: "loading" });
  const [choice, setChoice] = useState<string | null>(current);
  const [{ busy, failure }, run] = useAction();
  useEffect(() => {
    const controller = new AbortController();
    loadTaskFile(fileName, controller.signal).then(
      (value) => setFile({ kind: "loaded", value }),
      (error: unknown) => {
        if (!controller.signal.aborted) setFile({ kind: "error", message: errorMessage(error) });
      },
    );
    return () => controller.abort();
  }, [fileName, loadTaskFile]);
  if (file.kind !== "loaded") return <LoadState state={file} what={fileName} />;
  const known = file.value.tasks.some((task) => task.name === current);
  return (
    <>
      <select className="settings-input" aria-label="Preselected task" value={choice ?? ""} disabled={!canChange || busy} onChange={(e) => setChoice(e.target.value === "" ? null : e.target.value)}>
        <option value="">None</option>
        {file.value.tasks.map((task) => (
          <option key={task.name} value={task.name}>
            {task.name} — {task.instruction}
          </option>
        ))}
      </select>
      {current !== null && !known && <p className="settings-note tone-warning">The saved task "{current}" is not in {fileName} any more.</p>}
      <div className="settings-actions">
        <button type="button" className="settings-primary" disabled={!canChange || busy || choice === current} onClick={() => run(() => save(choice))}>
          {busy ? "Saving…" : "Save preselected task"}
        </button>
        {failure !== null && <span className="settings-note tone-warning">Not saved: {failure}</span>}
      </div>
    </>
  );
}

// --- Display ---------------------------------------------------------------------------------------------------

/** How the start key is pressed, said after what it starts: the list shows the key once, like every other. */
const START_KEY_TWICE = "press S twice in quick succession";

const SHORTCUTS: ReadonlyArray<[string, string]> = [
  ["s", `Record: ${START_KEY_TWICE}`],
  ["w", "Stop and save"],
  ["a", "Discard"],
  ["t", "Edit task"],
  ["r", "New batch"],
  ["Space", "Voice commands on/off"],
  ["Enter / Esc", "Save / cancel the task editor"],
];

/** The same three keys inside a calibration tool that records a take, each with what it does there. A tool shows
 * the key beside the button it presses. */
const TAKE_TOOL_SHORTCUTS: ReadonlyArray<[string, string]> = [
  ["s", `Start recording the calibration take: ${START_KEY_TWICE}`],
  ["w", "Stop the calibration take and keep it"],
  ["a", "Discard the calibration take"],
];

/** Where those keys apply, said over their list. */
export const TAKE_TOOL_SHORTCUTS_WHERE =
  "On the Record step of Headset calibration, of Wrist camera calibration and of Controller–glove offset. The recording page's own shortcuts are suspended while a tool is open, so a key pressed there acts on the tool's take only.";

/** The keys the Glove calibration tool takes, each with what it does there. */
const GLOVE_TOOL_SHORTCUTS: ReadonlyArray<[string, string]> = [
  ["s", `Start the calibration from the tool's first screen, then start each step when it waits (Ready): ${START_KEY_TWICE}`],
  ["a", "Cancel the calibration"],
];

/** What is said over that list: why the third key is missing from it. */
export const GLOVE_TOOL_SHORTCUTS_WHERE = "A step ends by itself once the glove software has read it, so W does nothing there.";

/** A list of keys, each beside what it does. */
function ShortcutList({ label, shortcuts }: { label: string; shortcuts: ReadonlyArray<[string, string]> }) {
  return (
    <dl className="kv-list settings-shortcuts" aria-label={label}>
      {shortcuts.map(([key, action]) => (
        <div key={key}>
          <dt>{action}</dt>
          <dd>
            <kbd>{key}</kbd>
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** This browser's choices: whether the hand view is shown, whether the side panel is open and how wide it is; then
 * the shortcuts. */
function DisplayTab({
  sidebarWidth,
  sidebarDefault,
  onResetSidebar,
  sidebarOpen,
  onSidebarOpen,
  handViewShown,
  onHandViewShown,
}: Pick<SettingsPanelProps, "sidebarWidth" | "sidebarDefault" | "onResetSidebar" | "sidebarOpen" | "onSidebarOpen" | "handViewShown" | "onHandViewShown">) {
  return (
    <>
      <Card title="Hand view" lead="Remembered in this browser only.">
        <label className="settings-check">
          <input type="checkbox" checked={handViewShown} aria-describedby="hand-view-help" onChange={(e) => onHandViewShown(e.target.checked)} />
          Show the hand view
        </label>
        <p className="settings-note" id="hand-view-help">
          A drawing of both hands as the gloves report them, at the top of the side panel. It is there to see that the gloves are tracking and the fingers move. It changes nothing in what is recorded.
        </p>
      </Card>
      <Card title="Layout" lead="Remembered in this browser only.">
        <label className="settings-check">
          <input type="checkbox" checked={sidebarOpen} aria-describedby="side-panel-help" onChange={(e) => onSidebarOpen(e.target.checked)} />
          Show the side panel
        </label>
        <p className="settings-note" id="side-panel-help">
          The hand view, the 3D view and the details, beside the cameras. Closed, the cameras, the status bar and the controls take the full width, and the Open side panel button brings it back. Its width is kept.
        </p>
        <dl className="kv-list">
          <Row label="Side panel width" value={`${sidebarWidth} px${sidebarWidth === sidebarDefault ? " (default)" : ""}`} />
        </dl>
        <div className="settings-actions">
          <button type="button" className="settings-quiet" onClick={onResetSidebar} disabled={sidebarWidth === sidebarDefault}>
            Reset side panel width
          </button>
          <span className="settings-note">Drag the divider between the cameras and the side panel to change it.</span>
        </div>
      </Card>
      <Card title="Keyboard shortcuts" lead="Active while no text field has focus.">
        <ShortcutList label="On the recording page" shortcuts={SHORTCUTS} />
        <h4 className="check-group">In a calibration tool that records a take</h4>
        <p className="settings-note">{TAKE_TOOL_SHORTCUTS_WHERE}</p>
        <ShortcutList label="In a calibration tool that records a take" shortcuts={TAKE_TOOL_SHORTCUTS} />
        <h4 className="check-group">In Glove calibration</h4>
        <p className="settings-note">{GLOVE_TOOL_SHORTCUTS_WHERE}</p>
        <ShortcutList label="In Glove calibration" shortcuts={GLOVE_TOOL_SHORTCUTS} />
      </Card>
    </>
  );
}

// --- Advanced --------------------------------------------------------------------------------------------------

/** A number of seconds as the checks' limits are written, or a dash when the backend did not send it. */
function seconds(value: number | undefined): string {
  return value === undefined ? "—" : `${value} s`;
}

/** What a finding does to a take: marks it bad, or only warns. */
function marksBad(value: boolean | undefined): string {
  return value === undefined ? "—" : value ? "marks the take bad" : "warning only";
}

/** The capture checks' thresholds in force, the file they started from and what the station changed. Read-only.
 * The backend's notices lead the card: they say in sentences when this station runs with the checks or the camera
 * rate rule switched off or loosened, which the rows below would only show to someone who knows the built-in values. */
function CaptureChecksCard({ checks }: { checks: CaptureCheckSettings }) {
  const guardrails = checks.effective?.guardrails ?? {};
  const duration = checks.effective?.duration ?? {};
  const overrides = Object.entries(checks.station_overrides).map(([key, value]) => `${key} = ${typeof value === "object" ? JSON.stringify(value) : String(value)}`);
  const notices = checks.notices ?? [];
  return (
    <Card title="Capture checks" lead="EGOCAP_QC_CONFIG · the station file's data_check section — each take is judged once, after it stops">
      {notices.length > 0 && (
        <ul className="capture-check-notices" aria-label="How this station's checks differ from the built-in ones">
          {notices.map((notice) => (
            <li key={notice}>
              <OutcomeIcon shape="flagged" />
              <span>{notice}</span>
            </li>
          ))}
        </ul>
      )}
      <dl className="kv-list">
        {checks.error !== null && <Row label="Status" value={checks.error} />}
        <Row label="Defaults file" value={orDash(checks.defaults_file)} mono />
        <Row label="SHA-256" value={orDash(checks.defaults_sha256)} mono />
        <Row label="Station overrides" value={list(overrides)} mono={overrides.length > 0} />
        {checks.effective !== null && (
          <>
            <Row label="Checks" value={guardrails.enabled === undefined ? "—" : onOff(guardrails.enabled)} />
            <Row
              label="A take marked bad is"
              value={guardrails.quarantine === undefined ? "—" : guardrails.quarantine ? "quarantined: set aside under _quarantine, not time-aligned" : "flagged: kept with its session, not time-aligned"}
            />
            <Row
              label="Camera minimum rate"
              value={guardrails.camera_min_fps_enabled === false ? "Off" : `${orDash(guardrails.camera_min_fps_ratio)} of each camera's rate; below it the take is rejected and its media removed`}
            />
            <Row label="Frozen stream" value={guardrails.freeze_enabled === false ? "Off" : `${seconds(guardrails.freeze_seconds)} without change marks the take bad`} />
            <Row label="Gloves" value={guardrails.gloves_expected === undefined ? "—" : guardrails.gloves_expected ? "judged and required" : "not expected"} />
            <Row label="Tracking gap" value={`${seconds(guardrails.tracking_gap_seconds)}, ${marksBad(guardrails.tracking_gap_marks_bad)}`} />
            <Row label="Take length" value={`${orDash(duration.default?.min_duration_s)} to ${seconds(duration.default?.max_duration_s)}, ${marksBad(duration.marks_bad)}`} />
          </>
        )}
      </dl>
    </Card>
  );
}

/** Show authenticated deployment details without exposing secrets. */
function AdvancedTab({ deployment }: { deployment: Loaded<EffectiveSettings> }) {
  if (deployment.kind !== "loaded") return <LoadState state={deployment} what="Deployment settings" />;
  const { capture, preview, station, recording, quality_checks: checks, visualization, recordings_browser, task_files, origins } = deployment.value;
  const viewAddress = visualization.host === null ? null : `${visualization.host}:${orDash(visualization.port)}`;
  return (
    <>
      <p className="settings-lead">Set where the backend is launched (environment or station file); a change applies on restart.</p>
      <Card title="Capture" lead="EGOCAP_CAPTURE_SERVER_URL · EGOCAP_CAPTURE_SOURCES · EGOCAP_CAPTURE_PLUGINS">
        <dl className="kv-list">
          <Row label="CaptureServer" value={capture.server_url} mono />
          <Row label="Station label" value={capture.station_label} />
          <Row label="Profile" value={capture.profile_label} />
          <Row label="Tracking sources" value={list(capture.sources)} />
          <Row label="Plugins" value={list(capture.plugins)} />
          <Row label="Preview rate, tracking" value={`${preview.tracking_sample_hz} Hz`} />
        </dl>
      </Card>
      <Card title="Station file" lead="EGOCAP_STATION_CONFIG — an invalid file blocks recording and camera requests">
        <dl className="kv-list">
          <Row label="File" value={station.path === null ? "not configured" : station.path} mono />
          {station.error !== null && <Row label="Status" value={station.error} />}
          <Row label="Station id" value={orDash(station.id)} />
          <Row label="Operator prefill" value={orDash(station.operator_name)} />
          <Row label="Auto-fill operator" value={onOff(station.auto_fill_operator_name)} />
          <Row label="Initial task" value={orDash(station.task_description)} />
          <Row label="Data dir" value={orDash(station.data_dir)} mono />
        </dl>
      </Card>
      <Card title="Recording">
        <dl className="kv-list">
          <Row label="Output root" value={recording.output_root} mono />
          <Row label="Recordings browser" value={onOff(recordings_browser.enabled)} />
          <Row label="Task catalog directory" value={task_files.dir} mono />
          <Row label="Task catalog available" value={task_files.available ? "Yes" : "No — directory missing"} />
        </dl>
      </Card>
      {checks !== undefined && <CaptureChecksCard checks={checks} />}
      <Card title="3D view" lead="EGOCAP_VISER_* — Viser has no authentication, so it binds to loopback unless told otherwise">
        <dl className="kv-list">
          <Row label="Enabled" value={onOff(visualization.enabled)} />
          {visualization.error !== null && <Row label="Status" value={visualization.error} />}
          <Row label="Bind address" value={orDash(viewAddress)} mono />
          <Row label="Public URL" value={orDash(visualization.public_url)} mono />
          <Row label="Device profile" value={orDash(visualization.device)} />
          <Row label="Head model" value={orDash(visualization.head_model)} mono />
          <Row label="Head model scale" value={orDash(visualization.head_model_scale)} />
        </dl>
      </Card>
      <Card title="Access" lead="EGOCAP_ALLOWED_ORIGINS · EGOCAP_TRUSTED_HOSTNAMES — who may open the live session socket">
        <dl className="kv-list">
          <Row label="Allowed origins" value={list(origins.allowed)} mono />
          <Row
            label="Trusted hostnames"
            value={origins.trusted_hostnames === null ? "derived from each request (development default)" : list(origins.trusted_hostnames)}
            mono={origins.trusted_hostnames !== null}
          />
        </dl>
      </Card>
    </>
  );
}

// --- Shell -----------------------------------------------------------------------------------------------------

/** Present station settings in a modal that owns focus until it closes. */
export function SettingsPanel({
  open,
  onClose,
  sidebarWidth,
  sidebarDefault,
  onResetSidebar,
  sidebarOpen,
  onSidebarOpen,
  handViewShown,
  onHandViewShown,
  controlToken,
  cameraSources = [],
  liveKitStreams,
  renderPicture,
  setup = null,
  onOpenTool,
  initialTab = "station",
  initialFocusTool = null,
  operatorName = null,
  backend = REAL_SETTINGS_BACKEND,
  uploadBackend,
}: SettingsPanelProps) {
  const dialogRef = useModalFocus(open);
  const [tab, setTab] = useState<SettingsTab>(initialTab);
  // The tool whose Open button takes focus when the Devices tab lists it. Given up at the first change of section:
  // from then on focus is where the operator's own navigation puts it.
  const [focusTool, setFocusTool] = useState(initialFocusTool);
  /** Reload restricted details when the active credential changes. */
  const loadDeployment = useCallback((signal: AbortSignal) => backend.loadDeployment(signal, controlToken), [backend, controlToken]);
  const [deployment] = useLoaded(open && controlToken !== null, loadDeployment);
  const { loadStationSetup } = backend;
  const [stationSetup, applyStationSetup] = useLoaded(open, loadStationSetup);
  const { observed, stale: videoStale } = useVideoObservations(open && tab === "station", backend.loadStations, stationSetup.kind === "loaded" ? stationSetup.value.stations : null);
  const shownSetup: Loaded<StationSetup> = stationSetup.kind === "loaded" ? { kind: "loaded", value: { ...stationSetup.value, stations: withObservations(stationSetup.value.stations, observed) } } : stationSetup;
  // The newest read of the station setup asked for after a change, and whether it is still to answer. A read is
  // a picture of the backend from when it was sent, so only the newest may replace what the dialog shows.
  const reloads = useRef({ latest: 0, pending: false });
  // Whether the newest of those reads failed, leaving the camera setup on screen older than the registry.
  const [setupUnread, setSetupUnread] = useState(false);

  // Whether the Upload tab has its form or its question open: Escape then answers that, and does not close the dialog.
  const [questionOpen, setQuestionOpen] = useState(false);

  useEscapeToClose(open && !questionOpen, onClose);

  if (!open) return null;

  /** Read the station setup again, and show it unless a newer read or change has been made by the time it answers. */
  const reloadStationSetup = () => {
    const mine = ++reloads.current.latest;
    reloads.current.pending = true;
    /** Whether this read is still the newest; if so it is no longer pending. */
    const settled = () => {
      if (reloads.current.latest !== mine) return false;
      reloads.current.pending = false;
      return true;
    };
    loadStationSetup(new AbortController().signal).then(
      (fresh) => {
        if (!settled()) return;
        applyStationSetup(() => fresh);
        setSetupUnread(false);
      },
      () => {
        // Whatever the change did, what could not be read is the setup that goes with it.
        if (settled()) setSetupUnread(true);
      },
    );
  };
  /** Apply a saved change to what the dialog shows. A read still on its way was sent before this change and
   * would put the older value back, so it is replaced by a new one. */
  const updateStationSetup = (update: (value: StationSetup) => StationSetup) => {
    applyStationSetup(update);
    if (reloads.current.pending) reloadStationSetup();
  };
  /** Show a changed registry at once, then read the station setup again: the station in use supplies the camera
   * type and roles the rest of the dialog and the page's tiles go by, so a change of it changes those. */
  const setStations = (stations: StationListing) => {
    applyStationSetup((value) => ({ ...value, stations }));
    reloadStationSetup();
  };
  /** Save whether calibration files are required, and show the saved value. */
  const saveRequireCalibration = (required: boolean): Promise<void> =>
    controlToken === null ? Promise.resolve() : backend.saveOperator(controlToken, { require_calibration: required }).then((saved) => updateStationSetup((value) => ({ ...value, operator: saved })));
  /** Save whether kept takes are time-aligned automatically, and show the saved value. */
  const saveAutoAlign = (on: boolean): Promise<void> =>
    controlToken === null ? Promise.resolve() : backend.saveOperator(controlToken, { auto_align: on }).then((saved) => updateStationSetup((value) => ({ ...value, operator: saved })));

  return (
    <>
      <div className="settings-backdrop" onClick={onClose} aria-hidden="true" />
      <div ref={dialogRef} tabIndex={-1} className="settings-modal" role="dialog" aria-modal="true" aria-label="Settings">
        <nav className="settings-nav" aria-label="Settings sections">
          <h2>Settings</h2>
          {TABS.map((entry) => (
            <button
              key={entry.id}
              type="button"
              className={`settings-tab${tab === entry.id ? " settings-tab--on" : ""}`}
              aria-current={tab === entry.id ? "page" : undefined}
              onClick={() => {
                setTab(entry.id);
                setFocusTool(null);
              }}
            >
              {entry.label}
            </button>
          ))}
        </nav>
        <div className="settings-content">
          <header className="settings-content-header">
            <h3>{TABS.find((entry) => entry.id === tab)?.label}</h3>
            <button type="button" className="settings-quiet" onClick={onClose}>
              Close
            </button>
          </header>
          <div className="settings-content-body">
            {stationSetup.kind === "loaded" && stationSetup.value.operator.warning && <p className="settings-note tone-warning">{stationSetup.value.operator.warning}</p>}
            {tab === "station" && <StationTab videoStale={videoStale} stationSetup={shownSetup} setup={setup} controlToken={controlToken} backend={backend} cameraSources={cameraSources} liveKitStreams={liveKitStreams} renderPicture={renderPicture} setupUnread={setupUnread} onReload={reloadStationSetup} onStations={setStations} onSetup={updateStationSetup} />}
            {tab === "devices" && <DevicesTab setup={setup} controlToken={controlToken} loadSetup={backend.loadSetup} stationSetup={stationSetup} saveRequireCalibration={saveRequireCalibration} saveAutoAlign={saveAutoAlign} onOpenTool={onOpenTool} focusTool={focusTool} />}
            {tab === "tasks" && <TasksTab stationSetup={stationSetup} controlToken={controlToken} backend={backend} onSetup={updateStationSetup} />}
            {tab === "upload" && <UploadTab controlToken={controlToken} operatorName={operatorName} onQuestionChange={setQuestionOpen} backend={uploadBackend} />}
            {tab === "display" && <DisplayTab sidebarWidth={sidebarWidth} sidebarDefault={sidebarDefault} onResetSidebar={onResetSidebar} sidebarOpen={sidebarOpen} onSidebarOpen={onSidebarOpen} handViewShown={handViewShown} onHandViewShown={onHandViewShown} />}
            {tab === "advanced" && (controlToken === null ? <p className="settings-note">Enter the control token in the recording panel to view deployment settings.</p> : <AdvancedTab deployment={deployment} />)}
          </div>
        </div>
      </div>
    </>
  );
}
