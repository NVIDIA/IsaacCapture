// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The Stations card of the Settings dialog: the stations this site records at, the one in use, and each
 * station's name, camera type, cameras and required tracking devices, edited in place.
 *
 * The station in use names every recording and its activity log. It cannot change while a take is being
 * recorded; the backend says so in `locked_reason` and refuses the change either way. A station that is not in
 * use can always be added, edited or deleted.
 *
 * The calibration files follow the roles in effect (the station in use's, else the Camera setup's). Every way those
 * roles change from this card says first what it will do to the files: the editor of the station in use before
 * Save, and the rows before another station or none is put in use and before the station in use is deleted
 * (`StationInUseQuestion.tsx`), the first station included. A file that names no camera is never recorded by the
 * way: the forecast asks, and the change is sent with the operator's answers. The card says what a change did, and
 * lets a file that names no camera be confirmed. After a change that failed the listing is read again. `CameraEditorBody` is the part of the editor the Camera
 * setup card shares.
 */
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { CameraAssignment, cameraLine, type RenderPicture } from "./CameraAssignment";
import { CameraIdentify } from "./CameraIdentify";
import { RoleFilesStatus, assignmentNotes, useMoved } from "./CameraRolesStatus";
import type { LiveKitStreamDescriptor } from "./captureProtocol";
import { LiveKitPictures } from "./LiveKitPictures";
import { changeFailureLine, leftUnfinished } from "./roleChangeFailure";
import { SaveForecast, UnnamedQuestions, answersOf, forecastBasis, holdsSave, listsUnnamedFile, useFocusOffHeldButton, useSaveForecast, type AskPreview } from "./SaveForecast";
import { Card, TokenHint, useAction } from "./settingsParts";
import { CAMERA_TYPE_LABELS, ROLE_LABELS } from "./settingsApi";
import { fullStop, listedNames, sentence } from "./sentence";
import type { HeadsetLink } from "./setupApi";
import { InUseQuestionPanel, askKey, useInUseQuestion, type InUseAsk, type InUseQuestion } from "./StationInUseQuestion";
import type { CameraAssignmentState, LensConfirmation, RolesPreview, StationCamera, StationChange, StationListing, StationRecord, TrackingDevice, UnnamedAnswer, UnnamedAnswers } from "./stationsApi";

/** The registry calls the card makes; the dialog passes the real ones and tests pass fakes. */
export interface StationsBackend {
  /** Adds a station and answers with the registry as it then stands, as every call here does. */
  addStation: (controlToken: string, fields: StationChange) => Promise<StationListing>;
  /** Changes a station's name or cameras; `unnamed` carries the operator's answers about files that name no camera. */
  updateStation: (controlToken: string, id: string, changes: StationChange, unnamed?: UnnamedAnswers) => Promise<StationListing>;
  /** Removes a station; the one in use leaves no station in use. */
  deleteStation: (controlToken: string, id: string) => Promise<StationListing>;
  /** Puts a station in use, or none with a null id; `unnamed` carries the operator's answers about files that name no camera. */
  selectStation: (controlToken: string, id: string | null, unnamed?: UnnamedAnswers) => Promise<StationListing>;
  /** Asks what saving these roles would do to the calibration files, for a station by its id or for the Camera
   * setup with null, with the operator's answers so far; nothing is changed. Absent where no dry run can be had:
   * nothing is then said before a save. */
  previewRoles?: (controlToken: string, station: string | null, cameraRoles: Record<string, string | null>, unnamed?: UnnamedAnswers) => Promise<RolesPreview>;
  /** Asks what putting a station in use, or none with null, would do to the calibration files; nothing is changed.
   * Deleting the station in use is asked about with null. Absent where no such dry run can be had: the station in
   * use is then changed at the press, with nothing said before. */
  previewSelect?: (controlToken: string, station: string | null, unnamed?: UnnamedAnswers) => Promise<RolesPreview>;
  /** Says that each named file, which names no camera, was made with the camera named beside it, the one the page
   * showed in its role. Absent where the backend takes no such confirmation: the files are then only described. */
  confirmLens?: (controlToken: string, files: LensConfirmation[]) => Promise<StationListing>;
}

/** The longest name the backend accepts, so the field stops where a save would be refused. */
const MAX_NAME_CHARS = 64;

/** Which camera fills each role, in one line, so two stations with different cameras can be told apart at a glance.
 * A camera the station typed a port label for is named by the label, then its stream id. */
function roleSummary(station: StationRecord, roles: readonly string[]): string {
  const labels = station.camera_labels ?? {};
  const cameras = roles.map((role) => station.camera_roles[role] ?? null);
  // A labelled camera is itself written with a dot between its parts, so the roles are then set apart by another mark.
  const labelled = cameras.some((camera) => camera !== null && labels[camera] !== undefined);
  return roles.map((role, index) => `${ROLE_LABELS[role] ?? role}: ${cameras[index] === null ? "—" : cameraLine(cameras[index], labels[cameras[index]])}`).join(labelled ? "; " : " · ");
}

/** A required device by the name the operator reads; one the backend does not know keeps the name it was written with. */
function deviceName(id: string, devices: readonly TrackingDevice[]): string {
  return devices.find((device) => device.id === id)?.name ?? id;
}

/** The requirements among `required` that name no device the backend lists: read from its file, and never met here.
 * A backend that lists no device at all says nothing of requirements, so none is called unknown. */
function unknownRequirements(required: readonly string[], devices: readonly TrackingDevice[]): string[] {
  return devices.length === 0 ? [] : required.filter((id) => !devices.some((device) => device.id === id));
}

/** The tracking devices a station requires, by the names the operator reads, in the order they are listed; null when it requires none. */
function requiredSummary(station: StationRecord, devices: readonly TrackingDevice[]): string | null {
  const required = station.required_devices ?? [];
  const named = [...devices.filter((device) => required.includes(device.id)).map((device) => device.name), ...unknownRequirements(required, devices)];
  return named.length === 0 ? null : `Requires: ${named.join(" · ")}`;
}

/**
 * Why a station that requires its devices cannot record here whatever is switched on, said on the Station tab before
 * anybody presses Record: a required device the capture session here does not report, and a requirement that names
 * no device this software knows. Empty when there is nothing of the kind to say.
 */
export function requirementWarnings(station: StationRecord, devices: readonly TrackingDevice[]): string[] {
  const unknown = unknownRequirements(station.required_devices ?? [], devices);
  const unreported = (station.unreported_devices ?? []).filter((id) => !unknown.includes(id)).map((id) => deviceName(id, devices));
  const warnings: string[] = [];
  if (unreported.length > 0) {
    warnings.push(`${listedNames(unreported)} ${unreported.length === 1 ? "is" : "are"} not reported by the capture session here: recording is held until ${unreported.length === 1 ? "it is" : "they are"}, or until the requirement is unticked.`);
  }
  if (unknown.length > 0) {
    warnings.push(`${listedNames(unknown)} ${unknown.length === 1 ? "is" : "are"} not a tracking device this software knows: recording is held until the requirement is unticked.`);
  }
  return warnings;
}

/** What a tick under *Required tracking devices* does: the device must be delivering its data, and what that excludes. */
export const REQUIRED_HELP =
  "Recording is held while a ticked device is not delivering its data: switched off, not found, not started yet, switched off in the capture configuration, or connected with nothing to send. One that still delivers with a problem of its own, such as a rejected calibration file, only shows a warning, as a device that is not ticked does.";

/** What to tell the operator when the headset still holds an address this host no longer has; null otherwise. */
function headsetWarning(headset: HeadsetLink | null): string | null {
  if (headset === null || !headset.changed || headset.address === null || headset.saved === null) return null;
  return `This host's address changed from ${headset.saved} to ${headset.address}. Enter the new one in the headset.`;
}

export interface StationsCardProps {
  listing: StationListing;
  controlToken: string | null;
  backend: StationsBackend;
  /** The camera setup saved before any station existed; the first station added takes it over. Its port labels
   * also name the cameras of the roles in effect while no station is in use. */
  inherited: StationChange;
  /** Whether changes are held by something outside the card, such as a camera setup save the first station would inherit. */
  held?: boolean;
  /** The cameras the current session offers, by name. */
  cameraSources: string[];
  /** Where the headset of the station in use connects, from the start-of-day flow; null while that is not known. */
  headset: HeadsetLink | null;
  /** The LiveKit streams the capture session offers, which a station's editor shows as the cameras' live pictures; none by default. */
  liveKitStreams?: LiveKitStreamDescriptor[];
  /** Draws a camera's picture in place of the live one, for a test or a harness without video. */
  renderPicture?: RenderPicture;
  /** Whether the Camera setup card under this one says what the roles in effect mean for the run and the calibration
   * files (no station holds them yet), so that this card does not say it a second time. */
  rolesSaidBelow?: boolean;
  /** Called with the backend's listing after every successful change. */
  onListing: (listing: StationListing) => void;
  /** Asked for after a change failed: the listing is read again and handed back as `listing`. A failed change can
   * still have changed what the backend says, as a move of the calibration files it could not finish does. */
  onReload?: () => void;
}

/** No streams, as one array, so that a card given none does not hand its editor a new one at every render. */
const NO_STREAMS: LiveKitStreamDescriptor[] = [];

/** List the stations, choose the one in use, and add, edit or delete them. */
export function StationsCard({ listing, controlToken, backend, inherited, held = false, cameraSources, headset, liveKitStreams = NO_STREAMS, renderPicture, rolesSaidBelow = false, onListing: showListing, onReload }: StationsCardProps) {
  const [{ busy, failure, error }, run] = useAction();
  // At most one editor is open, so a draft is never left behind in a row the operator has moved on from.
  const [editing, setEditing] = useState<string | null>(null);
  // An editor's save reports to its own row, so it is tracked apart from the card's other changes; so is the
  // confirmation of a lens file, which reports beside the file.
  const [saving, setSaving] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [moved, noteMoved] = useMoved(listing.assignment?.moved);
  // How many changes this card has tried. A change can alter what a dry run's answer rests on (a lens file was
  // confirmed, another station was put in use, a move was left half-done), so an open editor asks its question
  // again after each one, whether it succeeded or failed.
  const [changesMade, setChangesMade] = useState(0);
  const locked = listing.locked_reason !== null;
  const idle = controlToken !== null && !busy;
  // Every change answers with a whole listing and the last answer wins, so only one may be in flight.
  const canChange = idle && !saving && !confirming && !held;
  /** Take the listing a change answered with: what it did to the calibration files is said from it, then the dialog shows it. */
  const onListing = (answered: StationListing) => {
    noteMoved(answered.assignment?.moved);
    setChangesMade((count) => count + 1);
    showListing(answered);
  };
  // What the answer to an editor's dry run rests on beside its roles: what the listing says of the files, every
  // station's saved roles and labels, which station is in use, and the changes made from here.
  const basis = forecastBasis(listing.assignment, listing.selected, listing.stations.map((station) => [station.id, station.camera_roles, station.camera_labels ?? {}]), changesMade);
  /** Take note of a change that failed: the answer above an open editor's Save may no longer hold, and the listing
   * is read again, since the backend may say something else by now (a move it began and could not finish). */
  const changeFailed = () => {
    setChangesMade((count) => count + 1);
    onReload?.();
  };
  /** Run one registry change with the token and hand its listing to the dialog; resolves once it has ended either way. */
  const change = (work: (token: string) => Promise<StationListing>): Promise<void> => {
    if (controlToken === null) return Promise.resolve();
    const outcome = work(controlToken).then(onListing);
    run(() => outcome);
    // The card shows a refusal itself, so a caller waiting for the end is not handed it again.
    return outcome.catch(changeFailed);
  };
  /** Add a station; the first one takes over the camera setup already saved and is put in use. Resolves to whether it now exists. */
  const add = (name: string): Promise<boolean> => {
    let exists = false;
    const first = listing.stations.length === 0;
    // Where the dry run can be asked, the first station is put in use as any other is: asked about first, once its
    // row is on screen. Its roles are the Camera setup's as saved, so it mostly goes straight ahead.
    const asksFirst = previewSelect !== undefined;
    let toAsk: string | null = null;
    return change(async (token) => {
      const added = await backend.addStation(token, first ? { ...inherited, name } : { name });
      // From here the station is in the registry, whatever becomes of putting it in use.
      exists = true;
      // During a take the station in use cannot change, so the new station is left for the operator to select.
      if (!first || added.locked_reason !== null) return added;
      const id = added.stations[added.stations.length - 1].id;
      if (asksFirst) {
        toAsk = id;
        return added;
      }
      try {
        return await backend.selectStation(token, id);
      } catch (error) {
        // The station exists even though it could not be put in use: show its row, then the refusal.
        onListing(added);
        throw error;
      }
    }).then(() => {
      if (toAsk !== null) inUseQuestion.ask({ kind: "select", station: toAsk });
      return exists;
    });
  };
  /** Save one editor's changes. A refusal is the editor's to show, beside what was typed. */
  const save = (id: string, changes: StationChange, unnamed?: UnnamedAnswers): Promise<void> => {
    if (controlToken === null) return Promise.reject(new Error("enter the control token first"));
    setSaving(true);
    // With no answer to send, the save is the changes alone.
    return (unnamed === undefined ? backend.updateStation(controlToken, id, changes) : backend.updateStation(controlToken, id, changes, unnamed))
      .then(onListing, (refused: unknown) => {
        changeFailed();
        throw refused;
      })
      .finally(() => setSaving(false));
  };
  const { previewRoles, previewSelect, confirmLens } = backend;
  /** Confirm files that name no camera, each for the camera its question showed. A refusal is shown beside the
   * files, by what asked. */
  const confirm = (files: LensConfirmation[]): Promise<void> => {
    if (controlToken === null || confirmLens === undefined) return Promise.reject(new Error("enter the control token first"));
    setConfirming(true);
    return confirmLens(controlToken, files)
      .then(onListing, (refused: unknown) => {
        changeFailed();
        throw refused;
      })
      .finally(() => setConfirming(false));
  };
  // The radios and the Delete buttons by what they ask for, so that focus can go back to the one that asked.
  const askers = useRef(new Map<string, HTMLElement>());
  /** A ref that keeps a control under the name of what it asks for while it is on screen. */
  const asker = (what: InUseAsk) => (element: HTMLElement | null) => {
    if (element === null) askers.current.delete(askKey(what));
    else askers.current.set(askKey(what), element);
  };
  // Putting another station in use, or none, and deleting the one in use change the roles in effect, so the files
  // follow: the backend's dry run is asked first and its answer shown in the row with two buttons.
  const inUseQuestion = useInUseQuestion({
    controlToken,
    previewSelect,
    carryOut: (what, unnamed) =>
      change((token) => {
        if (what.kind === "delete") return backend.deleteStation(token, what.station);
        // With no answer to send, the change is the station alone.
        return unnamed === undefined ? backend.selectStation(token, what.station) : backend.selectStation(token, what.station, unnamed);
      }),
    controls: askers,
    // The row that asked is gone with its station: the radio of no station is what is in use then.
    fallback: () => askers.current.get(askKey({ kind: "select", station: null })) ?? null,
  });
  const { question } = inUseQuestion;
  // A question about a station that is no longer listed, that is in use by now, or whose deletion no longer changes
  // the station in use has nothing left to ask.
  const asked = question === null ? undefined : question.ask;
  const moot =
    asked !== undefined &&
    question?.sending === false &&
    ((asked.station !== null && !listing.stations.some((station) => station.id === asked.station)) || (asked.kind === "select" ? asked.station === listing.selected : asked.station !== listing.selected));
  if (moot) inUseQuestion.drop();
  // The dry run's answer rests on the same things an editor's does; when they change under an open question it is
  // asked again.
  const refreshQuestion = useRef(inUseQuestion.refresh);
  refreshQuestion.current = inUseQuestion.refresh;
  useEffect(() => refreshQuestion.current(), [basis]);
  /** Put a station in use, or none: asked about first where the backend answers the dry run, else at the press. */
  const select = (id: string | null) => {
    if (controlToken !== null && previewSelect !== undefined) inUseQuestion.ask({ kind: "select", station: id });
    else void change((token) => backend.selectStation(token, id));
  };
  /** The open question when it was asked from the row of `id`, the row of no station for null. */
  const questionOf = (id: string | null): InUseQuestion | null => (question !== null && question.ask.station === id ? question : null);
  // The cameras of the roles in effect are named by the labels of whoever holds those roles: the station in use,
  // else the Camera setup.
  const stationInUse = listing.stations.find((station) => station.id === listing.selected);
  const setupLabels = Object.fromEntries(Object.entries(inherited.camera_labels ?? {}).filter((entry): entry is [string, string] => entry[1] !== null));
  const labelsInEffect = stationInUse === undefined ? setupLabels : (stationInUse.camera_labels ?? {});
  // A change the backend could not finish is said in its own sentence, never as "Not saved". Once the listing was
  // read again its standing warning says that sentence right above, so the card's own line is left out then.
  const failureLine = failure === null ? null : changeFailureLine("Not saved", error);
  const standing = listing.assignment?.half_done ?? null;
  const saidAbove = !rolesSaidBelow && leftUnfinished(error) && standing !== null && fullStop(sentence(standing)) === failureLine;
  const noneQuestion = questionOf(null);

  return (
    <Card title="Stations" lead="The stations this site records at, each with its own cameras. The one in use names every recording and its activity log.">
      {listing.warning !== undefined && <p className="settings-note tone-warning">{listing.warning}</p>}
      {listing.stations.length === 0 ? (
        <p className="settings-note">
          No stations yet. Recordings carry the deployment's label, “{listing.label}”. Add a station to choose between stations here.
        </p>
      ) : (
        <ul className="settings-list settings-list--stations" aria-label="Stations">
          {listing.stations.map((station) => {
            const inUse = listing.selected === station.id;
            return (
              <StationRow
                key={station.id}
                station={station}
                listing={listing}
                inUse={inUse}
                canChange={canChange}
                // The open editor's own save must not disable its Save button under the operator; a confirmation
                // on its way holds it, since only one change may be in flight.
                canSave={idle && !confirming}
                editing={editing === station.id}
                cameraSources={cameraSources}
                // The flow reports the headset of the station in use only.
                headset={inUse ? headset : null}
                liveKitStreams={liveKitStreams}
                renderPicture={renderPicture}
                // Only the station in use has files that follow its roles, so only its editor asks what a save will do.
                // With no answer given the dry run is asked with the roles alone.
                previewRoles={
                  inUse && controlToken !== null && previewRoles !== undefined
                    ? (cameraRoles, unnamed) => (unnamed === undefined ? previewRoles(controlToken, station.id, cameraRoles) : previewRoles(controlToken, station.id, cameraRoles, unnamed))
                    : undefined
                }
                forecastBasis={basis}
                question={questionOf(station.id)}
                labelsInEffect={labelsInEffect}
                onAnswer={inUseQuestion.answer}
                onRetry={inUseQuestion.refresh}
                // Only the station in use takes the roles in effect with it, and only where the dry run can be asked.
                asksBeforeDelete={inUse && controlToken !== null && previewSelect !== undefined}
                asker={asker}
                onAsk={inUseQuestion.ask}
                onConfirm={inUseQuestion.confirm}
                onCancel={inUseQuestion.cancel}
                onSelect={() => select(station.id)}
                onEdit={() => setEditing(station.id)}
                // A save that answers after another row's editor was opened must not close that one.
                onCloseEditor={() => setEditing((current) => (current === station.id ? null : current))}
                onSave={(changes, unnamed) => save(station.id, changes, unnamed)}
                onDelete={() => change((token) => backend.deleteStation(token, station.id))}
              />
            );
          })}
          <li className={listing.selected === null ? "settings-list-item--on" : undefined}>
            <label className="settings-list-main">
              <input
                ref={asker({ kind: "select", station: null })}
                type="radio"
                name="station-in-use"
                checked={listing.selected === null}
                disabled={!canChange || locked}
                onChange={() => select(null)}
                aria-label="Use no station"
              />
              <span className="settings-list-name">No station</span>
              <span className="settings-note">Recording is held until a station is in use.</span>
            </label>
            {noneQuestion !== null && (
              <InUseQuestionPanel
                question={noneQuestion}
                name={null}
                canAct={canChange && !locked}
                onConfirm={inUseQuestion.confirm}
                onCancel={inUseQuestion.cancel}
                onAnswer={inUseQuestion.answer}
                onRetry={inUseQuestion.refresh}
                assignment={listing.assignment}
                labels={labelsInEffect}
              />
            )}
          </li>
        </ul>
      )}
      {/* What the roles mean for the run belongs to the row of the station in use; with none in use it is said here. */}
      {listing.selected === null &&
        !rolesSaidBelow &&
        assignmentNotes(listing.assignment).map((note, index) => (
          // The backend may say one sentence twice, so a note is told from the next by its place.
          <p key={index} className="settings-note tone-warning">
            {note}
          </p>
        ))}
      {!rolesSaidBelow && (
        <RoleFilesStatus assignment={listing.assignment} moved={moved} labels={labelsInEffect} canConfirm={canChange && !locked} confirm={confirmLens === undefined ? undefined : confirm} />
      )}
      <AddStation canChange={canChange} onAdd={add} />
      {locked && <p className="settings-note">{sentence(listing.locked_reason ?? "")}.</p>}
      {failureLine !== null && !saidAbove && <p className="settings-note tone-warning">{failureLine}</p>}
      <TokenHint controlToken={controlToken} />
    </Card>
  );
}

/** One station: the radio that puts it in use, what fills its roles, why it cannot record, and its actions. */
function StationRow({
  station,
  listing,
  inUse,
  canChange,
  canSave,
  editing,
  cameraSources,
  headset,
  liveKitStreams,
  renderPicture,
  previewRoles,
  forecastBasis,
  question,
  labelsInEffect,
  onAnswer,
  onRetry,
  asksBeforeDelete,
  asker,
  onAsk,
  onConfirm,
  onCancel,
  onSelect,
  onEdit,
  onCloseEditor,
  onSave,
  onDelete,
}: {
  station: StationRecord;
  listing: StationListing;
  inUse: boolean;
  /** Whether the registry can be changed from this row now: nothing else is in flight. */
  canChange: boolean;
  /** Whether the row's open editor can save: as `canChange`, but not held by that editor's own save. */
  canSave: boolean;
  editing: boolean;
  cameraSources: string[];
  headset: HeadsetLink | null;
  /** The LiveKit streams the capture session offers, for the live pictures of the row's editor. */
  liveKitStreams: LiveKitStreamDescriptor[];
  /** Draws a camera's picture in place of the live one. */
  renderPicture: RenderPicture | undefined;
  /** Asks what saving the row's roles would do to the calibration files; undefined where there is nothing to ask. */
  previewRoles: AskPreview | undefined;
  /** What the answer to that question rests on beside the roles, as text: it is asked again when this changes. */
  forecastBasis: string;
  /** The question asked from this row before the station in use changes, while it is open; null otherwise. */
  question: InUseQuestion | null;
  /** The port labels of the cameras of the roles in effect, by which a question names the camera a file was made with. */
  labelsInEffect: Record<string, string>;
  /** The operator's answer for a file the open question asks about. */
  onAnswer: (file: string, answer: UnnamedAnswer) => void;
  /** Asks the open question's dry run again, after it could not be had. */
  onRetry: () => void;
  /** Whether deleting this station is asked about first: it is in use, and the backend answers the dry run. */
  asksBeforeDelete: boolean;
  /** A ref for a control of this row that asks such a question, by what it asks for. */
  asker: (what: InUseAsk) => (element: HTMLElement | null) => void;
  /** Asks the dry run before the station in use changes. */
  onAsk: (what: InUseAsk) => void;
  /** The operator's Confirm of the open question. */
  onConfirm: () => void;
  /** The operator's Cancel of the open question. */
  onCancel: () => void;
  onSelect: () => void;
  onEdit: () => void;
  onCloseEditor: () => void;
  onSave: (changes: StationChange, unnamed?: UnnamedAnswers) => Promise<void>;
  onDelete: () => void;
}) {
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const locked = listing.locked_reason !== null;
  // Once the dry run has answered a deletion, the row's actions give way to the answer and its two buttons.
  const deleteAnswered = question !== null && question.ask.kind === "delete" && question.forecast.kind !== "pending";
  // The station in use is frozen during a take; every other station stays editable.
  const frozen = inUse && locked;
  const editable = canChange && !frozen;
  const warning = headsetWarning(headset);
  const required = requiredSummary(station, listing.tracking_devices ?? []);
  // The run was started for the station in use, so what a change of roles means for it is said of that station only.
  const notes = inUse ? assignmentNotes(listing.assignment) : [];
  // The row's actions give way to the editor or the delete confirmation and come back as new elements. When
  // that leaves keyboard focus on nothing, it returns to Edit; focus that already moved elsewhere is left alone.
  const editButton = useRef<HTMLButtonElement>(null);
  const replaced = editing || confirmingDelete || deleteAnswered;
  const wasReplaced = useRef(false);
  useEffect(() => {
    if (wasReplaced.current && !replaced && document.activeElement === document.body) editButton.current?.focus();
    wasReplaced.current = replaced;
  }, [replaced]);
  return (
    <li className={inUse ? "settings-list-item--on" : undefined}>
      <div className="settings-list-main settings-list-main--stacked">
        <label className="settings-station-head">
          <input ref={asker({ kind: "select", station: station.id })} type="radio" name="station-in-use" checked={inUse} disabled={!canChange || locked} onChange={onSelect} aria-label={`Use ${station.name}`} />
          <span className="settings-list-name">{station.name}</span>
          {inUse && <span className="settings-badge settings-badge--on">in use</span>}
        </label>
        <span className="settings-note">{roleSummary(station, listing.roles)}</span>
        {required !== null && <span className="settings-note">{required}</span>}
        {requirementWarnings(station, listing.tracking_devices ?? []).map((warning) => (
          <span key={warning} className="settings-note tone-warning">
            {warning}
          </span>
        ))}
        {station.problems.length > 0 && <span className="settings-note tone-warning">Cannot record yet: {station.problems.join("; ")}.</span>}
        {/* The open editor says the same beside the address, so it is not repeated here. */}
        {warning !== null && !editing && <span className="settings-note tone-warning">{warning}</span>}
        {/* Likewise what the roles mean for the run: the open editor says it under its fields. */}
        {!editing &&
          notes.map((note, index) => (
            // The backend may say one sentence twice, so a note is told from the next by its place.
            <span key={index} className="settings-note tone-warning">
              {note}
            </span>
          ))}
      </div>
      {!editing && !confirmingDelete && !deleteAnswered && (
        <>
          <button ref={editButton} type="button" className="settings-quiet" disabled={!editable} onClick={onEdit}>
            Edit
          </button>
          <button
            ref={asker({ kind: "delete", station: station.id })}
            type="button"
            className="settings-quiet"
            disabled={!editable}
            // Deleting the station in use leaves none in use, which moves files: the dry run is asked before the
            // two buttons are offered. Any other station takes no roles in effect with it: the two buttons alone.
            onClick={() => (asksBeforeDelete ? onAsk({ kind: "delete", station: station.id }) : setConfirmingDelete(true))}
          >
            Delete
          </button>
        </>
      )}
      {!editing && confirmingDelete && (
        <>
          <button
            type="button"
            className="settings-danger"
            // Takes the focus the Delete button it replaces had, so the confirmation is the next key press.
            autoFocus
            disabled={!editable}
            onClick={() => {
              setConfirmingDelete(false);
              // The station may have been put in use since Delete was pressed: deleting it then moves files, and is
              // asked about first, as the first press would be by now.
              if (asksBeforeDelete) onAsk({ kind: "delete", station: station.id });
              else onDelete();
            }}
          >
            Delete {station.name}
          </button>
          <button type="button" className="settings-quiet" onClick={() => setConfirmingDelete(false)}>
            Keep
          </button>
        </>
      )}
      {question !== null && (
        <InUseQuestionPanel question={question} name={station.name} canAct={canChange && !locked} onConfirm={onConfirm} onCancel={onCancel} onAnswer={onAnswer} onRetry={onRetry} assignment={listing.assignment} labels={labelsInEffect} />
      )}
      {editing && (
        <StationEditor
          station={station}
          listing={listing}
          cameraSources={cameraSources}
          headset={headset}
          notes={notes}
          liveKitStreams={liveKitStreams}
          renderPicture={renderPicture}
          previewRoles={previewRoles}
          forecastBasis={forecastBasis}
          canSave={canSave && !frozen}
          onSave={onSave}
          onClose={onCloseEditor}
        />
      )}
    </li>
  );
}

/** A camera setup as saved: the camera type, the camera filling each role, and the port labels where any are kept. */
export type CameraSetup = Pick<StationRecord, "camera_type" | "camera_roles" | "camera_labels">;

/** An editor's working copy of a camera setup. */
export interface CameraDraft {
  cameraType: string | null;
  cameraRoles: Record<string, string | null>;
}

/** A working copy that also holds the cameras' port labels, which the camera list edits. */
export interface LabelledDraft extends CameraDraft {
  /** The port label of each camera, by camera name, as typed. */
  labels: Record<string, string>;
}

/** The editor's working copy of a station. */
interface StationDraft extends LabelledDraft {
  name: string;
  /** The tracking devices the station requires, by id. */
  required: string[];
}

/** A working copy of a saved camera setup, with its port labels. */
export function cameraDraftOf(saved: CameraSetup): LabelledDraft {
  return { cameraType: saved.camera_type, cameraRoles: { ...saved.camera_roles }, labels: { ...saved.camera_labels } };
}

/** Only the camera fields the draft changes from `original`, the setup the editor was opened on. */
export function cameraChangesOf(original: CameraSetup, roles: readonly string[], draft: CameraDraft): Pick<StationChange, "camera_type" | "camera_roles"> {
  const changes: Pick<StationChange, "camera_type" | "camera_roles"> = {};
  if (draft.cameraType !== original.camera_type) changes.camera_type = draft.cameraType;
  const moved = roles.filter((role) => (draft.cameraRoles[role] ?? null) !== (original.camera_roles[role] ?? null));
  if (moved.length > 0) changes.camera_roles = Object.fromEntries(moved.map((role) => [role, draft.cameraRoles[role] ?? null]));
  return changes;
}

/** Only the port labels the draft changes from `original`, each without the spaces around it; an emptied one is removed with null. */
function labelChangesOf(original: CameraSetup, labels: Record<string, string>): Record<string, string | null> {
  const before = original.camera_labels ?? {};
  const typed = Object.entries(labels).map(([camera, label]) => [camera, label.trim()] as const);
  return Object.fromEntries(typed.filter(([camera, label]) => label !== (before[camera] ?? "")).map(([camera, label]) => [camera, label === "" ? null : label]));
}

/** Only the camera type, roles and port labels the draft changes from `original`. `everyRole` is set where the
 * camera list is shown, which shows the whole assignment: a change of it then names every role, so that what is
 * stored is what was on screen. */
export function setupChangesOf(original: CameraSetup, roles: readonly string[], draft: LabelledDraft, everyRole: boolean): Pick<StationChange, "camera_type" | "camera_roles" | "camera_labels"> {
  const changes: Pick<StationChange, "camera_type" | "camera_roles" | "camera_labels"> = cameraChangesOf(original, roles, draft);
  if (everyRole && changes.camera_roles !== undefined) changes.camera_roles = Object.fromEntries(roles.map((role) => [role, draft.cameraRoles[role] ?? null]));
  const relabelled = labelChangesOf(original, draft.labels);
  if (Object.keys(relabelled).length > 0) changes.camera_labels = relabelled;
  return changes;
}

/** Every role's camera once `changes` is saved over the roles `saved` now: what a dry run is asked about. Null when
 * the change names no role, so that there is nothing to ask. */
export function rolesOnceSaved(saved: Record<string, string | null>, roles: readonly string[], changes: Pick<StationChange, "camera_roles">): Record<string, string | null> | null {
  const changed = changes.camera_roles;
  if (changed === undefined) return null;
  return Object.fromEntries(roles.map((role) => [role, (role in changed ? changed[role] : saved[role]) ?? null]));
}

/** Only what the draft changes from `original`, the station as it was when the editor opened. Comparing with
 * the station as it is now would send back, as a change, every field another browser changed in the meantime. */
function changesOf(original: StationRecord, roles: readonly string[], draft: StationDraft, everyRole: boolean): StationChange {
  const changes: StationChange = setupChangesOf(original, roles, draft, everyRole);
  if (draft.name.trim() !== original.name) changes.name = draft.name.trim();
  // Compared as sets: the backend keeps its own order, so the order the boxes were ticked in is no change.
  const before = original.required_devices ?? [];
  if (draft.required.length !== before.length || draft.required.some((device) => !before.includes(device))) changes.required_devices = draft.required;
  return changes;
}

/** Whether a draft has a wrist camera to swap. */
export function hasWristCamera(draft: CameraDraft): boolean {
  return (draft.cameraRoles.wrist_left ?? null) !== null || (draft.cameraRoles.wrist_right ?? null) !== null;
}

/** The draft with its wrists exchanged, in one step so the assignments stay unique throughout. */
export function withWristsSwapped<T extends CameraDraft>(draft: T): T {
  return { ...draft, cameraRoles: { ...draft.cameraRoles, wrist_left: draft.cameraRoles.wrist_right ?? null, wrist_right: draft.cameraRoles.wrist_left ?? null } };
}

/** The camera type and the camera for each role, as label and control pairs for a `settings-fields` grid. */
export function CameraFields<T extends CameraDraft>({
  idPrefix,
  draft,
  onDraft,
  saved,
  roles,
  cameraTypes,
  cameraSources,
  disabled,
}: {
  /** Makes the field ids unique on the page. */
  idPrefix: string;
  draft: T;
  onDraft: (update: (current: T) => T) => void;
  /** The roles as saved: a saved camera stays selectable when the session no longer offers it, so it can be seen and cleared. */
  saved: Record<string, string | null>;
  roles: readonly string[];
  cameraTypes: readonly string[];
  /** The cameras the current session offers, by name. */
  cameraSources: string[];
  disabled: boolean;
}) {
  const cameras = selectableCameras(cameraSources, saved);
  /** The cameras the other roles hold: one camera cannot fill two roles. */
  const takenBy = (role: string) => new Set(roles.filter((other) => other !== role).map((other) => draft.cameraRoles[other]));
  return (
    <>
      <CameraTypeField id={`${idPrefix}-type`} value={draft.cameraType} cameraTypes={cameraTypes} disabled={disabled} onChange={(cameraType) => onDraft((current) => ({ ...current, cameraType }))} />
      {roles.map((role) => (
        <RoleField
          key={role}
          id={`${idPrefix}-${role}`}
          role={role}
          value={draft.cameraRoles[role] ?? null}
          cameras={cameras}
          offered={cameraSources}
          taken={takenBy(role)}
          disabled={disabled}
          onChange={(camera) => onDraft((current) => ({ ...current, cameraRoles: { ...current.cameraRoles, [role]: camera } }))}
        />
      ))}
    </>
  );
}

/** The label and select of the camera type, as a pair for a `settings-fields` grid. */
function CameraTypeField({
  id,
  value,
  cameraTypes,
  disabled,
  onChange,
}: {
  /** The select's id, which its label names. */
  id: string;
  /** The chosen type; null for "Not set". */
  value: string | null;
  /** The camera types the backend accepts. */
  cameraTypes: readonly string[];
  /** Whether the select is held, as while a save is on its way. */
  disabled: boolean;
  /** Takes the chosen type; null for "Not set". */
  onChange: (cameraType: string | null) => void;
}) {
  return (
    <>
      <label htmlFor={id}>Camera type</label>
      <select id={id} className="settings-input" value={value ?? ""} disabled={disabled} onChange={(e) => onChange(e.target.value === "" ? null : e.target.value)}>
        <option value="">Not set</option>
        {cameraTypes.map((type) => (
          <option key={type} value={type}>
            {CAMERA_TYPE_LABELS[type] ?? type}
          </option>
        ))}
      </select>
    </>
  );
}

/** Every camera a role can be given: the ones the session offers and the ones already saved. */
export function selectableCameras(cameraSources: readonly string[], saved: Record<string, string | null>): string[] {
  return [...new Set([...cameraSources, ...Object.values(saved).filter((name): name is string => name !== null)])];
}

/** What to say where no camera can be chosen yet. */
export const NO_CAMERAS_NOTE = "The session offers no cameras yet; roles can be assigned once CaptureServer lists them.";

/** Whether the run bridges one of the listed cameras: only a bridged camera's video reaches the page, so only then
 * are the cameras listed with their pictures. A site of capture-session cameras alone, and a backend that lists no
 * cameras, keep the role dropdowns. */
export function bridgesCamera(cameras: readonly StationCamera[] | undefined): boolean {
  return (cameras ?? []).some((camera) => camera.bridged);
}

export interface CameraEditorBodyProps<T extends LabelledDraft> {
  /** Makes the field ids unique on the page. */
  idPrefix: string;
  /** The working copy the fields, the camera list and the identify flow all edit. */
  draft: T;
  /** Changes that working copy. */
  onDraft: (update: (current: T) => T) => void;
  /** The setup as saved: its cameras stay selectable, and listed, when the session no longer offers them, so they can be seen and cleared. */
  saved: CameraSetup;
  /** The roles a camera can fill, in display order. */
  roles: readonly string[];
  /** The camera types the backend accepts. */
  cameraTypes: readonly string[];
  /** The cameras the current session offers, by name, for the role dropdowns. */
  cameraSources: string[];
  /** The cameras the backend lists; with a bridged one among them the cameras are listed in place of the role dropdowns. */
  cameras: readonly StationCamera[] | undefined;
  /** The LiveKit streams the capture session offers, received only while the camera list or the flow is shown. */
  liveKitStreams: LiveKitStreamDescriptor[];
  /** Draws a camera's picture in place of the live one. */
  renderPicture: RenderPicture | undefined;
  /** Whether the controls are held, as while a save is on its way or without the control token. */
  disabled: boolean;
  /** What the roles are assigned for, as the list and the flow say it: "this station" or "the camera setup". */
  owner: string;
  /** Fields that lead the grid, before the camera type: a station's name. */
  lead?: ReactNode;
  /** What follows the cameras: the rest of the editor and its actions. */
  children: ReactNode;
}

/**
 * The body every editor of a camera setup shares, a station's and the Camera setup card's: the camera type, then
 * either the role dropdowns or the cameras listed with their pictures, port labels and roles, and the identify
 * flow, which takes the place of everything else while it is open so that nothing is saved half-way through it.
 * The video room is joined here, once, for the list and the flow alike.
 */
export function CameraEditorBody<T extends LabelledDraft>({ idPrefix, draft, onDraft, saved, roles, cameraTypes, cameraSources, cameras, liveKitStreams, renderPicture, disabled, owner, lead, children }: CameraEditorBodyProps<T>) {
  const listed = bridgesCamera(cameras);
  const [identifying, setIdentifying] = useState(false);
  // The flow's button is drawn anew when the flow closes, and takes back the keyboard focus the flow held. A listing
  // that stopped bridging cameras meanwhile shows no such button: the first field of the editor around it does.
  const identifyButton = useRef<HTMLButtonElement>(null);
  const around = useRef<Element | null>(null);
  const wasIdentifying = useRef(false);
  useEffect(() => {
    if (wasIdentifying.current && !identifying) (identifyButton.current ?? around.current?.querySelector<HTMLElement>("input:not(:disabled), select:not(:disabled)"))?.focus();
    wasIdentifying.current = identifying;
  }, [identifying]);
  /** Open the flow, remembering the editor that holds the camera list, so that focus has somewhere to return to. */
  const identify = () => {
    around.current = identifyButton.current?.closest(".camera-assign")?.parentElement ?? null;
    setIdentifying(true);
  };
  const bridged = (cameras ?? []).filter((camera) => camera.bridged);
  return (
    // Joined only while pictures are shown and no stand-in draws them: with no streams no room is joined. Why the
    // video cannot be had is said beside the pictures: above the camera list, and inside each step of the flow.
    <LiveKitPictures placesNotice streams={(listed || identifying) && renderPicture === undefined ? liveKitStreams : NO_STREAMS}>
      {(livePicture, picturesNotice) =>
        identifying ? (
          <CameraIdentify
            notice={picturesNotice}
            cameras={bridged}
            roles={roles}
            cameraRoles={draft.cameraRoles}
            labels={draft.labels}
            renderPicture={renderPicture ?? livePicture}
            owner={owner}
            onUse={(cameraRoles) => {
              onDraft((current) => ({ ...current, cameraRoles }));
              setIdentifying(false);
            }}
            onClose={() => setIdentifying(false)}
          />
        ) : (
          <>
            <div className="settings-fields">
              {lead}
              {listed ? (
                <CameraTypeField id={`${idPrefix}-type`} value={draft.cameraType} cameraTypes={cameraTypes} disabled={disabled} onChange={(cameraType) => onDraft((current) => ({ ...current, cameraType }))} />
              ) : (
                <CameraFields idPrefix={idPrefix} draft={draft} onDraft={onDraft} saved={saved.camera_roles} roles={roles} cameraTypes={cameraTypes} cameraSources={cameraSources} disabled={disabled} />
              )}
            </div>
            {listed && picturesNotice}
            {listed && (
              <CameraAssignment
                cameras={cameras ?? []}
                // A camera only the saved setup knows of, by a role or a label, keeps a row so that it can be seen and cleared.
                alsoNamed={[...Object.values(saved.camera_roles), ...Object.keys(saved.camera_labels ?? {})].filter((name): name is string => name !== null)}
                roles={roles}
                cameraRoles={draft.cameraRoles}
                onRoles={(update) => onDraft((current) => ({ ...current, cameraRoles: update(current.cameraRoles) }))}
                labels={draft.labels}
                onLabel={(camera, label) => onDraft((current) => ({ ...current, labels: { ...current.labels, [camera]: label } }))}
                disabled={disabled}
                renderPicture={renderPicture ?? livePicture}
                owner={owner}
                onIdentify={identify}
                identifyRef={identifyButton}
              />
            )}
            {!listed && selectableCameras(cameraSources, saved.camera_roles).length === 0 && <p className="settings-note">{NO_CAMERAS_NOTE}</p>}
            {children}
          </>
        )
      }
    </LiveKitPictures>
  );
}

/** A station's inline editor: its name, camera type, the camera for each role and the cameras' port labels, saved together. */
function StationEditor({
  station,
  listing,
  cameraSources,
  headset,
  notes,
  liveKitStreams,
  renderPicture,
  previewRoles,
  forecastBasis,
  canSave,
  onSave,
  onClose,
}: {
  station: StationRecord;
  listing: StationListing;
  cameraSources: string[];
  /** Where this station's headset connects; null for a station that is not in use. */
  headset: HeadsetLink | null;
  /** The backend's sentences about what this station's roles mean for the run; empty for a station that is not in use. */
  notes: readonly string[];
  /** The LiveKit streams the capture session offers, received only while the camera list is shown. */
  liveKitStreams: LiveKitStreamDescriptor[];
  /** Draws a camera's picture in place of the live one. */
  renderPicture: RenderPicture | undefined;
  /** Asks what saving this station's roles would do to the calibration files; undefined for a station that is not
   * in use, whose files do not follow its roles, and where no dry run can be had. */
  previewRoles: AskPreview | undefined;
  /** What the answer to that question rests on beside the roles, as text: it is asked again when this changes. */
  forecastBasis: string;
  canSave: boolean;
  onSave: (changes: StationChange, unnamed?: UnnamedAnswers) => Promise<void>;
  onClose: () => void;
}) {
  const fieldId = useId();
  // The station as the editor opened on it. The listing can bring another browser's change while the editor is
  // open; what this editor changed is judged against what the operator started from, never against that.
  const [original] = useState(station);
  const [draft, setDraft] = useState<StationDraft>({ name: station.name, required: station.required_devices ?? [], ...cameraDraftOf(station) });
  const [{ busy, failure, error }, run] = useAction();
  const { roles } = listing;
  const changes = changesOf(original, roles, draft, bridgesCamera(listing.cameras));
  const dirty = Object.keys(changes).length > 0;
  const named = draft.name.trim() !== "";
  // What a save of the roles will do to the calibration files is asked while the roles differ from the saved ones,
  // and again whenever what the answer rests on has changed under the open editor.
  const { forecast, choose, retry } = useSaveForecast(previewRoles, rolesOnceSaved(station.camera_roles, roles, changes), forecastBasis);
  // Save waits for the answer, and roles the backend would refuse are not sent: it waits for them to be changed.
  // An answer that could not be had holds it while a file here names no camera, which the save might ask about.
  const assignment: CameraAssignmentState | undefined = previewRoles === undefined ? undefined : listing.assignment;
  const unnamedListed = listsUnnamedFile(assignment);
  const held = holdsSave(forecast, unnamedListed);
  const saveButton = useRef<HTMLButtonElement>(null);
  const forecastRegion = useRef<HTMLDivElement>(null);
  useFocusOffHeldButton(held, saveButton, forecastRegion);
  /** Send what changed and close on success; with nothing changed there is nothing to send. */
  const save = () => {
    if (!named || busy || held) return;
    if (!dirty) onClose();
    // The save carries the answers the forecast on screen was asked with, and none for a file it does not ask about.
    else if (canSave) run(() => onSave(changes, answersOf(forecast)).then(onClose));
  };
  const warning = headsetWarning(headset);
  return (
    <div
      className="station-editor"
      role="group"
      aria-label={`Edit ${station.name}`}
      onKeyDown={(e) => {
        // Escape belongs to the dialog, which closes on it; here it only closes the editor.
        if (e.key === "Escape") {
          e.stopPropagation();
          onClose();
        }
      }}
    >
      <CameraEditorBody
        idPrefix={fieldId}
        draft={draft}
        onDraft={setDraft}
        saved={station}
        roles={roles}
        cameraTypes={listing.camera_types}
        cameraSources={cameraSources}
        cameras={listing.cameras}
        liveKitStreams={liveKitStreams}
        renderPicture={renderPicture}
        disabled={busy}
        owner="this station"
        lead={
          <>
            <label htmlFor={`${fieldId}-name`}>Name</label>
            <input
              id={`${fieldId}-name`}
              className="settings-input"
              value={draft.name}
              maxLength={MAX_NAME_CHARS}
              autoFocus
              // Read-only, not disabled, while saving: Enter here starts the save, and a disabled field gives up
              // keyboard focus, after which Escape would close the whole dialog instead of this editor.
              readOnly={busy}
              onChange={(e) => setDraft((current) => ({ ...current, name: e.target.value }))}
              onKeyDown={(e) => {
                if (e.key === "Enter") save();
              }}
            />
          </>
        }
      >
        <RequiredDevices
          devices={listing.tracking_devices ?? []}
          required={draft.required}
          disabled={busy}
          onChange={(device, on) => setDraft((current) => ({ ...current, required: on ? [...current.required, device] : current.required.filter((other) => other !== device) }))}
        />
        {previewRoles !== undefined && <SaveForecast forecast={forecast} regionRef={forecastRegion} heldUnread={forecast.kind === "unread" && unnamedListed} onRetry={retry} />}
        {previewRoles !== undefined && <UnnamedQuestions forecast={forecast} labels={station.camera_labels ?? {}} disabled={busy} onAnswer={choose} />}
        <div className="settings-actions">
          {/* Not disabled while saving, for the same reason as the name field; `save` ignores a second press. */}
          <button ref={saveButton} type="button" className="settings-primary" disabled={!canSave || !dirty || !named || held} aria-busy={busy} onClick={save}>
            {busy ? "Saving…" : "Save"}
          </button>
          <button type="button" className="settings-quiet" disabled={busy || !hasWristCamera(draft)} onClick={() => setDraft(withWristsSwapped)}>
            Swap wrists
          </button>
          <button type="button" className="settings-quiet" onClick={onClose}>
            Cancel
          </button>
          {/* A save the backend could not finish is said in its own sentence: the next start may still carry it out. */}
          {failure !== null && <span className="settings-note tone-warning">{changeFailureLine("Not saved", error)}</span>}
        </div>
        {notes.map((note, index) => (
          // The backend may say one sentence twice, so a note is told from the next by its place.
          <p key={index} className="settings-note tone-warning">
            {note}
          </p>
        ))}
        {headset !== null && headset.address !== null && <p className="settings-note">Headset connects to {headset.address}</p>}
        {warning !== null && <p className="settings-note tone-warning">{warning}</p>}
      </CameraEditorBody>
    </div>
  );
}

/** The tracking devices a station can require, each with a box: recording is held while a ticked one is not delivering its data. */
function RequiredDevices({
  devices,
  required,
  disabled,
  onChange,
}: {
  /** Every device a station can require; with none, nothing is shown. */
  devices: readonly TrackingDevice[];
  /** The ticked devices, by id. */
  required: readonly string[];
  disabled: boolean;
  onChange: (device: string, on: boolean) => void;
}) {
  const helpId = useId();
  if (devices.length === 0) return null;
  // A requirement the backend read from its file and does not know stays ticked until the operator unticks it; once
  // unticked its box is gone, since nothing this software knows could be ticked in its place.
  const unknown = unknownRequirements(required, devices);
  return (
    <fieldset className="station-required" aria-describedby={helpId}>
      <legend>Required tracking devices</legend>
      <div className="station-required-boxes">
        {devices.map((device) => (
          <label key={device.id} className="settings-check">
            <input type="checkbox" checked={required.includes(device.id)} disabled={disabled} onChange={(e) => onChange(device.id, e.target.checked)} />
            {device.name}
          </label>
        ))}
        {unknown.map((id) => (
          <label key={id} className="settings-check">
            <input type="checkbox" checked disabled={disabled} onChange={() => onChange(id, false)} />
            {id} (not known to this software)
          </label>
        ))}
      </div>
      {unknown.length > 0 && (
        // The backend refuses a save that names a device it does not know, so any other tick would be refused with it.
        <p className="settings-note tone-warning">
          Untick {listedNames(unknown)} first: while {unknown.length === 1 ? "it is" : "they are"} ticked, no other change to the required devices can be saved.
        </p>
      )}
      <p className="settings-note" id={helpId}>
        {REQUIRED_HELP}
      </p>
    </fieldset>
  );
}

/** The label and select of one camera role. */
function RoleField({
  id,
  role,
  value,
  cameras,
  offered,
  taken,
  disabled,
  onChange,
}: {
  id: string;
  role: string;
  value: string | null;
  /** Every camera that can be chosen. */
  cameras: string[];
  /** The ones the session offers right now; the rest are marked. */
  offered: string[];
  /** The cameras the other roles hold. */
  taken: Set<string | null | undefined>;
  disabled: boolean;
  onChange: (camera: string | null) => void;
}) {
  return (
    <>
      <label htmlFor={id}>{ROLE_LABELS[role] ?? role}</label>
      <select id={id} className="settings-input" value={value ?? ""} disabled={disabled} onChange={(e) => onChange(e.target.value === "" ? null : e.target.value)}>
        <option value="">Not assigned</option>
        {cameras.map((name) => (
          <option key={name} value={name} disabled={taken.has(name)}>
            {name}
            {offered.includes(name) ? "" : " (not in this session)"}
          </option>
        ))}
      </select>
    </>
  );
}

/** The name field and button that add a station. */
function AddStation({ canChange, onAdd }: { canChange: boolean; onAdd: (name: string) => Promise<boolean> }) {
  const [name, setName] = useState("");
  const ready = canChange && name.trim() !== "";
  /** Add the typed name and clear the field for the next one; a refused name stays to be corrected. */
  const submit = () => {
    if (!ready) return;
    onAdd(name.trim()).then((added) => {
      if (added) setName("");
    });
  };
  return (
    <div className="settings-actions">
      <input
        className="settings-input"
        aria-label="New station name"
        placeholder="New station name"
        value={name}
        maxLength={MAX_NAME_CHARS}
        disabled={!canChange}
        onChange={(e) => setName(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") submit();
        }}
      />
      <button type="button" className="settings-primary" disabled={!ready} onClick={submit}>
        Add station
      </button>
    </div>
  );
}
