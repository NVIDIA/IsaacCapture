// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The Camera setup card of the Settings dialog's Station tab, shown only while the site has no stations: the
 * camera type, the camera filling each role and the cameras' port labels, saved with the operator settings.
 *
 * Once a station exists it holds the camera setup and its own row edits it, so this card goes away. The body is
 * the station editor's own (`CameraEditorBody`), so the two cannot drift apart: the role dropdowns, or, when the
 * run bridges cameras, the cameras listed with their pictures, port labels and the identify flow. With no station
 * in use these roles are the ones the run and the calibration files go by, so the card also says what a save will
 * do to those files, what the last one did, and what the backend says of the roles. Where the forecast asks about a
 * file that names no camera, the save carries the operator's answers. After a save or a confirmation that failed
 * the listing is read again.
 */
import { useId, useRef, useState } from "react";
import type { RenderPicture } from "./CameraAssignment";
import { RoleFilesStatus, assignmentNotes, useMoved } from "./CameraRolesStatus";
import type { LiveKitStreamDescriptor } from "./captureProtocol";
import { changeFailureLine } from "./roleChangeFailure";
import { SaveForecast, UnnamedQuestions, answersOf, forecastBasis, holdsSave, listsUnnamedFile, useFocusOffHeldButton, useSaveForecast } from "./SaveForecast";
import { sentence } from "./sentence";
import { Card, TokenHint, useAction } from "./settingsParts";
import type { OperatorSettings, OperatorSettingsChange } from "./settingsApi";
import { CameraEditorBody, bridgesCamera, cameraDraftOf, hasWristCamera, rolesOnceSaved, setupChangesOf, withWristsSwapped, type CameraSetup, type LabelledDraft, type StationsBackend } from "./StationsCard";
import type { LensConfirmation, StationListing, UnnamedAnswers } from "./stationsApi";

export interface CameraSetupCardProps {
  /** The saved setup, with the camera types and roles the backend accepts. */
  operator: Pick<OperatorSettings, "camera_type" | "camera_roles" | "camera_labels" | "camera_types" | "roles">;
  /** The cameras the current session offers, by name. */
  cameraSources: string[];
  controlToken: string | null;
  /** Saves the changed fields; rejects with the backend's reason. Resolves to what the save did to the calibration
   * files, one backend sentence each, where the backend says so. */
  save: (changes: OperatorSettingsChange) => Promise<readonly string[] | void>;
  /** The station listing, for the cameras of the run, what the backend says of the roles in effect, and whether a
   * take locks them. Without it the card is the role dropdowns alone. */
  listing?: Pick<StationListing, "cameras" | "assignment" | "locked_reason">;
  /** The LiveKit streams the capture session offers, shown as the cameras' live pictures; none by default. */
  liveKitStreams?: LiveKitStreamDescriptor[];
  /** Draws a camera's picture in place of the live one, for a test or a harness without video. */
  renderPicture?: RenderPicture;
  /** The dry run of a role change and the confirmation of a lens file, where the backend offers them. */
  backend?: Pick<StationsBackend, "previewRoles" | "confirmLens">;
  /** Called with the listing a lens file's confirmation answers with. */
  onListing?: (listing: StationListing) => void;
  /** Asked for after a save or a confirmation failed: the listing is read again and handed back as `listing`. A
   * failed change can still have changed what the backend says, as a move it could not finish does. */
  onReload?: () => void;
}

/** No streams, as one array, so that a card given none does not hand its body a new one at every render. */
const NO_STREAMS: LiveKitStreamDescriptor[] = [];

/** The saved setup as text, to tell when another one has been saved. */
function setupKey(operator: CameraSetupCardProps["operator"]): string {
  const labels = Object.entries(operator.camera_labels ?? {}).sort(([one], [other]) => one.localeCompare(other));
  return JSON.stringify([operator.camera_type, operator.roles.map((role) => operator.camera_roles[role] ?? null), labels]);
}

/** Edit the camera type, the camera per role and the port labels of a site without stations, saving only what changed. */
export function CameraSetupCard({ operator, cameraSources, controlToken, save, listing, liveKitStreams = NO_STREAMS, renderPicture, backend, onListing, onReload }: CameraSetupCardProps) {
  const fieldId = useId();
  // The setup the draft started from: what this card changed is judged against it, never against a setup
  // another browser saved meanwhile, which a save from here must not put back.
  const [original, setOriginal] = useState<CameraSetup>(operator);
  const [draft, setDraft] = useState<LabelledDraft>(() => cameraDraftOf(operator));
  const [{ busy, failure, error }, run] = useAction();
  // A lens file's confirmation reports beside the file, so it is tracked apart from the card's save.
  const [confirming, setConfirming] = useState(false);
  const [moved, noteMoved] = useMoved(listing?.assignment?.moved);
  // How many changes this card has tried: each can alter what a dry run's answer rests on, whether it succeeded or
  // failed, so it is asked again.
  const [changesMade, setChangesMade] = useState(0);
  /** Take note of a change that failed: the answer above Save may no longer hold, and the listing is read again,
   * since the backend may say something else by now (a move it began and could not finish). */
  const changeFailed = () => {
    setChangesMade((count) => count + 1);
    onReload?.();
  };
  const listed = bridgesCamera(listing?.cameras);
  const changes = setupChangesOf(original, operator.roles, draft, listed);
  // An untouched draft follows the saved setup. The card can appear before the setup has been read again (the
  // last station was just deleted, and what it held is still what the dialog shows), and it must not go on
  // showing that station's cameras as the site's. A draft the operator has changed is theirs and is kept.
  const savedSetup = setupKey(operator);
  const [followed, setFollowed] = useState(savedSetup);
  // A saved setup that arrived over a changed draft is still owed: it is taken once the draft is clean again.
  const [owed, setOwed] = useState(false);
  const clean = Object.keys(changes).length === 0;
  if (followed !== savedSetup || (owed && clean)) {
    setFollowed(savedSetup);
    setOwed(!clean);
    if (clean) {
      setOriginal(operator);
      setDraft(cameraDraftOf(operator));
    }
  }
  const { previewRoles, confirmLens } = backend ?? {};
  // With no station these roles are in effect, so the calibration files follow them: what a save will do is asked
  // of the Camera setup, which the backend knows by no station id.
  const ask =
    controlToken === null || previewRoles === undefined
      ? undefined
      : // With no answer given the dry run is asked with the roles alone.
        (cameraRoles: Record<string, string | null>, unnamed?: UnnamedAnswers) => (unnamed === undefined ? previewRoles(controlToken, null, cameraRoles) : previewRoles(controlToken, null, cameraRoles, unnamed));
  // The answer rests on what the listing says of the files, on the saved setup and on the changes made from here.
  const { forecast, choose, retry } = useSaveForecast(ask, rolesOnceSaved(operator.camera_roles, operator.roles, changes), forecastBasis(listing?.assignment, savedSetup, changesMade));
  // Save waits for the answer, and roles the backend would refuse are not sent: it waits for them to be changed.
  // An answer that could not be had holds it while a file here names no camera, which the save might ask about.
  const unnamedListed = listsUnnamedFile(listing?.assignment);
  const held = holdsSave(forecast, unnamedListed);
  const saveButton = useRef<HTMLButtonElement>(null);
  const forecastRegion = useRef<HTMLDivElement>(null);
  useFocusOffHeldButton(held, saveButton, forecastRegion);
  /** Send what changed, with the answers the forecast on screen was asked with; once saved, the draft is what
   * later changes are judged against. */
  const saveChanges = () => {
    const unnamed = answersOf(forecast);
    return run(() =>
      save(unnamed === undefined ? changes : { ...changes, unnamed }).then((did) => {
        const labels = Object.entries(draft.labels).map(([camera, label]) => [camera, label.trim()] as const);
        setOriginal({ camera_type: draft.cameraType, camera_roles: { ...draft.cameraRoles }, camera_labels: Object.fromEntries(labels.filter(([, label]) => label !== "")) });
        // A label is stored without the spaces around it, and the box shows it as stored.
        setDraft((current) => ({ ...current, labels: Object.fromEntries(Object.entries(current.labels).map(([camera, label]) => [camera, label.trim()])) }));
        // What was just saved is the newest setup; nothing older is owed.
        setOwed(false);
        noteMoved(Array.isArray(did) ? did : undefined);
        setChangesMade((count) => count + 1);
      }, (refused: unknown) => {
        changeFailed();
        throw refused;
      }),
    );
  };
  /** Confirm files that name no camera, each for the camera its question showed. A refusal is shown beside the
   * files, by what asked. */
  const confirm = (files: LensConfirmation[]): Promise<void> => {
    if (controlToken === null || confirmLens === undefined) return Promise.reject(new Error("enter the control token first"));
    setConfirming(true);
    return confirmLens(controlToken, files)
      .then(
        (answered) => {
          noteMoved(answered.assignment?.moved);
          setChangesMade((count) => count + 1);
          onListing?.(answered);
        },
        (refused: unknown) => {
          changeFailed();
          throw refused;
        },
      )
      .finally(() => setConfirming(false));
  };
  const dirty = Object.keys(changes).length > 0;
  // Only one change may be in flight, so a confirmation on its way holds Save too.
  const canSave = controlToken !== null && dirty && !busy && !confirming && !held;
  const lockedReason = listing?.locked_reason ?? null;
  return (
    <Card title="Camera setup" lead="The camera type and the camera filling each role while this site has no stations. Adding a station moves this setup onto the station, which holds it from then on.">
      <CameraEditorBody
        idPrefix={fieldId}
        draft={draft}
        onDraft={setDraft}
        saved={operator}
        roles={operator.roles}
        cameraTypes={operator.camera_types}
        cameraSources={cameraSources}
        cameras={listing?.cameras}
        liveKitStreams={liveKitStreams}
        renderPicture={renderPicture}
        disabled={controlToken === null || busy}
        owner="the camera setup"
      >
        {ask !== undefined && <SaveForecast forecast={forecast} regionRef={forecastRegion} heldUnread={forecast.kind === "unread" && unnamedListed} onRetry={retry} />}
        {ask !== undefined && <UnnamedQuestions forecast={forecast} labels={operator.camera_labels ?? {}} disabled={busy} onAnswer={choose} />}
        <div className="settings-actions">
          <button ref={saveButton} type="button" className="settings-primary" disabled={!canSave} onClick={saveChanges}>
            {busy ? "Saving…" : "Save camera setup"}
          </button>
          <button type="button" className="settings-quiet" disabled={controlToken === null || busy || !hasWristCamera(draft)} onClick={() => setDraft(withWristsSwapped)}>
            Swap wrists
          </button>
          {/* A save the backend could not finish is said in its own sentence: the next start may still carry it out. */}
          {failure !== null && <span className="settings-note tone-warning">{changeFailureLine("Not saved", error)}</span>}
        </div>
        {assignmentNotes(listing?.assignment).map((note, index) => (
          // The backend may say one sentence twice, so a note is told from the next by its place.
          <p key={index} className="settings-note tone-warning">
            {note}
          </p>
        ))}
        <RoleFilesStatus assignment={listing?.assignment} moved={moved} labels={operator.camera_labels ?? {}} canConfirm={controlToken !== null && !busy && !confirming && lockedReason === null} confirm={confirmLens === undefined ? undefined : confirm} />
        {/* The backend refuses a change of the roles and of their files during a take; its reason says why they are held. */}
        {lockedReason !== null && <p className="settings-note">{sentence(lockedReason)}.</p>}
        <TokenHint controlToken={controlToken} />
      </CameraEditorBody>
    </Card>
  );
}
