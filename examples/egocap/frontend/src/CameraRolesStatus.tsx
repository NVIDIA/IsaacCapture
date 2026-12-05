// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * What the backend says of the camera roles in effect, as the Station tab shows it: its sentences about the run
 * that is up and the calibration files, what the last change did to those files, a move of them that is not
 * finished, and each file that names no camera, which the operator confirms as its camera's here.
 *
 * Every sentence is the backend's and is shown as sent. A file that names no camera is a warning and holds
 * nothing. Confirming changes a calibration file, so it is two presses: the first asks, showing what the backend
 * says confirming means and the camera the file will be recorded for, and Confirm sends the file with that camera.
 * The backend refuses it when another camera fills the role by then, and so that the page never asks about a
 * camera that has left the role, a listing that gives the role another camera closes the open question.
 */
import { useLayoutEffect, useRef, useState } from "react";
import { cameraLine } from "./CameraAssignment";
import { changeFailureLine } from "./roleChangeFailure";
import { fullStop, listedNames, sentence } from "./sentence";
import { ROLE_LABELS } from "./settingsApi";
import { useEscapeClaim } from "./settingsParts";
import type { CameraAssignmentState, LensConfirmation, UnconfirmedLens } from "./stationsApi";

/** The backend's own note for a file that waits to be confirmed: the lens note that starts with the file's
 * name. Undefined where the listing holds none for it. */
function noteOf(assignment: CameraAssignmentState, entry: UnconfirmedLens): string | undefined {
  return assignment.lens_notes.find((note) => note.startsWith(entry.file));
}

/** The backend's sentences about roles changed under a running capture stack and about the calibration files, as
 * they are shown. The note of a file that waits to be confirmed is left out: it stands with that file's button
 * (`RoleFilesStatus`), and is said once. */
export function assignmentNotes(assignment: CameraAssignmentState | undefined): string[] {
  if (assignment === undefined) return [];
  // The restart note is a reason the backend also reads mid-sentence, so it starts lower-case; a lens note starts
  // with its file's name, which is left as written.
  const restart = assignment.restart_needed && assignment.restart_note !== null ? [sentence(assignment.restart_note)] : [];
  const withTheirFiles = (assignment.unconfirmed ?? []).map((entry) => noteOf(assignment, entry));
  return [...restart, ...assignment.lens_notes.filter((note) => !withTheirFiles.includes(note))].map(fullStop);
}

/**
 * What the last change did to the calibration files, kept for as long as the card that shows it is open. The
 * backend says it once, in the reply to the change (or in the first listing after it finished an interrupted
 * move); every later read of the listing says nothing, and must not wipe it off the screen. `listed` is the
 * listing's own `moved`. The second value records a change's reply, which replaces what was shown, with nothing
 * when that change moved nothing.
 */
export function useMoved(listed: readonly string[] | undefined): [readonly string[], (moved: readonly string[] | undefined) => void] {
  const [moved, setMoved] = useState<readonly string[]>(listed ?? []);
  const [seen, setSeen] = useState(listed);
  // A listing that arrived by itself and names something done is taken; one that names nothing leaves what is shown.
  if (seen !== listed) {
    setSeen(listed);
    if (listed !== undefined && listed.length > 0) setMoved(listed);
  }
  return [moved, (next) => setMoved(next ?? [])];
}

export interface RoleFilesStatusProps {
  /** What the backend says of the roles in effect; with none, nothing is drawn. */
  assignment: CameraAssignmentState | undefined;
  /** What the last change did to the calibration files, one backend sentence each. */
  moved: readonly string[];
  /** The port labels of the cameras in those roles, by camera name: a camera is named by its label where it has one. */
  labels: Record<string, string>;
  /** Whether a confirmation can be sent now: the control token is entered, no take locks the roles and no other change is on its way. */
  canConfirm: boolean;
  /** Sends the confirmation of the named files, each with the camera the question showed, and takes the listing it
   * answers with; rejects with what the backend answered. Undefined where the backend takes none: the files are
   * then only described. */
  confirm?: (files: LensConfirmation[]) => Promise<void>;
}

/** An open question: the files it is about, each with the camera it was opened for, and whether it is the one for all. */
type Question = { files: LensConfirmation[]; all: boolean };

/** Whether an entry is the head position file and not a lens file. */
function isHeadPosition(entry: UnconfirmedLens): boolean {
  return entry.kind === "head_position";
}

/** Why an open question no longer stands against the files that wait now, one line for each of its files that the
 * listing says something else of; empty while it stands. `named` names a camera as the page does. */
function closedBecause(question: Question, waiting: readonly UnconfirmedLens[], named: (camera: string) => string): string[] {
  return question.files.flatMap((asked) => {
    const now = waiting.find((entry) => entry.file === asked.file);
    if (now === undefined) return [`Nothing was confirmed: ${asked.file} no longer waits to be confirmed.`];
    if (now.camera === asked.camera) return [];
    return [`Nothing was confirmed: the camera in the ${ROLE_LABELS[now.role] ?? now.role} role is now ${named(now.camera)}, not ${named(asked.camera)}.`];
  });
}

/** Say a move that is not finished, what the last change did, and let each file that names no camera be confirmed. */
export function RoleFilesStatus({ assignment, moved, labels, canConfirm, confirm }: RoleFilesStatusProps) {
  const [asking, setAsking] = useState<Question | null>(null);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  // Why the last question was closed under the operator, shown until another is asked.
  const [closed, setClosed] = useState<string[]>([]);
  // Where keyboard focus goes when the controls it was on are replaced: back to the button that asked after a
  // Cancel, and to this block, which then says what was done or why nothing was, after the buttons went away.
  const block = useRef<HTMLDivElement>(null);
  const [refocus, setRefocus] = useState<{ on: "block" } | { on: "opener"; opener: string } | null>(null);
  // Before the browser paints, so that the keyboard is not seen to rest on nothing in between.
  useLayoutEffect(() => {
    if (refocus === null) return;
    // The button is found by what it asks about; a file's name is compared, never put into a selector.
    const askers = Array.from(block.current?.querySelectorAll<HTMLElement>("[data-asks]") ?? []);
    const opener = refocus.on === "opener" ? askers.find((asker) => asker.dataset.asks === refocus.opener) : undefined;
    (opener ?? block.current)?.focus();
    setRefocus(null);
  }, [refocus]);
  /** Back out of the open question, changing nothing. */
  const cancel = () => {
    if (asking === null || busy) return;
    setRefocus({ on: "opener", opener: asking.all ? "all" : asking.files[0].file });
    setAsking(null);
    setFailure(null);
  };
  // Escape backs out of the question and nothing else: the dialog around the card stays open.
  useEscapeClaim(asking !== null, cancel);
  const unconfirmed = assignment?.unconfirmed ?? [];
  /** A camera by label and stream id, as it is named in a button or a sentence. */
  const named = (camera: string) => cameraLine(camera, labels[camera]);
  // The question was opened for the cameras then in the roles. Once the listing says otherwise of one of its files
  // it is closed, with nothing sent: a press must never confirm a file for a camera the question did not name.
  // While a confirmation is on its way its own answer decides, so the listing is not looked at then.
  const stale = asking === null || busy ? [] : closedBecause(asking, unconfirmed, named);
  if (stale.length > 0) {
    // Its buttons go away; when the keyboard was on them it goes to the block, which says why.
    if (block.current?.contains(document.activeElement) === true) setRefocus({ on: "block" });
    setAsking(null);
    setClosed(stale);
  }
  if (assignment === undefined) return null;
  /** Open a question for these files, each with the camera now shown for it; what was said of the last one goes. */
  const ask = (entries: readonly UnconfirmedLens[], all: boolean) => {
    setAsking({ files: entries.map((entry) => ({ file: entry.file, camera: entry.camera })), all });
    setFailure(null);
    setClosed([]);
  };
  /** Send the open question's files with their cameras; it stays open with what the backend answered when that is a refusal. */
  const send = () => {
    if (asking === null || busy || !canConfirm || confirm === undefined) return;
    setBusy(true);
    setFailure(null);
    confirm(asking.files).then(
      () => {
        setBusy(false);
        setAsking(null);
        setRefocus({ on: "block" });
      },
      (error: unknown) => {
        setBusy(false);
        setFailure(changeFailureLine("Not confirmed", error));
      },
    );
  };
  /** The two buttons of an open question. Confirm keeps keyboard focus while it is sent, so it is not disabled then. */
  const answerButtons = (label: string) => (
    <>
      <button type="button" className="settings-primary" autoFocus aria-busy={busy} disabled={!canConfirm && !busy} onClick={send}>
        {busy ? "Confirming…" : label}
      </button>
      <button type="button" className="settings-quiet" disabled={busy} onClick={cancel}>
        Cancel
      </button>
    </>
  );
  const halfDone = assignment.half_done ?? null;
  // A lens file is named as one; the head position file is no lens, so the words widen when it is among them.
  const lensesOnly = !unconfirmed.some(isHeadPosition);
  // What a refused confirmation answered and why a question was closed, wherever the files they were about are now.
  const notices = (
    <>
      {failure !== null && <p className="settings-note tone-warning">{failure}</p>}
      {closed.map((line, index) => (
        <p key={index} className="settings-note tone-warning">
          {line}
        </p>
      ))}
    </>
  );
  return (
    <div ref={block} className="role-files" tabIndex={-1}>
      {halfDone !== null && <p className="settings-note tone-warning">{fullStop(sentence(halfDone))}</p>}
      {/* Drawn empty while nothing was done, so that what a change did is announced when it appears. */}
      <div role="status" aria-label="What the last change did">
        {moved.length > 0 && (
          <>
            <p className="settings-note">Done:</p>
            <ul className="settings-sentences">
              {moved.map((line, index) => (
                // The backend may say one sentence twice, so a line is told from the next by its place.
                <li key={index}>{fullStop(line)}</li>
              ))}
            </ul>
          </>
        )}
      </div>
      {unconfirmed.length > 0 && (
        <section className="role-files-unconfirmed" aria-label={lensesOnly ? "Lens files that name no camera" : "Calibration files that name no camera"}>
          <ul className="settings-sentences">
            {unconfirmed.map((entry: UnconfirmedLens) => {
              const open = asking !== null && !asking.all && asking.files[0].file === entry.file;
              const note = noteOf(assignment, entry);
              const camera = named(entry.camera);
              return (
                <li key={entry.file}>
                  {/* What stands here is the backend's note that the file names no camera; without one, the file's name. */}
                  <span className="settings-note tone-warning">{note === undefined ? entry.file : fullStop(note)}</span>
                  {/* One question at a time: while one is open, only its own two buttons are offered. */}
                  {confirm !== undefined && asking === null && (
                    <button type="button" className="settings-quiet" data-asks={entry.file} disabled={!canConfirm} onClick={() => ask([entry], false)}>
                      {isHeadPosition(entry) ? `This is ${camera}'s position on the headset` : `This is ${camera}'s lens`}
                    </button>
                  )}
                  {/* What confirming says, and the camera it will be recorded for, are shown with the two answers. */}
                  {open && (
                    <div className="settings-actions">
                      <span className="settings-note">{fullStop(entry.ask)}</span>
                      <span className="settings-note">{isHeadPosition(entry) ? `Confirm records it as the position of ${camera} on the headset.` : `Confirm records it as the lens of ${camera}.`}</span>
                      {answerButtons("Confirm")}
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
          {confirm !== undefined && unconfirmed.length > 1 && asking === null && (
            <button type="button" className="settings-quiet" data-asks="all" disabled={!canConfirm} onClick={() => ask(unconfirmed, true)}>
              Confirm all of these files
            </button>
          )}
          {asking !== null && asking.all && (
            <div className="settings-actions">
              {/* The cameras are the ones the question was opened with, which are the ones Confirm all sends. */}
              <span className="settings-note">{`Confirming says that each of these files was made with the camera now in its role: ${listedNames(asking.files.map((asked) => `${asked.file} (${named(asked.camera)})`))}. If unsure, ${lensesOnly ? "calibrate the lenses again" : "run the calibrations again"} instead.`}</span>
              {answerButtons("Confirm all")}
            </div>
          )}
          {notices}
        </section>
      )}
      {/* With no file left to confirm the block itself says them, so that they are not lost with the list. */}
      {unconfirmed.length === 0 && notices}
    </div>
  );
}
