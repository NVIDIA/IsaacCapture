// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The guided glove calibration: the glove maker's own steps, one at a time, each started on the operator's word,
 * with the progress of a timed step, a way to cancel, and what became of it.
 *
 * The backend runs it and words every reason; this dialog shows what it is given and sends the operator's
 * presses. A step's name and instruction come from the glove software while it runs, so none is written here,
 * and a step still to come is not listed: its words are not known until the software offers it. The backend
 * gives a step the station's own name where the station has one; that name then leads the step, and the glove
 * software's instruction is shown under it, marked as the software's.
 *
 * Every call names the page's operator, and what comes back is that operator's view: the operator's own files
 * and whether they were found, beside the files capture runs with, which are another operator's until this one
 * records. Opening the tool has the operator's files looked for; it makes nobody the operator capture runs for.
 *
 * The cameras and tracking pause while a calibration runs, so one must never be left running unattended. The
 * dialog asks before it closes over one it started, and then cancels it; it also cancels it when the page itself
 * goes away. Reading the state with the calibration's id is what keeps the calibration going, so a page that
 * vanishes without a word still ends it: the backend cancels a calibration no page asks after.
 *
 * Two of the recording page's keys work here, for an operator whose gloved hands are in the pose: S presses
 * Ready, and A presses Cancel. S also presses the button that starts a calibration, but only on the tool's first
 * screen: once this opening has followed a calibration, the screen that says how it ended offers the button
 * alone, so one press too many after the last step does not give capture up again. Whatever S presses, it
 * presses on the second of two presses in quick succession, as every start by key is made. W does nothing: a
 * step ends when the glove software has read it, and the backend has no call that ends one early.
 *
 * An operator whose gloves were calibrated with the glove maker's own software can give its two files here instead:
 * one picker for each hand, since a file's name is never read for which hand it is. The files are stored as they
 * are; whether a glove takes its file shows only once capture runs with it. No key is bound to that action.
 *
 * Where the operator's two files were found they can be taken out as well, to be carried to another station or
 * kept: downloaded by this browser, or copied by the backend into a folder of the station computer that the
 * operator types. The folder typed last is remembered in this browser. The backend never replaces a file in that
 * folder unasked, so the tool asks first. No key is bound to these either.
 */
import { useCallback, useContext, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type MouseEvent } from "react";
import { missingCredentials, reasonSentence } from "./calibrationApi";
import type { CalibrationDialogProps } from "./calibrationTypes";
import {
  GLOVE_FILE_MAX_BYTES,
  GLOVE_SIDES,
  GloveRefusal,
  cancelGloveCalibration,
  confirmGloveStep,
  copyGloveFiles,
  fetchGloveFiles,
  fetchGloves,
  loadCopyFolder,
  lookUpGloveFiles,
  saveCopyFolder,
  saveInBrowser,
  sendGloveFiles,
  startGloveCalibration,
  type GloveCalibration,
  type GloveCopy,
  type GloveFileOut,
  type GloveFiles,
  type GloveSide,
  type GloveState,
  type GloveStep,
  namedByStation,
} from "./glovesApi";
import { Card, coveredByDialog, errorMessage, useEscapeToClose, useModalFocus, type Loaded } from "./settingsParts";
import { pressTwiceWords } from "./secondPress";
import { KeyHint, PressAgain, StartKeyNote, TAKE_KEYS, useTakeKeys } from "./takeKeys";
import { PendingTakesContext, WaitingTake } from "./WaitingTake";

/** How often the state is read while the dialog is open: fast enough for a timed step's progress to move, and
 * well inside the time the backend allows a calibration to go unasked after. */
export const GLOVE_REFRESH_MS = 500;

export const READS_LOST_NOTE = "The backend is not answering. The calibration may be cancelled if the server stops receiving this page's watch requests; a save that already completed can still succeed.";

/** The calls the dialog makes; the page uses the real ones and tests pass fakes. Each names the page's operator,
 * and each answers with the state as it stands for that operator. */
export interface GloveCalibrationBackend {
  /** Reads the state; `watch` names the calibration the dialog shows, which keeps it going. */
  read: (controlToken: string, operator: string, signal: AbortSignal, watch: string | null) => Promise<GloveState>;
  /** Has the operator's files looked for afresh; it does not make them the operator capture runs for. */
  lookUp: (controlToken: string, operator: string) => Promise<GloveState>;
  /** Starts a calibration for the operator. */
  start: (controlToken: string, operator: string) => Promise<GloveState>;
  /** Stores two files made with the glove software as the operator's, the left glove's first. */
  giveFiles: (controlToken: string, operator: string, left: File, right: File) => Promise<GloveState>;
  /** Reads the operator's two files to download them, the left glove's first: both or a refusal. */
  download: (controlToken: string, operator: string) => Promise<GloveFileOut[]>;
  /** Has the browser save one downloaded file under its name. */
  saveInBrowser: (file: GloveFileOut) => void;
  /** Has the backend write copies of the operator's two files into a folder of its own computer. */
  copy: (controlToken: string, operator: string, folder: string, replace: boolean) => Promise<GloveCopy>;
  /** Starts the step the operator confirmed. */
  confirm: (controlToken: string, operator: string, calibration: string, token: string) => Promise<GloveState>;
  /** Cancels a calibration; `leaving` when the page is going away with it. */
  cancel: (controlToken: string, operator: string, calibration: string, leaving?: boolean) => Promise<GloveState>;
}

/** The backend's own routes; the dialog uses these unless a test passes fakes. */
export const REAL_GLOVE_CALIBRATION_BACKEND: GloveCalibrationBackend = {
  read: fetchGloves,
  lookUp: lookUpGloveFiles,
  start: startGloveCalibration,
  giveFiles: sendGloveFiles,
  download: fetchGloveFiles,
  saveInBrowser,
  copy: copyGloveFiles,
  confirm: confirmGloveStep,
  cancel: cancelGloveCalibration,
};

/** What the page gives the tool, and the backend a test stands in for. */
export interface GloveCalibrationDialogProps extends CalibrationDialogProps {
  /** The calls the tool makes; the real routes unless a test passes fakes. */
  backend?: GloveCalibrationBackend;
}

/** What the operator would otherwise find out the hard way, said before a calibration starts and beside it while it runs. */
export const GLOVE_CALIBRATION_NOTES: ReadonlyArray<[string, string]> = [
  ["The cameras and tracking pause meanwhile", "The gloves can be calibrated or recorded with, not both at once. The cameras and tracking come back by themselves when this is finished or cancelled."],
  ["Both gloves are saved together", "Nothing is saved until the right glove is finished too. If this is cancelled or fails, the operator keeps the calibration there was before."],
  [
    "The steps are the glove software's own",
    "Each step's instruction is shown as the glove software gives it, so it matches the glove maker's manual. Where this station names a step in its own words, that name leads the step and the glove software's instruction is shown under it, marked as the software's.",
  ],
];

/** What a new operator does, in order, listed before a calibration is started. The name comes first: a calibration
 * is saved under the operator name the page has when it starts, and the tool starts none without a name. */
export const NEW_OPERATOR_STEPS_TITLE = "Setting up glove calibration (new operators)";
const NEW_OPERATOR_STEPS: readonly string[] = [
  "Set your own operator name in the recording panel. The calibration is saved under that name.",
  "Do the glove calibration here: press Start calibration and follow each step.",
];
/** The step after them, true only where capture loads glove calibration files: there a take applies the calibration. */
const FIRST_TAKE_STEP = "Record your first take. This applies the calibration to your gloves: the cameras and tracking restart to load it, then press Record again.";

/** A new operator's steps at this station. One whose capture loads no glove calibration is told of no take that
 * applies one: its steps end with the calibration. */
export function newOperatorSteps(usesGloves: boolean): readonly string[] {
  return usesGloves ? [...NEW_OPERATOR_STEPS, FIRST_TAKE_STEP] : NEW_OPERATOR_STEPS;
}

/** The same in one line, shown over Start with the name a calibration would be saved under now. Only a station
 * whose capture loads glove calibration files has a take apply one. */
export function newOperatorHint(operator: string, usesGloves: boolean): string {
  const first = `New operator: the calibration is saved under the operator name in the recording panel, now ${operator}. Set your own name there before you calibrate.`;
  return usesGloves ? `${first} After the calibration, record your first take to apply it.` : first;
}

/** What to do next once a calibration is saved. Capture loads an operator's files when that operator's take is
 * asked for; for the operator it already runs for, it comes back with the new files by itself. */
export function savedHint(operator: string, current: boolean): string {
  if (current) return `Capture runs for ${operator} already, so it comes back with this calibration and your next take is recorded with it.`;
  return `Next: record your first take as ${operator} to apply it. The first press of Record restarts the cameras and tracking to load your calibration; press Record again when they are back.`;
}

/** The action beside a calibration made here: the two files of one made with the glove maker's own software. */
export const GIVEN_FILES_TITLE = "Use calibration files made with the glove software";

/** What the operator is told before choosing files: what they must be, that they are tried as they are, and that
 * only a take shows whether the gloves took them. Only a station whose capture loads glove calibration files is
 * told to record that take, as in `newOperatorHint`. */
export function givenFilesNote(operator: string, usesGloves: boolean): string {
  const tried = `If the glove software has already calibrated these gloves to ${operator}'s hands, choose its two .mcal files here, one for each glove, in place of the steps above. They are saved under ${operator}'s name and tried as they are, and they replace a calibration ${operator} has. This page cannot tell whether a file is a calibration: the gloves decide that when capture loads it`;
  return usesGloves ? `${tried}, so record a take afterwards, and this tool then says if a glove did not accept its file.` : `${tried}, and this station's capture loads none.`;
}

/** What is said once the two files are stored; a take shows whether the gloves accept them only where capture
 * loads them. */
export function givenFilesSaved(operator: string, usesGloves: boolean): string {
  const saved = `The two files are saved under ${operator}'s name.`;
  return usesGloves ? `${saved} Record a take as ${operator}: it shows whether the gloves accept them.` : `${saved} This station's capture loads no glove calibration, so no take here shows whether the gloves accept them.`;
}

/** The sentence for a chosen file too large to be a calibration file, said before anything is sent. */
export function givenFileTooLarge(side: GloveSide): string {
  return `The file chosen for the ${side} glove is larger than ${GLOVE_FILE_MAX_BYTES / (1024 * 1024)} MiB, which is more than this page takes for a glove calibration file.`;
}

/** What marks the glove software's instruction where the station's own name leads the step. */
export const SOFTWARE_SAYS = "The glove software says:";

/** What the keys do while a calibration runs, said under its buttons, where it stands through every step: the
 * two presses Ready takes, in the words every start key is given, and W named so that nobody waits on it. */
export const GLOVE_KEYS_NOTE = `With your hands in the gloves: ${pressTwiceWords("for Ready")}. A cancels. A step ends by itself, so no key stops one.`;

/** The actions offered where an operator's two files were found: taking them out of the station. */
export const TAKE_OUT_TITLE = "Take these calibration files out";

/** What the files are for and how they are used, said before either action. */
export function takeOutNote(operator: string): string {
  return `Download or copy ${operator}'s two files to move this calibration to another station, or to keep a copy: they are used as they are, and another station takes them under "${GIVEN_FILES_TITLE}".`;
}

/** The label of the folder a copy goes into: whose computer the path is on, since the browser may be on another. */
export const COPY_FOLDER_LABEL = "Folder on the station computer (the computer the station's software runs on, which may not be the one this browser is on)";

/** What is asked before files already in the folder are replaced. */
export function replaceQuestion(operator: string, sides: readonly GloveSide[]): string {
  if (sides.length === 1) return `A ${sides[0]} file for ${operator} is already in that folder. Replace it?`;
  return `Left and right files for ${operator} are already in that folder. Replace them?`;
}

/** What is said once the browser was handed both files. */
export function downloadedWords(files: readonly GloveFileOut[]): string {
  return `Downloaded ${files.map((file) => file.name).join(" and ")}. Your browser put them where it keeps downloads.`;
}

/** What is said once the copies are written: what they are called and where they are. */
export function copiedWords(copy: GloveCopy): string {
  return `Saved ${copy.left} and ${copy.right} in ${copy.folder} on the station computer.`;
}

/** A change the dialog sends, by what it is. */
type Change = "start" | "confirm" | "cancel" | "look" | "files" | "download" | "copy";

/** The changes that take the operator's files out, whose refusal is said beside them. */
const TAKING_OUT: readonly (Change | null)[] = ["download", "copy"];

/** A hand's name where a line starts with it. */
const SIDE_LABEL: Record<GloveSide, string> = { left: "Left", right: "Right" };

/** A backend sentence as a sentence of its own, with its full stop. */
function said(reason: string): string {
  return `${reasonSentence(reason)}.`;
}

/**
 * How a calibration ended, as the line the dialog leads with and what follows it: the backend's sentence, cut at
 * its first semicolon outside brackets, so the outcome stands alone in large type and what it means for the
 * operator's files comes under it. The words stay the backend's; a reason it quotes in brackets is never cut.
 */
export function outcomeLines(message: string): [string, string | null] {
  let depth = 0;
  for (let index = 0; index < message.length; index += 1) {
    const char = message[index];
    if (char === "(") depth += 1;
    else if (char === ")") depth = Math.max(0, depth - 1);
    else if (char === ";" && depth === 0 && message[index + 1] === " ") return [said(message.slice(0, index)), said(message.slice(index + 2))];
  }
  return [said(message), null];
}

/** What a page says of the cameras and tracking once a calibration has ended. They are back only while a capture
 * session runs: one that was asked for and has not come up is never said to be on its way for good. */
function captureAfter(gloves: GloveState): string {
  if (gloves.capture_running) return "The cameras and tracking are back.";
  // While the backend still asks for capture, its own account says how that stands, with the reason a start failed.
  if (gloves.capture !== null) return said(gloves.capture);
  // Nothing is being done about capture on the gloves' account, so why it is not there is the status line's to say.
  return "The cameras and tracking are not running; the page's status line says why.";
}

/** A pair of files by name, exactly as the backend names them: an operator's name is written into them in a form
 * of the backend's own, which is shown and never worked out here. */
function pairWords(files: GloveFiles): string {
  return `${files.left} and ${files.right}`;
}

/** The operator's own two files and, once they were looked for, whether there is a pair to load. */
function expectedWords(gloves: GloveState): string {
  if (gloves.expected === null) return "none can be named";
  if (gloves.found === null) return pairWords(gloves.expected);
  // Not "not found": files that are there and that the capture server will not load are no pair to load either.
  return `${pairWords(gloves.expected)} — ${gloves.found ? "found" : "none to load"}`;
}

/** The files capture runs with, and the operator it runs for. */
function loadedWords(gloves: GloveState): string {
  if (gloves.loaded === null) return "no glove calibration file";
  return gloves.in_use !== null ? `${pairWords(gloves.loaded)} — for ${gloves.in_use}` : pairWords(gloves.loaded);
}

/** What capture runs with while it runs for another operator than the page's, and when it takes up this operator's. */
function elsewhereWords(gloves: GloveState, operator: string): string {
  let runsWith = "Capture runs with no glove calibration.";
  if (gloves.loaded !== null) runsWith = `Capture runs with ${gloves.in_use ?? "another operator"}'s glove calibration.`;
  else if (gloves.in_use !== null) runsWith = `Capture runs for ${gloves.in_use}, with no glove calibration.`;
  // Only a pair that was found is promised. Why there is none to load is the backend's sentence, shown beside this.
  return gloves.found === true ? `${runsWith} ${operator}'s is loaded when ${operator} next records; the cameras and tracking restart for it.` : runsWith;
}

/** A count of seconds as words: whole seconds as they are, a fraction to one decimal. */
function seconds(value: number): string {
  const rounded = Math.round(value * 10) / 10;
  return `${Number.isInteger(rounded) ? rounded.toFixed(0) : rounded.toFixed(1)} ${rounded === 1 ? "second" : "seconds"}`;
}

/** What the dialog says while a calibration is under way and no step waits; a phase this page has no words for is
 * said to be working, never guessed at. These are the page's words for the phases, never for a step. */
function phaseWords(run: GloveCalibration): string {
  switch (run.phase) {
    case "starting":
      return "Pausing the cameras and tracking, then starting the glove software…";
    case "connecting":
      return "Looking for the gloves…";
    case "saving":
      return "Saving both gloves' calibration…";
    case "stopping":
      return "Stopping…";
    default:
      return "Working…";
  }
}

/** How the operator starts the step that is waiting, by the kind of step the glove software says it is. */
function howToStart(step: GloveStep): string {
  if (step.mode === "motion") return `Press Ready, then keep moving: the glove is read for ${seconds(step.duration_seconds)}.`;
  // The software gives no end signal for such a movement, only how long it expects it to take.
  if (step.continuous) return `Press Ready as you begin the movement. The glove software allows about ${seconds(step.estimated_seconds)} for it.`;
  return "Press Ready once you are holding the pose.";
}

/** Where a step stands among the ones offered: being done now, done, or left unfinished by a calibration that ended early. */
type StepState = "now" | "done" | "unfinished";

/** The mark and the words for each state; the mark alone is not text. */
const STEP_STATES: Record<StepState, { mark: string; word: string }> = {
  now: { mark: "●", word: "now" },
  done: { mark: "✓", word: "done" },
  unfinished: { mark: "–", word: "not finished" },
};

/** How one offered step stands. Every step before the newest was finished, since the software offers the next
 * only then; the newest is the one in hand, or the one a calibration that ended early stopped at. */
function stateOf(step: GloveStep, run: GloveCalibration): StepState {
  if (run.step !== null && run.step.token === step.token) return "now";
  const newest = run.offered[run.offered.length - 1];
  return newest !== undefined && newest.token === step.token && run.phase !== "saved" && run.phase !== "saving" ? "unfinished" : "done";
}

/** One glove's steps as far as the glove software has offered them, and how many it says are still to come. */
function GloveSteps({ side, run }: { side: GloveSide; run: GloveCalibration }) {
  const offered = run.offered.filter((step) => step.side === side);
  // The software names a step only when it offers it, so the rest are counted, not listed.
  const remaining = offered.length === 0 ? null : Math.max(0, offered[0].count - offered.length);
  const found = run.gloves.includes(side);
  return (
    <section className="glovecal-hand" aria-label={`${SIDE_LABEL[side]} glove`}>
      <h4 className="glovecal-hand-name">
        {SIDE_LABEL[side]} glove
        <span className="glovecal-hand-state">{found ? "found" : "not found yet"}</span>
      </h4>
      {offered.length === 0 ? (
        <p className="settings-note">{side === "right" && run.active ? "Starts after the left glove." : "No step yet."}</p>
      ) : (
        <ol className="glovecal-steps">
          {offered.map((step) => {
            const state = stateOf(step, run);
            return (
              <li key={step.token} className={`glovecal-step glovecal-step--${state}`} aria-current={state === "now" ? "step" : undefined}>
                <span className="glovecal-step-mark" aria-hidden="true">
                  {STEP_STATES[state].mark}
                </span>
                <span className="glovecal-step-name">{step.title !== "" ? step.title : `Step ${step.index + 1}`}</span>
                <span className="glovecal-step-state">{STEP_STATES[state].word}</span>
              </li>
            );
          })}
        </ol>
      )}
      {remaining !== null && remaining > 0 && <p className="settings-note">{remaining === 1 ? "1 more step" : `${remaining} more steps`} to come.</p>}
    </section>
  );
}

/** The three notes on what a calibration does to the station. */
function Notes() {
  return (
    <dl className="glovecal-notes" aria-label="About glove calibration">
      {GLOVE_CALIBRATION_NOTES.map(([title, text]) => (
        <div key={title}>
          <dt>{title}</dt>
          <dd>{text}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Lead the operator through the glove maker's calibration, and show whose files capture runs with before and after. */
export function GloveCalibrationDialog({ onClose, controlToken, operatorName, backend = REAL_GLOVE_CALIBRATION_BACKEND }: GloveCalibrationDialogProps) {
  const dialogRef = useModalFocus(true);
  const operator = operatorName?.trim() ?? "";
  // The sentence every calibration tool shows while the token or the operator's name is still to be entered.
  const missing = missingCredentials(controlToken, operatorName);
  const [state, setState] = useState<Loaded<GloveState>>({ kind: "loading" });
  // Bumped to read the state again after a read failed.
  const [reads, setReads] = useState(0);
  // A change on its way to the backend, by what it is; the button that sent it is held, not disabled, meanwhile.
  const [sending, setSending] = useState<Change | null>(null);
  // The backend's sentence for the last change it refused, until the next change, and which change that was.
  const [refusal, setRefusal] = useState<string | null>(null);
  const [refused, setRefused] = useState<Change | null>(null);
  // The file chosen for each glove, until they are stored; what is wrong with them, said before anything is sent;
  // and whether the pair chosen last was stored.
  const [given, setGiven] = useState<Record<GloveSide, File | null>>({ left: null, right: null });
  const [givenProblem, setGivenProblem] = useState<string | null>(null);
  const [givenSaved, setGivenSaved] = useState(false);
  // The two pickers, emptied once their files are stored.
  const pickers = useRef<Record<GloveSide, HTMLInputElement | null>>({ left: null, right: null });
  // The folder typed for a copy, starting from the one this browser remembers; what the last download or copy
  // came to; and the question before files already in the folder are replaced, with the folder it is about.
  const [copyFolder, setCopyFolder] = useState(loadCopyFolder);
  const [takenOut, setTakenOut] = useState<string | null>(null);
  const [replacing, setReplacing] = useState<{ folder: string; sides: readonly GloveSide[] } | null>(null);
  // The calibration this dialog started, which it therefore cancels when it goes away.
  const startedHere = useRef<string | null>(null);
  // The calibration the reads name, so the backend keeps it going: the one shown, started here or found running.
  const watching = useRef<string | null>(null);
  const [confirmingClose, setConfirmingClose] = useState(false);
  // The calibration this dialog saw running. How it ended is shown; one that ended before the dialog was opened
  // is old news, and is not put at the head of the tool.
  const followed = useRef<string | null>(null);
  // The Ready button, while a step waits for the operator.
  const readyButton = useRef<HTMLButtonElement | null>(null);
  // Whether the reads are failing now, so a run on screen is not shown as fine while the backend is silent.
  const [readsFailing, setReadsFailing] = useState(false);
  // An activation key (Enter or Space) held past its first press. A browser may repeat the activation of a
  // focused button for such a hold, and Ready returns with each step, so repeats are not presses. Enter
  // activates on keydown, so cancelling its repeats is enough; Space activates on release, so the click that
  // release produces is swallowed once. A fresh press of either key is never gated.
  const hold = useRef<{ key: string; released: boolean } | null>(null);
  const swallowClick = useRef(false);
  useEffect(() => {
    /** The matching release ends a hold, after a tick so Space's own click on release still sees it. */
    const released = (event: globalThis.KeyboardEvent) => {
      const mine = hold.current;
      if (mine === null || mine.key !== event.key || mine.released) return;
      mine.released = true;
      if (event.key === " ") swallowClick.current = true;
      // Only this hold's reset: a newer hold begun meanwhile is a different object and stays.
      setTimeout(() => {
        if (hold.current !== mine) return;
        hold.current = null;
        swallowClick.current = false;
      }, 0);
    };
    /** A release the page never saw (focus or visibility lost) ends the hold at once. */
    const lost = () => {
      hold.current = null;
      swallowClick.current = false;
    };
    const hidden = () => {
      if (document.visibilityState === "hidden") lost();
    };
    window.addEventListener("keyup", released, true);
    window.addEventListener("blur", lost);
    document.addEventListener("visibilitychange", hidden);
    return () => {
      window.removeEventListener("keyup", released, true);
      window.removeEventListener("blur", lost);
      document.removeEventListener("visibilitychange", hidden);
    };
  }, []);
  /** Whether a click is the one a held Space's release produced (key activation, detail 0): taken once. */
  const heldClick = (event?: MouseEvent<HTMLButtonElement>) => {
    if (event === undefined || event.detail !== 0 || !swallowClick.current) return false;
    swallowClick.current = false;
    return true;
  };

  const run = state.kind === "loaded" ? state.value.calibration : null;
  const active = run !== null && run.active;
  // The files chosen belong to the pickers on screen. Those go when a calibration starts, here or from another
  // page, and come back empty: a pair kept from before would then be sent with no file shown as chosen.
  const pickersOffered = state.kind === "loaded" && !active && state.value.can_save;
  if (!pickersOffered && (given.left !== null || given.right !== null || givenProblem !== null || givenSaved)) {
    setGiven({ left: null, right: null });
    setGivenProblem(null);
    setGivenSaved(false);
  }
  watching.current = active ? run.id : null;
  if (active) followed.current = run.id;

  /** Take a state the backend sent, from a read or beside a change. */
  const take = useCallback((next: GloveState) => {
    setState({ kind: "loaded", value: next });
  }, []);

  // Have the operator's files looked for as the tool opens. Of an operator capture does not run for, the backend
  // knows only what such a look found, and nothing else asks for one before that operator records. The reads
  // show what it finds; a look that is refused is left at that, since Look for the files again asks out loud.
  useEffect(() => {
    if (controlToken === null || operator === "") return;
    backend.lookUp(controlToken, operator).catch(() => {
      // The state is shown without what a look would have found.
    });
  }, [backend, controlToken, operator]);

  // Read the state on a timer for as long as the dialog is open. The next read is due after the last one
  // answered, so a slow backend is still heard, and a change's own answer is never overtaken by an older read.
  useEffect(() => {
    // Every read names the operator it is about, so there is nothing to read until the page has one.
    if (controlToken === null || operator === "") return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    /** Read once and, when it answers, set the timer for the next read. */
    const read = () => {
      backend.read(controlToken, operator, controller.signal, watching.current).then(
        (next) => {
          if (controller.signal.aborted) return;
          take(next);
          setReadsFailing(false);
          timer = setTimeout(read, GLOVE_REFRESH_MS);
        },
        (error: unknown) => {
          if (controller.signal.aborted) return;
          // A state already shown stays: one refused read must not blank a calibration in progress.
          setState((shown) => (shown.kind === "loaded" ? shown : { kind: "error", message: errorMessage(error) }));
          setReadsFailing(true);
          timer = setTimeout(read, GLOVE_REFRESH_MS);
        },
      );
    };
    read();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [backend, controlToken, operator, reads, take]);

  // A calibration this dialog started ends with it: when the dialog is closed, and when the page itself goes away.
  useEffect(() => {
    if (controlToken === null || operator === "") return;
    /** Cancel what this dialog started, in a request that outlives the page. */
    const leave = () => {
      const mine = startedHere.current;
      if (mine === null) return;
      startedHere.current = null;
      backend.cancel(controlToken, operator, mine, true).catch(() => {
        // Nothing is left to show it to; the backend cancels a calibration no page asks after.
      });
    };
    window.addEventListener("pagehide", leave);
    return () => {
      window.removeEventListener("pagehide", leave);
      leave();
    };
  }, [backend, controlToken, operator]);

  // Once the calibration this dialog started has ended, there is nothing of it left to cancel on the way out.
  useEffect(() => {
    if (run !== null && !run.active && startedHere.current === run.id) startedHere.current = null;
  }, [run]);

  // A button that goes away with its press (Start, and Ready while a step is read) takes focus with it. Focus is
  // put back on the dialog at once, so it never leaves the dialog. From there, and only from there, it is handed
  // to Ready when a step waits: the operator starts each step with one key, and focus they moved themselves, to
  // Cancel say, is never moved for them. Start is never focused for them, so Enter or Space pressed out of habit
  // never pauses capture; of the keys only S presses Start, and only before this opening followed a calibration.
  // While a question is open over this dialog (the one before a waiting take is discarded, drawn outside it),
  // focus is that question's to hold: pulling it back here on every read would take it off the question's answers.
  useLayoutEffect(() => {
    const dialog = dialogRef.current;
    if (dialog === null || coveredByDialog(dialog)) return;
    if (!dialog.contains(document.activeElement)) dialog.focus();
    if (document.activeElement === dialog) readyButton.current?.focus();
  });

  /**
   * Make one request, one at a time, hand its answer to `done`, and keep the backend's sentence when it refuses.
   * `unlessRefused` may take a refusal for itself (it returns true), as the question before a replacement does.
   */
  const request = <Answer,>(what: Change, ask: () => Promise<Answer>, done: (answer: Answer) => void, unlessRefused?: (error: unknown) => boolean) => {
    if (sending !== null) return;
    setSending(what);
    setRefusal(null);
    setGivenProblem(null);
    setGivenSaved(false);
    setTakenOut(null);
    setReplacing(null);
    ask().then(
      (answer) => {
        setSending(null);
        done(answer);
      },
      (error: unknown) => {
        setSending(null);
        // A refusal says how things stand beside its sentence; that is shown too.
        if (error instanceof GloveRefusal && error.gloves !== null) take(error.gloves);
        if (unlessRefused?.(error)) return;
        setRefusal(errorMessage(error));
        setRefused(what);
      },
    );
  };

  /** Send one change, show the state it left, and keep the backend's sentence when it refuses. */
  const send = (what: Change, change: () => Promise<GloveState>, after?: (next: GloveState) => void) => {
    request(what, change, (next) => {
      take(next);
      after?.(next);
    });
  };

  // A calibration is refused while an interrupted take holds the recorder. The recording page's two buttons for
  // that take are behind this dialog, so it shows them itself; the question before a discard opens over it.
  const pendingTakes = useContext(PendingTakesContext);
  const [questionOpen, setQuestionOpen] = useState(false);
  // Whether a Recover or a Discard of that take, sent from here, is on its way: no calibration is started meanwhile.
  const [resolving, setResolving] = useState(false);

  const start = (event?: MouseEvent<HTMLButtonElement>) => {
    if (heldClick(event)) return;
    if (controlToken === null || operator === "" || resolving) return;
    send(
      "start",
      () => backend.start(controlToken, operator),
      (next) => {
        startedHere.current = next.calibration?.id ?? null;
      },
    );
  };
  const lookAgain = () => {
    if (controlToken === null || operator === "") return;
    send("look", () => backend.lookUp(controlToken, operator));
  };
  /** Take the file chosen for one glove; what was said of the pair chosen before no longer holds. */
  const choose = (side: GloveSide, file: File | null) => {
    setGiven((chosen) => ({ ...chosen, [side]: file }));
    setGivenProblem(null);
    setGivenSaved(false);
  };
  /** Send the two chosen files to be stored as the operator's, unless one is missing or cannot be a calibration file. */
  const giveFiles = () => {
    const { left, right } = given;
    if (controlToken === null || operator === "" || resolving || sending !== null) return;
    if (left === null || right === null) {
      setGivenProblem("Choose a file for the left glove and a file for the right glove.");
      return;
    }
    // Before a file is read: one chosen by mistake may be far larger than the page should hold.
    const tooLarge = GLOVE_SIDES.find((side) => (given[side]?.size ?? 0) > GLOVE_FILE_MAX_BYTES);
    if (tooLarge !== undefined) {
      setGivenProblem(givenFileTooLarge(tooLarge));
      return;
    }
    send(
      "files",
      () => backend.giveFiles(controlToken, operator, left, right),
      () => {
        // Stored: the pickers start over, so the same pair is not sent twice by a second press.
        for (const side of GLOVE_SIDES) {
          const picker = pickers.current[side];
          if (picker !== null) picker.value = "";
        }
        setGiven({ left: null, right: null });
        setGivenSaved(true);
      },
    );
  };
  /** Download the operator's two files: both are read before either is saved, so half a pair is never left. */
  const download = () => {
    if (controlToken === null || operator === "") return;
    request(
      "download",
      () => backend.download(controlToken, operator),
      (files) => {
        for (const file of files) backend.saveInBrowser(file);
        setTakenOut(downloadedWords(files));
      },
    );
  };
  /** Have copies of the two files written into the typed folder; `replace` once the operator said so. */
  const copyTo = (folder: string, replace: boolean) => {
    if (controlToken === null || operator === "") return;
    request(
      "copy",
      () => backend.copy(controlToken, operator, folder, replace),
      (copy) => {
        // Remembered once it worked, so a mistyped folder is not what the box starts from next time.
        saveCopyFolder(folder);
        setTakenOut(copiedWords(copy));
      },
      (error) => {
        // Files are there already: nothing was written, and the operator is asked before anything is replaced.
        if (!(error instanceof GloveRefusal) || error.exists.length === 0) return false;
        setReplacing({ folder, sides: error.exists });
        return true;
      },
    );
  };
  const ready = (event?: MouseEvent<HTMLButtonElement>) => {
    // A click made by a key held down across steps: a step starts on a fresh press only.
    if (heldClick(event)) return;
    if (controlToken === null || run === null || run.step === null) return;
    const { id } = run;
    const { token } = run.step;
    send("confirm", () => backend.confirm(controlToken, operator, id, token));
  };
  /** A repeat of a held key is no press; a repeat starting a new hold gets its own record. */
  const holdIsNoPress = (event: KeyboardEvent<HTMLButtonElement>) => {
    if (!event.repeat || (event.key !== "Enter" && event.key !== " ")) return;
    const current = hold.current;
    if (current === null || current.key !== event.key || current.released) hold.current = { key: event.key, released: false };
    event.preventDefault();
  };
  const cancel = () => {
    if (controlToken === null || run === null) return;
    const { id } = run;
    send("cancel", () => backend.cancel(controlToken, operator, id));
  };

  // What S and A press right now. Each is its button's own handler, offered only while that button is shown and
  // not held; W has no button here, so it is taken and does nothing. None while a question is open: that one, or
  // this dialog's own before it closes over a calibration.
  const loaded = state.kind === "loaded" && missing === null ? state.value : null;
  const stepWaits = active && run.phase === "awaiting_step" && run.step !== null;
  // S is the key of every step, so on the screen that says how a calibration ended it must not be Start's as
  // well: a press meant for a step that is already done would start the whole calibration over.
  const startByKey = followed.current === null;
  const startOffered = loaded !== null && !active && loaded.can_save && startByKey;
  const keysFree = sending === null && !questionOpen && !confirmingClose && replacing === null;
  // What S would press is named, so a first press made for one step is not completed on the next, or on Start.
  const startOf = stepWaits ? `ready:${run.step?.token ?? ""}` : "start";
  const { startWaits } = useTakeKeys(
    dialogRef,
    {
      [TAKE_KEYS.start]: !keysFree ? null : stepWaits ? ready : startOffered && !resolving ? start : null,
      [TAKE_KEYS.stop]: null,
      [TAKE_KEYS.discard]: loaded !== null && active && keysFree && run.phase !== "stopping" ? cancel : null,
    },
    startOf,
  );

  /** Close the dialog; over a calibration it started, ask first, since closing cancels it. */
  const requestClose = useCallback(() => {
    if (startedHere.current !== null && watching.current === startedHere.current) setConfirmingClose(true);
    else onClose();
  }, [onClose]);
  useEscapeToClose(true, requestClose);

  /** What the dialog shows under its header. */
  const body = () => {
    if (missing !== null || controlToken === null) return <p className="settings-note settings-note--hint">{missing}</p>;
    if (state.kind === "loading") return <p className="settings-note">Loading…</p>;
    if (state.kind === "error") {
      return (
        <p className="settings-note tone-warning">
          The gloves' status is unavailable: {state.message}{" "}
          <button type="button" className="settings-quiet" onClick={() => setReads((n) => n + 1)}>
            Read again
          </button>
        </p>
      );
    }
    const gloves = state.value;
    if (run !== null && run.active) return running(run);
    return standing(gloves, run !== null && run.id === followed.current ? run : null);
  };

  /** A calibration under way: the step in hand as the state line, then both gloves' steps and the notes. */
  const running = (current: GloveCalibration) => {
    const { step } = current;
    const waiting = current.phase === "awaiting_step" && step !== null;
    const timed = current.phase === "capturing_step" && step !== null && step.mode === "motion" && step.duration_seconds > 0;
    const elapsed = Math.min(step?.duration_seconds ?? 0, Math.max(0, current.elapsed_seconds ?? 0));
    // A step the station names in its own words is led by that name: the software's name sent operators wrong.
    const renamed = step !== null && namedByStation(step);
    return (
      <>
        <section className="glovecal-line" aria-label="Current step">
          <div className="glovecal-line-words" role="status">
            {/* The one loud thing on the screen: the glove software's own instruction, word for word, or the
                station's name for a step it renames. */}
            <p className="glovecal-instruction">{step !== null ? (renamed ? step.title : step.instruction) : phaseWords(current)}</p>
            {/* The software's instruction stays in view under a name that is not its own, and is said to be its. */}
            {step !== null && renamed && (
              <p className="glovecal-software">
                {SOFTWARE_SAYS} {step.instruction}
              </p>
            )}
            {step !== null && (
              <p className="glovecal-where">
                {SIDE_LABEL[step.side]} glove, step {step.index + 1} of {step.count}
                {step.title !== "" ? `: ${step.title}` : ""}.{waiting ? ` ${howToStart(step)}` : ""}
                {current.phase === "capturing_step" && !timed ? " The glove is being read." : ""}
              </p>
            )}
          </div>
          {timed && step !== null && (
            <div className="glovecal-progress">
              <progress max={step.duration_seconds} value={elapsed} aria-label="Progress of this step" />
              <span>
                {seconds(Math.max(0, step.duration_seconds - elapsed))} left of {seconds(step.duration_seconds)}
              </span>
            </div>
          )}
          <div className="settings-actions glovecal-actions">
            {waiting && (
              // Held, not disabled, while the press is on its way: disabling the focused button would drop focus out of the dialog.
              <button ref={readyButton} type="button" className="settings-primary glovecal-ready" aria-disabled={sending !== null} aria-busy={sending === "confirm"} aria-keyshortcuts={TAKE_KEYS.start} onClick={(event) => ready(event)} onKeyDown={holdIsNoPress}>
                {sending === "confirm" ? "Starting…" : "Ready"}
              </button>
            )}
            {waiting && <KeyHint k={TAKE_KEYS.start} />}
            {waiting && startWaits && <PressAgain to="for Ready" />}
            <button type="button" className="settings-quiet" aria-disabled={sending !== null || current.phase === "stopping"} aria-busy={sending === "cancel"} aria-keyshortcuts={TAKE_KEYS.discard} onClick={cancel}>
              {sending === "cancel" || current.phase === "stopping" ? "Cancelling…" : "Cancel"}
            </button>
            <KeyHint k={TAKE_KEYS.discard} />
          </div>
          <p className="settings-note glovecal-keys">{GLOVE_KEYS_NOTE}</p>
          {readsFailing && (
            <p className="settings-note tone-warning" role="alert">
              {READS_LOST_NOTE}
            </p>
          )}
          {refusal !== null && (
            <p className="settings-note tone-warning" role="alert">
              {said(refusal)}
            </p>
          )}
        </section>
        <div className="glovecal-grid">
          {GLOVE_SIDES.map((side) => (
            <GloveSteps key={side} side={side} run={current} />
          ))}
          <Notes />
        </div>
      </>
    );
  };

  /** No calibration under way: the operator's files, whose files are in use, what stands in the way, how the last
   * calibration ended, and Start. */
  const standing = (gloves: GloveState, last: GloveCalibration | null) => {
    const refusedHands = GLOVE_SIDES.map((side) => gloves.hands[side]).filter((reason): reason is string => reason !== null);
    // A problem that is one glove's refusal is said once, under that glove.
    const problem = gloves.problem !== null && !refusedHands.includes(gloves.problem) ? gloves.problem : null;
    // The name, as takes carry it. How it is written into file names shows only where the files are named.
    const forOperator = gloves.operator ?? operator;
    // Whether this operator has a calibration to make again: a pair that was found, or their own that is loaded.
    // The files in use say nothing of it while they are another operator's.
    const calibrated = gloves.found === true || (gloves.current && gloves.loaded !== null);
    const [outcome, meaning] = last !== null && last.message !== null ? outcomeLines(last.message) : ["The calibration ended.", null];
    return (
      <>
        {last !== null && (
          <section className={`glovecal-line glovecal-line--${last.phase === "saved" ? "saved" : "ended"}`} aria-label="Last calibration">
            <div className="glovecal-line-words" role="status">
              <p className="glovecal-instruction">{outcome}</p>
              <p className="glovecal-where">
                {meaning !== null ? `${meaning} ` : ""}
                {captureAfter(gloves)}
              </p>
              {/* Said only of a calibration that was saved, at a station whose capture loads such files. */}
              {last.phase === "saved" && gloves.uses_gloves && <p className="glovecal-next">{savedHint(forOperator, gloves.current)}</p>}
            </div>
          </section>
        )}
        <Card title={`Glove calibration for ${forOperator}`} lead="One pair of calibration files for each operator, chosen by the operator's name. The glove maker's own steps make it, each started only when you press Ready.">
          <p className="settings-note settings-note--hint glovecal-new-operator">{newOperatorHint(forOperator, gloves.uses_gloves)}</p>
          <dl className="kv-list glovecal-files">
            <div>
              <dt>Files for this operator</dt>
              <dd>{expectedWords(gloves)}</dd>
            </div>
            <div>
              <dt>In use now</dt>
              <dd>{loadedWords(gloves)}</dd>
            </div>
          </dl>
          {!gloves.uses_gloves && <p className="settings-note">This station's capture does not run the glove plugin, so it loads no glove calibration. A calibration can still be made and saved here.</p>}
          {problem !== null && (
            <p className="settings-note tone-warning" role="status">
              {said(problem)}
            </p>
          )}
          {refusedHands.map((reason) => (
            <p key={reason} className="settings-note tone-warning" role="status">
              {said(reason)}
            </p>
          ))}
          {gloves.note !== null && (
            <p className="settings-note tone-warning" role="status">
              {said(gloves.note)}
            </p>
          )}
          {gloves.capture !== null && <p className="settings-note">{said(gloves.capture)}</p>}
          {gloves.current && gloves.problem === null && gloves.loaded !== null && <p className="settings-note tone-positive">✓ Capture runs with this operator's glove calibration.</p>}
          {/* Said only at a station with gloves: elsewhere capture loads nobody's files, which the note above says. */}
          {gloves.uses_gloves && !gloves.current && <p className="settings-note">{elsewhereWords(gloves, forOperator)}</p>}
          {!gloves.can_save && <p className="settings-note tone-warning">A calibration made here could not be saved: the backend was not told where the glove calibration files are kept. Whoever looks after the station sets that when starting it.</p>}
          {/* The take that would have the start refused, with the way to clear it. */}
          {pendingTakes !== null && <WaitingTake controls={pendingTakes} holds="calibration" onQuestionChange={setQuestionOpen} onCommandChange={setResolving} />}
          <div className="settings-actions">
            {/* Held, not disabled, while a request is on its way: disabling the focused button would drop focus out of the dialog. */}
            <button
              type="button"
              className="settings-primary"
              aria-disabled={sending !== null || !gloves.can_save || resolving}
              aria-busy={sending === "start"}
              aria-keyshortcuts={startByKey ? TAKE_KEYS.start : undefined}
              onClick={gloves.can_save ? (event) => start(event) : undefined}
              onKeyDown={holdIsNoPress}
            >
              {sending === "start" ? "Starting…" : last !== null && last.phase !== "saved" ? "Try again" : calibrated ? "Calibrate again" : "Start calibration"}
            </button>
            {/* The key is shown only where it presses the button, and its two presses are said only beside it. */}
            {gloves.can_save && startByKey && <KeyHint k={TAKE_KEYS.start} />}
            {gloves.can_save && startByKey && <StartKeyNote to="to start" waits={startWaits} />}
            <button type="button" className="settings-quiet" aria-disabled={sending !== null} aria-busy={sending === "look"} onClick={lookAgain}>
              {sending === "look" ? "Looking…" : "Look for the files again"}
            </button>
            {refusal !== null && refused !== "files" && !TAKING_OUT.includes(refused) && (
              <span className="settings-note tone-warning" role="alert">
                {said(refusal)}
              </span>
            )}
          </div>
          {/* Offered only where the backend could store the files. No key presses anything here. */}
          {gloves.can_save && (
            <section className="glovecal-given" aria-label={GIVEN_FILES_TITLE}>
              <h4 className="check-group">{GIVEN_FILES_TITLE}</h4>
              <p className="settings-note">{givenFilesNote(forOperator, gloves.uses_gloves)}</p>
              <div className="settings-actions">
                {GLOVE_SIDES.map((side) => (
                  <label key={side} className="glovecal-given-file">
                    {SIDE_LABEL[side]} glove
                    <input
                      ref={(element) => {
                        pickers.current[side] = element;
                      }}
                      type="file"
                      accept=".mcal"
                      onChange={(event) => choose(side, event.target.files?.[0] ?? null)}
                    />
                  </label>
                ))}
                {/* Held, not disabled, as the other buttons are: disabling the focused button would drop focus out of the dialog. */}
                <button type="button" className="settings-quiet" aria-disabled={sending !== null || resolving} aria-busy={sending === "files"} onClick={giveFiles}>
                  {sending === "files" ? "Saving…" : "Use these files"}
                </button>
              </div>
              {givenProblem !== null && (
                <p className="settings-note tone-warning" role="alert">
                  {givenProblem}
                </p>
              )}
              {refusal !== null && refused === "files" && (
                <p className="settings-note tone-warning" role="alert">
                  {said(refusal)}
                </p>
              )}
              {givenSaved && (
                <p className="settings-note tone-positive" role="status">
                  {givenFilesSaved(forOperator, gloves.uses_gloves)}
                </p>
              )}
            </section>
          )}
          {/* Offered only where the two files were found. No key presses anything here. */}
          {gloves.found === true && (
            <section className="glovecal-given glovecal-out" aria-label={TAKE_OUT_TITLE}>
              <h4 className="check-group">{TAKE_OUT_TITLE}</h4>
              <p className="settings-note">{takeOutNote(forOperator)}</p>
              <div className="settings-actions">
                {/* Held, not disabled, as the other buttons are: disabling the focused button would drop focus out of the dialog. */}
                <button type="button" className="settings-quiet" aria-disabled={sending !== null} aria-busy={sending === "download"} onClick={download}>
                  {sending === "download" ? "Downloading…" : "Download the calibration files"}
                </button>
              </div>
              <div className="settings-actions glovecal-out-copy">
                <label className="glovecal-given-file glovecal-out-folder">
                  {COPY_FOLDER_LABEL}
                  <input
                    type="text"
                    value={copyFolder}
                    placeholder="/media/usb-stick/glove-calibration"
                    spellCheck={false}
                    autoComplete="off"
                    onChange={(event) => {
                      setCopyFolder(event.target.value);
                      // The question was about the folder as it stood.
                      setReplacing(null);
                    }}
                  />
                </label>
                <button type="button" className="settings-quiet" aria-disabled={sending !== null || copyFolder.trim() === ""} aria-busy={sending === "copy"} onClick={() => copyFolder.trim() !== "" && copyTo(copyFolder.trim(), false)}>
                  {sending === "copy" ? "Saving…" : "Save a copy to a folder"}
                </button>
              </div>
              {replacing !== null && (
                <div className="wrap-up-discard" role="group" aria-label="Replace the files in that folder?">
                  <span role="alert">{replaceQuestion(forOperator, replacing.sides)}</span>
                  <button type="button" className="settings-danger" onClick={() => copyTo(replacing.folder, true)}>
                    Replace
                  </button>
                  <button type="button" className="settings-quiet" onClick={() => setReplacing(null)}>
                    Keep them
                  </button>
                </div>
              )}
              {refusal !== null && TAKING_OUT.includes(refused) && (
                <p className="settings-note tone-warning" role="alert">
                  {said(refusal)}
                </p>
              )}
              {takenOut !== null && (
                <p className="settings-note tone-positive" role="status">
                  {takenOut}
                </p>
              )}
            </section>
          )}
        </Card>
        <Card title="Before you start">
          <h4 className="check-group">{NEW_OPERATOR_STEPS_TITLE}</h4>
          <ol className="glovecal-new-steps" aria-label={NEW_OPERATOR_STEPS_TITLE}>
            {newOperatorSteps(gloves.uses_gloves).map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ol>
          <Notes />
        </Card>
      </>
    );
  };

  return (
    <>
      <div className="settings-backdrop" onClick={requestClose} aria-hidden="true" />
      <div ref={dialogRef} tabIndex={-1} className="settings-modal glovecal-modal" role="dialog" aria-modal="true" aria-label="Glove calibration">
        <div className="settings-content">
          <header className="settings-content-header">
            <h3>Glove calibration</h3>
            {confirmingClose ? (
              <div className="wrap-up-discard" role="group" aria-label="Cancel the calibration and close?">
                <span role="alert">Closing cancels the calibration. Nothing is saved, and the cameras and tracking come back.</span>
                <button
                  type="button"
                  className="settings-danger"
                  onClick={() => {
                    setConfirmingClose(false);
                    onClose();
                  }}
                >
                  Cancel and close
                </button>
                <button type="button" className="settings-quiet" autoFocus onClick={() => setConfirmingClose(false)}>
                  Keep calibrating
                </button>
              </div>
            ) : (
              <button type="button" className="settings-quiet" onClick={requestClose}>
                Close
              </button>
            )}
          </header>
          <div className="settings-content-body">{body()}</div>
        </div>
      </div>
    </>
  );
}
