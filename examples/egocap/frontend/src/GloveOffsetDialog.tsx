// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The controller–glove offset tool: record a take with both gloved hands in the head camera's view, click
 * where the fingertips really are on frames sampled from it, fit where each glove's wrist sits relative to
 * its controller, and install the result on the station.
 *
 * The fit projects the gloves into the head camera's picture, so the tool starts only once the headset is
 * calibrated. The backend keeps the labelling session and its fit, but not the clicks: those live here, and are
 * lost with the dialog. So the dialog asks before it closes over clicks that were never fitted, and over a fit
 * that was never installed, which stays with the session. While its take is starting or being recorded it says
 * to end the take first. Over a take being recorded it then offers to close regardless: a take the tool cannot
 * end must not hold the operator in it.
 *
 * A session can end under the operator: another replaces it, or what it was built from changes. The backend
 * then refuses its fits and installs, and the dialog says which it was and offers the way on.
 */
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { missingCredentials } from "./calibrationApi";
import { CalibrationRecorder, REAL_CALIBRATION_RECORDER_BACKEND, type CalibrationRecorderBackend } from "./CalibrationRecorder";
import type { CalibrationDialogProps, CalibrationRecordingRequest } from "./calibrationTypes";
import { GloveLabeler, clicksFitted, outcomeOpen, type GloveLabelerBackend, type GloveSessionChange } from "./GloveLabeler";
import {
  HAND_SIDES,
  HEAD_EXTRINSICS_FILE,
  HEAD_INTRINSICS_FILE,
  createGloveSession,
  fetchGloveFrame,
  fetchGloveOverview,
  fetchGloveSample,
  fetchGloveSession,
  fitGloveSession,
  installGloveOffsets,
  resetGloveSession,
  staleReason,
  turnGloveHand,
  type GloveClick,
  type GloveOverview,
  type GloveSession,
} from "./gloveOffsetApi";
import { lensModelName } from "./calibrationTypes";
import { sentence } from "./sentence";
import { Card, coveredByDialog, errorMessage, useAction, useEscapeToClose, useModalFocus, type Loaded } from "./settingsParts";

/** The calls the tool makes; the page uses the real ones and tests pass fakes. */
export interface GloveOffsetBackend extends GloveLabelerBackend {
  /** Reads whether the headset is calibrated, and the recording and session a reopened tool resumes. */
  overview: (controlToken: string, signal: AbortSignal) => Promise<GloveOverview>;
  /** Builds the labelling session from a take; null means the take the tool recorded last. */
  createSession: (controlToken: string, take: string | null) => Promise<GloveSession>;
  /** The recorder's calls, handed to the recorder the tool shows. */
  recorder: CalibrationRecorderBackend;
}

/** The backend's own routes; the dialog uses these unless a test passes fakes. */
export const REAL_GLOVE_OFFSET_BACKEND: GloveOffsetBackend = {
  recorder: REAL_CALIBRATION_RECORDER_BACKEND,
  overview: fetchGloveOverview,
  createSession: createGloveSession,
  session: fetchGloveSession,
  sample: fetchGloveSample,
  frame: fetchGloveFrame,
  fit: fitGloveSession,
  turn: turnGloveHand,
  reset: resetGloveSession,
  install: installGloveOffsets,
};

/** What the page gives the tool, and the backend a test stands in for. */
export interface GloveOffsetDialogProps extends CalibrationDialogProps {
  /** The calls the tool makes; the real routes unless a test passes fakes. */
  backend?: GloveOffsetBackend;
}

/** How to record the take; shown before recording and handed to the recorder to show while it records. */
export const GLOVE_RECORDING_INSTRUCTIONS: string[] = [
  "Put both gloves on and check that both are tracked.",
  "Hold both hands where the head camera can see them, fingers open.",
  "Turn and tilt each whole hand slowly: palm down, palm up, thumb up, fingers pointing up, and hold each a moment.",
  "Do it near the headset and again at arm's length.",
  "Record for 30 to 60 seconds.",
];

/** Where the tool stands. */
type Step =
  | { kind: "intro" }
  /**
   * `takeFound`: the overview read that led here found a take of this tool being recorded. The recorder is told
   * as it opens, and the close is held on that read's word until the recorder gives its own. Only that read's
   * word: a recorder shown again, for any reason, looks for itself.
   */
  | { kind: "record"; takeFound: boolean }
  /**
   * The frames of `take` are being prepared, or could not be and `failure` says why. `before`: after a build that
   * may still go through (it never answered), the id of the session the backend held before it, null for none. A
   * session held under another id by the time of the next try is the one that build left.
   */
  | { kind: "build"; take: string | null; failure: string | null; before?: string | null }
  /**
   * `carriedFit`: the session was fitted before the dialog was opened, from clicks the dialog no longer has.
   * `replacedBy`: the session the backend holds instead of this one, once a call for this one was refused for it.
   * A session whose sources changed under it says so itself, in its `stale`.
   */
  | { kind: "label"; session: GloveSession; carriedFit: boolean; replacedBy: GloveSession | null };

/** Escape's handler while the labelling surface has something of its own for the key to let go of. */
const leaveEscapeToLabeler = () => undefined;

/** Whether the overview shows a take of this tool still being recorded, which a reopened dialog goes back to. */
function takeInProgress(overview: GloveOverview): boolean {
  const { recording } = overview;
  return recording !== null && recording.tool === "glove" && (recording.phase === "recording" || recording.phase === "stopping");
}

/** The take this tool saved last, when the labelling session is not of it: one that can be labelled without recording again. */
function unlabelledTake(overview: GloveOverview): string | null {
  const { recording, session } = overview;
  if (recording === null || recording.tool !== "glove" || recording.phase !== "saved" || recording.take === null) return null;
  return session !== null && session.take === recording.take ? null : recording.take;
}

/** Which description of the head camera a session projects the hands with, as a sentence; null when the backend
 * does not say. A take recorded corrected is projected with the corrected picture's camera, any other with the
 * lens calibration that is installed. */
function cameraWords(session: GloveSession): string | null {
  const { camera } = session;
  if (camera === undefined || camera === null || typeof camera.rectified !== "boolean") return null;
  if (camera.rectified) return "This take was recorded corrected, so the hands are projected with the corrected picture's camera.";
  const model = lensModelName(camera.model);
  return `The hands are projected with the head camera as calibrated${model === null ? "" : `, with the ${model} lens model`}.`;
}

/** Lead the operator from a recorded take to installed controller–glove offsets. */
export function GloveOffsetDialog({ onClose, controlToken, operatorName, backend = REAL_GLOVE_OFFSET_BACKEND }: GloveOffsetDialogProps) {
  const dialogRef = useModalFocus(true);
  const operator = operatorName?.trim() ?? "";
  // The sentence every calibration tool shows while the token or the operator's name is still to be entered.
  const missing = missingCredentials(controlToken, operatorName);
  const { overview: loadOverview, createSession, session: readSession, recorder } = backend;
  const [overview, setOverview] = useState<Loaded<GloveOverview>>({ kind: "loading" });
  // Bumped to read the overview again: when the operator asks after a failed read, and when the first step is
  // come back to, since a take may have been recorded meanwhile.
  const [reads, setReads] = useState(0);
  const [step, setStep] = useState<Step>({ kind: "intro" });
  // Whether the recorder says a take is being recorded; closing then would leave it recording.
  const [recording, setRecording] = useState(false);
  // Whether the recorder says a start is on its way. The backend starts the take whether or not the page waits
  // for the answer, so closing then would leave one recording as well, with nothing yet to end it by.
  const [starting, setStarting] = useState(false);
  const [closeRefused, setCloseRefused] = useState(false);
  // The click list, which the backend leaves to the browser: every fit is sent all of it.
  const [clicks, setClicks] = useState<GloveClick[]>([]);
  // The clicks a fit covered. A click is never edited, only replaced by a new object, so identity tells a click
  // that was fitted from one placed or corrected since.
  const [fitted, setFitted] = useState<ReadonlySet<GloveClick>>(() => new Set());
  // Whether the session holds a fit that was not installed.
  const [fitPending, setFitPending] = useState(false);
  // Whether the labelling surface has a selection or a question that Escape lets go of first.
  const [escapeHeld, setEscapeHeld] = useState(false);
  const [confirmingClose, setConfirmingClose] = useState(false);
  const [resume, runResume] = useAction();
  // Opening the session that replaced the one being labelled; apart from `resume`, so neither shows the other's failure.
  const [reopen, runReopen] = useAction();
  // Counts the answers to a fit, a reset and an install: a read of the session sent before one of them describes
  // the session as it was before it.
  const answers = useRef(0);
  const closeButton = useRef<HTMLButtonElement>(null);
  const keepButton = useRef<HTMLButtonElement>(null);
  // Whether the recorder is on screen. Only it can end a take from inside the tool, and only it says one ended.
  const recorderShown = step.kind === "record" && controlToken !== null && operator !== "";
  // Whether a take is being recorded as far as the tool knows: the recorder says so, or the overview read that
  // led to the recorder found one and the recorder has yet to speak.
  const taking = recording || (step.kind === "record" && step.takeFound);
  // Whether closing now would leave a take recording, or about to, that the tool could still end.
  const takeHeld = recorderShown && (taking || starting);
  const unfitted = clicks.some((click) => !fitted.has(click));
  // The id of the session the backend holds as far as the page knows: the one being labelled, else the one the
  // overview found. Read when a build starts, so that a session the build leaves is told from it.
  const sessionKnown = useRef<string | null>(null);
  sessionKnown.current = step.kind === "label" ? (step.session.id ?? null) : overview.kind === "loaded" ? (overview.value.session?.id ?? null) : (sessionKnown.current ?? null);
  // Why the session being labelled can no longer be fitted or installed, in the backend's words; null while it can.
  const stale = step.kind === "label" ? staleReason(step.session) : null;
  // A fit of a session that was replaced, or whose sources changed under it, can no longer be installed:
  // nothing of it is left to close over.
  const fitWaiting = fitPending && !(step.kind === "label" && (step.replacedBy !== null || stale !== null));
  const dirty = unfitted || fitWaiting;

  /** Close, unless the tool holds a take; ask first over work that closing would leave unfinished. */
  const requestClose = useCallback(() => {
    if (takeHeld) setCloseRefused(true);
    else if (dirty) setConfirmingClose(true);
    else onClose();
  }, [takeHeld, dirty, onClose]);
  /** Answer the question with the safe choice. */
  const keepWorking = useCallback(() => setConfirmingClose(false), []);
  // Escape asks to close like the button does; over the question it answers "keep working", never "discard".
  const onEscape = escapeHeld ? leaveEscapeToLabeler : confirmingClose ? keepWorking : requestClose;
  const escape = useRef(onEscape);
  // Taken as each render lands, not in the effect that follows it: a key pressed in between would be answered
  // as the render before would, which may have held a take that has ended since.
  useLayoutEffect(() => {
    escape.current = onEscape;
  });
  /** Answer Escape as the render on screen would. */
  const pressEscape = useCallback(() => escape.current(), []);
  useEscapeToClose(true, pressEscape);

  useEffect(() => {
    // An install that lands while the question is up leaves it nothing to ask about.
    if (!dirty) setConfirmingClose(false);
  }, [dirty]);

  useEffect(() => {
    // The refusal is about a take the tool holds; it has nothing left to say once there is none.
    if (!takeHeld) setCloseRefused(false);
  }, [takeHeld]);

  useEffect(() => {
    // Only the recorder says that a take ended, and one that is gone never will: what it last said goes with it.
    if (recorderShown) return;
    setRecording(false);
    setStarting(false);
    // What the overview found is as old as the recorder that was told of it: the next one looks for itself.
    setStep((current) => (current.kind === "record" && current.takeFound ? { kind: "record", takeFound: false } : current));
  }, [recorderShown]);

  useEffect(() => {
    if (!confirmingClose) return;
    // The question replaces Close in the header: focus goes to its safe answer, and afterwards back to where
    // the operator was, or to Close when that control is gone.
    const previous = document.activeElement;
    keepButton.current?.focus();
    return () => {
      if (previous instanceof HTMLElement && previous.isConnected && previous !== document.body) previous.focus();
      else closeButton.current?.focus();
    };
  }, [confirmingClose]);

  useEffect(() => {
    // A step that ends takes its controls with it; focus left on one of them would fall out of the dialog.
    const dialog = dialogRef.current;
    // Not while a question is open over this dialog, drawn outside it: focus is then that question's to hold.
    if (dialog !== null && !dialog.contains(document.activeElement) && !coveredByDialog(dialog)) dialog.focus();
  });

  useEffect(() => {
    // Nothing is read until the tool can be used: every route refuses a request without the token.
    if (controlToken === null || operator === "") return;
    const controller = new AbortController();
    setOverview({ kind: "loading" });
    loadOverview(controlToken, controller.signal).then(
      (value) => {
        // An answer to a read that was abandoned (the dialog closed, or a newer read began) is dropped.
        if (controller.signal.aborted) return;
        setOverview({ kind: "loaded", value });
        // A take this tool left recording is shown by the recorder, which is where it can be stopped.
        if (takeInProgress(value)) setStep((current) => (current.kind === "intro" ? { kind: "record", takeFound: true } : current));
      },
      (error: unknown) => {
        if (!controller.signal.aborted) setOverview({ kind: "error", message: errorMessage(error) });
      },
    );
    return () => controller.abort();
  }, [loadOverview, controlToken, operator, reads]);

  /** Take the recorder's word on whether a take is being recorded; from then on it stands for what the overview found. */
  const noteRecording = useCallback((held: boolean) => {
    setRecording(held);
    setStep((current) => (current.kind === "record" && current.takeFound ? { kind: "record", takeFound: false } : current));
  }, []);

  /** Start labelling a session with an empty click list. */
  const beginLabelling = useCallback((session: GloveSession, resumed: boolean) => {
    const hasFit = HAND_SIDES.some((side) => (session.fits[side] ?? null) !== null);
    // Clicks belong to the session they were placed on, and the backend keeps none to hand back.
    setClicks([]);
    setFitted(new Set());
    // A fit made before the dialog was opened is still not installed.
    setFitPending(hasFit && !session.installed);
    setStep({ kind: "label", session, carriedFit: resumed && hasFit, replacedBy: null });
  }, []);

  /** Build the labelling session from a take and go on to label it, or say why it could not be built. */
  const build = useCallback(
    (take: string | null, retriedFrom?: string | null) => {
      // Unreachable without a token, since no step is shown then; the check is for the type.
      if (controlToken === null) return;
      // The session the backend held before this build, by its id: as far as the page knows it, or, on a try
      // after a build that never answered, as it was before that build.
      const retried = retriedFrom !== undefined;
      const before = retried ? retriedFrom : sessionKnown.current;
      // A session being left for another is over: its clicks can no longer be reached or fitted, and its fit is
      // replaced with it. Left in place, they would have the close ask about work that is not there.
      setClicks([]);
      setFitted(new Set());
      setFitPending(false);
      // Leaving the record step takes the recorder away, and with it whatever it last said of the take.
      setStep({ kind: "build", take, failure: null });
      /**
       * The session the backend holds now when this build may have left it: another than the one held before the
       * build, and of the take asked for. Else null: one session exists at a time, whichever browser built it, so a
       * new one of another take is someone else's. A build that names no take has nothing to tell its session by.
       */
      const builtSince = async (): Promise<GloveSession | null> => {
        try {
          const held = await readSession(controlToken);
          return held.id !== undefined && held.id !== before && take !== null && held.take === take ? held : null;
        } catch {
          // No session, or no word of one: nothing says the build went through.
          return null;
        }
      };
      void (async () => {
        // A try after a build that never answered: that build may have finished since, and building again
        // would start the decoding over, or be refused while the first is still at it.
        const left = retried ? await builtSince() : null;
        if (left !== null) return beginLabelling(left, false);
        try {
          beginLabelling(await createSession(controlToken, take), false);
        } catch (error) {
          // The backend builds on whether or not the page waits, and makes the session current when it is done:
          // a long take on a slow computer outlasts the request. So the session is read before a failure is said.
          const open = outcomeOpen(error);
          const built = open ? await builtSince() : null;
          if (built !== null) beginLabelling(built, false);
          else setStep({ kind: "build", take, failure: errorMessage(error), ...(open ? { before } : {}) });
        }
      })();
    },
    [createSession, readSession, controlToken, beginLabelling],
  );

  /** Keep the session a fit, turn, reset or install answered with, and what closing would now leave unfinished. */
  const noteSessionChange = useCallback((session: GloveSession, change: GloveSessionChange) => {
    answers.current += 1;
    // An install leaves an earlier fit as it was, and so does turning a hand that has none; a fit or a reset replaces it.
    const fitsKept = change.kind === "install" || change.kind === "turn";
    setStep((current) => (current.kind === "label" ? { ...current, session, carriedFit: current.carriedFit && fitsKept } : current));
    // A turn moves only a hand that is not fitted: nothing of what closing would leave unfinished changes with it.
    if (change.kind === "turn") return;
    // A fit covers only the hands it fitted, and for each of them replaces what an earlier fit covered: a click
    // that fit used and this one did not is put back by Undo as the same object, and is no part of this fit. A
    // hand the fit left alone keeps what its last fit covered.
    if (change.kind === "fit") {
      const covered = clicksFitted(change.clicks, session);
      const refitted = new Set(covered.map((click) => click.side));
      setFitted((current) => new Set([...[...current].filter((click) => !refitted.has(click.side)), ...covered]));
    }
    setFitPending(change.kind === "fit");
  }, []);

  // The same object from render to render, so the recorder never takes a re-render for a different request.
  const request = useMemo<CalibrationRecordingRequest>(() => ({ tool: "glove", operator }), [operator]);

  /** Continue the session the backend holds, read again because the overview is as old as the dialog. */
  const resumeSession = () => {
    // A read already on its way is not sent twice.
    if (resume.busy || controlToken === null) return;
    runResume(async () => beginLabelling(await readSession(controlToken), true));
  };

  /** Open the session the backend holds now, in place of the one it replaced. */
  const openCurrentSession = () => {
    // A read already on its way is not sent twice.
    if (reopen.busy || controlToken === null) return;
    runReopen(async () => beginLabelling(await readSession(controlToken), true));
  };

  /**
   * Look at the session the backend holds after a call for the one being labelled was refused as a conflict:
   * another may have taken its place, or what it was built from may have changed under it.
   */
  const lookAfterConflict = () => {
    // Without an id the backend does not tell sessions apart, and there is nothing to compare.
    if (controlToken === null || step.kind !== "label" || step.session.id === undefined) return;
    const labelled = step.session.id;
    const sentAfter = answers.current;
    readSession(controlToken).then(
      (current) => {
        const replaced = current.id !== labelled;
        // Only an ending is taken from this read; any other conflict passes. And not one a change answered
        // after: that answer describes the session better than a read sent before it.
        if (!replaced && (staleReason(current) === null || answers.current !== sentAfter)) return;
        // Placed only on the session that was asked about: the operator may have moved on meanwhile.
        setStep((now) => {
          if (now.kind !== "label" || now.session.id !== labelled) return now;
          return replaced ? { ...now, replacedBy: current } : { ...now, session: current };
        });
      },
      // The labelling surface already shows the refusal in the backend's own words.
      () => undefined,
    );
  };

  /** Go back to the first step, which says what there is to continue as of now. */
  const backToIntro = () => {
    setStep({ kind: "intro" });
    setReads((n) => n + 1);
  };

  /** The step the tool is at; nothing until the token and the operator's name are entered. */
  const body = () => {
    if (controlToken === null || operator === "") return null;
    if (step.kind === "record") {
      return (
        <Card title="Record" lead="The take is recorded and checked like any other, so the station must be ready to record.">
          <CalibrationRecorder
            request={request}
            controlToken={controlToken}
            instructions={GLOVE_RECORDING_INSTRUCTIONS}
            onSaved={build}
            onRecordingChange={noteRecording}
            onStartingChange={setStarting}
            // What the overview read that led here found, so the recorder counts the take as recording before it
            // has read it. Not what an overview read earlier says: that take may have been saved since.
            takeInProgress={step.takeFound}
            // The tool's own question about closing holds the take keys: a key meant for the question's answer
            // must not start, stop or discard a take behind it.
            keysHeld={confirmingClose}
            backend={recorder}
          />
          {/* No way back while a take is starting or recording: leaving would take the recorder, the only way to end it here, away. */}
          {!takeHeld && (
            <div className="settings-actions">
              <button type="button" className="settings-quiet" onClick={backToIntro}>
                Back
              </button>
            </div>
          )}
        </Card>
      );
    }
    if (step.kind === "build") {
      return (
        <Card title="Prepare the frames">
          {step.failure === null ? (
            <p className="settings-note" role="status">
              Preparing the frames to label: reading the take and picking frames with a hand in view…
            </p>
          ) : (
            <>
              <p className="settings-note tone-warning" role="alert">
                The frames could not be prepared: {step.failure}
              </p>
              <div className="settings-actions">
                <button type="button" className="settings-primary" onClick={() => setStep({ kind: "record", takeFound: false })}>
                  Record again
                </button>
                <button type="button" className="settings-quiet" onClick={() => build(step.take, step.before)}>
                  Try again
                </button>
              </div>
            </>
          )}
        </Card>
      );
    }
    if (step.kind === "label") {
      return (
        <>
          <p className="settings-note glove-take">
            Frames from {step.session.take}.
            {cameraWords(step.session) !== null && ` ${cameraWords(step.session)}`}
            {step.carriedFit && " This session was fitted before the tool was closed. That fit is kept, its clicks are not: a new fit uses only the clicks placed now."}
          </p>
          {step.replacedBy !== null && (
            <p className="settings-note tone-warning glove-take" role="alert">
              This labelling session was replaced by a newer one of {step.replacedBy.take}. Nothing placed here can be fitted or installed any more.{" "}
              {/* Held, not disabled, while the session is read: disabling the focused button would drop focus out of the dialog. */}
              <button type="button" className="settings-primary" aria-disabled={reopen.busy} aria-busy={reopen.busy} onClick={openCurrentSession}>
                {reopen.busy ? "Opening…" : "Open the current session"}
              </button>
              {reopen.failure !== null && ` Not opened: ${reopen.failure}`}
            </p>
          )}
          {/* A session that was replaced has nothing left to prepare again: the one that took its place is opened instead. */}
          {step.replacedBy === null && stale !== null && (
            <p className="settings-note tone-warning glove-take" role="alert">
              {sentence(stale)} Nothing placed here can be fitted or installed any more.{" "}
              {/* The take itself is as it was recorded, so it is read again under the calibration as it is now. */}
              <button type="button" className="settings-primary" onClick={() => build(step.session.take)}>
                Prepare the frames again
              </button>
            </p>
          )}
          {/* Keyed by the session, not its take: the frame on screen, its hands and its clicks belong to one session, and another of the same take may sample other frames. */}
          <GloveLabeler
            key={step.session.id ?? step.session.take}
            session={step.session}
            controlToken={controlToken}
            operator={operator}
            clicks={clicks}
            onClicksChange={setClicks}
            onSessionChange={noteSessionChange}
            onEscapeHeld={setEscapeHeld}
            onConflict={lookAfterConflict}
            // As the overview last read it: only offsets that are not there make "none installed" the reason a fit starts from none.
            offsetsInstalled={overview.kind === "loaded" && overview.value.wristOffsets}
            // A click the fit of its own hand never saw: a hand with no fit is said to be unfitted on its face.
            fitOutdated={clicks.some((click) => !fitted.has(click) && (step.session.fits[click.side] ?? null) !== null)}
            backend={backend}
          />
        </>
      );
    }
    if (overview.kind === "loading") return <p className="settings-note">Loading…</p>;
    if (overview.kind === "error") {
      return (
        <p className="settings-note tone-warning">
          The calibration status is unavailable: {overview.message}{" "}
          <button type="button" className="settings-quiet" onClick={() => setReads((n) => n + 1)}>
            Read again
          </button>
        </p>
      );
    }
    const notInstalled = [overview.value.headIntrinsics ? null : HEAD_INTRINSICS_FILE, overview.value.headExtrinsics ? null : HEAD_EXTRINSICS_FILE].filter((name) => name !== null);
    if (notInstalled.length > 0) {
      return (
        <Card title="Calibrate the headset first">
          <p className="settings-lead">
            The fit projects the gloves into the head camera's picture, which takes the camera's intrinsics and its position on the headset. Not installed on this station: {notInstalled.join(", ")}.
          </p>
          <p className="settings-note">Run Headset calibration from the calibration tools, install its result, then open this tool again.</p>
        </Card>
      );
    }
    const { session } = overview.value;
    const lastTake = unlabelledTake(overview.value);
    // While "Continue labelling" reads the session its answer opens the labelling step over whatever is shown: a
    // take started meanwhile would go on recording with its recorder gone. Held, not disabled, to keep the focus.
    const opening = resume.busy;
    // Why the open session can no longer be fitted or installed, as the overview last found it; null while it can.
    const over = session === null ? null : staleReason(session);
    return (
      <Card title="Before you start" lead="This tool finds where each glove's wrist sits relative to its controller. You record a short take, then click where the fingertips really are on frames from it.">
        <ol className="glove-instructions" aria-label="How to record">
          {GLOVE_RECORDING_INSTRUCTIONS.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ol>
        {session !== null && over === null && <p className="settings-note glove-take">A labelling session of {session.take} is open on this station.</p>}
        {session !== null && over !== null && (
          <p className="settings-note tone-warning glove-take">
            {sentence(over)} The labelling session of {session.take} can no longer be fitted or installed.
          </p>
        )}
        {lastTake !== null && <p className="settings-note glove-take">The take recorded last, {lastTake}, has not been labelled.</p>}
        <div className="settings-actions glove-actions">
          {session !== null && over === null && (
            // Held, not disabled, while the session is read: disabling the focused button would drop focus out of the dialog.
            <button type="button" className="settings-primary" aria-disabled={resume.busy} aria-busy={resume.busy} onClick={resumeSession}>
              {resume.busy ? "Opening…" : "Continue labelling"}
            </button>
          )}
          {session !== null && over !== null && (
            // Nothing of a session that is over can be continued. Its take is as it was recorded, so its frames are
            // prepared again under the calibration as it is now, whether or not it is also the take recorded last.
            <button type="button" className="settings-primary" onClick={() => build(session.take)}>
              Prepare the frames again
            </button>
          )}
          {lastTake !== null && (
            <button type="button" className={session === null ? "settings-primary" : "settings-quiet"} aria-disabled={opening} onClick={() => !opening && build(lastTake)}>
              Label the last take
            </button>
          )}
          <button
            type="button"
            className={session === null && lastTake === null ? "settings-primary" : "settings-quiet"}
            aria-disabled={opening}
            onClick={() => !opening && setStep({ kind: "record", takeFound: false })}
          >
            {session === null && lastTake === null ? "Record a take" : "Record a new take"}
          </button>
          {resume.failure !== null && <span className="settings-note tone-warning">Not opened: {resume.failure}</span>}
        </div>
      </Card>
    );
  };

  return (
    <>
      <div className="settings-backdrop" onClick={requestClose} aria-hidden="true" />
      <div ref={dialogRef} tabIndex={-1} className="settings-modal glove-modal" role="dialog" aria-modal="true" aria-label="Controller–glove offset">
        <div className="settings-content">
          <header className="settings-content-header">
            <h3>Controller–glove offset</h3>
            {confirmingClose ? (
              <div className="wrap-up-discard" role="group" aria-label="Close with unfinished work?">
                {/* Only the clicks go with the dialog. A fit stays with the session on the backend, where the tool finds it again. */}
                <span role="alert">
                  {!unfitted
                    ? "Close without installing the fit? It stays on this station and can be continued."
                    : fitWaiting
                      ? "Discard the clicks that are not fitted? The fit stays on this station, not installed."
                      : "Discard the clicks that are not fitted?"}
                </span>
                <button
                  type="button"
                  className={unfitted ? "settings-danger" : "settings-quiet"}
                  onClick={() => {
                    setConfirmingClose(false);
                    onClose();
                  }}
                >
                  {unfitted ? "Discard" : "Close"}
                </button>
                <button ref={keepButton} type="button" className="settings-quiet" onClick={keepWorking}>
                  Keep working
                </button>
              </div>
            ) : (
              <button ref={closeButton} type="button" className="settings-quiet" onClick={requestClose}>
                Close
              </button>
            )}
          </header>
          <div className="settings-content-body">
            {closeRefused && takeHeld && (
              <p className="settings-note tone-warning glove-refusal" role="alert">
                {taking ? (
                  <>
                    A take is being recorded. Stop or discard it before closing.{" "}
                    {/* A backend that cannot end the take must not hold the operator in the dialog: the take is the
                        recorder's like any other, so the recording panel behind can still stop or discard it. */}
                    <button type="button" className="settings-quiet" title="The take keeps recording; end it from the recording panel." onClick={onClose}>
                      Close anyway
                    </button>
                  </>
                ) : (
                  // No way out is offered here: a start answers, or is given up, within the bound on a change.
                  "A take is starting. Wait for it, then stop or discard it before closing."
                )}
              </p>
            )}
            {missing !== null && <p className="settings-note settings-note--hint">{missing}</p>}
            {body()}
          </div>
        </div>
      </div>
    </>
  );
}
