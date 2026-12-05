// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The Ego Capture UI live recording strip: s/w/a/t controls plus `r` for New
 * batch, rendered as a SIBLING of the existing generic capture
 * tree/camera/status display -- never a separate page, tab, or its own copy
 * of that display. This is the live recording screen only; it collects the
 * operator name (a "Set operator" action, required before any recording
 * command is accepted) but does not select instruction modes/catalogs. It
 * also has no knowledge of whether the backend's own RecordingService
 * integration is connected -- that distinction belongs in docs/an MR
 * description, never a branch or banner in this component.
 *
 * This component owns the recording interaction state machine
 * (`recordingUiReducer`'s `phase`), driven by real command replies and the
 * backend's own observed snapshot. Every action's eligibility is computed
 * once by `computeEligibility` and used by both a control's disabled state
 * and its handler, so a stale click or shortcut can never slip past a
 * guard the button was showing.
 *
 * What became of the last take, and Recover and Discard for a take that is
 * waiting, are drawn by this component too, so they run through the same
 * state machine as every other command. On the page they are drawn above
 * the cameras (`outcomeSlot`), not in the dock.
 */

import { useCallback, useEffect, useReducer, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { createPortal } from "react-dom";
import { DiscardTakeDialog } from "./DiscardTakeDialog";
import { formatElapsed } from "./formatElapsed";
import { NO_CONTROL_TOKEN_REASON, NO_OPERATOR_REASON, computeEligibility, withOperatorGate } from "./recordingEligibility";
import { canMaskText, secretBoxProps } from "./secretBox";
import { MAX_TASK_DETAILS_CHARS } from "./recordingTypes";
import { INITIAL_RECORDING_UI_STATE, recordingUiReducer, type CommandPhase, type RecordingPhase } from "./recordingUiReducer";
import { pressAgainWords, pressTwiceWords, useSecondPress } from "./secondPress";
import { takeElapsedMs, takingData } from "./takeClock";
import { RecordingCommandUncertainError } from "./useCaptureSession";
import { useVoiceRecognition, type VoiceRecognitionStatus } from "./useVoiceRecognition";
import { parseVoicePhrase } from "./voiceCommands";
import { loadTaskCatalog as defaultLoadTaskCatalog, useTaskCatalog, type LoadTaskCatalog, type TaskCatalog } from "./taskCatalog";
import { TakeOutcomeArea } from "./TakeOutcomeBanner";
import type {
  PendingTake,
  RecordingActions,
  RecordingBatchIdentity,
  RecordingCommandResult,
  RecordingEpisodeIdentity,
  RecordingSnapshot,
} from "./recordingTypes";

// Kept importable from here: the status bar and the day's summary read it from this module.
export { formatElapsed };

export interface RecordingPanelProps {
  /** Authoritative recording facts; null until the backend's first push arrives. */
  recordingSnapshot: RecordingSnapshot | null;
  /** performance.now() at the instant `recordingSnapshot` was received --
   * the local basis `recordingSnapshot.currentEpisodeElapsedMs` (itself
   * monotonic but backend-clock-relative) is paired with to keep the
   * elapsed display ticking locally between snapshots. Null exactly when
   * `recordingSnapshot` is null. */
  recordingSnapshotReceivedAtMonotonic?: number | null;
  actions?: RecordingActions;
  /** The operator name attached to every outgoing recording command, or
   * null before one has ever been entered. Attribution only -- the
   * backend is the one real enforcement point; this just keeps the panel
   * from sending commands it already knows will be rejected. */
  operatorToken: string | null;
  setOperatorToken: (name: string) => void;
  /** The "New operator" action -- returns to requiring entry before any
   * further recording command, for a different person taking over. */
  clearOperatorToken: () => void;
  /** The control token attached to every outgoing recording command, or
   * null before one has been entered this tab -- the real credential (see
   * app.py's lifespan); without it the backend rejects every mutating
   * action outright. Kept in sessionStorage for this tab's session only
   * (see useCaptureSession.ts), never localStorage. */
  controlToken: string | null;
  setControlToken: (token: string) => void;
  /** Clears the entered control token -- disables this tab's future
   * commands until a new one is entered. */
  clearControlToken: () => void;
  /** Told whenever this panel's own interaction phase changes (including the in-flight "stopping"/"starting" ones the
   * backend's snapshot does not show until the command finishes), so the page can mirror it in its status bar. */
  onPhaseChange?: (phase: RecordingPhase) => void;
  /** How the task editor's catalog is fetched; tests inject a fake, the page uses the backend. */
  loadTaskCatalog?: LoadTaskCatalog;
  /** Settings owns keyboard and voice commands while its modal is open. */
  interactionBlocked?: boolean;
  /** Where the last take's outcome and the pending take's buttons are drawn: an element of the page above the
   * cameras. Null while that element is not mounted yet (nothing is drawn); left out, they are drawn in the panel. */
  outcomeSlot?: HTMLElement | null;
  /** Told when the question before a discard opens and closes, so the page can make everything behind it inert. */
  onModalChange?: (open: boolean) => void;
  /** Opens the day's summary, where every take that waits is listed. */
  onReviewEarlier?: () => void;
}

const PHASE_LABEL: Record<RecordingPhase, string> = {
  idle: "Idle",
  starting: "Starting…",
  recording: "Recording",
  // The take ended at the press: what the command still waits for is its sealing and its checks.
  stopping: "Saving…",
  discarding: "Discarding…",
  editingTask: "Editing task",
  savingTask: "Saving task…",
  restarting: "Restarting…",
  recovering: "Recovering…",
  discardingPending: "Discarding…",
  uncertain: "Outcome unknown…",
};

const VOICE_STATUS_LABEL: Record<VoiceRecognitionStatus, string> = {
  unsupported: "Voice: unsupported",
  disabled: "Voice: off",
  starting: "Voice: starting…",
  listening: "Voice: listening",
  error: "Voice: error",
};

/** Which visual treatment the phase badge gets -- purely presentational,
 * derived from the same real `ui.phase` the rest of the component already
 * uses, never a separate fabricated status. */
const PHASE_BADGE_VARIANT: Record<RecordingPhase, "idle" | "recording" | "busy" | "warning"> = {
  idle: "idle",
  starting: "busy",
  recording: "recording",
  stopping: "busy",
  discarding: "busy",
  editingTask: "idle",
  savingTask: "busy",
  restarting: "busy",
  recovering: "busy",
  discardingPending: "busy",
  uncertain: "warning",
};

/** The Ego Capture UI live recording strip. Does not render or own the generic
 * capture tree/camera display -- `App` mounts that once, as a permanent
 * sibling. */
export function RecordingPanel({
  recordingSnapshot,
  recordingSnapshotReceivedAtMonotonic = null,
  actions = {},
  operatorToken,
  setOperatorToken,
  clearOperatorToken,
  controlToken,
  setControlToken,
  clearControlToken,
  onPhaseChange,
  loadTaskCatalog = defaultLoadTaskCatalog,
  interactionBlocked: blockedByPage = false,
  outcomeSlot,
  onModalChange,
  onReviewEarlier,
}: RecordingPanelProps) {
  const [ui, dispatch] = useReducer(recordingUiReducer, INITIAL_RECORDING_UI_STATE);
  useEffect(() => {
    onPhaseChange?.(ui.phase);
  }, [ui.phase, onPhaseChange]);
  // The pending take the operator asked to discard and has not answered the question about yet.
  const [discardQuestion, setDiscardQuestionState] = useState<PendingTake | null>(null);
  /** Open the question about `take`, or close it with null. The page is told in the same update, not from an
   * effect afterwards: when the question closes, the page behind must already take input again, or focus could
   * not go back to the button that asked. */
  const setDiscardQuestion = useCallback(
    (take: PendingTake | null) => {
      setDiscardQuestionState(take);
      onModalChange?.(take !== null);
    },
    [onModalChange],
  );
  // A panel that goes away with its question open must not leave the page inert. Only on unmount: the latest
  // callback is read through a ref, so a new callback from the page is never told "closed" for an open question.
  const onModalChangeRef = useRef(onModalChange);
  useEffect(() => {
    onModalChangeRef.current = onModalChange;
  }, [onModalChange]);
  useEffect(() => () => onModalChangeRef.current?.(false), []);
  // The question is a dialog of this panel's own: it suspends the shortcuts and voice commands at once, without
  // waiting for the page to hear of it.
  const interactionBlocked = blockedByPage || discardQuestion !== null;
  // The pending take the last Recover or Discard was sent for, so the backend's answer is shown beside that take.
  const [commandTake, setCommandTake] = useState<string | null>(null);
  const [operatorDraft, setOperatorDraft] = useState(operatorToken ?? "");
  // What is typed into the control token's box stays in the box: kept in state it would be written into the
  // page's markup. Only whether anything is typed is state, for the button beside it.
  const controlBoxRef = useRef<HTMLInputElement | null>(null);
  const [controlTyped, setControlTyped] = useState(false);
  const [maskedBox] = useState(() => canMaskText());
  // The box is on the page only while no token is entered, so one that comes back after the token was cleared
  // (from here or from outside) is a new, empty box by itself. What does not follow by itself is the button
  // beside it: "something is typed" is this panel's state and outlives the box, so it is put back here.
  useEffect(() => {
    if (controlToken === null) setControlTyped(false);
  }, [controlToken]);
  /** Hand the typed control token over and empty its box; a box that holds only spaces sets nothing. */
  const enterControlToken = () => {
    const box = controlBoxRef.current;
    if (box === null || box.value.trim() === "") return;
    const typed = box.value;
    // Emptied before it is handed on, so the token is in the box no longer than it takes to set it.
    box.value = "";
    setControlTyped(false);
    setControlToken(typed);
  };
  // Prefills the DRAFT (never commits) from the configured default once to an untouched entry,
  // preserving user edits/clearing -- and only when the station opted in (off by default): the
  // operator still has to press "Set operator" either way, this only saves them typing the name.
  const operatorDraftTouchedRef = useRef(false);
  const defaultOperatorAppliedRef = useRef(false);
  useEffect(() => {
    if (defaultOperatorAppliedRef.current || operatorDraftTouchedRef.current) return;
    if (!recordingSnapshot?.autoFillOperatorName) return;
    const defaultOperator = recordingSnapshot?.defaultOperator ?? null;
    if (defaultOperator === null) return;
    defaultOperatorAppliedRef.current = true;
    if (operatorToken === null) setOperatorDraft(defaultOperator);
  }, [recordingSnapshot, operatorToken]);
  const baseEligibility = computeEligibility(recordingSnapshot, actions, ui.phase);
  // Every handler below (and so every keyboard shortcut, which calls the
  // same handlers) already gates on `eligibility.X.allowed` -- overriding
  // it here once, rather than re-checking `operatorToken`/`controlToken` at each call
  // site, is what makes "including keyboard shortcuts" automatic. The
  // backend enforces this independently and is the real authority; this
  // is just not sending a command it already knows will be rejected.
  const eligibility = withOperatorGate(baseEligibility, operatorToken, controlToken);
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Reconciles `phase` with the backend's own observation -- covers this
  // viewer's own just-applied command, another viewer's command, and
  // resolving "uncertain" once a real snapshot confirms current state. The
  // reducer itself ignores this while a command of THIS viewer's own is
  // genuinely still in flight (see SNAPSHOT_OBSERVED's own doc).
  useEffect(() => {
    if (recordingSnapshot === null) return;
    dispatch({
      type: "SNAPSHOT_OBSERVED",
      recording: recordingSnapshot.episodePhase === "RECORDING",
      taskText: recordingSnapshot.taskText,
      taskDetails: recordingSnapshot.taskDetails,
    });
  }, [recordingSnapshot]);

  // Mirrors the latest prop for callbacks below, updated by the effect
  // above on every render this component actually commits -- a prop
  // change this component was mid-editingTask/mid-command for (and so
  // ignored, see SNAPSHOT_OBSERVED's own doc) must still be the fact used
  // once that phase actually settles, not whatever was true when it began.
  const recordingSnapshotRef = useRef(recordingSnapshot);
  useEffect(() => {
    recordingSnapshotRef.current = recordingSnapshot;
  }, [recordingSnapshot]);

  // Forces a re-render once a second while an episode is actually running
  // (a real backend fact, not local phase) so the elapsed-time display
  // below keeps advancing; releases its interval the moment it isn't.
  const [, forceTick] = useReducer((n: number) => n + 1, 0);
  const takeRuns = takingData(recordingSnapshot);
  useEffect(() => {
    if (!takeRuns) return;
    const id = setInterval(forceTick, 1000);
    return () => clearInterval(id);
  }, [takeRuns]);

  /** The one execution path for every command this component sends: marks
   * the matching transient phase, awaits the real reply, and applies its
   * real outcome to the reducer -- a resolved accept/reject is confident,
   * while a timeout/disconnect (RecordingCommandUncertainError) is
   * genuinely unknown and never treated as a confident rejection. A
   * command only ever has one outstanding instance (eligibility blocks
   * re-entry), so a resolved promise is always the correlated reply for
   * this exact call; no post-hoc identity re-check is needed or
   * performed. `take` names the pending take a Recover or Discard is for. */
  const runCommand = useCallback(async (phase: CommandPhase, run: () => Promise<RecordingCommandResult> | undefined, take: string | null = null) => {
    setCommandTake(take);
    dispatch({ type: "COMMAND_STARTED", phase });
    let result: RecordingCommandResult | undefined;
    let error: unknown;
    try {
      result = await run();
    } catch (err) {
      error = err;
    }
    if (!mountedRef.current) return;
    if (error instanceof RecordingCommandUncertainError) {
      dispatch({ type: "COMMAND_UNKNOWN", feedback: error.message });
      return;
    }
    // The latest known fact at settle time -- not necessarily from this
    // command's own reply, see COMMAND_REJECTED's own doc.
    const recording = recordingSnapshotRef.current?.episodePhase === "RECORDING";
    if (error !== undefined) {
      dispatch({ type: "COMMAND_REJECTED", feedback: error instanceof Error ? error.message : "request failed", recording });
      return;
    }
    if (result === undefined) {
      dispatch({ type: "COMMAND_REJECTED", feedback: "no handler available for this action yet", recording });
      return;
    }
    if (result.outcome === "rejected") {
      dispatch({ type: "COMMAND_REJECTED", feedback: result.reason ?? "rejected", recording });
      return;
    }
    dispatch({ type: "COMMAND_SUCCEEDED" });
  }, []);

  const batchId = recordingSnapshot?.batchId ?? null;
  const episodeId = recordingSnapshot?.currentEpisodeId ?? null;

  // Whether the last start this page sent was accepted: a press kept for that take is sent to no other.
  const ownStartAccepted = useRef(false);
  const handleStart = useCallback(() => {
    if (!eligibility.startEpisode.allowed || batchId === null) return;
    const target: RecordingBatchIdentity = { batchId };
    ownStartAccepted.current = false;
    void runCommand("starting", () =>
      actions.onStartEpisode?.(target).then((result) => {
        ownStartAccepted.current = result.outcome === "ok";
        return result;
      }),
    );
  }, [eligibility, batchId, actions, runCommand]);

  // The take runs from the press, and the page says REC, while the start command is still unanswered: the
  // backend takes no second command until then. A Stop or a Discard pressed in that window is kept and sent as
  // soon as the start is answered, so that no press on a take shown as recording is lost. The first press is
  // the one kept, as on a take whose start is answered: there the first command is under way when the second
  // key is pressed, and the second does nothing.
  const [afterStart, setAfterStart] = useState<"stop" | "discard" | null>(null);
  const heldForStart = ui.phase === "starting" && takingData(recordingSnapshot) && operatorToken !== null && controlToken !== null;

  const handleStopSave = useCallback(() => {
    if (heldForStart) {
      setAfterStart((kept) => kept ?? "stop");
      return;
    }
    if (!eligibility.stopEpisode.allowed || batchId === null || episodeId === null) return;
    const target: RecordingEpisodeIdentity = { batchId, episodeId };
    void runCommand("stopping", () => actions.onStopEpisode?.(target));
  }, [heldForStart, eligibility, batchId, episodeId, actions, runCommand]);

  // The `a` shortcut and Discard button both act directly, with no confirmation dialog.
  const handleDiscard = useCallback(() => {
    if (heldForStart) {
      setAfterStart((kept) => kept ?? "discard");
      return;
    }
    if (!eligibility.discardEpisode.allowed || batchId === null || episodeId === null) return;
    const target: RecordingEpisodeIdentity = { batchId, episodeId };
    void runCommand("discarding", () => actions.onDiscardEpisode?.(target));
  }, [heldForStart, eligibility, batchId, episodeId, actions, runCommand]);

  // Sends the Stop or the Discard that was pressed before the start was answered. A start that was refused
  // after all left no take, so the press is dropped with it, also when another take is being recorded by then
  // (one a calibration tool or another page started): the press was not made on that one.
  useEffect(() => {
    if (afterStart === null || ui.phase === "starting") return;
    if (ui.phase !== "recording" || !ownStartAccepted.current) {
      setAfterStart(null);
      return;
    }
    const allowed = afterStart === "stop" ? eligibility.stopEpisode.allowed : eligibility.discardEpisode.allowed;
    // The snapshot that names the take may arrive a moment after the answer: the press waits for it.
    if (!allowed || episodeId === null) return;
    setAfterStart(null);
    if (afterStart === "stop") handleStopSave();
    else handleDiscard();
  }, [afterStart, ui.phase, eligibility, episodeId, handleStopSave, handleDiscard]);

  // While idle only -- never implicitly discards an active take. Success
  // applies the fresh batch identity/context via the next observed
  // snapshot; rejection (e.g. a second tab's concurrent request against
  // the now-stale id) preserves the existing batch and shows the reason.
  // What the batch is (real, or practice) is chosen here, as it starts, and by nothing afterwards. New batch
  // and the `r` key start a batch of the kind the one before it was, so that no single press ends practice;
  // the practice button starts practice, and ending it is a button of its own that asks first.
  const inPractice = recordingSnapshot?.practice === true;
  const [endingPractice, setEndingPractice] = useState(false);
  const startBatch = useCallback(
    (practice: boolean) => {
      if (!eligibility.newBatch.allowed || batchId === null) return;
      const target: RecordingBatchIdentity = { batchId };
      void runCommand("restarting", () => actions.onNewBatch?.(target, practice));
    },
    [eligibility, batchId, actions, runCommand],
  );
  const handleNewBatch = useCallback(() => startBatch(inPractice), [startBatch, inPractice]);
  const handleNewPracticeBatch = useCallback(() => startBatch(true), [startBatch]);
  const confirmEndPractice = useCallback(() => {
    setEndingPractice(false);
    startBatch(false);
  }, [startBatch]);
  // The question belongs to the practice batch it was asked in: once the batch is a real one it is gone.
  useEffect(() => {
    if (!inPractice) setEndingPractice(false);
  }, [inPractice]);

  // Recover and Discard of a pending take, of the open session or of an earlier one. "ok" only says the step
  // ran: what became of the take arrives in the snapshot and is shown as the last result.
  const handleRecoverPending = useCallback(
    (take: PendingTake) => {
      if (!eligibility.resolvePending.allowed || batchId === null || !take.recoverable) return;
      const target: RecordingEpisodeIdentity = { batchId, episodeId: take.episodeId };
      void runCommand("recovering", () => actions.onRecoverPending?.(target), take.episodeId);
    },
    [eligibility, batchId, actions, runCommand],
  );

  // Discard removes recorded media for good, so the button only asks; the answer sends the command.
  const askDiscardPending = useCallback(
    (take: PendingTake) => {
      if (eligibility.resolvePending.allowed && take.discardable) setDiscardQuestion(take);
    },
    [eligibility, setDiscardQuestion],
  );

  const confirmDiscardPending = useCallback(() => {
    const take = discardQuestion;
    setDiscardQuestion(null);
    if (take === null || !eligibility.resolvePending.allowed || batchId === null) return;
    const target: RecordingEpisodeIdentity = { batchId, episodeId: take.episodeId };
    void runCommand("discardingPending", () => actions.onDiscardPending?.(target), take.episodeId);
  }, [discardQuestion, setDiscardQuestion, eligibility, batchId, actions, runCommand]);

  // Another viewer can resolve the take while the question is open: there is then nothing left to ask about.
  useEffect(() => {
    if (discardQuestion !== null && recordingSnapshot?.pendingTakes.some((take) => take.episodeId === discardQuestion.episodeId) !== true) {
      setDiscardQuestion(null);
    }
  }, [discardQuestion, setDiscardQuestion, recordingSnapshot]);

  const beginTaskEdit = useCallback(() => {
    if (!eligibility.taskEdit.allowed) return;
    dispatch({
      type: "BEGIN_TASK_EDIT",
      currentText: recordingSnapshot?.taskText ?? "",
      currentDetails: recordingSnapshot?.taskDetails ?? "",
      currentBatchId: batchId,
    });
  }, [eligibility, recordingSnapshot, batchId]);

  const cancelTaskEdit = useCallback(() => {
    dispatch({ type: "CANCEL_TASK_EDIT", recording: recordingSnapshotRef.current?.episodePhase === "RECORDING" });
  }, []);

  const submitTaskEdit = useCallback(() => {
    if (ui.phase !== "editingTask") return;
    // New operator/control token can clear while the editor is still open
    // (phase stays "editingTask" either way) -- without these, Save/Enter
    // would still send the command with no operator or no credential.
    if (operatorToken === null) return;
    if (controlToken === null) return;
    if (batchId === null) {
      void runCommand("savingTask", () => Promise.resolve({ outcome: "rejected", reason: "No open batch to save to yet" }));
      return;
    }
    const target: RecordingBatchIdentity = { batchId };
    const text = ui.taskDraft;
    const details = ui.detailsDraft;
    void runCommand("savingTask", () => actions.onSetTask?.(target, text, details));
  }, [ui.phase, ui.taskDraft, ui.detailsDraft, batchId, actions, runCommand, operatorToken, controlToken]);

  // --- Voice commands: a continuously-listening alternative to the s/w/a/t/r
  // shortcuts and the inline task editor above, never a second command path
  // -- every branch below ends by calling one of the SAME guarded handlers
  // (or dispatching the SAME reducer actions) the buttons/keyboard shortcuts
  // already use. See voiceCommands.ts for the fixed phrase grammar and
  // useVoiceRecognition.ts for the recognizer lifecycle this wraps.
  const [voiceFeedback, setVoiceFeedback] = useState<string | null>(null);
  const uiPhaseRef = useRef(ui.phase);
  useEffect(() => {
    uiPhaseRef.current = ui.phase;
  }, [ui.phase]);

  // The batch/episode a voice command should act on is bound once PER
  // UTTERANCE, at its first interim observation (see useVoiceRecognition's
  // onUtteranceStart) -- never read fresh only at final-result time, which
  // could already be a different, later batch/episode than what was live
  // when the operator actually spoke.
  // "invalid" means a SECOND utterance started before the first one's final
  // result was consumed -- overlapping utterances can't be safely
  // attributed, so this marks the binding unusable rather than silently
  // overwriting it with the second utterance's own target. The hook's own
  // pending-interim tracking now fires onUtteranceStart at most once per
  // utterance (not once per interim result index), so this branch should be
  // unreachable in practice; kept as a cheap defensive backstop.
  const utteranceTargetRef = useRef<{ batchId: string | null; episodeId: string | null } | "invalid" | null>(null);
  const handleUtteranceStart = useCallback(() => {
    if (interactionBlocked) return;
    utteranceTargetRef.current =
      utteranceTargetRef.current !== null
        ? "invalid"
        : { batchId: recordingSnapshotRef.current?.batchId ?? null, episodeId: recordingSnapshotRef.current?.currentEpisodeId ?? null };
  }, [interactionBlocked]);
  // Opening Settings retires an utterance that might otherwise finish after the dialog closes.
  useEffect(() => {
    if (interactionBlocked) utteranceTargetRef.current = null;
  }, [interactionBlocked]);
  // A recognizer SESSION boundary (initial enable, or any restart-after-end/disable/error) always
  // clears a leftover unfinished binding -- without this, an utterance that began but never
  // reached a final result before the session ended (e.g. Space disabled voice mid-utterance)
  // would still look "unconsumed" to the NEXT session's first onUtteranceStart, which would then
  // mark ITS OWN binding "invalid" and reject the first real command after re-enabling.
  const handleSessionStart = useCallback(() => {
    utteranceTargetRef.current = null;
  }, []);

  /** For an action whose target is the current batch/episode: the live
   * batch/episode if the bound-at-utterance-start target was actually
   * captured AND still matches it, or "reject" otherwise -- a missing
   * binding (no onUtteranceStart ever fired for this utterance), an
   * overlapping/invalid one, or a genuine mismatch are all treated the
   * same way: the caller must ask the operator to repeat the command, never
   * silently fall back to whatever is current now. Always consumes
   * (clears) the binding -- one utterance, one target, never reused by a
   * later unrelated command. */
  function resolveUtteranceTarget(): { batchId: string; episodeId: string | null } | "reject" {
    const bound = utteranceTargetRef.current;
    utteranceTargetRef.current = null;
    if (bound === null || bound === "invalid") return "reject";
    const live = { batchId: recordingSnapshotRef.current?.batchId ?? null, episodeId: recordingSnapshotRef.current?.currentEpisodeId ?? null };
    if (bound.batchId !== live.batchId || bound.episodeId !== live.episodeId || live.batchId === null) return "reject";
    return { batchId: live.batchId, episodeId: live.episodeId };
  }

  const handleVoiceResult = useCallback(
    (rawText: string) => {
      if (interactionBlocked) {
        utteranceTargetRef.current = null;
        return;
      }
      const intent = parseVoicePhrase(rawText);

      if (intent?.kind === "stopListening") {
        setVoiceFeedback(null);
        voiceToggle();
        utteranceTargetRef.current = null;
        return;
      }

      const phase = uiPhaseRef.current;

      if (intent === null) {
        // Never echoes the raw transcript: with an always-on mic, this is as likely to be nearby
        // conversation picked up by the recognizer as an actual misheard command, and displaying
        // it on the station screen would leak whatever was overheard.
        setVoiceFeedback("Not recognized.");
        utteranceTargetRef.current = null;
        return;
      }

      const busyWithTaskEdit = phase === "editingTask" || phase === "savingTask";

      switch (intent.kind) {
        case "record": {
          if (busyWithTaskEdit) {
            setVoiceFeedback("Finish or cancel the task edit first.");
            utteranceTargetRef.current = null;
            return;
          }
          // Consume the binding even when ineligible, so the next utterance starts fresh; report
          // unmet prerequisites (real reasons repeating can't fix) before asking for a repeat.
          const target = resolveUtteranceTarget();
          if (!eligibility.startEpisode.allowed) {
            setVoiceFeedback(eligibility.startEpisode.reason ?? "Cannot start recording right now.");
            return;
          }
          if (target === "reject") {
            setVoiceFeedback("Voice command target is unknown or changed -- please repeat.");
            return;
          }
          setVoiceFeedback(null);
          handleStart();
          return;
        }
        case "stop": {
          if (busyWithTaskEdit) {
            setVoiceFeedback("Finish or cancel the task edit first.");
            utteranceTargetRef.current = null;
            return;
          }
          const target = resolveUtteranceTarget();
          if (!eligibility.stopEpisode.allowed) {
            setVoiceFeedback(eligibility.stopEpisode.reason ?? "Nothing is currently recording.");
            return;
          }
          if (target === "reject") {
            setVoiceFeedback("Voice command target is unknown or changed -- please repeat.");
            return;
          }
          setVoiceFeedback(null);
          handleStopSave();
          return;
        }
        case "discard": {
          if (busyWithTaskEdit) {
            setVoiceFeedback("Finish or cancel the task edit first.");
            utteranceTargetRef.current = null;
            return;
          }
          const target = resolveUtteranceTarget();
          if (!eligibility.discardEpisode.allowed) {
            setVoiceFeedback(eligibility.discardEpisode.reason ?? "Nothing is currently recording.");
            return;
          }
          if (target === "reject") {
            setVoiceFeedback("Voice command target is unknown or changed -- please repeat.");
            return;
          }
          // A plain, synchronous browser confirm -- not a second spoken command. It blocks the
          // entire page's JS until dismissed, so nothing (including recordingSnapshotRef) can
          // change while it's open -- a post-close re-check against the live snapshot here would
          // always trivially pass and isn't real protection. handleDiscard() calls the same
          // guarded handler the Discard button uses, which the backend's own exact-episode check
          // (recording_session.py) rejects outright if the target has genuinely gone stale by the
          // time the command actually reaches it.
          if (!window.confirm("Discard this take?")) {
            setVoiceFeedback("Discard cancelled.");
            return;
          }
          setVoiceFeedback(null);
          handleDiscard();
          return;
        }
        case "task":
          utteranceTargetRef.current = null;
          if (phase === "idle") {
            if (!eligibility.taskEdit.allowed) {
              setVoiceFeedback(eligibility.taskEdit.reason ?? "Task editing is not available.");
              return;
            }
            setVoiceFeedback(null);
            dispatch({
              type: "BEGIN_TASK_EDIT",
              currentText: intent.text,
              currentDetails: recordingSnapshotRef.current?.taskDetails ?? "",
              currentBatchId: batchId,
            });
          } else if (phase === "editingTask") {
            setVoiceFeedback(null);
            dispatch({ type: "UPDATE_TASK_DRAFT", value: intent.text });
          } else {
            setVoiceFeedback("Cannot edit task right now.");
          }
          return;
        case "saveTask":
          utteranceTargetRef.current = null;
          if (phase !== "editingTask") {
            setVoiceFeedback("No task edit in progress to save.");
            return;
          }
          setVoiceFeedback(null);
          submitTaskEdit();
          return;
        case "cancelTask":
          utteranceTargetRef.current = null;
          if (phase !== "editingTask") {
            setVoiceFeedback("No task edit in progress to cancel.");
            return;
          }
          setVoiceFeedback(null);
          cancelTaskEdit();
          return;
      }
    },
    // voiceToggle is intentionally omitted here: it's declared right after this callback
    // (useVoiceRecognition needs this callback to construct it), but its identity is stable
    // across renders (see useVoiceRecognition's own useCallback), so omitting it from these deps
    // never leaves a stale closure.
    [interactionBlocked, eligibility, batchId, handleStart, handleStopSave, handleDiscard, submitTaskEdit, cancelTaskEdit],
  );

  const { status: voiceStatus, enabled: voiceEnabled, toggle: voiceToggle, errorMessage: voiceErrorMessage } = useVoiceRecognition(handleVoiceResult, {
    onUtteranceStart: handleUtteranceStart,
    onSessionStart: handleSessionStart,
  });

  // Space toggles voice mode globally -- independent of ui.phase (unlike the
  // s/w/a/t/r shortcut listener below, which is deliberately disabled while
  // editingTask/savingTask): the keydown listener itself isn't gated on
  // phase, so Space can still toggle voice mode while the task editor is
  // open PROVIDED focus isn't actually in the editor's own input (which it
  // normally is right after opening it, via its own autoFocus -- in that
  // case Space types a space character into the draft instead, exactly
  // like any other text-entry control below). Skipped while focus is in a
  // text-entry control or any element that natively responds to Space
  // (a button, a `<summary>`, or anything with role="button"), so normal
  // page interaction and activation of a focused control are never
  // hijacked. Also skipped entirely when voice isn't supported in this
  // browser -- there is no toggle to flip and no reason shown, so
  // swallowing Space here would be pure interference.
  useEffect(() => {
    // Modal ownership does not depend on where the browser left focus.
    if (interactionBlocked) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== " " || event.repeat || event.altKey || event.ctrlKey || event.metaKey) return;
      if (voiceStatus === "unsupported") return;
      if (focusOwnedByInput() || (document.activeElement?.closest("button, summary, [role='button']") ?? null) !== null) return;
      voiceToggle();
      event.preventDefault();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [interactionBlocked, voiceToggle, voiceStatus]);


  // A take is started by key with S pressed twice in quick succession, by the rule the calibration tools start
  // theirs by (`secondPress.ts`): a take started by a stray key has to be discarded. The first press starts
  // nothing and is forgotten when its time runs out, or when Record stops being available meanwhile: a dialog
  // opens, the task editor opens, or the recorder would refuse the start.
  const startByKeyAvailable = !interactionBlocked && eligibility.startEpisode.allowed && ui.phase !== "editingTask" && ui.phase !== "savingTask";
  const { waiting: startWaits, press: pressStart } = useSecondPress(startByKeyAvailable);

  // Buttons and shortcuts call the same guarded handlers above; this
  // listener only decides whether a shortcut is allowed to fire at all
  // right now (focus ownership), not whether the action itself is allowed
  // (each handler re-checks that through `eligibility`). The inline task
  // editor owns Enter/Escape itself, so this listener is skipped entirely
  // while it is open.
  useEffect(() => {
    // Modal ownership does not depend on where the browser left focus.
    if (interactionBlocked) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.repeat || event.altKey || event.ctrlKey || event.metaKey) return;
      if (ui.phase === "editingTask" || ui.phase === "savingTask" || focusOwnedByInput()) return;
      switch (event.key) {
        case "s":
          // Only the second press of a pair starts; the handler asks the recorder's own rule again then.
          if (pressStart(event)) handleStart();
          break;
        case "w":
          handleStopSave();
          break;
        case "a":
          handleDiscard();
          break;
        case "t":
          beginTaskEdit();
          break;
        case "r":
          handleNewBatch();
          break;
        default:
          return;
      }
      event.preventDefault();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [interactionBlocked, ui.phase, handleStart, handleStopSave, handleDiscard, beginTaskEdit, handleNewBatch, pressStart]);

  // Live elapsed = the backend's own monotonic figure as of its snapshot,
  // plus local time elapsed since THIS browser received that snapshot --
  // never a shared wall-clock basis, so it stays correct under clock
  // drift. Once idle again, the most recently finished episode's frozen
  // duration stays visible rather than the display just vanishing.
  const elapsedMs = takeElapsedMs(recordingSnapshot, recordingSnapshotReceivedAtMonotonic) ?? recordingSnapshot?.lastResult?.durationMs ?? null;
  const taskEditBatchChanged = ui.taskEditBatchId !== null && batchId !== null && ui.taskEditBatchId !== batchId;
  const editingTask = ui.phase === "editingTask" || ui.phase === "savingTask";
  // The operator's catalog, fetched when the editor opens. A preselected task fills an empty draft once, so a
  // station with a standing task needs one keypress (Enter) instead of a retype; an existing task is left alone.
  const taskCatalog = useTaskCatalog(editingTask, loadTaskCatalog);
  useEffect(() => {
    if (ui.phase !== "editingTask" || taskCatalog?.preselected == null || ui.taskDraft !== "") return;
    dispatch({ type: "UPDATE_TASK_DRAFT", value: taskCatalog.preselected.instruction });
    // Only the arrival of the catalog or the opening of the editor should prefill; typing must not re-trigger it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [taskCatalog, ui.phase]);
  // `ui.phase` is this component's own interaction state machine, which
  // has no RECOVERY_REQUIRED value of its own -- with no command in
  // flight it reads "idle" even while the backend has a genuinely
  // interrupted take retained and blocking Record. Without this, the
  // panel showed "Idle" with no persistent indication that a take waits.
  const practiceBatch = inPractice;
  // The recorder holds the take's data from the press that started it, while the start is still being answered:
  // the take is shown as recording from then. A start that is refused after all comes back as a rejection, and
  // the panel returns to what the backend then says.
  const shownPhase: RecordingPhase = ui.phase === "starting" && takeRuns ? "recording" : ui.phase;
  const statusLabel =
    ui.phase === "idle" && recordingSnapshot?.episodePhase === "RECOVERY_REQUIRED"
      ? "Recovery required"
      : ui.phase === "idle" && recordingSnapshot?.currentEpisodeEnding === true
        ? "Stopping…" // another browser's take, stopped and being finished
        : PHASE_LABEL[shownPhase];

  // The backend's answer to a refused Recover or Discard belongs beside the take it was for, where the operator
  // pressed the button; when that take is no longer shown, it falls back to the panel's own feedback line.
  const takeShown = commandTake !== null && recordingSnapshot?.pendingTakes.some((take) => take.episodeId === commandTake) === true;
  const outcomeArea = (
    <TakeOutcomeArea
      snapshot={recordingSnapshot}
      commands={{
        blockedReason: eligibility.resolvePending.reason,
        busy:
          commandTake !== null && (ui.phase === "recovering" || ui.phase === "discardingPending")
            ? { episodeId: commandTake, action: ui.phase === "recovering" ? "recover" : "discard" }
            : null,
        feedback: takeShown && ui.feedback !== null ? { episodeId: commandTake, text: ui.feedback } : null,
        onRecover: handleRecoverPending,
        onDiscard: askDiscardPending,
      }}
      onReviewEarlier={onReviewEarlier}
    />
  );

  return (
    <section className="recording-panel" aria-label="Ego Capture UI episode recording">
      {outcomeSlot === undefined ? outcomeArea : outcomeSlot !== null && createPortal(outcomeArea, outcomeSlot)}
      {/* Outside the page's own tree: everything in that tree is inert while the question is open. */}
      {discardQuestion !== null &&
        createPortal(<DiscardTakeDialog take={discardQuestion} onDiscard={confirmDiscardPending} onKeep={() => setDiscardQuestion(null)} />, document.body)}
      <div className="recording-panel-header">
        <h2 className="recording-panel-title">Recording</h2>
        <span className={`recording-phase-badge recording-phase-badge--${PHASE_BADGE_VARIANT[shownPhase]}`}>
          {PHASE_BADGE_VARIANT[shownPhase] === "recording" && <span className="recording-phase-dot" aria-hidden="true" />}
          {PHASE_LABEL[shownPhase]}
        </span>
      </div>
      <div className="recording-controls">
        {operatorToken === null ? (
          <form
            className="recording-operator-entry"
            onSubmit={(event) => {
              event.preventDefault();
              const name = operatorDraft.trim();
              if (name !== "") setOperatorToken(name);
            }}
          >
            <label htmlFor="recording-operator-input">Operator</label>
            <div className="recording-operator-row">
              <input
                id="recording-operator-input"
                type="text"
                value={operatorDraft}
                onChange={(event) => {
                  operatorDraftTouchedRef.current = true;
                  setOperatorDraft(event.target.value);
                }}
                placeholder="Enter your name to enable recording"
                autoComplete="off"
                maxLength={128}
              />
              <button type="submit" className="recording-button recording-button--secondary" disabled={operatorDraft.trim() === ""}>
                Set operator
              </button>
            </div>
          </form>
        ) : (
          <p className="recording-operator-current">
            Operator: {operatorToken}
            <button
              type="button"
              className="recording-button recording-button--secondary recording-button--small"
              onClick={() => {
                operatorDraftTouchedRef.current = true;
                setOperatorDraft("");
                clearOperatorToken();
              }}
            >
              New operator
            </button>
          </p>
        )}
        {controlToken === null ? (
          // Not a form element and not a password box: a browser would take those for a login and offer to save
          // the token, which with a signed-in profile leaves the station.
          <div className="recording-control-token-entry">
            {/* The box's id says nothing of what it holds: a password manager reads ids as it reads names. */}
            <label htmlFor="recording-control-entry">Control token</label>
            <div className="recording-control-token-row">
              <input
                id="recording-control-entry"
                ref={controlBoxRef}
                {...secretBoxProps(maskedBox)}
                onChange={(event) => setControlTyped(event.target.value.trim() !== "")}
                onKeyDown={(event) => {
                  // Enter sets the token, as it did when this was a form. An Enter that confirms an input
                  // method's composition belongs to the composition and sets nothing.
                  if (event.key === "Enter") {
                    if (event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229) return;
                    event.preventDefault();
                    enterControlToken();
                  }
                }}
                placeholder="Enter control token"
              />
              <button type="button" className="recording-button recording-button--secondary" disabled={!controlTyped} onClick={enterControlToken}>
                Set control token
              </button>
            </div>
            <p className="recording-control-token-help">Use the token shown in the backend console.</p>
          </div>
        ) : (
          <p className="recording-control-token-current">
            Control token entered
            <button
              type="button"
              className="recording-button recording-button--secondary recording-button--small"
              onClick={() => {
                clearControlToken();
              }}
            >
              Clear
            </button>
          </p>
        )}
        {/* Standing for as long as the batch is a practice batch, so that no real data is recorded into it by
            mistake. */}
        {practiceBatch && (
          <PracticeBatchChip
            asking={endingPractice}
            held={eligibility.newBatch.allowed ? null : (eligibility.newBatch.reason ?? null)}
            onAsk={() => setEndingPractice(true)}
            onConfirm={confirmEndPractice}
            onStay={() => setEndingPractice(false)}
          />
        )}
        <p className="recording-status">
          <span className="recording-status-phase">{statusLabel}</span>
          <span className="recording-status-fact">
            Episode: {recordingSnapshot === null ? "—" : (recordingSnapshot.currentEpisodeId ?? "none")}
          </span>
          {/* The batch's own count, which starts again with every batch. In a practice batch it counts practice
              takes, and says so: none of them is data that is delivered. */}
          <span className="recording-status-fact">
            {practiceBatch ? "Practice takes saved" : "Saved"}: {recordingSnapshot?.savedCount ?? "—"}
          </span>
          {elapsedMs !== null && <span className="recording-status-fact recording-status-elapsed">Elapsed: {formatElapsed(elapsedMs)}</span>}
          <span className="recording-status-task">
            Task: {recordingSnapshot === null ? "—" : recordingSnapshot.taskText || "unset"}
          </span>
          {recordingSnapshot !== null && recordingSnapshot.taskDetails !== "" && (
            <span className="recording-status-details">Description: {recordingSnapshot.taskDetails}</span>
          )}
        </p>
        {voiceStatus !== "unsupported" && (
          <p className="recording-voice-status">
            <button
              type="button"
              className="recording-button recording-button--secondary recording-button--small"
              onClick={voiceToggle}
              aria-pressed={voiceEnabled}
            >
              {VOICE_STATUS_LABEL[voiceStatus]} (<kbd>space</kbd>)
            </button>
            {voiceErrorMessage !== null ? (
              <span className="recording-voice-feedback recording-voice-feedback--error" role="status">
                {voiceErrorMessage}
              </span>
            ) : (
              voiceFeedback !== null && (
                <span className="recording-voice-feedback" role="status">
                  {voiceFeedback}
                </span>
              )
            )}
          </p>
        )}
        <div className="recording-actions recording-actions--primary">
          <button
            type="button"
            className="recording-button recording-button--record"
            onClick={handleStart}
            disabled={!eligibility.startEpisode.allowed}
            title={eligibility.startEpisode.reason ?? undefined}
          >
            Record (<kbd>s</kbd>)
          </button>
          <button
            type="button"
            className="recording-button recording-button--stop"
            onClick={handleStopSave}
            disabled={!eligibility.stopEpisode.allowed && !heldForStart}
            title={heldForStart ? undefined : (eligibility.stopEpisode.reason ?? undefined)}
          >
            Stop/Save (<kbd>w</kbd>)
          </button>
          <button
            type="button"
            className="recording-button recording-button--discard"
            onClick={handleDiscard}
            disabled={!eligibility.discardEpisode.allowed && !heldForStart}
            title={heldForStart ? undefined : (eligibility.discardEpisode.reason ?? undefined)}
          >
            Discard (<kbd>a</kbd>)
          </button>
        </div>
        {/* Under the three buttons: the key is shown once in Record, so its two presses are said here, and while
            a first press waits for its second the same line says so, so that nothing moves. */}
        {afterStart !== null ? (
          <p className="recording-feedback recording-press-again" role="status">
            {afterStart === "stop" ? "Stop pressed: the take is saved as soon as it has started." : "Discard pressed: the take is discarded as soon as it has started."}
          </p>
        ) : startWaits ? (
          <p className="recording-feedback recording-press-again" role="status">
            {pressAgainWords("to start")}
          </p>
        ) : (
          <p className="recording-press-twice">{pressTwiceWords("to start")}</p>
        )}
        <div className="recording-actions-divider" />
        <div className="recording-actions recording-actions--secondary">
          {!editingTask ? (
            <button
              type="button"
              className="recording-button recording-button--secondary"
              onClick={beginTaskEdit}
              disabled={!eligibility.taskEdit.allowed}
              title={eligibility.taskEdit.reason ?? undefined}
            >
              Edit task (<kbd>t</kbd>)
            </button>
          ) : (
            <InlineTaskEditor
              draft={ui.taskDraft}
              detailsDraft={ui.detailsDraft}
              pending={ui.phase === "savingTask"}
              saveBlockedReason={
                operatorToken === null
                  ? NO_OPERATOR_REASON
                  : controlToken === null
                    ? NO_CONTROL_TOKEN_REASON
                    : recordingSnapshot?.batchId == null
                      ? "No open batch to save to yet"
                      : null
              }
              batchChanged={taskEditBatchChanged}
              catalog={taskCatalog}
              onChange={(value) => dispatch({ type: "UPDATE_TASK_DRAFT", value })}
              onDetailsChange={(value) => dispatch({ type: "UPDATE_DETAILS_DRAFT", value })}
              onSubmit={submitTaskEdit}
              onCancel={cancelTaskEdit}
            />
          )}
          <button
            type="button"
            className="recording-button recording-button--secondary"
            onClick={handleNewBatch}
            disabled={!eligibility.newBatch.allowed}
            title={eligibility.newBatch.reason ?? undefined}
          >
            New batch (<kbd>r</kbd>)
          </button>
          {/* The other way to start a batch: every take recorded in it is practice and stays on the station.
              In a practice batch New batch already starts another one, so the button is not shown. */}
          {!practiceBatch && (
            <button
              type="button"
              className="recording-button recording-button--secondary"
              onClick={handleNewPracticeBatch}
              disabled={!eligibility.newBatch.allowed}
              title={eligibility.newBatch.reason ?? PRACTICE_BATCH_HINT}
            >
              New practice batch
            </button>
          )}
        </div>
        {ui.feedback !== null && !takeShown && (
          <p className="recording-feedback" role="status">
            {ui.feedback}
          </p>
        )}
      </div>
    </section>
  );
}

/** What the practice button does, said on hover while nothing holds it. */
const PRACTICE_BATCH_HINT = "Starts a batch for learning or a rehearsal: its takes are recorded and checked as usual, stay on this station and are never uploaded.";

/** What ending practice is asked with: said before the press that makes the next takes data. */
export const END_PRACTICE_QUESTION = "End practice? Takes recorded from now on are data: they are uploaded like every other take.";

/** The standing mark of a practice batch: what it is, and the one way out of it. Shown for as long as the batch
 * that is being recorded into is a practice batch. Ending practice takes two presses: End practice asks, in
 * words that say what follows, and only the answer sends the command. `held` is why a batch cannot be ended now
 * (a take is being recorded), which holds the way out as it holds New batch. */
export function PracticeBatchChip({ asking, held, onAsk, onConfirm, onStay }: { asking: boolean; held: string | null; onAsk: () => void; onConfirm: () => void; onStay: () => void }) {
  return (
    <div className="practice-chip" role="status">
      <span className="practice-chip-word">Practice batch</span>
      <span className="practice-chip-note">Takes recorded now stay on this station and are never uploaded. New batch starts another practice batch.</span>
      {asking ? (
        <span className="practice-chip-question">
          {END_PRACTICE_QUESTION}
          <button type="button" className="recording-button recording-button--secondary recording-button--small" onClick={onConfirm} disabled={held !== null} title={held ?? undefined}>
            End practice and record data
          </button>
          <button type="button" className="recording-button recording-button--secondary recording-button--small" onClick={onStay}>
            Stay in practice
          </button>
        </span>
      ) : (
        <button type="button" className="recording-button recording-button--secondary recording-button--small" onClick={onAsk} disabled={held !== null} title={held ?? undefined}>
          End practice
        </button>
      )}
    </div>
  );
}

/** True while a text-input/select/contenteditable element currently owns keyboard focus -- shortcuts must not fire underneath it. */
function focusOwnedByInput(): boolean {
  const el = document.activeElement;
  if (el === null) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (el as HTMLElement).isContentEditable;
}

/** The inline next-task editor -- the committed instruction text and its
 * optional free-text details, never a mode/catalog/metadata editor. Enter submits, Escape cancels; it
 * owns both keys itself rather than relying on the global shortcut
 * listener (which is skipped entirely while this is open). If the batch
 * rotated (a New batch command, from this viewer or another) while the
 * draft is still unsaved, shows that fact rather than silently retargeting
 * or committing the draft -- Save retries explicitly against the new batch. */
function InlineTaskEditor({
  draft,
  detailsDraft,
  pending,
  saveBlockedReason,
  batchChanged,
  catalog,
  onChange,
  onDetailsChange,
  onSubmit,
  onCancel,
}: {
  draft: string;
  detailsDraft: string;
  pending: boolean;
  /** Why Save is disabled, or null when it's allowed -- distinguishes "no
   * open batch" from "no control token", since both block Save but need
   * different operator actions to fix. */
  saveBlockedReason: string | null;
  batchChanged: boolean;
  /** The operator's chosen catalog, offered as a picker above the text; null keeps the editor free text. */
  catalog: TaskCatalog | null;
  onChange: (value: string) => void;
  onDetailsChange: (value: string) => void;
  onSubmit: () => void;
  onCancel: () => void;
}) {
  // Enter saves and Escape cancels from either field.
  const onEditorKeyDown = (e: ReactKeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") {
      // An Enter that confirms IME composition must not submit the draft.
      if (e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229) return;
      e.preventDefault();
      onSubmit();
    } else if (e.key === "Escape") {
      e.preventDefault();
      onCancel();
    }
  };
  // The picker fills the text field rather than replacing it: an operator can still adjust the wording.
  const pickedIndex = catalog === null ? -1 : catalog.tasks.findIndex((task) => task.instruction === draft);
  return (
    <span className="recording-task-editor">
      {catalog !== null && catalog.tasks.length > 0 && (
        <select
          className="recording-task-editor-select"
          aria-label={`Task from ${catalog.fileName}`}
          value={pickedIndex}
          disabled={pending}
          onChange={(e) => {
            const task = catalog.tasks[Number(e.target.value)];
            if (task !== undefined) onChange(task.instruction);
          }}
        >
          <option value={-1}>{pickedIndex === -1 ? `Pick from ${catalog.fileName}…` : "Custom text"}</option>
          {catalog.tasks.map((task, index) => (
            <option key={task.name} value={index}>
              {task.name} — {task.instruction}
            </option>
          ))}
        </select>
      )}
      <input
        type="text"
        className="recording-task-editor-input"
        aria-label="Task name"
        placeholder="Task name"
        value={draft}
        autoFocus
        disabled={pending}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={onEditorKeyDown}
      />
      {/* Optional free-text description of the task (props, grasp, scene); saved with the task name and recorded in the episode metadata. */}
      <input
        type="text"
        className="recording-task-editor-input recording-task-editor-details"
        aria-label="Task description (optional)"
        placeholder="Describe the task: what to do, props, setup (optional)"
        maxLength={MAX_TASK_DETAILS_CHARS}
        value={detailsDraft}
        disabled={pending}
        onChange={(e) => onDetailsChange(e.target.value)}
        onKeyDown={onEditorKeyDown}
      />
      <span className="recording-task-editor-actions">
        <button
          type="button"
          className="recording-button recording-button--stop recording-button--small"
          onClick={onSubmit}
          disabled={pending || saveBlockedReason !== null}
          title={saveBlockedReason ?? undefined}
        >
          Save
        </button>
        <button
          type="button"
          className="recording-button recording-button--secondary recording-button--small"
          onClick={onCancel}
          disabled={pending}
        >
          Cancel
        </button>
      </span>
      {batchChanged && (
        <span className="recording-feedback" role="status">
          Batch changed since you started editing -- Save will apply to the new batch.
        </span>
      )}
    </span>
  );
}
