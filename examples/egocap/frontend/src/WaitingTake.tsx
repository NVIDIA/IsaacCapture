// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The take that holds the recorder, inside a calibration tool: the recording page's own Recover and Discard for
 * it, where the operator is when a calibration take cannot start.
 *
 * A take that was interrupted stays with the recorder until the operator recovers or discards it, and the recorder
 * starts no other meanwhile, a calibration tool's included. The recording page shows that take above the cameras
 * with its two buttons, but a tool is a dialog over the page: the buttons are behind it, out of reach. So the tool
 * shows the same take with the same two buttons. They are the page's: the same component, the backend's own
 * sentences for the take, the same two commands on the same connection, under the page's rule of when they may be
 * sent, and the same question before anything is removed. That rule is asked when a button is pressed and again
 * when the question is answered, as the page asks it: what held when the question was put may hold no longer.
 * Nothing here decides what can be done with a take. Over a take whose video encoder outlived a kill the tool
 * says its start waits for another discard or, when that fails, a restart of the backend.
 */
import { createContext, useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { DiscardTakeDialog } from "./DiscardTakeDialog";
import { PendingTakeActions, type PendingAction } from "./PendingTakeActions";
import type { PendingTakeControls } from "./PendingTakesCard";
import type { PendingTake } from "./recordingTypes";
import { errorMessage } from "./settingsParts";
import { TakeResultBody } from "./TakeOutcomeBanner";
import { onlyDiscarded, takeNumber } from "./takeOutcomeText";

/**
 * The page's takes that wait and its two commands for them, for whatever is drawn inside a calibration tool. The
 * page provides it around every tool it opens; null where there is no page around, as in a test of one tool.
 */
export const PendingTakesContext = createContext<PendingTakeControls | null>(null);

/** What the take that holds the recorder keeps a tool from starting: a take of its own, or a glove calibration. */
export type HeldStart = "take" | "calibration";

/** What a tool says over the take that holds the recorder, by what the tool itself would start. */
export const HOLDS_THE_RECORDER: Record<HeldStart, string> = {
  take: "The recorder starts no take, this tool's included, until this one is recovered or discarded. These are the recording page's own buttons for it.",
  calibration: "No glove calibration starts until this take is recovered or discarded. These are the recording page's own buttons for it.",
};

/** The same over a take Recover is never offered for, because the backend holds a video encoder of it. */
export const HELD_UNTIL_DISCARDED: Record<HeldStart, string> = {
  take: "The recorder starts no take, this tool's included, until this one is discarded. Discard is the recording page's own button for it.",
  calibration: "No glove calibration starts until this take is discarded. Discard is the recording page's own button for it.",
};

/** The same over a take whose encoder outlived a kill: the page's Discard tries again, and a restart ends it. */
export const HELD_UNTIL_RESTART: Record<HeldStart, string> = {
  take: "The recorder starts no take, this tool's included, until this one is discarded or the backend is restarted. Discard is the recording page's own button for it.",
  calibration: "No glove calibration starts until this take is discarded or the backend is restarted. Discard is the recording page's own button for it.",
};

/** What the tool is given to show the take that holds the recorder. */
export interface WaitingTakeProps {
  /** The page's takes that wait and its two commands. */
  controls: PendingTakeControls;
  /** What the tool would start, which the take holds back: a take of its own unless it says otherwise. */
  holds?: HeldStart;
  /** Told when the question before a discard opens and closes: the tool under it leaves its keys to the question. */
  onQuestionChange: (open: boolean) => void;
  /**
   * Told while a Recover or a Discard sent from here is on its way. The tool starts nothing of its own meanwhile,
   * as the recording page holds every other action while one command runs: the recorder is busy with the take.
   */
  onCommandChange?: (running: boolean) => void;
}

/** The open session's take that holds the recorder; null when none does. A row the page could not read names no
 * take to act on, so it is not this one. */
export function takeHoldingRecorder(controls: PendingTakeControls | null): PendingTake | null {
  return controls?.takes.find((take) => take.current && take.episodeId !== "") ?? null;
}

/**
 * Show the take that holds the recorder with the page's Recover and Discard, then what became of it once it was
 * resolved from here. Nothing is drawn while no take holds the recorder and none was resolved here.
 */
export function WaitingTake({ controls, holds = "take", onQuestionChange, onCommandChange }: WaitingTakeProps) {
  // Which of the two is on its way; one command at a time, as the connection allows.
  const [busy, setBusy] = useState<PendingAction | null>(null);
  // What the backend answered when it refused, with the take it was for.
  const [feedback, setFeedback] = useState<{ episodeId: string; text: string } | null>(null);
  // The take the discard question is about, while it is asked.
  const [question, setQuestion] = useState<PendingTake | null>(null);
  // The take resolved from here, so its result is shown and not that of a take that ended before.
  const [resolved, setResolved] = useState<string | null>(null);
  const take = takeHoldingRecorder(controls);
  useEffect(() => {
    onQuestionChange(question !== null);
  }, [question, onQuestionChange]);
  // Leaving with the question open must not leave the tool under it without its keys.
  useEffect(() => () => onQuestionChange(false), [onQuestionChange]);
  const running = busy !== null;
  useEffect(() => {
    onCommandChange?.(running);
  }, [running, onCommandChange]);
  // Nor may leaving with a command on its way leave the tool holding its own start for good.
  useEffect(() => () => onCommandChange?.(false), [onCommandChange]);
  // Another viewer can resolve the take while the question is open: there is then nothing left to ask about.
  if (question !== null && take?.episodeId !== question.episodeId) setQuestion(null);

  useEffect(() => {
    if (question === null) return;
    /** Escape keeps the take. It is taken here, before the tool under the question hears it and closes. */
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopImmediatePropagation();
      setQuestion(null);
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [question]);

  const result = controls.lastResult !== null && controls.lastResult.episodeId === resolved ? controls.lastResult : null;
  if (take === null && result === null) return null;

  /** Send one of the two commands for the take and show the backend's answer beside it. */
  const run = (target: PendingTake, action: PendingAction) => {
    // The page's rule, asked now: it may have changed since the button was drawn or the question was put.
    if (busy !== null || controls.blockedReason !== null) return;
    setBusy(action);
    setFeedback(null);
    (action === "recover" ? controls.recover : controls.discard)(target).then(
      (reply) => {
        setBusy(null);
        if (reply.outcome === "rejected") return setFeedback({ episodeId: target.episodeId, text: reply.reason ?? "The backend refused and gave no reason." });
        // "ok" says the step ran; what became of the take arrives with the page's next snapshot.
        setResolved(target.episodeId);
      },
      (error: unknown) => {
        setBusy(null);
        setFeedback({ episodeId: target.episodeId, text: errorMessage(error) });
      },
    );
  };

  return (
    <section className="calib-waiting-take" aria-label="Take holding the recorder">
      {take !== null && (
        <>
          <h4 className="calib-waiting-take-name">
            Take {takeNumber(take.episodeId)} was interrupted and is waiting
            <span className="settings-note">{[take.sessionId, take.task, take.operator].filter((fact) => fact !== "").join(" · ")}</span>
          </h4>
          {take.reason !== "" && <p className="pending-take-reason">{take.reason}</p>}
          <p className="settings-note">{(take.needsRestart ? HELD_UNTIL_RESTART : onlyDiscarded(take) ? HELD_UNTIL_DISCARDED : HOLDS_THE_RECORDER)[holds]}</p>
          <PendingTakeActions
            take={take}
            blockedReason={controls.blockedReason}
            busy={busy}
            feedback={feedback?.episodeId === take.episodeId ? feedback.text : null}
            onRecover={() => run(take, "recover")}
            onDiscard={() => setQuestion(take)}
          />
        </>
      )}
      {/* What became of the take resolved here, in the page's own words for a result. */}
      {result !== null && <TakeResultBody result={result} />}
      {/* Outside the tool's own box, which would otherwise clip and position the question. */}
      {question !== null &&
        createPortal(
          <DiscardTakeDialog
            take={question}
            onDiscard={() => {
              setQuestion(null);
              run(question, "discard");
            }}
            onKeep={() => setQuestion(null)}
          />,
          document.body,
        )}
    </section>
  );
}
