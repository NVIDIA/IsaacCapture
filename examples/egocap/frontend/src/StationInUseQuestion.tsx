// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The question the Stations card asks before it changes which station is in use.
 *
 * The calibration files follow the roles in effect, so putting another station in use, putting none in use and
 * deleting the station in use move them as a save of roles does. Before any of the three the backend's dry run is
 * asked, and its answer is shown in the row with two buttons. Putting a station in use goes straight ahead when the
 * dry run names nothing, asks nothing and refuses nothing; a deletion always asks.
 *
 * Where the dry run asks about a file that names no camera, its question is shown with two answers; an answer asks
 * the dry run again, and Confirm sends the answers the forecast on screen was asked with. A deletion carries none:
 * the backend leaves every such file where it is. While the dry run is asked again, for an answer or because what
 * it rests on changed, the old answer is taken down and the button waits. A dry run that failed says so; the
 * button is then held while the listing says a file names no camera.
 */
import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from "react";
import { ForecastRegion, UnnamedQuestions, answersOf, heldUnreadSentence, holdsSave, listsUnnamedFile, noTokenSentence, readForecast, unreadForecast, useFocusOffHeldButton, withAnswer, type Forecast, type ForecastWording } from "./SaveForecast";
import { sentence } from "./sentence";
import { useEscapeClaim } from "./settingsParts";
import type { CameraAssignmentState, RolesPreview, UnnamedAnswer, UnnamedAnswers } from "./stationsApi";

/** What was asked for: a station put in use (none for null), or the station in use deleted. */
export type InUseAsk = { kind: "select"; station: string | null } | { kind: "delete"; station: string };

/** The question while it is open: what was asked for, what is known of what it will do, and whether the change is on its way. */
export interface InUseQuestion {
  /** What the operator asked for. */
  ask: InUseAsk;
  /** The dry run's answer so far; never `none`. */
  forecast: Forecast;
  /** Whether the operator confirmed and the change itself is on its way. */
  sending: boolean;
  /** Whether an answer was shown already, so that the two buttons are on screen: a dry run asked again then
   * holds the button in place, where the first one shows none. */
  answered: boolean;
}

/** The name a control that asks is kept under, so that keyboard focus can be returned to it. */
export function askKey(ask: InUseAsk): string {
  return `${ask.kind}:${ask.station ?? ""}`;
}

export interface InUseQuestionOptions {
  /** The run's control token; without it nothing is asked. */
  controlToken: string | null;
  /** The backend's dry run of putting a station, or none, in use, with the operator's answers where there are any. */
  previewSelect: ((controlToken: string, station: string | null, unnamed?: UnnamedAnswers) => Promise<RolesPreview>) | undefined;
  /** Makes the change that was asked for, with the answers its forecast was asked with; resolves once it has ended
   * either way, its failure shown by the caller. */
  carryOut: (ask: InUseAsk, unnamed: UnnamedAnswers | undefined) => Promise<void>;
  /** The controls that ask, by `askKey`, as they are on screen now. */
  controls: RefObject<Map<string, HTMLElement>>;
  /** Where focus goes when the control that asked is gone, as the row of a deleted station is. */
  fallback: () => HTMLElement | null;
}

export interface InUseQuestionState {
  /** The open question, or null. */
  question: InUseQuestion | null;
  /** Ask the dry run for a change and show its answer; a station is put in use at once when the answer names nothing. */
  ask: (ask: InUseAsk) => void;
  /** The operator's Confirm: make the change. */
  confirm: () => void;
  /** The operator's Cancel or Escape: change nothing, and give focus back to the control that asked. */
  cancel: () => void;
  /** Ask the dry run again for the open question, whose answer may rest on something that changed. */
  refresh: () => void;
  /** The operator's answer for a file the open question asks about: the dry run is asked again with it. */
  answer: (file: string, answer: UnnamedAnswer) => void;
  /** Close the question without an answer, as when its station is no longer there. */
  drop: () => void;
}

/** Ask before a change of the station in use, hold the answer, and keep the keyboard on something throughout. */
export function useInUseQuestion({ controlToken, previewSelect, carryOut, controls, fallback }: InUseQuestionOptions): InUseQuestionState {
  const [question, setQuestion] = useState<InUseQuestion | null>(null);
  // Each dry run is numbered, and only the answer to the newest is used: an older one answers a question the
  // operator has left. Leaving the card counts as leaving the question.
  const newest = useRef(0);
  useEffect(() => () => void (newest.current += 1), []);
  // The control focus returns to once it can take it; null when nothing is owed.
  const [refocus, setRefocus] = useState<string | null>(null);
  // After every render while focus is owed, before the browser paints: the control may still be disabled while the
  // change's answer is applied, and is then waited for.
  useLayoutEffect(() => {
    if (refocus === null) return;
    const target = controls.current.get(refocus) ?? fallback();
    if (target !== null && target.matches(":disabled")) return;
    // Focus is given only where the keyboard would rest on nothing; it is never taken from where the operator went.
    const active = document.activeElement;
    if (active === null || active === document.body || active === target || active.matches(":disabled")) target?.focus();
    setRefocus(null);
  });
  /** Make the change and then return focus to the control that asked for it. */
  const send = (what: InUseAsk, unnamed: UnnamedAnswers | undefined) => carryOut(what, unnamed).then(() => setRefocus(askKey(what)));
  /** Ask the dry run for `what` with the operator's answers; `mayGoAhead` lets a station be put in use unasked
   * when the answer names nothing. */
  const run = (what: InUseAsk, mayGoAhead: boolean, unnamed: UnnamedAnswers = {}) => {
    if (controlToken === null || previewSelect === undefined) return;
    const mine = ++newest.current;
    // Deleting the station in use leaves none in use, which is what the backend is asked about.
    const station = what.kind === "select" ? what.station : null;
    // With no answer given the dry run is asked with the station alone.
    (Object.keys(unnamed).length === 0 ? previewSelect(controlToken, station) : previewSelect(controlToken, station, unnamed)).then(
      (preview) => {
        if (newest.current !== mine) return;
        if (mayGoAhead && what.kind === "select" && preview.will.length === 0 && preview.refusal === null && (preview.asks ?? []).length === 0) {
          // Nothing to say, nothing asked and nothing refused: the extra step would only be in the way.
          setQuestion(null);
          void send(what, undefined);
        } else setQuestion({ ask: what, forecast: readForecast(preview, unnamed), sending: false, answered: true });
      },
      (error: unknown) => {
        if (newest.current === mine) setQuestion({ ask: what, forecast: unreadForecast(error), sending: false, answered: true });
      },
    );
  };
  /** Open the question for `what` and ask its dry run. */
  const ask = (what: InUseAsk) => {
    // A change on its way is not asked about a second time, and nothing is asked that could not be answered.
    if (question?.sending === true || controlToken === null || previewSelect === undefined) return;
    setQuestion({ ask: what, forecast: { kind: "pending" }, sending: false, answered: false });
    run(what, true);
  };
  /** Make the change the open question is about, once its answer is there and does not hold it. The panel holds
   * the button for more (a lock, an unread answer over a file that names no camera); this is the last guard. */
  const confirm = () => {
    if (question === null || question.sending || holdsSave(question.forecast)) return;
    const what = question.ask;
    // An answer still on its way to a refresh is for a question that is now decided.
    newest.current += 1;
    // The question stays, with its button busy and focused, until the change has ended.
    setQuestion({ ...question, sending: true });
    // A deletion takes no answers: the backend leaves every file that names no camera where it is.
    void send(what, what.kind === "select" ? answersOf(question.forecast) : undefined).then(() => setQuestion(null));
  };
  /** Close the question with nothing changed; an answer still on its way is dropped, and focus goes back to the
   * control that asked, or to the fallback when that control is gone. */
  const cancel = () => {
    if (question === null || question.sending) return;
    newest.current += 1;
    setQuestion(null);
    setRefocus(askKey(question.ask));
  };
  /** The answers the forecast on screen was asked with, or is being asked with. */
  const given = (): UnnamedAnswers => (question !== null && (question.forecast.kind === "read" || question.forecast.kind === "pending") ? (question.forecast.unnamed ?? {}) : {});
  /** Ask the dry run again for the question as it stands, with no file answered: what it asks may have changed. */
  const refresh = () => {
    if (question === null || question.sending || !question.answered) return;
    // The old answer is taken down, so that nobody confirms what no longer holds; the buttons keep their place
    // and the one that makes the change waits.
    setQuestion({ ...question, forecast: { kind: "pending" } });
    run(question.ask, false);
  };
  /** Take the operator's answer for one file and ask the dry run again with it. */
  const answer = (file: string, choice: UnnamedAnswer) => {
    // A deletion asks nothing, and a change on its way is decided.
    if (question === null || question.sending || question.ask.kind !== "select") return;
    const { forecast } = question;
    if (forecast.kind !== "read" && forecast.kind !== "pending") return;
    const unnamed = withAnswer(given(), file, choice);
    // The questions stay under the keyboard while the dry run is asked again; its sentences do not.
    setQuestion({ ...question, forecast: { kind: "pending", asks: forecast.asks, unnamed } });
    run(question.ask, false, unnamed);
  };
  // Escape answers the question, asked or still being asked, and nothing else: the dialog around the card stays open.
  useEscapeClaim(question !== null && !question.sending, cancel);
  // A question with nothing left to ask is closed as a cancelled one is.
  return { question, ask, confirm, cancel, refresh, answer, drop: cancel };
}

/** The words around the dry run's answer for a change of the station in use; `name` is the station's, null for none. */
export function inUseWording(ask: InUseAsk, name: string | null): ForecastWording {
  if (ask.kind === "delete") {
    return {
      label: `What deleting ${name} will do`,
      pending: `Checking what deleting ${name} will do to the calibration files…`,
      lead: `Deleting ${name} leaves no station in use, which will:`,
      nothing: `Deleting ${name} leaves no station in use, which will move no calibration file.`,
      waits: "Delete waits for this answer.",
      unread: `What deleting ${name} will do to the calibration files could not be read. The deletion itself is still checked.`,
      unreadBare: `What deleting ${name} will do to the calibration files could not be read.`,
      heldUnread: heldUnreadSentence("Delete"),
      noToken: noTokenSentence(`deleting ${name}`),
      refused: "Delete is disabled: this change would be refused. Do what the sentence above says, or keep the station. A choice for a file that names no camera cannot be made here: put another station, or none, in use first.",
    };
  }
  const doing = name === null ? "using no station" : `putting ${name} in use`;
  return {
    label: `What ${doing} will do`,
    pending: `Checking what ${doing} will do to the calibration files…`,
    lead: `${sentence(doing)} will:`,
    nothing: `${sentence(doing)} will move no calibration file.`,
    waits: "Confirm waits for this answer.",
    unread: `What ${doing} will do to the calibration files could not be read. The change itself is still checked.`,
    unreadBare: `What ${doing} will do to the calibration files could not be read.`,
    heldUnread: heldUnreadSentence("Confirm"),
    noToken: noTokenSentence(doing),
    refused: "Confirm is disabled: this change would be refused. Do what the sentence above says, or cancel.",
  };
}

export interface InUseQuestionPanelProps {
  /** The open question. */
  question: InUseQuestion;
  /** The station's name; null for no station. */
  name: string | null;
  /** Whether the change can be made now: the control token is entered and no take locks the station in use. */
  canAct: boolean;
  /** The operator's Confirm, or Delete. */
  onConfirm: () => void;
  /** The operator's Cancel, or Keep. */
  onCancel: () => void;
  /** The operator's answer for a file the question asks about. */
  onAnswer: (file: string, answer: UnnamedAnswer) => void;
  /** Asks the dry run again, after it could not be had. */
  onRetry: () => void;
  /** What the listing says of the roles in effect: whether a file names no camera. */
  assignment: CameraAssignmentState | undefined;
  /** The port labels of the cameras of the roles in effect, by camera name. */
  labels: Record<string, string>;
}

/**
 * The dry run's answer in the row it was asked from, the questions it asks and, once it has answered, the two
 * buttons under them. The button that makes the change takes focus; while it is held (a refusal, an answer that
 * could not be had over a file that names no camera) a line says why and the other one takes focus. It keeps its
 * place, held, while the dry run is asked again, and keeps its focus, marked busy, while the change is on its way.
 */
export function InUseQuestionPanel({ question, name, canAct, onConfirm, onCancel, onAnswer, onRetry, assignment, labels }: InUseQuestionPanelProps) {
  const { ask, forecast, sending, answered } = question;
  const deleting = ask.kind === "delete";
  const unnamedListed = listsUnnamedFile(assignment);
  const heldUnread = forecast.kind === "unread" && unnamedListed;
  // A change on its way keeps its button enabled so that it keeps the keyboard; a second press is ignored.
  const held = holdsSave(forecast, unnamedListed) || (!canAct && !sending);
  const act = useRef<HTMLButtonElement>(null);
  const decline = useRef<HTMLButtonElement>(null);
  // A dry run asked again holds the button for a moment only: the keyboard it takes from the button goes back to
  // it with the new answer, unless the operator moved it on meanwhile or the answer holds the button too. Noted
  // before the hold below moves the keyboard off the button.
  const asking = forecast.kind === "pending";
  const owed = useRef(false);
  useLayoutEffect(() => {
    if (asking) owed.current = owed.current || document.activeElement === act.current;
    else {
      if (owed.current && !held && document.activeElement === decline.current) act.current?.focus();
      owed.current = false;
    }
  }, [asking, held]);
  // A refusal, a lock or a dry run asked again with the question open takes the button away under the keyboard.
  useFocusOffHeldButton(held, act, decline);
  const wording = inUseWording(ask, name);
  return (
    <div className="station-question">
      {/* The button waits only once it is on screen: the first dry run shows none. */}
      <ForecastRegion forecast={forecast} wording={answered ? wording : { ...wording, waits: undefined }} heldUnread={heldUnread} onRetry={onRetry} />
      {/* A deletion carries no answer: where a file that names no camera is asked about, it is refused in words. */}
      {!deleting && <UnnamedQuestions forecast={forecast} labels={labels} disabled={sending} onAnswer={onAnswer} />}
      {/* The buttons come with the first answer: before it there is nothing to confirm, and focus stays where it was. */}
      {answered && (
        <div className="settings-actions">
          <button ref={act} type="button" className={deleting ? "settings-danger" : "settings-primary"} autoFocus={!held} disabled={held} aria-busy={sending} onClick={onConfirm}>
            {deleting ? (sending ? "Deleting…" : `Delete ${name}`) : sending ? "Changing…" : "Confirm"}
          </button>
          <button ref={decline} type="button" className="settings-quiet" autoFocus={held} disabled={sending} onClick={onCancel}>
            {deleting ? "Keep" : "Cancel"}
          </button>
        </div>
      )}
    </div>
  );
}
