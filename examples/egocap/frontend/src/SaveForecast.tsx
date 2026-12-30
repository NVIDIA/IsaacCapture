// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * What a change of the camera roles in effect will do to the calibration files, said before the change is made.
 *
 * A lens file follows its camera when the roles change, so a save, another station put in use or the station in
 * use deleted can move, set aside or refuse. The backend answers a dry run with its own sentences; they are shown
 * as sent, above the button that makes the change, in a live region. Save waits for the answer.
 *
 * A file that names no camera is never recorded as a camera's by the way: where its role changes hands the dry run
 * asks, and the question is shown with two answers (`UnnamedQuestions`). Neither is chosen for the operator: the
 * backend refuses the change until each question is answered, and says so in the forecast. An answer asks the
 * dry run again, and the change is sent with the answers the forecast on screen was asked with.
 * An answer that could not be had holds the change only while the listing says a file names no camera.
 */
import { useEffect, useId, useLayoutEffect, useRef, useState, type RefObject } from "react";
import { cameraLine } from "./CameraAssignment";
import { fullStop } from "./sentence";
import { SettingsHttpError } from "./settingsApi";
import type { CameraAssignmentState, RolesPreview, UnnamedAnswer, UnnamedAnswers, UnnamedAsk } from "./stationsApi";

/** How long the roles must stand still before the backend is asked, so that a run of choices asks once. */
export const PREVIEW_DELAY_MS = 250;

/** What is known of what a change will do: nothing to ask, an answer on its way, an answer that could not be had
 * (`noToken` when the backend rejected the control token), or the backend's answer. An answer carries the
 * questions it asks and the operator's answers it was asked with (`unnamed`); while it is asked again with another
 * answer, `pending` keeps both, so that the questions stay on screen under the keyboard. */
export type Forecast =
  | { kind: "none" }
  | { kind: "pending"; asks?: readonly UnnamedAsk[]; unnamed?: UnnamedAnswers }
  | { kind: "unread"; noToken: boolean }
  | { kind: "read"; will: string[]; refusal: string | null; asks: readonly UnnamedAsk[]; unnamed: UnnamedAnswers };

/** Asks the backend's dry run for a set of roles, with the operator's answers where there are any. */
export type AskPreview = (cameraRoles: Record<string, string | null>, unnamed?: UnnamedAnswers) => Promise<RolesPreview>;

/** No answers: nothing is chosen yet for any file that names no camera. One object, so that it compares equal to itself. */
const NO_ANSWERS: UnnamedAnswers = {};

/** The backend's answer as a forecast, with the operator's answers it was asked with. */
export function readForecast(preview: RolesPreview, unnamed: UnnamedAnswers = NO_ANSWERS): Forecast {
  return { kind: "read", will: preview.will, refusal: preview.refusal, asks: preview.asks ?? [], unnamed };
}

/** The answers with one more given. `stay` is kept like `follow`: the backend takes no answer for either, and
 * refuses a change that leaves a question unanswered. */
export function withAnswer(unnamed: UnnamedAnswers, file: string, answer: UnnamedAnswer): UnnamedAnswers {
  return { ...unnamed, [file]: answer };
}

/** The answers a change is sent with: those the forecast on screen was asked with, for the files it asks about.
 * Undefined when there are none, and for a forecast that is not the backend's answer. */
export function answersOf(forecast: Forecast): UnnamedAnswers | undefined {
  if (forecast.kind !== "read") return undefined;
  const asked = Object.entries(forecast.unnamed).filter(([file]) => forecast.asks.some((ask) => ask.file === file));
  return asked.length === 0 ? undefined : Object.fromEntries(asked);
}

/** Whether the listing says that a calibration file of the roles in effect names no camera. A dry run that could
 * not be read then holds the change: what it would ask about such a file is not known. */
export function listsUnnamedFile(assignment: CameraAssignmentState | undefined): boolean {
  return (assignment?.unconfirmed ?? []).length > 0;
}

/** What is said while the answer is on its way. */
export const FORECAST_PENDING = "Checking what saving will do to the calibration files…";
/** Why Save is held while the answer is on its way. */
export const FORECAST_WAITS = "Save waits for this answer.";
/** What is said when the backend names nothing a save would do. */
export const FORECAST_NOTHING = "Saving will move no calibration file.";
/** What is said when the dry run could not be had. */
export const FORECAST_UNREAD_BARE = "What saving will do to the calibration files could not be read.";
/** That, where Save stays usable: every file names its camera, so the save records nothing and the backend refuses
 * what it would not do. */
export const FORECAST_UNREAD = `${FORECAST_UNREAD_BARE} The save itself is still checked.`;
/** Why a change is held under a dry run that could not be had; `button` is the held button's name. */
export function heldUnreadSentence(button: string): string {
  return `${button} is held until it can be read: a calibration file here names no camera, and this change may ask about it.`;
}
/** The button that asks a dry run again after it could not be had. */
export const CHECK_AGAIN = "Check again";
/** The answer that leaves a file that names no camera where it is. */
export const ANSWER_STAY = "Leave it where it is";
/** The answer that says a file was made with `camera`, named as the page names cameras. A lens file then goes with
 * that camera; the head position file is only recorded, since it never moves. */
export function answerFollow(camera: string, moves: boolean): string {
  return moves ? `It was made with ${camera}: record that and move it with the camera` : `It was made with ${camera}: record that`;
}
/** Why Save is disabled while the backend would refuse the roles. */
export const FORECAST_REFUSED = "Save is disabled: these roles would be refused. Change them, or do what the sentence above says.";

/** The words around the backend's sentences, which differ with the change that is asked about. */
export interface ForecastWording {
  /** The live region's name. */
  label: string;
  /** Said while the answer is on its way. */
  pending: string;
  /** Said under `pending` where the button waits for the answer; left out where it does not. */
  waits?: string;
  /** Leads the backend's sentences. */
  lead: string;
  /** Said when the backend names nothing the change would do. */
  nothing: string;
  /** Said when the dry run could not be had and the change is not held for it. */
  unread: string;
  /** Said when the dry run could not be had and the change is held for it. */
  unreadBare: string;
  /** Why the change is held then, said under `unreadBare` or `noToken`. */
  heldUnread: string;
  /** Said when the dry run was refused for its control token. */
  noToken: string;
  /** Why the button is disabled, under the backend's refusal. */
  refused: string;
}

/** The sentence for a dry run the backend refused for its control token: the change would be refused the same way. */
export function noTokenSentence(doing: string): string {
  return `The control token was not accepted, so what ${doing} will do to the calibration files could not be read. Enter the control token in the recording panel again.`;
}

/** The words around what a save of roles will do. */
export const SAVE_WORDING: ForecastWording = {
  label: "What saving will do",
  pending: FORECAST_PENDING,
  waits: FORECAST_WAITS,
  lead: "Saving will:",
  nothing: FORECAST_NOTHING,
  unread: FORECAST_UNREAD,
  unreadBare: FORECAST_UNREAD_BARE,
  heldUnread: heldUnreadSentence("Save"),
  noToken: noTokenSentence("saving"),
  refused: FORECAST_REFUSED,
};

/** What a failed dry run is known as: unread, and whether the backend rejected the control token. */
export function unreadForecast(error: unknown): Forecast {
  return { kind: "unread", noToken: error instanceof SettingsHttpError && error.status === 403 };
}

/**
 * What a dry run's answer rests on beside the roles it was asked about, as text: what the listing says of the
 * calibration files, and whatever else the caller names (the saved roles and labels, a count of the changes it
 * tried). An answer is good only for as long as this stays the same. What the last change moved is left out: the
 * listing says it once, and the read that follows a change must not look like another change.
 */
export function forecastBasis(assignment: CameraAssignmentState | undefined, ...rest: unknown[]): string {
  const standing = Object.entries(assignment ?? {}).filter(([key]) => key !== "moved");
  return JSON.stringify([standing, rest]);
}

/** What `useSaveForecast` answers with. */
export interface SaveForecastState {
  /** What is known of what the save will do. */
  forecast: Forecast;
  /** Give the answer for a file the forecast asks about; the dry run is then asked again with it. */
  choose: (file: string, answer: UnnamedAnswer) => void;
  /** Ask the dry run again, after it could not be had. */
  retry: () => void;
}

/**
 * Ask what saving `roles` would do, once they have stood still for a moment, and answer with what is known so far.
 * `roles` is null while there is nothing to ask: the roles are as saved, or no file follows them. `ask` is
 * undefined where no dry run can be had. `basis` is what the answer rests on beside the roles (`forecastBasis`):
 * when it changes, as after a lens file was confirmed or a save failed, the answer on screen is dropped and the
 * question is asked again. Only the answer to the roles, the basis and the operator's answers as they stand now is
 * ever shown. The operator's answers last as long as the roles and the basis do: a new question starts unanswered.
 */
export function useSaveForecast(ask: AskPreview | undefined, roles: Record<string, string | null> | null, basis = ""): SaveForecastState {
  // What the questions are asked of, as text: the operator's answers and the questions last known belong to it.
  const base = ask === undefined || roles === null ? null : JSON.stringify([roles, basis]);
  const [chosen, setChosen] = useState<{ base: string; unnamed: UnnamedAnswers } | null>(null);
  // Answers given to another question are dropped for good: the same roles chosen again later start unanswered.
  if (chosen !== null && chosen.base !== base) setChosen(null);
  const unnamed = chosen !== null && chosen.base === base ? chosen.unnamed : NO_ANSWERS;
  // How often the operator asked again after an answer could not be had.
  const [tries, setTries] = useState(0);
  // What is being asked and what its answer rests on, as text: the effect runs when any of it changes, not when the
  // roles are rebuilt at a render.
  const question = base === null ? null : JSON.stringify({ roles, basis, unnamed, tries });
  const [answer, setAnswer] = useState<{ question: string; forecast: Forecast } | null>(null);
  // The questions of the last answer, kept while the dry run is asked again with another answer to one of them.
  const [known, setKnown] = useState<{ base: string; asks: readonly UnnamedAsk[] } | null>(null);
  if (known !== null && known.base !== base) setKnown(null);
  // The newest function is called without the question being asked again at every render.
  const asking = useRef(ask);
  asking.current = ask;
  useEffect(() => {
    if (question === null) return;
    let dropped = false;
    const timer = setTimeout(() => {
      const send = asking.current;
      if (send === undefined) return;
      const asked = JSON.parse(question) as { roles: Record<string, string | null>; basis: string; unnamed: UnnamedAnswers };
      // With no answer given the dry run is asked as before, with the roles alone.
      (Object.keys(asked.unnamed).length === 0 ? send(asked.roles) : send(asked.roles, asked.unnamed)).then(
        (preview) => {
          if (dropped) return;
          setAnswer({ question, forecast: readForecast(preview, asked.unnamed) });
          setKnown({ base: JSON.stringify([asked.roles, asked.basis]), asks: preview.asks ?? [] });
        },
        (error: unknown) => {
          if (!dropped) setAnswer({ question, forecast: unreadForecast(error) });
        },
      );
    }, PREVIEW_DELAY_MS);
    return () => {
      // The roles changed or the editor closed: the timer's question is not sent, and one already sent is not shown.
      // What was answered is forgotten too, so that the same roles chosen again later are asked about again.
      dropped = true;
      clearTimeout(timer);
      setAnswer(null);
    };
  }, [question]);
  /** Take the operator's answer for one file of the question as it stands. */
  const choose = (file: string, given: UnnamedAnswer) => {
    if (base !== null) setChosen({ base, unnamed: withAnswer(unnamed, file, given) });
  };
  /** Ask again with no file answered: an answer the backend did not take must not be sent a second time. */
  const retry = () => {
    setChosen(null);
    setTries((count) => count + 1);
  };
  if (question === null) return { forecast: { kind: "none" }, choose, retry };
  if (answer !== null && answer.question === question) return { forecast: answer.forecast, choose, retry };
  // Asked again with another answer: the questions stay, with the answers as they now are.
  return { forecast: { kind: "pending", asks: known !== null && known.base === base ? known.asks : undefined, unnamed }, choose, retry };
}

/** Whether the backend said it would refuse the change, so that its button is held until something is changed. */
export function refusesSave(forecast: Forecast): boolean {
  return forecast.kind === "read" && forecast.refusal !== null;
}

/** Whether Save is held by the dry run: its answer is still on its way (the moment before it is asked included),
 * the backend would refuse the roles, or the answer could not be had while the listing says a file names no camera
 * (`unnamedListed`). A press before the answer would send roles nobody had read about. */
export function holdsSave(forecast: Forecast, unnamedListed = false): boolean {
  return forecast.kind === "pending" || refusesSave(forecast) || (forecast.kind === "unread" && unnamedListed);
}

/**
 * Keep the keyboard in reach when the button it is on is held: a disabled button gives focus up, and the editor
 * around it would no longer hear Escape. Focus goes to the region that says why the button is held, from where Tab
 * goes on to the button once it is back.
 */
export function useFocusOffHeldButton(held: boolean, button: RefObject<HTMLButtonElement | null>, region: RefObject<HTMLElement | null>): void {
  // Before the browser paints, while the button that was just disabled is still the focused element.
  useLayoutEffect(() => {
    if (held && button.current !== null && document.activeElement === button.current) region.current?.focus();
  }, [held, button, region]);
}

export interface ForecastRegionProps {
  /** What is known of what the change will do. */
  forecast: Forecast;
  /** The words around the backend's sentences. */
  wording: ForecastWording;
  /** Takes the region's element, for a caller that hands it keyboard focus. */
  regionRef?: RefObject<HTMLDivElement | null>;
  /** Whether a dry run that could not be had holds the change: the listing says a file names no camera. */
  heldUnread?: boolean;
  /** Asks the dry run again; offered under an answer that could not be had and holds the change. */
  onRetry?: () => void;
}

/** The live region that says what a change will do, in the given words. It is drawn empty while there is nothing to
 * say, so that what appears in it later is announced, and can take focus by script, never by Tab. */
export function ForecastRegion({ forecast, wording, regionRef, heldUnread = false, onRetry }: ForecastRegionProps) {
  return (
    <div ref={regionRef} className="save-forecast" role="status" aria-label={wording.label} tabIndex={-1}>
      {forecast.kind === "pending" && (
        <>
          <p className="settings-note">{wording.pending}</p>
          {wording.waits !== undefined && <p className="settings-note">{wording.waits}</p>}
        </>
      )}
      {forecast.kind === "unread" && !heldUnread && <p className="settings-note tone-warning">{forecast.noToken ? wording.noToken : wording.unread}</p>}
      {forecast.kind === "unread" && heldUnread && (
        <>
          <p className="settings-note tone-warning">{forecast.noToken ? wording.noToken : wording.unreadBare}</p>
          <p className="settings-note">{wording.heldUnread}</p>
          {onRetry !== undefined && (
            <button type="button" className="settings-quiet" onClick={onRetry}>
              {CHECK_AGAIN}
            </button>
          )}
        </>
      )}
      {forecast.kind === "read" && forecast.will.length > 0 && (
        <>
          <p className="settings-note">{wording.lead}</p>
          <ul className="settings-sentences">
            {forecast.will.map((line, index) => (
              // The backend may say one sentence twice, so a line is told from the next by its place.
              <li key={index}>{fullStop(line)}</li>
            ))}
          </ul>
        </>
      )}
      {forecast.kind === "read" && forecast.will.length === 0 && forecast.refusal === null && <p className="settings-note">{wording.nothing}</p>}
      {forecast.kind === "read" && forecast.refusal !== null && (
        <>
          <p className="settings-note tone-warning">{fullStop(forecast.refusal)}</p>
          <p className="settings-note">{wording.refused}</p>
        </>
      )}
    </div>
  );
}

/** The live region above Save that says what saving will do. */
export function SaveForecast({ forecast, regionRef, heldUnread, onRetry }: Pick<ForecastRegionProps, "forecast" | "regionRef" | "heldUnread" | "onRetry">) {
  return <ForecastRegion forecast={forecast} wording={SAVE_WORDING} regionRef={regionRef} heldUnread={heldUnread} onRetry={onRetry} />;
}

export interface UnnamedQuestionsProps {
  /** The forecast whose questions are shown: the backend's answer, or the one being asked again. */
  forecast: Forecast;
  /** The port labels of the cameras of the roles in effect, by camera name: a camera is named by its label where it has one. */
  labels: Record<string, string>;
  /** Whether the answers are held, as while the change is on its way. */
  disabled: boolean;
  /** Takes an answer; the dry run is then asked again with it. */
  onAnswer: (file: string, answer: UnnamedAnswer) => void;
}

/**
 * The questions a forecast asks, each with its two answers as a pair of radios named by the backend's question.
 * They stand outside the live region, which is no place for controls, between it and the button that makes the
 * change. Neither answer is chosen until the operator chooses one. Nothing is drawn where nothing is asked.
 */
export function UnnamedQuestions({ forecast, labels, disabled, onAnswer }: UnnamedQuestionsProps) {
  const group = useId();
  const asks = forecast.kind === "read" || forecast.kind === "pending" ? (forecast.asks ?? []) : [];
  const unnamed = forecast.kind === "read" || forecast.kind === "pending" ? (forecast.unnamed ?? NO_ANSWERS) : NO_ANSWERS;
  if (asks.length === 0) return null;
  return (
    <div className="unnamed-questions">
      {asks.map((ask, index) => {
        const follows = unnamed[ask.file] === "follow";
        const stays = unnamed[ask.file] === "stay";
        // The head position file never moves: saying it was made with a camera only records that.
        const moves = ask.kind !== "head_position";
        return (
          <fieldset key={ask.file} className="unnamed-question">
            <legend>{fullStop(ask.question)}</legend>
            <label className="settings-check">
              <input type="radio" name={`${group}-${index}`} checked={stays} disabled={disabled} onChange={() => onAnswer(ask.file, "stay")} />
              {ANSWER_STAY}
            </label>
            <label className="settings-check">
              <input type="radio" name={`${group}-${index}`} checked={follows} disabled={disabled} onChange={() => onAnswer(ask.file, "follow")} />
              {answerFollow(cameraLine(ask.camera, labels[ask.camera]), moves)}
            </label>
          </fieldset>
        );
      })}
    </div>
  );
}
