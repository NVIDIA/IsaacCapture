// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * What a change of the camera roles in effect will do to the calibration files, said before the change is made.
 *
 * A lens file follows its camera when the roles change, so a save, another station put in use or the station in
 * use deleted can move, set aside or refuse. The backend answers a dry run with its own sentences; they are shown
 * as sent, above the button that makes the change, in a live region. Save waits for the answer. The change itself
 * is checked by the backend again, so an answer that could not be had does not hold it.
 */
import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from "react";
import { fullStop } from "./sentence";
import { SettingsHttpError } from "./settingsApi";
import type { CameraAssignmentState, RolesPreview } from "./stationsApi";

/** How long the roles must stand still before the backend is asked, so that a run of choices asks once. */
export const PREVIEW_DELAY_MS = 250;

/** What is known of what a change will do: nothing to ask, an answer on its way, an answer that could not be had
 * (`noToken` when the backend rejected the control token), or the backend's answer. */
export type Forecast = { kind: "none" } | { kind: "pending" } | { kind: "unread"; noToken: boolean } | ({ kind: "read" } & RolesPreview);

/** Asks the backend's dry run for a set of roles. */
export type AskPreview = (cameraRoles: Record<string, string | null>) => Promise<RolesPreview>;

/** What is said while the answer is on its way. */
export const FORECAST_PENDING = "Checking what saving will do to the calibration files…";
/** Why Save is held while the answer is on its way. */
export const FORECAST_WAITS = "Save waits for this answer.";
/** What is said when the backend names nothing a save would do. */
export const FORECAST_NOTHING = "Saving will move no calibration file.";
/** What is said when the dry run could not be had; Save stays usable. */
export const FORECAST_UNREAD = "What saving will do to the calibration files could not be read. The save itself is still checked.";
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
  /** Said when the dry run could not be had. */
  unread: string;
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

/**
 * Ask what saving `roles` would do, once they have stood still for a moment, and answer with what is known so far.
 * `roles` is null while there is nothing to ask: the roles are as saved, or no file follows them. `ask` is
 * undefined where no dry run can be had. `basis` is what the answer rests on beside the roles (`forecastBasis`):
 * when it changes, as after a lens file was confirmed or a save failed, the answer on screen is dropped and the
 * question is asked again. Only the answer to the roles and the basis as they stand now is ever shown.
 */
export function useSaveForecast(ask: AskPreview | undefined, roles: Record<string, string | null> | null, basis = ""): Forecast {
  // What is being asked and what its answer rests on, as text: the effect runs when either changes, not when the
  // roles are rebuilt at a render.
  const question = ask === undefined || roles === null ? null : JSON.stringify([roles, basis]);
  const [answer, setAnswer] = useState<{ question: string; forecast: Forecast } | null>(null);
  // The newest function is called without the question being asked again at every render.
  const asking = useRef(ask);
  asking.current = ask;
  useEffect(() => {
    if (question === null) return;
    let dropped = false;
    const timer = setTimeout(() => {
      const send = asking.current;
      if (send === undefined) return;
      send((JSON.parse(question) as [Record<string, string | null>, string])[0]).then(
        (preview) => {
          if (!dropped) setAnswer({ question, forecast: { kind: "read", will: preview.will, refusal: preview.refusal } });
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
  if (question === null) return { kind: "none" };
  return answer !== null && answer.question === question ? answer.forecast : { kind: "pending" };
}

/** Whether the backend said it would refuse the change, so that its button is held until something is changed. */
export function refusesSave(forecast: Forecast): boolean {
  return forecast.kind === "read" && forecast.refusal !== null;
}

/** Whether Save is held by the dry run: its answer is still on its way (the moment before it is asked included),
 * or the backend would refuse the roles. A press before the answer would send roles nobody had read about. */
export function holdsSave(forecast: Forecast): boolean {
  return forecast.kind === "pending" || refusesSave(forecast);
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
}

/** The live region that says what a change will do, in the given words. It is drawn empty while there is nothing to
 * say, so that what appears in it later is announced, and can take focus by script, never by Tab. */
export function ForecastRegion({ forecast, wording, regionRef }: ForecastRegionProps) {
  return (
    <div ref={regionRef} className="save-forecast" role="status" aria-label={wording.label} tabIndex={-1}>
      {forecast.kind === "pending" && (
        <>
          <p className="settings-note">{wording.pending}</p>
          {wording.waits !== undefined && <p className="settings-note">{wording.waits}</p>}
        </>
      )}
      {forecast.kind === "unread" && <p className="settings-note tone-warning">{forecast.noToken ? wording.noToken : wording.unread}</p>}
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
export function SaveForecast({ forecast, regionRef }: Pick<ForecastRegionProps, "forecast" | "regionRef">) {
  return <ForecastRegion forecast={forecast} wording={SAVE_WORDING} regionRef={regionRef} />;
}
