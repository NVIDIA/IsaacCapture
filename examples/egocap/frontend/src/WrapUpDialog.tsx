// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The end-of-day dialog: what was recorded today at the station in use and what became of each take, the
 * station's active and down time with what blocked it and the operator's notes, correcting a task or a
 * session's studio after recording, and saving the report on the station.
 *
 * Closing would drop notes that are not saved and a correction that is half typed, so while there are any the
 * dialog asks before it closes, whichever way the close was asked for.
 *
 * Notes are written for one station's day. They are saved for the station of the report they were typed over,
 * and the backend refuses them when another station is in use by then; the operator reloads the report, sees
 * which station it is now for, and saves again.
 *
 * Everything shown comes from the backend's report, which reads the recording service's own manifests: a
 * flagged, quarantined, rejected, discarded or interrupted take is listed with its real outcome and the backend's
 * own sentence of why, never left out. The dialog itself decides nothing about a take, and the station's time is
 * the backend's own log, not something set here.
 *
 * Takes waiting to be recovered or discarded lead the dialog, with the two commands. They come from the recording
 * snapshot, not from the report, so one of an earlier day is listed too.
 *
 * On a station that time-aligns its takes, each take's row also says whether its aligned copy was made, why not
 * when it was not, and offers "Align again" for a take that failed or was refused; the count of such takes is said
 * above the sessions and in each session's summary line, so a closed session does not hide it.
 *
 * Upload has a card of its own (`UploadDayCard`), and each take's row says whether it was uploaded, never where
 * to. Saving the report is what tells upload that the day is ending; opening the dialog changes nothing. The
 * report itself is never uploaded.
 */
import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import {
  CorrectionRefused,
  alignAgain,
  correctSession,
  correctStudio,
  fetchDayReport,
  knownDisposition,
  saveDayReport,
  tallyRows,
  type Correction,
  type CorrectionReply,
  type DayReportReply,
  type ReportEpisode,
  type ReportSession,
  type StudioCorrection,
  type StudioCorrectionReply,
  type TakeDisposition,
  type TallyEntry,
  type TallyRow,
} from "./dayReportApi";
import { formatElapsed } from "./formatElapsed";
import { OutcomeMark } from "./outcomeMarks";
import { PendingTakesCard, type PendingTakeControls } from "./PendingTakesCard";
import { sentence } from "./sentence";
import { SettingsHttpError } from "./settingsApi";
import { Card, errorMessage, useAction, useEscapeToClose, useModalFocus, type Loaded } from "./settingsParts";
import { saveStationNotes, type StationUptime, type UptimeBlocker } from "./stationsApi";
import { formatActivity, formatTotal } from "./stationTime";
import { REAL_UPLOAD_BACKEND, type UploadBackend } from "./uploadApi";
import { UploadDayCard } from "./UploadDayCard";
import { counted, takeNumber, type OutcomeShape } from "./takeOutcomeText";

/** The calls the dialog makes; the page uses the real ones and tests pass fakes. */
export interface WrapUpBackend {
  /** Reads today's report for the station in use. */
  load: (controlToken: string, signal: AbortSignal) => Promise<DayReportReply>;
  /** Writes the report as a file on the station and answers with it and the files written. */
  save: (controlToken: string) => Promise<DayReportReply>;
  /** Corrects the task of a session's takes and answers with which were changed and which were not found. */
  correct: (controlToken: string, correction: Correction) => Promise<CorrectionReply>;
  /** Corrects the studio a whole session is labelled with, where it lies, and answers with the label as stored. */
  correctStudio: (controlToken: string, correction: StudioCorrection) => Promise<StudioCorrectionReply>;
  /** Saves the day's notes for `station`; rejects with a 409 `SettingsHttpError` when that is no longer the station in use. */
  saveNotes: (controlToken: string, station: string, notes: string) => Promise<StationUptime>;
  /** Asks for a take that failed to align, or was refused, to be aligned again; rejects with the backend's sentence. */
  alignAgain: (controlToken: string, episodeId: string) => Promise<unknown>;
}

/** Notes as typed, with the station whose day they were typed for. */
interface NotesDraft {
  /** The station in use when the notes were typed. */
  station: string;
  /** The notes as typed. */
  text: string;
}

/** The backend's own routes; the dialog uses these unless a test passes fakes. */
export const REAL_WRAP_UP_BACKEND: WrapUpBackend = { load: fetchDayReport, save: saveDayReport, correct: correctSession, correctStudio, saveNotes: saveStationNotes, alignAgain };

/** The longest notes the backend accepts, so the field stops where a save would be refused. */
const MAX_NOTES_CHARS = 4000;

/** How one outcome is shown in the tiles and the table. */
interface DispositionView {
  /** The outcome in the operator's word. */
  label: string;
  /** The mark drawn beside the word, so the outcome is not told by colour alone. */
  shape: OutcomeShape;
  /** What the outcome means for the takes counted under it, under the tile's time; null where the word says it. */
  hint: string | null;
}

/** Each outcome in the operator's words. */
const DISPOSITION_VIEW: Record<TakeDisposition, DispositionView> = {
  kept: { label: "Kept", shape: "kept", hint: null },
  flagged: { label: "Flagged", shape: "flagged", hint: "kept, marked bad" },
  quarantined: { label: "Quarantined", shape: "quarantined", hint: "set aside" },
  rejected: { label: "Rejected", shape: "rejected", hint: "not saved" },
  discarded: { label: "Discarded", shape: "discarded", hint: "by the operator" },
  pending: { label: "Pending", shape: "pending", hint: "needs a decision" },
  recording: { label: "Recording", shape: "recording", hint: null },
};

/** A tally row's word and mark: its own for an outcome this page knows, else the backend's word under the mark
 * for an unknown outcome, so its takes are not read as any known kind. */
function viewOf(row: TallyRow): DispositionView {
  return row.known === null ? { label: `Unknown (${row.name})`, shape: "unknown", hint: "not recognised by this page" } : DISPOSITION_VIEW[row.known];
}

/** A take's episode number where its data is. */
function episodeNumber(episode: ReportEpisode): string {
  return takeNumber(episode.episode_id, episode.location);
}

/** The session or routed group holding a take's data: its location without the episode. */
function holderOf(episode: ReportEpisode): string {
  return episode.location.slice(0, episode.location.lastIndexOf("/"));
}

/** The clock time a session was opened, from its `YYYY-MM-DDTHH:MM:SS` start. */
function startedAt(session: ReportSession): string {
  return session.started_at === null ? "" : session.started_at.slice(11, 16);
}

/** A local clock time, in the 24-hour form the session list uses. */
function clockTime(epochSeconds: number): string {
  const at = new Date(epochSeconds * 1000);
  return `${String(at.getHours()).padStart(2, "0")}:${String(at.getMinutes()).padStart(2, "0")}`;
}

export interface WrapUpDialogProps {
  /** Whether the dialog is shown; closed, it renders nothing and reads nothing. */
  open: boolean;
  /** Asked for when the operator closes the dialog, after any question about unsaved input. */
  onClose: () => void;
  /** The run's control token; the report is not readable without it. */
  controlToken: string | null;
  /** The calls the dialog makes; the real routes unless a test passes fakes. */
  backend?: WrapUpBackend;
  /** The takes waiting to be recovered or discarded, with the two commands; null or left out, none are listed. */
  pending?: PendingTakeControls | null;
  /** The calls the Upload card makes; the real routes unless a test passes fakes. */
  uploadBackend?: UploadBackend;
  /** Asked for when the operator leaves for the Upload tab, after any question about unsaved input; left out, the
   * Upload card has no such button. */
  onOpenUpload?: () => void;
}

/** Show the takes that wait, the day's takes, the station's time and notes, and the correction and report actions. */
export function WrapUpDialog({ open, onClose, controlToken, backend = REAL_WRAP_UP_BACKEND, pending = null, uploadBackend = REAL_UPLOAD_BACKEND, onOpenUpload }: WrapUpDialogProps) {
  const dialogRef = useModalFocus(open);
  // Whether the question before a discard is open over this dialog; Escape is then that question's to answer.
  const [questionOpen, setQuestionOpen] = useState(false);
  const [state, setState] = useState<Loaded<DayReportReply>>({ kind: "loading" });
  // The notes as typed, kept here so that reading the report again never replaces them. Null while the operator
  // has typed nothing: the field then shows what is saved.
  const [notesDraft, setNotesDraft] = useState<NotesDraft | null>(null);
  // Whether the backend refused the notes because another station is in use than the one they were typed for.
  const [stationChanged, setStationChanged] = useState(false);
  // Set by the reload the operator asks for after that refusal: the report it brings is the one they then save
  // the notes over, so the draft moves to that report's station. No other read moves it.
  const adoptStation = useRef(false);
  // Bumped after a correction or saved notes, so the report shows what is now on disk.
  const [generation, setGeneration] = useState(0);
  // Why the latest read failed. A report already on screen stays there with this beside it: the correction or
  // notes save that asked for the read succeeded, and the notes draft is only reachable through the report.
  const [readFailure, setReadFailure] = useState<string | null>(null);
  const reload = useCallback(() => setGeneration((n) => n + 1), []);
  // Counts saves of the report: each one is when upload is told that the day is ending.
  const [reportSaves, countReportSave] = useReducer((n: number) => n + 1, 0);
  const { load } = backend;
  // The sessions whose correction form holds typed input. Only consulted when a close is asked for, so a ref.
  const typedCorrections = useRef(new Set<string>());
  /** Note whether a session's correction form holds typed input. */
  const noteCorrectionTyped = useCallback((sessionId: string, typed: boolean) => {
    if (typed) typedCorrections.current.add(sessionId);
    else {
      typedCorrections.current.delete(sessionId);
      // An applied or cleared correction leaves nothing of its own to discard, so the question goes with it.
      if (typedCorrections.current.size === 0) setConfirmingDiscard(false);
    }
  }, []);
  // Whether the header is asking to discard what is unsaved instead of offering Close.
  const [confirmingDiscard, setConfirmingDiscard] = useState(false);
  const closeButton = useRef<HTMLButtonElement>(null);
  const keepButton = useRef<HTMLButtonElement>(null);
  // Where the operator asked to go when the dialog closes: back to the page, or on to the Upload tab.
  const leavingFor = useRef<"page" | "upload">("page");
  /** Leave the dialog for where the operator asked to go. */
  const leave = useCallback(() => {
    if (leavingFor.current === "upload" && onOpenUpload !== undefined) onOpenUpload();
    else onClose();
  }, [onClose, onOpenUpload]);
  /** Leave, or ask first while notes are unsaved or a correction is typed. */
  const requestLeave = useCallback(
    (to: "page" | "upload") => {
      leavingFor.current = to;
      if (notesDraft !== null || typedCorrections.current.size > 0) setConfirmingDiscard(true);
      else leave();
    },
    [notesDraft, leave],
  );
  /** Close, with that question first. */
  const requestClose = useCallback(() => requestLeave("page"), [requestLeave]);
  // Escape asks to close like the button does; over the question it answers "keep editing", never "discard".
  useEscapeToClose(open && !questionOpen, confirmingDiscard ? () => setConfirmingDiscard(false) : requestClose);
  useEffect(() => {
    if (!confirmingDiscard) return;
    // The question replaces Close in the header: focus goes to its safe answer, and afterwards back to where
    // the operator was, or to Close when that control is gone.
    const previous = document.activeElement;
    keepButton.current?.focus();
    return () => {
      if (previous instanceof HTMLElement && previous.isConnected && previous !== document.body) previous.focus();
      else closeButton.current?.focus();
    };
  }, [confirmingDiscard]);
  // A control that holds focus can leave the dialog with its row: the last waiting take, once it is resolved,
  // takes its card with it. Focus then falls to the page behind, so it is put back on the dialog itself. Run
  // after the effect above, which has its own place for the focus of a control the question replaced.
  useEffect(() => {
    if (open && document.activeElement === document.body) dialogRef.current?.focus();
  });

  useEffect(() => {
    if (!open || controlToken === null) return;
    const controller = new AbortController();
    // A refresh keeps the last report on screen instead of flashing back to "Loading".
    setState((current) => (current.kind === "loaded" ? current : { kind: "loading" }));
    load(controlToken, controller.signal).then(
      (value) => {
        if (controller.signal.aborted) return;
        setState({ kind: "loaded", value });
        setReadFailure(null);
        if (adoptStation.current) {
          adoptStation.current = false;
          setNotesDraft((draft) => (draft === null ? null : { ...draft, station: value.station_in_use }));
        }
      },
      (error: unknown) => {
        if (controller.signal.aborted) return;
        const message = errorMessage(error);
        setState((current) => (current.kind === "loaded" ? current : { kind: "error", message }));
        setReadFailure(message);
      },
    );
    return () => controller.abort();
  }, [open, controlToken, load, generation]);

  if (!open) return null;
  const reply = state.kind === "loaded" ? state.value : null;
  /** Show the saved notes at once, then read the report again so all of it is what is on disk. */
  const notesSaved = (uptime: StationUptime) => {
    setState((current) => (current.kind === "loaded" ? { kind: "loaded", value: { ...current.value, uptime } } : current));
    setNotesDraft(null);
    setStationChanged(false);
    // Saved notes are no longer something to discard.
    if (typedCorrections.current.size === 0) setConfirmingDiscard(false);
    reload();
  };
  /** Read the report for the station now in use, keeping the notes as typed to be saved over it. */
  const reloadForStation = () => {
    adoptStation.current = true;
    setStationChanged(false);
    reload();
  };
  return (
    <>
      <div className="settings-backdrop" onClick={requestClose} aria-hidden="true" />
      <div ref={dialogRef} tabIndex={-1} className="settings-modal wrap-up-modal" role="dialog" aria-modal="true" aria-label="End of day">
        <div className="settings-content">
          <header className="settings-content-header">
            <h3>End of day{reply !== null && ` — ${reply.report.station ?? reply.station_in_use}, ${reply.report.date}`}</h3>
            {confirmingDiscard ? (
              <div className="wrap-up-discard" role="group" aria-label="Discard unsaved changes?">
                <span role="alert">Discard unsaved changes?</span>
                <button
                  type="button"
                  className="settings-danger"
                  onClick={() => {
                    setConfirmingDiscard(false);
                    leave();
                  }}
                >
                  Discard
                </button>
                <button ref={keepButton} type="button" className="settings-quiet" onClick={() => setConfirmingDiscard(false)}>
                  Keep editing
                </button>
              </div>
            ) : (
              <button ref={closeButton} type="button" className="settings-quiet" onClick={requestClose}>
                Close
              </button>
            )}
          </header>
          <div className="settings-content-body">
            {controlToken === null ? (
              <p className="settings-note settings-note--hint">Enter the control token in the recording panel to see the day's report.</p>
            ) : (
              <>
                {/* From the recording snapshot, so it does not wait for the report and outlasts a failed read of it. */}
                <PendingTakesCard pending={pending} onResolved={reload} onQuestionChange={setQuestionOpen} />
                {/* Its own reads, so it neither waits for the report nor goes with a failed read of it. */}
                <UploadDayCard controlToken={controlToken} backend={uploadBackend} saved={reportSaves} onOpenUpload={onOpenUpload === undefined ? undefined : () => requestLeave("upload")} />
                {state.kind === "loading" && <p className="settings-note">Loading…</p>}
                {state.kind === "error" && <p className="settings-note tone-warning">The report is unavailable: {state.message}</p>}
                {reply !== null && (
                  <>
                    {readFailure !== null && (
                      <p className="settings-note tone-warning">
                        The report could not be read again, so it is shown as last read: {readFailure}{" "}
                        <button type="button" className="settings-quiet" onClick={reload}>
                          Read again
                        </button>
                      </p>
                    )}
                    <Totals reply={reply} />
                    <StationTime
                      uptime={reply.uptime}
                      // The report counts the takes; the time figures alone can all be zero after the first one.
                      hasTake={reply.report.totals.episodes > 0}
                      notes={notesDraft?.text ?? reply.uptime.notes}
                      // A draft stays with the station it was begun for, whatever report is read meanwhile.
                      station={notesDraft?.station ?? reply.station_in_use}
                      // Typing back to what is saved leaves nothing to keep.
                      // Only for the station on screen: a draft begun for another one is never dropped by matching this one's notes.
                      onNotes={(text) =>
                        setNotesDraft((draft) => {
                          const station = draft?.station ?? reply.station_in_use;
                          return text === reply.uptime.notes && station === reply.station_in_use ? null : { station, text };
                        })
                      }
                      foreign={notesDraft !== null && notesDraft.station !== reply.station_in_use}
                      controlToken={controlToken}
                      saveNotes={backend.saveNotes}
                      onSaved={notesSaved}
                      stationChanged={stationChanged}
                      onStationChanged={() => setStationChanged(true)}
                      onReload={reloadForStation}
                    />
                    <Sessions
                      sessions={reply.report.sessions}
                      notAligned={reply.report.alignment?.note ?? null}
                      alignmentOff={reply.report.alignment?.off_note ?? null}
                      latencyUnset={reply.report.alignment?.latency_note ?? null}
                      controlToken={controlToken}
                      correct={backend.correct}
                      correctStudio={backend.correctStudio}
                      alignAgain={backend.alignAgain}
                      onCorrected={reload}
                      onTyped={noteCorrectionTyped}
                    />
                    <SaveReport controlToken={controlToken} save={backend.save} onSaved={countReportSave} />
                  </>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </>
  );
}

/** The day's takes by outcome, each counted on its own with its recorded time. */
function Totals({ reply }: { reply: DayReportReply }) {
  const { totals } = reply.report;
  // The take being written is a tile only while there is one.
  const rows = tallyRows(totals.by_disposition).filter((row) => row.known !== "recording" || row.count > 0);
  return (
    <Card title="Takes" lead={`${totals.episodes} take${totals.episodes === 1 ? "" : "s"}, ${formatActivity(totals.seconds)} recorded.${practiceLead(totals.practice)}`}>
      <ul className="wrap-up-tiles" aria-label="Takes by outcome">
        {rows.map((row) => {
          const view = viewOf(row);
          return (
            <li key={row.name} className={`wrap-up-tile wrap-up-tile--${view.shape}`}>
              <span className="wrap-up-tile-count">{row.count}</span>
              <span className="wrap-up-tile-label">
                <OutcomeMark shape={view.shape}>{view.label}</OutcomeMark>
              </span>
              <span className="wrap-up-tile-time">{formatActivity(row.seconds)}</span>
              {view.hint !== null && <span className="wrap-up-tile-hint">{view.hint}</span>}
            </li>
          );
        })}
        {/* Practice takes have a tile of their own, shown on a day that has any: they are in no tile above. */}
        {totals.practice.count > 0 && (
          <li className="wrap-up-tile wrap-up-tile--practice">
            <span className="wrap-up-tile-count">{totals.practice.count}</span>
            <span className="wrap-up-tile-label">Practice</span>
            <span className="wrap-up-tile-time">{formatActivity(totals.practice.seconds)}</span>
            <span className="wrap-up-tile-hint">never uploaded, not counted above</span>
          </li>
        )}
      </ul>
    </Card>
  );
}

/** What the Takes card adds to its first line on a day with practice takes: how many, and that they are apart. */
function practiceLead(practice: TallyEntry): string {
  return practice.count > 0 ? ` Also ${practice.count} practice take${practice.count === 1 ? "" : "s"}, ${formatActivity(practice.seconds)}: not counted here and never uploaded.` : "";
}

/** What became of one take: its outcome's mark and word. A rejected take says which kind it is, and a word this
 * page does not know is shown as it came, under the mark for an unknown outcome. */
function OutcomeCell({ episode }: { episode: ReportEpisode }) {
  const known = knownDisposition(episode.disposition);
  if (known === null) return <OutcomeMark shape="unknown">Unknown ({episode.disposition})</OutcomeMark>;
  const view = DISPOSITION_VIEW[known];
  // The media of a camera rejection is gone; the data of an integrity failure is still on disk.
  const kind = known === "rejected" && episode.media_removed !== null ? (episode.media_removed ? ", media removed" : ", data kept") : "";
  // A practice take keeps its outcome and says beside it what it is.
  return <OutcomeMark shape={view.shape}>{`${episode.practice ? "Practice: " : ""}${view.label}${kind}`}</OutcomeMark>;
}

/** Whether one take was uploaded, in the backend's own words for the column ("Uploaded 14:08", "Waiting",
 * "Never", "Mock capture: never uploaded"). A backend that sends no words has its state shown as it came. */
function uploadWord(episode: ReportEpisode): string {
  if (episode.upload === null) return "—";
  return episode.upload.word ?? episode.upload.state;
}

/** The states of a take's alignment that are told apart by more than their word: the two that leave a take
 * without its copy. */
const NOT_ALIGNED_STATES: readonly string[] = ["failed", "refused"];

/** Whether one take has its time-aligned copy: the backend's word for the state, its reason beneath for a take
 * that failed or was refused (and on hover for every state that has one), when a failed take is tried next, and
 * "Align again" where the backend offers it. Asking again changes nothing recorded: it queues the take. */
function AlignmentCell({ episode, controlToken, alignAgain, onAsked }: { episode: ReportEpisode; controlToken: string; alignAgain: WrapUpBackend["alignAgain"]; onAsked: () => void }) {
  const [{ busy, failure }, run] = useAction();
  const { alignment } = episode;
  if (alignment === null) return <>—</>;
  const attention = NOT_ALIGNED_STATES.includes(alignment.state);
  // A take left alone by the station's switch was never tried: the button says "now", and its reason is
  // written out, since the row would otherwise not say why a kept take has no copy.
  const never = alignment.state === "switched_off";
  /** Ask once, then read the report again so the row shows the take waiting. */
  const ask = () => {
    if (busy) return;
    run(async () => {
      await alignAgain(controlToken, episode.episode_id);
      onAsked();
    });
  };
  return (
    <>
      {/* The word carries the state; the mark in front of it only draws the eye to a take left without its copy. */}
      <span className={attention ? "wrap-up-alignment wrap-up-alignment--attention" : "wrap-up-alignment"} title={alignment.reason ?? undefined}>
        {attention && <span aria-hidden="true">! </span>}
        {alignment.word ?? alignment.state}
      </span>
      {(attention || never) && alignment.reason !== null && <span className="wrap-up-finding">{alignment.reason}</span>}
      {alignment.note !== null && <span className="wrap-up-finding">{alignment.note}</span>}
      {alignment.again && (
        // Held, not disabled, while it is sent, so it keeps focus.
        <button type="button" className="settings-quiet wrap-up-align-again" aria-disabled={busy} aria-busy={busy} aria-label={`Align take ${episodeNumber(episode)} ${never ? "now" : "again"}`} onClick={ask}>
          {busy ? "Asking…" : never ? "Align now" : "Align again"}
        </button>
      )}
      {failure !== null && (
        <span className="wrap-up-finding tone-warning" role="alert">
          Not queued: {failure}
        </span>
      )}
    </>
  );
}

/** What was wrong with one take, in the backend's sentences: every reason written out, since one take can fail
 * for several cameras or carry two sentences for one fault, and the warnings, which never decide, behind a
 * disclosure that opens from the keyboard. */
function Findings({ episode }: { episode: ReportEpisode }) {
  // A recorder note is an interrupted take's reason already; only one not yet said is added, labelled as a note:
  // it stays with a take after it is recovered and must not read as why the take ended as it did.
  const said = [...episode.reasons, ...episode.issues.filter((note) => !episode.reasons.includes(note)).map((note) => `Recorder note: ${note}`)];
  if (said.length === 0 && episode.warnings.length === 0) return <>—</>;
  return (
    <>
      {said.map((line, index) => (
        <span key={`said:${index}`} className="wrap-up-finding">
          {line}
        </span>
      ))}
      {episode.warnings.length > 0 && (
        <details className="wrap-up-findings">
          <summary>{counted(episode.warnings.length, "warning")}</summary>
          <ul>
            {episode.warnings.map((line, index) => (
              <li key={`warning:${index}`}>Warning: {line}</li>
            ))}
          </ul>
        </details>
      )}
    </>
  );
}

/** One stretch the station could not record: when, for how long, and why. */
function BlockerLine({ blocker }: { blocker: UptimeBlocker }) {
  return (
    <li>
      {clockTime(blocker.start)}–{blocker.end === null ? "now" : clockTime(blocker.end)} · {formatActivity(blocker.seconds)} · {sentence(blocker.reason)}
    </li>
  );
}

/** The station's active and down time today, what blocked it, and the operator's notes. */
function StationTime({
  uptime,
  hasTake,
  notes,
  station,
  foreign,
  onNotes,
  controlToken,
  saveNotes,
  onSaved,
  stationChanged,
  onStationChanged,
  onReload,
}: {
  uptime: StationUptime;
  /** Whether the day has a take; before one there is no time to show. */
  hasTake: boolean;
  /** The notes as the field shows them: the operator's draft, or what is saved. */
  notes: string;
  /** The station the notes are saved for. */
  station: string;
  /** Whether the notes are a draft begun for another station than the one the report shows. */
  foreign: boolean;
  onNotes: (notes: string) => void;
  controlToken: string;
  saveNotes: WrapUpBackend["saveNotes"];
  onSaved: (uptime: StationUptime) => void;
  /** Whether the last save was refused because another station is in use by now. */
  stationChanged: boolean;
  onStationChanged: () => void;
  /** Reads the report for the station now in use, keeping the notes as typed. */
  onReload: () => void;
}) {
  const [{ busy, failure }, run] = useAction();
  // A draft for another station is unsaved whatever this station's notes say.
  const dirty = foreign || notes !== uptime.notes;
  /** Save the draft; a save already on its way is not sent twice. */
  const save = () => {
    if (busy) return;
    run(() =>
      saveNotes(controlToken, station, notes).then(onSaved, (error: unknown) => {
        // That refusal has its own words and a way out, shown in place of the backend's reason.
        if (!(error instanceof SettingsHttpError) || error.status !== 409) throw error;
        onStationChanged();
      }),
    );
  };
  return (
    <Card title="Station time" lead="Logged by the backend between the first and the last take of the day: active while the station could record, down while something held it.">
      <p className="wrap-up-time">{hasTake ? `Active ${formatTotal(uptime.active_seconds)} · Down ${formatTotal(uptime.down_seconds)}` : "No take yet today."}</p>
      {uptime.blockers.length > 0 && (
        <ul className="wrap-up-blockers" aria-label="Blockers">
          {uptime.blockers.map((blocker, index) => (
            <BlockerLine key={`${blocker.start}:${index}`} blocker={blocker} />
          ))}
        </ul>
      )}
      <label className="wrap-up-notes">
        Notes
        <textarea
          className="settings-input wrap-up-notes-text"
          value={notes}
          maxLength={MAX_NOTES_CHARS}
          rows={3}
          // Read-only, not disabled, while saving: a disabled field gives up keyboard focus, which would leave
          // the operator outside the notes when the save is refused and they are still to be corrected.
          readOnly={busy}
          onChange={(e) => onNotes(e.target.value)}
        />
      </label>
      <div className="settings-actions">
        {/* Not disabled while saving, for the same reason as the field. */}
        <button type="button" className="settings-primary" disabled={!dirty} aria-busy={busy} onClick={save}>
          {busy ? "Saving…" : "Save notes"}
        </button>
        {stationChanged ? (
          <span className="settings-note tone-warning" role="alert">
            The station in use changed; reload the report.{" "}
            <button type="button" className="settings-quiet" onClick={onReload}>
              Reload
            </button>
          </span>
        ) : (
          failure !== null && <span className="settings-note tone-warning">Not saved: {failure}</span>
        )}
        {!dirty && uptime.notes !== "" && failure === null && <span className="settings-note tone-positive">✓ Saved</span>}
      </div>
    </Card>
  );
}

/** Every session of the day, each opening to its takes. */
function Sessions({
  sessions,
  notAligned,
  alignmentOff,
  latencyUnset,
  controlToken,
  correct,
  correctStudio,
  alignAgain,
  onCorrected,
  onTyped,
}: {
  sessions: ReportSession[];
  /** The backend's sentence for how many of the day's takes are left without a time-aligned copy; null for none. */
  notAligned: string | null;
  /** The backend's sentence while the station has time alignment switched off; null while it is on. */
  alignmentOff: string | null;
  /** The backend's sentence when takes of the day have no timing evidence and the station file sets no tracking
   * latency; null otherwise. */
  latencyUnset: string | null;
  controlToken: string;
  correct: WrapUpBackend["correct"];
  correctStudio: WrapUpBackend["correctStudio"];
  alignAgain: WrapUpBackend["alignAgain"];
  onCorrected: () => void;
  /** Told which session's correction form holds typed input, and when it no longer does. */
  onTyped: (sessionId: string, typed: boolean) => void;
}) {
  return (
    <Card title="Sessions" lead="Each recording session of the day and its takes, and whether each take was uploaded, never where to. A take's task and a session's studio can be corrected here; the video and tracking stay as recorded, and the files stay where they are.">
      {/* Above the sessions, which can be closed: a take left without its copy is otherwise seen only in its row. */}
      {notAligned !== null && (
        <p className="settings-note tone-warning" role="status">
          {notAligned}
        </p>
      )}
      {/* A setting someone chose, not a fault: said plainly, apart from the count above. */}
      {alignmentOff !== null && (
        <p className="settings-note" role="note">
          {alignmentOff}
        </p>
      )}
      {/* A setting missing from the station file: nothing failed, and someone has to add it. */}
      {latencyUnset !== null && (
        <p className="settings-note tone-warning" role="note">
          {latencyUnset}
        </p>
      )}
      {sessions.length === 0 ? (
        <p className="settings-note">Nothing was recorded today.</p>
      ) : (
        sessions.map((session, index) => (
          // The latest session opens by default: it is the one an operator is finishing.
          <SessionDetails
            key={session.session_id}
            session={session}
            open={index === sessions.length - 1}
            controlToken={controlToken}
            correct={correct}
            correctStudio={correctStudio}
            alignAgain={alignAgain}
            onCorrected={onCorrected}
            onTyped={onTyped}
          />
        ))
      )}
    </Card>
  );
}

/** One session: its counts in the summary line, its takes and the correction forms beneath. */
function SessionDetails({
  session,
  open,
  controlToken,
  correct,
  correctStudio,
  alignAgain,
  onCorrected,
  onTyped,
}: {
  session: ReportSession;
  open: boolean;
  controlToken: string;
  correct: WrapUpBackend["correct"];
  correctStudio: WrapUpBackend["correctStudio"];
  alignAgain: WrapUpBackend["alignAgain"];
  onCorrected: () => void;
  onTyped: (sessionId: string, typed: boolean) => void;
}) {
  const counts = tallyRows(session.by_disposition)
    .filter((row) => row.count > 0)
    // The backend's own word for an outcome this page does not know is written as it came.
    .map((row) => `${row.count} ${row.known === null ? viewOf(row).label : viewOf(row).label.toLowerCase()}`);
  // A practice batch is said so in its line, with how many takes it holds: none of them is counted above.
  if (session.practice.count > 0) counts.push(`${session.practice.count} practice`);
  // Only a take that was finalized has recorded data whose task can be relabelled.
  const holders = [...new Set(session.episodes.filter((episode) => episode.disposition === "kept" || episode.disposition === "flagged").map(holderOf))];
  const { session_id: sessionId } = session;
  // A routed take is numbered by its slot in its group and an unfinished one by its place in the session, and
  // each group numbers from zero: once any take is held outside the session, a number alone does not name a take.
  // A quarantined take is set apart but keeps its number in the session, so it does not make numbers ambiguous.
  const routed = session.episodes.some((episode) => episode.disposition !== "quarantined" && holderOf(episode) !== sessionId);
  // A recording that was never given a studio has no column for one.
  const labelled = session.episodes.some((episode) => (episode.studio ?? null) !== null);
  // The session has typed input while either of its forms does; each form reports for itself.
  const typedIn = useRef({ task: false, studio: false });
  const noteTyped = useCallback(
    (form: "task" | "studio", typed: boolean) => {
      typedIn.current[form] = typed;
      onTyped(sessionId, typedIn.current.task || typedIn.current.studio);
    },
    [onTyped, sessionId],
  );
  const noteTaskTyped = useCallback((typed: boolean) => noteTyped("task", typed), [noteTyped]);
  const noteStudioTyped = useCallback((typed: boolean) => noteTyped("studio", typed), [noteTyped]);
  // Listed only when the backend says it for this session: one that does not upload has no such column.
  const uploads = session.episodes.some((episode) => episode.upload !== null);
  // The same for alignment: a station that time-aligns nothing has no such column.
  const aligns = session.episodes.some((episode) => episode.alignment !== null);
  // Counted in the summary line too, which is all a closed session shows.
  const notAligned = session.episodes.filter((episode) => episode.alignment !== null && NOT_ALIGNED_STATES.includes(episode.alignment.state)).length;
  return (
    <details className="wrap-up-session" open={open}>
      <summary>
        <span className="settings-list-name">{startedAt(session) === "" ? session.session_id : `${startedAt(session)} · ${session.session_id}`}</span>
        <span className="settings-note">
          {[session.station, ...counts, notAligned > 0 ? `${notAligned} not aligned` : null].filter((part) => part !== null).join(" · ")}
        </span>
      </summary>
      {session.problems.map((problem) => (
        <p key={problem} className="settings-note tone-warning">
          Take record not counted: {problem}
        </p>
      ))}
      {session.notes.map((note) => (
        <p key={note} className="settings-note tone-warning">
          {note}
        </p>
      ))}
      {session.episodes.length > 0 && (
        <div className="data-table-wrapper">
          <table className="data-table wrap-up-table">
            <thead>
              <tr>
                <th scope="col" className="num-cell">
                  Take
                </th>
                {routed && <th scope="col">Recorded under</th>}
                <th scope="col">Outcome</th>
                <th scope="col" className="num-cell">
                  Time
                </th>
                <th scope="col">Task</th>
                {labelled && <th scope="col">Studio</th>}
                <th scope="col">Operator</th>
                <th scope="col">What was wrong</th>
                {aligns && <th scope="col">Alignment</th>}
                {uploads && <th scope="col">Upload</th>}
              </tr>
            </thead>
            <tbody>
              {session.episodes.map((episode) => (
                <tr key={episode.episode_id}>
                  <td className="num-cell">{episodeNumber(episode)}</td>
                  {routed && <td>{holderOf(episode)}</td>}
                  <td>
                    <OutcomeCell episode={episode} />
                  </td>
                  <td className="num-cell">{formatElapsed(episode.duration_seconds * 1000)}</td>
                  <td title={episode.task_details === "" ? undefined : episode.task_details}>{episode.task}</td>
                  {labelled && <td>{episode.studio ?? "—"}</td>}
                  <td>{episode.operator}</td>
                  <td>
                    <Findings episode={episode} />
                  </td>
                  {aligns && (
                    <td>
                      <AlignmentCell episode={episode} controlToken={controlToken} alignAgain={alignAgain} onAsked={onCorrected} />
                    </td>
                  )}
                  {uploads && <td>{uploadWord(episode)}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {holders.length > 0 && <CorrectionForm holders={holders} controlToken={controlToken} correct={correct} onCorrected={onCorrected} onTyped={noteTaskTyped} />}
      {holders.length > 0 && <StudioForm session={session} holders={holders} controlToken={controlToken} correctStudio={correctStudio} onCorrected={onCorrected} onTyped={noteStudioTyped} />}
    </details>
  );
}

/**
 * Move focus to `field` when it is on `button`. A form that was just sent is empty again, which disables its
 * button, and a disabled button drops the focus it held out of the dialog.
 */
function focusFieldFrom(button: HTMLButtonElement | null, field: HTMLInputElement | null): void {
  if (button !== null && document.activeElement === button) field?.focus();
}

/** Correct the task of one take or a range of takes of a session. */
function CorrectionForm({
  holders,
  controlToken,
  correct,
  onCorrected,
  onTyped,
}: {
  /** Where the session's finalized takes are: the session itself, or each routed group it filled. */
  holders: string[];
  controlToken: string;
  correct: WrapUpBackend["correct"];
  onCorrected: () => void;
  /** Told whether the form holds typed input, which closing the dialog would drop. */
  onTyped: (typed: boolean) => void;
}) {
  const [holder, setHolder] = useState(holders[0]);
  const [episodes, setEpisodes] = useState("");
  const [task, setTask] = useState("");
  const [done, setDone] = useState<string | null>(null);
  const [{ busy, failure }, run] = useAction();
  const ready = episodes.trim() !== "" && task.trim() !== "" && !busy;
  const typed = episodes !== "" || task !== "";
  const range = useRef<HTMLInputElement>(null);
  const send = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    onTyped(typed);
    // A form that leaves the report has nothing left to lose.
    return () => onTyped(false);
  }, [typed, onTyped]);
  /** Apply the correction, say what it changed, and have the report read again. */
  const apply = () =>
    run(async () => {
      setDone(null);
      const reply = await correct(controlToken, { session: holder, episodes: episodes.trim(), task: task.trim() }).catch((error: unknown) => {
        // A correction that failed and could not put every take back changed what the table should show.
        if (error instanceof CorrectionRefused && error.leftChanged.length > 0) onCorrected();
        throw error;
      });
      const skipped = reply.missing.length === 0 ? "" : ` Not found: ${reply.missing.join(", ")}.`;
      // With more than one group the take numbers repeat, so the confirmation says which group was changed.
      const where = holders.length > 1 ? ` in ${holder}` : "";
      setDone(`Corrected ${reply.updated.length === 0 ? "nothing" : reply.updated.join(", ")}${where}.${skipped}`);
      setEpisodes("");
      setTask("");
      focusFieldFrom(send.current, range.current);
      onCorrected();
    });
  return (
    <fieldset className="settings-fieldset wrap-up-correction">
      <legend>Correct a task</legend>
      {holders.length > 1 && (
        // Held, not disabled, while a correction is sent: disabling the focused field would drop focus out of the dialog.
        <select className="settings-input" aria-label="Recorded under" value={holder} aria-disabled={busy} onChange={(e) => !busy && setHolder(e.target.value)}>
          {holders.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
      )}
      <div className="settings-actions">
        <input ref={range} className="settings-input wrap-up-range" aria-label="Takes to correct" placeholder="Take or range, e.g. 3 or 2-7" value={episodes} readOnly={busy} aria-disabled={busy} onChange={(e) => setEpisodes(e.target.value)} />
        <input className="settings-input wrap-up-task" aria-label="Correct task" placeholder="The task these takes actually show" value={task} maxLength={1000} readOnly={busy} aria-disabled={busy} onChange={(e) => setTask(e.target.value)} />
        <button ref={send} type="button" className="settings-quiet" disabled={!ready && !busy} aria-disabled={busy} aria-busy={busy} onClick={() => !busy && apply()}>
          {busy ? "Correcting…" : "Correct"}
        </button>
      </div>
      {failure !== null && <p className="settings-note tone-warning">Not corrected: {failure}</p>}
      {done !== null && failure === null && <p className="settings-note">{done}</p>}
    </fieldset>
  );
}

/** The studios the finalized takes held in `holder` are labelled with, in the order they first appear. */
function studiosOf(session: ReportSession, holder: string): string[] {
  const named = session.episodes.filter((episode) => holderOf(episode) === holder).map((episode) => episode.studio ?? null);
  return [...new Set(named.filter((studio): studio is string => studio !== null))];
}

/** Correct the studio every take of a session, or of one routed group of it, is labelled with. The label
 * changes in the recording's own metadata; its files stay where they are. */
function StudioForm({
  session,
  holders,
  controlToken,
  correctStudio,
  onCorrected,
  onTyped,
}: {
  /** The session, for the studio its takes are labelled with now. */
  session: ReportSession;
  /** Where the session's finalized takes are: the session itself, or each routed group it filled. */
  holders: string[];
  controlToken: string;
  correctStudio: WrapUpBackend["correctStudio"];
  onCorrected: () => void;
  /** Told whether the form holds typed input, which closing the dialog would drop. */
  onTyped: (typed: boolean) => void;
}) {
  const [holder, setHolder] = useState(holders[0]);
  const [studio, setStudio] = useState("");
  const [done, setDone] = useState<string | null>(null);
  const [{ busy, failure }, run] = useAction();
  const ready = studio.trim() !== "" && !busy;
  const typed = studio !== "";
  const field = useRef<HTMLInputElement>(null);
  const send = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    onTyped(typed);
    // A form that leaves the report has nothing left to lose.
    return () => onTyped(false);
  }, [typed, onTyped]);
  const recorded = studiosOf(session, holder);
  /** Apply the correction, say what was written and that nothing moved, and have the report read again. */
  const apply = () =>
    run(async () => {
      setDone(null);
      const reply = await correctStudio(controlToken, { session: holder, studio: studio.trim() }).catch((error: unknown) => {
        // A correction that failed and could not put every label back changed what the table should show.
        if (error instanceof CorrectionRefused && error.leftChanged.length > 0) onCorrected();
        throw error;
      });
      // With more than one group the confirmation says which group was relabelled.
      const where = holders.length > 1 ? ` in ${holder}` : "";
      const takes = `${reply.updated.length} ${reply.updated.length === 1 ? "take" : "takes"}`;
      setDone(reply.updated.length === 0 ? `Nothing to relabel${where}: no recorded take.` : `Studio set to ${reply.studio} for ${takes}${where}. The files were not moved.`);
      setStudio("");
      focusFieldFrom(send.current, field.current);
      onCorrected();
    });
  return (
    <fieldset className="settings-fieldset wrap-up-correction">
      <legend>Correct the studio</legend>
      <p className="settings-note">
        {recorded.length === 0 ? "No studio is recorded for these takes." : `Recorded as ${recorded.join(" and ")}.`} Only the label in the recording changes: the files stay where they are
        {/* A routed group lies in a folder named after the studio it was recorded under, and stays in it. */}
        {holder === session.session_id ? "." : ", in the folder they were recorded under."}
      </p>
      {holders.length > 1 && (
        // Held, not disabled, while a correction is sent: disabling the focused field would drop focus out of the dialog.
        <select className="settings-input" aria-label="Studio recorded under" value={holder} aria-disabled={busy} onChange={(e) => !busy && setHolder(e.target.value)}>
          {holders.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
      )}
      <div className="settings-actions">
        <input ref={field} className="settings-input wrap-up-task" aria-label="Correct studio" placeholder="The studio these takes were recorded in" value={studio} maxLength={64} readOnly={busy} aria-disabled={busy} onChange={(e) => setStudio(e.target.value)} />
        <button ref={send} type="button" className="settings-quiet" disabled={!ready && !busy} aria-disabled={busy} aria-busy={busy} onClick={() => !busy && apply()}>
          {busy ? "Correcting…" : "Correct studio"}
        </button>
      </div>
      {failure !== null && <p className="settings-note tone-warning">Not corrected: {failure}</p>}
      {done !== null && failure === null && <p className="settings-note">{done}</p>}
    </fieldset>
  );
}

/** Save the report as a file on the station and say what was written. `onSaved` is told of each save that
 * succeeded, and of none that failed: upload is told that the day is ending only once the report is on disk. */
function SaveReport({ controlToken, save, onSaved }: { controlToken: string; save: WrapUpBackend["save"]; onSaved: () => void }) {
  const [saved, setSaved] = useState<string | null>(null);
  const [{ busy, failure }, run] = useAction();
  /** Write the report and name the files, so the operator knows where the day's record is. */
  const write = () =>
    run(async () => {
      const reply = await save(controlToken);
      const files = [reply.saved?.report, reply.saved?.activity_log].filter((name): name is string => typeof name === "string");
      setSaved(`Saved ${files.join(" and ")} in station_status under the recording output.`);
      onSaved();
    });
  return (
    <div className="settings-actions">
      <button type="button" className="settings-primary" disabled={busy} onClick={write}>
        {busy ? "Saving…" : "Save report"}
      </button>
      {failure !== null && <span className="settings-note tone-warning">Not saved: {failure}</span>}
      {saved !== null && failure === null && <span className="settings-note">{saved}</span>}
      <span className="settings-note">The report is saved on this station. The report itself is never uploaded.</span>
    </div>
  );
}
