// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * What the rectification tool does with kept takes, short of looking through one: the list a take is chosen from,
 * and the corrected copy of a take as the backend's job, read while it runs and shown once it has ended.
 *
 * The copy belongs to the backend. It goes on when this dialog is closed, so its state is read when the dialog
 * opens and again every second while it is being written; nothing about it is kept here. Every sentence about a
 * copy is the backend's, shown as it comes.
 *
 * A station can leave the browsing of its recordings switched off. The backend then refuses every one of these
 * calls but the read of the copy's state, which says so in a sentence: the card shows that sentence in place of
 * its list, and offers nothing.
 */
import { useEffect, useReducer, useRef, useState } from "react";
import { sentence } from "./sentence";
import { errorMessage, useAction } from "./settingsParts";
import {
  cancelCopy,
  fetchCopy,
  fetchTake,
  fetchTakeFrame,
  fetchTakes,
  startCopy,
  type CopyJob,
  type CopyOverview,
  type CopyRequest,
  type TakeDescription,
  type TakeFolder,
  type TakeFrame,
  type TakeFrameRequest,
  type TakeListing,
} from "./takeApi";

/** The calls the take tools make; the page uses the real ones and tests pass fakes. */
export interface TakeBackend {
  /** Reads the folders under one folder of the recording output. */
  takes: (controlToken: string, path: string, signal: AbortSignal) => Promise<TakeListing>;
  /** Reads what a kept take holds. */
  take: (controlToken: string, take: string, signal: AbortSignal) => Promise<TakeDescription>;
  /** Reads one frame of a take in the views asked for. */
  frame: (controlToken: string, request: TakeFrameRequest, signal: AbortSignal) => Promise<TakeFrame>;
  /** Reads the copy the backend holds and what a copy can be asked for. */
  copy: (controlToken: string, signal: AbortSignal) => Promise<CopyOverview>;
  /** Starts writing a corrected copy. */
  startCopy: (controlToken: string, request: CopyRequest) => Promise<CopyOverview>;
  /** Tells the copy being written to stop. */
  cancelCopy: (controlToken: string) => Promise<CopyOverview>;
}

/** The backend's own routes; the tools use these unless a test passes fakes. */
export const REAL_TAKE_BACKEND: TakeBackend = { takes: fetchTakes, take: fetchTake, frame: fetchTakeFrame, copy: fetchCopy, startCopy, cancelCopy };

/** How often a copy that is being written is read again, in milliseconds. */
export const COPY_POLL_MS = 1000;

/** The backend's copy as the dialog holds it. */
export interface CopyJobHandle {
  /** The copy and what one can be asked for; null until the backend has answered once. */
  overview: CopyOverview | null;
  /** Why the copy could not be read, or null. */
  failure: string | null;
  /** Take the backend's answer to a start or a cancel as the copy's state. */
  accept: (overview: CopyOverview) => void;
}

/** Read the backend's copy when the dialog opens, and every second while it is being written. */
export function useCopyJob(controlToken: string | null, backend: TakeBackend): CopyJobHandle {
  const [overview, setOverview] = useState<CopyOverview | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const running = overview?.job.state === "running";
  const { copy } = backend;
  useEffect(() => {
    if (controlToken === null) return;
    const controller = new AbortController();
    /** Read the copy once; an answer that arrives after the dialog moved on is dropped. */
    const read = () => {
      copy(controlToken, controller.signal).then(
        (value) => {
          if (controller.signal.aborted) return;
          setOverview(value);
          setFailure(null);
        },
        (error: unknown) => {
          if (!controller.signal.aborted) setFailure(errorMessage(error));
        },
      );
    };
    read();
    // Only a copy that is being written changes without the page asking for it.
    const timer = running ? window.setInterval(read, COPY_POLL_MS) : undefined;
    return () => {
      controller.abort();
      if (timer !== undefined) window.clearInterval(timer);
    };
  }, [controlToken, copy, running]);
  return { overview, failure, accept: setOverview };
}

/**
 * A backend sentence shown by itself: given a full stop when it has none, and a capital when it starts with a
 * plain word. One that leads with a name (a file, a take's folder, a camera) is shown as sent: a capital would
 * change the name.
 */
export function asSentence(reason: string): string {
  return ended(/^[a-z][a-z']*\s/.test(reason) ? sentence(reason) : reason);
}

/** A backend reason that follows a colon in a sentence of the page's: as sent, with a full stop when it has none. */
export function ended(reason: string): string {
  return /[.!?]$/.test(reason) ? reason : `${reason}.`;
}

/** A width and a height in the operator's words. */
export function sizeWords(size: [number, number]): string {
  return `${size[0]} × ${size[1]} px`;
}

/** A field of view across and down, in degrees. */
export function fieldOfViewWords(angles: [number, number]): string {
  return `${angles[0].toFixed(1)}° across, ${angles[1].toFixed(1)}° down`;
}

/** What became of each camera of a finished copy, a line each, with the backend's notes under it. */
function CopyResult({ job }: { job: CopyJob }) {
  const result = job.result;
  if (result === undefined) return null;
  const encoded = result.quality === null ? result.encoder : `${result.encoder} at quality ${result.quality}`;
  return (
    <>
      <p className="settings-note tone-positive">
        ✓ Written: {result.copy}, encoded with {encoded}.
      </p>
      <ul className="take-copy-cameras" aria-label="What was written of each camera">
        {result.cameras.map((camera) => (
          <li key={camera.camera} className={camera.rectified ? undefined : "tone-warning"}>
            {camera.rectified
              ? `${camera.camera}: ${camera.frames ?? 0} frames${camera.size_wh === undefined ? "" : `, ${sizeWords(camera.size_wh)}`}${camera.field_of_view_deg === undefined ? "" : `, ${fieldOfViewWords(camera.field_of_view_deg)}`}.`
              : `${camera.camera}: left out. ${asSentence(camera.reason ?? "it could not be corrected")}`}
            {(camera.notes ?? []).length > 0 && (
              <ul className="take-copy-notes">
                {(camera.notes ?? []).map((note, index) => (
                  <li key={`${index}:${note}`}>{asSentence(note)}</li>
                ))}
              </ul>
            )}
          </li>
        ))}
      </ul>
    </>
  );
}

/**
 * The backend's copy in words: what it is writing with a bar and Cancel, or how the last one ended. Nothing is
 * shown before there has been a copy. `detailed` adds what was written of each camera of a finished copy.
 */
export function CopyStatus({ job, controlToken, backend, accept, detailed }: { job: CopyJob; controlToken: string; backend: TakeBackend; accept: (overview: CopyOverview) => void; detailed: boolean }) {
  const [{ busy, failure }, run] = useAction();
  if (job.state === "idle") return null;
  const about = `Corrected copy of ${job.take ?? "a take"}`;
  /** Tell the backend to stop the copy; its answer says it is stopping. */
  const cancel = () => {
    if (busy) return;
    run(async () => accept(await backend.cancelCopy(controlToken)));
  };
  return (
    <div className="take-copy-status" role="group" aria-label={about}>
      {job.state === "running" && (
        <>
          <p className={`settings-note${job.paused === true ? " tone-warning" : ""}`} role="status">
            {about}: {job.message ?? "being written"}
          </p>
          <div className="settings-actions">
            {/* Without a value the bar shows that work goes on though how much of it is done cannot be told. */}
            <progress className="take-copy-bar" max={1} value={typeof job.progress === "number" ? job.progress : undefined} aria-label={about} />
            {/* Marked busy, not disabled, while the request is on its way: the button keeps keyboard focus. */}
            <button type="button" className="settings-quiet" aria-busy={busy} aria-disabled={busy} onClick={cancel}>
              {busy ? "Cancelling…" : "Cancel the copy"}
            </button>
          </div>
          {failure !== null && (
            <p className="settings-note tone-warning" role="alert">
              Not cancelled: {failure}
            </p>
          )}
        </>
      )}
      {job.state === "done" && (detailed ? <CopyResult job={job} /> : <p className="settings-note tone-positive">✓ {about}: written to {job.result?.copy ?? "its place beside the session"}.</p>)}
      {job.state === "failed" && (
        <p className="settings-note tone-warning" role="status">
          {about}: not written. {asSentence(job.error ?? job.message ?? "it failed")}
        </p>
      )}
      {job.state === "cancelled" && (
        <p className="settings-note" role="status">
          {about}: {job.message ?? "Cancelled."}
        </p>
      )}
    </div>
  );
}

/** When a folder last changed, as a date and a time of day in the browser's own zone. */
function changedWords(mtime: number): string {
  const when = new Date(mtime * 1000);
  /** Two digits, so times line up down the list. */
  const two = (value: number) => String(value).padStart(2, "0");
  return `${when.getFullYear()}-${two(when.getMonth() + 1)}-${two(when.getDate())} ${two(when.getHours())}:${two(when.getMinutes())}`;
}

/** A folder path as the parts a breadcrumb shows, each with the path it leads to. */
function crumbs(path: string): Array<{ name: string; path: string }> {
  const parts = path.split("/").filter((part) => part !== "");
  return parts.map((name, index) => ({ name, path: parts.slice(0, index + 1).join("/") }));
}

/** What a take in the list is called: by what the recorder made of it, where its session's record says. A take
 * the capture checks marked bad is not called kept: it can be looked through, and no copy is written of it. */
function takeWords(outcome: string | null | undefined): string {
  if (outcome === "flagged") return "Flagged take, marked bad by the capture checks";
  if (outcome === "quarantined") return "Quarantined take, marked bad by the capture checks";
  // A take no record speaks for is one by its folder, as before; any other word is not passed off as kept.
  return outcome === undefined || outcome === null || outcome === "kept" ? "Kept take" : "Take";
}

/**
 * The folders of the recording output, walked one at a time, newest first; a kept take is opened, any other
 * folder is entered. The listing is the backend's, which leaves out what is not a take to look through.
 */
export function TakeChooser({ controlToken, backend, onChoose }: { controlToken: string; backend: TakeBackend; onChoose: (take: string) => void }) {
  const [path, setPath] = useState("");
  const [listing, setListing] = useState<{ kind: "loading" } | { kind: "error"; message: string } | { kind: "loaded"; value: TakeListing }>({ kind: "loading" });
  // Bumped when the operator asks for the folder again after it could not be read.
  const [reads, readAgain] = useReducer((n: number) => n + 1, 0);
  const heading = useRef<HTMLParagraphElement>(null);
  // Whether the operator has moved through the folders: only then does a new listing take keyboard focus.
  const moved = useRef(false);
  const { takes } = backend;
  useEffect(() => {
    const controller = new AbortController();
    setListing({ kind: "loading" });
    takes(controlToken, path, controller.signal).then(
      (value) => {
        if (controller.signal.aborted) return;
        setListing({ kind: "loaded", value });
      },
      (error: unknown) => {
        if (!controller.signal.aborted) setListing({ kind: "error", message: errorMessage(error) });
      },
    );
    return () => controller.abort();
  }, [controlToken, path, takes, reads]);
  useEffect(() => {
    // The button that was pressed is gone with the folder it was in: focus goes to the new folder's line, from
    // which Tab reaches its entries.
    if (listing.kind !== "loading" && moved.current) heading.current?.focus();
  }, [listing]);

  /** Enter another folder of the recording output. */
  const enter = (next: string) => {
    moved.current = true;
    // The folders on screen are the old folder's: shown under the new one's name, a press would open the wrong take.
    setListing({ kind: "loading" });
    // The folder already listed is read again; any other is read because the path changes.
    if (next === path) readAgain();
    else setPath(next);
  };
  /** Newest first: the take an operator looks for is most often the one just recorded. */
  const newestFirst = (entries: TakeFolder[]) => [...entries].sort((a, b) => b.mtime - a.mtime || a.name.localeCompare(b.name));
  const where = path === "" ? "the recording output" : path;
  return (
    <div className="take-chooser" role="group" aria-label="Choose a take">
      <nav className="take-crumbs" aria-label="Folder">
        <button type="button" className="settings-quiet" aria-current={path === "" ? "page" : undefined} onClick={() => enter("")}>
          Recordings
        </button>
        {crumbs(path).map((crumb) => (
          <span key={crumb.path}>
            <span aria-hidden="true"> / </span>
            <button type="button" className="settings-quiet" aria-current={crumb.path === path ? "page" : undefined} onClick={() => enter(crumb.path)}>
              {crumb.name}
            </button>
          </span>
        ))}
      </nav>
      <p ref={heading} tabIndex={-1} className="settings-note take-chooser-where">
        {listing.kind === "loading" ? `Reading ${where}…` : listing.kind === "error" ? `Could not read ${where}: ${listing.message}` : `Folders in ${where}, newest first. A kept take can be opened.`}
      </p>
      {listing.kind === "error" && (
        <div className="settings-actions">
          <button type="button" className="settings-quiet" onClick={readAgain}>
            Read again
          </button>
        </div>
      )}
      {listing.kind === "loaded" && listing.value.entries.length === 0 && <p className="settings-note">{path === "" ? "Nothing has been recorded here yet." : "This folder holds no takes and no folders."}</p>}
      {listing.kind === "loaded" && listing.value.entries.length > 0 && (
        <ul className="take-list" aria-label={`Folders in ${where}`}>
          {newestFirst(listing.value.entries).map((entry) => {
            const full = path === "" ? entry.name : `${path}/${entry.name}`;
            return (
              <li key={entry.name}>
                {entry.take ? (
                  <button type="button" className="settings-primary" aria-label={`Open take ${full}`} onClick={() => onChoose(full)}>
                    Open
                  </button>
                ) : (
                  <button type="button" className="settings-quiet" aria-label={`Folder ${entry.name}`} onClick={() => enter(full)}>
                    Look in
                  </button>
                )}
                <span className="take-list-name">{entry.name}</span>
                <span className="settings-note">
                  {entry.take ? takeWords(entry.outcome) : "Folder"} · changed {changedWords(entry.mtime)}
                </span>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

/**
 * The rectification tool's way into kept takes, among its camera cards: what the tool does with a take, the copy
 * the backend holds, and the list a take is chosen from, or, on a station whose recordings may not be browsed,
 * the backend's sentence that says so. `returned` is whether a take was open just before, in which case the
 * button that opened the list takes keyboard focus back.
 */
export function TakeToolsCard({ controlToken, backend, copy, onOpen, returned }: { controlToken: string; backend: TakeBackend; copy: CopyJobHandle; onOpen: (take: string) => void; returned: boolean }) {
  const [choosing, setChoosing] = useState(false);
  const chooseButton = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    // Back from looking through a take: focus returns to the control that led there.
    if (returned) chooseButton.current?.focus();
  }, [returned]);
  const job = copy.overview?.job;
  // Why this station's takes may not be browsed, in the backend's sentence; null where they may.
  const off = copy.overview?.browsing_off ?? null;
  // Whether the backend has said which it is. Until then nothing is offered: a list that the next moment may not
  // be opened is no control to put under the operator's hand. A read that failed has not said no, so the list
  // is offered and its own refusal, if there is one, is shown in it.
  const known = copy.overview !== null || copy.failure !== null;
  return (
    <section className="settings-card take-card" aria-label="Recorded takes">
      <h3>Recorded takes</h3>
      <p className="settings-lead">Look through a kept take frame by frame, as recorded and as corrected, or write a corrected copy of it beside its session. A take is only read.</p>
      {job !== undefined && <CopyStatus job={job} controlToken={controlToken} backend={backend} accept={copy.accept} detailed={false} />}
      {copy.failure !== null && <p className="settings-note tone-warning">The corrected copy could not be read: {copy.failure}</p>}
      {off !== null && (
        // In place of the list: nothing of this station's recordings is listed or opened from here.
        <p className="settings-note" role="note">
          {asSentence(off)}
        </p>
      )}
      {off === null && known && (
        <div className="settings-actions">
          <button ref={chooseButton} type="button" className="settings-quiet" aria-expanded={choosing} onClick={() => setChoosing((open) => !open)}>
            {choosing ? "Close the list of takes" : "Choose a take"}
          </button>
          {job !== undefined && job.state !== "idle" && job.take !== undefined && (
            <button type="button" className="settings-quiet" onClick={() => onOpen(job.take as string)}>
              Open the take of that copy
            </button>
          )}
        </div>
      )}
      {off === null && known && choosing && <TakeChooser controlToken={controlToken} backend={backend} onChoose={onOpen} />}
    </section>
  );
}
