// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The Upload tab of the Settings dialog: whether finished recordings leave this station for its remote storage,
 * what waits, and what to do when it stops.
 *
 * The backend decides everything and words it: the tab reads one status every second while it is shown and
 * draws its state line, its set-up rows, the connection test and the batches from it, each sentence as sent. The
 * tab adds the buttons and sends their commands. Uploading itself runs on the station and carries on after this
 * dialog, and the page, are closed. Each batch has one button that holds it back from upload or releases it.
 *
 * Nothing typed is ever shown again: the status says only that where recordings go and the key are set, when and
 * by whom. Both are typed in the one form (`UploadEntryForm`), which the tab opens at the station computer only:
 * when the backend says this browser is the station computer and the page was opened at the computer's own
 * address (`typedHere`). Anywhere else the controls that open it, and switching Upload automatically on, stay in
 * place, held, with a notice as the reason: the backend's, or the page's own where only the page can tell.
 *
 * The form is drawn only while that rule holds: a status that no longer says so, a status that is gone (the
 * control token changed) or a save the station refuses as not its own computer's closes the form, which empties
 * every box. The form is not opened while a take is being recorded, nor while the newest read of the status
 * failed; one that is open when a take starts stays, since closing it would lose what was typed.
 *
 * A control that cannot be used now is held, not disabled: it keeps its place and can be focused, with the
 * reason beside it. When a command changes the state line and the pressed button goes with the old state, focus
 * moves to the state line.
 */
import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { ForgetKeyDialog } from "./ForgetKeyDialog";
import { Card } from "./settingsParts";
import { REAL_UPLOAD_BACKEND, uploadFailure, type UploadAction, type UploadBackend, type UploadBatch, type UploadCheck, type UploadNotice, type UploadStatus, type UploadTest } from "./uploadApi";
import { UploadEntryForm, type UploadEntryMode } from "./UploadEntryForm";
import { UploadMark, checkMark, markShape } from "./uploadMarks";
import { ENTRY_ACTIONS, UploadBatchList, UploadBoundary, UploadStateText, actionLabel, knownActions, sendCommand, typedHere, type UploadCommand } from "./uploadParts";
import { UPLOAD_BUSY_REFRESH_MS, useUploadStatus } from "./useUploadStatus";

/** What the Settings dialog gives its Upload tab. */
export interface UploadTabProps {
  /** The run's control token; null until the operator has entered it, and nothing is read until then. */
  controlToken: string | null;
  /** The operator's name as the page has it, sent with a save so the set-up can say "saved by"; null for none. */
  operatorName: string | null;
  /** Told whether the entry form or the Forget key question is open: Escape is then theirs, not the dialog's. */
  onQuestionChange: (open: boolean) => void;
  /** The calls the tab makes; the real routes unless a test passes fakes. */
  backend?: UploadBackend;
  /** The host name the page was opened under; the browser's own unless a test passes one. */
  pageHost?: string;
}

/** What the page says when the backend takes this browser for the station computer but the page was opened under
 * another address than the computer's own. The backend sends no notice then, since it cannot tell. */
const NOT_AT_OWN_ADDRESS: UploadNotice = {
  id: "remote",
  headline: "Upload is set up and changed at the station computer only.",
  detail:
    "This page was not opened at the station computer's own address, so a key or a storage setting typed here could travel over a network. To type them, open this page in a browser on the station computer, at its localhost address. From here you can watch uploads, pause and start them, hold a batch back and release it, test the connection and forget the key.",
};

/** Whether a notice is the one that says this page is not the station computer's own: from another device, or at
 * an address that does not name the computer. The held controls point at it as their reason. */
function saysElsewhere(notice: UploadNotice): boolean {
  return notice.id === "remote" || notice.id === "address";
}

/** The notices that ask for something to be done, drawn with the attention mark as well as their own edge, so
 * that neither is told by colour alone. */
const ATTENTION_NOTICES: readonly string[] = ["takes_held", "state_unreadable", "holds_unreadable"];

/** The form to open for an action of the state line. */
const ENTRY_MODE: Partial<Record<UploadAction, UploadEntryMode>> = { set_up: "first", enter_settings: "first", change_settings: "change", enter_key: "key", replace_key: "key" };

/** What the tab says after it closed an open form because the station rule no longer held. */
export const ENTRY_CLOSED = "The form was closed and everything typed in it was emptied: this page could no longer tell that it is open at the station computer. Nothing was sent.";

/** Why the form is not opened while a take is being recorded. */
export const HELD_WHILE_RECORDING = "A take is being recorded. Upload is set up and changed once the take has ended.";

/** The Upload tab, behind a boundary: an error thrown while it is drawn shows one fixed sentence in its place. */
export function UploadTab(props: UploadTabProps) {
  return (
    <UploadBoundary>
      <UploadTabBody {...props} />
    </UploadBoundary>
  );
}

/** Show upload's state, set-up, connection test and batches, and send its commands. */
function UploadTabBody({ controlToken, operatorName, onQuestionChange, backend = REAL_UPLOAD_BACKEND, pageHost = window.location.hostname }: UploadTabProps) {
  const { status, failure, adopt } = useUploadStatus(controlToken, { intervalMs: UPLOAD_BUSY_REFRESH_MS, load: backend.load });
  // The form that is open, by what it is for; null while none is.
  const [entry, setEntry] = useState<UploadEntryMode | null>(null);
  const [forgetting, setForgetting] = useState(false);
  // The command on its way, by a name of its own; a second one is not sent meanwhile.
  const [pending, setPending] = useState<string | null>(null);
  const [refused, setRefused] = useState<string | null>(null);
  // Whether the test's checks are listed: null leaves it to the test (listed while it runs or after it failed).
  const [checksShown, setChecksShown] = useState<boolean | null>(null);
  const stateLine = useRef<HTMLDivElement>(null);
  // The control a command was sent from; when the answer removes it, focus goes to the state line.
  const sentFrom = useRef<Element | null>(null);
  // Set when focus is to go to the state line at the next render that has one.
  const focusStateLine = useRef(false);
  const connectionId = useId();
  const remoteId = useId();
  const recordingId = useId();
  const recordingLineId = useId();
  const staleId = useId();

  // Whether a key or a setting may be typed here: the station rule, by the newest status. Without a status
  // (none read yet, or the control token changed) it does not hold.
  const atStation = status !== null && typedHere(status, pageHost);
  // An open form does not outlive the rule: it is taken off the page in the same render (below), and forgotten
  // here, so that it does not come back by itself when the rule holds again.
  useLayoutEffect(() => {
    if (entry === null || atStation) return;
    setEntry(null);
    setRefused(ENTRY_CLOSED);
    sentFrom.current = null;
    focusStateLine.current = true;
  }, [entry, atStation]);

  const questionOpen = (entry !== null && atStation) || forgetting;
  useEffect(() => onQuestionChange(questionOpen), [questionOpen, onQuestionChange]);
  // A tab that leaves the dialog has no form or question open any more.
  useEffect(() => () => onQuestionChange(false), [onQuestionChange]);

  // After every render: the state line takes focus once it is on the page again and something asked for it.
  useLayoutEffect(() => {
    const origin = sentFrom.current;
    if (origin !== null && pending === null) {
      sentFrom.current = null;
      // A control still on the page keeps focus, as a busy control does.
      if (!origin.isConnected) focusStateLine.current = true;
    }
    if (focusStateLine.current && stateLine.current !== null) {
      focusStateLine.current = false;
      stateLine.current.focus();
    }
  });

  if (controlToken === null) return <p className="settings-note settings-note--hint">Enter the control token in the recording panel to see and change upload.</p>;
  if (status === null) return failure === null ? <p className="settings-note">Loading…</p> : <p className="settings-note tone-warning">Upload's state is unavailable: {failure}</p>;

  // The notices, with the page's own added where only the page can tell that nothing may be typed here.
  const notices = atStation || status.notices.some(saysElsewhere) ? status.notices : [NOT_AT_OWN_ADDRESS, ...status.notices];

  /** Send one command and show its answer; while one is on its way a second is not sent. */
  const run = (name: string, call: () => Promise<UploadStatus>) => {
    if (pending !== null) return;
    sentFrom.current = document.activeElement;
    setPending(name);
    setRefused(null);
    call().then(
      (answer) => {
        adopt(answer);
        setPending(null);
      },
      (error: unknown) => {
        // A refused command changed nothing, so focus stays where it is.
        sentFrom.current = null;
        setPending(null);
        setRefused(uploadFailure(error));
      },
    );
  };
  /** Carry out an action of the state line or the set-up: open the form for it, or send its command. */
  const act = (action: UploadAction) => {
    const mode = ENTRY_MODE[action];
    if (mode !== undefined) {
      // Typed at the station computer only, between takes, on a status that was just read; otherwise the button
      // is held and says why.
      if (atStation && !status.recording && failure === null && pending === null) setEntry(mode);
      return;
    }
    if (action === "test") setChecksShown(true);
    run(action, () => sendCommand(backend, controlToken, action as UploadCommand));
  };
  /** Hold a batch back, or release one that is held: the row's one button. */
  const holdOrRelease = (batch: UploadBatch) => run(`hold:${batch.id}`, () => (batch.held ? backend.releaseBatch(controlToken, batch.id) : backend.holdBatch(controlToken, batch.id)));
  /** Close the form and put focus on the state line, which says where upload stands now. */
  const closeEntry = (testFailure?: string) => {
    setEntry(null);
    setChecksShown(true);
    setRefused(testFailure ?? null);
    sentFrom.current = null;
    focusStateLine.current = true;
  };

  // Whether the state line itself offers a button that opens the form.
  const lineOpensForm = knownActions(status).some((action) => ENTRY_ACTIONS.includes(action));
  /** A button for an action. One that opens the form is held away from the station computer, while a take is
   * being recorded and while the status could not be read again; it points at each reason that applies. The
   * sentence about the take stands beside the button: under the state line for its buttons, in the Set-up
   * card for the rows'. */
  const actionButton = (action: UploadAction, className: string, label = actionLabel(action, status.state), recordingNote = recordingLineId) => {
    const reasons = ENTRY_ACTIONS.includes(action) ? [atStation ? null : remoteId, status.recording ? recordingNote : null, failure === null ? null : staleId].filter((reason) => reason !== null) : [];
    const busy = pending === action;
    return (
      <button key={action} type="button" className={className} aria-disabled={reasons.length > 0 || pending !== null} aria-busy={busy} aria-describedby={reasons.length > 0 ? reasons.join(" ") : undefined} onClick={() => act(action)}>
        {label}
      </button>
    );
  };

  return (
    <>
      {notices.map((notice) => (
        <div key={notice.id} id={saysElsewhere(notice) ? remoteId : undefined} className={`upload-notice upload-notice--${notice.id}`} role="note">
          {ATTENTION_NOTICES.includes(notice.id) && (
            <>
              <UploadMark shape="attention" />{" "}
            </>
          )}
          <strong>{notice.headline}</strong> {notice.detail}
        </div>
      ))}
      {failure !== null && (
        <p id={staleId} className="settings-note tone-warning">
          Upload's state could not be read again, so it is shown as last read: {failure}
        </p>
      )}
      {entry !== null && atStation ? (
        <UploadEntryForm mode={entry} status={status} stale={failure !== null} controlToken={controlToken} operatorName={operatorName} backend={backend} onStatus={adopt} onClose={closeEntry} />
      ) : (
        <>
          <section className={`upload-state upload-state--${markShape(status.line.shape)}`} aria-label="Upload state">
            <UploadStateText status={status} headingRef={stateLine} />
            <div className="upload-state-actions">{knownActions(status).map((action, index) => actionButton(action, index === 0 ? "settings-primary" : "settings-quiet"))}</div>
            <Announcement status={status} />
          </section>
          {refused !== null && (
            <p className="upload-refusal" role="alert">
              {refused}
            </p>
          )}
          {status.recording && lineOpensForm && (
            <p id={recordingLineId} className="settings-note">
              {HELD_WHILE_RECORDING}
            </p>
          )}
          {status.state === "not_set_up" && <SettingUp />}
          <ConnectionTest test={status.test} connection={status.setup.connection.sentence} shown={checksShown} onShown={setChecksShown} />
          <AutoSwitch status={status} atStation={atStation} remoteId={remoteId} busy={pending !== null} onSwitch={(on) => run("auto", () => backend.setAuto(controlToken, on))} />
          <Card title="Batches" lead={status.batches_note}>
            <UploadBatchList status={status} holding={{ onPress: holdOrRelease, busy: pending !== null, pending: pending?.startsWith("hold:") ? pending.slice("hold:".length) : null }}>
              {status.never_note !== "" && <p className="settings-note">{status.never_note}</p>}
            </UploadBatchList>
          </Card>
          <Card title="Set-up">
            {status.recording && (
              <p id={recordingId} className="settings-note">
                {HELD_WHILE_RECORDING}
              </p>
            )}
            <ul className="upload-setup">
              <SetupRow title="Where recordings go" sentence={status.setup.settings.sentence} set={status.setup.settings.set}>
                {status.setup.settings.set && actionButton("change_settings", "settings-quiet", "Change", recordingId)}
              </SetupRow>
              <SetupRow title="Access key" sentence={status.setup.key.sentence} set={status.setup.key.present}>
                {status.setup.settings.set && actionButton(status.setup.key.present ? "replace_key" : "enter_key", "settings-quiet", undefined, recordingId)}
                {status.setup.key.present && (
                  <button type="button" className="settings-danger" aria-disabled={pending !== null} aria-busy={pending === "forget"} onClick={() => pending === null && setForgetting(true)}>
                    Forget key
                  </button>
                )}
              </SetupRow>
              <SetupRow title="Connection" sentence={status.setup.connection.sentence} sentenceId={connectionId} set={status.test.current && status.test.passed === true}>
                {/* Held, with the row's own sentence as the reason, while there is nothing to test with. */}
                <button
                  type="button"
                  className="settings-quiet"
                  aria-disabled={!status.setup.connection.testable || status.test.running || pending !== null}
                  aria-describedby={connectionId}
                  aria-busy={pending === "test"}
                  onClick={() => status.setup.connection.testable && !status.test.running && act("test")}
                >
                  Test connection
                </button>
              </SetupRow>
            </ul>
          </Card>
          <WhatGoesWhere status={status} />
        </>
      )}
      {forgetting &&
        createPortal(
          <ForgetKeyDialog
            autoOn={status.auto.on}
            keyLeft={status.notices.find((notice) => notice.id === "key_left") ?? null}
            onKeep={() => setForgetting(false)}
            onForget={() => {
              setForgetting(false);
              run("forget", () => backend.forgetKey(controlToken, operatorName));
            }}
          />,
          document.body,
        )}
    </>
  );
}

/** Says the state line aloud when the state changes, and not each second while a count in it moves. */
function Announcement({ status }: { status: UploadStatus }) {
  const [said, setSaid] = useState({ state: status.state, headline: status.headline });
  if (said.state !== status.state) setSaid({ state: status.state, headline: status.headline });
  return (
    <p className="visually-hidden" role="status">
      {said.headline}
    </p>
  );
}

/** What setting upload up consists of, shown until it is set up. */
function SettingUp() {
  return (
    <Card title="Setting it up" lead="Once for this station, at the station computer.">
      <ol className="upload-setting-up">
        <li>
          <strong>Say where recordings go.</strong> Import the settings file your team hands out, or type the storage address, the bucket and three folders.
        </li>
        <li>
          <strong>Enter the access key.</strong> Once. It is handed straight to the station, which says where it keeps it, and is never shown again.
        </li>
        <li>
          <strong>Test the connection.</strong> The station checks that it can reach the storage and write there, before any recording is sent.
        </li>
      </ol>
      <p className="settings-note">
        <strong>Until upload is set up, nothing changes.</strong> Recording works as before, and nothing leaves this computer.
      </p>
    </Card>
  );
}

/** One row of the set-up: whether it is set, as a mark and a word, the backend's sentence, and its buttons. */
function SetupRow({ title, sentence, sentenceId, set, children }: { title: string; sentence: string; sentenceId?: string; set: boolean; children?: React.ReactNode }) {
  return (
    <li className="upload-setup-row">
      <UploadMark shape={set ? "ok" : "off"} />
      <div className="upload-setup-main">
        <span className="settings-list-name">
          {title}
          <span className="visually-hidden">{set ? ": in place" : ": not in place"}</span>
        </span>
        <span className="settings-note" id={sentenceId}>
          {sentence}
        </span>
        <div className="upload-setup-buttons">{children}</div>
      </div>
    </li>
  );
}

/** The one switch. It is switched on at the station computer only, and not before the station can upload: until
 * then it is held, with the backend's reason beside it. Switching it off is open to any device at any time. */
function AutoSwitch({ status, atStation, remoteId, busy, onSwitch }: { status: UploadStatus; atStation: boolean; remoteId: string; busy: boolean; onSwitch: (on: boolean) => void }) {
  const baseId = useId();
  // The backend says why it cannot be switched on from here; the page adds its own check of where it was opened.
  const held = !status.auto.on && (status.auto.held !== null || !status.ready || !atStation);
  // What stands under the switch: its own sentence, what holds Upload now and the switch, and why the switch
  // cannot be switched on here. Each is said once: the backend often sends one sentence for two of them.
  const lines = [status.auto.sentence, status.held, status.auto.held].filter((line, index, all): line is string => line !== null && line !== "" && all.indexOf(line) === index);
  // A held switch points at all of them, and at the notice about the station computer where that is why.
  const reasons = [...(held ? lines.map((_line, index) => `${baseId}-${index}`) : lines.length > 0 ? [`${baseId}-0`] : []), ...(held && !atStation ? [remoteId] : [])];
  return (
    <section className="settings-card" aria-label="Upload automatically">
      <button
        type="button"
        role="switch"
        className="upload-switch"
        aria-checked={status.auto.on}
        aria-label="Upload automatically"
        aria-disabled={held || busy}
        aria-describedby={reasons.length > 0 ? reasons.join(" ") : undefined}
        onClick={() => !held && !busy && onSwitch(!status.auto.on)}
      >
        <span className="upload-switch-track" aria-hidden="true">
          <span className="upload-switch-thumb" />
        </span>
        <span className="upload-switch-name" aria-hidden="true">
          Upload automatically
        </span>
        {/* The word as well as the thumb's place and colour. */}
        <span className="upload-switch-word" aria-hidden="true">
          {status.auto.on ? "On" : "Off"}
        </span>
      </button>
      {lines.map((line, index) => (
        <p key={line} className="settings-note" id={`${baseId}-${index}`}>
          {line}
        </p>
      ))}
    </section>
  );
}

/** One check of the test: its mark, what was checked, what was found, and what to do when it failed. */
function CheckRow({ check }: { check: UploadCheck }) {
  return (
    <li className={`upload-check upload-check--${checkMark(check.state)}`}>
      <UploadMark shape={checkMark(check.state)} />
      <div className="upload-check-main">
        <span className="settings-list-name">{check.title}</span>
        {check.sentence !== "" && <span className="settings-note">{check.sentence}</span>}
        {check.steps.length > 0 && (
          <ol className="upload-steps" aria-label={`What to check: ${check.title}`}>
            {check.steps.map((step) => (
              <li key={step}>{step}</li>
            ))}
          </ol>
        )}
      </div>
      <span className="upload-check-word">{check.word}</span>
    </li>
  );
}

/** The connection test: how far it is while it runs, every check in its group, and the report to copy. Listed
 * by itself while a test runs or after one failed; a passed one is listed when the operator asks. A test made
 * with other settings or another key than those in force is an earlier one: the card says so with the backend's
 * sentence about the connection, and does not open by itself. */
function ConnectionTest({ test, connection, shown, onShown }: { test: UploadTest; connection: string; shown: boolean | null; onShown: (shown: boolean) => void }) {
  // How the report was handed over: copied, or shown to be copied by hand where the browser will not copy.
  const [copied, setCopied] = useState<"copied" | "by_hand" | null>(null);
  const listId = useId();
  if (test.of === 0) return null;
  const earlier = !test.running && !test.current;
  const open = shown ?? (test.running || (test.current && test.passed === false));
  /** Copy the report; a browser that refuses (a page not served from this computer) shows it to be selected. */
  const copy = () => {
    // The report is the backend's text, which holds no address, folder or key.
    Promise.resolve()
      .then(() => navigator.clipboard.writeText(test.report))
      .then(
        () => setCopied("copied"),
        () => setCopied("by_hand"),
      );
  };
  return (
    <section className="settings-card" aria-label="Connection test">
      <div className="upload-test-head">
        <h3>Connection test</h3>
        <span className="upload-test-count">
          {test.checked} of {test.of} checked
        </span>
        <button type="button" className="settings-quiet" aria-expanded={open} aria-controls={listId} onClick={() => onShown(!open)}>
          {open ? "Hide the checks" : "Show the checks"}
        </button>
      </div>
      {test.running && <progress className="upload-test-bar" max={test.of} value={test.checked} aria-label="How far the connection test is" />}
      {earlier && <p className="settings-note">{connection} The checks below are the earlier test's.</p>}
      <div id={listId} hidden={!open}>
        {test.groups.map((group) => (
          <section key={group.id} aria-label={group.title}>
            <h4 className="check-group">
              {group.title}
              {group.note !== "" && <span className="upload-group-note"> {group.note}</span>}
            </h4>
            <ul className="upload-checks">
              {group.checks.map((check) => (
                <CheckRow key={check.id} check={check} />
              ))}
            </ul>
          </section>
        ))}
        {test.report !== "" && (
          <div className="settings-actions">
            <button type="button" className="settings-quiet" onClick={copy}>
              Copy the test report
            </button>
            <span className="settings-note" role="status">
              {copied === "copied" ? "Copied. " : ""}
              {test.report_note}
            </span>
          </div>
        )}
        {copied === "by_hand" && <textarea className="settings-input upload-report" readOnly rows={8} aria-label="The test report, to select and copy" value={test.report} />}
      </div>
    </section>
  );
}

/** Where each kind of take is uploaded to, behind a disclosure: the rule, not this station's folders. */
function WhatGoesWhere({ status }: { status: UploadStatus }) {
  if (status.what_goes_where.length === 0) return null;
  return (
    <details className="settings-card upload-rules">
      <summary>What goes where</summary>
      <div className="data-table-wrapper">
        <table className="data-table">
          <thead>
            <tr>
              <th scope="col">A take that is</th>
              <th scope="col">Is uploaded to</th>
            </tr>
          </thead>
          <tbody>
            {status.what_goes_where.map((rule) => (
              <tr key={rule.take}>
                <td>{rule.take}</td>
                <td>{rule.to}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {status.what_goes_where_note !== "" && <p className="settings-note">{status.what_goes_where_note}</p>}
    </details>
  );
}
