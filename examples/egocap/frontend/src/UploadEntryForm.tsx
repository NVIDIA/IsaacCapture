// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/**
 * The one form of the Upload tab: where recordings go, and the access key. It is opened at the station computer
 * only, and what is typed into it is kept nowhere else.
 *
 * Nothing typed is put in React state: every box is an uncontrolled field, read from the page when the operator
 * saves and emptied as soon as its part is sent, and an imported file and a chosen certificate authority file are
 * held in refs that are emptied the same way. So no typed value is written into an attribute of the document, a
 * render, a hook's state, web storage, the address or a log line, and closing the form by any way leaves none.
 *
 * What an imported settings file sets is never put on the screen: each box the file sets stays empty and says
 * beside it that the file sets it, and typing in the box uses the typed value in place of the file's. A file in
 * which anything is named like a key is refused before anything of it is kept or sent.
 *
 * Nothing here invites a browser to remember the key. The form is not a `<form>` and has no submit button, no
 * box has a `name`, and the key's boxes are text boxes whose characters are drawn as dots by the style sheet and
 * by their own style, not password boxes: a browser offers to save what looks like a login or a new password,
 * and these look like neither. Where a browser cannot draw the dots, the boxes are password boxes marked as a
 * one-time code, which a browser does not save. Copying, cutting and dragging out of a key box do nothing.
 *
 * Save and test sends the settings, then the key, then starts the connection test, and stops at the first
 * refusal with the backend's sentence. A refused setting is named and what was typed for the settings stays to
 * be corrected, while the key's boxes are emptied and the key is entered again; a refusal of the settings file
 * empties what was imported. A refused key is not kept on the page either. A refusal that says this page is not
 * the station computer's (403) empties everything and closes the form.
 *
 * Opened for a change, every box is empty and only the boxes filled in are sent; the backend keeps the rest.
 * A change of the storage address, the certificate authority or the proxy makes the backend forget the key, and
 * the form then asks for the key before it tests.
 */
import { useEffect, useId, useLayoutEffect, useRef, useState, type ClipboardEvent, type CSSProperties, type DragEvent, type KeyboardEvent } from "react";
import { useEscapeToClose } from "./settingsParts";
import { SettingsParseError } from "./settingsApi";
import {
  AUTHORITY_FILE_TOO_LARGE,
  MAX_AUTHORITY_FILE_BYTES,
  MAX_SETTINGS_FILE_BYTES,
  readSettingsFile,
  SETTINGS_FILE_TOO_LARGE,
  UPLOAD_SETTING_NAMES,
  UploadHttpError,
  uploadFailure,
  type UploadBackend,
  type UploadKey,
  type UploadSettingsValues,
  type UploadStatus,
} from "./uploadApi";

/** What the form is opened for: a first set-up, a change of what is saved, or the key alone. */
export type UploadEntryMode = "first" | "change" | "key";

/** The settings typed as text, by the backend's names. */
const TEXT_SETTINGS = ["endpoint", "bucket", "region", "kept_folder", "aligned_folder", "flagged_folder"] as const;

/** The settings typed as numbers, each with its label. What an empty box comes to is the station's to say. */
const NUMBER_SETTINGS: ReadonlyArray<{ name: string; label: string }> = [
  { name: "connect_timeout_s", label: "Give up waiting to connect after (seconds)" },
  { name: "read_timeout_s", label: "Give up waiting for an answer after (seconds)" },
  { name: "part_size_mb", label: "Size of each part of a large file (MB)" },
  { name: "parts_at_once", label: "Parts sent at once" },
  { name: "speed_limit_mb_s", label: "Speed limit (MB a second, 0 for none)" },
  { name: "attempts", label: "Tries before uploading stops" },
];

/** The key's parts, by the names the backend takes them under and names them by in a refusal. These names are
 * used in the request alone: no box carries one, since a browser's password manager goes by such names. */
const KEY_PARTS = ["access_key_id", "secret_key", "session_token"] as const;

/** What stands in a key box's `id`, which says nothing of what the box holds. */
const KEY_BOX_IDS: Record<(typeof KEY_PARTS)[number], string> = { access_key_id: "part-1", secret_key: "part-2", session_token: "part-3" };

/** What the page says of a chosen file it cannot use. Fixed words: nothing of the file is quoted. */
const FILE_UNREADABLE = "This file could not be read.";

/** Said beside a box whose value the imported file sets, in place of the value. */
const SET_BY_FILE = "Set by the settings file.";

/** Said with a refused save of the settings when the key's boxes held something. */
const KEY_EMPTIED = "The access key's boxes were emptied: enter the key again before you save.";

/** Said with a refusal of the settings file itself. */
const FILE_DROPPED = "The settings file is no longer held by this form: import it again once it is corrected.";

/** Why Save and test is held while the newest read of upload's state failed. */
const SAVE_WAITS = "Upload's state could not be read again, so nothing is sent from this form until it is: this page cannot tell at the moment that it is still the station computer's.";

/** A refusal as the form shows it. */
interface Refusal {
  /** The sentence: the backend's, or one of the page's fixed ones for a file it could not use. */
  message: string;
  /** The box it names, by the backend's name for it; null when it names none. */
  field: string | null;
  /** What the form did about it, in the page's own fixed sentences. */
  also: string[];
}

/** What the Upload tab gives its form. */
export interface UploadEntryFormProps {
  /** What the form is opened for. */
  mode: UploadEntryMode;
  /** The status as last read: whether a key is held, and which settings are set. */
  status: UploadStatus;
  /** Whether the newest read of the status failed. Nothing is sent meanwhile: the page cannot tell then that it
   * is still the station computer's. */
  stale: boolean;
  /** The run's control token. */
  controlToken: string;
  /** Who is saving, shown later as "saved by"; null when the page has no operator name. */
  operatorName: string | null;
  /** The calls the form makes. */
  backend: Pick<UploadBackend, "saveSettings" | "saveKey" | "startTest">;
  /** Told each answer as it arrives, so the tab behind the form is current when the form closes. */
  onStatus: (status: UploadStatus) => void;
  /** Asked for when the form is done with: saved, cancelled, or refused as not the station computer's. `failure`
   * is the backend's sentence for a save it refused that way, or for a test that could not be started after
   * everything was saved. */
  onClose: (failure?: string) => void;
}

/** The headline and the line under it, by what the form asks for. */
function lead(settings: boolean, key: boolean, change: boolean): [string, string] {
  if (!settings && !key) return ["Saved.", "Starting the connection test."];
  if (settings && key) return ["Say where recordings go, and enter the access key.", "Both stay on this computer. Once saved, neither is shown again, on this page or anywhere else."];
  if (key) return ["Enter the access key.", "It stays on this computer. Once saved, it is not shown again, on this page or anywhere else."];
  if (change) return ["Change where recordings go.", "Nothing that is saved is shown, so every box is empty. Fill in only what changes: a box left empty keeps what is saved."];
  return ["Say where recordings go.", "It stays on this computer. Once saved, it is not shown again, on this page or anywhere else."];
}

/** What every box is drawn with: nothing is completed, corrected, remembered or filled in by the browser or by a
 * password manager's extension. */
const NO_HELP = { autoCapitalize: "off", autoCorrect: "off", spellCheck: false, "data-1p-ignore": true, "data-lpignore": "true", "data-bwignore": true, "data-form-type": "other" } as const;

/** The attributes of a box that holds a storage setting. */
const PLAIN_BOX = { type: "text", autoComplete: "off", className: "settings-input", ...NO_HELP } as const;

/** The dots of a masked text box, also set on the box itself so they do not depend on the style sheet. */
const DOTS = { WebkitTextSecurity: "disc", textSecurity: "disc" } as CSSProperties;

/** Whether this browser can draw a text box's characters as dots. */
export function canMaskText(css: { supports: (property: string, value: string) => boolean } | undefined = globalThis.CSS): boolean {
  return typeof css?.supports === "function" && (css.supports("-webkit-text-security", "disc") || css.supports("text-security", "disc"));
}

/** The attributes of a box that holds a part of the key. Masked, it is a text box drawn as dots: not a password
 * box, so no browser takes the form for a login or a new password and offers to save it. Where the dots cannot
 * be drawn it is a password box marked as a one-time code, the one kind of password box a browser does not
 * offer to save. */
function keyBox(masked: boolean) {
  return masked ? ({ type: "text", autoComplete: "off", className: "settings-input upload-key-box", style: DOTS, ...NO_HELP } as const) : ({ type: "password", autoComplete: "one-time-code", className: "settings-input", ...NO_HELP } as const);
}

/** Do nothing where a browser would copy, cut or drag a key box's text out of it. */
function keep(event: ClipboardEvent | DragEvent) {
  event.preventDefault();
}

/** Show the form, send what it holds when the operator saves, and leave nothing of it behind. */
export function UploadEntryForm({ mode, status, stale, controlToken, operatorName, backend, onStatus, onClose }: UploadEntryFormProps) {
  const change = mode === "change";
  const which = status.setup.settings.which;
  // Which parts are still to send. The settings part closes once it is saved; the key part opens when the
  // backend forgot the key over a changed address.
  const [settingsOpen, setSettingsOpen] = useState(mode !== "key");
  const [keyOpen, setKeyOpen] = useState(mode === "key" || !status.setup.key.present);
  // The backend's sentences for a key it forgot over this change, shown above the key's boxes.
  const [keyAsked, setKeyAsked] = useState<[string, string] | null>(null);
  const [busy, setBusy] = useState(false);
  const [refusal, setRefusal] = useState<Refusal | null>(null);
  // Which settings an imported file sets (their names, never their values), whether a certificate authority file
  // is chosen, whether the key has a third part, and how the proxy is set. None of these is a typed value.
  const [fileSets, setFileSets] = useState<readonly string[] | null>(null);
  const [authorityChosen, setAuthorityChosen] = useState(false);
  const [expiring, setExpiring] = useState(false);
  const [proxyKind, setProxyKind] = useState("");
  // Whether the key's boxes are text boxes drawn as dots; decided once, by what this browser can draw.
  const [masked] = useState(() => canMaskText());
  // The imported file's values and the chosen certificate authority's text: sent with the settings, then dropped.
  const importedValues = useRef<UploadSettingsValues | null>(null);
  const authorityText = useRef<string | null>(null);
  // Every box and every control a refusal can name, by the backend's name for it. A refusal's `field` is looked
  // up here and nowhere else, so whatever the backend sends as a name is never part of a selector.
  const boxes = useRef(new Map<string, HTMLInputElement | HTMLSelectElement | HTMLButtonElement>());
  // False once the form has left the page: a save that is on its way then sends nothing more.
  const shown = useRef(true);
  const more = useRef<HTMLDetailsElement>(null);
  const headline = useRef<HTMLHeadingElement>(null);
  const settingsFile = useRef<HTMLInputElement>(null);
  const authorityFile = useRef<HTMLInputElement>(null);
  const refusalId = useId();
  const waitsId = useId();
  const baseId = useId();
  const operator = operatorName === null || operatorName === "" ? null : operatorName;

  /** One of the form's boxes, by the backend's name for what it holds. */
  const box = (name: string) => boxes.current.get(name) ?? null;
  /** What a box holds now. */
  const typed = (name: string): string => box(name)?.value ?? "";
  /** Put a value in a box, or empty it. */
  const put = (name: string, value: string) => {
    const target = box(name);
    if (target !== null) target.value = value;
  };
  /** Whether a tick box of the form is ticked. */
  const ticked = (name: string): boolean => (box(name) as HTMLInputElement | null)?.checked === true;

  /** Drop the imported file's values. */
  const dropFile = () => {
    importedValues.current = null;
    setFileSets(null);
  };
  /** Empty every box that holds a storage setting, and drop the files' values. */
  const emptySettings = () => {
    for (const name of [...TEXT_SETTINGS, ...NUMBER_SETTINGS.map((setting) => setting.name), "proxy_address", "addressing_style"]) put(name, "");
    authorityText.current = null;
    dropFile();
    setAuthorityChosen(false);
    setProxyKind("");
  };
  /** Empty the key's boxes; says whether any held something. */
  const emptyKey = (): boolean => {
    const held = KEY_PARTS.some((name) => typed(name) !== "");
    KEY_PARTS.forEach((name) => put(name, ""));
    return held;
  };

  // The form takes focus when it opens, at its headline, so a screen reader starts with what it asks for.
  useEffect(() => headline.current?.focus(), []);
  // Whatever takes the form off the page, nothing typed or imported outlives it: every box is emptied, also the
  // ones no longer drawn, and the files' values are dropped.
  useLayoutEffect(() => {
    const all = boxes.current;
    shown.current = true;
    return () => {
      shown.current = false;
      for (const target of all.values()) if (!(target instanceof HTMLButtonElement)) target.value = "";
      importedValues.current = null;
      authorityText.current = null;
    };
  }, []);
  // A refusal moves focus to the box it names, opening More settings when the box is in there.
  useLayoutEffect(() => {
    if (refusal === null || refusal.field === null) return;
    const target = boxes.current.get(refusal.field);
    if (target === undefined || !target.isConnected) return;
    if (more.current !== null && more.current.contains(target)) more.current.open = true;
    target.focus();
  }, [refusal]);

  /** Keep the values of a chosen settings file for the save. Nothing of them is put on the screen: the form says
   * only which boxes the file sets. A file too large for the backend is not read, and one that holds anything
   * named like a key is refused with nothing of it kept. */
  const importSettings = async (file: File) => {
    dropFile();
    if (file.size > MAX_SETTINGS_FILE_BYTES) return setRefusal({ message: SETTINGS_FILE_TOO_LARGE, field: "settings", also: [] });
    try {
      const values = readSettingsFile(await file.text());
      if (!shown.current) return;
      importedValues.current = values;
      // Names this page knows, and no other: a name in a file is the file's to choose.
      setFileSets(UPLOAD_SETTING_NAMES.filter((name) => Object.hasOwn(values, name)));
      setRefusal(null);
    } catch (error) {
      // Only the page's own fixed sentence is shown: a reader's own message can quote the file.
      setRefusal({ message: error instanceof SettingsParseError ? error.message : FILE_UNREADABLE, field: "settings", also: [] });
    }
  };

  /** Hold a chosen certificate authority file's text until the settings are saved. A file larger than the
   * backend takes is not read. */
  const chooseAuthority = async (file: File) => {
    if (file.size > MAX_AUTHORITY_FILE_BYTES) return setRefusal({ message: AUTHORITY_FILE_TOO_LARGE, field: "ca_pem", also: [] });
    try {
      const text = await file.text();
      if (!shown.current) return;
      authorityText.current = text;
      setAuthorityChosen(true);
      setRefusal(null);
    } catch {
      setRefusal({ message: FILE_UNREADABLE, field: "ca_pem", also: [] });
    }
  };

  /** The settings to send: the imported file's values, each replaced by what is typed in its box. Opened for a
   * change with no file, only the boxes that are filled in are named, and the backend keeps the rest. */
  const collectSettings = (): UploadSettingsValues => {
    const settings: UploadSettingsValues = { ...(importedValues.current ?? {}) };
    for (const name of TEXT_SETTINGS) {
      const value = typed(name).trim();
      if (value !== "") settings[name] = value;
    }
    for (const { name } of NUMBER_SETTINGS) {
      const value = typed(name).trim();
      // Text that is not a number is sent as typed, so the backend's own sentence says which box is wrong.
      if (value !== "") settings[name] = Number.isNaN(Number(value)) ? value : Number(value);
    }
    const style = typed("addressing_style");
    if (style !== "") settings.addressing_style = style;
    if (proxyKind === "address") settings.proxy = typed("proxy_address").trim();
    else if (proxyKind !== "") settings.proxy = proxyKind;
    if (authorityText.current !== null) settings.ca_pem = authorityText.current;
    // The two values a change can take away again: sent empty, which the backend reads as "none".
    if (ticked("clear_ca")) settings.ca_pem = "";
    if (ticked("clear_aligned")) settings.aligned_folder = "";
    return settings;
  };

  /** The key as typed. */
  const collectKey = (): UploadKey => {
    const key: UploadKey = { access_key_id: typed("access_key_id"), secret_key: typed("secret_key") };
    const token = expiring ? typed("session_token") : "";
    return token === "" ? key : { ...key, session_token: token };
  };

  /** Send the settings, then the key, then start the test; stop at the first refusal. */
  const save = async () => {
    if (busy || stale) return;
    setBusy(true);
    setRefusal(null);
    let stage: "settings" | "key" | "test" = settingsOpen ? "settings" : "key";
    try {
      if (settingsOpen) {
        const answer = await backend.saveSettings(controlToken, { settings: collectSettings(), merge: change && importedValues.current === null, operator });
        // The form left the page while the settings were on their way: nothing more is sent.
        if (!shown.current) return;
        // Saved: from here on the page says only that they are set.
        emptySettings();
        setSettingsOpen(false);
        onStatus(answer);
        if (!keyOpen && !answer.setup.key.present) {
          // The backend forgot the key over this change. It is asked for before anything is tested.
          setKeyAsked([answer.headline, answer.detail]);
          setKeyOpen(true);
          return;
        }
      }
      stage = "key";
      if (keyOpen) {
        const key = collectKey();
        // Emptied before the request is answered: whatever the answer, the page holds no key.
        emptyKey();
        const answer = await backend.saveKey(controlToken, key, operator);
        if (!shown.current) return;
        onStatus(answer);
        setKeyOpen(false);
      }
      stage = "test";
      const answer = await backend.startTest(controlToken);
      if (!shown.current) return;
      onStatus(answer);
      onClose();
    } catch (error) {
      if (!shown.current) return;
      const sentence = uploadFailure(error);
      // Everything is saved and only the test could not be started: the tab says why, and offers the test again.
      if (stage === "test") return onClose(sentence);
      if (error instanceof UploadHttpError && error.status === 403) {
        // The station does not take this page for its own computer's: nothing typed stays, and the form goes.
        emptySettings();
        emptyKey();
        return onClose(sentence);
      }
      const field = error instanceof UploadHttpError ? error.field : null;
      const also: string[] = [];
      if (stage === "settings") {
        // A key is not left waiting in its boxes behind settings that are still to be corrected.
        if (emptyKey()) also.push(KEY_EMPTIED);
        if (field === "settings" && importedValues.current !== null) {
          // The file itself was refused: what was read from it is dropped.
          dropFile();
          also.push(FILE_DROPPED);
        }
      }
      setRefusal({ message: sentence, field, also });
    } finally {
      if (shown.current) setBusy(false);
    }
  };

  /** Empty every box and close, sending nothing. */
  const cancel = () => {
    emptySettings();
    emptyKey();
    onClose();
  };

  // Escape cancels the form, as its button does; the dialog around it leaves Escape to the form meanwhile.
  useEscapeToClose(true, () => !busy && cancel());

  /** Enter in a box saves, as a form's own submit would. */
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== "Enter" || event.nativeEvent.isComposing) return;
    const target = event.target;
    if (!(target instanceof HTMLInputElement) || (target.type !== "text" && target.type !== "password")) return;
    event.preventDefault();
    void save();
  };

  /** A box's id, unique to this form. */
  const id = (name: string) => `${baseId}-${name}`;
  /** Whether the imported file sets a setting. */
  const fromFile = (name: string) => fileSets !== null && fileSets.includes(name);
  /** What registers a box under its name, marks it as the one a refusal names, and ties it to what is said of it. */
  const named = (name: string) => {
    const said = [refusal?.field === name ? refusalId : null, fromFile(name) ? id(`${name}-file`) : null].filter((part) => part !== null);
    return {
      ref: (element: HTMLInputElement | HTMLSelectElement | HTMLButtonElement | null) => {
        // A box that leaves the page stays known until the form empties it.
        if (element !== null) boxes.current.set(name, element);
      },
      "aria-invalid": refusal?.field === name ? true : undefined,
      "aria-describedby": said.length > 0 ? said.join(" ") : undefined,
    };
  };
  /** What a key box is drawn with. */
  const keyPart = (name: (typeof KEY_PARTS)[number]) => ({ id: id(KEY_BOX_IDS[name]), ...keyBox(masked), ...named(name), onCopy: keep, onCut: keep, onDragStart: keep });
  /** The line beside a box the imported file sets. */
  const fileNote = (name: string) =>
    fromFile(name) && (
      <span className="settings-note upload-from-file" id={id(`${name}-file`)}>
        {SET_BY_FILE}
      </span>
    );
  const [title, under] = lead(settingsOpen, keyOpen, change);
  // What an empty box or an unchosen choice comes to, said without naming a value.
  const unset = fileSets !== null ? "As the settings file sets it, else the station's usual" : change ? "As saved" : "The station's usual";
  // The backend's own notice that this station holds a key in memory, when it sent one: where a key goes.
  const inMemory = status.notices.find((notice) => notice.id === "memory") ?? null;

  return (
    // Not a <form>: with no form to submit, a browser has nothing to take for a login to remember.
    <div className="upload-entry" role="form" aria-labelledby={id("title")} onKeyDown={onKeyDown}>
      <div className="upload-state upload-state--entering">
        <div className="upload-state-text">
          <h4 ref={headline} id={id("title")} tabIndex={-1} className="upload-state-headline">
            {title}
          </h4>
          <p className="upload-state-detail">{under}</p>
        </div>
      </div>
      {refusal !== null && (
        <div id={refusalId} className="upload-refusal" role="alert">
          <p>{refusal.message}</p>
          {refusal.also.map((sentence) => (
            <p key={sentence}>{sentence}</p>
          ))}
        </div>
      )}
      {!settingsOpen && mode !== "key" && <p className="settings-note tone-positive">Where recordings go is saved. This page says only that it is set.</p>}
      {settingsOpen && (
        <fieldset className="settings-card upload-entry-part">
          <legend>Where recordings go</legend>
          <p className="settings-lead">Kept in this station's settings file, on this computer only.</p>
          <div className="upload-import">
            <input
              ref={settingsFile}
              type="file"
              accept=".json,application/json"
              className="visually-hidden"
              tabIndex={-1}
              aria-label="Choose the settings file"
              onChange={(event) => {
                const file = event.target.files?.[0];
                // The chooser is emptied at once, so it does not go on naming the file.
                event.target.value = "";
                if (file !== undefined) void importSettings(file);
              }}
            />
            <button type="button" className="settings-quiet" {...named("settings")} onClick={() => settingsFile.current?.click()}>
              Import settings file
            </button>
            {fileSets !== null && (
              <button type="button" className="settings-quiet" onClick={dropFile}>
                Do not use the settings file
              </button>
            )}
            <span className="settings-note" role="status">
              {fileSets !== null
                ? "The settings file is read. What it sets is not shown: each box it sets says so, and stays empty. Type in a box only to use another value than the file's. Then save."
                : "Your team hands out one file for all stations. It sets everything on this side, and it holds no key."}
            </span>
          </div>
          <div className="upload-fields">
            <label htmlFor={id("endpoint")}>Storage address</label>
            <div>
              <input id={id("endpoint")} inputMode="url" {...PLAIN_BOX} {...named("endpoint")} />
              {fileNote("endpoint")}
              <span className="settings-note">The storage's web address, as your team gave it.</span>
            </div>
            <label htmlFor={id("bucket")}>Bucket</label>
            <div>
              <input id={id("bucket")} {...PLAIN_BOX} {...named("bucket")} />
              {fileNote("bucket")}
              <span className="settings-note">The storage's name for where recordings are kept.</span>
            </div>
            <label htmlFor={id("region")}>Region</label>
            <div>
              <input id={id("region")} {...PLAIN_BOX} {...named("region")} />
              {fileNote("region")}
              <span className="settings-note">It must match the storage.</span>
            </div>
            <label htmlFor={id("kept_folder")}>Folder for kept takes</label>
            <div>
              <input id={id("kept_folder")} {...PLAIN_BOX} {...named("kept_folder")} />
              {fileNote("kept_folder")}
            </div>
            <label htmlFor={id("aligned_folder")}>Folder for time-aligned copies</label>
            <div>
              <input id={id("aligned_folder")} {...PLAIN_BOX} {...named("aligned_folder")} />
              {fileNote("aligned_folder")}
              <span className="settings-note">It may be left empty on a station that makes none. Then none are uploaded.</span>
              {change && which.aligned_folder && (
                <label className="settings-check">
                  <input type="checkbox" {...named("clear_aligned")} />
                  Stop uploading time-aligned copies from this station
                </label>
              )}
            </div>
            <label htmlFor={id("flagged_folder")}>Folder for flagged and quarantined takes</label>
            <div>
              <input id={id("flagged_folder")} {...PLAIN_BOX} {...named("flagged_folder")} />
              {fileNote("flagged_folder")}
            </div>
          </div>
          <details ref={more} className="upload-more">
            <summary>
              More settings
              <span className="settings-note"> Address style, certificate authority file, proxy, time-outs, part size, speed limit. The settings file sets these.</span>
            </summary>
            <div className="upload-fields">
              <label htmlFor={id("addressing_style")}>Address style</label>
              <div>
                <select id={id("addressing_style")} className="settings-input" defaultValue="" {...named("addressing_style")}>
                  <option value="">{unset}</option>
                  <option value="path">Bucket in the path</option>
                  <option value="virtual">Bucket in the host name</option>
                </select>
                {fileNote("addressing_style")}
              </div>
              <span id={id("authority")}>Certificate authority file</span>
              <div role="group" aria-labelledby={id("authority")}>
                <input
                  ref={authorityFile}
                  type="file"
                  accept=".pem,.crt,.cer,application/x-pem-file"
                  className="visually-hidden"
                  tabIndex={-1}
                  aria-label="Choose the certificate authority file"
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    event.target.value = "";
                    if (file !== undefined) void chooseAuthority(file);
                  }}
                />
                <button type="button" className="settings-quiet" {...named("ca_pem")} onClick={() => authorityFile.current?.click()}>
                  Choose a file
                </button>
                {fileNote("ca_pem")}
                {/* Said without the file's name: a name can be the organisation's. */}
                <span className="settings-note">
                  {" "}
                  {authorityChosen ? "A file is chosen. It is sent when you save." : change ? (which.ca_pem ? "One is saved. It is kept unless you choose another." : "None is saved: this computer's built-in list is used.") : "None chosen: this computer's built-in list, unless the settings file sets one."}
                </span>
                {authorityChosen && (
                  <button
                    type="button"
                    className="settings-quiet"
                    onClick={() => {
                      authorityText.current = null;
                      setAuthorityChosen(false);
                    }}
                  >
                    Do not use the file
                  </button>
                )}
                {change && which.ca_pem && !authorityChosen && (
                  <label className="settings-check">
                    <input type="checkbox" {...named("clear_ca")} />
                    Go back to this computer's built-in list
                  </label>
                )}
              </div>
              <label htmlFor={id("proxy")}>Proxy</label>
              <div>
                <select id={id("proxy")} className="settings-input" value={proxyKind} onChange={(event) => setProxyKind(event.target.value)} {...named("proxy")}>
                  <option value="">{unset}</option>
                  <option value="none">None</option>
                  <option value="system">This computer's</option>
                  <option value="address">An address</option>
                </select>{" "}
                {/* Always on the page, so it is emptied with the rest; shown only when it is used. */}
                <input aria-label="Proxy address" hidden={proxyKind !== "address"} inputMode="url" {...PLAIN_BOX} {...named("proxy_address")} />
                {fileNote("proxy")}
              </div>
              {NUMBER_SETTINGS.map((setting) => (
                <NumberBox key={setting.name} id={id(setting.name)} label={setting.label} note={`Left empty: ${unset.charAt(0).toLowerCase()}${unset.slice(1)}.`} fileNote={fileNote(setting.name)} named={named(setting.name)} />
              ))}
            </div>
          </details>
          {change && (
            <p className="settings-note upload-warning-note">
              Changing the storage address, the certificate authority or the proxy forgets the access key: a key is kept only for the storage it was entered for. This page then asks for the key again.
            </p>
          )}
          <p className="settings-note">What you type is shown while you type; what the settings file sets is not shown. Once saved, this page says only that they are set.</p>
        </fieldset>
      )}
      {keyOpen && (
        <fieldset className="settings-card upload-entry-part">
          <legend>Access key</legend>
          {keyAsked !== null && (
            <p className="upload-refusal" role="alert">
              {keyAsked[0]} {keyAsked[1]}
            </p>
          )}
          {/* Where the station keeps a key is the station's to say: its notice when it sent one, else its row. */}
          <p className="settings-lead">
            {inMemory !== null ? `${inMemory.headline} ${inMemory.detail}` : "Handed to this station when you save, and to nothing else. Once saved, the Access key row says where the station keeps it."}
          </p>
          <div className="upload-fields">
            <label htmlFor={id(KEY_BOX_IDS.access_key_id)}>Access key ID</label>
            <div>
              <input {...keyPart("access_key_id")} />
              <span className="settings-note">The first of the two parts you were given.</span>
            </div>
            <label htmlFor={id(KEY_BOX_IDS.secret_key)}>Secret key</label>
            <div>
              <input {...keyPart("secret_key")} />
              <span className="settings-note">The second part.</span>
            </div>
          </div>
          <p className="settings-note">Each part is drawn as dots as you type, and is never shown afterwards. If the browser all the same offers to save or remember it, choose Never and tell your team.</p>
          <label className="settings-check">
            <input
              type="checkbox"
              checked={expiring}
              onChange={(event) => {
                // A third part typed and then unticked is not left behind in a box that is no longer drawn.
                if (!event.target.checked) put("session_token", "");
                setExpiring(event.target.checked);
              }}
            />
            This key runs out after some hours or days
          </label>
          <p className="settings-note">Then it came with a third part.</p>
          {expiring && (
            <div className="upload-fields">
              <label htmlFor={id(KEY_BOX_IDS.session_token)}>Session token</label>
              <div>
                <input {...keyPart("session_token")} />
                <span className="settings-note">Enter the key again when it has run out. The page says when.</span>
              </div>
            </div>
          )}
          <p className="upload-callout upload-callout--ok">
            <strong>What protects it.</strong> The station writes the key to no file of its own, no log, no report and no recording, and never sends it back to this page or to any other.
          </p>
          <p className="upload-callout upload-callout--warning">
            <strong>What does not.</strong> Anyone using this computer under this login can upload with the key, and a program run under this login could read it. Ask your team for a key that can only upload.
          </p>
        </fieldset>
      )}
      {stale && (
        <p id={waitsId} className="settings-note tone-warning">
          {SAVE_WAITS}
        </p>
      )}
      <div className="settings-actions">
        {/* Held, not disabled, while it is sent: a disabled button would drop focus out of the dialog. */}
        <button type="button" className="settings-primary" aria-disabled={busy || stale} aria-busy={busy} aria-describedby={stale ? waitsId : undefined} onClick={() => void save()}>
          {busy ? "Saving…" : "Save and test"}
        </button>
        <button type="button" className="settings-quiet" aria-disabled={busy} onClick={() => !busy && cancel()}>
          Cancel
        </button>
      </div>
    </div>
  );
}

/** One number setting: its label, its box, whether the file sets it, and what an empty box means. */
function NumberBox({ id, label, note, fileNote, named }: { id: string; label: string; note: string; fileNote: React.ReactNode; named: Record<string, unknown> }) {
  return (
    <>
      <label htmlFor={id}>{label}</label>
      <div>
        <input id={id} inputMode="decimal" {...PLAIN_BOX} {...named} className="settings-input upload-number" />
        {fileNote}
        <span className="settings-note"> {note}</span>
      </div>
    </>
  );
}
