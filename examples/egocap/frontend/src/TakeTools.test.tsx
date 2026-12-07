// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The rectification tool's way into kept takes: the list a take is chosen from, and the backend's corrected copy as it is read and shown. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react";
import { SettingsHttpError } from "./settingsApi";
import type { CopyJob, CopyOverview } from "./takeApi";
import {
  BROWSING_OFF_FIXTURE,
  COPY_CANCELLED_FIXTURE,
  COPY_DONE_FIXTURE,
  COPY_FAILED_FIXTURE,
  COPY_IDLE_FIXTURE,
  COPY_NAME,
  COPY_OPTIONS_FIXTURE,
  COPY_PAUSED_FIXTURE,
  COPY_RUNNING_FIXTURE,
  TAKE_NAME,
  TAKE_SESSION,
  fakeTakeBackend,
} from "./takeTestDoubles";
import { COPY_POLL_MS, CopyStatus, TakeChooser, TakeToolsCard, asSentence, ended, fieldOfViewWords, sizeWords, useCopyJob, type CopyJobHandle } from "./TakeTools";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

/** A copy as the dialog holds it, for a card that is rendered by itself. */
function handleOf(job: CopyJob | null, failure: string | null = null): CopyJobHandle {
  return { overview: job === null ? null : { job, options: COPY_OPTIONS_FIXTURE }, failure, accept: vi.fn<(overview: CopyOverview) => void>() };
}

function renderCard(job: CopyJob | null = COPY_IDLE_FIXTURE, backend = fakeTakeBackend(), failure: string | null = null) {
  const copy = handleOf(job, failure);
  const onOpen = vi.fn();
  const utils = render(<TakeToolsCard controlToken="tok" backend={backend} copy={copy} onOpen={onOpen} returned={false} />);
  return { ...utils, backend, copy, onOpen };
}

const card = () => screen.getByRole("region", { name: "Recorded takes" });
const chooseButton = () => screen.getByRole("button", { name: /^(Choose a take|Close the list of takes)$/ });
const entries = () => within(screen.getByRole("list", { name: /^Folders in / })).getAllByRole("listitem").map((entry) => entry.textContent);

describe("the card among the cameras", () => {
  it("says what the tool does with a take, and holds the list back until it is asked for", async () => {
    const { backend } = renderCard();
    expect(within(card()).getByText("Look through a kept take frame by frame, as recorded and as corrected, or write a corrected copy of it beside its session. A take is only read.")).toBeTruthy();
    expect(chooseButton().getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByRole("group", { name: "Choose a take" })).toBeNull();
    // Nothing is listed, and nothing of a copy is said, before there is anything to say.
    expect(backend.takes).not.toHaveBeenCalled();
    expect(screen.queryByRole("group", { name: /^Corrected copy of / })).toBeNull();
  });

  it("lists the recording output newest first, enters a folder, and opens a kept take by its whole name", async () => {
    const { backend, onOpen } = renderCard();
    fireEvent.click(chooseButton());
    expect(chooseButton().getAttribute("aria-expanded")).toBe("true");
    await screen.findByRole("list", { name: "Folders in the recording output" });
    expect(backend.takes).toHaveBeenCalledWith("tok", "", expect.any(AbortSignal));
    expect(entries()).toEqual([expect.stringContaining(TAKE_SESSION), expect.stringContaining("session_20261123-090000_older1")]);
    expect(screen.getByText("Folders in the recording output, newest first. A kept take can be opened.")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: `Folder ${TAKE_SESSION}` }));
    await screen.findByRole("list", { name: `Folders in ${TAKE_SESSION}` });
    expect(backend.takes).toHaveBeenLastCalledWith("tok", TAKE_SESSION, expect.any(AbortSignal));
    // Newest first, each said to be a kept take or a folder in words, with when it last changed.
    expect(entries().map((entry) => entry?.replace(/changed .*$/, "changed"))).toEqual(["Look inepisode_4Folder · changed", "Openepisode_3Kept take · changed", "Openepisode_2Kept take · changed"]);
    expect(entries()[0]).toMatch(/changed \d{4}-\d{2}-\d{2} \d{2}:\d{2}$/);
    // The folder that was pressed is gone with its list: focus is on the new folder's line, not on the page behind.
    expect(document.activeElement?.textContent).toBe(`Folders in ${TAKE_SESSION}, newest first. A kept take can be opened.`);

    fireEvent.click(screen.getByRole("button", { name: `Open take ${TAKE_NAME}` }));
    expect(onOpen).toHaveBeenCalledWith(TAKE_NAME);
  });

  it("names a take the capture checks marked bad as flagged or quarantined, never as kept, and still opens it", async () => {
    const marked = { path: TAKE_SESSION, entries: [{ name: "episode_0", take: true, outcome: "kept", mtime: 4 }, { name: "episode_1", take: true, outcome: "flagged", mtime: 3 }, { name: "episode_2", take: true, outcome: "quarantined", mtime: 2 }, { name: "episode_3", take: true, outcome: "something new", mtime: 1 }] };
    const { backend, onOpen } = renderCard(COPY_IDLE_FIXTURE, fakeTakeBackend({ listings: { "": { path: "", entries: [{ name: TAKE_SESSION, take: false, mtime: 1 }] }, [TAKE_SESSION]: marked } }));
    fireEvent.click(chooseButton());
    await screen.findByRole("list", { name: "Folders in the recording output" });
    fireEvent.click(screen.getByRole("button", { name: `Folder ${TAKE_SESSION}` }));
    await screen.findByRole("list", { name: `Folders in ${TAKE_SESSION}` });
    expect(backend.takes).toHaveBeenLastCalledWith("tok", TAKE_SESSION, expect.any(AbortSignal));
    expect(entries().map((entry) => entry?.replace(/ · changed .*$/, ""))).toEqual([
      "Openepisode_0Kept take",
      "Openepisode_1Flagged take, marked bad by the capture checks",
      "Openepisode_2Quarantined take, marked bad by the capture checks",
      // A word this page does not know is not passed off as kept.
      "Openepisode_3Take",
    ]);
    fireEvent.click(screen.getByRole("button", { name: `Open take ${TAKE_SESSION}/episode_1` }));
    expect(onOpen).toHaveBeenCalledWith(`${TAKE_SESSION}/episode_1`);
  });

  it("walks back up by the breadcrumb, which marks the folder being listed", async () => {
    renderCard();
    fireEvent.click(chooseButton());
    fireEvent.click(await screen.findByRole("button", { name: `Folder ${TAKE_SESSION}` }));
    await screen.findByRole("list", { name: `Folders in ${TAKE_SESSION}` });
    const crumbs = within(screen.getByRole("navigation", { name: "Folder" }));
    expect(crumbs.getByRole("button", { name: TAKE_SESSION }).getAttribute("aria-current")).toBe("page");
    expect(crumbs.getByRole("button", { name: "Recordings" }).getAttribute("aria-current")).toBeNull();
    fireEvent.click(crumbs.getByRole("button", { name: "Recordings" }));
    await screen.findByRole("list", { name: "Folders in the recording output" });
    expect(crumbs.getByRole("button", { name: "Recordings" }).getAttribute("aria-current")).toBe("page");
    expect(crumbs.queryByRole("button", { name: TAKE_SESSION })).toBeNull();
  });

  it("never lists one folder's entries under another folder's name while the other is being read", async () => {
    const backend = fakeTakeBackend();
    renderCard(COPY_IDLE_FIXTURE, backend);
    fireEvent.click(chooseButton());
    const folder = await screen.findByRole("button", { name: `Folder ${TAKE_SESSION}` });
    let answer: () => void = () => undefined;
    backend.takes.mockImplementationOnce((_token: string, path: string) => new Promise((resolve) => (answer = () => resolve(backend.state.listings[path]))));
    fireEvent.click(folder);
    // Shown under the session's name, the output's own folders would be opened as takes they are not.
    expect(screen.queryByRole("list")).toBeNull();
    expect(screen.getByText(`Reading ${TAKE_SESSION}…`)).toBeTruthy();
    await act(async () => answer());
    expect(entries()).toHaveLength(3);
    // The folder being listed is read again when it is pressed in the breadcrumb.
    const before = backend.takes.mock.calls.length;
    fireEvent.click(within(screen.getByRole("navigation", { name: "Folder" })).getByRole("button", { name: TAKE_SESSION }));
    await waitFor(() => expect(backend.takes.mock.calls.length).toBe(before + 1));
    await screen.findByRole("list", { name: `Folders in ${TAKE_SESSION}` });
  });

  it("says when nothing has been recorded, and when a folder holds nothing", async () => {
    const backend = fakeTakeBackend({ listings: { "": { path: "", entries: [{ name: "empty", take: false, mtime: 1 }] }, empty: { path: "empty", entries: [] } } });
    renderCard(COPY_IDLE_FIXTURE, backend);
    fireEvent.click(chooseButton());
    fireEvent.click(await screen.findByRole("button", { name: "Folder empty" }));
    expect(await screen.findByText("This folder holds no takes and no folders.")).toBeTruthy();
    cleanup();
    renderCard(COPY_IDLE_FIXTURE, fakeTakeBackend({ listings: { "": { path: "", entries: [] } } }));
    fireEvent.click(chooseButton());
    expect(await screen.findByText("Nothing has been recorded here yet.")).toBeTruthy();
  });

  it("shows the backend's reason when a folder cannot be read, and reads it again when asked", async () => {
    const backend = fakeTakeBackend();
    backend.takes.mockRejectedValueOnce(new SettingsHttpError("enter the control token to browse recordings", 401));
    renderCard(COPY_IDLE_FIXTURE, backend);
    fireEvent.click(chooseButton());
    expect(await screen.findByText("Could not read the recording output: enter the control token to browse recordings")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Read again" }));
    await screen.findByRole("list", { name: "Folders in the recording output" });
    expect(backend.takes).toHaveBeenCalledTimes(2);
  });

  it("closes the list again, and takes focus back when the operator returns from a take", async () => {
    const backend = fakeTakeBackend();
    const copy = handleOf(COPY_IDLE_FIXTURE);
    const { rerender } = render(<TakeToolsCard controlToken="tok" backend={backend} copy={copy} onOpen={vi.fn()} returned={false} />);
    fireEvent.click(chooseButton());
    await screen.findByRole("group", { name: "Choose a take" });
    fireEvent.click(chooseButton());
    expect(screen.queryByRole("group", { name: "Choose a take" })).toBeNull();
    expect(document.activeElement).not.toBe(chooseButton());
    rerender(<TakeToolsCard controlToken="tok" backend={backend} copy={copy} onOpen={vi.fn()} returned />);
    expect(document.activeElement).toBe(chooseButton());
  });

  it("shows the copy the backend holds in a line, with the take it is of one press away", async () => {
    const { onOpen } = renderCard(COPY_RUNNING_FIXTURE);
    const status = within(card()).getByRole("group", { name: `Corrected copy of ${TAKE_NAME}` });
    expect(within(status).getByRole("status").textContent).toBe(`Corrected copy of ${TAKE_NAME}: Writing head_cam: frame 120 of 300`);
    fireEvent.click(within(card()).getByRole("button", { name: "Open the take of that copy" }));
    expect(onOpen).toHaveBeenCalledWith(TAKE_NAME);
    cleanup();
    renderCard(COPY_DONE_FIXTURE);
    expect(within(card()).getByText(`✓ Corrected copy of ${TAKE_NAME}: written to ${COPY_NAME}.`)).toBeTruthy();
    // The cameras' lines belong to the take's own screen.
    expect(within(card()).queryByRole("list", { name: "What was written of each camera" })).toBeNull();
  });

  it("says when the copy could not be read, and says nothing of a copy before the backend has answered", () => {
    renderCard(null, fakeTakeBackend(), "the backend did not answer in time");
    expect(within(card()).getByText("The corrected copy could not be read: the backend did not answer in time")).toBeTruthy();
    expect(within(card()).queryByRole("group", { name: /^Corrected copy of / })).toBeNull();
    expect(within(card()).queryByRole("button", { name: "Open the take of that copy" })).toBeNull();
  });
});

describe("a station that left the browsing of its recordings switched off", () => {
  const SAID = "Recordings cannot be browsed on this station; whoever looks after it turns that on by setting EGOCAP_RECORDINGS_ENABLED=1 where the backend is started.";

  it("says so in the backend's sentence in place of the list, and lists and offers nothing", () => {
    const backend = fakeTakeBackend({ browsingOff: BROWSING_OFF_FIXTURE });
    const copy: CopyJobHandle = { overview: { job: COPY_IDLE_FIXTURE, options: COPY_OPTIONS_FIXTURE, browsing_off: BROWSING_OFF_FIXTURE }, failure: null, accept: vi.fn<(overview: CopyOverview) => void>() };
    const onOpen = vi.fn();
    render(<TakeToolsCard controlToken="tok" backend={backend} copy={copy} onOpen={onOpen} returned />);
    // What the tool would do is still said; what stands in place of the list is the reason it does not here.
    expect(within(card()).getByText(/^Look through a kept take frame by frame/)).toBeTruthy();
    expect(within(card()).getByRole("note").textContent).toBe(SAID);
    expect(within(card()).queryByRole("button")).toBeNull();
    expect(screen.queryByRole("group", { name: "Choose a take" })).toBeNull();
    expect(backend.takes).not.toHaveBeenCalled();
    expect(onOpen).not.toHaveBeenCalled();
  });

  it("offers no list until the backend has said whether takes may be browsed, and the list once it has", async () => {
    const backend = fakeTakeBackend();
    const accept = vi.fn<(overview: CopyOverview) => void>();
    const { rerender } = render(<TakeToolsCard controlToken="tok" backend={backend} copy={{ overview: null, failure: null, accept }} onOpen={vi.fn()} returned={false} />);
    expect(within(card()).queryByRole("button")).toBeNull();
    expect(within(card()).queryByRole("note")).toBeNull();
    rerender(<TakeToolsCard controlToken="tok" backend={backend} copy={{ overview: { job: COPY_IDLE_FIXTURE, options: COPY_OPTIONS_FIXTURE, browsing_off: null }, failure: null, accept }} onOpen={vi.fn()} returned={false} />);
    expect(chooseButton()).toBeTruthy();
    // A backend that does not say is one whose takes may be browsed.
    rerender(<TakeToolsCard controlToken="tok" backend={backend} copy={{ overview: { job: COPY_IDLE_FIXTURE, options: COPY_OPTIONS_FIXTURE }, failure: null, accept }} onOpen={vi.fn()} returned={false} />);
    expect(chooseButton()).toBeTruthy();
    expect(within(card()).queryByRole("note")).toBeNull();
  });

  it("shows the list's own refusal when the copy's state could not be read to say so first", async () => {
    const backend = fakeTakeBackend({ browsingOff: BROWSING_OFF_FIXTURE });
    render(<TakeToolsCard controlToken="tok" backend={backend} copy={{ overview: null, failure: "the backend did not answer in time", accept: vi.fn<(overview: CopyOverview) => void>() }} onOpen={vi.fn()} returned={false} />);
    fireEvent.click(chooseButton());
    expect(await screen.findByText(`Could not read the recording output: ${BROWSING_OFF_FIXTURE}`)).toBeTruthy();
    expect(screen.queryByRole("list")).toBeNull();
  });

  it("is read with the copy's state when the dialog opens", async () => {
    const backend = fakeTakeBackend({ browsingOff: BROWSING_OFF_FIXTURE });
    const { result } = renderHook(() => useCopyJob("tok", backend));
    await waitFor(() => expect(result.current.overview).not.toBeNull());
    expect(result.current.overview?.browsing_off).toBe(BROWSING_OFF_FIXTURE);
    expect(result.current.overview?.job).toEqual(COPY_IDLE_FIXTURE);
  });
});

describe("the chooser by itself", () => {
  it("drops the answer for a folder the operator has left", async () => {
    const backend = fakeTakeBackend();
    let answerRoot: (value: never) => void = () => undefined;
    backend.takes.mockImplementationOnce(() => new Promise((resolve) => (answerRoot = resolve as (value: never) => void)));
    const { unmount } = render(<TakeChooser controlToken="tok" backend={backend} onChoose={vi.fn()} />);
    expect(screen.getByText("Reading the recording output…")).toBeTruthy();
    unmount();
    // Answered after the list was closed: nothing is left to show it, and nothing fails.
    await act(async () => answerRoot({ path: "", entries: [] } as never));
    expect(screen.queryByRole("group", { name: "Choose a take" })).toBeNull();
  });
});

describe("the copy in words", () => {
  function renderStatus(job: CopyJob, detailed = true, backend = fakeTakeBackend({ job })) {
    const accept = vi.fn<(overview: CopyOverview) => void>();
    render(<CopyStatus job={job} controlToken="tok" backend={backend} accept={accept} detailed={detailed} />);
    return { backend, accept };
  }
  const status = () => screen.getByRole("group", { name: `Corrected copy of ${TAKE_NAME}` });

  it("shows nothing before there has been a copy", () => {
    renderStatus(COPY_IDLE_FIXTURE);
    expect(screen.queryByRole("group")).toBeNull();
  });

  it("shows a running copy by the backend's message, a bar of how much is written, and Cancel", async () => {
    const { backend, accept } = renderStatus(COPY_RUNNING_FIXTURE);
    expect(within(status()).getByRole("status").textContent).toBe(`Corrected copy of ${TAKE_NAME}: Writing head_cam: frame 120 of 300`);
    const bar = within(status()).getByRole("progressbar", { name: `Corrected copy of ${TAKE_NAME}` }) as HTMLProgressElement;
    expect(bar.value).toBeCloseTo(0.4);
    fireEvent.click(within(status()).getByRole("button", { name: "Cancel the copy" }));
    await waitFor(() => expect(accept).toHaveBeenCalledTimes(1));
    expect(backend.cancelCopy).toHaveBeenCalledWith("tok");
    // The backend's answer says the copy is stopping: it is the job the dialog then reads.
    expect(accept.mock.calls[0][0].job.message).toBe("Stopping");
  });

  it("keeps Cancel in focus while it is on its way, sends it once, and says why it was not cancelled", async () => {
    const backend = fakeTakeBackend({ job: COPY_RUNNING_FIXTURE });
    let refuse: (reason: Error) => void = () => undefined;
    backend.cancelCopy.mockImplementationOnce(() => new Promise((_resolve, reject) => (refuse = reject)));
    renderStatus(COPY_RUNNING_FIXTURE, true, backend);
    const cancel = within(status()).getByRole("button", { name: "Cancel the copy" });
    cancel.focus();
    fireEvent.click(cancel);
    const busy = await within(status()).findByRole("button", { name: "Cancelling…" });
    expect(busy.getAttribute("aria-busy")).toBe("true");
    expect((busy as HTMLButtonElement).disabled).toBe(false);
    expect(document.activeElement).toBe(busy);
    fireEvent.click(busy);
    expect(backend.cancelCopy).toHaveBeenCalledTimes(1);
    await act(async () => refuse(new SettingsHttpError("no corrected copy is being written", 409)));
    expect(within(status()).getByRole("alert").textContent).toBe("Not cancelled: no corrected copy is being written");
  });

  it("shows a bar with no value while how much is written cannot be told, and a held copy as a warning in words", () => {
    renderStatus({ ...COPY_RUNNING_FIXTURE, progress: null, message: "Writing head_cam: 37 frames" });
    expect(within(status()).getByRole("progressbar").hasAttribute("value")).toBe(false);
    cleanup();
    renderStatus(COPY_PAUSED_FIXTURE);
    const said = within(status()).getByRole("status");
    expect(said.textContent).toBe(`Corrected copy of ${TAKE_NAME}: ${COPY_PAUSED_FIXTURE.message}`);
    expect(said.className).toContain("tone-warning");
    // Still running, so it can still be cancelled.
    expect(within(status()).getByRole("button", { name: "Cancel the copy" })).toBeTruthy();
  });

  it("says of a finished copy where it is, how it was encoded, and what became of each camera", () => {
    renderStatus(COPY_DONE_FIXTURE);
    expect(within(status()).getByText(`✓ Written: ${COPY_NAME}, encoded with ffmpeg_h264 at quality 12.`)).toBeTruthy();
    const cameras = within(within(status()).getByRole("list", { name: "What was written of each camera" })).getAllByRole("listitem");
    expect(cameras[0].textContent).toBe("head_cam: 300 frames, 640 × 480 px, 96.4° across, 77.9° down.The station's head_camera_intrinsics.json is another calibration by now; the take's own was used.");
    // A camera that was left out says so in words, with the backend's reason.
    expect(cameras[cameras.length - 1].textContent).toBe("left_cam: left out. Neither the take's session nor the station holds left_wrist_camera_intrinsics.json.");
    expect(within(status()).queryByRole("button", { name: "Cancel the copy" })).toBeNull();
  });

  it("names an encoder without a quality by itself, and a camera's line without figures it was not given", () => {
    const result = { copy: COPY_NAME, encoder: "opencv_mp4v", quality: null, cameras: [{ camera: "head_cam", role: "ego", rectified: true }, { camera: "left_cam", role: "wrist_left", rectified: false }] };
    renderStatus({ ...COPY_DONE_FIXTURE, result });
    expect(within(status()).getByText(`✓ Written: ${COPY_NAME}, encoded with opencv_mp4v.`)).toBeTruthy();
    const cameras = within(within(status()).getByRole("list", { name: "What was written of each camera" })).getAllByRole("listitem");
    expect(cameras.map((camera) => camera.textContent)).toEqual(["head_cam: 0 frames.", "left_cam: left out. It could not be corrected."]);
  });

  it("says a failed copy was not written and why, and a cancelled one in the backend's words", () => {
    renderStatus(COPY_FAILED_FIXTURE);
    expect(within(status()).getByRole("status").textContent).toBe(`Corrected copy of ${TAKE_NAME}: not written. episode_3 already exists; a rectified episode is never replaced.`);
    cleanup();
    renderStatus(COPY_CANCELLED_FIXTURE);
    expect(within(status()).getByRole("status").textContent).toBe(`Corrected copy of ${TAKE_NAME}: Cancelled. Nothing was written.`);
  });

  it("has words for a job that states little", () => {
    render(<CopyStatus job={{ state: "running" }} controlToken="tok" backend={fakeTakeBackend()} accept={vi.fn()} detailed />);
    expect(screen.getByRole("status").textContent).toBe("Corrected copy of a take: being written");
    cleanup();
    render(<CopyStatus job={{ state: "failed" }} controlToken="tok" backend={fakeTakeBackend()} accept={vi.fn()} detailed />);
    expect(screen.getByRole("status").textContent).toBe("Corrected copy of a take: not written. It failed.");
    cleanup();
    render(<CopyStatus job={{ state: "cancelled" }} controlToken="tok" backend={fakeTakeBackend()} accept={vi.fn()} detailed />);
    expect(screen.getByRole("status").textContent).toBe("Corrected copy of a take: Cancelled.");
    cleanup();
    render(<CopyStatus job={{ state: "done", take: TAKE_NAME }} controlToken="tok" backend={fakeTakeBackend()} accept={vi.fn()} detailed={false} />);
    expect(screen.getByText(`✓ Corrected copy of ${TAKE_NAME}: written to its place beside the session.`)).toBeTruthy();
    cleanup();
    render(<CopyStatus job={{ state: "done", take: TAKE_NAME }} controlToken="tok" backend={fakeTakeBackend()} accept={vi.fn()} detailed />);
    expect(screen.queryByRole("list")).toBeNull();
  });
});

describe("reading the backend's copy", () => {
  it("reads it once when the dialog opens, and every second only while it is being written", async () => {
    vi.useFakeTimers();
    const backend = fakeTakeBackend({ job: COPY_RUNNING_FIXTURE });
    const { result } = renderHook(() => useCopyJob("tok", backend));
    await act(async () => vi.advanceTimersByTimeAsync(0));
    expect(result.current.overview?.job.state).toBe("running");
    const before = backend.copy.mock.calls.length;
    await act(async () => vi.advanceTimersByTimeAsync(COPY_POLL_MS * 3));
    expect(backend.copy.mock.calls.length - before).toBe(3);
    // Written: one more read finds it so, and then nothing asks again.
    backend.state.job = COPY_DONE_FIXTURE;
    await act(async () => vi.advanceTimersByTimeAsync(COPY_POLL_MS));
    expect(result.current.overview?.job.state).toBe("done");
    const settled = backend.copy.mock.calls.length;
    await act(async () => vi.advanceTimersByTimeAsync(COPY_POLL_MS * 5));
    expect(backend.copy.mock.calls.length).toBe(settled);
  });

  it("takes the answer to a start as the copy's state, and starts reading it every second", async () => {
    vi.useFakeTimers();
    const backend = fakeTakeBackend();
    const { result } = renderHook(() => useCopyJob("tok", backend));
    await act(async () => vi.advanceTimersByTimeAsync(0));
    expect(result.current.overview?.job).toEqual(COPY_IDLE_FIXTURE);
    backend.state.job = COPY_RUNNING_FIXTURE;
    act(() => result.current.accept({ job: COPY_RUNNING_FIXTURE, options: COPY_OPTIONS_FIXTURE }));
    const before = backend.copy.mock.calls.length;
    await act(async () => vi.advanceTimersByTimeAsync(COPY_POLL_MS * 2));
    expect(backend.copy.mock.calls.length).toBeGreaterThanOrEqual(before + 2);
  });

  it("asks for nothing without the control token, keeps a failed read's reason, and lets it go when a read answers", async () => {
    const backend = fakeTakeBackend();
    const { result: without } = renderHook(() => useCopyJob(null, backend));
    expect(backend.copy).not.toHaveBeenCalled();
    expect(without.current).toMatchObject({ overview: null, failure: null });

    vi.useFakeTimers();
    const failing = fakeTakeBackend({ job: COPY_RUNNING_FIXTURE });
    const { result } = renderHook(() => useCopyJob("tok", failing));
    await act(async () => vi.advanceTimersByTimeAsync(0));
    failing.copy.mockRejectedValueOnce(new SettingsHttpError("control token rejected", 403));
    await act(async () => vi.advanceTimersByTimeAsync(COPY_POLL_MS));
    expect(result.current.failure).toBe("control token rejected");
    // The copy as it was last read stays on screen.
    expect(result.current.overview?.job.state).toBe("running");
    await act(async () => vi.advanceTimersByTimeAsync(COPY_POLL_MS));
    expect(result.current.failure).toBeNull();
  });

  it("drops an answer that arrives after the dialog has closed", async () => {
    const backend = fakeTakeBackend();
    let answer: (value: CopyOverview) => void = () => undefined;
    let refuse: (reason: Error) => void = () => undefined;
    backend.copy.mockImplementationOnce(() => new Promise((resolve) => (answer = resolve)));
    const first = renderHook(() => useCopyJob("tok", backend));
    first.unmount();
    await act(async () => answer({ job: COPY_DONE_FIXTURE, options: COPY_OPTIONS_FIXTURE }));
    expect(first.result.current.overview).toBeNull();
    backend.copy.mockImplementationOnce(() => new Promise((_resolve, reject) => (refuse = reject)));
    const second = renderHook(() => useCopyJob("tok", backend));
    second.unmount();
    await act(async () => refuse(new Error("too late")));
    expect(second.result.current.failure).toBeNull();
  });
});

describe("the words shared with the take's screen", () => {
  it("makes a backend reason a sentence of its own, once", () => {
    expect(asSentence("the take is damaged")).toBe("The take is damaged.");
    expect(asSentence("Cancelled. Nothing was written.")).toBe("Cancelled. Nothing was written.");
    // A reason that leads with a name keeps the name as it is written: a file, a take's folder, a camera.
    expect(asSentence("head_camera_intrinsics.json is not valid JSON")).toBe("head_camera_intrinsics.json is not valid JSON.");
    expect(asSentence("episode_3 already exists; a rectified episode is never replaced")).toBe("episode_3 already exists; a rectified episode is never replaced.");
    expect(asSentence("head: 'head' is not a camera role")).toBe("head: 'head' is not a camera role.");
    // After a colon in a sentence of the page's, a reason stays as it was sent.
    expect(ended("finish the take being recorded first")).toBe("finish the take being recorded first.");
    expect(ended("Cancelled. Nothing was written.")).toBe("Cancelled. Nothing was written.");
  });

  it("gives a size and a field of view their units", () => {
    expect(sizeWords([640, 480])).toBe("640 × 480 px");
    expect(fieldOfViewWords([96.44, 77.9])).toBe("96.4° across, 77.9° down");
  });
});
