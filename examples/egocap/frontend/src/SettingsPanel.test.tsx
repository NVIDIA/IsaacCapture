// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The Settings dialog: tabs, the token-gated station and task changes, the live device checklist, catalog import
 * and removal, display and the read-only deployment tab. The Upload tab's own tests are in `UploadTab.test.tsx`;
 * here is what the dialog gives it. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, within, waitFor } from "@testing-library/react";
import { GLOVE_TOOL_SHORTCUTS_WHERE, SettingsPanel, TAKE_TOOL_SHORTCUTS_WHERE, type SettingsBackend, type StationSetup } from "./SettingsPanel";
import { SettingsHttpError, type OperatorSettings, type TaskFileListing } from "./settingsApi";
import { outlastRenderSlice } from "./gloveOffsetTestDoubles";
import { KITCHEN_FIXTURE, OPERATOR_SETTINGS_FIXTURE, OPERATOR_WITH_CAMERAS_FIXTURE, SETTINGS_FIXTURE, STATIONS_FIXTURE, TASK_FILES_FIXTURE, TOOLS_FIXTURE, fakeStationRegistry } from "./settingsTestDoubles";
import type { SetupStatus } from "./setupApi";
import { SETUP_HELD, SETUP_READY } from "./setupTestDoubles";
import type { StationRecord } from "./stationsApi";
import { fakeUploadBackend } from "./uploadTestDoubles";

afterEach(cleanup);

const MID_TRAIN = { name: "Mid.csv", format: "mid_train_csv", tasks: [{ name: "fold_towel", instruction: "Fold a towel" }] };

/** A fake backend over in-memory state, so saves show up on the next load like the real one. */
function fakeBackend(
  initial: Partial<StationSetup> & { flow?: SetupStatus } = {},
): SettingsBackend & { operator: OperatorSettings; listing: TaskFileListing; registry: ReturnType<typeof fakeStationRegistry> } {
  const registry = fakeStationRegistry(initial.stations);
  /** As the backend does: the station in use supplies the camera type and roles every reader sees. */
  const effective = (): OperatorSettings => {
    const inUse = registry.inUse();
    return inUse === null ? state.operator : { ...state.operator, camera_type: inUse.camera_type, camera_roles: inUse.camera_roles };
  };
  const state = {
    operator: initial.operator ?? OPERATOR_SETTINGS_FIXTURE,
    listing: initial.taskFiles ?? TASK_FILES_FIXTURE,
    tools: initial.tools ?? TOOLS_FIXTURE,
  };
  return {
    get operator() {
      return state.operator;
    },
    get listing() {
      return state.listing;
    },
    registry,
    addStation: vi.fn(registry.addStation),
    updateStation: vi.fn(registry.updateStation),
    deleteStation: vi.fn(registry.deleteStation),
    selectStation: vi.fn(registry.selectStation),
    loadSetup: vi.fn(async () => initial.flow ?? SETUP_READY),
    loadDeployment: vi.fn(async () => SETTINGS_FIXTURE),
    loadStationSetup: vi.fn(async () => ({ operator: effective(), tools: state.tools, taskFiles: state.listing, stations: registry.listing })),
    loadTaskFile: vi.fn(async (name: string) => (name === "Mid.csv" ? MID_TRAIN : KITCHEN_FIXTURE)),
    saveOperator: vi.fn(async (_token: string, changes) => {
      // As the backend does: a role change names only the roles it moves.
      state.operator = { ...state.operator, ...changes, camera_roles: { ...state.operator.camera_roles, ...changes.camera_roles } };
      return effective();
    }),
    importTaskFile: vi.fn(async (_token: string, source) => {
      const name = source.name;
      state.listing = { files: [...new Set([...state.listing.files, name])].sort(), imported: [...state.listing.imported, name] };
      return { ...state.listing, file: { ...MID_TRAIN, name } };
    }),
    removeTaskFile: vi.fn(async (_token: string, name: string) => {
      state.listing = { files: state.listing.files.filter((f) => f !== name), imported: state.listing.imported.filter((f) => f !== name) };
      return state.listing;
    }),
  };
}

const BENCH: StationRecord = { id: "st_1", name: "Bench A", camera_type: "sensing_gmsl", camera_roles: { ego: "Ego", wrist_left: null, wrist_right: null }, problems: [] };
const BENCH_IN_USE = { ...STATIONS_FIXTURE, stations: [BENCH], selected: "st_1", label: "Bench A" };

function renderPanel(overrides: Partial<Parameters<typeof SettingsPanel>[0]> = {}, backend = fakeBackend()) {
  const props = {
    open: true,
    onClose: vi.fn(),
    sidebarWidth: 460,
    sidebarDefault: 460,
    onResetSidebar: vi.fn(),
    sidebarOpen: true,
    onSidebarOpen: vi.fn(),
    handViewShown: true,
    onHandViewShown: vi.fn(),
    controlToken: "tok" as string | null,
    onOpenTool: vi.fn(),
    backend,
    ...overrides,
  };
  const utils = render(<SettingsPanel {...props} />);
  return { ...utils, props, backend };
}

const tab = (name: string) => screen.getByRole("button", { name });
/** The Station tab once its setup has loaded. */
const stations = () => screen.findByRole("region", { name: "Stations" });

describe("SettingsPanel shell", () => {
  it("renders nothing while closed and does not fetch", () => {
    const backend = fakeBackend();
    renderPanel({ open: false }, backend);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(backend.loadDeployment).not.toHaveBeenCalled();
    expect(backend.loadStationSetup).not.toHaveBeenCalled();
  });

  it("offers Station, Devices, Tasks, Upload, Display and Advanced, in that order", () => {
    renderPanel();
    const nav = screen.getByRole("navigation", { name: "Settings sections" });
    expect(within(nav).getAllByRole("button").map((button) => button.textContent)).toEqual(["Station", "Devices", "Tasks", "Upload", "Display", "Advanced"]);
  });

  it("opens on the Station tab, switches tabs, and closes on Escape or Close", async () => {
    const { props } = renderPanel();
    expect(await stations()).toBeTruthy();
    expect(tab("Station").getAttribute("aria-current")).toBe("page");
    fireEvent.click(tab("Display"));
    expect(screen.getByText("Keyboard shortcuts")).toBeTruthy();
    expect(tab("Display").getAttribute("aria-current")).toBe("page");
    fireEvent.keyDown(window, { key: "Escape" });
    fireEvent.click(screen.getByRole("button", { name: "Close" }));
    expect(props.onClose).toHaveBeenCalledTimes(2);
  });
});

describe("Station tab", () => {
  it("is the Stations card alone", async () => {
    renderPanel({}, fakeBackend({ stations: BENCH_IN_USE }));
    await stations();
    const body = document.querySelector(".settings-content-body") as HTMLElement;
    expect(Array.from(body.children).map((part) => part.getAttribute("aria-label"))).toEqual(["Stations"]);
  });

  it("edits the camera setup itself while there are no stations, saving only what changed", async () => {
    const backend = fakeBackend({ operator: { ...OPERATOR_SETTINGS_FIXTURE, camera_type: null, camera_roles: { ego: "Ego", wrist_left: "Wrist A", wrist_right: null } } });
    renderPanel({ cameraSources: ["Ego", "Wrist A", "Wrist B"] }, backend);
    await stations();
    const body = document.querySelector(".settings-content-body") as HTMLElement;
    expect(Array.from(body.children).map((part) => part.getAttribute("aria-label"))).toEqual(["Stations", "Camera setup"]);
    const card = () => within(screen.getByRole("region", { name: "Camera setup" }));
    const save = () => card().getByRole("button", { name: "Save camera setup" }) as HTMLButtonElement;
    const select = (label: string) => card().getByLabelText(label) as HTMLSelectElement;
    expect(card().getByText(/Adding a station moves this setup onto the station/)).toBeTruthy();
    expect(select("Camera type").value).toBe("");
    expect(save().disabled).toBe(true); // nothing changed yet
    // The cameras offered are the session's, and one camera fills one role only.
    expect(Array.from(select("Right wrist").options).map((option) => [option.value, option.disabled])).toEqual([["", false], ["Ego", true], ["Wrist A", true], ["Wrist B", false]]);
    fireEvent.click(card().getByRole("button", { name: "Swap wrists" }));
    expect(select("Right wrist").value).toBe("Wrist A");
    fireEvent.click(save());
    await waitFor(() => expect(backend.saveOperator).toHaveBeenCalledWith("tok", { camera_roles: { wrist_left: null, wrist_right: "Wrist A" } }));
    await waitFor(() => expect(save().disabled).toBe(true));
    expect(select("Right wrist").value).toBe("Wrist A");
    fireEvent.change(select("Camera type"), { target: { value: "sensing_gmsl" } });
    fireEvent.click(save());
    await waitFor(() => expect(backend.saveOperator).toHaveBeenLastCalledWith("tok", { camera_type: "sensing_gmsl" }));
    // The first station takes the setup over, and from then on holds it: the card is gone.
    await waitFor(() => expect(backend.operator.camera_type).toBe("sensing_gmsl"));
    await waitFor(() => expect(save().textContent).toBe("Save camera setup"));
    fireEvent.change(screen.getByLabelText("New station name"), { target: { value: "Bench A" } });
    fireEvent.click(screen.getByRole("button", { name: "Add station" }));
    await waitFor(() => expect(screen.queryByRole("region", { name: "Camera setup" })).toBeNull());
    expect(backend.registry.inUse()).toMatchObject({ camera_type: "sensing_gmsl", camera_roles: { ego: "Ego", wrist_left: null, wrist_right: "Wrist A" } });
  });

  it("shows why a camera setup save was refused and keeps what was chosen", async () => {
    const backend = fakeBackend();
    backend.saveOperator = vi.fn(async () => {
      throw new SettingsHttpError("camera 'Ego' is not offered by the capture session");
    });
    renderPanel({ cameraSources: ["Ego"] }, backend);
    await stations();
    const card = screen.getByRole("region", { name: "Camera setup" });
    fireEvent.change(within(card).getByLabelText("Ego (head)"), { target: { value: "Ego" } });
    fireEvent.click(within(card).getByRole("button", { name: "Save camera setup" }));
    expect(await within(card).findByText("Not saved: camera 'Ego' is not offered by the capture session")).toBeTruthy();
    expect((within(card).getByLabelText("Ego (head)") as HTMLSelectElement).value).toBe("Ego");
  });

  it("shows the camera setup read-only without the control token", async () => {
    renderPanel({ controlToken: null, cameraSources: ["Ego"] });
    await stations();
    const card = screen.getByRole("region", { name: "Camera setup" });
    expect((within(card).getByLabelText("Camera type") as HTMLSelectElement).disabled).toBe(true);
    expect((within(card).getByLabelText("Ego (head)") as HTMLSelectElement).disabled).toBe(true);
    expect((within(card).getByRole("button", { name: "Save camera setup" }) as HTMLButtonElement).disabled).toBe(true);
    expect(within(card).getByText(/Enter the control token in the recording panel/)).toBeTruthy();
  });

  it("shows the setup saved with the settings once the last station is deleted, not that station's", async () => {
    const backend = fakeBackend({ stations: BENCH_IN_USE, operator: { ...OPERATOR_SETTINGS_FIXTURE, camera_type: "sensing_gmsl" } });
    renderPanel({ cameraSources: ["Ego"] }, backend);
    const card = await stations();
    const reads: Array<() => void> = [];
    vi.mocked(backend.loadStationSetup).mockImplementation(
      () => new Promise<StationSetup>((resolve) => reads.push(() => resolve({ operator: backend.operator, tools: TOOLS_FIXTURE, taskFiles: backend.listing, stations: backend.registry.listing }))),
    );
    fireEvent.click(within(card).getByRole("button", { name: "Delete" }));
    fireEvent.click(within(card).getByRole("button", { name: "Delete Bench A" }));
    // The card appears with the registry change, before the setup has been read again without the station.
    const setup = await screen.findByRole("region", { name: "Camera setup" });
    expect(reads).toHaveLength(1);
    await act(async () => reads[0]());
    expect((within(setup).getByLabelText("Camera type") as HTMLSelectElement).value).toBe("sensing_gmsl");
    expect((within(setup).getByLabelText("Ego (head)") as HTMLSelectElement).value).toBe("");
    expect((within(setup).getByRole("button", { name: "Save camera setup" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("holds the camera setup and a first station when the setup cannot be read again after the last station is deleted", async () => {
    const backend = fakeBackend({ stations: BENCH_IN_USE, operator: { ...OPERATOR_SETTINGS_FIXTURE, camera_type: "sensing_gmsl" } });
    renderPanel({ cameraSources: ["Ego"] }, backend);
    const card = await stations();
    vi.mocked(backend.loadStationSetup).mockRejectedValueOnce(new Error("offline"));
    fireEvent.click(within(card).getByRole("button", { name: "Delete" }));
    fireEvent.click(within(card).getByRole("button", { name: "Delete Bench A" }));
    // What is on screen is still the deleted station's setup, so it is neither shown as the site's nor inherited.
    const retry = await screen.findByRole("button", { name: "Read again" });
    expect(screen.queryByRole("region", { name: "Camera setup" })).toBeNull();
    fireEvent.change(screen.getByLabelText("New station name"), { target: { value: "Bench B" } });
    expect((screen.getByRole("button", { name: "Add station" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(retry);
    const setup = await screen.findByRole("region", { name: "Camera setup" });
    expect((within(setup).getByLabelText("Camera type") as HTMLSelectElement).value).toBe("sensing_gmsl");
    expect(screen.queryByRole("button", { name: "Read again" })).toBeNull();
    expect((screen.getByRole("button", { name: "Add station" }) as HTMLButtonElement).disabled).toBe(false);
  });

  it("does not add the first station while a camera setup save is still on its way", async () => {
    const backend = fakeBackend();
    const saved: Array<() => void> = [];
    const realSave = backend.saveOperator;
    backend.saveOperator = vi.fn((token: string, changes) => new Promise<OperatorSettings>((resolve) => saved.push(() => resolve(realSave(token, changes)))));
    renderPanel({ cameraSources: ["Ego"] }, backend);
    await stations();
    const setup = screen.getByRole("region", { name: "Camera setup" });
    fireEvent.change(screen.getByLabelText("New station name"), { target: { value: "Bench A" } });
    const add = () => screen.getByRole("button", { name: "Add station" }) as HTMLButtonElement;
    expect(add().disabled).toBe(false);
    fireEvent.change(within(setup).getByLabelText("Ego (head)"), { target: { value: "Ego" } });
    fireEvent.click(within(setup).getByRole("button", { name: "Save camera setup" }));
    // The first station inherits the saved setup, so it waits for the save to answer.
    await waitFor(() => expect(add().disabled).toBe(true));
    await act(async () => saved[0]());
    await waitFor(() => expect(add().disabled).toBe(false));
  });

  it("does not let an older read of the station setup replace a newer change", async () => {
    const backend = fakeBackend({ stations: BENCH_IN_USE });
    renderPanel({ cameraSources: ["Ego", "Wrist A"] }, backend);
    const card = await stations();
    // From here each read of the setup answers only when the test lets it, with the registry as it was when sent.
    const reads: Array<() => void> = [];
    vi.mocked(backend.loadStationSetup).mockImplementation(() => {
      const picture = { operator: backend.operator, tools: TOOLS_FIXTURE, taskFiles: backend.listing, stations: backend.registry.listing };
      return new Promise<StationSetup>((resolve) => reads.push(() => resolve(picture)));
    });
    const editButton = () => within(card).getByRole("button", { name: "Edit" }) as HTMLButtonElement;
    // A rename starts a read; a camera change is saved while that read is still on its way.
    fireEvent.click(editButton());
    fireEvent.change(within(card).getByLabelText("Name"), { target: { value: "Bench Z" } });
    fireEvent.click(within(card).getByRole("button", { name: "Save" }));
    await within(card).findByLabelText("Use Bench Z");
    await waitFor(() => expect(editButton().disabled).toBe(false));
    fireEvent.click(editButton());
    fireEvent.change(within(card).getByLabelText("Left wrist"), { target: { value: "Wrist A" } });
    fireEvent.click(within(card).getByRole("button", { name: "Save" }));
    const assigned = "Ego (head): Ego · Left wrist: Wrist A · Right wrist: —";
    await within(card).findByText(assigned);
    expect(reads).toHaveLength(2);
    // The newer read answers first, then the older one, which still shows no left wrist camera.
    await act(async () => reads[1]());
    await act(async () => reads[0]());
    expect(within(card).getByText(assigned)).toBeTruthy();
  });

  it("reads the station setup again when a change is saved while a read is on its way", async () => {
    const backend = fakeBackend({ stations: BENCH_IN_USE });
    renderPanel({}, backend);
    const card = await stations();
    const reads: Array<(setup: StationSetup) => void> = [];
    const current = (): StationSetup => ({ operator: backend.operator, tools: TOOLS_FIXTURE, taskFiles: backend.listing, stations: backend.registry.listing });
    vi.mocked(backend.loadStationSetup).mockImplementation(() => new Promise<StationSetup>((resolve) => reads.push(resolve)));
    fireEvent.click(within(card).getByLabelText("Use no station"));
    await waitFor(() => expect(reads).toHaveLength(1));
    const before = current(); // read before the requirement is saved
    fireEvent.click(tab("Devices"));
    fireEvent.click(await screen.findByLabelText("Require calibration files before recording"));
    await waitFor(() => expect(reads).toHaveLength(2));
    await act(async () => reads[0](before));
    expect((screen.getByLabelText("Require calibration files before recording") as HTMLInputElement).checked).toBe(true);
    await act(async () => reads[1](current()));
    expect((screen.getByLabelText("Require calibration files before recording") as HTMLInputElement).checked).toBe(true);
  });

  it("adds the first station, puts it in use, and then edits that station's cameras in its row", async () => {
    const backend = fakeBackend({ operator: { ...OPERATOR_SETTINGS_FIXTURE, camera_type: "sensing_gmsl" } });
    renderPanel({ cameraSources: ["Ego", "Wrist A"] }, backend);
    const card = await stations();
    fireEvent.change(within(card).getByLabelText("New station name"), { target: { value: "Bench A" } });
    fireEvent.click(within(card).getByRole("button", { name: "Add station" }));
    await waitFor(() => expect((within(card).getByLabelText("Use Bench A") as HTMLInputElement).checked).toBe(true));
    // The camera type saved before any station existed became the station's own.
    expect(backend.registry.inUse()).toMatchObject({ name: "Bench A", camera_type: "sensing_gmsl" });
    // The station setup is read again, so the rest of the dialog goes by the station in use.
    expect(backend.loadStationSetup).toHaveBeenCalledTimes(2);
    expect(backend.loadStationSetup).toHaveBeenLastCalledWith(expect.any(AbortSignal));
    fireEvent.click(within(card).getByRole("button", { name: "Edit" }));
    const editor = within(card).getByRole("group", { name: "Edit Bench A" });
    expect((within(editor).getByLabelText("Camera type") as HTMLSelectElement).value).toBe("sensing_gmsl");
    fireEvent.change(within(editor).getByLabelText("Ego (head)"), { target: { value: "Ego" } });
    fireEvent.click(within(editor).getByRole("button", { name: "Save" }));
    await waitFor(() => expect(backend.registry.inUse()?.camera_roles.ego).toBe("Ego"));
    expect(backend.updateStation).toHaveBeenCalledWith("tok", "st_1", { camera_roles: { ego: "Ego" } });
    expect(await within(card).findByText("Ego (head): Ego · Left wrist: — · Right wrist: —")).toBeTruthy();
    // Camera setup goes through the station routes only.
    expect(backend.saveOperator).not.toHaveBeenCalled();
  });

  it("shows where the headset connects in the editor of the station in use, from the page's flow", async () => {
    const setup: SetupStatus = { ...SETUP_READY, headset: { address: "10.0.0.42", saved: "10.0.0.7", changed: true } };
    renderPanel({ setup }, fakeBackend({ stations: BENCH_IN_USE }));
    const card = await stations();
    const warning = "This host's address changed from 10.0.0.7 to 10.0.0.42. Enter the new one in the headset.";
    expect(within(card).getByText(warning)).toBeTruthy();
    fireEvent.click(within(card).getByRole("button", { name: "Edit" }));
    expect(within(card).getByText("Headset connects to 10.0.0.42")).toBeTruthy();
    expect(within(card).getAllByText(warning)).toHaveLength(1);
  });

  it("says nothing about the headset when the flow was read without the control token", async () => {
    renderPanel({ setup: SETUP_READY, controlToken: null }, fakeBackend({ stations: BENCH_IN_USE }));
    const card = await stations();
    expect(within(card).queryByText(/Headset connects to/)).toBeNull();
    expect(within(card).getByText(/Enter the control token in the recording panel/)).toBeTruthy();
  });

  it("closes a station's editor on Escape and stays open itself", async () => {
    const { props } = renderPanel({}, fakeBackend({ stations: BENCH_IN_USE }));
    const card = await stations();
    fireEvent.click(within(card).getByRole("button", { name: "Edit" }));
    fireEvent.keyDown(within(card).getByLabelText("Name"), { key: "Escape" });
    expect(within(card).queryByRole("group")).toBeNull();
    expect(props.onClose).not.toHaveBeenCalled();
    fireEvent.keyDown(within(card).getByLabelText("New station name"), { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("keeps the changed registry on screen when reading the setup again fails", async () => {
    const backend = fakeBackend();
    renderPanel({}, backend);
    const card = await stations();
    backend.loadStationSetup = vi.fn(async () => {
      throw new SettingsHttpError("stations are not available yet");
    });
    fireEvent.change(within(card).getByLabelText("New station name"), { target: { value: "Bench A" } });
    fireEvent.click(within(card).getByRole("button", { name: "Add station" }));
    expect(await within(card).findByLabelText("Use Bench A")).toBeTruthy();
  });
});

describe("Devices tab", () => {
  it("reads the flow itself with the control token and shows the verdict and the checklist", async () => {
    const { backend } = renderPanel({ initialTab: "devices" }, fakeBackend({ flow: SETUP_HELD }));
    expect((await screen.findByRole("status")).textContent).toBe("Recording is held: Left wrist: cam_left: no recent frame.");
    expect(backend.loadSetup).toHaveBeenCalledWith(expect.any(AbortSignal), "tok");
    const checklist = screen.getByRole("region", { name: "Checklist" });
    expect(within(checklist).getAllByRole("region").map((group) => group.getAttribute("aria-label"))).toEqual(["Tracking", "Cameras", "System"]);
    expect(within(checklist).getByText("Left wrist: cam_left")).toBeTruthy();
  });

  it("turns the calibration requirement on with the control token, and the checklist is read again at once", async () => {
    const backend = fakeBackend({ flow: SETUP_READY });
    renderPanel({ initialTab: "devices" }, backend);
    const box = (await screen.findByLabelText("Require calibration files before recording")) as HTMLInputElement;
    expect(box.checked).toBe(false);
    await waitFor(() => expect(backend.loadSetup).toHaveBeenCalledTimes(1));
    fireEvent.click(box);
    await waitFor(() => expect(backend.saveOperator).toHaveBeenCalledWith("tok", { require_calibration: true }));
    await waitFor(() => expect(backend.loadSetup).toHaveBeenCalledTimes(2));
    expect(box.checked).toBe(true);
    expect(backend.operator.require_calibration).toBe(true);
  });

  it("switches automatic time alignment off with the control token, and shows the saved position", async () => {
    const backend = fakeBackend({ flow: SETUP_READY });
    renderPanel({ initialTab: "devices" }, backend);
    const box = (await screen.findByLabelText("Time-align kept takes automatically")) as HTMLInputElement;
    expect(box.checked).toBe(true);
    fireEvent.click(box);
    await waitFor(() => expect(backend.saveOperator).toHaveBeenCalledWith("tok", { auto_align: false }));
    await waitFor(() => expect(backend.operator.auto_align).toBe(false));
    expect(box.checked).toBe(false);
  });

  it("shows the page's flow at once, before its own read answers", () => {
    const backend = fakeBackend();
    backend.loadSetup = vi.fn(() => new Promise<SetupStatus>(() => {})); // never answers
    renderPanel({ initialTab: "devices", setup: SETUP_HELD }, backend);
    expect(screen.getByRole("status").textContent).toBe("Recording is held: Left wrist: cam_left: no recent frame.");
  });

  it("does not read the flow while another tab is shown", async () => {
    const { backend } = renderPanel();
    await stations();
    expect(backend.loadSetup).not.toHaveBeenCalled();
    fireEvent.click(tab("Devices"));
    expect(await screen.findByRole("status")).toBeTruthy();
    expect(backend.loadSetup).toHaveBeenCalledTimes(1);
  });

  it("lists the calibration tools and hands the page the id of the one the operator opens", async () => {
    const { props } = renderPanel({ initialTab: "devices" }, fakeBackend({ operator: OPERATOR_WITH_CAMERAS_FIXTURE }));
    const tools = await screen.findByRole("region", { name: "Calibration tools" });
    expect(within(tools).getAllByRole("listitem").map((row) => row.querySelector(".settings-list-name")?.textContent)).toEqual(TOOLS_FIXTURE.map((tool) => tool.name));
    const buttons = within(tools).getAllByRole("button", { name: "Open" }) as HTMLButtonElement[];
    expect(buttons.map((button) => button.disabled)).toEqual([false, false, false, false]);
    fireEvent.click(buttons[3]);
    expect(props.onOpenTool).toHaveBeenCalledTimes(1);
    expect(props.onOpenTool).toHaveBeenCalledWith("rectification");
    // Opening a tool is the page's to do: the dialog neither closes itself nor changes tab.
    expect(props.onClose).not.toHaveBeenCalled();
    expect(tab("Devices").getAttribute("aria-current")).toBe("page");
  });

  it("lists a tool the backend cannot launch disabled with the backend's reason, and one for other cameras as such", async () => {
    const tools = [
      { ...TOOLS_FIXTURE[0], available: false, unavailable_reason: "the calibration directory is not writable" },
      TOOLS_FIXTURE[2],
      { ...TOOLS_FIXTURE[3], applies_to: "other_camera" },
    ];
    const { props } = renderPanel({ initialTab: "devices" }, fakeBackend({ tools, operator: { ...OPERATOR_WITH_CAMERAS_FIXTURE, camera_type: "sensing_gmsl" } }));
    const card = await screen.findByRole("region", { name: "Calibration tools" });
    const buttons = within(card).getAllByRole("button", { name: "Open" }) as HTMLButtonElement[];
    expect(buttons.map((button) => button.disabled)).toEqual([true, false, true]);
    expect(within(card).getByText(/the calibration directory is not writable\.$/)).toBeTruthy();
    expect(within(card).getByText(/for other_camera stations\.$/)).toBeTruthy();
    for (const button of buttons) fireEvent.click(button);
    expect(vi.mocked(props.onOpenTool).mock.calls).toEqual([["glove_offset"]]);
  });

  it("offers the camera tools by the cameras the station has", async () => {
    /** Whether each tool's Open button can be pressed, in the list's order. */
    const opens = async () => (within(await screen.findByRole("region", { name: "Calibration tools" })).getAllByRole("button", { name: "Open" }) as HTMLButtonElement[]).map((button) => !button.disabled);
    // No camera is assigned yet: neither camera tool has anything to calibrate.
    renderPanel({ initialTab: "devices" }, fakeBackend());
    expect(await opens()).toEqual([false, false, true, true]);
    expect(screen.getByText(/this station assigns no camera to the Ego \(head\) role; assign one on the Station tab to use this tool\.$/)).toBeTruthy();
    expect(screen.getByText(/this station assigns no camera to the Left wrist or the Right wrist role; assign one on the Station tab to use this tool\.$/)).toBeTruthy();
    cleanup();
    // With a head camera only, the headset calibration opens and the wrist camera calibration says why it does not.
    renderPanel({ initialTab: "devices" }, fakeBackend({ operator: { ...OPERATOR_SETTINGS_FIXTURE, camera_roles: { ego: "head_cam", wrist_left: null, wrist_right: null } } }));
    expect(await opens()).toEqual([true, false, true, true]);
  });
});

describe("Tasks tab", () => {
  it("lists the catalogs, lets the operator choose the one the task editor offers, and shows its preselect card", async () => {
    const { backend } = renderPanel();
    await stations();
    fireEvent.click(tab("Tasks"));
    const catalogs = await screen.findByRole("list", { name: "Task catalogs" });
    expect(within(catalogs).getByText("Kitchen.csv")).toBeTruthy();
    expect(screen.queryByRole("region", { name: "Preselected task" })).toBeNull();
    fireEvent.click(within(catalogs).getByLabelText("Use Kitchen.csv in the task editor"));
    expect(backend.saveOperator).toHaveBeenCalledWith("tok", { task_file: "Kitchen.csv", preselected_task: null });
    const preselect = await screen.findByRole("region", { name: "Preselected task" });
    expect(await within(preselect).findByRole("option", { name: /wash_cup/ })).toBeTruthy();
    fireEvent.change(within(preselect).getByLabelText("Preselected task"), { target: { value: "pour_water" } });
    fireEvent.click(within(preselect).getByRole("button", { name: "Save preselected task" }));
    expect(backend.saveOperator).toHaveBeenLastCalledWith("tok", { preselected_task: "pour_water" });
    expect(await within(catalogs).findByText("in task editor")).toBeTruthy();
  });

  it("imports catalogs by file, then lists it as imported and reports its task count", async () => {
    const { backend } = renderPanel();
    await stations();
    fireEvent.click(tab("Tasks"));
    const add = await screen.findByRole("region", { name: "Add a catalog" });
    const mid = new File(["Task Name,Task Description\nfold_towel,Fold a towel\n"], "Mid.csv", { type: "text/csv" });
    fireEvent.change(within(add).getByLabelText("Choose a CSV file"), { target: { files: [mid] } });
    expect(await within(add).findByText("Imported Mid.csv: 1 task.")).toBeTruthy();
    const catalogs = screen.getByRole("list", { name: "Task catalogs" });
    expect(within(catalogs).getByText("Mid.csv")).toBeTruthy();
    expect(within(catalogs).getByText("imported")).toBeTruthy();
    // The file picker uploads the chosen file's text.
    const file = new File(["Task Name,Task Description\nfold_towel,Fold a towel\n"], "Garage.csv", { type: "text/csv" });
    fireEvent.change(within(add).getByLabelText("Choose a CSV file"), { target: { files: [file] } });
    expect(await within(add).findByText("Imported Garage.csv: 1 task.")).toBeTruthy();
    expect(backend.importTaskFile).toHaveBeenLastCalledWith("tok", { name: "Garage.csv", content: "Task Name,Task Description\nfold_towel,Fold a towel\n" });
  });

  it("shows import errors and requires deselection before removing an imported catalog", async () => {
    const backend = fakeBackend({
      operator: { ...OPERATOR_SETTINGS_FIXTURE, task_file: "Mid.csv" },
      taskFiles: { files: ["Kitchen.csv", "Mid.csv"], imported: ["Mid.csv"] },
    });
    backend.importTaskFile = vi.fn(async () => {
      throw new SettingsHttpError("Bad.csv is neither a studio catalog nor a Mid Train file");
    });
    renderPanel({}, backend);
    await stations();
    fireEvent.click(tab("Tasks"));
    const add = await screen.findByRole("region", { name: "Add a catalog" });
    const bad = new File(["bad"], "Bad.csv", { type: "text/csv" });
    fireEvent.change(within(add).getByLabelText("Choose a CSV file"), { target: { files: [bad] } });
    expect(await within(add).findByText(/Not imported: Bad.csv is neither/)).toBeTruthy();
    const catalogs = screen.getByRole("list", { name: "Task catalogs" });
    expect(within(catalogs).getAllByRole("button", { name: "Remove" })).toHaveLength(1); // only the import
    expect(await screen.findByRole("region", { name: "Preselected task" })).toBeTruthy();
    expect((within(catalogs).getByRole("button", { name: "Remove" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Free text only" }));
    await waitFor(() => expect((within(catalogs).getByRole("button", { name: "Remove" }) as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(within(catalogs).getByRole("button", { name: "Remove" }));
    expect(backend.removeTaskFile).toHaveBeenCalledWith("tok", "Mid.csv");
    await within(catalogs).findByText("Kitchen.csv");
    expect(within(catalogs).queryByText("Mid.csv")).toBeNull();
    expect(screen.queryByRole("region", { name: "Preselected task" })).toBeNull();
  });

  it("is read-only without the control token", async () => {
    renderPanel({ controlToken: null });
    await stations();
    fireEvent.click(tab("Tasks"));
    const catalogs = await screen.findByRole("list", { name: "Task catalogs" });
    expect((within(catalogs).getByLabelText("Use Kitchen.csv in the task editor") as HTMLInputElement).disabled).toBe(true);
    expect((screen.getByLabelText("Choose a CSV file") as HTMLInputElement).disabled).toBe(true);
    expect(screen.getAllByText(/Enter the control token in the recording panel/).length).toBeGreaterThan(0);
  });
});

describe("Upload tab", () => {
  it("is given the control token and the operator's name, and reads nothing until it is shown", async () => {
    const uploadBackend = fakeUploadBackend("needs_key");
    renderPanel({ operatorName: "alex", uploadBackend });
    await stations();
    expect(uploadBackend.calls).toEqual([]);
    fireEvent.click(tab("Upload"));
    expect(screen.getByRole("heading", { name: "Upload" })).toBeTruthy();
    expect(await screen.findByRole("heading", { name: "Where recordings go is set. Enter the access key." })).toBeTruthy();
    expect(uploadBackend.calls).toEqual([{ name: "load", args: ["tok", expect.any(AbortSignal)] }]);
    fireEvent.click(screen.getAllByRole("button", { name: "Enter access key" })[0]);
    fireEvent.change(screen.getByLabelText("Access key ID"), { target: { value: "typed-key-id" } });
    fireEvent.change(screen.getByLabelText("Secret key"), { target: { value: "typed-secret-part" } });
    fireEvent.click(screen.getByRole("button", { name: "Save and test" }));
    await screen.findByRole("button", { name: "Stop the test" });
    expect(uploadBackend.calls.find((call) => call.name === "saveKey")?.args).toEqual(["tok", { access_key_id: "typed-key-id", secret_key: "typed-secret-part" }, "alex"]);
  });

  it("asks for the control token without it", () => {
    const uploadBackend = fakeUploadBackend();
    renderPanel({ controlToken: null, initialTab: "upload", uploadBackend });
    expect(screen.getByText("Enter the control token in the recording panel to see and change upload.")).toBeTruthy();
    expect(uploadBackend.calls).toEqual([]);
  });

  it("leaves Escape to the Forget key question and to the entry form while one is open, and takes it back after", async () => {
    const { props } = renderPanel({ initialTab: "upload", uploadBackend: fakeUploadBackend("waiting") });
    const forget = await screen.findByRole("button", { name: "Forget key" });
    forget.focus();
    fireEvent.click(forget);
    expect(screen.getByRole("alertdialog", { name: "Forget this station's access key?" })).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("alertdialog")).toBeNull();
    expect(props.onClose).not.toHaveBeenCalled();
    // Focus is back in the Settings dialog, on the button that asked.
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Forget key" }));
    fireEvent.click(screen.getByRole("button", { name: "Replace key" }));
    expect(screen.getByRole("form")).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("form")).toBeNull());
    expect(props.onClose).not.toHaveBeenCalled();
    await act(async () => undefined);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("gives Escape back to the dialog when the tab is left with the form open", async () => {
    const { props } = renderPanel({ initialTab: "upload", uploadBackend: fakeUploadBackend("waiting") });
    fireEvent.click(await screen.findByRole("button", { name: "Replace key" }));
    fireEvent.click(tab("Display"));
    await act(async () => undefined);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("keeps Tab inside the dialog while the entry form is open, More settings closed", async () => {
    renderPanel({ initialTab: "upload", uploadBackend: fakeUploadBackend("not_set_up") });
    fireEvent.click(await screen.findByRole("button", { name: "Set up upload" }));
    const dialog = screen.getByRole("dialog", { name: "Settings" });
    const start = screen.getByRole("button", { name: "Import settings file" });
    start.focus();
    const visited: string[] = [];
    for (let step = 0; step < 40; step += 1) {
      fireEvent.keyDown(document.activeElement as Element, { key: "Tab" });
      const at = document.activeElement as HTMLElement;
      expect(dialog.contains(at)).toBe(true);
      // A box by its label (no box of the form has a name), anything else by its text.
      visited.push(at instanceof HTMLInputElement ? (at.labels?.[0]?.textContent ?? "") : (at.textContent ?? ""));
      if (at === start) break;
    }
    // Every box of the form is reached in reading order; the boxes inside the closed More settings are skipped.
    expect(visited.slice(0, 11)).toEqual([
      "Storage address",
      "Bucket",
      "Region",
      "Folder for kept takes",
      "Folder for time-aligned copies",
      "Folder for flagged and quarantined takes",
      expect.stringContaining("More settings"),
      "Access key ID",
      "Secret key",
      "This key runs out after some hours or days",
      "Save and test",
    ]);
    expect(visited).not.toContain("Size of each part of a large file (MB)");
    expect(visited.at(-1)).toBe("Import settings file");
  });
});

describe("Display tab", () => {
  it("offers a side-panel reset only when the width differs from the default, and lists the shortcuts", async () => {
    const { props, unmount } = renderPanel({ sidebarWidth: 600 });
    await stations();
    fireEvent.click(tab("Display"));
    expect(screen.getByText("600 px")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Reset side panel width" }));
    expect(props.onResetSidebar).toHaveBeenCalledTimes(1);
    expect(screen.getByText("Stop and save")).toBeTruthy();
    unmount();
    renderPanel({ sidebarWidth: 460, initialTab: "display" });
    expect(screen.getByText("460 px (default)")).toBeTruthy();
    expect((screen.getByRole("button", { name: "Reset side panel width" }) as HTMLButtonElement).disabled).toBe(true);
  });
});

describe("Display tab's keyboard shortcuts", () => {
  /** Each key of a list of shortcuts with what it does, in order. */
  const listed = (label: string) =>
    Array.from(document.querySelectorAll(`dl[aria-label="${label}"] > div`)).map((row) => [row.querySelector("kbd")?.textContent, row.querySelector("dt")?.textContent]);

  it("lists the recording page's shortcuts, then the same three keys in a tool that records a take, with where they apply", () => {
    renderPanel({ initialTab: "display" });
    const card = screen.getByRole("region", { name: "Keyboard shortcuts" });
    expect(listed("On the recording page").map(([key]) => key)).toEqual(["s", "w", "a", "t", "r", "Space", "Enter / Esc"]);
    expect(listed("On the recording page")[0]).toEqual(["s", "Record: press S twice in quick succession"]);
    expect(listed("In a calibration tool that records a take")).toEqual([
      ["s", "Start recording the calibration take: press S twice in quick succession"],
      ["w", "Stop the calibration take and keep it"],
      ["a", "Discard the calibration take"],
    ]);
    expect(TAKE_TOOL_SHORTCUTS_WHERE).toBe(
      "On the Record step of Headset calibration, of Wrist camera calibration and of Controller–glove offset. The recording page's own shortcuts are suspended while a tool is open, so a key pressed there acts on the tool's take only.",
    );
    expect(within(card).getByText(TAKE_TOOL_SHORTCUTS_WHERE)).toBeTruthy();
  });

  it("shows every key of every list once, and says the start key's two presses in words", () => {
    renderPanel({ initialTab: "display" });
    const card = screen.getByRole("region", { name: "Keyboard shortcuts" });
    const rows = Array.from(card.querySelectorAll("dl > div")).map((row) => [row.querySelector("kbd")?.textContent ?? "", row.querySelector("dt")?.textContent ?? ""]);
    const starts = rows.filter(([key]) => key === "s");
    expect(starts).toHaveLength(3);
    for (const [, action] of starts) expect(action).toMatch(/: press S twice in quick succession$/);
    // No key cap holds a letter twice, with or without a space between.
    for (const [key] of rows) expect(key).not.toMatch(/^(\w) ?\1$/i);
  });

  it("lists S and A for Glove calibration, and says why W does nothing there", () => {
    renderPanel({ initialTab: "display" });
    expect(listed("In Glove calibration")).toEqual([
      ["s", "Start the calibration from the tool's first screen, then start each step when it waits (Ready): press S twice in quick succession"],
      ["a", "Cancel the calibration"],
    ]);
    expect(GLOVE_TOOL_SHORTCUTS_WHERE).toBe("A step ends by itself once the glove software has read it, so W does nothing there.");
    expect(within(screen.getByRole("region", { name: "Keyboard shortcuts" })).getByText(GLOVE_TOOL_SHORTCUTS_WHERE)).toBeTruthy();
  });
});

describe("Display tab's hand view setting", () => {
  it("shows whether the hand view is on and asks the page to flip it", () => {
    const { props, unmount } = renderPanel({ initialTab: "display", handViewShown: true });
    const card = screen.getByRole("region", { name: "Hand view" });
    expect(within(card).getByText("Remembered in this browser only.")).toBeTruthy();
    const setting = within(card).getByRole("checkbox", { name: "Show the hand view" }) as HTMLInputElement;
    expect(setting.checked).toBe(true);
    // The box is described by what the hand view is and that it leaves the recording alone.
    expect(document.getElementById(setting.getAttribute("aria-describedby") ?? "")?.textContent).toBe(
      "A drawing of both hands as the gloves report them, at the top of the side panel. It is there to see that the gloves are tracking and the fingers move. It changes nothing in what is recorded.",
    );
    fireEvent.click(setting);
    expect(props.onHandViewShown).toHaveBeenCalledExactlyOnceWith(false);
    unmount();
    const off = renderPanel({ initialTab: "display", handViewShown: false });
    const box = screen.getByRole("checkbox", { name: "Show the hand view" }) as HTMLInputElement;
    expect(box.checked).toBe(false);
    fireEvent.click(box);
    expect(off.props.onHandViewShown).toHaveBeenCalledExactlyOnceWith(true);
  });

  it("needs no control token: it is this browser's choice", () => {
    renderPanel({ initialTab: "display", controlToken: null });
    expect((screen.getByRole("checkbox", { name: "Show the hand view" }) as HTMLInputElement).disabled).toBe(false);
  });
});

describe("Display tab's side panel setting", () => {
  it("shows whether the side panel is open, beside its width, and asks the page to flip it", () => {
    const { props, unmount } = renderPanel({ initialTab: "display", sidebarOpen: true, sidebarWidth: 600 });
    const card = screen.getByRole("region", { name: "Layout" });
    expect(within(card).getByText("Remembered in this browser only.")).toBeTruthy();
    expect(within(card).getByText("600 px")).toBeTruthy();
    const setting = within(card).getByRole("checkbox", { name: "Show the side panel" }) as HTMLInputElement;
    expect(setting.checked).toBe(true);
    // The box is described by what the panel holds, what closing it does and how to bring it back.
    expect(document.getElementById(setting.getAttribute("aria-describedby") ?? "")?.textContent).toBe(
      "The hand view, the 3D view and the details, beside the cameras. Closed, the cameras, the status bar and the controls take the full width, and the Open side panel button brings it back. Its width is kept.",
    );
    fireEvent.click(setting);
    expect(props.onSidebarOpen).toHaveBeenCalledExactlyOnceWith(false);
    expect(props.onHandViewShown).not.toHaveBeenCalled();
    unmount();
    const closed = renderPanel({ initialTab: "display", sidebarOpen: false });
    const box = screen.getByRole("checkbox", { name: "Show the side panel" }) as HTMLInputElement;
    expect(box.checked).toBe(false);
    fireEvent.click(box);
    expect(closed.props.onSidebarOpen).toHaveBeenCalledExactlyOnceWith(true);
  });

  it("needs no control token, and leaves the width reset usable while the panel is closed", () => {
    const { props } = renderPanel({ initialTab: "display", controlToken: null, sidebarOpen: false, sidebarWidth: 600 });
    expect((screen.getByRole("checkbox", { name: "Show the side panel" }) as HTMLInputElement).disabled).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Reset side panel width" }));
    expect(props.onResetSidebar).toHaveBeenCalledTimes(1);
  });
});

describe("Advanced tab", () => {
  it("shows the deployment settings grouped, with the variables they come from", async () => {
    renderPanel({ initialTab: "advanced" });
    expect(await screen.findByText("ws://127.0.0.1:8082")).toBeTruthy();
    expect(screen.getByText("head, controllers, hands")).toBeTruthy();
    expect(screen.getByText("not configured")).toBeTruthy();
    expect(screen.queryByText("LiveKit credentials")).toBeNull();
    expect(screen.getByText("127.0.0.1:8085")).toBeTruthy();
    expect(screen.getByText(/EGOCAP_CAPTURE_SERVER_URL/)).toBeTruthy();
  });

  it("shows only the tracking preview rate", async () => {
    renderPanel({ initialTab: "advanced" });
    expect(await screen.findByText("Preview rate, tracking")).toBeTruthy();
    expect(screen.getByText("10 Hz")).toBeTruthy();
    expect(screen.queryByText(/Preview rate, cameras/)).toBeNull();
  });

  it("reports a station file error and a failed load in place", async () => {
    const backend = fakeBackend();
    backend.loadDeployment = vi.fn(async () => ({
      ...SETTINGS_FIXTURE,
      station: { ...SETTINGS_FIXTURE.station, path: "/etc/egocap/stations.yaml", error: "station configuration is invalid; see backend logs" },
    }));
    const { unmount } = renderPanel({ initialTab: "advanced" }, backend);
    expect(await screen.findByText("/etc/egocap/stations.yaml")).toBeTruthy();
    expect(screen.getByText(/station configuration is invalid/)).toBeTruthy();
    unmount();
    const failing = fakeBackend();
    failing.loadDeployment = vi.fn(async () => {
      throw new SettingsHttpError("settings are not resolved yet");
    });
    renderPanel({ initialTab: "advanced" }, failing);
    expect(await screen.findByText(/Deployment settings unavailable: settings are not resolved yet/)).toBeTruthy();
  });
});

describe("Capture checks in the Advanced tab", () => {
  /** The card's rows as label and value. */
  const rowsOf = (card: HTMLElement) => Array.from(card.querySelectorAll("dl > div")).map((row) => [row.querySelector("dt")?.textContent, row.querySelector("dd")?.textContent]);

  it("shows the thresholds in force, the file they came from and what the station changed, with nothing to edit", async () => {
    renderPanel({ initialTab: "advanced" });
    const card = await screen.findByRole("region", { name: "Capture checks" });
    expect(within(card).getByText(/EGOCAP_QC_CONFIG/)).toBeTruthy();
    expect(rowsOf(card)).toEqual([
      ["Defaults file", "data_check_config.yaml"],
      ["SHA-256", "<sha-256 of the defaults file>"],
      ["Station overrides", "guardrails.gloves_expected = true"],
      ["Checks", "On"],
      ["A take marked bad is", "quarantined: set aside under _quarantine, not time-aligned"],
      ["Camera minimum rate", "0.86 of each camera's rate; below it the take is rejected and its media removed"],
      ["Frozen stream", "1 s without change marks the take bad"],
      ["Gloves", "judged and required"],
      ["Tracking gap", "1 s, warning only"],
      ["Take length", "1 to 600 s, warning only"],
    ]);
    expect(card.querySelector("input, select, textarea, button")).toBeNull();
  });

  it("leads the card with the backend's notices when the station runs the camera rate rule switched off or loosened", async () => {
    const backend = fakeBackend();
    const checks = SETTINGS_FIXTURE.quality_checks!;
    const notices = [
      "The camera rate rule is switched off for this station: no take is rejected for a low camera rate.",
      "This station sets its own expected camera rate (head_human_camera at 20 Hz): the camera rate rule judges against that rate, not the camera's declared one.",
    ];
    backend.loadDeployment = vi.fn(async () => ({ ...SETTINGS_FIXTURE, quality_checks: { ...checks, notices } }));
    renderPanel({ initialTab: "advanced" }, backend);
    const card = await screen.findByRole("region", { name: "Capture checks" });
    const shown = within(card).getByRole("list", { name: "How this station's checks differ from the built-in ones" });
    // Each is the backend's sentence as sent, written out and marked, not left to a reader of the rows below.
    expect(within(shown).getAllByRole("listitem").map((item) => item.textContent)).toEqual(notices);
    expect(within(shown).getAllByRole("listitem").every((item) => item.querySelector("svg.outcome-icon") !== null)).toBe(true);
    expect(card.firstElementChild?.nextElementSibling?.nextElementSibling).toBe(shown);
  });

  it("shows no notice for a station that runs the checks as built in, nor for a backend that sends none", async () => {
    renderPanel({ initialTab: "advanced" });
    const card = await screen.findByRole("region", { name: "Capture checks" });
    expect(within(card).queryByRole("list")).toBeNull();
    cleanup();
    const backend = fakeBackend();
    const { notices: _none, ...older } = SETTINGS_FIXTURE.quality_checks!;
    backend.loadDeployment = vi.fn(async () => ({ ...SETTINGS_FIXTURE, quality_checks: older }));
    renderPanel({ initialTab: "advanced" }, backend);
    expect(within(await screen.findByRole("region", { name: "Capture checks" })).queryByRole("list")).toBeNull();
  });

  it("says a station with quarantine off flags its bad takes, and names a switched-off check as off", async () => {
    const backend = fakeBackend();
    const checks = SETTINGS_FIXTURE.quality_checks!;
    backend.loadDeployment = vi.fn(async () => ({
      ...SETTINGS_FIXTURE,
      quality_checks: {
        ...checks,
        station_overrides: { "guardrails.quarantine": false, "guardrails.camera_expected_fps": { head_human_camera: 60 } },
        effective: { ...checks.effective, guardrails: { ...checks.effective?.guardrails, quarantine: false, camera_min_fps_enabled: false, freeze_enabled: false, gloves_expected: false } },
      },
    }));
    renderPanel({ initialTab: "advanced" }, backend);
    const rows = Object.fromEntries(rowsOf(await screen.findByRole("region", { name: "Capture checks" })));
    expect(rows["A take marked bad is"]).toBe("flagged: kept with its session, not time-aligned");
    expect(rows["Camera minimum rate"]).toBe("Off");
    expect(rows["Frozen stream"]).toBe("Off");
    expect(rows["Gloves"]).toBe("not expected");
    expect(rows["Station overrides"]).toBe('guardrails.quarantine = false, guardrails.camera_expected_fps = {"head_human_camera":60}');
  });

  it("shows why the thresholds could not be read, and no threshold then", async () => {
    const backend = fakeBackend();
    backend.loadDeployment = vi.fn(async () => ({
      ...SETTINGS_FIXTURE,
      quality_checks: { error: "quality-check configuration is invalid; see backend logs", defaults_file: null, defaults_sha256: null, station_overrides: {}, effective: null },
    }));
    renderPanel({ initialTab: "advanced" }, backend);
    expect(rowsOf(await screen.findByRole("region", { name: "Capture checks" }))).toEqual([
      ["Status", "quality-check configuration is invalid; see backend logs"],
      ["Defaults file", "—"],
      ["SHA-256", "—"],
      ["Station overrides", "none"],
    ]);
  });

  it("shows no such card for a backend that does not report the checks", async () => {
    const backend = fakeBackend();
    const { quality_checks: _none, ...older } = SETTINGS_FIXTURE;
    backend.loadDeployment = vi.fn(async () => older);
    renderPanel({ initialTab: "advanced" }, backend);
    expect(await screen.findByRole("region", { name: "Capture" })).toBeTruthy();
    expect(screen.queryByRole("region", { name: "Capture checks" })).toBeNull();
  });
});

describe("Deployment credential", () => {
  it("waits for a token and reloads deployment settings when one is entered", async () => {
    const { backend, props, rerender } = renderPanel({ controlToken: null, initialTab: "advanced" });
    expect(screen.getByText(/to view deployment settings/)).toBeTruthy();
    expect(backend.loadDeployment).not.toHaveBeenCalled();
    rerender(<SettingsPanel {...props} controlToken="new-token" />);
    await waitFor(() => expect(backend.loadDeployment).toHaveBeenCalledWith(expect.any(AbortSignal), "new-token"));
    expect(await screen.findByRole("region", { name: "Capture" })).toBeTruthy();
  });
});

describe("SettingsPanel focus ownership", () => {
  it("moves focus inside, wraps Tab both ways and restores the invoking control", async () => {
    const trigger = document.createElement("button");
    document.body.appendChild(trigger);
    trigger.focus();
    const { rerender, props } = renderPanel();
    const dialog = screen.getByRole("dialog");
    expect(document.activeElement).toBe(dialog);
    await stations();
    fireEvent.keyDown(dialog, { key: "Tab" });
    expect(document.activeElement).toBe(tab("Station"));
    const controls = Array.from(dialog.querySelectorAll<HTMLElement>('button, input, select, textarea, a[href], [tabindex]'))
      .filter((element) => element.tabIndex >= 0 && !element.matches(":disabled"));
    fireEvent.keyDown(document.activeElement!, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(controls.at(-1));
    fireEvent.keyDown(document.activeElement!, { key: "Tab" });
    expect(document.activeElement).toBe(controls[0]);
    trigger.focus();
    expect(document.activeElement).toBe(dialog);
    // Updating callbacks must not lose ownership of the original invoking element.
    rerender(<SettingsPanel {...props} onClose={vi.fn()} />);
    rerender(<SettingsPanel {...props} open={false} />);
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });

  it("restores the invoking control on unmount", () => {
    const trigger = document.createElement("button");
    document.body.appendChild(trigger);
    trigger.focus();
    const { unmount } = renderPanel();
    unmount();
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });
});

describe("SettingsPanel reopened by closing a calibration tool", () => {
  /** The tools' Open buttons, once the Devices tab lists them. */
  const openButtons = async () => within(await screen.findByRole("region", { name: "Calibration tools" })).getAllByRole("button", { name: "Open" });

  /**
   * Have every effect of what is on the page run, so that a look at focus sees where the list's arrival left it
   * and not a moment before. React always runs a render's effects before it renders again, so rendering again
   * waits for exactly that, however long the machine takes.
   */
  const settleEffects = ({ rerender, props }: ReturnType<typeof renderPanel>) => rerender(<SettingsPanel {...props} />);

  it("hands focus to that tool's Open button once the Devices tab lists it", async () => {
    const view = renderPanel({ initialTab: "devices", initialFocusTool: "rectification" });
    // The tools are still being read, so the dialog holds focus as on any opening.
    expect(document.activeElement).toBe(screen.getByRole("dialog"));
    const buttons = await openButtons();
    settleEffects(view);
    expect(document.activeElement).toBe(buttons[3]);
  });

  it("hands focus over with the render that lists the tools, so no key can be pressed between the list and the focus", async () => {
    // The list is slow to draw, as any render can be on a busy machine: the effects of the render that draws it
    // then run in a later task than the one that puts it on the page.
    const slow = TOOLS_FIXTURE.map((tool) =>
      Object.defineProperty({ ...tool }, "name", {
        enumerable: true,
        get: () => {
          outlastRenderSlice();
          return tool.name;
        },
      }),
    );
    renderPanel({ initialTab: "devices", initialFocusTool: "rectification" }, fakeBackend({ tools: slow }));
    const dialog = screen.getByRole("dialog");
    // Where focus is when the list has just come onto the page: the first moment a key press can find it.
    const seen: Array<Element | null> = [];
    const observer = new MutationObserver(() => {
      if (seen.length === 0 && dialog.querySelector('[aria-label="Calibration tools"]') !== null) seen.push(document.activeElement);
    });
    observer.observe(document.body, { childList: true, subtree: true });
    const buttons = await openButtons();
    observer.disconnect();
    expect(seen).toEqual([buttons[3]]);
  });

  it("keeps focus on itself when opened any other way, or when that tool can no longer be opened", async () => {
    const plain = renderPanel({ initialTab: "devices" });
    await openButtons();
    // Looked at once the list's effects have run, so that focus left where it was is not just focus not yet moved.
    settleEffects(plain);
    expect(document.activeElement).toBe(screen.getByRole("dialog"));
    cleanup();
    const tools = TOOLS_FIXTURE.map((tool) => (tool.id === "rectification" ? { ...tool, available: false, unavailable_reason: "the calibration directory is not writable" } : tool));
    const unavailable = renderPanel({ initialTab: "devices", initialFocusTool: "rectification" }, fakeBackend({ tools }));
    expect(((await openButtons())[3] as HTMLButtonElement).disabled).toBe(true);
    settleEffects(unavailable);
    expect(document.activeElement).toBe(screen.getByRole("dialog"));
  });

  it("does not take focus the operator has moved while the tools were being read", async () => {
    const backend = fakeBackend();
    const read = backend.loadStationSetup;
    let answer = () => {};
    backend.loadStationSetup = vi.fn((signal: AbortSignal) => new Promise<StationSetup>((resolve) => (answer = () => resolve(read(signal)))));
    const view = renderPanel({ initialTab: "devices", initialFocusTool: "rectification" }, backend);
    const close = screen.getByRole("button", { name: "Close" });
    close.focus();
    await act(async () => answer());
    await openButtons();
    settleEffects(view);
    expect(document.activeElement).toBe(close);
  });

  it("hands focus over once: not again when the operator comes back to the Devices tab from another section", async () => {
    const view = renderPanel({ initialTab: "devices", initialFocusTool: "rectification" });
    const dialog = screen.getByRole("dialog");
    const buttons = await openButtons();
    settleEffects(view);
    expect(document.activeElement).toBe(buttons[3]);
    fireEvent.click(tab("Station"));
    await stations();
    // Where a click on the dialog's own background leaves focus.
    dialog.focus();
    fireEvent.click(tab("Devices"));
    await openButtons();
    settleEffects(view);
    expect(document.activeElement).toBe(dialog);
  });
});

/** The Node process the tests run in, as far as reading a file needs it; the page's own types do not describe it. */
declare const process: { getBuiltinModule: (id: "node:fs") => { readFileSync: (path: URL, encoding: "utf8") => string } };

describe("the dialog buttons under the page's stylesheet", () => {
  // A test run answers a stylesheet import with nothing, so the rules are read from the file itself. Its address is
  // spelled out from this file's: a relative URL built on `import.meta.url` is rewritten into a served one.
  const stylesheet = process.getBuiltinModule("node:fs").readFileSync(new URL(import.meta.url.replace(/[^/]+$/, "styles.css")), "utf8");

  /** How a button of the given kind looks: its opacity and its cursor. */
  const look = (kind: string, attributes: Record<string, string> = {}) => {
    const button = document.createElement("button");
    button.className = kind;
    for (const [name, value] of Object.entries(attributes)) button.setAttribute(name, value);
    document.body.appendChild(button);
    const { opacity, cursor } = getComputedStyle(button);
    button.remove();
    return { opacity, cursor };
  };

  it.each(["settings-primary", "settings-quiet", "settings-danger"])("marks a held %s button as it does a disabled one: dimmed, without the pointer", (kind) => {
    const style = document.createElement("style");
    style.textContent = stylesheet;
    document.head.appendChild(style);
    try {
      const free = look(kind);
      expect(free.cursor).toBe("pointer");
      expect(free.opacity).not.toBe("0.45");
      // A held control stays focusable, so it carries aria-disabled and not the disabled attribute.
      expect(look(kind, { "aria-disabled": "true" })).toEqual({ opacity: "0.45", cursor: "default" });
      expect(look(kind, { disabled: "" })).toEqual({ opacity: "0.45", cursor: "default" });
      expect(look(kind, { "aria-disabled": "false" })).toEqual(free);
    } finally {
      style.remove();
    }
  });
});
