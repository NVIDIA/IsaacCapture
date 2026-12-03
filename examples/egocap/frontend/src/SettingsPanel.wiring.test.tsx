// SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0

/** The Settings dialog over its real backend calls and a recorded `fetch`: which route each step of a change of
 * camera roles reaches. A forecast must be a read, never the change it forecasts. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { SettingsPanel } from "./SettingsPanel";
import { SettingsHttpError } from "./settingsApi";
import {
  ASSIGNED_STATION_FIXTURE,
  ASSIGNMENT_LISTING_FIXTURE,
  HALF_DONE_FIXTURE,
  SETTINGS_FIXTURE,
  STAMPED_FILES_FIXTURE,
  UNSTAMPED_WRIST_FILES_FIXTURE,
  fakePicture,
  fakeStationRegistry,
  type FakeCalibrationFiles,
  type FakeRegistryOptions,
} from "./settingsTestDoubles";
import type { StationListing, StationRecord } from "./stationsApi";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

type Reply = { ok: boolean; status: number; json: () => Promise<unknown> };
const ok = (body: unknown): Reply => ({ ok: true, status: 200, json: async () => body });
const refused = (status: number, detail: string, halfDone = false): Reply => ({ ok: false, status, json: async () => (halfDone ? { detail, half_done: true } : { detail }) });

const CROSSED: StationRecord = { id: "st_2", name: "Cart B", camera_type: null, camera_roles: { ego: "cam_a", wrist_left: "cam_c", wrist_right: "cam_b" }, problems: [] };
const TWO: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [ASSIGNED_STATION_FIXTURE, CROSSED] };
const NO_STATIONS: StationListing = { ...ASSIGNMENT_LISTING_FIXTURE, stations: [], selected: null, label: "Station 01" };
const SETUP: FakeRegistryOptions["setup"] = { camera_type: "sensing_gmsl", camera_roles: { ego: "cam_a", wrist_left: "cam_b", wrist_right: "cam_c" }, camera_labels: { cam_a: "J1", cam_b: "J2", cam_c: "J3" } };
const HALF_DONE_SHOWN = `T${HALF_DONE_FIXTURE.slice(1)}.`;

/** Every request the page made, as "METHOD path body". */
let sent: string[] = [];

/** Open the dialog over the page's real backend functions, with `fetch` answered by an in-memory registry. */
async function openDialog(initial: StationListing, files: FakeCalibrationFiles, setup?: FakeRegistryOptions["setup"]) {
  const registry = fakeStationRegistry(initial, { files, setup });
  const onClose = vi.fn();
  sent = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}): Promise<Reply> => {
      const method = init.method ?? "GET";
      const raw = typeof init.body === "string" ? init.body : "";
      sent.push(`${method} ${url}${raw === "" ? "" : ` ${raw}`}`);
      const body = (raw === "" ? {} : JSON.parse(raw)) as Record<string, never>;
      try {
        if (url === "/api/camera-roles/preview") return ok(body.selecting === true ? await registry.previewSelect("tok", body.station) : await registry.previewRoles("tok", body.station, body.camera_roles));
        if (url === "/api/camera-roles/confirm-lens") return ok(await registry.confirmLens("tok", body.files));
        if (url === "/api/stations/select") return ok(await registry.selectStation("tok", body.id));
        if (url === "/api/stations") return ok(registry.listing);
        if (url.startsWith("/api/stations/") && method === "PUT") return ok(await registry.updateStation("tok", url.split("/").pop() as string, body));
        if (url.startsWith("/api/stations/") && method === "DELETE") return ok(await registry.deleteStation("tok", url.split("/").pop() as string));
        if (url === "/api/operator-settings" && method === "PUT") return ok(await registry.saveOperator("tok", body));
        if (url === "/api/operator-settings") return ok(registry.operatorSettings());
        if (url === "/api/settings") return ok(SETTINGS_FIXTURE);
        if (url === "/api/tools") return ok({ tools: [] });
        return ok({ files: [], imported: [] });
      } catch (error) {
        if (error instanceof SettingsHttpError) return refused(error.status ?? 400, error.message, error.halfDone);
        throw error;
      }
    }),
  );
  render(
    <SettingsPanel open onClose={onClose} sidebarWidth={460} sidebarDefault={460} onResetSidebar={vi.fn()} sidebarOpen onSidebarOpen={vi.fn()} handViewShown onHandViewShown={vi.fn()} controlToken="tok" onOpenTool={vi.fn()} renderPicture={fakePicture} cameraSources={["cam_a", "cam_b", "cam_c"]} />,
  );
  await screen.findByRole("region", { name: "Stations" });
  sent = [];
  return { registry, onClose };
}

const dialog = () => screen.getByRole("dialog", { name: "Settings" });
const stationRow = (index: number) => screen.getByRole("list", { name: "Stations" }).children[index] as HTMLElement;
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement;
/** The requests that change something: everything but reads and the dry run. */
const changes = () => sent.filter((request) => !request.startsWith("GET ") && !request.startsWith("POST /api/camera-roles/preview"));
const previews = () => sent.filter((request) => request.startsWith("POST /api/camera-roles/preview"));
const listingReads = () => sent.filter((request) => request === "GET /api/stations").length;

describe("the forecast of a station's editor, over the real backend calls", () => {
  it("asks the dry run route and changes nothing; only Save sends the roles", async () => {
    await openDialog(TWO, STAMPED_FILES_FIXTURE);
    fireEvent.click(within(stationRow(0)).getByRole("button", { name: "Edit" }));
    fireEvent.click(button("Swap wrists"));
    await within(screen.getByRole("status", { name: "What saving will do" })).findByText("Saving will:");
    expect(previews()).toEqual(['POST /api/camera-roles/preview {"station":"st_1","camera_roles":{"ego":"cam_a","wrist_left":"cam_c","wrist_right":"cam_b"}}']);
    expect(changes()).toEqual([]);
    fireEvent.click(button("Save"));
    await waitFor(() => expect(changes()).toEqual(['PUT /api/stations/st_1 {"camera_roles":{"ego":"cam_a","wrist_left":"cam_c","wrist_right":"cam_b"}}']));
  });
});

describe("the forecast of the Camera setup card, over the real backend calls", () => {
  it("asks the dry run route with no station and changes nothing", async () => {
    await openDialog(NO_STATIONS, STAMPED_FILES_FIXTURE, SETUP);
    const card = within(screen.getByRole("region", { name: "Camera setup" }));
    fireEvent.click(card.getByRole("button", { name: "Swap wrists" }));
    await within(card.getByRole("status", { name: "What saving will do" })).findByText("Saving will:");
    expect(previews()).toEqual(['POST /api/camera-roles/preview {"station":null,"camera_roles":{"ego":"cam_a","wrist_left":"cam_c","wrist_right":"cam_b"}}']);
    expect(changes()).toEqual([]);
  });
});

describe("putting another station in use, over the real backend calls", () => {
  it("asks the dry run with selecting, keeps the keyboard in the dialog, and sends the change only on Confirm", async () => {
    const { onClose } = await openDialog(TWO, STAMPED_FILES_FIXTURE);
    fireEvent.click(screen.getByRole("radio", { name: "Use Cart B" }));
    await screen.findByRole("button", { name: "Confirm" });
    expect(previews()).toEqual(['POST /api/camera-roles/preview {"station":"st_2","selecting":true}']);
    expect(changes()).toEqual([]);
    expect(document.activeElement).toBe(button("Confirm"));
    expect(dialog().contains(document.activeElement)).toBe(true);
    // Escape answers the question and leaves Settings open, with the keyboard still inside it.
    fireEvent.keyDown(document.activeElement as Element, { key: "Escape" });
    expect(onClose).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Confirm" })).toBeNull();
    expect(document.activeElement).toBe(screen.getByRole("radio", { name: "Use Cart B" }));
    expect(changes()).toEqual([]);
    fireEvent.click(screen.getByRole("radio", { name: "Use Cart B" }));
    fireEvent.click(await screen.findByRole("button", { name: "Confirm" }));
    await waitFor(() => expect(changes()).toEqual(['POST /api/stations/select {"id":"st_2"}']));
    await waitFor(() => expect(dialog().contains(document.activeElement)).toBe(true));
  });

  it("asks about no station before the station in use is deleted", async () => {
    await openDialog(TWO, STAMPED_FILES_FIXTURE, { camera_roles: CROSSED.camera_roles });
    fireEvent.click(within(stationRow(0)).getByRole("button", { name: "Delete" }));
    await screen.findByRole("button", { name: "Delete Bench A" });
    expect(previews()).toEqual(['POST /api/camera-roles/preview {"station":null,"selecting":true}']);
    expect(changes()).toEqual([]);
    expect(within(screen.getByRole("status", { name: "What deleting Bench A will do" })).getAllByRole("listitem")).toHaveLength(2);
    expect(dialog().contains(document.activeElement)).toBe(true);
  });
});

describe("a confirmation, over the real backend calls", () => {
  it("posts each file with the camera the page showed", async () => {
    await openDialog(ASSIGNMENT_LISTING_FIXTURE, UNSTAMPED_WRIST_FILES_FIXTURE);
    fireEvent.click(button("This is J2 · cam_b's lens"));
    fireEvent.click(button("Confirm"));
    await waitFor(() => expect(changes()).toEqual(['POST /api/camera-roles/confirm-lens {"files":[{"file":"left_wrist_camera_intrinsics.json","camera":"cam_b"}]}']));
  });
});

describe("a change the backend could not finish, over the real backend calls", () => {
  it("reads the listing again after a station's save answered 503, and shows its standing warning without Not saved", async () => {
    const { registry } = await openDialog(TWO, STAMPED_FILES_FIXTURE);
    fireEvent.click(within(stationRow(0)).getByRole("button", { name: "Edit" }));
    fireEvent.click(button("Swap wrists"));
    await within(screen.getByRole("status", { name: "What saving will do" })).findByText("Saving will:");
    registry.interruptNextMove();
    const before = listingReads();
    fireEvent.click(button("Save"));
    await waitFor(() => expect(listingReads()).toBeGreaterThan(before));
    await waitFor(() => expect(screen.getAllByText(HALF_DONE_SHOWN)).toHaveLength(2));
    expect(dialog().textContent).not.toContain("Not saved");
  });

  it("does the same for the Camera setup, whose save is another route", async () => {
    const { registry } = await openDialog(NO_STATIONS, STAMPED_FILES_FIXTURE, SETUP);
    const card = within(screen.getByRole("region", { name: "Camera setup" }));
    fireEvent.click(card.getByRole("button", { name: "Swap wrists" }));
    await within(card.getByRole("status", { name: "What saving will do" })).findByText("Saving will:");
    registry.interruptNextMove();
    const before = listingReads();
    fireEvent.click(card.getByRole("button", { name: "Save camera setup" }));
    await waitFor(() => expect(listingReads()).toBeGreaterThan(before));
    await waitFor(() => expect(within(screen.getByRole("region", { name: "Camera setup" })).getAllByText(HALF_DONE_SHOWN)).toHaveLength(2));
    expect(dialog().textContent).not.toContain("Not saved");
  });
});
